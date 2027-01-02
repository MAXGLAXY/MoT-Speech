"""Route B Stage B1.5 Trainer: Zero-Bias Neutral-Anchored 8-Layer SALN + FlowHead Style Residual + GRL.

Fixes all 4 root causes diagnosed in Stage B1 (Step 4.1):
  1. Strict bias=False on all SALN & FlowHead style projections + explicit Neutral Zero-Anchoring
     (both Expresso 'default' and LibriTTS 'neutral' are anchored to e=0 => delta=0, eliminating the 85%
     shared domain-shift bias that caused ex_default to drop -15.2% vs baseline_a0.0).
  2. Breaks Teacher-Forcing prosody shortcut: enables apply_hist_noise=True (hist_noise_max=0.50,
     hist_noise_prob=0.85) + history frame dropout (hist_mask_prob=0.35).
  3. Higher style_drop_prob=0.30 (independent of cfg_text_drop_prob=0.10) to train clean disentangled
     (text, style) / (text, 0) / (empty, style) / (empty, 0) branches.
  4. Paired Counterfactual Contrastive Flow Margin Loss: computes exact same-RNG e_zero reference MSE
     under torch.no_grad() and applies hinge max(0, margin + mse(e_true) - mse(e_zero)) on non-neutral
     expressive samples.
  5. Direct Zero-Init bias-free style residual into PromptCrossAttnFlowHead.cond_proj (never touching
     W_text or L22-L23 text KV).
  6. Supports --stop-at-step & --resume for clean 1k-step G4 early probe before committing to 6k steps.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.llm.prosody_b15 import DEFAULT_GOLDEN_LAYERS, StageB15Config, StageB15Model
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
LM_CKPT = ROOT / "runs/mot-v1/phase2-1b-prompt-xattn-2ep/best.pt"
QWEN_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
DEV200_JSON = ROOT / "runs/mot-v1/benchmarks/dev200.json"
TEST300_JSON = ROOT / "runs/mot-v1/benchmarks/test300.json"
TRAIN100_JSON = ROOT / "runs/mot-v1/manifests/train_100h_orig.json"
TRAIN360_JSON = ROOT / "runs/mot-v1/manifests/train_360h_orig.json"
LAT100_PT = ROOT / "runs/mimi-vae/latents-128d-v1/latents_100h.pt"
LAT360_PT = ROOT / "runs/mimi-vae/latents-128d-v1/latents_360h.pt"
LAT_EX_TRAIN_PT = ROOT / "runs/mimi-vae/latents-128d-v1/latents_expresso_train_128d.pt"
LAT_EX_DEV_PT = ROOT / "runs/mimi-vae/latents-128d-v1/latents_expresso_dev_128d.pt"
SPK511_PT = ROOT / "runs/mot-v1/aux/train_511h/speaker_embeddings.pt"
SPK_EX_PT = ROOT / "runs/mot-v1/manifests/spk_expresso.pt"
PARLER_TAGS_JSON = ROOT / "runs/mot-v1/manifests/libritts_parler_prosody_tags.json"
EXPRESSO_TRAIN_JSON = ROOT / "runs/mot-v1/manifests/phase1_expresso_train.json"
EXPRESSO_DEV_JSON = ROOT / "runs/mot-v1/benchmarks/expresso_dev.json"

SAFE_5_STYLES = ["default", "happy", "confused", "enunciated", "emphasis"]
STYLE_TO_ID = {s: i for i, s in enumerate(SAFE_5_STYLES)}

EXP_MAP = {
    "very monotone": 0, "quite monotone": 0, "slightly monotone": 0,
    "moderate intonation": 1,
    "slightly expressive": 2, "quite expressive": 2, "very expressive": 2,
}
SPD_MAP = {
    "very slowly": 0, "quite slowly": 0, "slightly slowly": 0,
    "moderate speed": 1,
    "slightly fast": 2, "quite fast": 2, "very fast": 2,
}
PIT_MAP = {
    "very low pitch": 0, "quite low pitch": 0, "slightly low pitch": 0,
    "moderate pitch": 1,
    "slightly high pitch": 2, "quite high pitch": 2, "very high pitch": 2,
}


def clean_text(text: str) -> str:
    s = re.sub(r"<[^>]+>", " ", text)
    s = s.replace("*", "")
    return " ".join(s.split()).strip()


def crop_latent(z: torch.Tensor, max_frames: int) -> torch.Tensor:
    return z if z.shape[0] <= max_frames else z[:max_frames]


class MixedStyleSamplerB15:
    """Balanced sampler: 40% Expresso 5-safe + 45% Parler sharp extremes + 15% Neutral LibriTTS."""

    def __init__(
        self,
        ex_by_spk_style: dict[str, dict[str, list[dict]]],
        parler_by_spk: dict[str, dict[str, list[dict]]],
        spk_to_idx: dict[str, int],
        parler_tags: dict[str, dict],
        seed: int = 42,
    ):
        self.ex_by_spk_style = ex_by_spk_style
        self.ex_spks = sorted(ex_by_spk_style.keys())
        self.parler_by_spk = parler_by_spk
        self.parler_spks_ext = sorted([s for s, m in parler_by_spk.items() if len(m["extreme"]) >= 1 and len(m["all"]) >= 2])
        self.parler_spks_neu = sorted([s for s, m in parler_by_spk.items() if len(m["moderate"]) >= 2])
        self.spk_to_idx = spk_to_idx
        self.parler_tags = parler_tags
        self.rng = random.Random(seed)
        # Keep 16% default so Expresso neutral anchor is strongly trained alongside 84% expressive
        self.ex_style_choices = ["default", "happy", "confused", "enunciated", "emphasis"]
        self.ex_style_weights = [0.16, 0.24, 0.20, 0.20, 0.20]

    def sample_one(self) -> dict:
        u = self.rng.random()
        if u < 0.40 and self.ex_spks:
            sid = self.rng.choice(self.ex_spks)
            st = self.rng.choices(self.ex_style_choices, weights=self.ex_style_weights, k=1)[0]
            cands = self.ex_by_spk_style[sid].get(st, [])
            if not cands:
                st = "default"
                cands = self.ex_by_spk_style[sid]["default"]
            tu = self.rng.choice(cands)
            def_cands = self.ex_by_spk_style[sid]["default"]
            pu = self.rng.choice(def_cands)
            if pu["utt_id"] == tu["utt_id"] and len(def_cands) > 1:
                pu = self.rng.choice([x for x in def_cands if x["utt_id"] != tu["utt_id"]])
            return {
                "domain": "expresso",
                "prompt_u": pu,
                "target_u": tu,
                "is_neutral": (st == "default"),
                "spk_idx": self.spk_to_idx[f"exp_{sid}"],
                "ex_label": STYLE_TO_ID[st],
                "p_exp": -1, "p_spd": -1, "p_pit": -1,
            }
        elif u < 0.85 and self.parler_spks_ext:
            sid = self.rng.choice(self.parler_spks_ext)
            tu = self.rng.choice(self.parler_by_spk[sid]["extreme"])
            mod_pool = [x for x in self.parler_by_spk[sid]["moderate"] if x["utt_id"] != tu["utt_id"]]
            if not mod_pool:
                mod_pool = [x for x in self.parler_by_spk[sid]["all"] if x["utt_id"] != tu["utt_id"]]
            pu = self.rng.choice(mod_pool)
            tg = self.parler_tags.get(tu["utt_id"], {})
            return {
                "domain": "parler",
                "prompt_u": pu,
                "target_u": tu,
                "is_neutral": False,
                "spk_idx": self.spk_to_idx[f"lib_{sid}"],
                "ex_label": -1,
                "p_exp": EXP_MAP.get(tg.get("speech_monotony", ""), -1),
                "p_spd": SPD_MAP.get(tg.get("speaking_rate", ""), -1),
                "p_pit": PIT_MAP.get(tg.get("pitch", ""), -1),
            }
        else:
            sid = self.rng.choice(self.parler_spks_neu)
            pool = self.parler_by_spk[sid]["moderate"]
            pu, tu = self.rng.sample(pool, 2)
            tg = self.parler_tags.get(tu["utt_id"], {})
            return {
                "domain": "neutral",
                "prompt_u": pu,
                "target_u": tu,
                "is_neutral": True,
                "spk_idx": self.spk_to_idx[f"lib_{sid}"],
                "ex_label": -1,
                "p_exp": EXP_MAP.get(tg.get("speech_monotony", ""), -1),
                "p_spd": SPD_MAP.get(tg.get("speaking_rate", ""), -1),
                "p_pit": PIT_MAP.get(tg.get("pitch", ""), -1),
            }


def build_batch(
    items: list[dict],
    tok,
    lat_map: dict[str, torch.Tensor],
    spk_map: dict[str, torch.Tensor],
    device: torch.device,
    *,
    max_prompt_frames: int = 75,
    max_target_frames: int = 100,
    has_spk_prefix: bool = True,
) -> dict:
    bsz = len(items)
    cond_ids, uncond_ids = [], []
    p_list, t_list, spk_list = [], [], []
    spk_idxs, ex_labels, p_exps, p_spds, p_pits, is_neus = [], [], [], [], [], []

    for it in items:
        pu, tu = it["prompt_u"], it["target_u"]
        cid, uid = tokenize_text_pair(tok, clean_text(pu["text"]), clean_text(tu["text"]), device)
        cond_ids.append(cid)
        uncond_ids.append(uid)
        p_list.append(crop_latent(lat_map[pu["utt_id"]].float(), max_prompt_frames))
        t_list.append(crop_latent(lat_map[tu["utt_id"]].float(), max_target_frames))
        spk_list.append(spk_map[pu["utt_id"]].float().reshape(-1))
        spk_idxs.append(it["spk_idx"])
        ex_labels.append(it["ex_label"])
        p_exps.append(it["p_exp"])
        p_spds.append(it["p_spd"])
        p_pits.append(it["p_pit"])
        is_neus.append(bool(it["is_neutral"]))

    max_p = max(x.shape[0] for x in p_list)
    max_t = max(x.shape[0] for x in t_list)
    p_pad = torch.zeros((bsz, max_p, 128), device=device, dtype=torch.float32)
    t_pad = torch.zeros((bsz, max_t, 128), device=device, dtype=torch.float32)
    p_lens = torch.tensor([x.shape[0] for x in p_list], device=device, dtype=torch.long)
    t_lens = torch.tensor([x.shape[0] for x in t_list], device=device, dtype=torch.long)
    for i in range(bsz):
        p_pad[i, : p_list[i].shape[0]] = p_list[i].to(device)
        t_pad[i, : t_list[i].shape[0]] = t_list[i].to(device)

    extra_pre = 2 if has_spk_prefix else 1
    sp_pre_lens = [extra_pre + int(p_lens[i].item()) for i in range(bsz)]
    max_s = max(sp_pre_lens[i] + int(t_lens[i].item()) for i in range(bsz))
    saln_pos_mask = torch.zeros((bsz, max_s, 1), device=device, dtype=torch.float32)
    fidx_list = []
    for i in range(bsz):
        t_len = int(t_lens[i].item())
        saln_pos_mask[i, sp_pre_lens[i] - 1 : sp_pre_lens[i] + t_len, 0] = 1.0
        fidx_list.append(torch.full((t_len,), i, device=device, dtype=torch.long))
    frame_batch_idx = torch.cat(fidx_list, dim=0)

    return {
        "cond_ids": tuple(cond_ids),
        "uncond_ids": tuple(uncond_ids),
        "prompt_z": p_pad,
        "prompt_lengths": p_lens,
        "target_z": t_pad,
        "target_lengths": t_lens,
        "speaker_emb": torch.stack(spk_list, dim=0).to(device),
        "saln_pos_mask": saln_pos_mask,
        "frame_batch_idx": frame_batch_idx,
        "is_neutral": torch.tensor(is_neus, device=device, dtype=torch.bool),
        "spk_idx": torch.tensor(spk_idxs, device=device, dtype=torch.long),
        "ex_label": torch.tensor(ex_labels, device=device, dtype=torch.long),
        "p_exp": torch.tensor(p_exps, device=device, dtype=torch.long),
        "p_spd": torch.tensor(p_spds, device=device, dtype=torch.long),
        "p_pit": torch.tensor(p_pits, device=device, dtype=torch.long),
    }


def forward_per_sample_flow_and_stop(
    lm,
    batch: dict,
    *,
    drop_text_flags: list[bool] | None,
    apply_hist_noise: bool,
    flow_mult: int,
    t_shared: torch.Tensor,   # [N_frames * flow_mult]
    x0_shared: torch.Tensor,  # [N_frames * flow_mult, 128]
) -> dict[str, torch.Tensor]:
    """Runs frozen MoTContinuousLM + PromptCrossAttnFlowHead and returns exact per-sample MSE [B] + stop BCE."""
    ex = lm.frame_conditions(
        batch["cond_ids"], batch["uncond_ids"],
        batch["prompt_z"], batch["prompt_lengths"],
        batch["target_z"], batch["target_lengths"],
        speaker_emb=batch["speaker_emb"],
        drop_text_flags=drop_text_flags,
        apply_hist_noise=apply_hist_noise,
    )
    cond = ex["condition"]
    x_1 = ex["targets_norm"]
    fidx = ex["frame_batch_idx"]
    bsz = len(batch["cond_ids"])

    use_px = hasattr(lm.flow_head, "encode_prompt_kv")
    if use_px:
        kp_b, vp_b, pm_b = lm.flow_head.encode_prompt_kv(
            ex["prompt_z_norm"].to(dtype=cond.dtype), ex["prompt_mask"]
        )
        kp_f, vp_f, pm_f = kp_b[fidx], vp_b[fidx], pm_b[fidx]
        c_proj = lm.flow_head.project_cond_with_prompt(cond, (kp_f, vp_f, pm_f))
    else:
        c_proj = lm.flow_head.project_cond(cond)

    if flow_mult > 1:
        c_rep = c_proj.repeat_interleave(flow_mult, dim=0)
        x_1_rep = x_1.repeat_interleave(flow_mult, dim=0)
        fidx_rep = fidx.repeat_interleave(flow_mult, dim=0)
        if use_px:
            pkv_rep = (
                kp_f.repeat_interleave(flow_mult, dim=0),
                vp_f.repeat_interleave(flow_mult, dim=0),
                pm_f.repeat_interleave(flow_mult, dim=0),
            )
    else:
        c_rep = c_proj
        x_1_rep = x_1
        fidx_rep = fidx
        if use_px:
            pkv_rep = (kp_f, vp_f, pm_f)

    sig = float(lm.cfg.sigma_min)
    x_t = (1.0 - (1.0 - sig) * t_shared[:, None]) * x0_shared + t_shared[:, None] * x_1_rep
    u_t = x_1_rep - (1.0 - sig) * x0_shared

    if use_px:
        v_pred = lm.flow_head.forward_from_projected_with_prompt(x_t.to(dtype=c_rep.dtype), t_shared, c_rep, pkv_rep)
    else:
        v_pred = lm.flow_head.forward_from_projected(x_t.to(dtype=c_rep.dtype), t_shared, c_rep)

    frame_mse = (v_pred.float() - u_t.float()).pow(2).mean(dim=-1)  # [N*m]
    flow_mse = frame_mse.mean()
    flow_cos = (1.0 - F.cosine_similarity(v_pred.float(), u_t.float(), dim=-1)).mean()

    # Exact per-sample flow MSE [B]
    per_sample_sum = torch.zeros(bsz, device=frame_mse.device, dtype=torch.float32)
    per_sample_cnt = torch.zeros(bsz, device=frame_mse.device, dtype=torch.float32)
    per_sample_sum.scatter_add_(0, fidx_rep, frame_mse)
    per_sample_cnt.scatter_add_(0, fidx_rep, torch.ones_like(frame_mse))
    per_sample_mse = per_sample_sum / per_sample_cnt.clamp_min(1.0)

    cont_logits = lm.stop_head(ex["continue_states"]).float().squeeze(-1)
    stop_logits = lm.stop_head(ex["stop_states"]).float().squeeze(-1)
    stop_bce = 0.5 * (
        F.binary_cross_entropy_with_logits(cont_logits, torch.zeros_like(cont_logits))
        + F.binary_cross_entropy_with_logits(stop_logits, torch.ones_like(stop_logits))
    )

    total = flow_mse + float(lm.cfg.flow_cos_weight) * flow_cos + float(lm.cfg.stop_loss_weight) * stop_bce
    return {
        "loss": total,
        "flow_mse": flow_mse,
        "per_sample_mse": per_sample_mse,
        "stop_bce": stop_bce,
    }


def make_flow_noise(n_frames: int, flow_mult: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if flow_mult > 1:
        strata = torch.arange(flow_mult, device=device, dtype=torch.float32).unsqueeze(0)
        t = ((strata + torch.rand((n_frames, flow_mult), device=device, dtype=torch.float32)) / float(flow_mult)).reshape(-1)
    else:
        t = torch.rand(n_frames, device=device, dtype=torch.float32)
    x0 = torch.randn((n_frames * flow_mult, 128), device=device, dtype=torch.float32)
    return t, x0


def masked_ce(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, float, int]:
    m = labels >= 0
    cnt = int(m.sum().item())
    if cnt == 0:
        return logits.new_zeros(()), 0.0, 0
    loss = F.cross_entropy(logits[m], labels[m])
    acc = float((logits[m].argmax(dim=-1) == labels[m]).float().mean().item())
    return loss, acc, cnt


@torch.inference_mode()
def evaluate_val(
    lm,
    b15: StageB15Model,
    tok,
    val_items: list[dict],
    lat_map: dict[str, torch.Tensor],
    spk_map: dict[str, torch.Tensor],
    device: torch.device,
    bsz: int = 8,
) -> dict:
    lm.eval()
    b15.eval()
    mse_clean_a1, mse_clean_a0 = [], []
    mse_noisy_a1, mse_noisy_a0 = [], []
    stop_a1, stop_a0 = 0.0, 0.0
    ex_cor, ex_cnt, pexp_cor, pexp_cnt, pspd_cor, pspd_cnt, spk_cor, spk_cnt = 0, 0, 0, 0, 0, 0, 0, 0
    e_norm_neu, e_norm_exp = [], []
    g_mags, b_mags, fd_mags = [], [], []
    hap_embs, def_embs = [], []
    n_batches = 0

    for st in range(0, len(val_items), bsz):
        chunk = val_items[st : st + bsz]
        batch = build_batch(chunk, tok, lat_map, spk_map, device, has_spk_prefix=(lm.speaker_prefix_mlp is not None))
        tz_norm = lm.norm_z(batch["target_z"])
        e_style, _ = b15.style_encoder(tz_norm, batch["target_lengths"], crop_for_anti_shortcut=False)
        params, flow_delta, _ = b15.ctrl.compute_all_params(e_style)

        norms = e_style.norm(dim=-1).cpu().tolist()
        for i, is_n in enumerate(batch["is_neutral"].cpu().tolist()):
            (e_norm_neu if is_n else e_norm_exp).append(norms[i])
            if int(batch["ex_label"][i].item()) == STYLE_TO_ID["happy"]:
                hap_embs.append(e_style[i : i + 1])
            elif int(batch["ex_label"][i].item()) == STYLE_TO_ID["default"]:
                def_embs.append(e_style[i : i + 1])

        non_neu = ~batch["is_neutral"]
        for g, b in params.values():
            if non_neu.any():
                g_mags.append(float(g[non_neu].abs().mean().item()))
                b_mags.append(float(b[non_neu].abs().mean().item()))
        if flow_delta is not None and non_neu.any():
            fd_mags.append(float(flow_delta[non_neu].abs().mean().item()))

        aux = b15.aux_heads(e_style, grl_lambda=0.0)
        _, a_ex, c_ex = masked_ce(aux["expresso_logits"], batch["ex_label"])
        _, a_pe, c_pe = masked_ce(aux["parler_exp_logits"], batch["p_exp"])
        _, a_ps, c_ps = masked_ce(aux["parler_spd_logits"], batch["p_spd"])
        _, a_sp, c_sp = masked_ce(aux["spk_logits"], batch["spk_idx"])
        ex_cor += a_ex * c_ex; ex_cnt += c_ex
        pexp_cor += a_pe * c_pe; pexp_cnt += c_pe
        pspd_cor += a_ps * c_ps; pspd_cnt += c_ps
        spk_cor += a_sp * c_sp; spk_cnt += c_sp

        n_fr = int(batch["frame_batch_idx"].shape[0])
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(1234 + n_batches)
            t_sh, x0_sh = make_flow_noise(n_fr, 1, device)

        # Clean-history val MSE (non-neutral only for true style gain!)
        with b15.ctrl.apply_to_lm(lm, None, alpha=1.0, mode="train", train_pos_mask=batch["saln_pos_mask"], frame_batch_idx=batch["frame_batch_idx"], precomputed=(params, flow_delta)):
            o1 = forward_per_sample_flow_and_stop(lm, batch, drop_text_flags=None, apply_hist_noise=False, flow_mult=1, t_shared=t_sh, x0_shared=x0_sh)
        o0 = forward_per_sample_flow_and_stop(lm, batch, drop_text_flags=None, apply_hist_noise=False, flow_mult=1, t_shared=t_sh, x0_shared=x0_sh)

        # Noisy-history val MSE (matches inference exposure where GT history is absent)
        lm.training = True
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(5678 + n_batches)
            with b15.ctrl.apply_to_lm(lm, None, alpha=1.0, mode="train", train_pos_mask=batch["saln_pos_mask"], frame_batch_idx=batch["frame_batch_idx"], precomputed=(params, flow_delta)):
                on1 = forward_per_sample_flow_and_stop(lm, batch, drop_text_flags=None, apply_hist_noise=True, flow_mult=1, t_shared=t_sh, x0_shared=x0_sh)
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(5678 + n_batches)
            on0 = forward_per_sample_flow_and_stop(lm, batch, drop_text_flags=None, apply_hist_noise=True, flow_mult=1, t_shared=t_sh, x0_shared=x0_sh)
        lm.training = False

        for i in range(len(chunk)):
            if not batch["is_neutral"][i].item():
                mse_clean_a1.append(float(o1["per_sample_mse"][i].item()))
                mse_clean_a0.append(float(o0["per_sample_mse"][i].item()))
                mse_noisy_a1.append(float(on1["per_sample_mse"][i].item()))
                mse_noisy_a0.append(float(on0["per_sample_mse"][i].item()))
        stop_a1 += float(o1["stop_bce"].item())
        stop_a0 += float(o0["stop_bce"].item())
        n_batches += 1

    # Measure Bias-Freedom Ratio: |param(happy) - param(default)| / |param(happy)| at L14 & L20
    bias_free_ratio = 0.0
    if hap_embs and def_embs:
        eh = torch.cat(hap_embs, dim=0).mean(dim=0, keepdim=True)
        ed = torch.cat(def_embs, dim=0).mean(dim=0, keepdim=True)
        ph, fh, _ = b15.ctrl.compute_all_params(eh)
        pd, fd, _ = b15.ctrl.compute_all_params(ed)
        num = (ph[14][0] - pd[14][0]).abs().mean() + (ph[20][0] - pd[20][0]).abs().mean()
        den = ph[14][0].abs().mean() + ph[20][0].abs().mean() + 1e-6
        bias_free_ratio = float((num / den).item())

    b15.train()
    mc1, mc0 = float(np.mean(mse_clean_a1)), float(np.mean(mse_clean_a0))
    mn1, mn0 = float(np.mean(mse_noisy_a1)), float(np.mean(mse_noisy_a0))
    return {
        "val_clean_mse_a1": round(mc1, 5),
        "val_clean_mse_a0": round(mc0, 5),
        "val_clean_gain": round(mc1 - mc0, 5),
        "val_noisy_mse_a1": round(mn1, 5),
        "val_noisy_mse_a0": round(mn0, 5),
        "val_noisy_gain": round(mn1 - mn0, 5),
        "val_stop_bce_a1": round(stop_a1 / max(1, n_batches), 5),
        "val_stop_bce_a0": round(stop_a0 / max(1, n_batches), 5),
        "val_expresso_5cls_acc": round(ex_cor / max(1, ex_cnt), 4),
        "val_parler_exp_acc": round(pexp_cor / max(1, pexp_cnt), 4),
        "val_parler_spd_acc": round(pspd_cor / max(1, pspd_cnt), 4),
        "val_grl_spk_acc_4exp_chance25pct": round(spk_cor / max(1, spk_cnt), 4),
        "e_norm_neutral": round(float(np.mean(e_norm_neu)) if e_norm_neu else 0.0, 4),
        "e_norm_expressive": round(float(np.mean(e_norm_exp)) if e_norm_exp else 0.0, 4),
        "bias_free_ratio_hap_vs_def": round(bias_free_ratio, 4),
        "gamma_abs_exp": round(float(np.mean(g_mags)) if g_mags else 0.0, 5),
        "beta_abs_exp": round(float(np.mean(b_mags)) if b_mags else 0.0, 5),
        "flow_delta_abs_exp": round(float(np.mean(fd_mags)) if fd_mags else 0.0, 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--total-steps", type=int, default=6000)
    ap.add_argument("--stop-at-step", type=int, default=6000, help="Pause after this step (e.g. 1000 for G4 early probe)")
    ap.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to resume optimizer/step from")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--hist-noise-max", type=float, default=0.50)
    ap.add_argument("--hist-noise-prob", type=float, default=0.85)
    ap.add_argument("--hist-mask-prob", type=float, default=0.35)
    ap.add_argument("--style-drop-prob", type=float, default=0.30)
    ap.add_argument("--contrast-margin", type=float, default=0.05)
    ap.add_argument("--contrast-weight", type=float, default=1.50)
    ap.add_argument("--neu-anchor-weight", type=float, default=0.50)
    ap.add_argument("--grl-max", type=float, default=0.50)
    ap.add_argument("--grl-weight", type=float, default=0.10)
    ap.add_argument("--aux-weight", type=float, default=0.15)
    ap.add_argument("--saln-reg-weight", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.total_steps = 5
        args.stop_at_step = min(args.stop_at_step, 5)
        args.batch_size = 4
        args.grad_accum = 1
        args.warmup_steps = 2
        args.eval_every = 5
        args.log_every = 1

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Route B Stage B1.5] device={device} total={args.total_steps} stop_at={args.stop_at_step} "
          f"hist_noise={args.hist_noise_max} hist_mask={args.hist_mask_prob} style_drop={args.style_drop_prob} "
          f"contrast(m={args.contrast_margin},w={args.contrast_weight}) neu_anchor={args.neu_anchor_weight} smoke={args.smoke}", flush=True)

    # ---- 1. Speaker-Disjoint Data Loading ----
    dev_spks = {str(u["speaker_id"]) for u in json.loads(DEV200_JSON.read_text(encoding="utf-8"))["utterances"].values()}
    test_spks = {str(u["speaker_id"]) for u in json.loads(TEST300_JSON.read_text(encoding="utf-8"))["utterances"].values()}
    held_out_spks = dev_spks | test_spks

    parler_tags = json.loads(PARLER_TAGS_JSON.read_text(encoding="utf-8"))
    spk_map = torch.load(SPK511_PT, map_location="cpu", weights_only=True)
    spk_map.update(torch.load(SPK_EX_PT, map_location="cpu", weights_only=True))

    lat_map = torch.load(LAT100_PT, map_location="cpu", weights_only=True)["latents"]
    if not args.smoke:
        lat_map.update(torch.load(LAT360_PT, map_location="cpu", weights_only=True)["latents"])
    lat_map.update(torch.load(LAT_EX_TRAIN_PT, map_location="cpu", weights_only=True)["latents"])
    lat_map.update(torch.load(LAT_EX_DEV_PT, map_location="cpu", weights_only=True)["latents"])

    lib_utts = json.loads(TRAIN100_JSON.read_text(encoding="utf-8"))["utterances"]
    if not args.smoke:
        lib_utts.update(json.loads(TRAIN360_JSON.read_text(encoding="utf-8"))["utterances"])

    lib_by_spk: dict[str, list[dict]] = defaultdict(list)
    for uid, u in lib_utts.items():
        sid = str(u["speaker_id"])
        if sid in held_out_spks:
            continue
        dur = u["num_samples"] / 24000.0
        if uid in lat_map and uid in spk_map and 1.5 <= dur <= 8.0:
            lib_by_spk[sid].append(u)
    assert len(set(lib_by_spk.keys()) & held_out_spks) == 0, "SPEAKER LEAKAGE!"

    all_lib_spks = sorted(lib_by_spk.keys())
    rng_split = random.Random(123)
    rng_split.shuffle(all_lib_spks)
    n_val_spks = max(4, int(round(0.03 * len(all_lib_spks))))
    val_lib_spks = set(all_lib_spks[:n_val_spks])
    tr_lib_spks = set(all_lib_spks[n_val_spks:])

    def bucket_parler(spks_set: set[str]) -> dict[str, dict[str, list[dict]]]:
        out: dict[str, dict[str, list[dict]]] = {}
        for sid in sorted(spks_set):
            sharp_ext, mild_ext, mod_u, all_u = [], [], [], []
            for u in lib_by_spk[sid]:
                tg = parler_tags.get(u["utt_id"])
                if not tg:
                    continue
                all_u.append(u)
                is_sharp = (
                    tg.get("speech_monotony") in ("very expressive", "quite expressive", "very monotone")
                    or tg.get("speaking_rate") in ("very fast", "quite fast", "very slowly", "quite slowly")
                    or tg.get("pitch") in ("very high pitch", "quite high pitch", "very low pitch", "quite low pitch")
                )
                is_mild = (
                    tg.get("speech_monotony") in ("slightly expressive", "quite monotone")
                    or tg.get("speaking_rate") in ("slightly slowly",)
                )
                is_mod = (
                    tg.get("speaking_rate") in ("moderate speed",)
                    and tg.get("speech_monotony") in ("moderate intonation", "slightly monotone")
                )
                if is_sharp:
                    sharp_ext.append(u)
                elif is_mild:
                    mild_ext.append(u)
                if is_mod:
                    mod_u.append(u)
            ext_u = sharp_ext if sharp_ext else mild_ext
            if len(all_u) >= 2:
                out[sid] = {"extreme": ext_u, "moderate": mod_u if len(mod_u) >= 2 else all_u, "all": all_u}
        return out

    parler_tr = bucket_parler(tr_lib_spks)
    parler_val = bucket_parler(val_lib_spks)

    def load_expresso_5safe(manifest_path: Path) -> dict[str, dict[str, list[dict]]]:
        utts = json.loads(manifest_path.read_text(encoding="utf-8"))["utterances"]
        by_ss: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for uid, u in utts.items():
            st = u.get("style")
            dur = float(u.get("duration", 0.0))
            if st in STYLE_TO_ID and uid in lat_map and uid in spk_map and 1.2 <= dur <= 8.0:
                by_ss[u["raw_speaker_id"]][st].append(u)
        return by_ss

    ex_tr = load_expresso_5safe(EXPRESSO_TRAIN_JSON)
    ex_val = load_expresso_5safe(EXPRESSO_DEV_JSON)

    spk_keys = sorted([f"lib_{s}" for s in parler_tr.keys()] + [f"exp_{s}" for s in ex_tr.keys()])
    spk_to_idx = {k: i for i, k in enumerate(spk_keys)}
    print(f"[Data] Disjoint PASSED (0 overlap with dev200|test300). Train spks: lib={len(parler_tr)} + exp={len(ex_tr)} = {len(spk_to_idx)}", flush=True)

    # Fixed validation set (Expresso dev 5-safe + held-out Parler extremes)
    val_items: list[dict] = []
    n_val_ex_per = 1 if args.smoke else 6
    for sid in sorted(ex_val.keys()):
        def_cands = sorted(ex_val[sid]["default"], key=lambda x: x["utt_id"])
        if not def_cands:
            continue
        pu = def_cands[0]
        for st in SAFE_5_STYLES:
            cands = [u for u in sorted(ex_val[sid].get(st, []), key=lambda x: x["utt_id"]) if u["utt_id"] != pu["utt_id"]][:n_val_ex_per]
            for tu in cands:
                val_items.append({
                    "domain": "expresso", "prompt_u": pu, "target_u": tu,
                    "is_neutral": (st == "default"),
                    "spk_idx": spk_to_idx.get(f"exp_{sid}", -1),
                    "ex_label": STYLE_TO_ID[st], "p_exp": -1, "p_spd": -1, "p_pit": -1,
                })
    for sid in sorted(parler_val.keys()):
        exts, mods = parler_val[sid]["extreme"], parler_val[sid]["moderate"]
        if not exts or len(mods) < 2:
            continue
        for tu in exts[:4]:
            pu = mods[0] if mods[0]["utt_id"] != tu["utt_id"] else mods[1]
            tg = parler_tags.get(tu["utt_id"], {})
            val_items.append({
                "domain": "parler", "prompt_u": pu, "target_u": tu,
                "is_neutral": False, "spk_idx": -1, "ex_label": -1,
                "p_exp": EXP_MAP.get(tg.get("speech_monotony", ""), -1),
                "p_spd": SPD_MAP.get(tg.get("speaking_rate", ""), -1),
                "p_pit": PIT_MAP.get(tg.get("pitch", ""), -1),
            })
            if len(val_items) >= (12 if args.smoke else 240):
                break
        if len(val_items) >= (12 if args.smoke else 240):
            break
    print(f"[Val] Fixed val set: n={len(val_items)} pairs (Expresso dev + held-out Parler spks)", flush=True)

    # ---- 2. Load Locked 2.1b LM (100% FROZEN) + Init Stage B1.5 Model ----
    lm, tok = load_mot_lm_from_ckpt(str(LM_CKPT), str(QWEN_DIR), str(device), "fp32")
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    lm.cfg.freeze_lm = False
    lm.cfg.stop_loss_weight = 0.2
    lm.cfg.flow_mult = 4
    lm.cfg.flow_cos_weight = 0.1
    lm.cfg.cfg_text_drop_prob = 0.10
    lm.cfg.hist_noise_max = float(args.hist_noise_max)
    lm.cfg.hist_noise_prob = float(args.hist_noise_prob)
    lm.cfg.hist_mask_prob = float(args.hist_mask_prob)
    lm.set_text_lora_enabled(True)

    non_b15_trainable = sum(p.numel() for p in lm.parameters() if p.requires_grad)
    assert non_b15_trainable == 0, f"Base 2.1b MUST be 100% frozen, got {non_b15_trainable}!"

    flow_hidden_dim = int(lm.flow_head.out_proj.in_features)
    b15_cfg = StageB15Config(
        golden_layers=DEFAULT_GOLDEN_LAYERS,
        latent_dim=128,
        hidden_dim=int(lm.speech_decoder.config.hidden_size),
        flow_hidden_dim=flow_hidden_dim,
        style_dim=64,
        enc_dim=256,
        num_gst_tokens=16,
        num_gst_heads=4,
        saln_hidden=256,
        gamma_bound=0.6,
        use_flow_head_style=True,
        n_speakers=len(spk_to_idx),
    )
    b15 = StageB15Model(b15_cfg).to(device)
    opt = torch.optim.AdamW(b15.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-2)
    start_step = 0
    best_val_noisy_gain = float("inf")

    if args.resume is not None:
        ck = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        b15.load_state_dict(ck["b15_state"])
        if "opt_state" in ck:
            opt.load_state_dict(ck["opt_state"])
        start_step = int(ck.get("step", 0))
        best_val_noisy_gain = float(ck.get("best_val_noisy_gain", float("inf")))
        print(f"[Resume] Loaded {args.resume} at step={start_step} (best_val_noisy_gain={best_val_noisy_gain:.5f})", flush=True)

    print(f"[Model] Base 2.1b trainable={non_b15_trainable} (100% FROZEN) | StageB1.5 params={b15.param_counts()}", flush=True)

    # ---- 3. Pre-Training Bit-Exact Gate (Step-0 Zero-Init & alpha=0.0 & e=0 exact identity) ----
    if start_step == 0:
        b15.eval()
        gb = build_batch(val_items[:2], tok, lat_map, spk_map, device, has_spk_prefix=(lm.speaker_prefix_mlp is not None))
        with torch.no_grad():
            n_fr = int(gb["frame_batch_idx"].shape[0])
            t_g, x0_g = make_flow_noise(n_fr, 1, device)
            o_base = forward_per_sample_flow_and_stop(lm, gb, drop_text_flags=None, apply_hist_noise=False, flow_mult=1, t_shared=t_g, x0_shared=x0_g)
            e0, _ = b15.style_encoder(lm.norm_z(gb["target_z"]), gb["target_lengths"])
            with b15.ctrl.apply_to_lm(lm, e0, alpha=0.0, mode="train", train_pos_mask=gb["saln_pos_mask"], frame_batch_idx=gb["frame_batch_idx"]):
                o_a0 = forward_per_sample_flow_and_stop(lm, gb, drop_text_flags=None, apply_hist_noise=False, flow_mult=1, t_shared=t_g, x0_shared=x0_g)
            with b15.ctrl.apply_to_lm(lm, e0, alpha=1.0, mode="train", train_pos_mask=gb["saln_pos_mask"], frame_batch_idx=gb["frame_batch_idx"]):
                o_s0 = forward_per_sample_flow_and_stop(lm, gb, drop_text_flags=None, apply_hist_noise=False, flow_mult=1, t_shared=t_g, x0_shared=x0_g)
            # Also check e == 0 mathematically zero delta even if weights were non-zero
            p_z, fd_z, _ = b15.ctrl.compute_all_params(torch.zeros_like(e0))
            max_ez = max([max(g.abs().max().item(), b.abs().max().item()) for g, b in p_z.values()] + ([fd_z.abs().max().item()] if fd_z is not None else [0.0]))
        diff_a0 = abs(float(o_base["flow_mse"].item() - o_a0["flow_mse"].item()))
        diff_s0 = abs(float(o_base["flow_mse"].item() - o_s0["flow_mse"].item()))
        print(f"[Gate] Step-0 Bit-Exact: diff(alpha=0)={diff_a0:.3e} | diff(step0,a=1)={diff_s0:.3e} | max(param(e=0))={max_ez:.3e}", flush=True)
        assert diff_a0 == 0.0 and diff_s0 == 0.0 and max_ez == 0.0, f"Bit-exact gate failed: {diff_a0}, {diff_s0}, {max_ez}"

        v0 = evaluate_val(lm, b15, tok, val_items, lat_map, spk_map, device, bsz=args.batch_size)
        print(f"[Val step=0] {json.dumps(v0)}", flush=True)

    sampler = MixedStyleSamplerB15(ex_tr, parler_tr, spk_to_idx, parler_tags, seed=args.seed + start_step)

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    def grl_lambda_at(step: int) -> float:
        if args.grl_max <= 0.0:
            return 0.0
        p = min(1.0, float(step) / float(max(1, int(0.25 * args.total_steps))))
        return float(args.grl_max * (2.0 / (1.0 + math.exp(-5.0 * p)) - 1.0))

    log_path = args.out_dir / "train_log.jsonl"
    t_tr0 = time.perf_counter()
    b15.train()
    end_step = min(args.total_steps, args.stop_at_step)

    for step in range(start_step + 1, end_step + 1):
        cur_lr = lr_at(step - 1)
        cur_grl = grl_lambda_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        acc = defaultdict(float)

        for micro in range(args.grad_accum):
            items = [sampler.sample_one() for _ in range(args.batch_size)]
            batch = build_batch(items, tok, lat_map, spk_map, device, has_spk_prefix=(lm.speaker_prefix_mlp is not None))
            tz_norm = lm.norm_z(batch["target_z"])
            e_raw, _ = b15.style_encoder(tz_norm, batch["target_lengths"], crop_for_anti_shortcut=True)

            is_neu = batch["is_neutral"]
            # Style dropout (30% on expressive samples) for clean disentangled (text, 0) training
            if args.style_drop_prob > 0:
                drop_m = (torch.rand(e_raw.shape[0], 1, device=device) < args.style_drop_prob) & (~is_neu[:, None])
                e_in = e_raw * (~drop_m).to(e_raw.dtype)
                active_exp = (~is_neu) & (~drop_m.squeeze(-1))
            else:
                e_in = e_raw
                active_exp = ~is_neu

            params_raw, fd_raw, mod_l2_raw = b15.ctrl.compute_all_params(e_raw)
            params_in, fd_in, mod_l2_in = b15.ctrl.compute_all_params(e_in)

            # Shared RNG seed for exact paired counterfactual (e_in vs detached e_zero) under identical hist_noise + drop_text + (t, x0)
            bsz = len(items)
            drop_text_flags = (torch.rand(bsz) < float(lm.cfg.cfg_text_drop_prob)).tolist()
            n_fr = int(batch["frame_batch_idx"].shape[0])
            t_sh, x0_sh = make_flow_noise(n_fr, int(lm.cfg.flow_mult), device)
            pair_seed = random.randint(1, 2**31 - 1)

            lm.training = True
            with torch.no_grad():
                with torch.random.fork_rng(devices=[device]):
                    torch.manual_seed(pair_seed)
                    out_zero = forward_per_sample_flow_and_stop(
                        lm, batch, drop_text_flags=drop_text_flags, apply_hist_noise=True,
                        flow_mult=int(lm.cfg.flow_mult), t_shared=t_sh, x0_shared=x0_sh,
                    )
            with torch.random.fork_rng(devices=[device]):
                torch.manual_seed(pair_seed)
                with b15.ctrl.apply_to_lm(
                    lm, None, alpha=1.0, mode="train",
                    train_pos_mask=batch["saln_pos_mask"], frame_batch_idx=batch["frame_batch_idx"],
                    precomputed=(params_in, fd_in),
                ):
                    out_in = forward_per_sample_flow_and_stop(
                        lm, batch, drop_text_flags=drop_text_flags, apply_hist_noise=True,
                        flow_mult=int(lm.cfg.flow_mult), t_shared=t_sh, x0_shared=x0_sh,
                    )
            lm.training = False

            # 1. Paired Counterfactual Contrastive Flow Margin (only active non-neutral expressive samples)
            if active_exp.any():
                mse_diff_exp = out_in["per_sample_mse"][active_exp] - out_zero["per_sample_mse"][active_exp].detach()
                l_contrast = F.relu(float(args.contrast_margin) + mse_diff_exp).mean()
                mean_gain_exp = float(mse_diff_exp.mean().item())
            else:
                l_contrast = e_raw.new_zeros(())
                mean_gain_exp = 0.0

            # 2. Neutral Zero-Anchoring Loss (pulls BOTH Expresso default & LibriTTS neutral to e=0, delta=0!)
            if is_neu.any():
                l_neu_anchor = e_raw[is_neu].pow(2).mean() + 5.0 * mod_l2_raw[is_neu].mean()
            else:
                l_neu_anchor = e_raw.new_zeros(())

            # 3. GRL + Multi-task prosody structure heads
            aux = b15.aux_heads(e_raw, grl_lambda=cur_grl)
            l_ex, _, _ = masked_ce(aux["expresso_logits"], batch["ex_label"])
            l_pe, _, _ = masked_ce(aux["parler_exp_logits"], batch["p_exp"])
            l_ps, _, _ = masked_ce(aux["parler_spd_logits"], batch["p_spd"])
            l_pp, _, _ = masked_ce(aux["parler_pit_logits"], batch["p_pit"])
            l_aux = l_ex + (l_pe + l_ps + l_pp) / 3.0
            l_spk, _, _ = masked_ce(aux["spk_logits"], batch["spk_idx"])

            # 4. Mild norm cap (keeps expressive e_raw well-conditioned without squashing)
            l_reg = mod_l2_in.mean() + 10.0 * (e_raw.norm(dim=-1) - 4.0).clamp_min(0.0).pow(2).mean()

            loss = (
                out_in["loss"]
                + float(args.contrast_weight) * l_contrast
                + float(args.neu_anchor_weight) * l_neu_anchor
                + float(args.aux_weight) * l_aux
                + float(args.grl_weight) * l_spk
                + float(args.saln_reg_weight) * l_reg
            )
            (loss / float(args.grad_accum)).backward()

            acc["loss"] += float(loss.item()) / args.grad_accum
            acc["flow_mse"] += float(out_in["flow_mse"].item()) / args.grad_accum
            acc["gain_exp"] += mean_gain_exp / args.grad_accum
            acc["contrast"] += float(l_contrast.item()) / args.grad_accum
            acc["neu_anc"] += float(l_neu_anchor.item()) / args.grad_accum
            acc["stop_bce"] += float(out_in["stop_bce"].item()) / args.grad_accum
            acc["aux_ce"] += float(l_aux.item()) / args.grad_accum
            acc["grl_spk_ce"] += float(l_spk.item()) / args.grad_accum

        if step == 1:
            saln_gn = sum(float(p.grad.norm().item()) for p in b15.ctrl.layers.parameters() if p.grad is not None)
            fh_gn = sum(float(p.grad.norm().item()) for p in b15.ctrl.flow_style.parameters() if p.grad is not None)
            enc_gn = sum(float(p.grad.norm().item()) for p in b15.style_encoder.parameters() if p.grad is not None)
            base_gn = sum(1 for p in lm.parameters() if p.grad is not None)
            print(f"[Grad Check step=1] saln_gn={saln_gn:.4f} | flow_style_gn={fh_gn:.4f} | enc_gn={enc_gn:.4f} | base_21b_grads={base_gn}", flush=True)
            assert saln_gn > 0.0 and fh_gn > 0.0 and enc_gn > 0.0 and base_gn == 0, f"Grad check failed: {saln_gn}, {fh_gn}, {enc_gn}, {base_gn}"

        grad_norm = float(torch.nn.utils.clip_grad_norm_(b15.parameters(), 1.0).item())
        opt.step()

        if step % args.log_every == 0 or step == start_step + 1:
            dt = time.perf_counter() - t_tr0
            rec = {
                "step": step, "lr": round(cur_lr, 6), "grl_lam": round(cur_grl, 4),
                "grad_norm": round(grad_norm, 3), "elapsed_sec": round(dt, 1),
                **{k: round(v, 5) for k, v in acc.items()},
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[step {step:5d}/{args.total_steps}] loss={rec['loss']:.4f} mse={rec['flow_mse']:.4f} "
                  f"gain_exp={rec['gain_exp']:+.4f} ctr={rec['contrast']:.4f} anc={rec['neu_anc']:.4f} "
                  f"stop={rec['stop_bce']:.4f} aux={rec['aux_ce']:.3f} gnorm={rec['grad_norm']:.2f} ({dt:.0f}s)", flush=True)

        if step % args.eval_every == 0 or step == end_step:
            vm = evaluate_val(lm, b15, tok, val_items, lat_map, spk_map, device, bsz=args.batch_size)
            print(f"  [VAL step={step}] clean_gain={vm['val_clean_gain']:+.4f} ({vm['val_clean_mse_a1']:.4f}/{vm['val_clean_mse_a0']:.4f}) | "
                  f"noisy_gain={vm['val_noisy_gain']:+.4f} ({vm['val_noisy_mse_a1']:.4f}/{vm['val_noisy_mse_a0']:.4f}) | "
                  f"stop={vm['val_stop_bce_a1']:.4f} | e_norm(neu/exp)={vm['e_norm_neutral']:.2f}/{vm['e_norm_expressive']:.2f} | "
                  f"bias_free_ratio={vm['bias_free_ratio_hap_vs_def']:.2f} | ex5={vm['val_expresso_5cls_acc']:.3f} "
                  f"p_exp={vm['val_parler_exp_acc']:.3f} p_spd={vm['val_parler_spd_acc']:.3f} "
                  f"grl_4exp={vm['val_grl_spk_acc_4exp_chance25pct']:.3f} | |g|={vm['gamma_abs_exp']:.3f} |b|={vm['beta_abs_exp']:.3f} |fd|={vm['flow_delta_abs_exp']:.3f}", flush=True)
            is_best = vm["val_noisy_gain"] < best_val_noisy_gain
            if is_best:
                best_val_noisy_gain = vm["val_noisy_gain"]
            ckpt = {
                "step": step,
                "cfg": b15_cfg.to_dict(),
                "b15_state": b15.state_dict(),
                "opt_state": opt.state_dict(),
                "best_val_noisy_gain": best_val_noisy_gain,
                "val_metrics": vm,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            }
            torch.save(ckpt, args.out_dir / "last.pt")
            if step in (1000, 3000, 6000):
                torch.save(ckpt, args.out_dir / f"ckpt_step{step}.pt")
            if is_best:
                torch.save(ckpt, args.out_dir / "best.pt")
                print(f"  [CKPT] New best val_noisy_gain={best_val_noisy_gain:+.5f} -> {args.out_dir / 'best.pt'}", flush=True)

    print(f"[Route B Stage B1.5] Reached step {end_step}/{args.total_steps} in {time.perf_counter()-t_tr0:.1f}s | best_val_noisy_gain={best_val_noisy_gain:+.5f}", flush=True)


if __name__ == "__main__":
    main()
