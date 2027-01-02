"""Route B Stage B1 Trainer: Frozen-MoT Zero-Init 8-Layer SALN + GRL Disentangled Acoustic Style Controller.

Hard invariants verified programmatically at startup:
  1. 100% Frozen Base: ALL parameters of locked 2.1b LM have requires_grad == False (non_b1_trainable == 0).
  2. Strictly Speaker-Disjoint: ZERO speaker intersection between training pool and held-out dev200 | test300.
  3. Step-0 Exact Zero-Init & alpha=0 Bit-Exact Equivalence verified on GPU before step 1.
  4. Per-Frame AR SALN Injection: train_pos_mask modulates all target prediction frames [sp_pre-1 : sp_pre+T_tgt].
"""
from __future__ import annotations

import argparse
import gc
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
from mot_speech.llm.prosody_saln import DEFAULT_GOLDEN_LAYERS, StageB1Config, StageB1Model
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
    if z.shape[0] <= max_frames:
        return z
    return z[:max_frames]


class MixedStyleSampler:
    """Balanced anti-shortcut sampler: 40% Expresso 5-safe cross-style + 45% Parler cross-prosody + 15% Neutral replay."""

    def __init__(
        self,
        ex_by_spk_style: dict[str, dict[str, list[dict]]],
        parler_by_spk: dict[str, dict[str, list[dict]]],
        lat_map: dict[str, torch.Tensor],
        spk_map: dict[str, torch.Tensor],
        spk_to_idx: dict[str, int],
        parler_tags: dict[str, dict],
        seed: int = 42,
    ):
        self.ex_by_spk_style = ex_by_spk_style
        self.ex_spks = sorted(ex_by_spk_style.keys())
        self.parler_by_spk = parler_by_spk
        self.parler_spks_ext = sorted([s for s, m in parler_by_spk.items() if len(m["extreme"]) >= 1 and len(m["all"]) >= 2])
        self.parler_spks_neu = sorted([s for s, m in parler_by_spk.items() if len(m["moderate"]) >= 2])
        self.lat_map = lat_map
        self.spk_map = spk_map
        self.spk_to_idx = spk_to_idx
        self.parler_tags = parler_tags
        self.rng = random.Random(seed)
        # Expressive Expresso weights: downweight default slightly (12%) so 88% of Expresso pairs are cross-style!
        self.ex_style_choices = ["default", "happy", "confused", "enunciated", "emphasis"]
        self.ex_style_weights = [0.12, 0.22, 0.22, 0.22, 0.22]

    def sample_one(self) -> dict:
        u = self.rng.random()
        if u < 0.40 and self.ex_spks:
            # Expresso cross-style: ALWAYS neutral 'default' prompt -> 5-safe style target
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
                "spk_idx": self.spk_to_idx[f"exp_{sid}"],
                "ex_label": STYLE_TO_ID[st],
                "p_exp": -1, "p_spd": -1, "p_pit": -1,
            }
        elif u < 0.85 and self.parler_spks_ext:
            # Parler cross-prosody: pick moderate/different-prosody prompt -> extreme prosody target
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
                "spk_idx": self.spk_to_idx[f"lib_{sid}"],
                "ex_label": -1,
                "p_exp": EXP_MAP.get(tg.get("speech_monotony", ""), -1),
                "p_spd": SPD_MAP.get(tg.get("speaking_rate", ""), -1),
                "p_pit": PIT_MAP.get(tg.get("pitch", ""), -1),
            }
        else:
            # Neutral identity replay (moderate prompt -> moderate target)
            sid = self.rng.choice(self.parler_spks_neu)
            pool = self.parler_by_spk[sid]["moderate"]
            pu, tu = self.rng.sample(pool, 2)
            tg = self.parler_tags.get(tu["utt_id"], {})
            return {
                "domain": "neutral",
                "prompt_u": pu,
                "target_u": tu,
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
    spk_idxs, ex_labels, p_exps, p_spds, p_pits = [], [], [], [], []

    for it in items:
        pu, tu = it["prompt_u"], it["target_u"]
        cid, uid = tokenize_text_pair(tok, clean_text(pu["text"]), clean_text(tu["text"]), device)
        cond_ids.append(cid)
        uncond_ids.append(uid)
        pz = crop_latent(lat_map[pu["utt_id"]].float(), max_prompt_frames)
        tz = crop_latent(lat_map[tu["utt_id"]].float(), max_target_frames)
        p_list.append(pz)
        t_list.append(tz)
        spk_list.append(spk_map[pu["utt_id"]].float().reshape(-1))
        spk_idxs.append(it["spk_idx"])
        ex_labels.append(it["ex_label"])
        p_exps.append(it["p_exp"])
        p_spds.append(it["p_spd"])
        p_pits.append(it["p_pit"])

    max_p = max(x.shape[0] for x in p_list)
    max_t = max(x.shape[0] for x in t_list)
    p_pad = torch.zeros((bsz, max_p, 128), device=device, dtype=torch.float32)
    t_pad = torch.zeros((bsz, max_t, 128), device=device, dtype=torch.float32)
    p_lens = torch.tensor([x.shape[0] for x in p_list], device=device, dtype=torch.long)
    t_lens = torch.tensor([x.shape[0] for x in t_list], device=device, dtype=torch.long)
    for i in range(bsz):
        p_pad[i, : p_list[i].shape[0]] = p_list[i].to(device)
        t_pad[i, : t_list[i].shape[0]] = t_list[i].to(device)

    # Build exact per-sample target speech prediction mask for SALN hooks in W_speech!
    # speech_seq[i] = [start_speech, (speaker_prefix), prompt_z[0..p_len-1], target_z[0..t_len-1]]
    extra_pre = 2 if has_spk_prefix else 1
    sp_pre_lens = [extra_pre + int(p_lens[i].item()) for i in range(bsz)]
    max_s = max(sp_pre_lens[i] + int(t_lens[i].item()) for i in range(bsz))
    saln_pos_mask = torch.zeros((bsz, max_s, 1), device=device, dtype=torch.float32)
    for i in range(bsz):
        start_pos = sp_pre_lens[i] - 1
        end_pos = sp_pre_lens[i] + int(t_lens[i].item())
        saln_pos_mask[i, start_pos:end_pos, 0] = 1.0

    return {
        "cond_ids": tuple(cond_ids),
        "uncond_ids": tuple(uncond_ids),
        "prompt_z": p_pad,
        "prompt_lengths": p_lens,
        "target_z": t_pad,
        "target_lengths": t_lens,
        "speaker_emb": torch.stack(spk_list, dim=0).to(device),
        "saln_pos_mask": saln_pos_mask,
        "spk_idx": torch.tensor(spk_idxs, device=device, dtype=torch.long),
        "ex_label": torch.tensor(ex_labels, device=device, dtype=torch.long),
        "p_exp": torch.tensor(p_exps, device=device, dtype=torch.long),
        "p_spd": torch.tensor(p_spds, device=device, dtype=torch.long),
        "p_pit": torch.tensor(p_pits, device=device, dtype=torch.long),
    }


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
    b1: StageB1Model,
    tok,
    val_items: list[dict],
    lat_map: dict[str, torch.Tensor],
    spk_map: dict[str, torch.Tensor],
    device: torch.device,
    bsz: int = 8,
) -> dict:
    lm.eval()
    b1.eval()
    tot_mse_a1, tot_mse_a0, tot_stop_a1, tot_stop_a0 = 0.0, 0.0, 0.0, 0.0
    ex_cor, ex_cnt, pexp_cor, pexp_cnt, pspd_cor, pspd_cnt, spk_cor, spk_cnt = 0, 0, 0, 0, 0, 0, 0, 0
    g_mags, b_mags = [], []
    n_batches = 0

    for st in range(0, len(val_items), bsz):
        chunk = val_items[st : st + bsz]
        batch = build_batch(chunk, tok, lat_map, spk_map, device, has_spk_prefix=(lm.speaker_prefix_mlp is not None))
        tz_norm = lm.norm_z(batch["target_z"])
        e_style, _ = b1.style_encoder(tz_norm, batch["target_lengths"], crop_for_anti_shortcut=False)
        params, _ = b1.saln.compute_all_params(e_style)
        for g, b in params.values():
            g_mags.append(float(g.abs().mean().item()))
            b_mags.append(float(b.abs().mean().item()))

        aux = b1.aux_heads(e_style, grl_lambda=0.0)
        _, a_ex, c_ex = masked_ce(aux["expresso_logits"], batch["ex_label"])
        _, a_pe, c_pe = masked_ce(aux["parler_exp_logits"], batch["p_exp"])
        _, a_ps, c_ps = masked_ce(aux["parler_spd_logits"], batch["p_spd"])
        _, a_sp, c_sp = masked_ce(aux["spk_logits"], batch["spk_idx"])
        ex_cor += a_ex * c_ex; ex_cnt += c_ex
        pexp_cor += a_pe * c_pe; pexp_cnt += c_pe
        pspd_cor += a_ps * c_ps; pspd_cnt += c_ps
        spk_cor += a_sp * c_sp; spk_cnt += c_sp

        # Fixed RNG seed for apples-to-apples alpha=1.0 vs alpha=0.0 val_flow_mse!
        torch.manual_seed(1234 + n_batches)
        with b1.saln.apply_to_lm(lm, None, alpha=1.0, mode="train", train_pos_mask=batch["saln_pos_mask"], precomputed_params=params):
            out1 = lm(
                batch["cond_ids"], batch["uncond_ids"], batch["prompt_z"], batch["prompt_lengths"],
                batch["target_z"], batch["target_lengths"], speaker_emb=batch["speaker_emb"], apply_hist_noise=False,
            )
        torch.manual_seed(1234 + n_batches)
        out0 = lm(
            batch["cond_ids"], batch["uncond_ids"], batch["prompt_z"], batch["prompt_lengths"],
            batch["target_z"], batch["target_lengths"], speaker_emb=batch["speaker_emb"], apply_hist_noise=False,
        )
        tot_mse_a1 += float(out1["flow_mse"].item())
        tot_mse_a0 += float(out0["flow_mse"].item())
        tot_stop_a1 += float(out1["stop_bce"].item())
        tot_stop_a0 += float(out0["stop_bce"].item())
        n_batches += 1

    b1.train()
    return {
        "val_flow_mse_a1": round(tot_mse_a1 / max(1, n_batches), 5),
        "val_flow_mse_a0": round(tot_mse_a0 / max(1, n_batches), 5),
        "val_mse_gain_a1_minus_a0": round((tot_mse_a1 - tot_mse_a0) / max(1, n_batches), 5),
        "val_stop_bce_a1": round(tot_stop_a1 / max(1, n_batches), 5),
        "val_stop_bce_a0": round(tot_stop_a0 / max(1, n_batches), 5),
        "val_expresso_5cls_acc": round(ex_cor / max(1, ex_cnt), 4),
        "val_parler_exp_acc": round(pexp_cor / max(1, pexp_cnt), 4),
        "val_parler_spd_acc": round(pspd_cor / max(1, pspd_cnt), 4),
        "val_grl_spk_acc": round(spk_cor / max(1, spk_cnt), 4),
        "gamma_abs_mean": round(float(np.mean(g_mags)), 5),
        "beta_abs_mean": round(float(np.mean(b_mags)), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=6000, help="Optimizer steps (eff_bs = batch_size * grad_accum)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--grl-max", type=float, default=0.5, help="Set 0.0 for w/o GRL ablation")
    ap.add_argument("--grl-weight", type=float, default=0.10)
    ap.add_argument("--aux-weight", type=float, default=0.15)
    ap.add_argument("--saln-reg-weight", type=float, default=1e-4)
    ap.add_argument("--style-drop-prob", type=float, default=0.10)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="Fast 5-step GPU 1 dry-run")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 5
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
    print(f"[Route B Stage B1] device={device} steps={args.steps} eff_bs={args.batch_size*args.grad_accum} grl_max={args.grl_max} smoke={args.smoke}", flush=True)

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

    # Load LibriTTS manifests (100h + 360h; smoke uses 100h for instant startup)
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

    # Carve out 3% of train speakers strictly for internal Parler val
    all_lib_spks = sorted(lib_by_spk.keys())
    rng_split = random.Random(123)
    rng_split.shuffle(all_lib_spks)
    n_val_spks = max(4, int(round(0.03 * len(all_lib_spks))))
    val_lib_spks = set(all_lib_spks[:n_val_spks])
    tr_lib_spks = set(all_lib_spks[n_val_spks:])

    def bucket_parler(spks_set: set[str]) -> dict[str, dict[str, list[dict]]]:
        out: dict[str, dict[str, list[dict]]] = {}
        for sid in sorted(spks_set):
            ext_u, mod_u, all_u = [], [], []
            for u in lib_by_spk[sid]:
                tg = parler_tags.get(u["utt_id"])
                if not tg:
                    continue
                all_u.append(u)
                is_ext = (
                    tg.get("speech_monotony") in ("very expressive", "quite expressive", "slightly expressive", "very monotone")
                    or tg.get("speaking_rate") in ("very fast", "quite fast", "very slowly", "quite slowly", "slightly slowly")
                    or tg.get("pitch") in ("very high pitch", "quite high pitch", "very low pitch", "quite low pitch")
                )
                is_mod = (
                    tg.get("speaking_rate") in ("moderate speed", "slightly fast")
                    and tg.get("speech_monotony") in ("moderate intonation", "slightly monotone", "quite monotone")
                )
                if is_ext:
                    ext_u.append(u)
                if is_mod:
                    mod_u.append(u)
            if len(all_u) >= 2:
                out[sid] = {"extreme": ext_u, "moderate": mod_u if len(mod_u) >= 2 else all_u, "all": all_u}
        return out

    parler_tr = bucket_parler(tr_lib_spks)
    parler_val = bucket_parler(val_lib_spks)

    # Expresso 5 A1-safe styles (train + official expresso_dev)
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

    # Speaker index map for GRL adversary
    spk_keys = sorted([f"lib_{s}" for s in parler_tr.keys()] + [f"exp_{s}" for s in ex_tr.keys()])
    spk_to_idx = {k: i for i, k in enumerate(spk_keys)}
    print(f"[Data] Disjoint PASSED (0 overlap with dev200|test300). Train spks: lib={len(parler_tr)} + exp={len(ex_tr)} = {len(spk_to_idx)} | Val lib spks={len(parler_val)}", flush=True)

    # Build fixed validation item list (expresso_dev 5-safe cross-style + held-out Parler extreme)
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
                    "spk_idx": spk_to_idx.get(f"exp_{sid}", -1),
                    "ex_label": STYLE_TO_ID[st], "p_exp": -1, "p_spd": -1, "p_pit": -1,
                })
    n_val_par = 4 if args.smoke else 120
    for sid in sorted(parler_val.keys()):
        exts = parler_val[sid]["extreme"]
        mods = parler_val[sid]["moderate"]
        if not exts or len(mods) < 2:
            continue
        for tu in exts[:4]:
            pu = mods[0] if mods[0]["utt_id"] != tu["utt_id"] else mods[1]
            tg = parler_tags.get(tu["utt_id"], {})
            val_items.append({
                "domain": "parler", "prompt_u": pu, "target_u": tu,
                "spk_idx": -1, "ex_label": -1,
                "p_exp": EXP_MAP.get(tg.get("speech_monotony", ""), -1),
                "p_spd": SPD_MAP.get(tg.get("speaking_rate", ""), -1),
                "p_pit": PIT_MAP.get(tg.get("pitch", ""), -1),
            })
            if len(val_items) >= (12 if args.smoke else 240):
                break
        if len(val_items) >= (12 if args.smoke else 240):
            break
    print(f"[Val] Fixed val set: n={len(val_items)} pairs (Expresso dev + held-out Parler spks)", flush=True)

    # ---- 2. Load Locked 2.1b LM (100% FROZEN) + Init Stage B1 Model ----
    lm, tok = load_mot_lm_from_ckpt(str(LM_CKPT), str(QWEN_DIR), str(device), "fp32")
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    # CRITICAL: allow autograd graph through frozen W_speech so gradients flow INTO trainable SALN hooks!
    lm.cfg.freeze_lm = False
    lm.cfg.stop_loss_weight = 0.2
    lm.cfg.flow_mult = 4
    lm.cfg.flow_cos_weight = 0.1
    lm.cfg.cfg_text_drop_prob = 0.1
    lm.set_text_lora_enabled(True)

    non_b1_trainable = sum(p.numel() for p in lm.parameters() if p.requires_grad)
    assert non_b1_trainable == 0, f"Base 2.1b MUST be 100% frozen, got {non_b1_trainable}!"

    b1_cfg = StageB1Config(
        golden_layers=DEFAULT_GOLDEN_LAYERS,
        latent_dim=128,
        hidden_dim=int(lm.speech_decoder.config.hidden_size),
        style_dim=64,
        enc_dim=256,
        num_gst_tokens=16,
        num_gst_heads=4,
        saln_hidden=256,
        gamma_bound=0.5,
        n_speakers=len(spk_to_idx),
    )
    b1 = StageB1Model(b1_cfg).to(device)
    print(f"[Model] Base 2.1b trainable={non_b1_trainable} (100% FROZEN) | StageB1 params={b1.param_counts()}", flush=True)

    # ---- 3. Pre-Training Bit-Exact Gate (Step-0 Zero-Init & alpha=0.0) ----
    b1.eval()
    gate_batch = build_batch(val_items[:2], tok, lat_map, spk_map, device, has_spk_prefix=(lm.speaker_prefix_mlp is not None))
    with torch.no_grad():
        torch.manual_seed(999)
        o_base = lm(gate_batch["cond_ids"], gate_batch["uncond_ids"], gate_batch["prompt_z"], gate_batch["prompt_lengths"],
                    gate_batch["target_z"], gate_batch["target_lengths"], speaker_emb=gate_batch["speaker_emb"], apply_hist_noise=False)
        e0, _ = b1.style_encoder(lm.norm_z(gate_batch["target_z"]), gate_batch["target_lengths"])
        torch.manual_seed(999)
        with b1.saln.apply_to_lm(lm, e0, alpha=0.0, mode="train", train_pos_mask=gate_batch["saln_pos_mask"]):
            o_a0 = lm(gate_batch["cond_ids"], gate_batch["uncond_ids"], gate_batch["prompt_z"], gate_batch["prompt_lengths"],
                      gate_batch["target_z"], gate_batch["target_lengths"], speaker_emb=gate_batch["speaker_emb"], apply_hist_noise=False)
        torch.manual_seed(999)
        with b1.saln.apply_to_lm(lm, e0, alpha=1.0, mode="train", train_pos_mask=gate_batch["saln_pos_mask"]):
            o_s0 = lm(gate_batch["cond_ids"], gate_batch["uncond_ids"], gate_batch["prompt_z"], gate_batch["prompt_lengths"],
                      gate_batch["target_z"], gate_batch["target_lengths"], speaker_emb=gate_batch["speaker_emb"], apply_hist_noise=False)
    diff_a0 = abs(float(o_base["flow_mse"].item() - o_a0["flow_mse"].item()))
    diff_s0 = abs(float(o_base["flow_mse"].item() - o_s0["flow_mse"].item()))
    print(f"[Gate] Step-0 Bit-Exact Check: diff(alpha=0.0)={diff_a0:.3e} | diff(step0_zero_init, alpha=1.0)={diff_s0:.3e}", flush=True)
    assert diff_a0 == 0.0 and diff_s0 == 0.0, f"Step-0 bit-exact failed: {diff_a0}, {diff_s0}"

    # ---- 4. Optimizer, Scheduler & Sampler ----
    opt = torch.optim.AdamW(b1.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-2)
    sampler = MixedStyleSampler(ex_tr, parler_tr, lat_map, spk_map, spk_to_idx, parler_tags, seed=args.seed)

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    def grl_lambda_at(step: int) -> float:
        if args.grl_max <= 0.0:
            return 0.0
        # Ganin smooth ramp over first 25% of training
        p = min(1.0, float(step) / float(max(1, int(0.25 * args.steps))))
        return float(args.grl_max * (2.0 / (1.0 + math.exp(-5.0 * p)) - 1.0))

    # Step-0 validation baseline
    v0 = evaluate_val(lm, b1, tok, val_items, lat_map, spk_map, device, bsz=args.batch_size)
    print(f"[Val step=0] {json.dumps(v0)}", flush=True)

    best_val_mse = float("inf")
    log_path = args.out_dir / "train_log.jsonl"
    t_tr0 = time.perf_counter()
    b1.train()

    for step in range(1, args.steps + 1):
        cur_lr = lr_at(step - 1)
        cur_grl = grl_lambda_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        acc_metrics = defaultdict(float)

        for _ in range(args.grad_accum):
            items = [sampler.sample_one() for _ in range(args.batch_size)]
            batch = build_batch(items, tok, lat_map, spk_map, device, has_spk_prefix=(lm.speaker_prefix_mlp is not None))
            tz_norm = lm.norm_z(batch["target_z"])
            e_style, _ = b1.style_encoder(tz_norm, batch["target_lengths"], crop_for_anti_shortcut=True)

            # Style dropout (10%): replace e_style with zero vector so e=0 maps to neutral
            if args.style_drop_prob > 0:
                drop_m = (torch.rand(e_style.shape[0], 1, device=device) < args.style_drop_prob).to(e_style.dtype)
                e_in = e_style * (1.0 - drop_m)
            else:
                e_in = e_style

            params, saln_reg = b1.saln.compute_all_params(e_in)
            with b1.saln.apply_to_lm(lm, None, alpha=1.0, mode="train", train_pos_mask=batch["saln_pos_mask"], precomputed_params=params):
                # Keep lm.training=True so cfg_text_drop_prob & flow_mult=4 are active, while all 2.1b params are frozen
                lm.training = True
                lm_out = lm(
                    batch["cond_ids"], batch["uncond_ids"], batch["prompt_z"], batch["prompt_lengths"],
                    batch["target_z"], batch["target_lengths"], speaker_emb=batch["speaker_emb"], apply_hist_noise=False,
                )
                lm.training = False

            aux = b1.aux_heads(e_style, grl_lambda=cur_grl)
            l_ex, _, _ = masked_ce(aux["expresso_logits"], batch["ex_label"])
            l_pe, _, _ = masked_ce(aux["parler_exp_logits"], batch["p_exp"])
            l_ps, _, _ = masked_ce(aux["parler_spd_logits"], batch["p_spd"])
            l_pp, _, _ = masked_ce(aux["parler_pit_logits"], batch["p_pit"])
            l_aux = l_ex + (l_pe + l_ps + l_pp) / 3.0
            l_spk, _, _ = masked_ce(aux["spk_logits"], batch["spk_idx"])

            loss = lm_out["loss"] + args.aux_weight * l_aux + args.grl_weight * l_spk + args.saln_reg_weight * saln_reg
            (loss / float(args.grad_accum)).backward()

            acc_metrics["loss"] += float(loss.item()) / args.grad_accum
            acc_metrics["flow_mse"] += float(lm_out["flow_mse"].item()) / args.grad_accum
            acc_metrics["stop_bce"] += float(lm_out["stop_bce"].item()) / args.grad_accum
            acc_metrics["aux_ce"] += float(l_aux.item()) / args.grad_accum
            acc_metrics["grl_spk_ce"] += float(l_spk.item()) / args.grad_accum
            acc_metrics["saln_reg"] += float(saln_reg.item()) / args.grad_accum

        # Verify on step 1 that SALN & StyleEncoder received non-zero gradients and 2.1b received ZERO!
        if step == 1:
            saln_gn = sum(float(p.grad.norm().item()) for p in b1.saln.parameters() if p.grad is not None)
            enc_gn = sum(float(p.grad.norm().item()) for p in b1.style_encoder.parameters() if p.grad is not None)
            base_gn = sum(1 for p in lm.parameters() if p.grad is not None)
            print(f"[Grad Check step=1] saln_grad_norm={saln_gn:.4f} | style_enc_grad_norm={enc_gn:.4f} | base_21b_grads={base_gn}", flush=True)
            assert saln_gn > 0.0 and enc_gn > 0.0 and base_gn == 0, f"Grad check failed: saln={saln_gn}, enc={enc_gn}, base={base_gn}"

        grad_norm = float(torch.nn.utils.clip_grad_norm_(b1.parameters(), 1.0).item())
        opt.step()

        if step % args.log_every == 0 or step == 1:
            dt = time.perf_counter() - t_tr0
            rec = {
                "step": step, "lr": round(cur_lr, 6), "grl_lam": round(cur_grl, 4),
                "grad_norm": round(grad_norm, 3), "elapsed_sec": round(dt, 1),
                **{k: round(v, 5) for k, v in acc_metrics.items()},
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[step {step:5d}/{args.steps}] loss={rec['loss']:.4f} mse={rec['flow_mse']:.4f} stop={rec['stop_bce']:.4f} "
                  f"aux={rec['aux_ce']:.3f} spk_ce={rec['grl_spk_ce']:.3f} gnorm={rec['grad_norm']:.2f} lr={cur_lr:.2e} grl={cur_grl:.2f} ({dt:.0f}s)", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_val(lm, b1, tok, val_items, lat_map, spk_map, device, bsz=args.batch_size)
            print(f"  [VAL step={step}] mse(a1/a0)={vm['val_flow_mse_a1']:.4f}/{vm['val_flow_mse_a0']:.4f} (gain={vm['val_mse_gain_a1_minus_a0']:+.4f}) | "
                  f"stop={vm['val_stop_bce_a1']:.4f} | ex5_acc={vm['val_expresso_5cls_acc']:.3f} | p_exp={vm['val_parler_exp_acc']:.3f} | "
                  f"p_spd={vm['val_parler_spd_acc']:.3f} | grl_spk_acc={vm['val_grl_spk_acc']:.4f} | |g|={vm['gamma_abs_mean']:.4f} |b|={vm['beta_abs_mean']:.4f}", flush=True)
            ckpt = {
                "step": step,
                "cfg": b1_cfg.to_dict(),
                "b1_state": b1.state_dict(),
                "val_metrics": vm,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            }
            torch.save(ckpt, args.out_dir / "last.pt")
            if vm["val_flow_mse_a1"] < best_val_mse:
                best_val_mse = vm["val_flow_mse_a1"]
                torch.save(ckpt, args.out_dir / "best.pt")
                print(f"  [CKPT] New best val_flow_mse_a1={best_val_mse:.5f} -> {args.out_dir / 'best.pt'}", flush=True)

    print(f"[Route B Stage B1] Training COMPLETE in {time.perf_counter()-t_tr0:.1f}s | best_val_mse={best_val_mse:.5f}", flush=True)


if __name__ == "__main__":
    main()
