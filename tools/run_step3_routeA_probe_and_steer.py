"""Step 3 (Route A): Full-Layer L0-L23 Linear Probe + Speaker-Disjoint Orthogonal Steering.

Scope (per v2 plan & 1346 review):
  - Goal 1: Empirically discover the true emotion/prosody golden layers of our 511h-trained
    2.1b W_speech (L0-L23 self_attn.o_proj) via speaker-grouped Parler probes & LOSO Expresso probes.
  - Goal 2: Measure the zero-training speaker-orthogonal activation steering alpha curve
    (F0_std, F0_mean, RMS_dB, WPS, WER, CAM++, blind WavLM SIM-o, L22-L23 attention entropy)
    as the baseline/ceiling map for Route B (NOT attempting full 8-style coverage or sad/whisper/laughing).
  - Strictly speaker-disjoint: programmatically asserts ZERO speaker overlap between
    train_100h (probe + U_spk speaker subspace) and held-out dev200 (35 spks) | test300 (36 spks).
  - Strictly verifies empirical alpha=0.0 bit-exact equivalence (max_abs_diff == 0.0).
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS, PromptCache
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.eval_asr_wer import transcribe_batch_faster_whisper
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_phase4_2_llm_probes import (
    ADAPTER_CKPT,
    CV2_DIR,
    DEV200_JSON,
    DEV200_LAT,
    DEV200_SPK,
    EXPRESSO_DEV,
    LM_CKPT,
    MIMI_DIR,
    QWEN_DIR,
    ROOT,
    SR,
    VAE128_CKPT,
    extract_prosody_features,
    load_wav_1d,
    score_wer_list,
)

TEST300_JSON = ROOT / "runs/mot-v1/benchmarks/test300.json"
TRAIN100_JSON = ROOT / "runs/mot-v1/manifests/train_100h_orig.json"
LAT100_PT = ROOT / "runs/mimi-vae/latents-128d-v1/latents_100h.pt"
SPK511_PT = ROOT / "runs/mot-v1/aux/train_511h/speaker_embeddings.pt"
PARLER_TAGS_JSON = ROOT / "runs/mot-v1/manifests/libritts_parler_prosody_tags.json"
EXPRESSO_TRAIN_JSON = ROOT / "runs/mot-v1/manifests/phase1_expresso_train.json"
EXPRESSO_SPK_PT = ROOT / "runs/mot-v1/manifests/spk_expresso.pt"

SAFE_5_STYLES = ["default", "happy", "confused", "enunciated", "emphasis"]
ALL_8_STYLES = ["default", "happy", "confused", "enunciated", "emphasis", "sad", "whisper", "laughing"]


def clean_text_no_tags(text: str) -> str:
    import re
    s = re.sub(r"<[^>]+>", " ", text)
    s = s.replace("*", "")
    return " ".join(s.split()).strip()


def wps_from_text_dur(text: str, dur_sec: float) -> float:
    n_words = max(1, len(clean_text_no_tags(text).split()))
    return float(n_words) / max(dur_sec, 0.1)


def roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def ridge_binary_group_cv(X: np.ndarray, y: np.ndarray, groups: list[str], n_folds: int = 5, lam: float = 10.0) -> tuple[float, float]:
    """L2-regularized closed-form linear probe with speaker-grouped CV (zero sklearn dependency)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    uniq_g = sorted(set(groups))
    k = min(n_folds, len(uniq_g))
    if k < 2:
        return 0.5, 0.5
    g_to_fold = {g: i % k for i, g in enumerate(uniq_g)}
    fold_ids = np.array([g_to_fold[g] for g in groups], dtype=np.int64)

    oof = np.zeros(len(y), dtype=np.float64)
    valid_mask = np.zeros(len(y), dtype=bool)
    for f in range(k):
        tr = fold_ids != f
        te = fold_ids == f
        if tr.sum() < 2 or te.sum() == 0 or len(set(y[tr].tolist())) < 2:
            continue
        Xtr, ytr = X[tr], (y[tr] * 2.0 - 1.0)
        Xte = X[te]
        mu = Xtr.mean(axis=0, keepdims=True)
        std = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr_n = (Xtr - mu) / std
        Xte_n = (Xte - mu) / std
        # Dual ridge when N < D for speed
        n_tr, d = Xtr_n.shape
        if n_tr < d:
            K_mat = Xtr_n @ Xtr_n.T + lam * np.eye(n_tr)
            alpha = np.linalg.solve(K_mat, ytr)
            preds = (Xte_n @ Xtr_n.T) @ alpha
        else:
            A = Xtr_n.T @ Xtr_n + lam * np.eye(d)
            w = np.linalg.solve(A, Xtr_n.T @ ytr)
            preds = Xte_n @ w
        oof[te] = preds
        valid_mask[te] = True

    if valid_mask.sum() == 0:
        return 0.5, 0.5
    acc = float(np.mean((oof[valid_mask] >= 0.0).astype(np.int64) == y[valid_mask]))
    auc = roc_auc_binary(y[valid_mask], oof[valid_mask])
    return round(acc, 4), round(auc, 4)


def ridge_multiclass_loso(X: np.ndarray, y: np.ndarray, groups: list[str], n_classes: int, lam: float = 20.0) -> float:
    """One-vs-rest L2 Ridge linear probe with Leave-One-Speaker-Out (LOSO) CV."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    uniq_g = sorted(set(groups))
    if len(uniq_g) < 2:
        return 1.0 / max(1, n_classes)
    g_arr = np.array(groups)
    correct, total = 0, 0
    Y_oh = np.eye(n_classes, dtype=np.float64)[y]
    for g in uniq_g:
        tr = g_arr != g
        te = g_arr == g
        if tr.sum() < n_classes or te.sum() == 0:
            continue
        Xtr, Ytr = X[tr], Y_oh[tr]
        Xte = X[te]
        mu = Xtr.mean(axis=0, keepdims=True)
        std = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr_n = (Xtr - mu) / std
        Xte_n = (Xte - mu) / std
        n_tr, d = Xtr_n.shape
        if n_tr < d:
            K_mat = Xtr_n @ Xtr_n.T + lam * np.eye(n_tr)
            A = np.linalg.solve(K_mat, Ytr)
            scores = (Xte_n @ Xtr_n.T) @ A
        else:
            M = Xtr_n.T @ Xtr_n + lam * np.eye(d)
            W = np.linalg.solve(M, Xtr_n.T @ Ytr)
            scores = Xte_n @ W
        preds = np.argmax(scores, axis=1)
        correct += int(np.sum(preds == y[te]))
        total += int(te.sum())
    return round(float(correct / max(1, total)), 4)


@torch.inference_mode()
def extract_all_layer_o_proj(
    lm,
    tok,
    prompt_text: str,
    target_text: str,
    prompt_z: torch.Tensor,
    target_z: torch.Tensor,
    speaker_emb: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Teacher-forced forward through locked 2.1b W_speech; returns [24, 896] mean-pooled over target speech frames."""
    lm.set_text_lora_enabled(True)
    cid, _ = tokenize_text_pair(tok, prompt_text, target_text, device)
    pz = prompt_z.to(device=device, dtype=torch.float32)
    tz = target_z.to(device=device, dtype=torch.float32)
    spk = lm._prepare_spk(speaker_emb.to(device=device, dtype=torch.float32).unsqueeze(0), 1, device, lm.start_speech.dtype)[0]

    text_kv, text_mask, text_lens = lm._encode_text_kv_left_padded((cid,))
    max_t = int(text_mask.shape[1])
    sp_pre = lm._build_speech_prefix(lm.norm_z(pz), spk)
    t_in = lm.embed_latents(lm.norm_z(tz))
    sp_seq = torch.cat((sp_pre, t_in), dim=0)
    max_s = len(sp_seq)
    q_start = len(sp_pre) - 1
    q_end = len(sp_pre) + tz.shape[0] - 1

    captured: list[torch.Tensor | None] = [None] * len(lm.speech_decoder.layers)
    hooks = []
    for l_idx, layer in enumerate(lm.speech_decoder.layers):
        def _make_hook(idx: int):
            def _fn(_mod, _inp, out):
                # out: [1, max_s, 896]; mean pool over target speech prediction steps q_start:q_end
                captured[idx] = out[0, q_start:q_end, :].float().mean(dim=0).cpu()
            return _fn
        hooks.append(layer.self_attn.o_proj.register_forward_hook(_make_hook(l_idx)))

    try:
        pos_ids = text_lens[:, None] + torch.arange(max_s, device=device, dtype=torch.long)[None, :]
        cache_pos = torch.arange(max_t, max_t + max_s, device=device, dtype=torch.long)
        lm.speech_decoder(
            inputs_embeds=sp_seq.unsqueeze(0),
            attention_mask=torch.ones((1, max_t + max_s), device=device, dtype=torch.long),
            position_ids=pos_ids,
            past_key_values=text_kv,
            cache_position=cache_pos,
            use_cache=True,
        )
    finally:
        for h in hooks:
            h.remove()

    return torch.stack([c for c in captured], dim=0).numpy()  # [24, 896]


@contextlib.contextmanager
def speech_steering_hooks(
    lm,
    layer_vectors: dict[int, torch.Tensor],
    alpha: float,
    *,
    mode: str = "ar",
    tf_q_start: int = 0,
    tf_q_end: int = 0,
):
    """Registers forward hooks on W_speech.layers[l].self_attn.o_proj.

    - If alpha == 0.0: registers NO hooks (or returns untouched output) so alpha=0 is bit-exact.
    - mode == 'ar': in AR prefill (seq_len > 1), steers ONLY last position [-1:] (step 0 prediction),
      leaving prompt_z prefix frames [:-1] untouched; in 1-step decode (seq_len == 1), steers the step.
    - mode == 'tf': in teacher-forced attention entropy pass, steers target slice [tf_q_start:tf_q_end].
    """
    if alpha == 0.0 or not layer_vectors:
        yield
        return
    hooks = []
    for l_idx, vec in layer_vectors.items():
        v_add = (float(alpha) * vec).view(1, 1, -1)

        def _make_hook(va: torch.Tensor):
            def _fn(_mod, _inp, out):
                va_d = va.to(device=out.device, dtype=out.dtype)
                if mode == "ar":
                    if out.shape[1] == 1:
                        return out + va_d
                    out2 = out.clone()
                    out2[:, -1:, :] = out2[:, -1:, :] + va_d
                    return out2
                else:
                    out2 = out.clone()
                    out2[:, tf_q_start:tf_q_end, :] = out2[:, tf_q_start:tf_q_end, :] + va_d
                    return out2
            return _fn

        hooks.append(lm.speech_decoder.layers[l_idx].self_attn.o_proj.register_forward_hook(_make_hook(v_add)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.inference_mode()
def generate_z_steered(
    tts: MoTStreamingTTS,
    prompt_text: str,
    target_text: str,
    prompt_z: torch.Tensor,
    speaker_emb: torch.Tensor,
    device: torch.device,
    layer_vectors: dict[int, torch.Tensor],
    alpha: float,
    *,
    seed: int = 42,
    cfg_scale: float = 2.0,
    nfe: int = 4,
    noise_scale: float = 0.5,
    sway_coef: float = -0.5,
    max_frames: int = 220,
) -> tuple[torch.Tensor, str]:
    cid, uid = tokenize_text_pair(tts.tok, prompt_text, target_text, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    pz_gpu = prompt_z.to(device=device, dtype=torch.float32)
    spk_gpu = speaker_emb.to(device=device, dtype=torch.float32)
    with speech_steering_hooks(tts.lm, layer_vectors, alpha, mode="ar"):
        z_hat, reason, _ = tts.lm.generate_latents(
            cid, uid, pz_gpu,
            speaker_emb=spk_gpu,
            min_frames=4,
            max_frames=max_frames,
            stop_threshold=0.5,
            cfg_scale=cfg_scale,
            nfe=nfe,
            noise_scale=noise_scale,
            sway_coef=sway_coef,
            batch_cfg=True,
            generator=gen,
        )
    return z_hat.float().cpu(), reason


@torch.inference_mode()
def render_from_z(tts: MoTStreamingTTS, pc: PromptCache, z_128: torch.Tensor, device: torch.device, seed: int = 42, nfe: int = 6) -> np.ndarray:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    mel = tts.render_mel_chunk(
        pc, z_128.to(device=device, dtype=torch.float32), 0, n_timesteps=nfe, streaming=True, finalize=True
    )
    wav, _ = tts.hift.inference(speech_feat=mel, cache_source=torch.zeros(1, 1, 0, device=device))
    return wav[0].clamp(-1.0, 1.0).cpu().float().numpy()


@torch.inference_mode()
def measure_attn_entropy_steered(
    lm,
    tok,
    dev_ds: dict,
    latents: dict,
    spks: dict,
    device: torch.device,
    layer_vectors: dict[int, torch.Tensor],
    alpha: float,
    n_samples: int = 10,
) -> dict:
    """Exact verify_2p1b_calib.py L13/L20-L23 speech->text entropy & monotonicity under steering hooks."""
    lm.set_text_lora_enabled(True)
    prev_t = getattr(lm.text_decoder.config, "_attn_implementation", "sdpa")
    prev_s = getattr(lm.speech_decoder.config, "_attn_implementation", "sdpa")
    lm.text_decoder.config._attn_implementation = "eager"
    lm.speech_decoder.config._attn_implementation = "eager"
    n_layers = len(lm.speech_decoder.layers)
    ent_layers = np.zeros(n_layers, dtype=np.float64)
    mono_layers = np.zeros(n_layers, dtype=np.float64)
    cnt = 0

    try:
        for p in dev_ds["pairs"][:n_samples]:
            pu, tu = dev_ds["utterances"][p["prompt_utt_id"]], dev_ds["utterances"][p["target_utt_id"]]
            cond_ids, _ = tokenize_text_pair(tok, pu["text"], tu["text"], device)
            uncond_ids, _ = tokenize_text_pair(tok, pu["text"], "", device)
            pz = latents[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
            tz = latents[p["target_utt_id"]].to(device=device, dtype=torch.float32)
            spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32).unsqueeze(0)

            t_txt_start = int(uncond_ids.numel())
            t_txt_end = int(cond_ids.numel())
            L_tgt_txt = t_txt_end - t_txt_start
            if L_tgt_txt < 4 or tz.shape[0] < 6:
                continue

            text_kv, text_mask, text_lens = lm._encode_text_kv_left_padded((cond_ids,))
            max_t = int(text_mask.shape[1])
            sp_pre = lm._build_speech_prefix(lm.norm_z(pz), lm._prepare_spk(spk, 1, device, torch.float32)[0])
            t_in = lm.embed_latents(lm.norm_z(tz))
            sp_seq = torch.cat((sp_pre, t_in), dim=0)
            max_s = len(sp_seq)
            q_start = len(sp_pre) - 1
            q_end = len(sp_pre) + tz.shape[0] - 1

            pos_ids = text_lens[:, None] + torch.arange(max_s, device=device, dtype=torch.long)[None, :]
            cache_pos = torch.arange(max_t, max_t + max_s, device=device, dtype=torch.long)

            with speech_steering_hooks(lm, layer_vectors, alpha, mode="tf", tf_q_start=q_start, tf_q_end=q_end):
                out = lm.speech_decoder(
                    inputs_embeds=sp_seq.unsqueeze(0),
                    attention_mask=torch.ones((1, max_t + max_s), device=device, dtype=torch.long),
                    position_ids=pos_ids,
                    past_key_values=text_kv,
                    cache_position=cache_pos,
                    output_attentions=True,
                    use_cache=True,
                )

            for l_idx, attn in enumerate(out.attentions):
                a_sub = attn[0, :, q_start:q_end, t_txt_start:t_txt_end]
                a_norm = a_sub / (a_sub.sum(dim=-1, keepdim=True) + 1e-8)
                ent = -(a_norm * (a_norm + 1e-8).log()).sum(dim=-1) / math.log(max(2, L_tgt_txt))
                ent_layers[l_idx] += ent.mean().item()

                pos_idx = torch.arange(L_tgt_txt, device=device, dtype=torch.float32)
                exp_pos = (a_norm.mean(dim=0) * pos_idx[None, :]).sum(dim=-1)
                f_idx = torch.arange(exp_pos.numel(), device=device, dtype=torch.float32)
                if exp_pos.std() > 1e-6:
                    corr = torch.corrcoef(torch.stack((f_idx, exp_pos)))[0, 1].item()
                    mono_layers[l_idx] += corr if not math.isnan(corr) else 0.0
            cnt += 1
    finally:
        lm.text_decoder.config._attn_implementation = prev_t
        lm.speech_decoder.config._attn_implementation = prev_s

    return {
        f"L{l}": {"ent": round(float(ent_layers[l] / max(1, cnt)), 4), "mono": round(float(mono_layers[l] / max(1, cnt)), 4)}
        for l in [13, 20, 21, 22, 23]
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="Fast dry-run on GPU 1")
    args = ap.parse_args()

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Step 3 Route A] device={device} smoke={args.smoke} out_dir={args.out_dir}", flush=True)

    # ---- Strict Speaker-Disjoint Loading & Assertions ----
    dev_ds = json.loads(DEV200_JSON.read_text(encoding="utf-8"))
    test_ds = json.loads(TEST300_JSON.read_text(encoding="utf-8"))
    dev_spks = {str(u["speaker_id"]) for u in dev_ds["utterances"].values()}
    test_spks = {str(u["speaker_id"]) for u in test_ds["utterances"].values()}
    held_out_spks = dev_spks | test_spks
    print(f"[Disjoint Check] held_out: dev200={len(dev_spks)} spks, test300={len(test_spks)} spks, union={len(held_out_spks)}", flush=True)

    t100_ds = json.loads(TRAIN100_JSON.read_text(encoding="utf-8"))["utterances"]
    parler_tags = json.loads(PARLER_TAGS_JSON.read_text(encoding="utf-8"))
    lat100 = torch.load(LAT100_PT, map_location="cpu", weights_only=True)["latents"]
    spk511 = torch.load(SPK511_PT, map_location="cpu", weights_only=True)

    # Filter train_100h utterances strictly disjoint from held_out_spks
    t100_by_spk: dict[str, list[dict]] = defaultdict(list)
    for uid, u in t100_ds.items():
        sid = str(u["speaker_id"])
        if sid in held_out_spks:
            continue
        dur = u["num_samples"] / float(SR)
        if uid in lat100 and uid in spk511 and 2.0 <= dur <= 7.5:
            t100_by_spk[sid].append(u)
    train_spks_used = set(t100_by_spk.keys())
    assert len(train_spks_used & held_out_spks) == 0, "SPEAKER LEAKAGE DETECTED!"
    print(f"[Disjoint Check] PASSED: train_100h pool has {len(train_spks_used)} spks, intersection with dev200|test300 = []", flush=True)

    # Load models
    tts = MoTStreamingTTS(LM_CKPT, ADAPTER_CKPT, QWEN_DIR, CV2_DIR, device=device, max_cache_len=512)
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")

    # ==========================================================================
    # PART 3.1A: Speaker Subspace U_spk (Strictly from train_100h speakers!)
    # ==========================================================================
    print("\n================ PART 3.1A: Speaker Subspace U_spk (train_100h) ================", flush=True)
    cand_spks = sorted([s for s, ul in t100_by_spk.items() if len(ul) >= 5])
    n_uspk_spks = 10 if args.smoke else min(80, len(cand_spks))
    n_utts_per_uspk = 2 if args.smoke else 4
    uspk_pick = cand_spks[:n_uspk_spks]
    assert len(set(uspk_pick) & held_out_spks) == 0, "U_spk SPEAKER LEAKAGE!"

    spk_means_by_layer = []  # [n_spks, 24, 896]
    for sid in uspk_pick:
        ul = sorted(t100_by_spk[sid], key=lambda x: x["utt_id"])
        pu = ul[0]
        feats_s = []
        for tu in ul[1: 1 + n_utts_per_uspk]:
            f = extract_all_layer_o_proj(
                tts.lm, tts.tok, pu["text"], tu["text"],
                lat100[pu["utt_id"]], lat100[tu["utt_id"]], spk511[pu["utt_id"]], device,
            )
            feats_s.append(f)
        spk_means_by_layer.append(np.mean(feats_s, axis=0))
    spk_means_arr = np.stack(spk_means_by_layer, axis=0)  # [S, 24, 896]
    n_layers = spk_means_arr.shape[1]
    k_spk = min(6 if args.smoke else 32, spk_means_arr.shape[0] - 1)
    U_spk_layers = {}
    uspk_var_explained = {}
    for l in range(n_layers):
        M = spk_means_arr[:, l, :] - spk_means_arr[:, l, :].mean(axis=0, keepdims=True)
        _, S_vals, Vt = np.linalg.svd(M, full_matrices=False)
        U_l = Vt[:k_spk].T  # [896, k_spk]
        U_spk_layers[l] = U_l
        tot_var = float(np.sum(S_vals ** 2)) + 1e-12
        uspk_var_explained[l] = round(float(np.sum(S_vals[:k_spk] ** 2) / tot_var), 4)
    print(f"[U_spk] Built from {n_uspk_spks} disjoint train_100h spks x {n_utts_per_uspk} utts (K={k_spk}, L14 var_exp={uspk_var_explained[14]})", flush=True)

    # ==========================================================================
    # PART 3.1B: Parler 3-Axis Prosody Probe across L0-L23 (Speaker-Grouped CV)
    # ==========================================================================
    print("\n================ PART 3.1B: Parler L0-L23 Speaker-Grouped Probes ================", flush=True)
    parler_axes_spec = {
        "expressive_vs_monotone": (
            lambda tg: tg.get("speech_monotony") in ("very expressive", "quite expressive", "slightly expressive"),
            lambda tg: tg.get("speech_monotony") in ("very monotone",),
        ),
        "fast_vs_slow": (
            lambda tg: tg.get("speaking_rate") in ("very fast", "quite fast"),
            lambda tg: tg.get("speaking_rate") in ("very slowly", "quite slowly", "slightly slowly"),
        ),
        "high_vs_low_pitch": (
            lambda tg: tg.get("pitch") in ("very high pitch", "quite high pitch"),
            lambda tg: tg.get("pitch") in ("very low pitch", "quite low pitch"),
        ),
    }
    max_per_class = 12 if args.smoke else 100
    parler_probe_results: dict[str, dict] = {}
    raw_steering_vecs: dict[str, dict[int, np.ndarray]] = {}

    for ax_name, (pos_fn, neg_fn) in parler_axes_spec.items():
        pos_list, neg_list = [], []
        for sid in sorted(t100_by_spk.keys()):
            ul = sorted(t100_by_spk[sid], key=lambda x: x["utt_id"])
            if len(ul) < 2:
                continue
            p_cnt, n_cnt = 0, 0
            for u in ul:
                tg = parler_tags.get(u["utt_id"])
                if not tg:
                    continue
                if pos_fn(tg) and p_cnt < 3:
                    pos_list.append((sid, u, ul))
                    p_cnt += 1
                elif neg_fn(tg) and n_cnt < 3:
                    neg_list.append((sid, u, ul))
                    n_cnt += 1
        # Deterministic subsample balanced across speakers
        rng_p = np.random.default_rng(42)
        if len(pos_list) > max_per_class:
            idx_p = rng_p.choice(len(pos_list), size=max_per_class, replace=False)
            pos_list = [pos_list[int(i)] for i in sorted(idx_p)]
        if len(neg_list) > max_per_class:
            idx_n = rng_p.choice(len(neg_list), size=max_per_class, replace=False)
            neg_list = [neg_list[int(i)] for i in sorted(idx_n)]

        feats_ax, y_ax, g_ax = [], [], []
        for label, lst in [(1, pos_list), (0, neg_list)]:
            for sid, tu, ul in lst:
                pu = ul[0] if ul[0]["utt_id"] != tu["utt_id"] else ul[1]
                f = extract_all_layer_o_proj(
                    tts.lm, tts.tok, pu["text"], tu["text"],
                    lat100[pu["utt_id"]], lat100[tu["utt_id"]], spk511[pu["utt_id"]], device,
                )
                feats_ax.append(f)
                y_ax.append(label)
                g_ax.append(sid)
        X_all = np.stack(feats_ax, axis=0)  # [N, 24, 896]
        y_arr = np.array(y_ax, dtype=np.int64)
        layer_metrics = {}
        raw_steering_vecs[f"parler_{ax_name}"] = {}
        for l in range(n_layers):
            acc, auc = ridge_binary_group_cv(X_all[:, l, :], y_arr, g_ax, n_folds=5)
            mu_pos = X_all[y_arr == 1, l, :].mean(axis=0)
            mu_neg = X_all[y_arr == 0, l, :].mean(axis=0)
            diff_v = (mu_pos - mu_neg).astype(np.float32)
            raw_steering_vecs[f"parler_{ax_name}"][l] = diff_v
            within_std = float(np.sqrt(0.5 * (X_all[y_arr == 1, l, :].var(axis=0).mean() + X_all[y_arr == 0, l, :].var(axis=0).mean())) + 1e-8)
            snr = float(np.linalg.norm(diff_v) / (within_std * math.sqrt(diff_v.shape[0])))
            layer_metrics[f"L{l}"] = {"acc": acc, "auc": auc, "snr": round(snr, 4)}
        parler_probe_results[ax_name] = {
            "n_pos": len(pos_list), "n_neg": len(neg_list), "n_speakers": len(set(g_ax)),
            "layers": layer_metrics,
        }
        best_l = max(range(n_layers), key=lambda l: layer_metrics[f"L{l}"]["auc"])
        print(f"  [Parler {ax_name:24s}] n={len(pos_list)}+{len(neg_list)} ({len(set(g_ax))} spks) | best=L{best_l} (AUC={layer_metrics[f'L{best_l}']['auc']}, acc={layer_metrics[f'L{best_l}']['acc']})", flush=True)

    # Free large train_100h dicts ASAP
    del lat100, spk511, t100_ds, t100_by_spk
    gc.collect()

    # ==========================================================================
    # PART 3.1C: Expresso L0-L23 LOSO Emotion Probe (5 A1-Safe + Full 8 Styles)
    # ==========================================================================
    print("\n================ PART 3.1C: Expresso L0-L23 LOSO Probes ================", flush=True)
    ex_train_u = json.loads(EXPRESSO_TRAIN_JSON.read_text(encoding="utf-8"))["utterances"]
    ex_spk_map = torch.load(EXPRESSO_SPK_PT, map_location="cpu", weights_only=True)
    ex_by_spk_style: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for uid, u in ex_train_u.items():
        if u.get("style") in ALL_8_STYLES and uid in ex_spk_map and 1.8 <= float(u.get("duration", 0.0)) <= 6.5:
            ex_by_spk_style[u["raw_speaker_id"]][u["style"]].append(u)
    ex_spks = sorted(ex_by_spk_style.keys())
    n_ex_per_cell = 2 if args.smoke else 8

    @torch.inference_mode()
    def encode_128d_mu(wav_path: str) -> torch.Tensor:
        w24 = load_wav_1d(wav_path, SR)
        pad_rem = (-w24.shape[0]) % 1920
        w_pad = F.pad(w24, (0, pad_rem)) if pad_rem > 0 else w24
        return vae128.encode(w_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu()

    ex_feats_all, ex_styles_all, ex_spks_all = [], [], []
    # Keep per-(spk, style) activations for within-speaker contrastive vectors
    ex_by_ss_feats: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)

    for sid in ex_spks:
        def_cands = sorted(ex_by_spk_style[sid]["default"], key=lambda x: x["utt_id"])
        if not def_cands:
            continue
        prompt_u = def_cands[0]
        pz = encode_128d_mu(prompt_u["wav_path"])
        pspk = ex_spk_map[prompt_u["utt_id"]]
        for st in ALL_8_STYLES:
            cands = sorted(ex_by_spk_style[sid].get(st, []), key=lambda x: x["utt_id"])
            cands = [u for u in cands if u["utt_id"] != prompt_u["utt_id"]][:n_ex_per_cell]
            for tu in cands:
                tz = encode_128d_mu(tu["wav_path"])
                f = extract_all_layer_o_proj(
                    tts.lm, tts.tok, prompt_u["text"], clean_text_no_tags(tu["text"]),
                    pz, tz, pspk, device,
                )
                ex_feats_all.append(f)
                ex_styles_all.append(st)
                ex_spks_all.append(sid)
                ex_by_ss_feats[(sid, st)].append(f)

    X_ex = np.stack(ex_feats_all, axis=0)  # [N_ex, 24, 896]
    ex_styles_arr = np.array(ex_styles_all)

    # 5-class A1-safe LOSO & 8-class full LOSO & per-style vs default LOSO AUC
    safe5_mask = np.isin(ex_styles_arr, SAFE_5_STYLES)
    y5 = np.array([SAFE_5_STYLES.index(s) for s in ex_styles_arr[safe5_mask]], dtype=np.int64)
    g5 = [ex_spks_all[i] for i in range(len(ex_spks_all)) if safe5_mask[i]]
    y8 = np.array([ALL_8_STYLES.index(s) for s in ex_styles_arr], dtype=np.int64)

    ex_layer_metrics = {}
    for st in ["happy", "confused", "enunciated", "emphasis", "sad", "whisper", "laughing"]:
        raw_steering_vecs[f"expresso_{st}"] = {}

    for l in range(n_layers):
        acc5 = ridge_multiclass_loso(X_ex[safe5_mask, l, :], y5, g5, len(SAFE_5_STYLES))
        acc8 = ridge_multiclass_loso(X_ex[:, l, :], y8, ex_spks_all, len(ALL_8_STYLES))
        per_st_auc = {}
        for st in ["happy", "confused", "enunciated", "emphasis", "sad", "whisper", "laughing"]:
            m_st = np.isin(ex_styles_arr, ["default", st])
            y_bin = (ex_styles_arr[m_st] == st).astype(np.int64)
            g_bin = [ex_spks_all[i] for i in range(len(ex_spks_all)) if m_st[i]]
            _, auc_st = ridge_binary_group_cv(X_ex[m_st, l, :], y_bin, g_bin, n_folds=len(ex_spks))
            per_st_auc[st] = auc_st

            # Within-speaker paired mean difference averaged across speakers (cancels speaker baseline!)
            diffs_spk = []
            for sid in ex_spks:
                if ex_by_ss_feats[(sid, st)] and ex_by_ss_feats[(sid, "default")]:
                    mu_s = np.mean([x[l] for x in ex_by_ss_feats[(sid, st)]], axis=0)
                    mu_d = np.mean([x[l] for x in ex_by_ss_feats[(sid, "default")]], axis=0)
                    diffs_spk.append(mu_s - mu_d)
            raw_steering_vecs[f"expresso_{st}"][l] = np.mean(diffs_spk, axis=0).astype(np.float32)

        ex_layer_metrics[f"L{l}"] = {"loso_5class_acc": acc5, "loso_8class_acc": acc8, "vs_default_auc": per_st_auc}

    best_l_5 = max(range(n_layers), key=lambda l: ex_layer_metrics[f"L{l}"]["loso_5class_acc"])
    best_l_8 = max(range(n_layers), key=lambda l: ex_layer_metrics[f"L{l}"]["loso_8class_acc"])
    print(f"  [Expresso LOSO] n={len(X_ex)} ({len(ex_spks)} spks) | 5-class best=L{best_l_5} (acc={ex_layer_metrics[f'L{best_l_5}']['loso_5class_acc']}) | 8-class best=L{best_l_8} (acc={ex_layer_metrics[f'L{best_l_8}']['loso_8class_acc']})", flush=True)

    # ---- Speaker-Orthogonal Projection & Golden Layer Selection ----
    orth_steering_vecs: dict[str, dict[int, np.ndarray]] = {}
    spk_overlap_report: dict[str, dict[str, float]] = {}
    for vname, lmap in raw_steering_vecs.items():
        orth_steering_vecs[vname] = {}
        spk_overlap_report[vname] = {}
        for l in range(n_layers):
            v = lmap[l].astype(np.float64)
            v_norm = float(np.linalg.norm(v)) + 1e-12
            U = U_spk_layers[l]
            proj = U @ (U.T @ v)
            v_orth = v - proj
            v_orth_norm = float(np.linalg.norm(v_orth)) + 1e-12
            # Preserve original contrastive norm so alpha=1.0 retains physical 1x shift scale
            orth_steering_vecs[vname][l] = (v_orth * (v_norm / v_orth_norm)).astype(np.float32)
            spk_overlap_report[vname][f"L{l}"] = round(float(np.linalg.norm(proj) ** 2 / (v_norm ** 2)), 4)

    # Composite golden layer score across all 24 layers
    layer_composite = []
    for l in range(n_layers):
        auc_exp = parler_probe_results["expressive_vs_monotone"]["layers"][f"L{l}"]["auc"]
        auc_spd = parler_probe_results["fast_vs_slow"]["layers"][f"L{l}"]["auc"]
        acc_ex5 = ex_layer_metrics[f"L{l}"]["loso_5class_acc"]
        auc_hap = ex_layer_metrics[f"L{l}"]["vs_default_auc"]["happy"]
        score = 0.30 * auc_exp + 0.25 * auc_spd + 0.25 * acc_ex5 + 0.20 * auc_hap
        layer_composite.append((l, round(score, 4), auc_exp, auc_spd, acc_ex5, auc_hap, spk_overlap_report["expresso_happy"][f"L{l}"]))

    print("\n[L0-L23 Full-Layer Probe Summary]", flush=True)
    for row in layer_composite:
        l, sc, a_e, a_s, acc5, a_h, ov_h = row
        print(f"  L{l:02d} | comp={sc:.4f} | Parler_exp_AUC={a_e:.4f} | Parler_spd_AUC={a_s:.4f} | Ex5_LOSO={acc5:.4f} | Ex_hap_AUC={a_h:.4f} | spk_ov(hap)={ov_h:.3f}", flush=True)

    # Raw unrestricted top-5 vs mid-to-late (L4..L20) top-2 golden layers (avoiding L0-L3 input & L21-L23 text-align layers)
    top5_all = sorted(layer_composite, key=lambda x: -x[1])[:5]
    mid_cands = [x for x in layer_composite if 4 <= x[0] <= 20]
    golden_layers = sorted([x[0] for x in sorted(mid_cands, key=lambda x: -x[1])[:3]])
    print(f"\n[Golden Layers] Unrestricted Top-5: {[f'L{x[0]}({x[1]})' for x in top5_all]} | Selected Steering Golden Layers (L4-L20): {golden_layers}", flush=True)

    # Save layer probe & steering vectors
    torch.save({
        "golden_layers": golden_layers,
        "raw_steering_vecs": {k: {l: torch.from_numpy(v) for l, v in lm_.items()} for k, lm_ in raw_steering_vecs.items()},
        "orth_steering_vecs": {k: {l: torch.from_numpy(v) for l, v in lm_.items()} for k, lm_ in orth_steering_vecs.items()},
        "U_spk_layers": {l: torch.from_numpy(u.astype(np.float32)) for l, u in U_spk_layers.items()},
    }, args.out_dir / "step3_steering_vectors.pt")

    layer_probe_json = {
        "smoke": args.smoke,
        "disjoint_assertion": {"train_spks": len(train_spks_used), "held_out_spks": len(held_out_spks), "intersection": 0},
        "u_spk_meta": {"n_spks": n_uspk_spks, "n_utts_per_spk": n_utts_per_uspk, "k_spk": k_spk, "var_explained_by_layer": uspk_var_explained},
        "parler_probes": parler_probe_results,
        "expresso_loso_probes": ex_layer_metrics,
        "spk_subspace_overlap_energy": spk_overlap_report,
        "composite_table": [
            {"layer": x[0], "composite": x[1], "parler_exp_auc": x[2], "parler_spd_auc": x[3], "ex5_loso_acc": x[4], "ex_happy_auc": x[5], "happy_spk_overlap": x[6]}
            for x in layer_composite
        ],
        "unrestricted_top5_layers": [x[0] for x in top5_all],
        "selected_golden_layers": golden_layers,
    }
    (args.out_dir / "step3_layer_probe.json").write_text(json.dumps(layer_probe_json, indent=2), encoding="utf-8")

    # Free vae128 before Part 3.2 generation
    del vae128
    gc.collect()
    torch.cuda.empty_cache()

    # ==========================================================================
    # PART 3.2: Empirical alpha=0 Bit-Exact Gate + Orthogonal Steering Sweep (dev200 n=20)
    # ==========================================================================
    print("\n================ PART 3.2: Zero-Training Orthogonal Steering Sweep (dev200) ================", flush=True)
    dev_utts, dev_pairs = dev_ds["utterances"], dev_ds["pairs"]
    dev_lat = torch.load(DEV200_LAT, map_location="cpu", weights_only=True)["latents"]
    dev_spk = torch.load(DEV200_SPK, map_location="cpu", weights_only=True)

    # Pick n=20 diverse unseen dev200 pairs (1 per speaker as far as possible, medium length 8-22 words)
    eval_pairs = []
    seen_eval_spks = set()
    for idx, p in enumerate(dev_pairs):
        tu = dev_utts[p["target_utt_id"]]
        sid = str(tu["speaker_id"])
        n_w = len(clean_text_no_tags(tu["text"]).split())
        if sid in seen_eval_spks or not (7 <= n_w <= 24):
            continue
        seen_eval_spks.add(sid)
        eval_pairs.append((idx, p))
        if len(eval_pairs) >= (2 if args.smoke else 20):
            break
    print(f"[Steering Eval] Selected n={len(eval_pairs)} unseen dev200 pairs across {len(seen_eval_spks)} speakers", flush=True)

    # Precompute PromptCaches & CAM++ reference embeddings
    dev_pcs: dict[int, PromptCache] = {}
    cam_cache: dict[str, torch.Tensor] = {}

    def cam_emb_file(path: str) -> torch.Tensor:
        if path not in cam_cache:
            w = load_wav_1d(path, SR)
            cam_cache[path] = F.normalize(spk_ext.extract_waveform(w.unsqueeze(0), SR).float().reshape(-1), dim=-1)
        return cam_cache[path]

    for idx, p in eval_pairs:
        pu = dev_utts[p["prompt_utt_id"]]
        w24 = load_wav_1d(pu["wav_path"], SR).to(device)
        pm = extract_cosyvoice2_mel(w24.unsqueeze(0)).transpose(1, 2).contiguous()
        dev_pcs[idx] = tts.prepare_prompt(pu["text"], dev_lat[p["prompt_utt_id"]], pm, dev_spk[p["prompt_utt_id"]])

    # Helper to build layer dict on device
    def get_lvecs(key: str, orth: bool = True) -> dict[int, torch.Tensor]:
        src = orth_steering_vecs[key] if orth else raw_steering_vecs[key]
        return {l: torch.from_numpy(src[l]).to(device=device, dtype=torch.float32) for l in golden_layers}

    # --- Empirical alpha=0.0 Bit-Exact Gate ---
    p0_idx, p0 = eval_pairs[0]
    pu0, tu0 = dev_utts[p0["prompt_utt_id"]], dev_utts[p0["target_utt_id"]]
    z_nohook, _ = generate_z_steered(tts, pu0["text"], tu0["text"], dev_lat[p0["prompt_utt_id"]], dev_spk[p0["prompt_utt_id"]], device, {}, 0.0, seed=100)
    z_a0, _ = generate_z_steered(tts, pu0["text"], tu0["text"], dev_lat[p0["prompt_utt_id"]], dev_spk[p0["prompt_utt_id"]], device, get_lvecs("parler_expressive_vs_monotone", True), 0.0, seed=100)
    w_nohook = render_from_z(tts, dev_pcs[p0_idx], z_nohook, device, seed=200, nfe=6)
    w_a0 = render_from_z(tts, dev_pcs[p0_idx], z_a0, device, seed=200, nfe=6)
    z_diff_a0 = float((z_nohook - z_a0).abs().max().item()) if z_nohook.shape == z_a0.shape else float("inf")
    w_diff_a0 = float(np.max(np.abs(w_nohook - w_a0))) if w_nohook.shape == w_a0.shape else float("inf")
    print(f"[Alpha=0 Bit-Exact Gate] z_max_abs_diff={z_diff_a0:.3e} | wav_max_abs_diff={w_diff_a0:.3e}", flush=True)
    assert z_diff_a0 == 0.0 and w_diff_a0 == 0.0, f"Alpha=0 NOT bit-exact: z={z_diff_a0}, wav={w_diff_a0}"

    # Sweep grid (concise in smoke, full in real run)
    if args.smoke:
        sweep_specs = [
            ("baseline_a0.0", "parler_expressive_vs_monotone", True, 0.0),
            ("parler_exp_a+2.0", "parler_expressive_vs_monotone", True, 2.0),
            ("parler_exp_a-1.5", "parler_expressive_vs_monotone", True, -1.5),
            ("parler_fast_a+2.0", "parler_fast_vs_slow", True, 2.0),
            ("expresso_happy_a+2.0", "expresso_happy", True, 2.0),
            ("expresso_happy_raw_a+2.0", "expresso_happy", False, 2.0),
        ]
    else:
        sweep_specs = [
            ("baseline_a0.0", "parler_expressive_vs_monotone", True, 0.0),
            ("parler_exp_a-2.0", "parler_expressive_vs_monotone", True, -2.0),
            ("parler_exp_a+1.0", "parler_expressive_vs_monotone", True, 1.0),
            ("parler_exp_a+2.0", "parler_expressive_vs_monotone", True, 2.0),
            ("parler_exp_a+4.0", "parler_expressive_vs_monotone", True, 4.0),
            ("parler_exp_a+6.0", "parler_expressive_vs_monotone", True, 6.0),
            ("parler_exp_a+8.0", "parler_expressive_vs_monotone", True, 8.0),
            ("parler_fast_a-3.0", "parler_fast_vs_slow", True, -3.0),
            ("parler_fast_a+1.5", "parler_fast_vs_slow", True, 1.5),
            ("parler_fast_a+3.0", "parler_fast_vs_slow", True, 3.0),
            ("parler_fast_a+5.0", "parler_fast_vs_slow", True, 5.0),
            ("expresso_happy_a+1.0", "expresso_happy", True, 1.0),
            ("expresso_happy_a+2.0", "expresso_happy", True, 2.0),
            ("expresso_happy_a+4.0", "expresso_happy", True, 4.0),
            ("expresso_happy_raw_a+4.0", "expresso_happy", False, 4.0),
            ("expresso_happy_a+6.0", "expresso_happy", True, 6.0),
            ("expresso_emph_a+2.0", "expresso_emphasis", True, 2.0),
            ("expresso_emph_a+4.0", "expresso_emphasis", True, 4.0),
            ("expresso_emph_a+6.0", "expresso_emphasis", True, 6.0),
        ]

    wav_root = args.out_dir / "steer_wavs"
    wav_root.mkdir(parents=True, exist_ok=True)
    wavlm_jobs: list[dict] = []
    cond_rows: dict[str, list[dict]] = {}
    cond_wavs: dict[str, list[str]] = {}
    eval_refs = [clean_text_no_tags(dev_utts[p["target_utt_id"]].get("normalized_text", dev_utts[p["target_utt_id"]]["text"])) for _, p in eval_pairs]

    for cname, vkey, use_orth, alpha in sweep_specs:
        cdir = wav_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        lvecs = get_lvecs(vkey, orth=use_orth)
        rows_c, wavs_c = [], []
        for k_i, (idx, p) in enumerate(eval_pairs):
            pu = dev_utts[p["prompt_utt_id"]]
            tu = dev_utts[p["target_utt_id"]]
            z_hat, reason = generate_z_steered(
                tts, pu["text"], tu["text"],
                dev_lat[p["prompt_utt_id"]], dev_spk[p["prompt_utt_id"]],
                device, lvecs, alpha, seed=1000 + idx,
            )
            wav_np = render_from_z(tts, dev_pcs[idx], z_hat, device, seed=2000 + idx, nfe=6)
            wp = cdir / f"p{idx:03d}.wav"
            sf.write(str(wp), wav_np, SR)
            wavs_c.append(str(wp))

            ff = extract_prosody_features(wav_np)
            wps = wps_from_text_dur(tu["text"], ff["dur_sec"])
            cam_sim = round(float(torch.dot(cam_emb_file(str(wp)), cam_emb_file(pu["wav_path"])).item()), 4)
            rows_c.append({
                "pair_idx": idx, "spk": str(tu["speaker_id"]),
                "stop_reason": reason, "n_frames": int(z_hat.shape[0]),
                "dur_sec": round(ff["dur_sec"], 3),
                "wps": round(wps, 3),
                "f0_mean": round(ff["f0_mean"], 2),
                "f0_std": round(ff["f0_std"], 2),
                "rms_db": round(ff["rms_db"], 2),
                "voiced_ratio": round(ff["voiced_ratio"], 3),
                "peak_clip_ratio": round(float(np.mean(np.abs(wav_np) >= 0.995)), 6),
                "has_nan": bool(np.isnan(wav_np).any()),
                "cam_sim": cam_sim,
            })
            wavlm_jobs.append({
                "group": cname,
                "id": f"{cname}_p{idx:03d}",
                "pair_idx": idx,
                "tgt_spk": str(tu["speaker_id"]),
                "gen_wav": str(wp),
                "ref_wav": pu["wav_path"],
            })
        cond_rows[cname] = rows_c
        cond_wavs[cname] = wavs_c
        print(f"  [Steer {cname:26s}] F0_std={np.mean([r['f0_std'] for r in rows_c]):5.2f} | RMS={np.mean([r['rms_db'] for r in rows_c]):5.2f}dB | WPS={np.mean([r['wps'] for r in rows_c]):4.2f} | stop={np.mean([r['stop_reason']=='model_stop' for r in rows_c])*100:5.1f}% | CAM++={np.mean([r['cam_sim'] for r in rows_c]):.4f}", flush=True)

    # ==========================================================================
    # PART 3.3: L22-L23 Speech->Text Attention Entropy Monitor under Steering
    # ==========================================================================
    print("\n================ PART 3.3: L22-L23 Attention Entropy Monitor ================", flush=True)
    n_attn_samps = 2 if args.smoke else 10
    attn_specs = [
        ("baseline_a0.0", "parler_expressive_vs_monotone", 0.0),
        ("parler_exp_a+2.0", "parler_expressive_vs_monotone", 2.0),
        ("parler_exp_a+4.0", "parler_expressive_vs_monotone", 4.0),
        ("parler_exp_a+6.0", "parler_expressive_vs_monotone", 6.0),
        ("parler_exp_a+8.0", "parler_expressive_vs_monotone", 8.0),
        ("expresso_happy_a+4.0", "expresso_happy", 4.0),
        ("expresso_happy_a+6.0", "expresso_happy", 6.0),
    ]
    attn_report = {}
    for aname, vkey, alp in attn_specs:
        res_a = measure_attn_entropy_steered(
            tts.lm, tts.tok, dev_ds, dev_lat, dev_spk, device,
            get_lvecs(vkey, orth=True), alp, n_samples=n_attn_samps,
        )
        attn_report[aname] = res_a
        print(f"  [Attn {aname:24s}] L22 ent={res_a['L22']['ent']:.4f} mono={res_a['L22']['mono']:.4f} | L23 ent={res_a['L23']['ent']:.4f} mono={res_a['L23']['mono']:.4f}", flush=True)

    # ==========================================================================
    # PART 3.4: Curate Listening Pack (first 4 eval sentences)
    # ==========================================================================
    lp_dir = args.out_dir / "listening_pack"
    lp_dir.mkdir(parents=True, exist_ok=True)
    lp_conds = [c[0] for c in sweep_specs if c[0] in (
        "baseline_a0.0", "parler_exp_a-2.0", "parler_exp_a+2.0", "parler_exp_a+4.0", "parler_exp_a+6.0",
        "parler_fast_a-3.0", "parler_fast_a+3.0", "expresso_happy_a+2.0", "expresso_happy_a+4.0", "expresso_emph_a+4.0"
    )]
    manifest_lines = [f"Step 3 Route A Listening Pack | Golden Layers: {golden_layers}\n"]
    for idx, p in eval_pairs[:min(4, len(eval_pairs))]:
        pu, tu = dev_utts[p["prompt_utt_id"]], dev_utts[p["target_utt_id"]]
        sdir = lp_dir / f"sample_p{idx:03d}_spk{tu['speaker_id']}"
        sdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pu["wav_path"], sdir / "0_prompt.wav")
        manifest_lines.append(f"\n[p{idx:03d} spk={tu['speaker_id']}] Target: {tu['text']}")
        for cname in lp_conds:
            src_w = wav_root / cname / f"p{idx:03d}.wav"
            if src_w.exists():
                shutil.copy2(src_w, sdir / f"{cname}.wav")
    (lp_dir / "manifest.txt").write_text("\n".join(manifest_lines), encoding="utf-8")

    # Free GPU before Whisper ASR
    del tts, spk_ext
    gc.collect()
    torch.cuda.empty_cache()

    # ==========================================================================
    # Batch Faster-Whisper ASR
    # ==========================================================================
    print("\n[ASR] Running faster-whisper across all steered conditions...", flush=True)
    all_wavs, slices = [], {}
    for cname, _, _, _ in sweep_specs:
        st_i = len(all_wavs)
        all_wavs.extend(cond_wavs[cname])
        slices[cname] = (st_i, len(all_wavs))
    all_hyps = transcribe_batch_faster_whisper(all_wavs, WHISPER_DIR, WHISPER_PY)

    base_f0_std = float(np.mean([r["f0_std"] for r in cond_rows["baseline_a0.0"]]))
    base_wps = float(np.mean([r["wps"] for r in cond_rows["baseline_a0.0"]]))

    steer_summary = {}
    print("\n[STEP 3 STEERING SUMMARY — dev200 unseen speakers]", flush=True)
    for cname, vkey, use_orth, alpha in sweep_specs:
        a, b = slices[cname]
        wer_pct = round(score_wer_list(eval_refs, all_hyps[a:b])["wer"] * 100.0, 2)
        rs = cond_rows[cname]
        f0s = float(np.mean([r["f0_std"] for r in rs]))
        wps_m = float(np.mean([r["wps"] for r in rs]))
        entry = {
            "vector": vkey, "orth": use_orth, "alpha": alpha, "n": len(rs),
            "wer_pct": wer_pct,
            "stop_rate_pct": round(float(np.mean([r["stop_reason"] == "model_stop" for r in rs])) * 100.0, 1),
            "f0_std_mean": round(f0s, 2),
            "f0_std_ratio_vs_base": round(f0s / max(base_f0_std, 1e-3), 4),
            "f0_mean": round(float(np.mean([r["f0_mean"] for r in rs])), 2),
            "rms_db_mean": round(float(np.mean([r["rms_db"] for r in rs])), 2),
            "wps_mean": round(wps_m, 3),
            "wps_ratio_vs_base": round(wps_m / max(base_wps, 1e-3), 4),
            "voiced_ratio_mean": round(float(np.mean([r["voiced_ratio"] for r in rs])), 3),
            "cam_sim_mean": round(float(np.mean([r["cam_sim"] for r in rs])), 4),
            "max_clip_ratio": round(max(r["peak_clip_ratio"] for r in rs), 6),
            "nan_count": sum(1 for r in rs if r["has_nan"]),
        }
        steer_summary[cname] = entry
        print(f"  [{cname:25s}] WER={wer_pct:5.2f}% | F0_std={entry['f0_std_mean']:5.2f} ({entry['f0_std_ratio_vs_base']:.3f}x) | "
              f"WPS={entry['wps_mean']:4.2f} ({entry['wps_ratio_vs_base']:.3f}x) | RMS={entry['rms_db_mean']:5.2f}dB | "
              f"CAM++={entry['cam_sim_mean']:.4f} | stop={entry['stop_rate_pct']:5.1f}% | clip={entry['max_clip_ratio']:.4f}", flush=True)

    (args.out_dir / "wavlm_jobs_step3.json").write_text(json.dumps(wavlm_jobs, indent=2), encoding="utf-8")
    report = {
        "smoke": args.smoke,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "golden_layers": golden_layers,
        "unrestricted_top5_layers": [x[0] for x in top5_all],
        "alpha0_bit_exact_gate": {"z_max_abs_diff": z_diff_a0, "wav_max_abs_diff": w_diff_a0, "passed": True},
        "steer_summary": steer_summary,
        "attn_entropy_monitor": attn_report,
        "cond_rows": cond_rows,
    }
    out_json = args.out_dir / "report_step3.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Step 3 Route A] Done in {report['elapsed_sec']}s -> {out_json} (wavlm_jobs={len(wavlm_jobs)})", flush=True)


if __name__ == "__main__":
    main()
