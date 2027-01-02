"""Step 1 + Step 2 Pre-Flight Diagnostics for Implicit-Instruction Expressive TTS.

Step 1 (Dual of Phase 4.2b-3):
  Hold render prompt_mel + A1/flow prompt FIXED at original prompt, and swap ONLY LM-side prompt_z
  (between same-speaker extreme high vs low F0_std prompts on dev200 n=30).
  Also isolates PromptCrossAttnFlowHead-only prompt_z leakage (W_speech prefix fixed at orig).
  Outputs OLS-through-origin leakage slopes (F0_std, F0_mean, RMS_dB, WPS), contour r, WER, CAM++.

Step 2 (A1 Adapter Strong-Emotion z OOD Stress Test):
  2A: Real Expresso 8-style (default/happy/sad/whisper/laughing/confused/enunciated/emphasis)
      128d GT mu -> A1 + Frozen flow.pt + hift.pt:
      (i)  Human Expresso GT wav physical ceiling (WER, SIM vs neutral, prosody)
      (ii) Same-speaker neutral prompt_mel rendering
      (iii) Cross-speaker 10 unseen dev200 targets (speaker-clustered SIM & WER)
  2B: Synthetic temporal-variance OOD scaling on dev200 n=30 cached 2.1b z_hat:
      z_scaled = z_bar + s * (z_hat - z_bar), s in {1.0, 1.3, 1.5, 1.8}
      Measures WER, CAM++, WavLM SIM-o, F0_std gain ratio, RMS_dB, clipping/NaN stability.

Writes wavlm_jobs_step12.json for independent blind WavLM-TDNN scoring via score_step12_wavlm.py.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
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
from mot_speech.utils.speaker_utils import CampplusExtractor
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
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
    aligned_contour_corr,
    extract_prosody_features,
    load_wav_1d,
    nanmean_safe,
    score_wer_list,
)

ZHAT_CACHE_PT = ROOT / "runs/mot-v1/p0_a1_100h/cache_eval_21b_zhat_cg512.pt"
ALL_EXPRESSO_STYLES = [
    "default", "happy", "sad", "whisper", "laughing", "confused", "enunciated", "emphasis"
]


def clean_ref_text(text: str) -> str:
    return text.replace("*", "").strip()


def wps_from_text_dur(text: str, dur_sec: float) -> float:
    n_words = max(1, len(clean_ref_text(text).split()))
    return float(n_words) / max(dur_sec, 0.1)


def leakage_slope(px: list[float], oy: list[float]) -> tuple[float, float | None]:
    x = np.array(px, dtype=np.float64)
    y = np.array(oy, dtype=np.float64)
    denom = float(np.dot(x, x))
    slope = float(np.dot(x, y) / denom) if denom > 1e-6 else 0.0
    r = float(np.corrcoef(x, y)[0, 1]) if len(x) >= 3 and np.std(x) > 1e-6 and np.std(y) > 1e-6 else float("nan")
    return round(slope, 4), (round(r, 4) if not math.isnan(r) else None)


@contextlib.contextmanager
def override_flowhead_prompt_z(lm, override_pz_gpu: torch.Tensor | None):
    """If override_pz_gpu is not None, forces flow_head.encode_prompt_kv to encode override_pz_gpu instead."""
    if override_pz_gpu is None or not hasattr(lm.flow_head, "encode_prompt_kv"):
        yield
        return
    orig_fn = lm.flow_head.encode_prompt_kv
    dtype = lm.start_speech.dtype

    def _patched(p_norm_gen: torch.Tensor, prompt_mask=None):
        p_ov = lm.norm_z(override_pz_gpu).to(dtype=dtype).unsqueeze(0)
        return orig_fn(p_ov, prompt_mask)

    lm.flow_head.encode_prompt_kv = _patched
    try:
        yield
    finally:
        lm.flow_head.encode_prompt_kv = orig_fn


@torch.inference_mode()
def generate_z_lm(
    tts: MoTStreamingTTS,
    prompt_text: str,
    target_text: str,
    prompt_z: torch.Tensor,
    speaker_emb: torch.Tensor,
    device: torch.device,
    *,
    seed: int = 300,
    cfg_scale: float = 2.0,
    nfe: int = 4,
    noise_scale: float = 0.5,
    sway_coef: float = -0.5,
    max_frames: int = 200,
    override_flowhead_pz: torch.Tensor | None = None,
) -> tuple[torch.Tensor, str]:
    cid, uid = tokenize_text_pair(tts.tok, prompt_text, target_text, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    pz_gpu = prompt_z.to(device=device, dtype=torch.float32)
    spk_gpu = speaker_emb.to(device=device, dtype=torch.float32)
    ov_gpu = override_flowhead_pz.to(device=device, dtype=torch.float32) if override_flowhead_pz is not None else None
    with override_flowhead_prompt_z(tts.lm, ov_gpu):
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


def cam_cos(spk_ext: CampplusExtractor, wav_a_np: np.ndarray, wav_b_np: np.ndarray) -> float:
    ea = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav_a_np).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
    eb = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav_b_np).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
    return float(torch.dot(ea, eb).item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="Fast 1-2 sample dry-run on GPU")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Step1+2] device={device} smoke={args.smoke} out_dir={args.out_dir}", flush=True)

    # Load locked models
    tts = MoTStreamingTTS(LM_CKPT, ADAPTER_CKPT, QWEN_DIR, CV2_DIR, device=device, max_cache_len=512)
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")

    ds = json.loads(DEV200_JSON.read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"]
    lat_map = torch.load(DEV200_LAT, map_location="cpu", weights_only=True)["latents"]
    spk_map = torch.load(DEV200_SPK, map_location="cpu", weights_only=True)
    zhat_cache = torch.load(ZHAT_CACHE_PT, map_location="cpu", weights_only=True)["dev"]["z_hat"]

    cam_emb_cache: dict[str, torch.Tensor] = {}

    def cam_emb_file(path: str) -> torch.Tensor:
        if path not in cam_emb_cache:
            w = load_wav_1d(path, SR)
            e = spk_ext.extract_waveform(w.unsqueeze(0), SR).float().reshape(-1)
            cam_emb_cache[path] = F.normalize(e, dim=-1)
        return cam_emb_cache[path]

    def cam_sim_files(p1: str, p2: str) -> float:
        return round(float(torch.dot(cam_emb_file(p1), cam_emb_file(p2)).item()), 4)

    @torch.inference_mode()
    def encode_wav_128d(wav_path: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        w24 = load_wav_1d(wav_path, SR)
        pad_rem = (-w24.shape[0]) % 1920
        w_pad = F.pad(w24, (0, pad_rem)) if pad_rem > 0 else w24
        mu = vae128.encode(w_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"]
        z = mu[0].float().cpu()
        mel = extract_cosyvoice2_mel(w24.unsqueeze(0).to(device)).transpose(1, 2).contiguous().cpu()
        spk = spk_ext.extract_waveform(w24.unsqueeze(0), SR).float().cpu()
        return z, mel, spk, w24.numpy()

    def make_dev_pc(uid: str) -> PromptCache:
        u = utts[uid]
        w24 = load_wav_1d(u["wav_path"], SR).to(device)
        pm = extract_cosyvoice2_mel(w24.unsqueeze(0)).transpose(1, 2).contiguous()
        return tts.prepare_prompt(u["text"], lat_map[uid], pm, spk_map[uid])

    wavlm_jobs: list[dict] = []

    # ==========================================================================
    # STEP 1: Dual of 4.2b-3 — Fixed prompt_mel, Swap ONLY LM-side prompt_z
    # ==========================================================================
    print("\n================ STEP 1: Dual prompt_z Leakage Probe ================", flush=True)
    spk_to_uids = defaultdict(list)
    for uid, u in utts.items():
        if uid in lat_map and uid in spk_map and 2.0 <= u["num_samples"] / float(SR) <= 7.0:
            spk_to_uids[u["speaker_id"]].append(uid)

    spk_extreme_prompts = {}
    for sid, uids in spk_to_uids.items():
        if len(uids) < 4:
            continue
        scored = []
        for uid in uids:
            w24 = load_wav_1d(utts[uid]["wav_path"], SR).numpy()
            ff = extract_prosody_features(w24)
            if ff["f0_mean"] > 60 and ff["f0_std"] > 3.0:
                wps_u = wps_from_text_dur(utts[uid]["text"], ff["dur_sec"])
                scored.append((ff["f0_std"], ff["f0_mean"], ff["rms_db"], wps_u, uid))
        if len(scored) >= 3:
            scored.sort(key=lambda x: x[0])
            spk_extreme_prompts[sid] = {"low": scored[0], "high": scored[-1]}

    s1_pairs = []
    for idx, p in enumerate(pairs):
        tu = utts[p["target_utt_id"]]
        sid = tu["speaker_id"]
        if sid not in spk_extreme_prompts:
            continue
        low_u = spk_extreme_prompts[sid]["low"][4]
        high_u = spk_extreme_prompts[sid]["high"][4]
        if p["target_utt_id"] in (low_u, high_u) or low_u == high_u:
            continue
        s1_pairs.append((idx, p, spk_extreme_prompts[sid]))
        if len(s1_pairs) >= (2 if args.smoke else 30):
            break

    print(f"[Step 1] Selected n={len(s1_pairs)} exact 4.2b-3 pairs (fixed render prompt_mel, swapped LM prompt_z)", flush=True)
    d_s1 = args.out_dir / "step1_prompt_z_swap"
    d_s1.mkdir(parents=True, exist_ok=True)

    s1_rows = []
    s1_fh_rows = []
    s1_wavs = {k: [] for k in ["orig", "lm_hi", "lm_lo", "fh_hi", "fh_lo"]}
    s1_refs = []

    for idx, p, ext in s1_pairs:
        tu = utts[p["target_utt_id"]]
        pu_orig = utts[p["prompt_utt_id"]]
        tgt_text = tu["text"]
        ref_norm = clean_ref_text(tu.get("normalized_text", tu["text"]))
        s1_refs.append(ref_norm)

        lo_std, lo_f0, lo_rms, lo_wps, lo_uid = ext["low"]
        hi_std, hi_f0, hi_rms, hi_wps, hi_uid = ext["high"]
        pu_lo = utts[lo_uid]
        pu_hi = utts[hi_uid]

        # FIXED render PromptCache (orig prompt_mel + orig prompt_z_for_adapter + orig spk_flow_emb)
        pc_fixed = make_dev_pc(p["prompt_utt_id"])
        seed_lm = 300 + idx
        seed_ren = 500 + idx

        # 1a. Baseline: LM uses orig prompt_z, rendered with pc_fixed
        z_orig, r_orig = generate_z_lm(tts, pu_orig["text"], tgt_text, lat_map[p["prompt_utt_id"]], spk_map[p["prompt_utt_id"]], device, seed=seed_lm)
        wav_orig = render_from_z(tts, pc_fixed, z_orig, device, seed=seed_ren, nfe=6)

        # 1b. Full LM prompt_z swap: W_speech prefix + FlowHead both see hi vs lo prompt_z (same speaker)
        z_hi, r_hi = generate_z_lm(tts, pu_hi["text"], tgt_text, lat_map[hi_uid], spk_map[hi_uid], device, seed=seed_lm)
        z_lo, r_lo = generate_z_lm(tts, pu_lo["text"], tgt_text, lat_map[lo_uid], spk_map[lo_uid], device, seed=seed_lm)
        wav_hi = render_from_z(tts, pc_fixed, z_hi, device, seed=seed_ren, nfe=6)
        wav_lo = render_from_z(tts, pc_fixed, z_lo, device, seed=seed_ren, nfe=6)

        # 1c. FlowHead-only prompt_z swap: W_speech prefix stays FIXED at orig, ONLY FlowHead prompt_kv swaps hi vs lo
        z_fh_hi, r_fhh = generate_z_lm(
            tts, pu_orig["text"], tgt_text, lat_map[p["prompt_utt_id"]], spk_map[p["prompt_utt_id"]], device,
            seed=seed_lm, override_flowhead_pz=lat_map[hi_uid],
        )
        z_fh_lo, r_fhl = generate_z_lm(
            tts, pu_orig["text"], tgt_text, lat_map[p["prompt_utt_id"]], spk_map[p["prompt_utt_id"]], device,
            seed=seed_lm, override_flowhead_pz=lat_map[lo_uid],
        )
        wav_fh_hi = render_from_z(tts, pc_fixed, z_fh_hi, device, seed=seed_ren, nfe=6)
        wav_fh_lo = render_from_z(tts, pc_fixed, z_fh_lo, device, seed=seed_ren, nfe=6)

        paths_map = {
            "orig": (d_s1 / f"p{idx:03d}_orig.wav", wav_orig),
            "lm_hi": (d_s1 / f"p{idx:03d}_lm_hi.wav", wav_hi),
            "lm_lo": (d_s1 / f"p{idx:03d}_lm_lo.wav", wav_lo),
            "fh_hi": (d_s1 / f"p{idx:03d}_fh_hi.wav", wav_fh_hi),
            "fh_lo": (d_s1 / f"p{idx:03d}_fh_lo.wav", wav_fh_lo),
        }
        for k, (wp, wnp) in paths_map.items():
            sf.write(str(wp), wnp, SR)
            s1_wavs[k].append(str(wp))
            wavlm_jobs.append({
                "group": f"step1_{k}",
                "id": f"p{idx:03d}_{k}",
                "tgt_spk": tu["speaker_id"],
                "gen_wav": str(wp),
                "ref_wav": pu_orig["wav_path"],
            })

        f_hi = extract_prosody_features(wav_hi)
        f_lo = extract_prosody_features(wav_lo)
        corr_lm = aligned_contour_corr(f_lo, f_hi)
        s1_rows.append({
            "pair_idx": idx, "spk": tu["speaker_id"],
            "n_frames_orig": int(z_orig.shape[0]), "n_frames_hi": int(z_hi.shape[0]), "n_frames_lo": int(z_lo.shape[0]),
            "dur_diff_ms": round(abs(f_hi["dur_sec"] - f_lo["dur_sec"]) * 1000.0, 2),
            "prompt_d_f0_mean": round(hi_f0 - lo_f0, 2),
            "out_d_f0_mean": round(f_hi["f0_mean"] - f_lo["f0_mean"], 2),
            "prompt_d_f0_std": round(hi_std - lo_std, 2),
            "out_d_f0_std": round(f_hi["f0_std"] - f_lo["f0_std"], 2),
            "prompt_d_rms_db": round(hi_rms - lo_rms, 2),
            "out_d_rms_db": round(f_hi["rms_db"] - f_lo["rms_db"], 2),
            "prompt_d_wps": round(hi_wps - lo_wps, 3),
            "out_d_wps": round(wps_from_text_dur(tgt_text, f_hi["dur_sec"]) - wps_from_text_dur(tgt_text, f_lo["dur_sec"]), 3),
            "f0_contour_r_hi_vs_lo": round(corr_lm["f0_r"], 4) if not math.isnan(corr_lm["f0_r"]) else None,
            "energy_r_hi_vs_lo": round(corr_lm["energy_r"], 4) if not math.isnan(corr_lm["energy_r"]) else None,
            "cam_orig": cam_sim_files(str(paths_map["orig"][0]), pu_orig["wav_path"]),
            "cam_lm_hi": cam_sim_files(str(paths_map["lm_hi"][0]), pu_orig["wav_path"]),
            "cam_lm_lo": cam_sim_files(str(paths_map["lm_lo"][0]), pu_orig["wav_path"]),
        })

        f_fhh = extract_prosody_features(wav_fh_hi)
        f_fhl = extract_prosody_features(wav_fh_lo)
        corr_fh = aligned_contour_corr(f_fhl, f_fhh)
        s1_fh_rows.append({
            "pair_idx": idx, "spk": tu["speaker_id"],
            "dur_diff_ms": round(abs(f_fhh["dur_sec"] - f_fhl["dur_sec"]) * 1000.0, 2),
            "prompt_d_f0_mean": round(hi_f0 - lo_f0, 2),
            "out_d_f0_mean": round(f_fhh["f0_mean"] - f_fhl["f0_mean"], 2),
            "prompt_d_f0_std": round(hi_std - lo_std, 2),
            "out_d_f0_std": round(f_fhh["f0_std"] - f_fhl["f0_std"], 2),
            "prompt_d_rms_db": round(hi_rms - lo_rms, 2),
            "out_d_rms_db": round(f_fhh["rms_db"] - f_fhl["rms_db"], 2),
            "prompt_d_wps": round(hi_wps - lo_wps, 3),
            "out_d_wps": round(wps_from_text_dur(tgt_text, f_fhh["dur_sec"]) - wps_from_text_dur(tgt_text, f_fhl["dur_sec"]), 3),
            "f0_contour_r_hi_vs_lo": round(corr_fh["f0_r"], 4) if not math.isnan(corr_fh["f0_r"]) else None,
            "energy_r_hi_vs_lo": round(corr_fh["energy_r"], 4) if not math.isnan(corr_fh["energy_r"]) else None,
        })

    # ==========================================================================
    # STEP 2A: Real Expresso 8-Style 128d GT mu -> A1 + Frozen flow.pt OOD Test
    # ==========================================================================
    print("\n================ STEP 2A: Expresso 8-Style A1 OOD Test ================", flush=True)
    ed = json.loads(EXPRESSO_DEV.read_text(encoding="utf-8"))["utterances"]
    spk_style_utts: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for uid, u in ed.items():
        if u.get("style") in ALL_EXPRESSO_STYLES and 1.8 <= float(u.get("duration", 0.0)) <= 6.5:
            spk_style_utts[u["raw_speaker_id"]][u["style"]].append(u)
    ex_spks = sorted(spk_style_utts.keys())
    if args.smoke:
        ex_spks = ex_spks[:1]
    n_per_style = 1 if args.smoke else 2

    d_s2a = args.out_dir / "step2a_expresso_8style"
    d_s2a_same = d_s2a / "same_spk"
    d_s2a_cross = d_s2a / "cross_10spk"
    d_s2a_same.mkdir(parents=True, exist_ok=True)
    d_s2a_cross.mkdir(parents=True, exist_ok=True)

    s2a_same_rows = []
    s2a_gt_wavs, s2a_same_wavs, s2a_same_refs = [], [], []
    cross_source_by_style: dict[str, tuple[str, dict, torch.Tensor, dict]] = {}

    for spk_id in ex_spks:
        default_cands = sorted(spk_style_utts[spk_id]["default"], key=lambda x: x["utt_id"])
        if not default_cands:
            continue
        prompt_u = default_cands[0]
        pz, pm, pspk, _ = encode_wav_128d(prompt_u["wav_path"])
        pc_neutral = tts.prepare_prompt(prompt_u["text"], pz, pm, pspk)

        for st in ALL_EXPRESSO_STYLES:
            cands = sorted(spk_style_utts[spk_id].get(st, []), key=lambda x: x["utt_id"])
            cands = [u for u in cands if u["utt_id"] != prompt_u["utt_id"]][:n_per_style]
            for k_idx, src_u in enumerate(cands):
                sz, _, _, src_np = encode_wav_128d(src_u["wav_path"])
                out_np = render_from_z(tts, pc_neutral, sz, device, seed=700 + len(s2a_same_rows), nfe=6)
                out_wp = d_s2a_same / f"{spk_id}_{st}_{k_idx}.wav"
                sf.write(str(out_wp), out_np, SR)

                src_f = extract_prosody_features(src_np)
                out_f = extract_prosody_features(out_np)
                corr = aligned_contour_corr(src_f, out_f)
                ref_clean = clean_ref_text(src_u.get("normalized_text", src_u["text"]))

                s2a_gt_wavs.append(src_u["wav_path"])
                s2a_same_wavs.append(str(out_wp))
                s2a_same_refs.append(ref_clean)

                s2a_same_rows.append({
                    "spk": spk_id, "style": st, "utt_id": src_u["utt_id"],
                    "ref_text": ref_clean,
                    "src_f0_std": round(src_f["f0_std"], 2), "out_f0_std": round(out_f["f0_std"], 2),
                    "src_voiced": round(src_f["voiced_ratio"], 3), "out_voiced": round(out_f["voiced_ratio"], 3),
                    "src_rms_db": round(src_f["rms_db"], 2), "out_rms_db": round(out_f["rms_db"], 2),
                    "f0_r": round(corr["f0_r"], 4) if not math.isnan(corr["f0_r"]) else None,
                    "energy_r": round(corr["energy_r"], 4) if not math.isnan(corr["energy_r"]) else None,
                    "peak_clip_ratio": round(float(np.mean(np.abs(out_np) >= 0.995)), 6),
                    "cam_gt_vs_neutral": cam_sim_files(src_u["wav_path"], prompt_u["wav_path"]),
                    "cam_out_vs_neutral": cam_sim_files(str(out_wp), prompt_u["wav_path"]),
                })
                wavlm_jobs.append({
                    "group": f"step2a_gt_{st}",
                    "id": f"gt_{spk_id}_{st}_{k_idx}",
                    "tgt_spk": spk_id,
                    "gen_wav": src_u["wav_path"],
                    "ref_wav": prompt_u["wav_path"],
                })
                wavlm_jobs.append({
                    "group": f"step2a_same_{st}",
                    "id": f"same_{spk_id}_{st}_{k_idx}",
                    "tgt_spk": spk_id,
                    "gen_wav": str(out_wp),
                    "ref_wav": prompt_u["wav_path"],
                })
                if st not in cross_source_by_style:
                    cross_source_by_style[st] = (spk_id, src_u, sz, src_f)

    # 2A-iii: Cross-speaker 10 unseen dev200 targets x 8 Expresso styles
    spk_f0_est = []
    seen_s = set()
    for p in pairs:
        p_uid = p["prompt_utt_id"]
        pu = utts[p_uid]
        sid = pu["speaker_id"]
        if sid in seen_s or not (2.5 <= pu["num_samples"] / float(SR) <= 5.5):
            continue
        seen_s.add(sid)
        w24 = load_wav_1d(pu["wav_path"], SR).numpy()
        ff = extract_prosody_features(w24)
        if ff["f0_mean"] > 60:
            spk_f0_est.append((ff["f0_mean"], p_uid, pu))
    spk_f0_est.sort(key=lambda x: x[0])
    n_cross_spks = 2 if args.smoke else min(10, len(spk_f0_est))
    pick_idx = np.linspace(0, len(spk_f0_est) - 1, n_cross_spks, dtype=int)
    target_dev_spks = [spk_f0_est[int(i)] for i in pick_idx]
    print(f"[Step 2A-cross] {len(target_dev_spks)} unseen dev200 spks x {len(cross_source_by_style)} styles", flush=True)

    s2a_cross_rows = []
    s2a_cross_wavs, s2a_cross_refs = [], []
    for f0_est, tgt_uid, tgt_u in target_dev_spks:
        pc_tgt = make_dev_pc(tgt_uid)
        tgt_sid = tgt_u["speaker_id"]
        for st in ALL_EXPRESSO_STYLES:
            if st not in cross_source_by_style:
                continue
            src_spk, src_u, sz, src_f = cross_source_by_style[st]
            out_np = render_from_z(tts, pc_tgt, sz, device, seed=900 + len(s2a_cross_rows), nfe=6)
            out_wp = d_s2a_cross / f"tgt{tgt_sid}_src{src_spk}_{st}.wav"
            sf.write(str(out_wp), out_np, SR)
            out_f = extract_prosody_features(out_np)
            corr = aligned_contour_corr(src_f, out_f)
            ref_clean = clean_ref_text(src_u.get("normalized_text", src_u["text"]))

            s2a_cross_wavs.append(str(out_wp))
            s2a_cross_refs.append(ref_clean)
            s2a_cross_rows.append({
                "tgt_spk": tgt_sid, "src_spk": src_spk, "style": st,
                "src_f0_std": round(src_f["f0_std"], 2), "out_f0_std": round(out_f["f0_std"], 2),
                "src_voiced": round(src_f["voiced_ratio"], 3), "out_voiced": round(out_f["voiced_ratio"], 3),
                "f0_r": round(corr["f0_r"], 4) if not math.isnan(corr["f0_r"]) else None,
                "energy_r": round(corr["energy_r"], 4) if not math.isnan(corr["energy_r"]) else None,
                "cam_tgt": cam_sim_files(str(out_wp), tgt_u["wav_path"]),
                "cam_src": cam_sim_files(str(out_wp), src_u["wav_path"]),
            })
            wavlm_jobs.append({
                "group": f"step2a_cross_{st}",
                "id": f"cross_{tgt_sid}_{st}",
                "tgt_spk": tgt_sid,
                "gen_wav": str(out_wp),
                "ref_wav": tgt_u["wav_path"],
                "src_wav": src_u["wav_path"],
            })
            wavlm_jobs.append({
                "group": "step2a_cross_ALL",
                "id": f"cross_all_{tgt_sid}_{st}",
                "tgt_spk": tgt_sid,
                "gen_wav": str(out_wp),
                "ref_wav": tgt_u["wav_path"],
                "src_wav": src_u["wav_path"],
            })

    # ==========================================================================
    # STEP 2B: Synthetic Temporal-Variance OOD Scaling on dev200 n=30 z_hat
    # ==========================================================================
    print("\n================ STEP 2B: z_hat Variance OOD Scaling Test ================", flush=True)
    scales = [1.0, 1.3, 1.5, 1.8]
    d_s2b = args.out_dir / "step2b_zhat_scale_ood"
    d_s2b.mkdir(parents=True, exist_ok=True)

    s2b_rows_by_scale: dict[str, list[dict]] = {f"{s:.1f}": [] for s in scales}
    s2b_wavs_by_scale: dict[str, list[str]] = {f"{s:.1f}": [] for s in scales}
    s2b_refs: list[str] = []

    for idx, p, _ in s1_pairs:
        tu = utts[p["target_utt_id"]]
        pu = utts[p["prompt_utt_id"]]
        pc_orig = make_dev_pc(p["prompt_utt_id"])
        z_hat = zhat_cache[p["target_utt_id"]].float()  # [T, 128]
        z_bar = z_hat.mean(dim=0, keepdim=True)
        z_dev = z_hat - z_bar
        s2b_refs.append(clean_ref_text(tu.get("normalized_text", tu["text"])))

        base_f0_std = None
        for s in scales:
            sk = f"{s:.1f}"
            z_sc = z_bar + s * z_dev
            out_np = render_from_z(tts, pc_orig, z_sc, device, seed=1200 + idx, nfe=6)
            wp = d_s2b / f"p{idx:03d}_s{sk.replace('.', 'p')}.wav"
            sf.write(str(wp), out_np, SR)
            s2b_wavs_by_scale[sk].append(str(wp))

            ff = extract_prosody_features(out_np)
            if base_f0_std is None:
                base_f0_std = max(ff["f0_std"], 1e-3)
            s2b_rows_by_scale[sk].append({
                "pair_idx": idx, "spk": tu["speaker_id"],
                "f0_std": round(ff["f0_std"], 2),
                "f0_std_ratio_vs_1p0": round(ff["f0_std"] / base_f0_std, 4),
                "f0_mean": round(ff["f0_mean"], 2),
                "rms_db": round(ff["rms_db"], 2),
                "voiced_ratio": round(ff["voiced_ratio"], 3),
                "peak_clip_ratio": round(float(np.mean(np.abs(out_np) >= 0.995)), 6),
                "has_nan": bool(np.isnan(out_np).any()),
                "cam_sim": cam_sim_files(str(wp), pu["wav_path"]),
            })
            wavlm_jobs.append({
                "group": f"step2b_scale_{sk}",
                "id": f"s2b_p{idx:03d}_s{sk}",
                "tgt_spk": tu["speaker_id"],
                "gen_wav": str(wp),
                "ref_wav": pu["wav_path"],
            })

    # Free GPU before running Whisper ASR batch
    del tts, vae128, spk_ext
    gc.collect()
    torch.cuda.empty_cache()

    # ==========================================================================
    # Batch Faster-Whisper ASR Scoring
    # ==========================================================================
    print("\n[ASR] Running faster-whisper across Step 1 + Step 2A + Step 2B wavs...", flush=True)
    all_asr_wavs: list[str] = []
    slices: dict[str, tuple[int, int]] = {}

    def add_slice(name: str, wlist: list[str]) -> None:
        st_i = len(all_asr_wavs)
        all_asr_wavs.extend(wlist)
        slices[name] = (st_i, len(all_asr_wavs))

    for k in ["orig", "lm_hi", "lm_lo", "fh_hi", "fh_lo"]:
        add_slice(f"s1_{k}", s1_wavs[k])
    add_slice("s2a_gt", s2a_gt_wavs)
    add_slice("s2a_same", s2a_same_wavs)
    add_slice("s2a_cross", s2a_cross_wavs)
    for s in scales:
        sk = f"{s:.1f}"
        add_slice(f"s2b_{sk}", s2b_wavs_by_scale[sk])

    all_hyps = transcribe_batch_faster_whisper(all_asr_wavs, WHISPER_DIR, WHISPER_PY)

    def get_hyps(name: str) -> list[str]:
        a, b = slices[name]
        return all_hyps[a:b]

    # Summarize Step 1
    def summarize_swap(rows: list[dict], hyps_hi: list[str], hyps_lo: list[str], refs: list[str]) -> dict:
        f0m_s, f0m_r = leakage_slope([r["prompt_d_f0_mean"] for r in rows], [r["out_d_f0_mean"] for r in rows])
        f0s_s, f0s_r = leakage_slope([r["prompt_d_f0_std"] for r in rows], [r["out_d_f0_std"] for r in rows])
        rms_s, rms_r = leakage_slope([r["prompt_d_rms_db"] for r in rows], [r["out_d_rms_db"] for r in rows])
        wps_s, wps_r = leakage_slope([r["prompt_d_wps"] for r in rows], [r["out_d_wps"] for r in rows])
        durs = [r["dur_diff_ms"] for r in rows]
        return {
            "n": len(rows),
            "dur_diff_ms_median": round(float(np.median(durs)), 2),
            "dur_diff_ms_mean": round(float(np.mean(durs)), 2),
            "dur_diff_ms_max": round(float(np.max(durs)), 2),
            "mean_prompt_d_f0_std": round(float(np.mean([r["prompt_d_f0_std"] for r in rows])), 2),
            "mean_out_d_f0_std": round(float(np.mean([r["out_d_f0_std"] for r in rows])), 2),
            "f0_mean_leakage_slope": f0m_s, "f0_mean_leakage_r": f0m_r,
            "f0_std_leakage_slope": f0s_s, "f0_std_leakage_r": f0s_r,
            "rms_db_leakage_slope": rms_s, "rms_db_leakage_r": rms_r,
            "wps_leakage_slope": wps_s, "wps_leakage_r": wps_r,
            "mean_f0_contour_r_hi_vs_lo": round(nanmean_safe([r["f0_contour_r_hi_vs_lo"] for r in rows]), 4),
            "mean_energy_r_hi_vs_lo": round(nanmean_safe([r["energy_r_hi_vs_lo"] for r in rows]), 4),
            "wer_hi_pct": round(score_wer_list(refs, hyps_hi)["wer"] * 100.0, 2),
            "wer_lo_pct": round(score_wer_list(refs, hyps_lo)["wer"] * 100.0, 2),
        }

    s1_summary_full = summarize_swap(s1_rows, get_hyps("s1_lm_hi"), get_hyps("s1_lm_lo"), s1_refs)
    s1_summary_full["wer_orig_pct"] = round(score_wer_list(s1_refs, get_hyps("s1_orig"))["wer"] * 100.0, 2)
    s1_summary_full["cam_orig_mean"] = round(float(np.mean([r["cam_orig"] for r in s1_rows])), 4)
    s1_summary_full["cam_lm_hi_mean"] = round(float(np.mean([r["cam_lm_hi"] for r in s1_rows])), 4)
    s1_summary_full["cam_lm_lo_mean"] = round(float(np.mean([r["cam_lm_lo"] for r in s1_rows])), 4)

    s1_summary_fh = summarize_swap(s1_fh_rows, get_hyps("s1_fh_hi"), get_hyps("s1_fh_lo"), s1_refs)

    print("\n[STEP 1 SUMMARY — Dual of 4.2b-3 (4.2b-3 prompt_mel->flow: F0_std_slope=0.2997, F0_mean_slope=0.4310, dur_diff=0ms)]", flush=True)
    print(f"  Full LM prompt_z swap (W_speech+FlowHead): F0_std_slope={s1_summary_full['f0_std_leakage_slope']} (r={s1_summary_full['f0_std_leakage_r']}), "
          f"F0_mean_slope={s1_summary_full['f0_mean_leakage_slope']} (r={s1_summary_full['f0_mean_leakage_r']}), "
          f"RMS_slope={s1_summary_full['rms_db_leakage_slope']}, WPS_slope={s1_summary_full['wps_leakage_slope']}, "
          f"dur_diff_med={s1_summary_full['dur_diff_ms_median']}ms, WER orig/hi/lo={s1_summary_full['wer_orig_pct']}%/{s1_summary_full['wer_hi_pct']}%/{s1_summary_full['wer_lo_pct']}%", flush=True)
    print(f"  FlowHead-only prompt_z swap:               F0_std_slope={s1_summary_fh['f0_std_leakage_slope']} (r={s1_summary_fh['f0_std_leakage_r']}), "
          f"F0_mean_slope={s1_summary_fh['f0_mean_leakage_slope']} (r={s1_summary_fh['f0_mean_leakage_r']}), "
          f"RMS_slope={s1_summary_fh['rms_db_leakage_slope']}, WPS_slope={s1_summary_fh['wps_leakage_slope']}, "
          f"dur_diff_med={s1_summary_fh['dur_diff_ms_median']}ms, WER hi/lo={s1_summary_fh['wer_hi_pct']}%/{s1_summary_fh['wer_lo_pct']}%", flush=True)

    # Summarize Step 2A (per-style GT vs A1_same vs A1_cross)
    hyps_gt = get_hyps("s2a_gt")
    hyps_same = get_hyps("s2a_same")
    hyps_cross = get_hyps("s2a_cross")

    s2a_same_by_style = {}
    print("\n[STEP 2A SUMMARY — Real Expresso 8-Style 128d GT mu -> A1 + Frozen flow.pt]", flush=True)
    for st in ALL_EXPRESSO_STYLES:
        idxs = [i for i, r in enumerate(s2a_same_rows) if r["style"] == st]
        if not idxs:
            continue
        refs_st = [s2a_same_refs[i] for i in idxs]
        wer_gt = score_wer_list(refs_st, [hyps_gt[i] for i in idxs])["wer"] * 100.0
        wer_a1 = score_wer_list(refs_st, [hyps_same[i] for i in idxs])["wer"] * 100.0
        rs = [s2a_same_rows[i] for i in idxs]
        entry = {
            "n": len(rs),
            "gt_wer_pct": round(wer_gt, 2),
            "a1_same_wer_pct": round(wer_a1, 2),
            "wer_delta_pct": round(wer_a1 - wer_gt, 2),
            "src_f0_std": round(float(np.mean([r["src_f0_std"] for r in rs])), 2),
            "out_f0_std": round(float(np.mean([r["out_f0_std"] for r in rs])), 2),
            "src_voiced": round(float(np.mean([r["src_voiced"] for r in rs])), 3),
            "out_voiced": round(float(np.mean([r["out_voiced"] for r in rs])), 3),
            "f0_r": round(nanmean_safe([r["f0_r"] for r in rs]), 4),
            "energy_r": round(nanmean_safe([r["energy_r"] for r in rs]), 4),
            "cam_gt_vs_neutral": round(float(np.mean([r["cam_gt_vs_neutral"] for r in rs])), 4),
            "cam_a1_vs_neutral": round(float(np.mean([r["cam_out_vs_neutral"] for r in rs])), 4),
            "max_clip_ratio": round(max(r["peak_clip_ratio"] for r in rs), 6),
        }
        s2a_same_by_style[st] = entry
        print(f"  [2A-same {st:10s}] n={entry['n']:2d} | WER GT={entry['gt_wer_pct']:5.2f}% -> A1={entry['a1_same_wer_pct']:5.2f}% (d={entry['wer_delta_pct']:+5.2f}pt) | "
              f"F0_std {entry['src_f0_std']:5.1f}->{entry['out_f0_std']:5.1f} | voiced {entry['src_voiced']:.2f}->{entry['out_voiced']:.2f} | "
              f"F0_r={entry['f0_r']} | CAM++ GT/A1={entry['cam_gt_vs_neutral']:.3f}/{entry['cam_a1_vs_neutral']:.3f}", flush=True)

    s2a_cross_by_style = {}
    for st in ALL_EXPRESSO_STYLES:
        idxs = [i for i, r in enumerate(s2a_cross_rows) if r["style"] == st]
        if not idxs:
            continue
        rs = [s2a_cross_rows[i] for i in idxs]
        wer_cr = score_wer_list([s2a_cross_refs[i] for i in idxs], [hyps_cross[i] for i in idxs])["wer"] * 100.0
        entry = {
            "n": len(rs),
            "a1_cross_wer_pct": round(wer_cr, 2),
            "src_f0_std": round(float(np.mean([r["src_f0_std"] for r in rs])), 2),
            "out_f0_std": round(float(np.mean([r["out_f0_std"] for r in rs])), 2),
            "src_voiced": round(float(np.mean([r["src_voiced"] for r in rs])), 3),
            "out_voiced": round(float(np.mean([r["out_voiced"] for r in rs])), 3),
            "f0_r": round(nanmean_safe([r["f0_r"] for r in rs]), 4),
            "energy_r": round(nanmean_safe([r["energy_r"] for r in rs]), 4),
            "cam_tgt_mean": round(float(np.mean([r["cam_tgt"] for r in rs])), 4),
            "cam_src_mean": round(float(np.mean([r["cam_src"] for r in rs])), 4),
        }
        s2a_cross_by_style[st] = entry
        print(f"  [2A-cros {st:10s}] n={entry['n']:2d} | WER={entry['a1_cross_wer_pct']:5.2f}% | "
              f"F0_std {entry['src_f0_std']:5.1f}->{entry['out_f0_std']:5.1f} | voiced {entry['src_voiced']:.2f}->{entry['out_voiced']:.2f} | "
              f"F0_r={entry['f0_r']} | CAM++ tgt/src={entry['cam_tgt_mean']:.3f}/{entry['cam_src_mean']:.3f}", flush=True)

    # Summarize Step 2B
    s2b_summary = {}
    print("\n[STEP 2B SUMMARY — Synthetic z_hat Temporal-Variance OOD Scaling (dev200)]", flush=True)
    for s in scales:
        sk = f"{s:.1f}"
        rs = s2b_rows_by_scale[sk]
        wer_s = score_wer_list(s2b_refs, get_hyps(f"s2b_{sk}"))["wer"] * 100.0
        entry = {
            "n": len(rs),
            "wer_pct": round(wer_s, 2),
            "f0_std_mean": round(float(np.mean([r["f0_std"] for r in rs])), 2),
            "f0_std_ratio_vs_1p0": round(float(np.mean([r["f0_std_ratio_vs_1p0"] for r in rs])), 4),
            "rms_db_mean": round(float(np.mean([r["rms_db"] for r in rs])), 2),
            "voiced_ratio_mean": round(float(np.mean([r["voiced_ratio"] for r in rs])), 3),
            "cam_sim_mean": round(float(np.mean([r["cam_sim"] for r in rs])), 4),
            "max_clip_ratio": round(max(r["peak_clip_ratio"] for r in rs), 6),
            "nan_count": sum(1 for r in rs if r["has_nan"]),
        }
        s2b_summary[sk] = entry
        print(f"  [2B scale={sk}] WER={entry['wer_pct']:5.2f}% | F0_std={entry['f0_std_mean']:5.2f} (ratio={entry['f0_std_ratio_vs_1p0']:.3f}x) | "
              f"RMS={entry['rms_db_mean']:5.2f}dB | CAM++={entry['cam_sim_mean']:.4f} | clip={entry['max_clip_ratio']:.5f} | nan={entry['nan_count']}", flush=True)

    (args.out_dir / "wavlm_jobs_step12.json").write_text(json.dumps(wavlm_jobs, indent=2), encoding="utf-8")
    report = {
        "smoke": args.smoke,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "step1_prompt_z_swap": {
            "full_lm_prompt_z_summary": s1_summary_full,
            "flowhead_only_prompt_z_summary": s1_summary_fh,
            "full_lm_rows": s1_rows,
            "flowhead_only_rows": s1_fh_rows,
        },
        "step2a_expresso_8style_ood": {
            "same_spk_by_style": s2a_same_by_style,
            "cross_10spk_by_style": s2a_cross_by_style,
            "same_spk_rows": s2a_same_rows,
            "cross_10spk_rows": s2a_cross_rows,
        },
        "step2b_zhat_scale_ood": {
            "by_scale": s2b_summary,
            "rows_by_scale": s2b_rows_by_scale,
        },
    }
    out_json = args.out_dir / "report_step12.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Step1+2] Done in {report['elapsed_sec']}s -> {out_json} (wavlm_jobs={len(wavlm_jobs)})", flush=True)


if __name__ == "__main__":
    main()
