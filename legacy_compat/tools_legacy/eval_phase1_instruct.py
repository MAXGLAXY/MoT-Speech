"""Phase 1 Evaluation Suite (v2_best3k Vocoder + GPU 1 CUDA fp16 Whisper):
  1. dev200 Preservation Check (neutral unseen instruction -> WER / SIM / RTF)
  2. Expresso Unseen-Template Eval (8 core styles x N pairs, Neutral prompt -> Expressive target):
       - Acoustic stats: RMS dB, speaking rate (words/sec), F0 mean/std (autocorrelation), HF_4k ratio
       - Causal K_inst Zeroing Probe (ablate_inst_kv=True): measures exact collapse when OFF inst KV is zeroed!
       - ASR Instruction Leakage Rate (ILR): fraction of outputs containing >=2 consecutive content words from the prompt!
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.mimi_vae import SR, load_mimi_vae
from mot_speech.llm.phase1_deworded_prompts import EXPRESSO_TEMPLATES, tokenize_phase1_pair
from mot_speech.utils.speaker_utils import CampplusExtractor
from mot_speech.utils.wer_eval import compute_sdi, normalize_wer_text, transcribe_batch_faster_whisper

CORE_STYLES = ("default", "whisper", "happy", "sad", "laughing", "confused", "enunciated", "emphasis")
STOPWORDS = {"the", "a", "an", "in", "on", "at", "of", "to", "for", "and", "or", "is", "are", "was", "were", "your", "you", "with", "by", "from", "that", "this", "into", "over", "as", "it", "its", "be", "has", "have", "had"}


def acoustic_stats(wav: np.ndarray, n_words: int, sr: int = SR) -> dict:
    dur = max(0.05, len(wav) / float(sr))
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    rms_db = 20.0 * math.log10(max(1e-6, rms))

    # HF > 4kHz ratio (useful for whisper/breathy acoustics)
    nfft = 1024
    if len(wav) >= nfft + 256:
        frames = np.lib.stride_tricks.sliding_window_view(wav, nfft)[::256] * np.hanning(nfft)
        mag = np.abs(np.fft.rfft(frames, axis=1)) + 1e-8
        freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
        hf4k = float(np.sum(mag[:, freqs >= 4000] ** 2) / (np.sum(mag ** 2) + 1e-12))
    else:
        hf4k = 0.0

    # Simple voiced autocorrelation F0 (70-450 Hz)
    win, hop = int(0.04 * sr), int(0.015 * sr)
    min_lag, max_lag = int(sr / 450), int(sr / 70)
    f0s = []
    if len(wav) > win:
        for s in range(0, len(wav) - win, hop):
            seg = wav[s : s + win]
            if np.sqrt(np.mean(seg ** 2)) < 0.015:
                continue
            seg = seg - seg.mean()
            ac = np.correlate(seg, seg, mode="full")[win - 1 :]
            if ac[0] <= 1e-8:
                continue
            ac = ac / ac[0]
            sub = ac[min_lag:max_lag]
            if len(sub) == 0:
                continue
            idx = int(np.argmax(sub))
            if sub[idx] > 0.55:
                f0s.append(sr / float(min_lag + idx))

    return {
        "dur": dur,
        "wps": n_words / dur,
        "rms_db": rms_db,
        "hf4k": hf4k,
        "f0_mean": float(np.mean(f0s)) if f0s else 0.0,
        "f0_std": float(np.std(f0s)) if len(f0s) > 2 else 0.0,
        "voiced_frac": len(f0s) / max(1, (len(wav) - win) // hop),
    }


def check_instruction_leakage(situation: str, hyp: str, target_text: str) -> bool:
    def _toks(s: str) -> list[str]:
        return [w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOPWORDS and len(w) >= 3]
    sit_t = _toks(situation)
    hyp_t = set(_toks(hyp))
    tgt_t = set(_toks(target_text))
    # Only flag words unique to the situation (not accidentally in target_text)
    sit_uniq = [w for w in sit_t if w not in tgt_t]
    hits = sum(1 for w in sit_uniq if w in hyp_t)
    return hits >= 2


@torch.inference_mode()
def eval_expresso(model, vae, tok, spk_ext, args, device: torch.device) -> dict:
    ds = json.loads(args.expresso_dev.read_text(encoding="utf-8"))
    utts = ds["utterances"]
    lats = torch.load(args.expresso_latents, map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(args.expresso_spk, map_location="cpu", weights_only=True)

    by_style: dict[str, list[dict]] = defaultdict(list)
    for p in ds["pairs"]:
        if p["style"] in CORE_STYLES:
            by_style[p["style"]].append(p)

    results = {}
    for ablate_mode in ["normal", "k_inst_zero"]:
        ablate_flag = (ablate_mode == "k_inst_zero")
        out_dir = args.out_dir / f"expresso_{ablate_mode}"
        out_dir.mkdir(parents=True, exist_ok=True)
        wav_paths, meta_list = [], []

        for st in CORE_STYLES:
            pairs = by_style[st][: args.n_per_style]
            tmpls = EXPRESSO_TEMPLATES[st]["test"]
            for i, p in enumerate(pairs):
                pu, tu = utts[p["prompt_utt_id"]], utts[p["target_utt_id"]]
                sit = tmpls[i % len(tmpls)]
                p_txt = re.sub(r"\s+", " ", pu["text"].replace("*", "").strip())
                t_txt = re.sub(r"\s+", " ", tu["text"].replace("*", "").strip())
                c_ids, u_ids, c_m, u_m, inst_len = tokenize_phase1_pair(tok, sit, p_txt, t_txt, device)
                pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                gen = torch.Generator(device=device).manual_seed(42 + i)
                z_hat, reason, _ = model.generate_latents(
                    c_ids, u_ids, pz, speaker_emb=spk,
                    nfe=args.nfe, cfg_scale=1.5, noise_scale=0.8, sway_coef=-0.5, generator=gen,
                    cond_lora_mask=c_m, uncond_lora_mask=u_m,
                    inst_len=inst_len, ablate_inst_kv=ablate_flag,
                )
                if z_hat.shape[0] == 0:
                    y_np = np.zeros(int(0.5 * SR), dtype=np.float32)
                else:
                    wav_t, _ = vae.decode(z_hat.unsqueeze(0))
                    y_np = wav_t[0, 0].clamp(-1.0, 1.0).cpu().float().numpy()
                wp = out_dir / f"{st}_{i:02d}.wav"
                sf.write(str(wp), y_np, SR, subtype="PCM_16")
                wav_paths.append(str(wp))
                n_words = max(1, len(normalize_wer_text(t_txt).split()))
                ac = acoustic_stats(y_np, n_words)
                g_spk = spk_ext.extract_waveform(torch.from_numpy(y_np), SR)
                sim = F.cosine_similarity(g_spk.view(1, -1), spk.cpu().view(1, -1)).item()
                meta_list.append({"style": st, "situation": sit, "target": t_txt, "reason": reason, "sim": sim, **ac})

        hyps = transcribe_batch_faster_whisper(wav_paths, Path(args.faster_whisper_dir), args.faster_whisper_python)
        per_style = {}
        tot_s = tot_d = tot_i = tot_n = tot_leak = 0
        for st in CORE_STYLES:
            st_items = [(m, h) for m, h in zip(meta_list, hyps) if m["style"] == st]
            s_s = s_d = s_i = s_n = s_leak = 0
            for m, h in st_items:
                rw, hw = normalize_wer_text(m["target"]).split(), normalize_wer_text(h).split()
                s, d, ins, n = compute_sdi(rw, hw)
                s_s += s; s_d += d; s_i += ins; s_n += n
                if check_instruction_leakage(m["situation"], h, m["target"]):
                    s_leak += 1
            tot_s += s_s; tot_d += s_d; tot_i += s_i; tot_n += s_n; tot_leak += s_leak
            f0_vals = [m["f0_mean"] for m, _ in st_items if m["f0_mean"] > 0]
            per_style[st] = {
                "n": len(st_items),
                "wer": round((s_s + s_d + s_i) / max(1, s_n) * 100, 2),
                "ilr": round(s_leak / max(1, len(st_items)) * 100, 2),
                "sim": round(float(np.mean([m["sim"] for m, _ in st_items])), 4),
                "rms_db": round(float(np.mean([m["rms_db"] for m, _ in st_items])), 2),
                "wps": round(float(np.mean([m["wps"] for m, _ in st_items])), 2),
                "hf4k": round(float(np.mean([m["hf4k"] for m, _ in st_items])), 4),
                "f0_mean": round(float(np.mean(f0_vals)) if f0_vals else 0.0, 1),
                "f0_std": round(float(np.mean([m["f0_std"] for m, _ in st_items])), 1),
                "voiced_frac": round(float(np.mean([m["voiced_frac"] for m, _ in st_items])), 3),
            }
        results[ablate_mode] = {
            "overall_wer": round((tot_s + tot_d + tot_i) / max(1, tot_n) * 100, 2),
            "overall_ilr": round(tot_leak / max(1, len(meta_list)) * 100, 2),
            "per_style": per_style,
        }
    return results


@torch.inference_mode()
def eval_dev200_preservation(model, vae, tok, spk_ext, args, device: torch.device) -> dict:
    ds = json.loads(args.dev200_json.read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"]
    lats = torch.load(args.dev200_latents, map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(args.dev200_spk, map_location="cpu", weights_only=True)
    out_dir = args.out_dir / "dev200_neutral"
    out_dir.mkdir(parents=True, exist_ok=True)
    neut_tmpls = EXPRESSO_TEMPLATES["default"]["test"]

    wav_paths, refs, sims = [], [], []
    for i, p in enumerate(pairs):
        pu, tu = utts[p["prompt_utt_id"]], utts[p["target_utt_id"]]
        sit = neut_tmpls[i % len(neut_tmpls)]
        c_ids, u_ids, c_m, u_m, _ = tokenize_phase1_pair(tok, sit, pu["text"], tu["text"], device)
        pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        gen = torch.Generator(device=device).manual_seed(42)
        z_hat, _, _ = model.generate_latents(
            c_ids, u_ids, pz, speaker_emb=spk,
            nfe=args.nfe, cfg_scale=1.5, noise_scale=0.8, sway_coef=-0.5, generator=gen,
            cond_lora_mask=c_m, uncond_lora_mask=u_m,
        )
        wav_t, _ = vae.decode(z_hat.unsqueeze(0))
        y_np = wav_t[0, 0].clamp(-1.0, 1.0).cpu().float().numpy()
        wp = out_dir / f"pair-{i:04d}.wav"
        sf.write(str(wp), y_np, SR, subtype="PCM_16")
        wav_paths.append(str(wp))
        refs.append(tu.get("normalized_text", tu["text"]))
        g_spk = spk_ext.extract_waveform(torch.from_numpy(y_np), SR)
        sims.append(F.cosine_similarity(g_spk.view(1, -1), spk.cpu().view(1, -1)).item())

    hyps = transcribe_batch_faster_whisper(wav_paths, Path(args.faster_whisper_dir), args.faster_whisper_python)
    ts = td = ti = tn = 0
    for r, h in zip(refs, hyps):
        s, d, ins, n = compute_sdi(normalize_wer_text(r).split(), normalize_wer_text(h).split())
        ts += s; td += d; ti += ins; tn += n
    return {
        "n": len(pairs),
        "wer": round((ts + td + ti) / max(1, tn) * 100, 2),
        "S": ts, "D": td, "I": ti, "N": tn,
        "sim": round(float(np.mean(sims)), 4),
    }



@torch.inference_mode()
def eval_unseen_speaker_style_transfer(model, vae, tok, spk_ext, args, device: torch.device) -> dict:
    """Zero-shot cross-speaker style transfer on UNSEEN dev200 speakers (tests speaker-style disentanglement!)."""
    ds = json.loads(args.dev200_json.read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"]
    lats = torch.load(args.dev200_latents, map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(args.dev200_spk, map_location="cpu", weights_only=True)

    # Pick 12 distinct unseen speakers from dev200
    seen_spk, chosen = set(), []
    for p in pairs:
        sid = utts[p["prompt_utt_id"]]["speaker_id"]
        if sid not in seen_spk:
            seen_spk.add(sid)
            chosen.append(p)
        if len(chosen) >= 12:
            break

    styles = ("default", "whisper", "happy", "sad", "laughing")
    results = {}
    for ablate_mode in ["normal", "k_inst_zero"]:
        ablate_flag = (ablate_mode == "k_inst_zero")
        out_dir = args.out_dir / f"unseen_spk_{ablate_mode}"
        out_dir.mkdir(parents=True, exist_ok=True)
        wav_paths, meta_list = [], []
        for st in styles:
            tmpls = EXPRESSO_TEMPLATES[st]["test"]
            for i, p in enumerate(chosen):
                pu, tu = utts[p["prompt_utt_id"]], utts[p["target_utt_id"]]
                sit = tmpls[i % len(tmpls)]
                c_ids, u_ids, c_m, u_m, inst_len = tokenize_phase1_pair(tok, sit, pu["text"], tu["text"], device)
                pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                gen = torch.Generator(device=device).manual_seed(100 + i)
                z_hat, _, _ = model.generate_latents(
                    c_ids, u_ids, pz, speaker_emb=spk,
                    nfe=args.nfe, cfg_scale=1.5, noise_scale=0.8, sway_coef=-0.5, generator=gen,
                    cond_lora_mask=c_m, uncond_lora_mask=u_m,
                    inst_len=inst_len, ablate_inst_kv=ablate_flag,
                )
                wav_t, _ = vae.decode(z_hat.unsqueeze(0)) if z_hat.shape[0] > 0 else (torch.zeros(1, 1, int(0.5 * SR)), None)
                y_np = wav_t[0, 0].clamp(-1.0, 1.0).cpu().float().numpy()
                wp = out_dir / f"{st}_{i:02d}.wav"
                sf.write(str(wp), y_np, SR, subtype="PCM_16")
                wav_paths.append(str(wp))
                n_w = max(1, len(normalize_wer_text(tu["text"]).split()))
                ac = acoustic_stats(y_np, n_w)
                g_spk = spk_ext.extract_waveform(torch.from_numpy(y_np), SR)
                sim = F.cosine_similarity(g_spk.view(1, -1), spk.cpu().view(1, -1)).item()
                meta_list.append({"style": st, "situation": sit, "target": tu["text"], "sim": sim, **ac})

        hyps = transcribe_batch_faster_whisper(wav_paths, Path(args.faster_whisper_dir), args.faster_whisper_python)
        per_st = {}
        for st in styles:
            items = [(m, h) for m, h in zip(meta_list, hyps) if m["style"] == st]
            s_s = s_d = s_i = s_n = s_lk = 0
            for m, h in items:
                s, d, ins, n = compute_sdi(normalize_wer_text(m["target"]).split(), normalize_wer_text(h).split())
                s_s += s; s_d += d; s_i += ins; s_n += n
                if check_instruction_leakage(m["situation"], h, m["target"]):
                    s_lk += 1
            f0v = [m["f0_mean"] for m, _ in items if m["f0_mean"] > 0]
            per_st[st] = {
                "n": len(items),
                "wer": round((s_s + s_d + s_i) / max(1, s_n) * 100, 2),
                "ilr": round(s_lk / max(1, len(items)) * 100, 2),
                "sim": round(float(np.mean([m["sim"] for m, _ in items])), 4),
                "rms_db": round(float(np.mean([m["rms_db"] for m, _ in items])), 2),
                "wps": round(float(np.mean([m["wps"] for m, _ in items])), 2),
                "hf4k": round(float(np.mean([m["hf4k"] for m, _ in items])), 4),
                "f0_mean": round(float(np.mean(f0v)) if f0v else 0.0, 1),
                "voiced_frac": round(float(np.mean([m["voiced_frac"] for m, _ in items])), 3),
            }
        results[ablate_mode] = per_st
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--vae-checkpoint", type=Path, required=True)
    ap.add_argument("--mimi-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--campplus-onnx", type=Path, required=True)
    ap.add_argument("--expresso-dev", type=Path, required=True)
    ap.add_argument("--expresso-latents", type=Path, required=True)
    ap.add_argument("--expresso-spk", type=Path, required=True)
    ap.add_argument("--dev200-json", type=Path, required=True)
    ap.add_argument("--dev200-latents", type=Path, required=True)
    ap.add_argument("--dev200-spk", type=Path, required=True)
    ap.add_argument("--n-per-style", type=int, default=15)
    ap.add_argument("--nfe", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--faster-whisper-dir", default="/home/guozhengwei/projects/DiTReducio/checkpoints/eval/faster-whisper-large-v3")
    ap.add_argument("--faster-whisper-python", default="/home/guozhengwei/projects/DiTReducio/.venv/bin/python")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_mot_lm_from_ckpt(args.checkpoint, args.model_dir, str(device), "fp32")
    vae = load_mimi_vae(str(args.vae_checkpoint), device=str(device), mimi_dir=str(args.mimi_dir))
    spk_ext = CampplusExtractor(args.campplus_onnx, num_threads=2)

    print("[eval-P1] 1/2 dev200 Neutral Preservation...", flush=True)
    d200 = eval_dev200_preservation(model, vae, tok, spk_ext, args, device)
    print(f"  dev200 (nfe={args.nfe}): WER={d200['wer']:.2f}% SIM={d200['sim']:.4f}", flush=True)

    print("[eval-P1] 2/3 Expresso Unseen-Template + K_inst Zeroing Causal Probe...", flush=True)
    exp_res = eval_expresso(model, vae, tok, spk_ext, args, device)

    print("[eval-P1] 3/3 Unseen-Speaker Zero-Shot Style Transfer (12 dev200 speakers x 5 styles)...", flush=True)
    unseen_res = eval_unseen_speaker_style_transfer(model, vae, tok, spk_ext, args, device)

    out_p = args.out_dir / "summary_phase1.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"dev200": d200, "expresso": exp_res, "unseen_speakers": unseen_res}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Expresso Unseen-Template Summary (Normal vs K_inst=0) ===")
    print(f"  Overall ILR (Instruction Leakage Rate): normal={exp_res['normal']['overall_ilr']:.2f}% | k_inst_zero={exp_res['k_inst_zero']['overall_ilr']:.2f}%")
    print(f"  {'Style':11s} | {'dB(N/Z)':13s} | {'wps(N/Z)':11s} | {'F0(N/Z)':13s} | {'vfrac(N/Z)':13s} | {'HF4k(N/Z)':13s} | {'SIM':6s}")
    for st in CORE_STYLES:
        a, b = exp_res["normal"]["per_style"][st], exp_res["k_inst_zero"]["per_style"][st]
        print(
            f"  {st:11s} | {a['rms_db']:5.1f}/{b['rms_db']:5.1f}  "
            f"| {a['wps']:4.2f}/{b['wps']:4.2f}  "
            f"| {a['f0_mean']:5.1f}/{b['f0_mean']:5.1f}  "
            f"| {a['voiced_frac']:5.3f}/{b['voiced_frac']:5.3f}  "
            f"| {a['hf4k']:5.3f}/{b['hf4k']:5.3f}  | {a['sim']:.4f}"
        )



    print("\n=== Unseen-Speaker Zero-Shot Style Transfer (12 dev200 speakers, Normal vs K_inst=0) ===")
    for st in ("default", "whisper", "happy", "sad", "laughing"):
        a, b = unseen_res["normal"][st], unseen_res["k_inst_zero"][st]
        print(
            f"  {st:10s} | WER={a['wer']:5.2f}% ILR={a['ilr']:4.1f}% SIM={a['sim']:.4f} "
            f"| dB={a['rms_db']:5.1f}/{b['rms_db']:5.1f} wps={a['wps']:4.2f}/{b['wps']:4.2f} "
            f"F0={a['f0_mean']:5.1f}/{b['f0_mean']:5.1f} vfrac={a['voiced_frac']:5.3f}/{b['voiced_frac']:5.3f} HF4k={a['hf4k']:5.3f}/{b['hf4k']:5.3f}"
        )


if __name__ == "__main__":
    main()
