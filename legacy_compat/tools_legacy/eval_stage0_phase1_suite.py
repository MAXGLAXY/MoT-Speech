"""Stage 0 Zero-Training Phase 1 Diagnostic Suite:
  A1. Parler-TTS LibriTTS-R Unseen-Speaker Prosody Eval (default / fast / slow / expressive / monotone)
      across 15 unseen dev200 speakers using UNSEEN test deworded templates.
  A2. Expresso Seen-Speaker In-Domain Instruction-Swap Causal Probe (replaces OOD K_inst=0 artifact).
      Fixes the exact same Neutral prompt + target text + seed and swaps ONLY the unseen deworded
      situation template across [default, happy, sad, whisper, laughing, enunciated].
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.llm.phase1_deworded_prompts import EXPRESSO_TEMPLATES, PARLER_TEMPLATES
from mot_speech.utils.speaker_utils import CampplusExtractor
from mot_speech.utils.wer_eval import compute_sdi, normalize_wer_text, transcribe_batch_faster_whisper
from tools.eval_phase1_instruct import acoustic_stats, check_instruction_leakage, tokenize_phase1_pair

ROOT = Path.home() / "projects/cosyvoice2-speed"
CKPT = ROOT / "runs/mot-v1/phase1-perseg-instruct-4ep/ep4/last.pt"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
MIMI_DIR = ROOT / "pretrained_models/mimi"
VAE_CKPT = ROOT / "runs/mimi-vae/mimi-vae-32d-v2-stageA20k-denoise/best.pt"
CAMPPLUS = ROOT / "pretrained_models/acoustic_backend/campplus.onnx"
WHISPER_DIR = Path("/home/guozhengwei/projects/DiTReducio/checkpoints/eval/faster-whisper-large-v3")
WHISPER_PY = "/home/guozhengwei/projects/DiTReducio/.venv/bin/python"
SR = 24000


def summarize_group(items: list[tuple[dict, str]]) -> dict:
    ss = sd = si = sn = lk = 0
    for m, h in items:
        s, d, ins, n = compute_sdi(normalize_wer_text(m["target"]).split(), normalize_wer_text(h).split())
        ss += s; sd += d; si += ins; sn += n
        if check_instruction_leakage(m["situation"], h, m["target"]):
            lk += 1
    f0v = [m["f0_mean"] for m, _ in items if m["f0_mean"] > 0]
    return {
        "n": len(items),
        "wer": round((ss + sd + si) / max(1, sn) * 100, 2),
        "ilr": round(lk / max(1, len(items)) * 100, 2),
        "sim": round(float(np.mean([m["sim"] for m, _ in items])), 4),
        "rms_db": round(float(np.mean([m["rms_db"] for m, _ in items])), 2),
        "wps": round(float(np.mean([m["wps"] for m, _ in items])), 2),
        "f0": round(float(np.mean(f0v)) if f0v else 0.0, 1),
        "f0_std": round(float(np.mean([m["f0_std"] for m, _ in items])), 1),
        "vfrac": round(float(np.mean([m["voiced_frac"] for m, _ in items])), 3),
        "dur_s": round(float(np.mean([m["dur_s"] for m, _ in items])), 2),
    }


def run_eval_mode(model, tok, vae, spk_ext, device, jobs: list[dict], out_dir: Path, cfg_scale: float = 1.5):
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_paths, metas = [], []
    for j in jobs:
        c_ids, u_ids, c_m, u_m, _ = tokenize_phase1_pair(tok, j["situation"], j["prompt_text"], j["target_text"], device)
        pz = j["pz"].to(device=device, dtype=torch.float32)
        spk = j["spk"].to(device=device, dtype=torch.float32)
        gen = torch.Generator(device=device).manual_seed(j["seed"])
        z, reason, _ = model.generate_latents(
            c_ids, u_ids, pz, speaker_emb=spk,
            nfe=4, cfg_scale=cfg_scale, noise_scale=0.8, sway_coef=-0.5, generator=gen,
            cond_lora_mask=c_m, uncond_lora_mask=u_m,
        )
        with torch.inference_mode():
            wav_t, _ = vae.decode(z.unsqueeze(0)) if z.shape[0] > 0 else (torch.zeros(1, 1, int(0.5 * SR)), None)
        y_np = wav_t[0, 0].clamp(-1.0, 1.0).cpu().float().numpy()
        wp = out_dir / f"{j['tag']}.wav"
        sf.write(str(wp), y_np, SR, subtype="PCM_16")
        wav_paths.append(str(wp))
        n_w = max(1, len(normalize_wer_text(j["target_text"]).split()))
        ac = acoustic_stats(y_np, n_w)
        ac["dur_s"] = round(len(y_np) / SR, 3)
        g_spk = spk_ext.extract_waveform(torch.from_numpy(y_np), SR)
        sim = F.cosine_similarity(g_spk.view(1, -1), spk.cpu().view(1, -1)).item()
        metas.append({
            "bucket": j["bucket"],
            "speaker": j["speaker"],
            "target": j["target_text"],
            "situation": j["situation"],
            "reason": reason,
            "sim": sim,
            **ac,
        })
    hyps = transcribe_batch_faster_whisper(wav_paths, WHISPER_DIR, WHISPER_PY)
    return metas, hyps


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v1/stage0_phase1_suite")
    ap.add_argument("--n-parler-spk", type=int, default=15)
    ap.add_argument("--n-swap-pairs", type=int, default=15)
    ap.add_argument("--cfg-scale", type=float, default=1.5)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Stage0-Suite] Loading ckpt={args.ckpt} | vae={VAE_CKPT.name} | device={torch.cuda.get_device_name(0)}")
    model, tok = load_mot_lm_from_ckpt(str(args.ckpt), str(MODEL_DIR), device=device)
    model.eval()
    vae = load_mimi_vae(str(VAE_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    spk_ext = CampplusExtractor(CAMPPLUS, num_threads=2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"ckpt": str(args.ckpt), "vae": str(VAE_CKPT), "cfg_scale": args.cfg_scale}

    # --- A1: Parler Unseen-Speaker Prosody Eval ---
    ds = json.loads((ROOT / "runs/mot-v1/benchmarks/dev200.json").read_text())
    utts, pairs = ds["utterances"], ds["pairs"]
    lats = torch.load(ROOT / "runs/mot-v1/benchmarks/latents_dev200.pt", map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(ROOT / "runs/mot-v1/benchmarks/spk_dev200.pt", map_location="cpu", weights_only=True)

    seen_spk, chosen_dev = set(), []
    for p in pairs:
        sid = utts[p["prompt_utt_id"]]["speaker_id"]
        if sid not in seen_spk:
            seen_spk.add(sid)
            chosen_dev.append(p)
        if len(chosen_dev) >= args.n_parler_spk:
            break

    parler_buckets = ["default", "fast", "slow", "expressive", "monotone"]
    parler_jobs = []
    for bkt in parler_buckets:
        tmpls = EXPRESSO_TEMPLATES["default"]["test"] if bkt == "default" else PARLER_TEMPLATES[bkt]["test"]
        for i, p in enumerate(chosen_dev):
            pu, tu = utts[p["prompt_utt_id"]], utts[p["target_utt_id"]]
            parler_jobs.append({
                "tag": f"parler_{bkt}_{i:02d}",
                "bucket": bkt,
                "speaker": pu["speaker_id"],
                "situation": tmpls[i % len(tmpls)],
                "prompt_text": pu["text"],
                "target_text": tu["text"],
                "pz": lats[p["prompt_utt_id"]],
                "spk": spks[p["prompt_utt_id"]],
                "seed": 200 + i,
            })

    print(f"\n[A1] Running Parler unseen-speaker prosody eval ({len(parler_jobs)} jobs)...")
    p_metas, p_hyps = run_eval_mode(model, tok, vae, spk_ext, device, parler_jobs, args.out_dir / "parler_unseen", args.cfg_scale)
    p_res = {}
    print("=== A1: Parler Unseen-Speaker Prosody (unseen test templates) ===")
    for bkt in parler_buckets:
        its = [(m, h) for m, h in zip(p_metas, p_hyps) if m["bucket"] == bkt]
        r = summarize_group(its)
        p_res[bkt] = r
        print(
            f"  {bkt:10s} | n={r['n']:2d} WER={r['wer']:5.2f}% ILR={r['ilr']:4.2f}% SIM={r['sim']:.4f} "
            f"| dB={r['rms_db']:5.1f} wps={r['wps']:4.2f} F0={r['f0']:5.1f} (sd={r['f0_std']:4.1f}) vfrac={r['vfrac']:.3f} dur={r['dur_s']:.2f}s"
        )
    summary["parler_unseen"] = p_res

    # --- A2: Expresso Seen-Speaker In-Domain Instruction-Swap Causal Probe ---
    exp_dev = json.loads((ROOT / "runs/mot-v1/benchmarks/expresso_dev.json").read_text())
    e_utts = exp_dev["utterances"]
    e_pairs = exp_dev["pairs"]
    e_lats = torch.load(ROOT / "runs/mot-v1/manifests/latents_expresso.pt", map_location="cpu", weights_only=True)["latents"]
    e_spks = torch.load(ROOT / "runs/mot-v1/manifests/spk_expresso.pt", map_location="cpu", weights_only=True)

    # Pick Neutral (default) prompt-target pairs balanced across speakers
    neutral_pairs = [p for p in e_pairs if p.get("target_style", p.get("style", "")) == "default"]
    if not neutral_pairs:
        neutral_pairs = e_pairs
    chosen_swap = neutral_pairs[:args.n_swap_pairs]
    # Balance speakers if possible
    by_spk: dict[str, list[dict]] = {}
    for p in neutral_pairs:
        sid = e_utts[p["prompt_utt_id"]]["speaker_id"]
        by_spk.setdefault(sid, []).append(p)
    balanced = []
    idx_k = 0
    while len(balanced) < args.n_swap_pairs:
        added = False
        for sid in sorted(by_spk):
            if idx_k < len(by_spk[sid]) and len(balanced) < args.n_swap_pairs:
                balanced.append(by_spk[sid][idx_k])
                added = True
        if not added:
            break
        idx_k += 1
    chosen_swap = balanced

    swap_styles = ["default", "happy", "sad", "whisper", "laughing", "enunciated"]
    swap_jobs = []
    for st in swap_styles:
        tmpls = EXPRESSO_TEMPLATES[st]["test"]
        for i, p in enumerate(chosen_swap):
            pu, tu = e_utts[p["prompt_utt_id"]], e_utts[p["target_utt_id"]]
            swap_jobs.append({
                "tag": f"swap_{st}_{i:02d}",
                "bucket": st,
                "speaker": pu["speaker_id"],
                "situation": tmpls[i % len(tmpls)],
                "prompt_text": pu["text"],
                "target_text": tu["text"],
                "pz": e_lats[p["prompt_utt_id"]],
                "spk": e_spks[p["prompt_utt_id"]],
                "seed": 300 + i,
            })

    print(f"\n[A2] Running Expresso in-domain instruction-swap probe ({len(swap_jobs)} jobs)...")
    s_metas, s_hyps = run_eval_mode(model, tok, vae, spk_ext, device, swap_jobs, args.out_dir / "expresso_indomain_swap", args.cfg_scale)
    s_res = {}
    print("=== A2: Expresso Seen-Speaker In-Domain Instruction Swap (same prompt, target, seed) ===")
    for st in swap_styles:
        its = [(m, h) for m, h in zip(s_metas, s_hyps) if m["bucket"] == st]
        r = summarize_group(its)
        s_res[st] = r
        print(
            f"  {st:10s} | n={r['n']:2d} WER={r['wer']:5.2f}% ILR={r['ilr']:4.2f}% SIM={r['sim']:.4f} "
            f"| dB={r['rms_db']:5.1f} wps={r['wps']:4.2f} F0={r['f0']:5.1f} (sd={r['f0_std']:4.1f}) vfrac={r['vfrac']:.3f} dur={r['dur_s']:.2f}s"
        )
    summary["expresso_indomain_swap"] = s_res

    out_json = args.out_dir / "summary_stage0_phase1_suite.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
