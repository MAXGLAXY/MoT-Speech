"""Phase 4.1: True Chunk-by-Chunk Streaming Benchmark & Consistency Test.

Measures:
  1. Consistency test (n=10 dev200, identical 2.1b z_hat): Mel L1/max diff & duration match across
     `full` vs `aligned_25tok` vs `fast_8z` vs `fast_6z`.
  2. True end-to-end streaming benchmark on dev200 (n=200):
     - Exact TTFA (p50 / p90 / p95 / mean), split into short (<=10w) vs long (>10w),
       both warm-prompt (from text-end) and cold-prompt (+ prompt prep time).
     - True streaming TOTAL_RTF, WER, Hard-Text WER, PLR, CAM++ SIM (saves 000.wav..199.wav + summary.json
       for WavLM SIM-o & WER paired bootstrap vs non-chunked A1).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS, SR
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.run_p0_a0_0_oracle import eval_wavs_and_save_summary

ROOT = Path.home() / "projects/cosyvoice2-speed"
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"


def pct_stats(vals_ms: list[float]) -> dict:
    arr = np.asarray(vals_ms, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean_ms": round(float(arr.mean()), 1),
        "p50_ms": round(float(np.percentile(arr, 50)), 1),
        "p90_ms": round(float(np.percentile(arr, 90)), 1),
        "p95_ms": round(float(np.percentile(arr, 95)), 1),
        "max_ms": round(float(arr.max()), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, required=True)
    ap.add_argument("--adapter-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-dev", type=int, default=200)
    ap.add_argument("--n-consistency", type=int, default=10)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tts = MoTStreamingTTS(args.lm_ckpt, args.adapter_ckpt, MODEL_DIR, CV2_DIR, device="cuda:0", max_cache_len=512)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")

    dev_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    dev_pairs = dev_ds["pairs"][: args.max_dev]
    dev_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    dev_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)
    dev_mel = torch.load(ROOT / "runs/mot-v1/p0_a0_cv2flow/cache_eval_s3_mel.pt", map_location="cpu", weights_only=True)["dev_mel"]
    zhat_dev = torch.load(ROOT / "runs/mot-v1/p0_a1_100h/cache_eval_21b_zhat_cg512.pt", map_location="cpu", weights_only=True)["dev"]["z_hat"]

    # Warmup CUDAGraph & HiFT cleanly
    p0 = dev_pairs[0]
    pc0 = tts.prepare_prompt(
        dev_ds["utterances"][p0["prompt_utt_id"]]["text"],
        dev_lats[p0["prompt_utt_id"]],
        dev_mel[p0["prompt_utt_id"]],
        dev_spks[p0["prompt_utt_id"]],
    )
    for _ in range(2):
        _ = list(tts.synthesize_stream(pc0, dev_ds["utterances"][p0["target_utt_id"]]["text"], chunk_mode="fast_8z", flow_nfe=6, seed=42))

    # 1. Chunk-by-chunk vs Full Consistency Test (identical fixed 2.1b z_hat)
    print(f"[4.1 1/2] Running chunk consistency test on n={min(args.n_consistency, len(dev_pairs))} dev200 pairs...", flush=True)
    cons_report = {}
    for cmode in ("aligned_25tok", "fast_8z", "fast_6z"):
        mel_l1s, mel_maxs, dur_diffs_ms = [], [], []
        for p in dev_pairs[: args.n_consistency]:
            pu, pid = p["prompt_utt_id"], p["pair_id"]
            pc = tts.prepare_prompt(dev_ds["utterances"][pu]["text"], dev_lats[pu], dev_mel[pu], dev_spks[pu])
            zh = zhat_dev[pid]
            wav_full, mel_full, _ = tts.render_from_zhat_stream(pc, zh, chunk_mode="full", n_timesteps=6)
            wav_str, mel_str, _ = tts.render_from_zhat_stream(pc, zh, chunk_mode=cmode, n_timesteps=6)
            L = min(mel_full.shape[2], mel_str.shape[2])
            diff = (mel_full[:, :, :L] - mel_str[:, :, :L]).abs()
            mel_l1s.append(float(diff.mean().item()))
            mel_maxs.append(float(diff.max().item()))
            dur_diffs_ms.append(abs(len(wav_full) - len(wav_str)) / SR * 1000.0)
        cons_report[cmode] = {
            "n": min(args.n_consistency, len(dev_pairs)),
            "mel_mean_l1_vs_full": round(float(np.mean(mel_l1s)), 4),
            "mel_max_abs_vs_full": round(float(np.mean(mel_maxs)), 4),
            "wav_dur_diff_ms_max": round(float(np.max(dur_diffs_ms)), 2),
        }
        print(f"  [Consistency {cmode:13s}] {cons_report[cmode]}", flush=True)

    # 2. True End-to-End Streaming Benchmarks on dev200
    print(f"[4.1 2/2] Running true chunk-by-chunk end-to-end streaming on dev200 (n={len(dev_pairs)})...", flush=True)
    bench_specs = [
        ("stream_fast8z_nfe6",    "fast_8z",       6),
        ("stream_fast8z_nfe4",    "fast_8z",       4),
        ("stream_aligned25_nfe6", "aligned_25tok", 6),
        ("stream_fast6z_nfe6",    "fast_6z",       6),
    ]
    full_report = {"consistency": cons_report, "benchmarks": {}}

    for tag, cmode, fnfe in bench_specs:
        sub_dir = args.out_dir / tag
        sub_dir.mkdir(parents=True, exist_ok=True)
        wav_paths, durs, total_secs = [], [], []
        ttfa_all, ttfa_cold_all, ttfa_short, ttfa_long = [], [], [], []
        first_chunk_audio_ms, n_chunks_list = [], []

        for i, p in enumerate(dev_pairs):
            pu_id, tu_id = p["prompt_utt_id"], p["target_utt_id"]
            pu, tu = dev_ds["utterances"][pu_id], dev_ds["utterances"][tu_id]
            pc = tts.prepare_prompt(pu["text"], dev_lats[pu_id], dev_mel[pu_id], dev_spks[pu_id])

            chunks = list(tts.synthesize_stream(
                pc, tu["text"],
                chunk_mode=cmode, cfg_scale=2.0, lm_nfe=4, noise_scale=0.5, sway_coef=-0.5,
                flow_nfe=fnfe, seed=42 + i,
            ))
            pcm_full = np.concatenate([c.pcm for c in chunks]) if chunks else np.zeros(SR // 10, dtype=np.float32)
            wp = sub_dir / f"{i:03d}.wav"
            sf.write(str(wp), pcm_full, SR, subtype="PCM_16")
            wav_paths.append(str(wp))
            dur = len(pcm_full) / float(SR)
            durs.append(dur)
            tot_s = chunks[-1].emit_wall_sec if chunks else 0.0
            total_secs.append(tot_s)

            t_first_ms = chunks[0].emit_wall_sec * 1000.0
            t_cold_ms = (chunks[0].emit_wall_sec + pc.prep_sec) * 1000.0
            ttfa_all.append(t_first_ms)
            ttfa_cold_all.append(t_cold_ms)
            first_chunk_audio_ms.append(len(chunks[0].pcm) / float(SR) * 1000.0)
            n_chunks_list.append(len(chunks))

            nw = len(tu["text"].split())
            if nw <= 10:
                ttfa_short.append(t_first_ms)
            else:
                ttfa_long.append(t_first_ms)

        # Save summary.json (put full wall time into ar_sec=0, dec_sec=tot_s so total_rtf == exact end-to-end streaming RTF)
        summ = eval_wavs_and_save_summary(
            dev_ds, dev_pairs, wav_paths, durs, [0.0] * len(dev_pairs), total_secs, dev_spks, spk_ext, sub_dir
        )
        ov = summ["overall"]
        entry = {
            "chunk_mode": cmode,
            "flow_nfe": fnfe,
            "overall": ov,
            "hard_text": summ["hard_text"],
            "ttfa_warm_prompt": pct_stats(ttfa_all),
            "ttfa_cold_prompt": pct_stats(ttfa_cold_all),
            "ttfa_short_le10w": pct_stats(ttfa_short),
            "ttfa_long_gt10w": pct_stats(ttfa_long),
            "first_chunk_audio_ms_mean": round(float(np.mean(first_chunk_audio_ms)), 1),
            "avg_chunks_per_utt": round(float(np.mean(n_chunks_list)), 2),
        }
        full_report["benchmarks"][tag] = entry
        print(
            f"[{tag:22s}] WER={ov['wer']*100:.2f}% | Hard={summ['hard_text']['wer']*100:.2f}% | PLR={ov['plr_pct']:.3f}% "
            f"| CAM++={ov['sim']:.4f} | StreamRTF={ov['total_rtf']:.4f} "
            f"| TTFA p50={entry['ttfa_warm_prompt']['p50_ms']:.0f}ms / p90={entry['ttfa_warm_prompt']['p90_ms']:.0f}ms "
            f"(1st_audio={entry['first_chunk_audio_ms_mean']:.0f}ms, chunks={entry['avg_chunks_per_utt']:.2f})",
            flush=True,
        )

    full_report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (args.out_dir / "phase4_1_streaming_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"[4.1] Report saved -> {args.out_dir / 'phase4_1_streaming_report.json'} ({full_report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
