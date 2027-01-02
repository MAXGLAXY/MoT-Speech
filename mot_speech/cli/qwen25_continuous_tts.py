"""Pure-Eager zero-shot inference & benchmark evaluation for Qwen25ContinuousLM + Mimi-32d-VAE."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import fields
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_THIS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _THIS_DIR in sys.path:
    sys.path.remove(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from mot_speech.cli.continuous_tts import audio_tremble_stats, load_wav_24k
from mot_speech.codec.mimi_vae import HOP, SR, load_mimi_vae
from mot_speech.llm.qwen25_continuous_lm import (
    Qwen25ContinuousConfig,
    Qwen25ContinuousLM,
    build_empty_qwen25_continuous_lm,
    tokenize_text_pair,
)
from mot_speech.utils.speaker_utils import CampplusExtractor


def load_qwen25_lm_from_ckpt(
    ckpt_path: str | Path,
    model_dir: str | Path | None = None,
    device: str = "cuda:0",
    dtype_str: str = "fp32",
) -> tuple[Qwen25ContinuousLM, object]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    valid_fields = {f.name for f in fields(Qwen25ContinuousConfig)}
    cfg_dict = {k: v for k, v in ckpt["config"].items() if k in valid_fields}
    if model_dir is not None:
        cfg_dict["model_dir"] = str(model_dir)
    cfg = Qwen25ContinuousConfig(**cfg_dict)
    model, tokenizer = build_empty_qwen25_continuous_lm(cfg)
    model.load_state_dict(ckpt["model"], strict=True)

    dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    model.to(device=device, dtype=dtype_map[dtype_str])
    model.z_mean = model.z_mean.float()
    model.z_std = model.z_std.float()
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def synthesize_one(
    model: Qwen25ContinuousLM,
    vae,
    tokenizer,
    speaker_extractor: CampplusExtractor | None,
    *,
    prompt_wav_path: str | Path,
    prompt_text: str,
    target_text: str,
    device: torch.device,
    nfe: int = 8,
    cfg_scale: float = 1.5,
    noise_scale: float = 0.8,
    sway_coef: float = -0.5,
    solver: str = "euler",
    stop_threshold: float = 0.5,
    min_frames: int = 4,
    max_frames: int = 200,
    batch_cfg: bool = True,
    warm_decode: bool = True,
    sync_timers: bool = False,
    seed: int = 42,
    prompt_z_cached: torch.Tensor | None = None,
    prompt_spk_cached: torch.Tensor | None = None,
) -> dict:
    wav_p = load_wav_24k(prompt_wav_path)
    if prompt_z_cached is not None:
        prompt_z = prompt_z_cached.to(device=device, dtype=torch.float32)
    else:
        n_p = wav_p.numel()
        l_p = (n_p + HOP - 1) // HOP
        w_in = F.pad(wav_p, (0, l_p * HOP - n_p)).unsqueeze(0).unsqueeze(0).to(device)
        prompt_z = vae.encode(w_in, sample=False)["mu"][0, :l_p].float()

    spk_emb = None
    if model.cfg.speaker_emb_dim > 0:
        if prompt_spk_cached is not None:
            spk_emb = prompt_spk_cached.to(device=device, dtype=torch.float32)
        elif speaker_extractor is not None:
            spk_emb = speaker_extractor.extract_waveform(wav_p, SR).to(device=device, dtype=torch.float32)

    cond_ids, uncond_ids = tokenize_text_pair(tokenizer, prompt_text, target_text, device)
    gen = torch.Generator(device=device).manual_seed(seed)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_total0 = time.perf_counter()

    gen_z, reason, lm_times = model.generate_latents(
        cond_ids, uncond_ids, prompt_z,
        speaker_emb=spk_emb,
        min_frames=min_frames, max_frames=max_frames, stop_threshold=stop_threshold,
        cfg_scale=cfg_scale, nfe=nfe, noise_scale=noise_scale, sway_coef=sway_coef,
        solver=solver, batch_cfg=batch_cfg, sync_timers=sync_timers, generator=gen,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_lm_total = time.perf_counter() - t_total0

    t_dec0 = time.perf_counter()
    if gen_z.shape[0] == 0:
        wav_out = torch.zeros(1, HOP, dtype=torch.float32)
    else:
        if warm_decode and prompt_z.shape[0] > 0:
            z_cat = torch.cat([prompt_z.float(), gen_z.float()], dim=0).unsqueeze(0)
            wav_full, _ = vae.decode(z_cat)
            wav_out = wav_full[0, :, prompt_z.shape[0] * HOP:].clamp(-1.0, 1.0).cpu()
        else:
            wav_full, _ = vae.decode(gen_z.float().unsqueeze(0))
            wav_out = wav_full[0].clamp(-1.0, 1.0).cpu()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_dec = time.perf_counter() - t_dec0
    t_total = t_lm_total + t_dec

    dur_sec = max(1e-6, wav_out.shape[-1] / float(SR))
    raw_lm = max(1e-9, lm_times["ar"] + lm_times["flow"])
    t_ar = t_lm_total * (lm_times["ar"] / raw_lm)
    t_flow = t_lm_total * (lm_times["flow"] / raw_lm)

    return {
        "wav": wav_out,
        "gen_z": gen_z.cpu(),
        "num_frames": int(gen_z.shape[0]),
        "duration_sec": dur_sec,
        "reason": reason,
        "timing_sec": {"ar": t_ar, "flow": t_flow, "lm_total": t_lm_total, "vae_decode": t_dec, "total": t_total},
        "rtf": t_total / dur_sec,
    }


def _bootstrap_ci(records: list[dict], key: str, n_boot: int = 1000, seed: int = 42) -> list[float]:
    if len(records) < 2:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    n = len(records)
    vals = []
    if key == "wer":
        errs = np.array([r["S"] + r["D"] + r["I"] for r in records], dtype=np.float64)
        nw = np.array([r["n_words"] for r in records], dtype=np.float64)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            vals.append(float(errs[idx].sum() / max(1.0, nw[idx].sum())))
    else:
        arr = np.array([r[key] for r in records], dtype=np.float64)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            vals.append(float(arr[idx].mean()))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 5), round(float(hi), 5)]


def evaluate_generated_dir(
    out_dir: Path,
    dataset_path: Path,
    campplus_onnx: Path,
    faster_whisper_dir: str,
    faster_whisper_python: str,
) -> dict:
    from mot_speech.utils.wer_eval import compute_sdi, normalize_wer_text, transcribe_batch_faster_whisper

    ds = json.loads(dataset_path.read_text(encoding="utf-8"))
    utts = ds["utterances"]
    pairs = ds["pairs"]
    spk_ext = CampplusExtractor(campplus_onnx)

    rows, wav_paths = [], []
    for pdir in sorted(out_dir.glob("pair-*")):
        meta_p = pdir / "generation.json"
        wav_p = pdir / "generated.wav"
        if meta_p.exists() and wav_p.exists():
            rows.append((json.loads(meta_p.read_text(encoding="utf-8")), wav_p))
            wav_paths.append(str(wav_p))

    hyps = transcribe_batch_faster_whisper(wav_paths, Path(faster_whisper_dir), faster_whisper_python)

    def _chapter_id(uid: str) -> str:
        sep = "_" if "_" in uid else "-"
        parts = uid.split(sep)
        return sep.join(parts[:2]) if len(parts) >= 2 else uid

    records = []
    for (meta, wav_p), hyp in zip(rows, hyps):
        idx = int(meta["pair_index"])
        pair = pairs[idx]
        p_utt = utts[pair["prompt_utt_id"]]
        t_utt = utts[pair["target_utt_id"]]
        ref_text = t_utt.get("normalized_text", t_utt["text"])
        ref_words = normalize_wer_text(ref_text).split()
        hyp_words = normalize_wer_text(hyp).split()
        s, d, ins, n_w = compute_sdi(ref_words, hyp_words)

        wav_gen = load_wav_24k(wav_p)
        hf_4k, m25 = audio_tremble_stats(wav_gen.numpy(), SR)
        emb_p = F.normalize(spk_ext.extract_file(p_utt["wav_path"]).float(), dim=-1)
        emb_g = F.normalize(spk_ext.extract_waveform(wav_gen, SR).float(), dim=-1)
        sim_all = float(torch.dot(emb_p, emb_g).item())

        half = wav_gen.numel() // 2
        if half >= int(SR * 0.5):
            e1 = F.normalize(spk_ext.extract_waveform(wav_gen[:half], SR).float(), dim=-1)
            e2 = F.normalize(spk_ext.extract_waveform(wav_gen[half:], SR).float(), dim=-1)
            sim_h1 = float(torch.dot(emb_p, e1).item())
            sim_h2 = float(torch.dot(emb_p, e2).item())
            drift = sim_h2 - sim_h1
        else:
            sim_h1, sim_h2, drift = sim_all, sim_all, 0.0

        t_sec = meta["timing_sec"]
        dur = float(meta["duration_sec"])
        records.append({
            "pair_index": idx, "pair_id": pair["pair_id"], "n_words": n_w,
            "S": s, "D": d, "I": ins, "wer": (s + d + ins) / max(1, n_w),
            "input_text": t_utt["text"], "ref": ref_text, "hyp": hyp,
            "sim": sim_all, "sim_h1": sim_h1, "sim_h2": sim_h2, "drift": drift,
            "hf_4k": hf_4k, "m25": m25, "duration_sec": dur, "num_frames": int(meta["num_frames"]),
            "reason": meta["reason"],
            "ar_sec": float(t_sec["ar"]), "flow_sec": float(t_sec["flow"]),
            "dec_sec": float(t_sec["vae_decode"]), "total_sec": float(t_sec["total"]),
            "rtf": float(meta["rtf"]),
            "long_words_gt10": len(ref_words) > 10,
            "cross_chapter": _chapter_id(pair["prompt_utt_id"]) != _chapter_id(pair["target_utt_id"]),
            "is_hard_text": bool(t_utt.get("is_hard_text", False)),
        })

    def _agg(sub: list[dict]) -> dict:
        if not sub:
            return {"count": 0}
        tot_s = sum(r["S"] for r in sub)
        tot_d = sum(r["D"] for r in sub)
        tot_i = sum(r["I"] for r in sub)
        tot_n = sum(r["n_words"] for r in sub)
        tot_dur = sum(r["duration_sec"] for r in sub)
        return {
            "count": len(sub),
            "wer": (tot_s + tot_d + tot_i) / max(1, tot_n),
            "wer_ci95": _bootstrap_ci(sub, "wer"),
            "S": tot_s, "D": tot_d, "I": tot_i, "N": tot_n,
            "sim": float(np.mean([r["sim"] for r in sub])),
            "sim_ci95": _bootstrap_ci(sub, "sim"),
            "drift": float(np.mean([r["drift"] for r in sub])),
            "m25": float(np.mean([r["m25"] for r in sub])),
            "ar_rtf": sum(r["ar_sec"] for r in sub) / max(1e-6, tot_dur),
            "flow_rtf": sum(r["flow_sec"] for r in sub) / max(1e-6, tot_dur),
            "dec_rtf": sum(r["dec_sec"] for r in sub) / max(1e-6, tot_dur),
            "total_rtf": sum(r["total_sec"] for r in sub) / max(1e-6, tot_dur),
            "model_stop_rate": float(np.mean([r["reason"] == "model_stop" for r in sub])),
        }

    return {
        "overall": _agg(records),
        "long_words_gt10": _agg([r for r in records if r["long_words_gt10"]]),
        "cross_chapter": _agg([r for r in records if r["cross_chapter"]]),
        "hard_text": _agg([r for r in records if r["is_hard_text"]]),
        "records": records,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--vae-checkpoint", type=Path, required=True)
    p.add_argument("--mimi-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--campplus-onnx", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--latents-pt", type=Path, default=None)
    p.add_argument("--spk-pt", type=Path, default=None)
    p.add_argument("--all-pairs", action="store_true")
    p.add_argument("--pair-index", type=int, default=0)
    p.add_argument("--limit-pairs", type=int, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="fp32")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--nfe", type=int, default=8)
    p.add_argument("--cfg-scale", type=float, default=1.5)
    p.add_argument("--noise-scale", type=float, default=0.8)
    p.add_argument("--sway-coef", type=float, default=-0.5)
    p.add_argument("--solver", choices=("euler", "midpoint"), default="euler")
    p.add_argument("--stop-threshold", type=float, default=0.5)
    p.add_argument("--min-frames", type=int, default=4)
    p.add_argument("--max-frames", type=int, default=200)
    p.add_argument("--no-batch-cfg", action="store_true")
    p.add_argument("--no-warm-decode", action="store_true")
    p.add_argument("--sync-timers", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-out", type=Path, default=None)
    p.add_argument("--faster-whisper-dir", default="/home/guozhengwei/projects/DiTReducio/checkpoints/eval/faster-whisper-large-v3")
    p.add_argument("--faster-whisper-python", default="/home/guozhengwei/projects/DiTReducio/.venv/bin/python")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.fast:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_qwen25_lm_from_ckpt(args.checkpoint, args.model_dir, str(device), args.dtype)
    vae = load_mimi_vae(str(args.vae_checkpoint), device=str(device), mimi_dir=str(args.mimi_dir))
    speaker_extractor = CampplusExtractor(args.campplus_onnx) if model.cfg.speaker_emb_dim > 0 else None

    ds = json.loads(args.dataset.read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"]
    cached_latents = torch.load(args.latents_pt, map_location="cpu", weights_only=True)["latents"] if (args.latents_pt and args.latents_pt.exists()) else None
    cached_spk = torch.load(args.spk_pt, map_location="cpu", weights_only=True) if (args.spk_pt and args.spk_pt.exists()) else None

    indices = list(range(len(pairs)))[:args.limit_pairs] if args.all_pairs else [args.pair_index]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.warmup > 0 and indices:
        wp_pair = pairs[indices[0]]
        w_p, w_t = utts[wp_pair["prompt_utt_id"]], utts[wp_pair["target_utt_id"]]
        for _ in range(args.warmup):
            synthesize_one(
                model, vae, tokenizer, speaker_extractor,
                prompt_wav_path=w_p["wav_path"], prompt_text=w_p["text"], target_text=w_t["text"],
                device=device, nfe=args.nfe, cfg_scale=args.cfg_scale, noise_scale=args.noise_scale,
                sway_coef=args.sway_coef, solver=args.solver, stop_threshold=args.stop_threshold,
                min_frames=args.min_frames, max_frames=args.max_frames,
                batch_cfg=(not args.no_batch_cfg), warm_decode=(not args.no_warm_decode),
                sync_timers=args.sync_timers, seed=args.seed,
                prompt_z_cached=cached_latents.get(wp_pair["prompt_utt_id"]) if cached_latents else None,
                prompt_spk_cached=cached_spk.get(wp_pair["prompt_utt_id"]) if cached_spk else None,
            )

    tot_ar, tot_flow, tot_dec, tot_all, tot_dur = 0.0, 0.0, 0.0, 0.0, 0.0
    for idx in indices:
        pair = pairs[idx]
        p_u, t_u = utts[pair["prompt_utt_id"]], utts[pair["target_utt_id"]]
        res = synthesize_one(
            model, vae, tokenizer, speaker_extractor,
            prompt_wav_path=p_u["wav_path"], prompt_text=p_u["text"], target_text=t_u["text"],
            device=device, nfe=args.nfe, cfg_scale=args.cfg_scale, noise_scale=args.noise_scale,
            sway_coef=args.sway_coef, solver=args.solver, stop_threshold=args.stop_threshold,
            min_frames=args.min_frames, max_frames=args.max_frames,
            batch_cfg=(not args.no_batch_cfg), warm_decode=(not args.no_warm_decode),
            sync_timers=args.sync_timers, seed=args.seed + idx,
            prompt_z_cached=cached_latents.get(pair["prompt_utt_id"]) if cached_latents else None,
            prompt_spk_cached=cached_spk.get(pair["prompt_utt_id"]) if cached_spk else None,
        )
        pdir = args.out_dir / f"pair-{idx:04d}"
        pdir.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(pdir / "generated.wav"), res["wav"], SR)
        meta = {
            "pair_index": idx, "pair_id": pair["pair_id"],
            "prompt_utt_id": pair["prompt_utt_id"], "target_utt_id": pair["target_utt_id"],
            "num_frames": res["num_frames"], "duration_sec": res["duration_sec"],
            "reason": res["reason"], "timing_sec": res["timing_sec"], "rtf": res["rtf"],
        }
        (pdir / "generation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tot_ar += res["timing_sec"]["ar"]
        tot_flow += res["timing_sec"]["flow"]
        tot_dec += res["timing_sec"]["vae_decode"]
        tot_all += res["timing_sec"]["total"]
        tot_dur += res["duration_sec"]

    print(
        f"[speed-summary] nfe={args.nfe} pairs={len(indices)} total_dur={tot_dur:.2f}s | "
        f"AR_RTF={tot_ar/max(1e-6, tot_dur):.4f} FLOW_RTF={tot_flow/max(1e-6, tot_dur):.4f} "
        f"DEC_RTF={tot_dec/max(1e-6, tot_dur):.4f} TOTAL_RTF={tot_all/max(1e-6, tot_dur):.4f}",
        flush=True,
    )

    if args.eval_out is not None:
        summary = evaluate_generated_dir(
            args.out_dir, args.dataset, args.campplus_onnx, args.faster_whisper_dir, args.faster_whisper_python,
        )
        args.eval_out.parent.mkdir(parents=True, exist_ok=True)
        args.eval_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        ov = summary["overall"]
        ov_cnt, ov_wer = ov["count"], ov["wer"] * 100
        ci_lo, ci_hi = ov["wer_ci95"][0] * 100, ov["wer_ci95"][1] * 100
        ov_sim, ov_drift = ov["sim"], ov["drift"]
        ov_stop, ov_rtf = ov["model_stop_rate"] * 100, ov["total_rtf"]
        print(f"[eval-overall nfe={args.nfe}] n={ov_cnt} WER={ov_wer:.2f}% (95%CI [{ci_lo:.2f}%, {ci_hi:.2f}%]) SIM={ov_sim:.4f} drift={ov_drift:+.4f} stop={ov_stop:.1f}% TOTAL_RTF={ov_rtf:.4f}", flush=True)
        ht = summary["hard_text"]
        if ht.get("count", 0) > 0:
            ht_cnt, ht_wer = ht["count"], ht["wer"] * 100
            print(f"[eval-hard_text nfe={args.nfe}] n={ht_cnt} WER={ht_wer:.2f}%", flush=True)


if __name__ == "__main__":
    main()
