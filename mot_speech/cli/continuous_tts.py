"""End-to-end Pure-Eager zero-shot inference & dev40 evaluation for 0-LocalTransformer ContinuousSpeechLM + Mimi-32d-VAE."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import fields
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Guard against cosyvoice/cli/mot_speech.py shadowing the top-level cosyvoice package when invoked as a script.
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
from transformers import Qwen2Config, Qwen2Model

from mot_speech.codec.mimi_vae import HOP, SR, load_mimi_vae
from mot_speech.llm.continuous_lm import ContinuousLMConfig, ContinuousSpeechLM
def _tokenize_concat_pair(tokenizer, prompt_text: str, target_text: str, device: torch.device) -> tuple[torch.Tensor, int]:
    prompt = tokenizer.encode(prompt_text)
    target = tokenizer.encode(target_text)
    return torch.tensor(prompt + target, dtype=torch.long, device=device), len(target)
from mot_speech.tokenizer.tokenizer import get_qwen_tokenizer
from mot_speech.utils.speaker_utils import CampplusExtractor


def audio_tremble_stats(wav_np: np.ndarray, sr: int = SR) -> tuple[float, float]:
    nfft = 1024
    if len(wav_np) < nfft + 256:
        return 0.0, 0.0
    frames = np.lib.stride_tricks.sliding_window_view(wav_np, nfft)[::256] * np.hanning(nfft)
    mag = np.abs(np.fft.rfft(frames, axis=1)) + 1e-8
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    hf_4k = float(np.sum(mag[:, freqs >= 4000] ** 2) / (np.sum(mag ** 2) + 1e-12))

    win, hop = int(sr * 0.01), int(sr * 0.005)
    if len(wav_np) < win + hop * 32:
        return hf_4k, 0.0
    ef = np.lib.stride_tricks.sliding_window_view(wav_np, win)[::hop]
    env = np.sqrt(np.mean(ef ** 2, axis=1) + 1e-10)
    env -= env.mean()
    spec = np.abs(np.fft.rfft(env))
    efreqs = np.fft.rfftfreq(len(env), d=hop / sr)
    tot = np.sum(spec ** 2) + 1e-12
    m25 = float(np.sum(spec[(efreqs >= 23) & (efreqs <= 27)] ** 2) / tot)
    return hf_4k, m25


def load_continuous_lm_from_ckpt(
    ckpt_path: str | Path,
    model_dir: str | Path | None = None,
    device: str = "cuda:0",
    dtype_str: str = "fp32",
) -> tuple[ContinuousSpeechLM, object]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    valid_fields = {f.name for f in fields(ContinuousLMConfig)}
    cfg_dict = {k: v for k, v in ckpt["config"].items() if k in valid_fields}
    if model_dir is not None:
        cfg_dict["model_dir"] = str(model_dir)
    cfg = ContinuousLMConfig(**cfg_dict)

    token_dir = Path(cfg.model_dir).resolve() / "CosyVoice-BlankEN"
    qwen_cfg = Qwen2Config.from_pretrained(token_dir, local_files_only=True)
    qwen_cfg._attn_implementation = cfg.attn_implementation
    qwen = Qwen2Model(qwen_cfg)
    model = ContinuousSpeechLM(qwen, cfg)
    model.load_state_dict(ckpt["model"], strict=True)

    dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    target_dtype = dtype_map[dtype_str]
    model.to(device=device, dtype=target_dtype)
    # Always keep z_mean and z_std in fp32 for accurate normalization
    model.z_mean = model.z_mean.float()
    model.z_std = model.z_std.float()
    model.eval()

    tokenizer = get_qwen_tokenizer(str(token_dir), skip_special_tokens=True)
    return model, tokenizer


def load_wav_24k(wav_path: str | Path) -> torch.Tensor:
    wav, sr = torchaudio.load(str(wav_path))
    wav = wav.mean(0)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav


@torch.inference_mode()
def synthesize_one(
    model: ContinuousSpeechLM,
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
    # 1. Prompt preparation (offline/cached or live encode)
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

    text_ids, target_len = _tokenize_concat_pair(tokenizer, prompt_text, target_text, device)
    gen = torch.Generator(device=device).manual_seed(seed)

    # 2. Autoregressive Continuous Latent Generation (Qwen2 + Per-Frame Flow Head)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_total0 = time.perf_counter()

    gen_z, reason, lm_times = model.generate_latents(
        text_ids,
        prompt_z,
        target_text_length=target_len,
        speaker_emb=spk_emb,
        min_frames=min_frames,
        max_frames=max_frames,
        stop_threshold=stop_threshold,
        cfg_scale=cfg_scale,
        nfe=nfe,
        noise_scale=noise_scale,
        sway_coef=sway_coef,
        solver=solver,
        batch_cfg=batch_cfg,
        sync_timers=sync_timers,
        generator=gen,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_lm_total = time.perf_counter() - t_total0

    # 3. Causal Mimi-32d-VAE Decode (warm-context prepends prompt_z and slices Tp*HOP:)
    t_dec0 = time.perf_counter()
    if gen_z.shape[0] == 0:
        wav_out = torch.zeros(1, HOP, dtype=torch.float32)
    else:
        if warm_decode and prompt_z.shape[0] > 0:
            z_cat = torch.cat([prompt_z.float(), gen_z.float()], dim=0).unsqueeze(0)  # [1, Tp+Tg, 32]
            wav_full, _ = vae.decode(z_cat)  # [1, 1, (Tp+Tg)*HOP]
            wav_out = wav_full[0, :, prompt_z.shape[0] * HOP:].clamp(-1.0, 1.0).cpu()
        else:
            wav_full, _ = vae.decode(gen_z.float().unsqueeze(0))
            wav_out = wav_full[0].clamp(-1.0, 1.0).cpu()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_dec = time.perf_counter() - t_dec0
    t_total = t_lm_total + t_dec

    dur_sec = max(1e-6, wav_out.shape[-1] / float(SR))
    # Reconcile ar + flow to exact synchronized t_lm_total
    raw_lm = max(1e-9, lm_times["ar"] + lm_times["flow"])
    t_ar = t_lm_total * (lm_times["ar"] / raw_lm)
    t_flow = t_lm_total * (lm_times["flow"] / raw_lm)

    return {
        "wav": wav_out,
        "gen_z": gen_z.cpu(),
        "num_frames": int(gen_z.shape[0]),
        "duration_sec": dur_sec,
        "reason": reason,
        "timing_sec": {
            "ar": t_ar,
            "flow": t_flow,
            "lm_total": t_lm_total,
            "vae_decode": t_dec,
            "total": t_total,
        },
        "rtf": t_total / dur_sec,
    }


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

    pair_dirs = sorted(out_dir.glob("pair-*"))
    rows = []
    wav_paths = []
    for pdir in pair_dirs:
        meta_p = pdir / "generation.json"
        wav_p = pdir / "generated.wav"
        if not meta_p.exists() or not wav_p.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        rows.append((meta, wav_p))
        wav_paths.append(str(wav_p))

    if not rows:
        raise RuntimeError(f"No generated pairs found in {out_dir}")

    hyps = transcribe_batch_faster_whisper(wav_paths, Path(faster_whisper_dir), faster_whisper_python)

    def _chapter_id(uid: str) -> str:
        parts = uid.split("_")
        return "_".join(parts[:2]) if len(parts) >= 2 else uid

    records = []
    for (meta, wav_p), hyp in zip(rows, hyps):
        idx = int(meta["pair_index"])
        pair = pairs[idx]
        p_utt = utts[pair["prompt_utt_id"]]
        t_utt = utts[pair["target_utt_id"]]
        ref_text = t_utt["text"]
        ref_words = normalize_wer_text(ref_text).split()
        hyp_words = normalize_wer_text(hyp).split()
        s, d, ins, n_w = compute_sdi(ref_words, hyp_words)

        wav_gen = load_wav_24k(wav_p)
        wav_np = wav_gen.numpy()
        hf_4k, m25 = audio_tremble_stats(wav_np, SR)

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
            "pair_index": idx,
            "pair_id": pair["pair_id"],
            "n_words": n_w,
            "S": s, "D": d, "I": ins,
            "wer": (s + d + ins) / max(1, n_w),
            "ref": ref_text,
            "hyp": hyp,
            "sim": sim_all,
            "sim_h1": sim_h1,
            "sim_h2": sim_h2,
            "drift": drift,
            "hf_4k": hf_4k,
            "m25": m25,
            "duration_sec": dur,
            "num_frames": int(meta["num_frames"]),
            "reason": meta["reason"],
            "ar_sec": float(t_sec["ar"]),
            "flow_sec": float(t_sec["flow"]),
            "dec_sec": float(t_sec["vae_decode"]),
            "total_sec": float(t_sec["total"]),
            "rtf": float(meta["rtf"]),
            "long_words_gt10": len(ref_words) > 10,
            "cross_chapter": _chapter_id(pair["prompt_utt_id"]) != _chapter_id(pair["target_utt_id"]),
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
            "S": tot_s, "D": tot_d, "I": tot_i, "N": tot_n,
            "sim": float(np.mean([r["sim"] for r in sub])),
            "sim_h1": float(np.mean([r["sim_h1"] for r in sub])),
            "sim_h2": float(np.mean([r["sim_h2"] for r in sub])),
            "drift": float(np.mean([r["drift"] for r in sub])),
            "hf_4k": float(np.mean([r["hf_4k"] for r in sub])),
            "m25": float(np.mean([r["m25"] for r in sub])),
            "ar_rtf": sum(r["ar_sec"] for r in sub) / max(1e-6, tot_dur),
            "flow_rtf": sum(r["flow_sec"] for r in sub) / max(1e-6, tot_dur),
            "dec_rtf": sum(r["dec_sec"] for r in sub) / max(1e-6, tot_dur),
            "total_rtf": sum(r["total_sec"] for r in sub) / max(1e-6, tot_dur),
            "model_stop_rate": float(np.mean([r["reason"] == "model_stop" for r in sub])),
        }

    summary = {
        "overall": _agg(records),
        "long_words_gt10": _agg([r for r in records if r["long_words_gt10"]]),
        "cross_chapter": _agg([r for r in records if r["cross_chapter"]]),
        "records": records,
    }
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--vae-checkpoint", type=Path, required=True)
    p.add_argument("--mimi-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--campplus-onnx", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--latents-pt", type=Path, default=None, help="Optional cached prompt latents .pt (for faster eval).")
    p.add_argument("--all-pairs", action="store_true")
    p.add_argument("--pair-index", type=int, default=0)
    p.add_argument("--limit-pairs", type=int, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="fp32")
    p.add_argument("--fast", action="store_true", help="Enable TF32 and cuDNN benchmark (Pure-Eager fast mode).")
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
    p.add_argument("--eval-out", type=Path, default=None, help="If set, run full Whisper WER + CAM++ + m25 + RTF eval.")
    p.add_argument("--faster-whisper-dir", default="/home/guozhengwei/projects/DiTReducio/checkpoints/eval/faster-whisper-large-v3")
    p.add_argument("--faster-whisper-python", default="/home/guozhengwei/projects/DiTReducio/.venv/bin/python")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.fast:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Keep cudnn.benchmark=False: variable utterance lengths otherwise trigger ~180ms conv autotuning per utterance.
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_continuous_lm_from_ckpt(args.checkpoint, args.model_dir, str(device), args.dtype)
    vae = load_mimi_vae(str(args.vae_checkpoint), device=str(device), mimi_dir=str(args.mimi_dir))
    speaker_extractor = CampplusExtractor(args.campplus_onnx) if model.cfg.speaker_emb_dim > 0 else None

    ds = json.loads(args.dataset.read_text(encoding="utf-8"))
    utts = ds["utterances"]
    pairs = ds["pairs"]
    cached_latents = None
    if args.latents_pt is not None and args.latents_pt.exists():
        cached_latents = torch.load(args.latents_pt, map_location="cpu", weights_only=True)["latents"]

    if args.all_pairs:
        indices = list(range(len(pairs)))
        if args.limit_pairs is not None:
            indices = indices[:args.limit_pairs]
    else:
        indices = [args.pair_index]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Warmup
    if args.warmup > 0 and indices:
        w_pair = pairs[indices[0]]
        w_p = utts[w_pair["prompt_utt_id"]]
        w_t = utts[w_pair["target_utt_id"]]
        for _ in range(args.warmup):
            synthesize_one(
                model, vae, tokenizer, speaker_extractor,
                prompt_wav_path=w_p["wav_path"], prompt_text=w_p["text"], target_text=w_t["text"],
                device=device, nfe=args.nfe, cfg_scale=args.cfg_scale, noise_scale=args.noise_scale,
                sway_coef=args.sway_coef, solver=args.solver, stop_threshold=args.stop_threshold,
                min_frames=args.min_frames, max_frames=args.max_frames,
                batch_cfg=(not args.no_batch_cfg), warm_decode=(not args.no_warm_decode),
                sync_timers=args.sync_timers, seed=args.seed,
                prompt_z_cached=cached_latents.get(w_pair["prompt_utt_id"]) if cached_latents else None,
            )

    tot_ar, tot_flow, tot_dec, tot_all, tot_dur = 0.0, 0.0, 0.0, 0.0, 0.0
    for idx in indices:
        pair = pairs[idx]
        p_u = utts[pair["prompt_utt_id"]]
        t_u = utts[pair["target_utt_id"]]
        res = synthesize_one(
            model, vae, tokenizer, speaker_extractor,
            prompt_wav_path=p_u["wav_path"], prompt_text=p_u["text"], target_text=t_u["text"],
            device=device, nfe=args.nfe, cfg_scale=args.cfg_scale, noise_scale=args.noise_scale,
            sway_coef=args.sway_coef, solver=args.solver, stop_threshold=args.stop_threshold,
            min_frames=args.min_frames, max_frames=args.max_frames,
            batch_cfg=(not args.no_batch_cfg), warm_decode=(not args.no_warm_decode),
            sync_timers=args.sync_timers, seed=args.seed + idx,
            prompt_z_cached=cached_latents.get(pair["prompt_utt_id"]) if cached_latents else None,
        )
        pdir = args.out_dir / f"pair-{idx:04d}"
        pdir.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(pdir / "generated.wav"), res["wav"], SR)
        torch.save(res["gen_z"], pdir / "generated_z.pt")
        meta = {
            "pair_index": idx,
            "pair_id": pair["pair_id"],
            "prompt_utt_id": pair["prompt_utt_id"],
            "target_utt_id": pair["target_utt_id"],
            "prompt_text": p_u["text"],
            "target_text": t_u["text"],
            "num_frames": res["num_frames"],
            "duration_sec": res["duration_sec"],
            "reason": res["reason"],
            "timing_sec": res["timing_sec"],
            "rtf": res["rtf"],
            "decode_args": {
                "dtype": args.dtype, "fast": args.fast, "nfe": args.nfe, "cfg_scale": args.cfg_scale,
                "noise_scale": args.noise_scale, "sway_coef": args.sway_coef, "solver": args.solver,
                "batch_cfg": (not args.no_batch_cfg), "warm_decode": (not args.no_warm_decode),
            },
        }
        (pdir / "generation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tot_ar += res["timing_sec"]["ar"]
        tot_flow += res["timing_sec"]["flow"]
        tot_dec += res["timing_sec"]["vae_decode"]
        tot_all += res["timing_sec"]["total"]
        tot_dur += res["duration_sec"]
        print(
            f"[gen] pair-{idx:04d} frames={res['num_frames']:3d} dur={res['duration_sec']:.2f}s "
            f"reason={res['reason']:10s} rtf={res['rtf']:.3f} "
            f"(ar={res['timing_sec']['ar']/res['duration_sec']:.3f} "
            f"flow={res['timing_sec']['flow']/res['duration_sec']:.3f} "
            f"dec={res['timing_sec']['vae_decode']/res['duration_sec']:.3f})",
            flush=True,
        )

    print(
        f"[speed-summary] pairs={len(indices)} total_dur={tot_dur:.2f}s | "
        f"AR_RTF={tot_ar/max(1e-6, tot_dur):.4f} FLOW_RTF={tot_flow/max(1e-6, tot_dur):.4f} "
        f"DEC_RTF={tot_dec/max(1e-6, tot_dur):.4f} TOTAL_RTF={tot_all/max(1e-6, tot_dur):.4f}",
        flush=True,
    )

    if args.eval_out is not None:
        summary = evaluate_generated_dir(
            args.out_dir, args.dataset, args.campplus_onnx,
            args.faster_whisper_dir, args.faster_whisper_python,
        )
        args.eval_out.parent.mkdir(parents=True, exist_ok=True)
        args.eval_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        ov = summary["overall"]
        lg = summary["long_words_gt10"]
        print(
            f"[eval-overall] n={ov['count']} WER={ov['wer']*100:.2f}% ({ov['S']}/{ov['D']}/{ov['I']}/{ov['N']}) "
            f"SIM={ov['sim']:.4f} (h1={ov['sim_h1']:.4f} h2={ov['sim_h2']:.4f} drift={ov['drift']:+.4f}) "
            f"hf4k={ov['hf_4k']:.5f} m25={ov['m25']:.5f} stop={ov['model_stop_rate']*100:.1f}% | "
            f"TOTAL_RTF={ov['total_rtf']:.4f} (ar={ov['ar_rtf']:.4f} flow={ov['flow_rtf']:.4f} dec={ov['dec_rtf']:.4f})",
            flush=True,
        )
        if lg.get("count", 0) > 0:
            print(
                f"[eval-long>10] n={lg['count']} WER={lg['wer']*100:.2f}% ({lg['S']}/{lg['D']}/{lg['I']}/{lg['N']}) "
                f"SIM={lg['sim']:.4f} TOTAL_RTF={lg['total_rtf']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
