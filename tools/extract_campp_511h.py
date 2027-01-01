"""Extract and merge CAM++ 192d prompt speaker embeddings for all 511h manifests."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import onnxruntime as ort
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi

_SESS = None
_IN_NAME = None
_RESAMPLERS: dict[int, torchaudio.transforms.Resample] = {}


def _init_worker(onnx_path: str) -> None:
    global _SESS, _IN_NAME, _RESAMPLERS
    torch.set_num_threads(1)
    _RESAMPLERS = {}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    _SESS = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    _IN_NAME = _SESS.get_inputs()[0].name


def _compute_emb(wav_path: str) -> torch.Tensor:
    wav, sr = torchaudio.load(wav_path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != 16000:
        rs = _RESAMPLERS.get(sr)
        if rs is None:
            rs = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
            _RESAMPLERS[sr] = rs
        wav = rs(wav)
    feat = kaldi.fbank(wav, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    emb = _SESS.run(None, {_IN_NAME: feat.unsqueeze(0).numpy()})[0].flatten()
    t = torch.from_numpy(emb).float()
    t = t / t.norm(p=2).clamp_min(1e-12)
    return t.to(torch.float16)


def _worker_save_chunk(args_tuple: tuple[str, list[tuple[str, str]]]) -> tuple[str, int]:
    shard_path_str, items = args_tuple
    shard_path = Path(shard_path_str)
    if shard_path.exists():
        return shard_path_str, len(items)
    out: dict[str, torch.Tensor] = {}
    for uid, wp in items:
        out[uid] = _compute_emb(wp)
    tmp = shard_path.with_suffix(".tmp")
    torch.save(out, tmp)
    os.replace(tmp, shard_path)
    return shard_path_str, len(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", type=Path, nargs="+", required=True)
    ap.add_argument("--reuse-pts", type=Path, nargs="*", default=[])
    ap.add_argument("--campplus-onnx", type=Path, required=True)
    ap.add_argument("--out-pt", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    merged: dict[str, torch.Tensor] = {}
    for rp in args.reuse_pts:
        if rp.exists():
            d = torch.load(rp, map_location="cpu", weights_only=True)
            merged.update(d)
            print(f"[reuse] loaded {len(d)} keys from {rp}", flush=True)

    needed: dict[str, str] = {}
    for mp_path in args.manifests:
        m = json.loads(mp_path.read_text(encoding="utf-8"))
        utts = m["utterances"]
        for p in m["pairs"]:
            pid = p["prompt_utt_id"]
            if pid not in needed:
                needed[pid] = utts[pid]["wav_path"]

    if args.smoke_only:
        _init_worker(str(args.campplus_onnx))
        sample_uid = next(iter(needed))
        emb = _compute_emb(needed[sample_uid])
        ref = merged.get(sample_uid)
        diff = (emb.float() - ref.float()).abs().max().item() if ref is not None else 0.0
        print(f"[smoke] uid={sample_uid} shape={tuple(emb.shape)} dtype={emb.dtype} max_diff_vs_reuse={diff:.6f}", flush=True)
        assert emb.shape == (192,) and diff < 5e-3
        return

    missing_items = [(uid, wp) for uid, wp in needed.items() if uid not in merged]
    print(f"[plan] needed_prompts={len(needed)} already_have={len(needed)-len(missing_items)} to_extract={len(missing_items)}", flush=True)

    if missing_items:
        shard_dir = args.out_pt.parent / ".shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        chunk_size = 500
        tasks = []
        for idx, i in enumerate(range(0, len(missing_items), chunk_size)):
            sp = shard_dir / f"chunk_{idx:04d}.pt"
            tasks.append((str(sp), missing_items[i:i + chunk_size]))

        t0 = time.perf_counter()
        done = 0
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(str(args.campplus_onnx),),
        ) as ex:
            futs = [ex.submit(_worker_save_chunk, t) for t in tasks]
            for fut in as_completed(futs):
                _, n = fut.result()
                done += n
                if done % 5000 < n or done == len(missing_items):
                    dt = time.perf_counter() - t0
                    print(f"[campp] {done}/{len(missing_items)} ({done/max(dt,1e-6):.1f}/s) elapsed={dt:.1f}s", flush=True)

        for sp_str, _ in tasks:
            merged.update(torch.load(sp_str, map_location="cpu", weights_only=True))

    final_dict = {uid: merged[uid].to(torch.float16) for uid in needed}
    assert len(final_dict) == len(needed)
    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_pt.with_suffix(".tmp")
    torch.save(final_dict, tmp)
    os.replace(tmp, args.out_pt)
    print(f"[done] Saved {len(final_dict)} CAM++ embeddings -> {args.out_pt}", flush=True)


if __name__ == "__main__":
    main()
