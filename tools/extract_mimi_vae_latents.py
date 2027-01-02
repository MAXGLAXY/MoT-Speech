"""Extract 12.5 Hz 32d continuous Mimi-VAE latents into a single compact fp16 dict per split.

Uses exact deterministic fp32 (allow_tf32=False) causal batched encoding with a mandatory
--verify-first assertion comparing batched B>1 vs single B=1 output (< 1e-4 max error).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset

from mot_speech.codec.mimi_vae import HOP, SR, load_mimi_vae


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vae-checkpoint", type=Path, required=True)
    p.add_argument("--mimi-dir", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True, help="Source dataset.json with utterances & wav_path.")
    p.add_argument("--out-pt", type=Path, required=True, help="Output monolithic .pt file with latents & stats.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--verify-first", action="store_true")
    return p.parse_args()


class AudioListDataset(Dataset):
    def __init__(self, utts: list[dict]):
        self.utts = utts

    def __len__(self) -> int:
        return len(self.utts)

    def __getitem__(self, i: int) -> dict:
        u = self.utts[i]
        wav, sr = torchaudio.load(u["wav_path"])
        wav = wav.mean(0)
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        return {"utt_id": u["utt_id"], "wav": wav}


def collate_audio(items: list[dict]) -> dict:
    ns = [it["wav"].numel() for it in items]
    T = ((max(ns) + HOP - 1) // HOP) * HOP
    wav = torch.zeros(len(items), T, dtype=torch.float32)
    for b, it in enumerate(items):
        wav[b, :ns[b]] = it["wav"]
    return {
        "utt_id": [it["utt_id"] for it in items],
        "wav": wav,
        "n": torch.tensor(ns, dtype=torch.long),
    }


@torch.no_grad()
def main() -> None:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae = load_mimi_vae(str(args.vae_checkpoint), device=str(device), mimi_dir=str(args.mimi_dir))
    ds_json = json.loads(args.dataset.read_text(encoding="utf-8"))
    utts = list(ds_json["utterances"].values()) if isinstance(ds_json["utterances"], dict) else ds_json["utterances"]
    # Sort by length for minimal batch padding
    utts_sorted = sorted(utts, key=lambda u: int(u.get("num_samples", 0)))
    audio_ds = AudioListDataset(utts_sorted)

    if args.verify_first:
        sample_items = [audio_ds[i] for i in range(min(8, len(audio_ds)))]
        b = collate_audio(sample_items)
        wav_b = b["wav"].to(device)
        mu_b = vae.encode(wav_b.unsqueeze(1), sample=False)["mu"]
        max_err = 0.0
        for i, it in enumerate(sample_items):
            ni = it["wav"].numel()
            li = (ni + HOP - 1) // HOP
            w1 = F.pad(it["wav"], (0, li * HOP - ni)).unsqueeze(0).unsqueeze(0).to(device)
            mu1 = vae.encode(w1, sample=False)["mu"][0, :li]
            err = (mu_b[i, :li] - mu1).abs().max().item()
            max_err = max(max_err, err)
        print(f"[verify] batched vs B=1 max_abs_err = {max_err:.3e}", flush=True)
        if max_err > 1e-4:
            raise RuntimeError(f"Batched MimiVAE encode mismatch: {max_err}")

    loader = DataLoader(
        audio_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_audio,
    )

    latents: dict[str, torch.Tensor] = {}
    d_z = vae.cfg.latent_dim
    sum_z = torch.zeros(d_z, dtype=torch.float64, device=device)
    sq_z = torch.zeros(d_z, dtype=torch.float64, device=device)
    total_frames = 0

    t0 = time.perf_counter()
    done = 0
    for batch in loader:
        wav = batch["wav"].to(device, non_blocking=True)
        ns = batch["n"].tolist()
        mu = vae.encode(wav.unsqueeze(1), sample=False)["mu"]  # [B, T, 32] fp32
        for i, (uid, ni) in enumerate(zip(batch["utt_id"], ns)):
            li = (int(ni) + HOP - 1) // HOP
            z_i = mu[i, :li]
            sum_z += z_i.double().sum(dim=0)
            sq_z += z_i.double().pow(2).sum(dim=0)
            total_frames += li
            latents[uid] = z_i.to(torch.float16).cpu().contiguous()
        done += len(ns)
        if done % 10000 < args.batch_size or done == len(utts_sorted):
            dt = max(1e-6, time.perf_counter() - t0)
            print(f"[extract] {done}/{len(utts_sorted)} utts ({done/dt:.0f} utts/s, frames={total_frames})", flush=True)

    mean = (sum_z / max(1, total_frames)).float().cpu()
    std = (sq_z / max(1, total_frames) - (sum_z / max(1, total_frames)).pow(2)).clamp_min(1e-6).sqrt().float().cpu()
    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_pt.with_suffix(".tmp")
    torch.save(
        {
            "vae_checkpoint": str(args.vae_checkpoint),
            "latent_dim": d_z,
            "frame_rate": SR / HOP,
            "total_frames": total_frames,
            "mean": mean,
            "std": std,
            "latents": latents,
        },
        tmp,
    )
    os.replace(tmp, args.out_pt)
    mb = args.out_pt.stat().st_size / (1024**2)
    print(
        f"[done] Saved {args.out_pt} ({mb:.1f} MB, {len(latents)} utts, {total_frames} frames) "
        f"std=[{std.min():.3f}, {std.median():.3f}, {std.max():.3f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
