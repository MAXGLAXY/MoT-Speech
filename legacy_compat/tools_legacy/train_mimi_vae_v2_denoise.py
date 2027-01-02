"""Phase 2c (P1): Pure Stage-A AR-Error Denoising Fine-Tune for MimiVAEV2.

Warm-starts from mimi-vae-32d-v2-stageA20k/best.pt.
Keeps v1 Encoder & Original 7M-hr GAN Mimi Decoder 100% FROZEN.
Uses ZERO non-GAN Mel/STFT/Wav L1 loss (strictly Pure Stage-A L1+Cosine to orig_rvq32_512).
Augments input z_in with structured AR/Flow exposure-bias perturbations:
  - 30% clean mu
  - 25% isotropic Gaussian noise (sigma ~ U(0.10, 0.60))
  - 25% temporal smoothing + shrinkage (simulating under-dispersed over-smooth Flow z_hat)
  - 20% AR(1) temporally correlated noise (rho ~ U(0.30, 0.80), sigma ~ U(0.15, 0.70))
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import MimiModel

from mot_speech.codec.mimi_vae import HOP
from mot_speech.codec.mimi_vae_v2 import MimiVAEV2, MimiVAEV2Config
from mot_speech.utils.speaker_utils import CampplusExtractor
from mot_speech.codec.audio_losses import MultiScaleMel
from mot_speech.dataset.bucket_sampler import SecondsBucketSampler
from tools.train_mimi_vae_v2 import (
    WavOnlyDataset,
    collate_wavs,
    compute_rvq_target,
    load_utts,
    validate_pairs,
)


def sample_ar_error_z(mu: torch.Tensor) -> torch.Tensor:
    """Inject realistic AR/Flow structured perturbations matching micro_tremble_issue_report.md."""
    bsz, t_len, dim = mu.shape
    device, dtype = mu.device, mu.dtype
    z = mu.clone()
    u = torch.rand(bsz, device=device)

    for b in range(bsz):
        r = float(u[b].item())
        if r < 0.30:
            # 1. Clean mu (preserve codec ceiling)
            continue
        elif r < 0.55:
            # 2. Stronger isotropic Gaussian noise
            sigma = 0.10 + 0.50 * random.random()
            z[b] = mu[b] + sigma * torch.randn((t_len, dim), device=device, dtype=dtype)
        elif r < 0.80:
            # 3. Temporal smoothing + slight shrinkage (simulates adj_cos 0.737 -> 0.776 + under-dispersion)
            alpha = 0.15 + 0.30 * random.random()  # blend with neighboring frames
            shrink = 0.85 + 0.11 * random.random()
            prev_f = torch.cat([mu[b, :1], mu[b, :-1]], dim=0)
            next_f = torch.cat([mu[b, 1:], mu[b, -1:]], dim=0)
            sm = (1.0 - alpha) * mu[b] + 0.5 * alpha * (prev_f + next_f)
            sigma = 0.05 + 0.25 * random.random()
            z[b] = shrink * sm + sigma * torch.randn((t_len, dim), device=device, dtype=dtype)
        else:
            # 4. AR(1) temporally correlated noise (exposure bias drift)
            rho = 0.30 + 0.50 * random.random()
            sigma = 0.15 + 0.55 * random.random()
            scale_in = math.sqrt(max(1e-6, 1.0 - rho * rho))
            eta = torch.randn((t_len, dim), device=device, dtype=dtype)
            ar_n = torch.empty_like(eta)
            ar_n[0] = eta[0]
            for t in range(1, t_len):
                ar_n[t] = rho * ar_n[t - 1] + scale_in * eta[t]
            z[b] = mu[b] + sigma * ar_n
    return z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mimi-dir", type=Path, required=True)
    p.add_argument("--v1-checkpoint", type=Path, required=True)
    p.add_argument("--init-v2-checkpoint", type=Path, required=True)
    p.add_argument("--campplus-onnx", type=Path, required=True)
    p.add_argument("--train-manifests", type=Path, nargs="+", required=True)
    p.add_argument("--dev-dataset", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--batch-seconds", type=float, default=96.0)
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--max-sec", type=float, default=8.0)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mimi_ref = MimiModel.from_pretrained(args.mimi_dir, local_files_only=True).to(device).eval()
    for prm in mimi_ref.parameters():
        prm.requires_grad_(False)

    init_ck = torch.load(args.init_v2_checkpoint, map_location="cpu", weights_only=False)
    cfg_d = dict(init_ck["config"])
    cfg_d["mimi_dir"] = str(args.mimi_dir)
    cfg_d["v1_checkpoint"] = str(args.v1_checkpoint)
    model = MimiVAEV2(MimiVAEV2Config(**cfg_d), orig_mimi=mimi_ref).to(device)
    model.from_latent.load_state_dict(init_ck["upsampler"], strict=True)
    print(f"[init] Warm-started upsampler from {args.init_v2_checkpoint} (step={init_ck.get('step')})", flush=True)

    trainable = list(model.from_latent.parameters())
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    mel_fn = MultiScaleMel().to(device)
    spk_ext = CampplusExtractor(args.campplus_onnx, num_threads=2)
    spk_cache: dict[str, torch.Tensor] = {}

    train_utts = load_utts(args.train_manifests)
    dev_ds = json.loads(args.dev_dataset.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def lr_for_step(s: int) -> float:
        if s <= args.warmup:
            return args.lr * max(1, s) / max(1, args.warmup)
        prog = min(1.0, (s - args.warmup) / max(1, args.max_steps - args.warmup))
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def save_ckpt(path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"arch": "mimi_vae_v2", "config": model.config_dict(), "upsampler": model.from_latent.state_dict(), "step": step}, tmp)
        os.replace(tmp, path)

    ds = WavOnlyDataset(train_utts, args.max_sec)
    sampler = SecondsBucketSampler(train_utts, args.batch_seconds, args.max_sec, args.max_batch, shuffle=True, seed=args.seed)
    model.train()
    step = 0
    best_sim = -1.0
    t_win = time.perf_counter()
    win_st = 0

    while step < args.max_steps:
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=6, pin_memory=True, collate_fn=collate_wavs)
        for batch in loader:
            step += 1
            win_st += 1
            lr = lr_for_step(step)
            for g in opt.param_groups:
                g["lr"] = lr

            wav = batch["wav"].to(device, non_blocking=True)
            n = batch["n"].to(device, non_blocking=True)
            tl = wav.shape[1] // HOP
            low_lens = (n + HOP - 1) // HOP
            valid_low = torch.arange(tl, device=device)[None, :] < low_lens[:, None]

            with torch.no_grad():
                mu = model.encode(wav.unsqueeze(1), sample=False)["mu"]
                z_in = sample_ar_error_z(mu)
                z_tgt = compute_rvq_target(mimi_ref, wav, 32)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb = model.from_latent(z_in)

            m_low = valid_low.unsqueeze(-1).float()
            tm = min(emb.shape[1], z_tgt.shape[1])
            ef, tf, mf = emb[:, :tm].float(), z_tgt[:, :tm].float(), m_low[:, :tm]
            lat_l1 = ((ef - tf).abs() * mf).sum() / (mf.sum().clamp_min(1.0) * 512.0)
            cos_v = (F.cosine_similarity(ef, tf, dim=-1) * mf.squeeze(-1)).sum() / mf.sum().clamp_min(1.0)
            loss = 2.0 * lat_l1 + 2.0 * (1.0 - cos_v)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
            opt.step()

            if step == 1 or step % args.log_every == 0 or step == args.max_steps:
                dt = (time.perf_counter() - t_win) / max(1, win_st)
                print(f"[step {step:05d}/{args.max_steps}] loss={loss.item():.4f} l1={lat_l1.item():.4f} cos={cos_v.item():.4f} gn={gn:.2f} lr={lr:.2e} {dt:.3f}s/st", flush=True)
                t_win = time.perf_counter()
                win_st = 0

            if step % args.val_every == 0 or step == args.max_steps:
                vr = validate_pairs(model, mimi_ref, dev_ds, mel_fn, spk_ext, spk_cache, device, 40, 32, step)
                print(f"[VAL {step:05d}] lat_cos={vr['val_lat_cos']:.4f} SIM_resyn={vr['val_sim_resyn_mu']:.4f} SIM_pr_mu={vr['val_sim_prompt_mu']:.4f} SIM_pr_n25={vr['val_sim_prompt_n25']:.4f}", flush=True)
                with (args.out_dir / "val_log.jsonl").open("a") as f:
                    f.write(json.dumps(vr) + "\n")
                if vr["val_sim_prompt_n25"] > best_sim:
                    best_sim = vr["val_sim_prompt_n25"]
                    save_ckpt(args.out_dir / "best.pt")
                    print(f"  [best] Updated best.pt -> val_sim_prompt_n25={best_sim:.4f}", flush=True)
                save_ckpt(args.out_dir / "last.pt")

            if step >= args.max_steps:
                break

    print(f"[done] Pure Stage-A Denoising finished at step={step}, best_sim_n25={best_sim:.4f}", flush=True)


if __name__ == "__main__":
    main()
