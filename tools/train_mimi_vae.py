"""Train 12.5 Hz Mimi-32d Continuous Gaussian VAE (CALM / Pocket TTS paradigm).

Two-phase training from pretrained Kyutai Mimi (79.3M):
  - Phase 1 (steps 1..phase1_steps, backbone frozen, ~2-3 min):
      Aligns 32d VAE bottleneck (to_moments + from_latent) to Mimi's 512d latent manifold
      and WavLM-distilled semantic representation (z_sem_ref) + Phoneme CTC + KL(N(0,I)).
  - Phase 2 (steps phase1_steps+1..max_steps, end-to-end gentle fine-tune):
      Optimizes Multi-Scale Mel + Multi-Res STFT + Waveform L1 + WavLM Semantic Cosine
      + Phoneme CTC + KL(N(0,I)) + light latent anchor to preserve Mimi GAN crispness.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset
from transformers import MimiModel

from mot_speech.codec.mimi_vae import HOP, SR, MimiVAE, MimiVAEConfig
from mot_speech.codec.audio_losses import MultiScaleMel, multi_res_stft
from mot_speech.dataset.bucket_sampler import SecondsBucketSampler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 12.5 Hz Mimi-32d Continuous VAE.")
    p.add_argument("--mimi-dir", type=Path, required=True)
    p.add_argument("--train-manifests", type=Path, nargs="+", required=True)
    p.add_argument("--dev-manifest", type=Path, required=True)
    p.add_argument("--phonemes", type=Path, required=True)
    p.add_argument("--phoneme-vocab", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")

    # Model
    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--bottleneck-hidden", type=int, default=256)
    p.add_argument("--logvar-min", type=float, default=-6.0)
    p.add_argument("--logvar-max", type=float, default=2.0)

    # Two-phase schedule
    p.add_argument("--phase1-steps", type=int, default=1500)
    p.add_argument("--max-steps", type=int, default=15000)
    p.add_argument("--lr-head", type=float, default=3e-4)
    p.add_argument("--lr-backbone", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Losses
    p.add_argument("--w-mel", type=float, default=4.0)
    p.add_argument("--w-stft", type=float, default=1.0)
    p.add_argument("--w-wav", type=float, default=1.0)
    p.add_argument("--w-sem", type=float, default=1.0)
    p.add_argument("--w-ctc", type=float, default=0.5)
    p.add_argument("--w-kl", type=float, default=5e-4)
    p.add_argument("--w-lat-p1", type=float, default=1.0)
    p.add_argument("--w-lat-p2", type=float, default=0.05)

    # Batching & runtime
    p.add_argument("--batch-seconds", type=float, default=64.0)
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--max-sec", type=float, default=8.0)
    p.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=1500)
    p.add_argument("--save-every", type=int, default=1500)
    p.add_argument("--val-utts", type=int, default=40)
    p.add_argument("--val-save", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_utts(paths: list[Path]) -> list[dict]:
    out, seen = [], set()
    for p in paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        utts = d["utterances"].values() if isinstance(d["utterances"], dict) else d["utterances"]
        for u in utts:
            if u["utt_id"] not in seen:
                seen.add(u["utt_id"])
                out.append(u)
    return out


class MimiWavDataset(Dataset):
    def __init__(self, utts: list[dict], phonemes: dict, max_sec: float, train: bool):
        self.utts = utts
        self.ph = phonemes
        self.max_samples = int(max_sec * SR)
        self.train = train

    def __len__(self) -> int:
        return len(self.utts)

    def __getitem__(self, i: int) -> dict:
        u = self.utts[i]
        wav, sr = torchaudio.load(u["wav_path"])
        wav = wav.mean(0)
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        ph = self.ph.get(u["utt_id"])
        if wav.numel() > self.max_samples:
            s = random.randint(0, wav.numel() - self.max_samples) if self.train else 0
            wav = wav[s:s + self.max_samples]
            ph = None
        return {"wav": wav, "ph": None if ph is None else ph.long(), "utt_id": u["utt_id"]}


def collate_mimi_wav(items: list[dict]) -> dict:
    ns = [it["wav"].numel() for it in items]
    T = ((max(ns) + HOP - 1) // HOP) * HOP
    wav = torch.zeros(len(items), T, dtype=torch.float32)
    for b, it in enumerate(items):
        wav[b, :ns[b]] = it["wav"]
    return {
        "wav": wav,
        "n": torch.tensor(ns, dtype=torch.long),
        "ph": [it["ph"] for it in items],
        "utt_id": [it["utt_id"] for it in items],
    }


@torch.no_grad()
def compute_ref_targets(mimi_ref: MimiModel, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute frozen Mimi WavLM-distilled z_sem_ref [B, TL, 512] and 8-cb z_tot_ref [B, TL, 512]."""
    with torch.autocast("cuda", enabled=False):
        codes8 = mimi_ref.encode(wav.unsqueeze(1).float(), num_quantizers=8).audio_codes  # [B, 8, TL]
        q = mimi_ref.quantizer
        z_sem_ref = q.semantic_residual_vector_quantizer.decode(codes8[:, :1, :]).transpose(1, 2).contiguous()
        z_tot_ref = q.decode(codes8).transpose(1, 2).contiguous()
    return z_sem_ref, z_tot_ref


def masked_kl_loss(mu: torch.Tensor, logvar: torch.Tensor, valid_low: torch.Tensor) -> torch.Tensor:
    kl_elem = -0.5 * (1.0 + logvar.float() - mu.float().pow(2) - logvar.float().exp())
    m = valid_low.unsqueeze(-1).float()
    return (kl_elem * m).sum() / (m.sum().clamp_min(1.0) * mu.shape[-1])


def masked_sem_cos_loss(sem_pred: torch.Tensor, z_sem_ref: torch.Tensor, valid_low: torch.Tensor) -> tuple[torch.Tensor, float]:
    cos = F.cosine_similarity(sem_pred.float(), z_sem_ref.float(), dim=-1)  # [B, TL]
    m = valid_low.float()
    mean_cos = (cos * m).sum() / m.sum().clamp_min(1.0)
    return 1.0 - mean_cos, float(mean_cos.detach().item())


def compute_ctc(ctc_logits: torch.Tensor | None, low_lens: torch.Tensor, ph_list: list, device: torch.device, upsample: int = 2) -> torch.Tensor | None:
    if ctc_logits is None:
        return None
    lp = ctc_logits.float().log_softmax(-1)
    in_len = low_lens * upsample
    keep = [b for b, p in enumerate(ph_list) if p is not None and 0 < p.numel() <= int(in_len[b])]
    if not keep:
        return None
    tgt = torch.cat([ph_list[b] for b in keep]).to(device)
    tl = torch.tensor([ph_list[b].numel() for b in keep], device=device, dtype=torch.long)
    raw = F.ctc_loss(lp[keep].transpose(0, 1), tgt, in_len[keep], tl, blank=0, reduction="none", zero_infinity=True)
    return (raw / in_len[keep].float().clamp_min(1.0)).mean()


@torch.no_grad()
def validate(
    model: MimiVAE,
    mimi_ref: MimiModel,
    dev_utts: list[dict],
    args: argparse.Namespace,
    step: int,
    out_dir: Path,
    mel_fn: MultiScaleMel,
    device: torch.device,
) -> dict:
    model.eval()
    mel_mu_l, mel_smp_l, mel_n25_l = [], [], []
    kl_l, sem_cos_l, adj_cos_l = [], [], []
    mu_all = []

    save_dir = out_dir / "val_audio" / f"step{step:07d}"
    if args.val_save > 0:
        save_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = out_dir / "val_audio" / "gt"
    if args.val_save > 0 and not gt_dir.exists():
        gt_dir.mkdir(parents=True, exist_ok=True)

    gen = torch.Generator(device=device).manual_seed(1234)
    for idx, u in enumerate(dev_utts[:args.val_utts]):
        wav, sr = torchaudio.load(u["wav_path"])
        wav = wav.mean(0)
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        orig_n = wav.numel()
        w_pad = F.pad(wav, (0, (-orig_n) % HOP)).unsqueeze(0).to(device)
        z_sem_ref, _ = compute_ref_targets(mimi_ref, w_pad)

        enc = model.encode(w_pad.unsqueeze(1), sample=True, generator=gen)
        mu, logvar, z_smp = enc["mu"], enc["logvar"], enc["z"]
        valid = torch.ones(mu.shape[:2], dtype=torch.bool, device=device)
        kl_l.append(masked_kl_loss(mu, logvar, valid).item())
        _, sc = masked_sem_cos_loss(model.sem_head(mu.float()), z_sem_ref, valid)
        sem_cos_l.append(sc)
        if mu.shape[1] > 1:
            adj_cos_l.append(F.cosine_similarity(mu[0, 1:], mu[0, :-1], dim=-1).mean().item())
        mu_all.append(mu[0].cpu())

        z_n25 = mu + 0.25 * torch.randn(mu.shape, device=device, dtype=mu.dtype, generator=gen)
        with torch.autocast("cuda", enabled=False):
            y_mu, _ = model.decode(mu)
            y_smp, _ = model.decode(z_smp)
            y_n25, _ = model.decode(z_n25)
        y_mu = y_mu[0, 0, :orig_n]
        y_smp = y_smp[0, 0, :orig_n]
        y_n25 = y_n25[0, 0, :orig_n]
        gt_t = wav[:orig_n].unsqueeze(0).to(device)
        mel_mu_l.append(mel_fn(y_mu.unsqueeze(0), gt_t).item())
        mel_smp_l.append(mel_fn(y_smp.unsqueeze(0), gt_t).item())
        mel_n25_l.append(mel_fn(y_n25.unsqueeze(0), gt_t).item())

        if idx < args.val_save:
            gt_p = gt_dir / f"{idx:02d}_{u['utt_id']}.wav"
            if not gt_p.exists():
                torchaudio.save(str(gt_p), wav[:orig_n].unsqueeze(0).cpu(), SR)
            torchaudio.save(str(save_dir / f"{idx:02d}_mu.wav"), y_mu.unsqueeze(0).clamp(-1, 1).cpu(), SR)
            torchaudio.save(str(save_dir / f"{idx:02d}_smp.wav"), y_smp.unsqueeze(0).clamp(-1, 1).cpu(), SR)
            torchaudio.save(str(save_dir / f"{idx:02d}_n25.wav"), y_n25.unsqueeze(0).clamp(-1, 1).cpu(), SR)

    mu_cat = torch.cat(mu_all, dim=0)
    ch_std = mu_cat.std(dim=0)
    res = {
        "step": step,
        "val_mel_mu": round(sum(mel_mu_l) / len(mel_mu_l), 4),
        "val_mel_smp": round(sum(mel_smp_l) / len(mel_smp_l), 4),
        "val_mel_n25": round(sum(mel_n25_l) / len(mel_n25_l), 4),
        "val_kl": round(sum(kl_l) / len(kl_l), 4),
        "val_sem_cos": round(sum(sem_cos_l) / len(sem_cos_l), 4),
        "val_z_adj_cos": round(sum(adj_cos_l) / max(1, len(adj_cos_l)), 4),
        "val_z_std": [round(ch_std.min().item(), 3), round(ch_std.median().item(), 3), round(ch_std.max().item(), 3)],
    }
    model.train()
    return res


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Frozen reference Mimi for WavLM-distilled z_sem_ref & Phase-1 z_tot_ref
    mimi_ref = MimiModel.from_pretrained(args.mimi_dir, local_files_only=True).to(device).eval()
    for p in mimi_ref.parameters():
        p.requires_grad_(False)

    mel_fn = MultiScaleMel().to(device)
    train_utts = load_utts(args.train_manifests)
    dev_utts = load_utts([args.dev_manifest])
    phonemes = torch.load(args.phonemes, map_location="cpu", weights_only=True)
    ph_vocab = json.loads(args.phoneme_vocab.read_text(encoding="utf-8"))
    n_phonemes = len(ph_vocab) if isinstance(ph_vocab, (list, dict)) else int(ph_vocab)
    print(f"[data] train_utts={len(train_utts)} dev_utts={len(dev_utts)} n_phonemes={n_phonemes}", flush=True)

    cfg = MimiVAEConfig(
        mimi_dir=str(args.mimi_dir),
        latent_dim=args.latent_dim,
        bottleneck_hidden=args.bottleneck_hidden,
        logvar_min=args.logvar_min,
        logvar_max=args.logvar_max,
        phoneme_vocab=n_phonemes,
    )
    model = MimiVAE(cfg).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.head_parameters()), "lr": args.lr_head, "weight_decay": args.weight_decay},
            {"params": list(model.backbone_parameters()), "lr": 0.0, "weight_decay": args.weight_decay},
        ],
        betas=(0.9, 0.98),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    last_ckpt = args.out_dir / "last.pt"

    step = 0
    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        step = int(ck["step"])
        print(f"[resume] Resumed from {last_ckpt} at step={step}", flush=True)

    n_tot = sum(p.numel() for p in model.parameters()) / 1e6
    n_head = sum(p.numel() for p in model.head_parameters()) / 1e6
    print(f"[init] MimiVAE total={n_tot:.2f}M head={n_head:.2f}M latent_dim={cfg.latent_dim}", flush=True)

    ds = MimiWavDataset(train_utts, phonemes, args.max_sec, train=True)
    sampler = SecondsBucketSampler(train_utts, args.batch_seconds, args.max_sec, args.max_batch, shuffle=True, seed=args.seed)

    def lrs_for_step(s: int) -> tuple[float, float]:
        if s <= args.phase1_steps:
            # Phase 1: train bottleneck only
            if s <= args.warmup:
                h_lr = args.lr_head * max(1, s) / max(1, args.warmup)
            else:
                h_lr = args.lr_head
            return h_lr, 0.0
        # Phase 2: joint fine-tune with backbone warmup then cosine decay
        s2 = s - args.phase1_steps
        tot2 = max(1, args.max_steps - args.phase1_steps)
        if s2 <= args.warmup:
            b_lr = args.lr_backbone * max(1, s2) / max(1, args.warmup)
            h_lr = args.lr_head
        else:
            prog = min(1.0, (s2 - args.warmup) / max(1, tot2 - args.warmup))
            cos_m = args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
            b_lr = args.lr_backbone * cos_m
            h_lr = args.lr_head * cos_m
        return h_lr, b_lr

    def save(path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(
            {"config": model.config_dict(), "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
            tmp,
        )
        os.replace(tmp, path)

    t0 = time.perf_counter()
    model.set_backbone_trainable(step > args.phase1_steps)
    model.train()

    while step < args.max_steps:
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_mimi_wav)
        for batch in loader:
            step += 1
            in_p1 = step <= args.phase1_steps
            if step == args.phase1_steps + 1:
                print(f"[phase2] step={step} Unfreezing Mimi encoder + decoder (lr_backbone={args.lr_backbone:.1e})!", flush=True)
                model.set_backbone_trainable(True)

            h_lr, b_lr = lrs_for_step(step)
            optimizer.param_groups[0]["lr"] = h_lr
            optimizer.param_groups[1]["lr"] = b_lr

            wav = batch["wav"].to(device, non_blocking=True)
            n = batch["n"].to(device, non_blocking=True)
            tl = wav.shape[1] // HOP
            low_lens = (n + HOP - 1) // HOP
            valid_low = torch.arange(tl, device=device)[None, :] < low_lens[:, None]
            valid_wav = torch.arange(wav.shape[1], device=device)[None, :] < n[:, None]
            valid_ratio = valid_wav.float().mean().clamp_min(0.1)

            z_sem_ref, z_tot_ref = compute_ref_targets(mimi_ref, wav)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16"):
                out = model(wav.unsqueeze(1), sample=True, decode_wav=(not in_p1))

            # Frame-level losses (exact fp32, masked)
            m_low = valid_low.unsqueeze(-1).float()
            lat_mse = ((out["emb_512"].float() - z_tot_ref.float()).pow(2) * m_low).sum() / (m_low.sum().clamp_min(1.0) * 512.0)
            kl = masked_kl_loss(out["mu"], out["logvar"], valid_low)
            sem_loss, sem_cos = masked_sem_cos_loss(out["sem_pred"], z_sem_ref, valid_low)
            ctc = compute_ctc(out["ctc_logits"], low_lens, batch["ph"], device, upsample=cfg.ctc_upsample)

            if in_p1:
                mel_l = stft_l = wav_l = None
                loss = args.w_lat_p1 * lat_mse + args.w_sem * sem_loss + args.w_kl * kl
            else:
                x_hat = out["wav_hat"][:, 0].float() * valid_wav.float()
                y_gt = wav.float() * valid_wav.float()
                mel_l = mel_fn(x_hat, y_gt) / valid_ratio
                stft_l = multi_res_stft(x_hat, y_gt) / valid_ratio
                wav_l = (x_hat - y_gt).abs().sum() / valid_wav.float().sum().clamp_min(1.0)
                loss = (
                    args.w_mel * mel_l
                    + args.w_stft * stft_l
                    + args.w_wav * wav_l
                    + args.w_lat_p2 * lat_mse
                    + args.w_sem * sem_loss
                    + args.w_kl * kl
                )
            if ctc is not None:
                loss = loss + args.w_ctc * ctc

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
            optimizer.step()

            if step == 1 or step % args.log_every == 0 or step == args.phase1_steps or step == args.max_steps:
                dt = (time.perf_counter() - t0) / (1 if step == 1 else args.log_every)
                mem = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                ph_str = "P1" if in_p1 else "P2"
                print(
                    f"[{ph_str}] step={step} mel={mel_l.item() if mel_l is not None else -1:.4f} "
                    f"stft={stft_l.item() if stft_l is not None else -1:.3f} "
                    f"wav={wav_l.item() if wav_l is not None else -1:.4f} "
                    f"lat={lat_mse.item():.4f} sem_cos={sem_cos:.4f} kl={kl.item():.3f} "
                    f"ctc={ctc.item() if ctc is not None else -1:.4f} gn={gn:.2f} "
                    f"lr=({h_lr:.1e},{b_lr:.1e}) sec={dt:.3f} mem={mem:.2f}GB",
                    flush=True,
                )
                t0 = time.perf_counter()

            if step % args.val_every == 0 or step == args.phase1_steps or step == args.max_steps:
                v = validate(model, mimi_ref, dev_utts, args, step, args.out_dir, mel_fn, device)
                print(f"[val] {json.dumps(v)}", flush=True)
                with (args.out_dir / "val_log.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(v) + "\n")

            if step % args.save_every == 0 or step == args.phase1_steps or step == args.max_steps:
                save(last_ckpt)
            if step >= args.max_steps:
                break

    save(last_ckpt)
    print(f"[done] Saved {last_ckpt}", flush=True)


if __name__ == "__main__":
    main()
