"""Phase 2: Train Encoder-Frozen Decoder-Only MimiVAEV2 (Causal 32d->512d Upsampler + Frozen GAN Mimi Decoder).

Invariants:
  - Frozen v1 Encoder (from mimi-vae-32d-v1/last.pt): 32d latent space is 100% UNCHANGED!
  - Frozen Original 7M-hr GAN Mimi Decoder (pretrained_models/mimi): 0 weight updates -> preserves GAN crispness!
  - Distills against Original Mimi 32-RVQ 512d manifold (nq=32, SIM_prompt ceiling 0.7446).

Two-Stage Schedule:
  - Stage A (steps 1..stage_a_steps): Fast latent-only warmup (L1 + Cosine to orig_rvq32_512, no decoder backprop)
  - Stage B (steps stage_a_steps+1..max_steps): End-to-end through FROZEN GAN Mimi Decoder
      (Latent anchor L1+Cos + MultiScaleMel + MultiResSTFT + Waveform L1)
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
import torchaudio
from torch.utils.data import DataLoader, Dataset
from transformers import MimiModel

from mot_speech.codec.mimi_vae import HOP, SR
from mot_speech.codec.mimi_vae_v2 import MimiVAEV2, MimiVAEV2Config
from mot_speech.utils.speaker_utils import CampplusExtractor
from mot_speech.codec.audio_losses import MultiScaleMel, multi_res_stft
from mot_speech.dataset.bucket_sampler import SecondsBucketSampler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mimi-dir", type=Path, required=True)
    p.add_argument("--v1-checkpoint", type=Path, required=True)
    p.add_argument("--campplus-onnx", type=Path, required=True)
    p.add_argument("--train-manifests", type=Path, nargs="+", required=True)
    p.add_argument("--dev-dataset", type=Path, required=True, help="Pair dataset JSON (e.g. dev200.json)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")

    # Upsampler architecture
    p.add_argument("--up-hidden", type=int, default=512)
    p.add_argument("--up-layers", type=int, default=6)
    p.add_argument("--up-heads", type=int, default=8)
    p.add_argument("--up-ffn", type=int, default=1536)
    p.add_argument("--up-conv-kernel", type=int, default=5)
    p.add_argument("--target-nq", type=int, default=32)

    # Schedule & optimizer
    p.add_argument("--stage-a-steps", type=int, default=3000)
    p.add_argument("--max-steps", type=int, default=12000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Loss weights
    p.add_argument("--w-lat-l1", type=float, default=2.0)
    p.add_argument("--w-lat-cos", type=float, default=2.0)
    p.add_argument("--w-mel", type=float, default=4.0)
    p.add_argument("--w-stft", type=float, default=1.0)
    p.add_argument("--w-wav", type=float, default=0.5)

    # Batching & runtime
    p.add_argument("--batch-seconds", type=float, default=48.0)
    p.add_argument("--max-batch", type=int, default=12)
    p.add_argument("--max-sec", type=float, default=6.0)
    p.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--val-every", type=int, default=1500)
    p.add_argument("--save-every", type=int, default=1500)
    p.add_argument("--val-pairs", type=int, default=40)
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


class WavOnlyDataset(Dataset):
    def __init__(self, utts: list[dict], max_sec: float):
        self.utts = utts
        self.max_samples = int(max_sec * SR)

    def __len__(self) -> int:
        return len(self.utts)

    def __getitem__(self, i: int) -> dict:
        u = self.utts[i]
        wav, sr = torchaudio.load(u["wav_path"])
        wav = wav.mean(0)
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        if wav.numel() > self.max_samples:
            s = random.randint(0, wav.numel() - self.max_samples)
            wav = wav[s : s + self.max_samples]
        return {"wav": wav}


def collate_wavs(items: list[dict]) -> dict:
    ns = [it["wav"].numel() for it in items]
    t_len = ((max(ns) + HOP - 1) // HOP) * HOP
    wav = torch.zeros(len(items), t_len, dtype=torch.float32)
    for b, it in enumerate(items):
        wav[b, : ns[b]] = it["wav"]
    return {"wav": wav, "n": torch.tensor(ns, dtype=torch.long)}


@torch.no_grad()
def compute_rvq_target(mimi_ref: MimiModel, wav: torch.Tensor, nq: int) -> torch.Tensor:
    """Compute frozen original Mimi nq-RVQ 512d decoder target [B, TL, 512]."""
    with torch.autocast("cuda", enabled=False):
        codes = mimi_ref.encode(wav.unsqueeze(1).float(), num_quantizers=nq).audio_codes
        return mimi_ref.quantizer.decode(codes).transpose(1, 2).contiguous()


def sample_noisy_z(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Mix 40% clean mu, 30% VAE posterior sample, 30% Flow-noise robustness N(0, U(0.05, 0.25))."""
    bsz = mu.shape[0]
    u = torch.rand(bsz, device=mu.device)
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(mu)
    flow_sigma = 0.05 + 0.20 * torch.rand((bsz, 1, 1), device=mu.device, dtype=mu.dtype)
    z_out = mu.clone()
    m_smp = (u >= 0.40) & (u < 0.70)
    m_flw = u >= 0.70
    if m_smp.any():
        z_out[m_smp] = mu[m_smp] + std[m_smp] * eps[m_smp]
    if m_flw.any():
        z_out[m_flw] = mu[m_flw] + flow_sigma[m_flw] * eps[m_flw]
    return z_out


@torch.no_grad()
def validate_pairs(
    model: MimiVAEV2,
    mimi_ref: MimiModel,
    dev_ds: dict,
    mel_fn: MultiScaleMel,
    spk_ext: CampplusExtractor,
    spk_cache: dict[str, torch.Tensor],
    device: torch.device,
    n_pairs: int,
    target_nq: int,
    step: int,
) -> dict:
    model.eval()
    utts = dev_ds["utterances"]
    pairs = dev_ds["pairs"][:n_pairs]
    gen = torch.Generator(device=device).manual_seed(1234)

    mel_mu_l, mel_n25_l, cos_l = [], [], []
    sim_re_mu, sim_pr_mu, sim_pr_n25 = [], [], []

    def get_spk(uid: str) -> torch.Tensor:
        if uid not in spk_cache:
            spk_cache[uid] = spk_ext.extract_file(utts[uid]["wav_path"])
        return spk_cache[uid]

    for p in pairs:
        p_uid, t_uid = p["prompt_utt_id"], p["target_utt_id"]
        spk_p = get_spk(p_uid)
        spk_t = get_spk(t_uid)

        wav, sr = torchaudio.load(utts[t_uid]["wav_path"])
        wav = wav.mean(0)
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        orig_n = wav.numel()
        w_pad = F.pad(wav, (0, (-orig_n) % HOP)).unsqueeze(0).to(device)
        z_tgt = compute_rvq_target(mimi_ref, w_pad, target_nq)

        enc = model.encode(w_pad.unsqueeze(1), sample=False)
        mu = enc["mu"]
        z_n25 = mu + 0.25 * torch.randn(mu.shape, device=device, dtype=mu.dtype, generator=gen)

        with torch.autocast("cuda", enabled=False):
            y_mu, emb_mu = model.decode(mu)
            y_n25, _ = model.decode(z_n25)

        t_min = min(emb_mu.shape[1], z_tgt.shape[1])
        cos_l.append(F.cosine_similarity(emb_mu[:, :t_min].float(), z_tgt[:, :t_min].float(), dim=-1).mean().item())

        y_mu_1 = y_mu[0, 0, :orig_n]
        y_n25_1 = y_n25[0, 0, :orig_n]
        gt_t = wav[:orig_n].unsqueeze(0).to(device)
        mel_mu_l.append(mel_fn(y_mu_1.unsqueeze(0), gt_t).item())
        mel_n25_l.append(mel_fn(y_n25_1.unsqueeze(0), gt_t).item())

        s_mu = spk_ext.extract_waveform(y_mu_1.cpu().float(), SR)
        s_n25 = spk_ext.extract_waveform(y_n25_1.cpu().float(), SR)
        sim_re_mu.append(F.cosine_similarity(s_mu.view(1, -1), spk_t.view(1, -1)).item())
        sim_pr_mu.append(F.cosine_similarity(s_mu.view(1, -1), spk_p.view(1, -1)).item())
        sim_pr_n25.append(F.cosine_similarity(s_n25.view(1, -1), spk_p.view(1, -1)).item())

    model.train()
    return {
        "step": step,
        "val_lat_cos": round(sum(cos_l) / len(cos_l), 4),
        "val_mel_mu": round(sum(mel_mu_l) / len(mel_mu_l), 4),
        "val_mel_n25": round(sum(mel_n25_l) / len(mel_n25_l), 4),
        "val_sim_resyn_mu": round(sum(sim_re_mu) / len(sim_re_mu), 4),
        "val_sim_prompt_mu": round(sum(sim_pr_mu) / len(sim_pr_mu), 4),
        "val_sim_prompt_n25": round(sum(sim_pr_n25) / len(sim_pr_n25), 4),
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mimi_ref = MimiModel.from_pretrained(args.mimi_dir, local_files_only=True).to(device).eval()
    for p in mimi_ref.parameters():
        p.requires_grad_(False)

    cfg = MimiVAEV2Config(
        mimi_dir=str(args.mimi_dir),
        v1_checkpoint=str(args.v1_checkpoint),
        up_hidden=args.up_hidden,
        up_layers=args.up_layers,
        up_heads=args.up_heads,
        up_ffn=args.up_ffn,
        up_conv_kernel=args.up_conv_kernel,
    )
    model = MimiVAEV2(cfg, orig_mimi=mimi_ref).to(device)
    trainable_params = list(model.from_latent.parameters())
    n_train = sum(p.numel() for p in trainable_params) / 1e6
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad) / 1e6
    print(f"[init] MimiVAEV2 trainable_upsampler={n_train:.2f}M, frozen_enc+dec={n_frozen:.2f}M, target_nq={args.target_nq}", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    mel_fn = MultiScaleMel().to(device)
    spk_ext = CampplusExtractor(args.campplus_onnx, num_threads=2)
    spk_cache: dict[str, torch.Tensor] = {}

    train_utts = load_utts(args.train_manifests)
    dev_ds = json.loads(args.dev_dataset.read_text(encoding="utf-8"))
    print(f"[data] train_utts={len(train_utts)}, dev_pairs={min(args.val_pairs, len(dev_ds['pairs']))}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    last_ckpt = args.out_dir / "last.pt"
    best_ckpt = args.out_dir / "best.pt"

    step, best_sim = 0, -1.0
    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.from_latent.load_state_dict(ck["upsampler"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        step = int(ck["step"])
        best_sim = float(ck.get("best_sim", -1.0))
        print(f"[resume] Loaded {last_ckpt} at step={step}, best_sim={best_sim:.4f}", flush=True)

    def lr_for_step(s: int) -> float:
        if s <= args.warmup:
            return args.lr * max(1, s) / max(1, args.warmup)
        prog = min(1.0, (s - args.warmup) / max(1, args.max_steps - args.warmup))
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def save_ckpt(path: Path, save_opt: bool = True) -> None:
        tmp = path.with_suffix(".tmp")
        pkg = {
            "arch": "mimi_vae_v2",
            "config": model.config_dict(),
            "upsampler": model.from_latent.state_dict(),
            "step": step,
            "best_sim": best_sim,
        }
        if save_opt:
            pkg["optimizer"] = optimizer.state_dict()
        torch.save(pkg, tmp)
        os.replace(tmp, path)

    ds = WavOnlyDataset(train_utts, args.max_sec)
    sampler = SecondsBucketSampler(train_utts, args.batch_seconds, args.max_sec, args.max_batch, shuffle=True, seed=args.seed)

    model.train()
    t_win = time.perf_counter()
    win_steps = 0

    while step < args.max_steps:
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_wavs)
        for batch in loader:
            step += 1
            win_steps += 1
            in_stage_a = step <= args.stage_a_steps
            if step == args.stage_a_steps + 1:
                print(f"[stage-B] step={step} Enabling End-to-End Mel+STFT+Wav backprop through FROZEN GAN Mimi Decoder!", flush=True)

            cur_lr = lr_for_step(step)
            for g in optimizer.param_groups:
                g["lr"] = cur_lr

            wav = batch["wav"].to(device, non_blocking=True)
            n = batch["n"].to(device, non_blocking=True)
            tl = wav.shape[1] // HOP
            low_lens = (n + HOP - 1) // HOP
            valid_low = torch.arange(tl, device=device)[None, :] < low_lens[:, None]
            valid_wav = torch.arange(wav.shape[1], device=device)[None, :] < n[:, None]
            valid_ratio = valid_wav.float().mean().clamp_min(0.1)

            with torch.no_grad():
                enc = model.encode(wav.unsqueeze(1), sample=False)
                z_in = sample_noisy_z(enc["mu"], enc["logvar"])
                z_tgt = compute_rvq_target(mimi_ref, wav, args.target_nq)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(args.amp == "bf16")):
                emb_512 = model.from_latent(z_in)
                wav_hat = None if in_stage_a else model.decode_from_512(emb_512)

            m_low = valid_low.unsqueeze(-1).float()
            t_min = min(emb_512.shape[1], z_tgt.shape[1])
            emb_f = emb_512[:, :t_min].float()
            tgt_f = z_tgt[:, :t_min].float()
            m_f = m_low[:, :t_min]

            lat_l1 = ((emb_f - tgt_f).abs() * m_f).sum() / (m_f.sum().clamp_min(1.0) * 512.0)
            cos_sim_val = (F.cosine_similarity(emb_f, tgt_f, dim=-1) * m_f.squeeze(-1)).sum() / m_f.sum().clamp_min(1.0)
            lat_cos = 1.0 - cos_sim_val

            loss = args.w_lat_l1 * lat_l1 + args.w_lat_cos * lat_cos
            mel_v = stft_v = wav_v = 0.0
            if not in_stage_a:
                x_hat = wav_hat[:, 0, : wav.shape[1]].float() * valid_wav.float()
                y_gt = wav.float() * valid_wav.float()
                mel_l = mel_fn(x_hat, y_gt) / valid_ratio
                stft_l = multi_res_stft(x_hat, y_gt) / valid_ratio
                wav_l = (x_hat - y_gt).abs().sum() / valid_wav.float().sum().clamp_min(1.0)
                loss = loss + args.w_mel * mel_l + args.w_stft * stft_l + args.w_wav * wav_l
                mel_v, stft_v, wav_v = mel_l.item(), stft_l.item(), wav_l.item()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item()
            optimizer.step()

            if step == 1 or step % args.log_every == 0 or step == args.stage_a_steps or step == args.max_steps:
                dt = (time.perf_counter() - t_win) / max(1, win_steps)
                mem = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                st_str = "A" if in_stage_a else "B"
                print(
                    f"[step {step:05d}/{args.max_steps} {st_str}] loss={loss.item():.4f} "
                    f"lat_l1={lat_l1.item():.4f} lat_cos={cos_sim_val.item():.4f} "
                    f"mel={mel_v:.4f} stft={stft_v:.4f} wav={wav_v:.4f} "
                    f"gn={gn:.2f} lr={cur_lr:.2e} {dt:.3f}s/st mem={mem:.2f}GB",
                    flush=True,
                )
                t_win = time.perf_counter()
                win_steps = 0

            if step == args.stage_a_steps or step % args.val_every == 0 or step == args.max_steps:
                vres = validate_pairs(
                    model, mimi_ref, dev_ds, mel_fn, spk_ext, spk_cache,
                    device, args.val_pairs, args.target_nq, step,
                )
                print(
                    f"[VAL step={step:05d}] lat_cos={vres['val_lat_cos']:.4f} "
                    f"mel_mu={vres['val_mel_mu']:.4f} mel_n25={vres['val_mel_n25']:.4f} "
                    f"SIM_resyn={vres['val_sim_resyn_mu']:.4f} "
                    f"SIM_prompt_mu={vres['val_sim_prompt_mu']:.4f} "
                    f"SIM_prompt_n25={vres['val_sim_prompt_n25']:.4f}",
                    flush=True,
                )
                with (args.out_dir / "val_log.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(vres) + "\n")
                if vres["val_sim_prompt_mu"] > best_sim:
                    best_sim = vres["val_sim_prompt_mu"]
                    save_ckpt(best_ckpt, save_opt=False)
                    print(f"  [best] Updated best.pt -> val_sim_prompt_mu={best_sim:.4f}", flush=True)

            if step % args.save_every == 0 or step == args.max_steps:
                save_ckpt(last_ckpt, save_opt=True)

            if step >= args.max_steps:
                break

    print(f"[done] MimiVAEV2 finished at step={step}, best_sim_prompt_mu={best_sim:.4f}", flush=True)


if __name__ == "__main__":
    main()
