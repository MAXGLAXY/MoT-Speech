"""Stage 1b Trainer: Prompt-Conditioned (Conservative Pooled orig_rvq32_512 + CAM++ AdaLN-Zero) MimiVAEV2.

Anti-cheating guarantees:
  1. STRICT cross-utterance same-speaker pairing: prompt_wav != target_wav (always different utterance).
  2. 10% prompt dropout (zeros both spk_emb and prompt_stats).
  3. Random gain perturbation on prompt waveform before computing prompt_stats.
  4. Pure Stage-A latent distillation (L1 + Cosine to orig_rvq32_512; NO non-GAN Mel/STFT/Wav L1).
  5. Warm-starts BIT-EXACTLY from existing v2_last20k or v2_stageA20k/best.pt.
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
from mot_speech.codec.mimi_vae_v2_prompt import (
    MimiVAEV2Prompt,
    MimiVAEV2PromptConfig,
    compute_prompt_rvq32_stats,
)


class CrossUttSpeakerDataset(Dataset):
    """Loads (target_wav, cross_utt_prompt_wav, campp_spk_emb) tuples strictly from different utts."""

    def __init__(
        self,
        manifest_paths: list[Path],
        spk_pt: Path,
        max_sec: float = 5.0,
        prompt_max_sec: float = 5.0,
        seed: int = 42,
    ):
        self.max_samples = int(max_sec * SR)
        self.prompt_max_samples = int(prompt_max_sec * SR)
        self.rng = random.Random(seed)
        self.spks = torch.load(str(spk_pt), map_location="cpu", weights_only=True)

        by_spk: dict[str, list[dict]] = {}
        for mp in manifest_paths:
            d = json.loads(mp.read_text(encoding="utf-8"))
            utts = d.get("utterances", {})
            for uid, u in utts.items():
                wp = u.get("wav_path") or u.get("path")
                sid = u.get("speaker_id")
                if not wp or not sid or uid not in self.spks:
                    continue
                by_spk.setdefault(sid, []).append({"uid": uid, "wav_path": wp, "speaker_id": sid})

        # Keep only speakers with >= 2 utterances so cross-utterance pairing is ALWAYS guaranteed
        self.by_spk = {k: v for k, v in by_spk.items() if len(v) >= 2}
        self.items: list[dict] = []
        for lst in self.by_spk.values():
            self.items.extend(lst)
        print(f"[CrossUttDS] speakers={len(self.by_spk)} utts={len(self.items)}", flush=True)

    def __len__(self) -> int:
        return len(self.items)

    def _load_wav(self, path: str, max_len: int, random_crop: bool) -> torch.Tensor:
        w, sr = torchaudio.load(path)
        if w.shape[0] > 1:
            w = w.mean(dim=0, keepdim=True)
        if sr != SR:
            w = torchaudio.functional.resample(w, sr, SR)
        n = w.shape[1]
        if n > max_len:
            st = random.randint(0, n - max_len) if random_crop else 0
            w = w[:, st : st + max_len]
        return w.squeeze(0)  # [N]

    def __getitem__(self, idx: int) -> dict:
        tgt = self.items[idx]
        pool = self.by_spk[tgt["speaker_id"]]
        prompt = random.choice(pool)
        while prompt["uid"] == tgt["uid"]:
            prompt = random.choice(pool)
        tw = self._load_wav(tgt["wav_path"], self.max_samples, random_crop=True)
        pw = self._load_wav(prompt["wav_path"], self.prompt_max_samples, random_crop=True)
        # Random gain perturbation on prompt audio (+-6 dB) to prevent loudness shortcut
        gain = 10.0 ** (random.uniform(-6.0, 6.0) / 20.0)
        pw = (pw * gain).clamp(-1.0, 1.0)
        spk = self.spks[prompt["uid"]].float()
        return {"target_wav": tw, "prompt_wav": pw, "spk_emb": spk}


def collate_cross_utt(batch: list[dict]) -> dict:
    max_t = max(x["target_wav"].shape[0] for x in batch)
    max_p = max(x["prompt_wav"].shape[0] for x in batch)
    # Pad to multiple of HOP
    max_t = ((max_t + HOP - 1) // HOP) * HOP
    max_p = ((max_p + HOP - 1) // HOP) * HOP
    b = len(batch)
    tw = torch.zeros((b, 1, max_t), dtype=torch.float32)
    pw = torch.zeros((b, 1, max_p), dtype=torch.float32)
    t_frames = torch.zeros(b, dtype=torch.long)
    spk = torch.stack([x["spk_emb"] for x in batch], dim=0)
    for i, x in enumerate(batch):
        nt = x["target_wav"].shape[0]
        np_ = x["prompt_wav"].shape[0]
        tw[i, 0, :nt] = x["target_wav"]
        pw[i, 0, :np_] = x["prompt_wav"]
        t_frames[i] = max(1, nt // HOP)
    return {"target_wav": tw, "prompt_wav": pw, "target_frames": t_frames, "spk_emb": spk}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mimi-dir", type=Path, required=True)
    p.add_argument("--v1-checkpoint", type=Path, required=True)
    p.add_argument("--base-v2-checkpoint", type=Path, required=True)
    p.add_argument("--train-manifests", type=Path, nargs="+", required=True)
    p.add_argument("--spk-pt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-steps", type=int, default=15000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-sec", type=float, default=5.0)
    p.add_argument("--prompt-max-sec", type=float, default=5.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--prompt-drop-prob", type=float, default=0.10)
    p.add_argument("--target-nq", type=int, default=32)
    p.add_argument("--use-prompt-stats", action="store_true", default=True)
    p.add_argument("--no-prompt-stats", action="store_true")
    p.add_argument("--use-campp", action="store_true", default=True)
    p.add_argument("--no-campp", action="store_true")
    p.add_argument("--w-lat-l1", type=float, default=2.0)
    p.add_argument("--w-lat-cos", type=float, default=2.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_ps = False if args.no_prompt_stats else bool(args.use_prompt_stats)
    use_cp = False if args.no_campp else bool(args.use_campp)

    # Read base v2 config so backbone dimensions match identically
    base_ck = torch.load(str(args.base_v2_checkpoint), map_location="cpu", weights_only=False)
    bc = base_ck["config"]
    cfg = MimiVAEV2PromptConfig(
        mimi_dir=str(args.mimi_dir),
        v1_checkpoint=str(args.v1_checkpoint),
        latent_dim=int(bc.get("latent_dim", 32)),
        mimi_dim=int(bc.get("mimi_dim", 512)),
        up_hidden=int(bc.get("up_hidden", 512)),
        up_layers=int(bc.get("up_layers", 6)),
        up_heads=int(bc.get("up_heads", 8)),
        up_ffn=int(bc.get("up_ffn", 1536)),
        up_conv_kernel=int(bc.get("up_conv_kernel", 5)),
        up_dropout=float(bc.get("up_dropout", 0.0)),
        use_prompt_stats=use_ps,
        use_campp=use_cp,
    )
    model = MimiVAEV2Prompt(cfg).to(device)
    missing, unexpected = model.warm_start_from_v2(str(args.base_v2_checkpoint))
    print(f"[Stage1b] Warm-started from {args.base_v2_checkpoint} | missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    print(f"[Stage1b] use_prompt_stats={use_ps} use_campp={use_cp} prompt_drop={args.prompt_drop_prob}", flush=True)

    # Teacher Mimi (frozen, extracts orig_rvq32_512 target & prompt stats)
    teacher = MimiModel.from_pretrained(str(args.mimi_dir)).to(device).eval()
    for p_t in teacher.parameters():
        p_t.requires_grad_(False)

    # Only upsampler parameters train
    trainable = [p for p in model.from_latent.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[Stage1b] Trainable upsampler params={n_train/1e6:.3f}M | device={torch.cuda.get_device_name(0)}", flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    ds = CrossUttSpeakerDataset(args.train_manifests, args.spk_pt, args.max_sec, args.prompt_max_sec, args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True, collate_fn=collate_cross_utt)
    it = iter(loader)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_win = time.perf_counter()
    acc_l1 = acc_cos = 0.0

    for step in range(1, args.max_steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        # Cosine LR
        if step <= args.warmup:
            lr_scale = step / max(1, args.warmup)
        else:
            prog = min(1.0, (step - args.warmup) / max(1, args.max_steps - args.warmup))
            lr_scale = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = args.lr * lr_scale

        tw = batch["target_wav"].to(device, non_blocking=True)
        pw = batch["prompt_wav"].to(device, non_blocking=True)
        tf = batch["target_frames"].to(device, non_blocking=True)
        spk = batch["spk_emb"].to(device, non_blocking=True)

        with torch.no_grad():
            enc_out = model.encode(tw, sample=True)
            mu = enc_out["mu"].float()
            z_samp = enc_out["z"].float()
            # Mix clean mu (40%), VAE sample (30%), and Flow-like noise U(0.05, 0.30) (30%)
            b = mu.shape[0]
            r = torch.rand(b, device=device)
            noise_std = torch.empty(b, 1, 1, device=device).uniform_(0.05, 0.30)
            z_noisy = mu + noise_std * torch.randn_like(mu)
            z_in = torch.where((r < 0.40)[:, None, None], mu, torch.where((r < 0.70)[:, None, None], z_samp, z_noisy))

            t_enc = teacher.encode(tw, num_quantizers=args.target_nq)
            tgt_512 = teacher.quantizer.decode(t_enc.audio_codes).transpose(1, 2).float()
            p_stats = compute_prompt_rvq32_stats(teacher, pw, num_quantizers=args.target_nq) if use_ps else None

            # 10% prompt dropout
            drop_mask = torch.rand(b, device=device) < args.prompt_drop_prob
            if drop_mask.any():
                spk = spk.masked_fill(drop_mask[:, None], 0.0)
                if p_stats is not None:
                    p_stats = p_stats.masked_fill(drop_mask[:, None], 0.0)

        t_min = min(z_in.shape[1], tgt_512.shape[1])
        z_in = z_in[:, :t_min]
        tgt_512 = tgt_512[:, :t_min]
        mask = (torch.arange(t_min, device=device)[None, :] < tf[:, None]).float()  # [B, T]
        denom = mask.sum().clamp(min=1.0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred_512 = model.from_latent(z_in, spk_emb=spk if use_cp else None, prompt_stats=p_stats)
        pred_f = pred_512.float()
        l1 = ((pred_f - tgt_512).abs().mean(dim=-1) * mask).sum() / denom
        cos = ((1.0 - F.cosine_similarity(pred_f, tgt_512, dim=-1)) * mask).sum() / denom
        loss = args.w_lat_l1 * l1 + args.w_lat_cos * cos

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
        optimizer.step()

        acc_l1 += l1.item()
        acc_cos += (1.0 - cos.item())
        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            div = 1.0 if step == 1 else float(args.log_every)
            dt = (time.perf_counter() - t_win) / div
            print(
                f"[step {step:05d}/{args.max_steps}] l1={acc_l1/div:.4f} cos={acc_cos/div:.4f} "
                f"gn={gn:.2f} lr={optimizer.param_groups[0]['lr']:.2e} {dt:.3f}s/st",
                flush=True,
            )
            acc_l1 = acc_cos = 0.0
            t_win = time.perf_counter()

        if step % args.save_every == 0 or step == args.max_steps:
            ck = {
                "upsampler": {k: v.detach().cpu() for k, v in model.from_latent.state_dict().items()},
                "config": model.config_dict(),
                "step": step,
            }
            torch.save(ck, args.out_dir / "last.pt")
            if step == args.max_steps:
                torch.save(ck, args.out_dir / "best.pt")
            print(f"[save] step={step} -> {args.out_dir / 'last.pt'}", flush=True)


if __name__ == "__main__":
    main()
