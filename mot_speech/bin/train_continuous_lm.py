"""Train 0-LocalTransformer ContinuousSpeechLM (Qwen2-0.5B + AdaLN ResMLP Flow Head) on 12.5 Hz Mimi-32d-VAE latents."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from mot_speech.dataset.bucket_sampler import LengthBucketBatchSampler
from mot_speech.llm.continuous_lm import ContinuousLMConfig, ContinuousSpeechLM, load_pretrained_continuous_lm
def _tokenize_concat_pair(tokenizer, prompt_text: str, target_text: str, device: torch.device) -> tuple[torch.Tensor, int]:
    prompt = tokenizer.encode(prompt_text)
    target = tokenizer.encode(target_text)
    return torch.tensor(prompt + target, dtype=torch.long, device=device), len(target)


class ContinuousPairDataset(Dataset):
    """RAM-backed pair dataset pairing dataset.json metadata with monolithic fp16 Mimi-VAE latents."""

    def __init__(
        self,
        manifest_path: str | Path,
        latents_path: str | Path,
        *,
        speaker_embeddings_path: str | Path | None = None,
        strict_speaker: bool = True,
    ):
        manifest_path = Path(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.utterances: dict[str, dict] = manifest["utterances"]
        self.pairs: list[dict] = manifest["pairs"]

        lat_pkg = torch.load(latents_path, map_location="cpu", weights_only=True)
        self.latents: dict[str, torch.Tensor] = lat_pkg["latents"]
        self.lat_mean: torch.Tensor = lat_pkg["mean"].float()
        self.lat_std: torch.Tensor = lat_pkg["std"].float()
        self.total_frames: int = int(lat_pkg["total_frames"])

        # Keep only pairs whose prompt and target latents exist and are non-empty
        valid_pairs = []
        for p in self.pairs:
            p_z = self.latents.get(p["prompt_utt_id"])
            t_z = self.latents.get(p["target_utt_id"])
            if p_z is not None and t_z is not None and p_z.shape[0] > 0 and t_z.shape[0] > 0:
                valid_pairs.append(p)
        self.pairs = valid_pairs

        self._speaker_embeddings = None
        self._spk_by_speaker: dict[str, torch.Tensor] = {}
        if speaker_embeddings_path is not None:
            self._speaker_embeddings = torch.load(speaker_embeddings_path, map_location="cpu", weights_only=True)
            for uid, emb in self._speaker_embeddings.items():
                u = self.utterances.get(uid)
                if u is not None:
                    sid = str(u.get("speaker_id", uid.split("_")[0]))
                    if sid not in self._spk_by_speaker:
                        self._spk_by_speaker[sid] = emb.to(torch.float32)
            n_exact, n_spk_fb, n_zero_fb = 0, 0, 0
            for p in self.pairs:
                p_uid = p["prompt_utt_id"]
                if p_uid in self._speaker_embeddings:
                    n_exact += 1
                else:
                    p_entry = self.utterances[p_uid]
                    sid = str(p_entry.get("speaker_id", p_uid.split("_")[0]))
                    if sid in self._spk_by_speaker:
                        n_spk_fb += 1
                    else:
                        n_zero_fb += 1
            print(
                f"[dataset:{manifest_path.name}] pairs={len(self.pairs)} spk_exact={n_exact} "
                f"spk_fallback={n_spk_fb} zero_fallback={n_zero_fb}",
                flush=True,
            )
            if strict_speaker and n_zero_fb > 0:
                raise ValueError(
                    f"Missing speaker embeddings for {n_zero_fb}/{len(self.pairs)} pairs in {manifest_path.name} "
                    f"(from {speaker_embeddings_path}). Pass strict_speaker=False only if intentional."
                )

    def __len__(self) -> int:
        return len(self.pairs)

    def estimate_pair_cost(self, index: int) -> int:
        pair = self.pairs[index]
        p_uid = pair["prompt_utt_id"]
        t_uid = pair["target_utt_id"]
        pf = int(self.latents[p_uid].shape[0])
        tf = int(self.latents[t_uid].shape[0])
        tc = len(self.utterances[p_uid]["text"]) + len(self.utterances[t_uid]["text"])
        return pf + tf + max(4, tc // 4) + 4

    def __getitem__(self, index: int) -> dict:
        pair = self.pairs[index]
        p_uid = pair["prompt_utt_id"]
        t_uid = pair["target_utt_id"]
        p_entry = self.utterances[p_uid]
        t_entry = self.utterances[t_uid]

        sample = {
            "pair_id": pair["pair_id"],
            "prompt_utt_id": p_uid,
            "target_utt_id": t_uid,
            "prompt_text": p_entry["text"],
            "target_text": t_entry["text"],
            "prompt_z": self.latents[p_uid].float(),
            "target_z": self.latents[t_uid].float(),
        }
        if self._speaker_embeddings is not None:
            emb = self._speaker_embeddings.get(p_uid)
            if emb is None:
                sid = str(p_entry.get("speaker_id", p_uid.split("_")[0]))
                emb = self._spk_by_speaker.get(sid)
            if emb is None:
                emb = torch.zeros(192, dtype=torch.float32)
            sample["prompt_speaker_emb"] = emb.to(torch.float32)
        return sample


def estimate_continuous_costs(ds) -> list[int]:
    if isinstance(ds, Subset):
        base = estimate_continuous_costs(ds.dataset)
        return [base[i] for i in ds.indices]
    if isinstance(ds, ConcatDataset):
        out = []
        for sub in ds.datasets:
            out.extend(estimate_continuous_costs(sub))
        return out
    if isinstance(ds, ContinuousPairDataset):
        return [ds.estimate_pair_cost(i) for i in range(len(ds))]
    return [256] * len(ds)


def combine_latent_stats(datasets: list[ContinuousPairDataset]) -> tuple[torch.Tensor, torch.Tensor]:
    tot_n = sum(d.total_frames for d in datasets)
    if tot_n <= 0:
        raise ValueError("No latent frames found in training datasets.")
    sum_x = torch.zeros_like(datasets[0].lat_mean, dtype=torch.float64)
    sum_x2 = torch.zeros_like(datasets[0].lat_mean, dtype=torch.float64)
    for d in datasets:
        n = float(d.total_frames)
        m = d.lat_mean.double()
        s = d.lat_std.double()
        sum_x += n * m
        sum_x2 += n * (s.pow(2) + m.pow(2))
    mean = (sum_x / tot_n).float()
    var = (sum_x2 / tot_n - mean.double().pow(2)).clamp_min(1e-6)
    return mean, var.sqrt().float()


def collate_continuous_pairs(samples: list[dict]) -> dict:
    prompt_z = pad_sequence([s["prompt_z"] for s in samples], batch_first=True)
    target_z = pad_sequence([s["target_z"] for s in samples], batch_first=True)
    out = {
        "pair_id": [s["pair_id"] for s in samples],
        "prompt_utt_id": [s["prompt_utt_id"] for s in samples],
        "target_utt_id": [s["target_utt_id"] for s in samples],
        "prompt_text": [s["prompt_text"] for s in samples],
        "target_text": [s["target_text"] for s in samples],
        "prompt_z": prompt_z,
        "prompt_lengths": torch.tensor([s["prompt_z"].shape[0] for s in samples], dtype=torch.long),
        "target_z": target_z,
        "target_lengths": torch.tensor([s["target_z"].shape[0] for s in samples], dtype=torch.long),
    }
    if "prompt_speaker_emb" in samples[0]:
        out["prompt_speaker_emb"] = torch.stack([s["prompt_speaker_emb"] for s in samples], dim=0)
    return out


def batch_to_model_inputs(batch: dict, tokenizer, device: torch.device):
    tokens = [
        _tokenize_concat_pair(tokenizer, p, t, device)
        for p, t in zip(batch["prompt_text"], batch["target_text"])
    ]
    text_ids, target_token_counts = zip(*tokens)
    kwargs = {}
    if "prompt_speaker_emb" in batch:
        kwargs["speaker_emb"] = batch["prompt_speaker_emb"].to(device, non_blocking=True)
    args = (
        text_ids,
        batch["prompt_z"].to(device, non_blocking=True),
        batch["prompt_lengths"],
        batch["target_z"].to(device, non_blocking=True),
        batch["target_lengths"],
        target_token_counts,
    )
    return args, kwargs


@torch.no_grad()
def probe_checkpoint(
    model: ContinuousSpeechLM,
    dev_ds: Dataset,
    tokenizer,
    device: torch.device,
    name: str,
    amp_dtype: torch.dtype | None = None,
    step: int | None = None,
) -> dict:
    model.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"
    n_probe = min(8, len(dev_ds))
    rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(12345)
    if device.type == "cuda":
        torch.cuda.manual_seed(12345)

    try:
        flow_mses, flow_l1s, stop_bces, cont_ps, final_ps = [], [], [], [], []
        shuf_mses = []
        sample_cos_list, sample_l1_list = [], []

        for i in range(n_probe):
            sample = dev_ds[i]
            batch = collate_continuous_pairs([sample])
            args, kwargs = batch_to_model_inputs(batch, tokenizer, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(*args, apply_hist_noise=False, **kwargs)
            flow_mses.append(out["flow_mse"].item())
            flow_l1s.append(out["flow_l1"].item())
            stop_bces.append(out["stop_bce"].item())
            cont_ps.append(out["continue_stop_prob"].item())
            final_ps.append(out["final_stop_prob"].item())

            # Text sensitivity probe: pair current audio with a different utterance's target text
            if n_probe > 1:
                other = dev_ds[(i + 1) % n_probe]
                shuf_sample = dict(sample)
                shuf_sample["target_text"] = other["target_text"]
                s_batch = collate_continuous_pairs([shuf_sample])
                s_args, s_kwargs = batch_to_model_inputs(s_batch, tokenizer, device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    s_out = model(*s_args, apply_hist_noise=False, **s_kwargs)
                shuf_mses.append(s_out["flow_mse"].item())

            # Teacher-forced parallel ODE sample quality on first 4 dev pairs
            if i < 4:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    ex = model.frame_conditions(
                        *args, speaker_emb=kwargs.get("speaker_emb"), apply_hist_noise=False,
                    )
                    gen = torch.Generator(device=device).manual_seed(12345 + i)
                    z_hat = model.flow_head.sample(
                        ex["condition"], None, cfg_scale=1.0, nfe=8, noise_scale=0.8, sway_coef=-0.5, generator=gen,
                    )
                tgt = ex["targets_norm"].float()
                zh = z_hat.float()
                sample_cos_list.append(F.cosine_similarity(zh, tgt, dim=-1).mean().item())
                sample_l1_list.append((zh - tgt).abs().mean().item())

        mean_mse = sum(flow_mses) / max(1, len(flow_mses))
        mean_l1 = sum(flow_l1s) / max(1, len(flow_l1s))
        mean_stop = sum(stop_bces) / max(1, len(stop_bces))
        mean_cont_p = sum(cont_ps) / max(1, len(cont_ps))
        mean_fin_p = sum(final_ps) / max(1, len(final_ps))
        text_sens = (sum(shuf_mses) / len(shuf_mses) - mean_mse) if shuf_mses else 0.0
        s_cos = sum(sample_cos_list) / max(1, len(sample_cos_list))
        s_l1 = sum(sample_l1_list) / max(1, len(sample_l1_list))
        tag = f"{name} step={step}" if step is not None else name
        print(
            f"[probe:{tag}] flow_mse={mean_mse:.4f} flow_l1={mean_l1:.4f} "
            f"text_sens={text_sens:+.4f} stop_bce={mean_stop:.4f} "
            f"cont_p={mean_cont_p:.3f} fin_p={mean_fin_p:.3f} "
            f"ode_cos={s_cos:.4f} ode_l1={s_l1:.4f}",
            flush=True,
        )
        return {
            "flow_mse": mean_mse,
            "flow_l1": mean_l1,
            "text_sens": text_sens,
            "stop_bce": mean_stop,
            "continue_stop_prob": mean_cont_p,
            "final_stop_prob": mean_fin_p,
            "ode_cos": s_cos,
            "ode_l1": s_l1,
        }
    finally:
        torch.random.set_rng_state(rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, device)
        model.train()


def save_ckpt(
    path: Path,
    model: ContinuousSpeechLM,
    optimizer: torch.optim.Optimizer | None,
    *,
    step: int,
    epoch: int,
    batch_in_epoch: int,
    target_frames: int,
    best_dev_mse: float,
    best_dev_stop: float | None = None,
    save_optimizer: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    payload = {
        "config": model.config_dict(),
        "model": model.state_dict(),
        "step": step,
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "target_frames": target_frames,
        "best_dev_mse": best_dev_mse,
    }
    if best_dev_stop is not None:
        payload["best_dev_stop"] = float(best_dev_stop)
    if save_optimizer and optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=Path("../pretrained_models/acoustic_backend"))
    p.add_argument("--train-dataset", type=Path, nargs="+", required=True)
    p.add_argument("--train-latents", type=Path, nargs="+", required=True)
    p.add_argument("--dev-dataset", type=Path, required=True)
    p.add_argument("--dev-latents", type=Path, required=True)
    p.add_argument("--speaker-embeddings", type=Path, default=None)
    p.add_argument("--dev-speaker-embeddings", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")

    # Model architecture / loss hyperparameters
    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--flow-hidden", type=int, default=512)
    p.add_argument("--flow-ffn", type=int, default=1024)
    p.add_argument("--flow-layers", type=int, default=3)
    p.add_argument("--flow-mult", type=int, default=4)
    p.add_argument("--hist-noise-max", type=float, default=0.25)
    p.add_argument("--hist-noise-prob", type=float, default=0.80)
    p.add_argument("--stop-loss-weight", type=float, default=0.2)
    p.add_argument("--cfg-text-drop-prob", type=float, default=0.1)

    # Training schedule
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=0, help="If >0, stop after this many optimizer steps.")
    p.add_argument("--max-train-pairs", type=int, default=0, help="If >0, slice training pairs (e.g. fit16).")
    p.add_argument("--lr", type=float, default=3e-4, help="Peak LR for flow head & conditioning modules.")
    p.add_argument("--backbone-lr", type=float, default=8e-5, help="Peak LR for Qwen2-0.5B backbone.")
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-batch-tokens", type=int, default=1600)
    p.add_argument("--max-batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", action="store_false", dest="bf16")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--probe-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.train_dataset) != len(args.train_latents):
        raise ValueError("--train-dataset and --train-latents must have the same number of paths.")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else None

    print("[data] Loading training manifests and RAM latents...", flush=True)
    t_d0 = time.perf_counter()
    train_parts = [
        ContinuousPairDataset(
            ds_p,
            lat_p,
            speaker_embeddings_path=args.speaker_embeddings,
        )
        for ds_p, lat_p in zip(args.train_dataset, args.train_latents)
    ]
    z_mean, z_std = combine_latent_stats(train_parts)
    train_full: Dataset = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    if args.max_train_pairs > 0:
        n_sub = min(args.max_train_pairs, len(train_full))
        train_ds: Dataset = Subset(train_full, list(range(n_sub)))
    else:
        train_ds = train_full

    dev_ds = ContinuousPairDataset(
        args.dev_dataset,
        args.dev_latents,
        speaker_embeddings_path=args.dev_speaker_embeddings,
    )
    print(
        f"[data] Loaded {len(train_ds)} train pairs, {len(dev_ds)} dev pairs in {time.perf_counter() - t_d0:.2f}s | "
        f"z_std=[{z_std.min():.3f}, {z_std.median():.3f}, {z_std.max():.3f}]",
        flush=True,
    )

    cfg = ContinuousLMConfig(
        model_dir=str(args.model_dir),
        latent_dim=args.latent_dim,
        flow_hidden=args.flow_hidden,
        flow_ffn=args.flow_ffn,
        flow_layers=args.flow_layers,
        flow_mult=args.flow_mult,
        hist_noise_max=args.hist_noise_max,
        hist_noise_prob=args.hist_noise_prob,
        stop_loss_weight=args.stop_loss_weight,
        cfg_text_drop_prob=args.cfg_text_drop_prob,
        speaker_emb_dim=192 if args.speaker_embeddings is not None else 0,
    )
    model, tokenizer = load_pretrained_continuous_lm(cfg)
    model.set_latent_stats(z_mean, z_std)
    model.to(device)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("decoder."):
            backbone_params.append(p)
        else:
            head_params.append(p)
    n_bb = sum(p.numel() for p in backbone_params)
    n_hd = sum(p.numel() for p in head_params)
    print(
        f"[model] ContinuousSpeechLM ready: backbone={n_bb/1e6:.2f}M (lr={args.backbone_lr}), "
        f"heads+flow={n_hd/1e6:.2f}M (lr={args.lr}), total={(n_bb+n_hd)/1e6:.2f}M",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr, "base_lr": args.backbone_lr},
            {"params": head_params, "lr": args.lr, "base_lr": args.lr},
        ],
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    costs = estimate_continuous_costs(train_ds)
    sample_sampler = LengthBucketBatchSampler(
        costs, max_tokens=args.max_batch_tokens, max_batch_size=args.max_batch_size, seed=args.seed, epoch=0,
    )
    batches_per_epoch = len(sample_sampler)
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / max(1, args.grad_accum)))
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 4))
    print(
        f"[sched] batches/epoch={batches_per_epoch} grad_accum={args.grad_accum} "
        f"steps/epoch={steps_per_epoch} total_steps={total_steps} warmup={warmup_steps}",
        flush=True,
    )

    step = 0
    start_epoch = 0
    resume_batch = 0
    total_target_frames = 0
    best_dev_mse = float("inf")

    last_ckpt = args.out_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        step = int(ckpt.get("step", 0))
        start_epoch = int(ckpt.get("epoch", 0))
        resume_batch = int(ckpt.get("batch_in_epoch", 0))
        total_target_frames = int(ckpt.get("target_frames", 0))
        best_dev_mse = float(ckpt.get("best_dev_mse", float("inf")))
        print(
            f"[resume] Loaded {last_ckpt} at step={step} epoch={start_epoch} batch={resume_batch} "
            f"best_dev_mse={best_dev_mse:.4f}",
            flush=True,
        )

    def set_lr(cur_step: int) -> None:
        if cur_step < warmup_steps:
            scale = float(cur_step + 1) / float(max(1, warmup_steps))
        else:
            prog = min(1.0, float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
            scale = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * scale

    if step == 0:
        probe_checkpoint(model, dev_ds, tokenizer, device, "dev", amp_dtype=amp_dtype, step=0)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0
    accum_frames = 0
    log_stats = {"loss": 0.0, "flow_mse": 0.0, "flow_l1": 0.0, "stop_bce": 0.0, "n": 0}
    steps_since_log = 0
    t_win = time.perf_counter()
    done_flag = (args.max_steps > 0 and step >= args.max_steps)

    for epoch in range(start_epoch, args.epochs):
        if done_flag:
            break
        sampler = LengthBucketBatchSampler(
            costs, max_tokens=args.max_batch_tokens, max_batch_size=args.max_batch_size, seed=args.seed, epoch=epoch,
        )
        loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_continuous_pairs,
        )
        for b_idx, batch in enumerate(loader):
            if epoch == start_epoch and b_idx < resume_batch:
                continue

            m_args, m_kwargs = batch_to_model_inputs(batch, tokenizer, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model(*m_args, **m_kwargs)

            n_fr = max(1, int(out["target_frames"]))
            # Frame-weighted loss accumulation
            (out["loss"] * float(n_fr)).backward()
            accum_count += 1
            accum_frames += n_fr

            log_stats["loss"] += out["loss"].item()
            log_stats["flow_mse"] += out["flow_mse"].item()
            log_stats["flow_l1"] += out["flow_l1"].item()
            log_stats["stop_bce"] += out["stop_bce"].item()
            log_stats["n"] += 1

            is_last_batch = (b_idx + 1 == len(loader))
            if accum_count >= args.grad_accum or is_last_batch:
                inv_frames = 1.0 / float(max(1, accum_frames))
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(inv_frames)
                set_lr(step)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                step += 1
                steps_since_log += 1
                total_target_frames += accum_frames
                accum_count = 0
                accum_frames = 0

                if step % args.log_every == 0 or step == 1 or step == total_steps:
                    dt = max(1e-6, time.perf_counter() - t_win)
                    n_s = max(1, log_stats["n"])
                    mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    print(
                        f"[train] ep={epoch+1}/{args.epochs} step={step}/{total_steps} "
                        f"loss={log_stats['loss']/n_s:.4f} flow_mse={log_stats['flow_mse']/n_s:.4f} "
                        f"flow_l1={log_stats['flow_l1']/n_s:.4f} stop={log_stats['stop_bce']/n_s:.4f} gn={gn:.3f} "
                        f"lr_bb={optimizer.param_groups[0]['lr']:.2e} lr_hd={optimizer.param_groups[1]['lr']:.2e} "
                        f"sec/step={dt/max(1, steps_since_log):.3f} mem={mem_gb:.2f}GB",
                        flush=True,
                    )
                    log_stats = {"loss": 0.0, "flow_mse": 0.0, "flow_l1": 0.0, "stop_bce": 0.0, "n": 0}
                    steps_since_log = 0
                    t_win = time.perf_counter()

                if step % args.probe_every == 0 or step == total_steps:
                    dev_m = probe_checkpoint(model, dev_ds, tokenizer, device, "dev", amp_dtype=amp_dtype, step=step)
                    if dev_m["flow_mse"] < best_dev_mse:
                        best_dev_mse = dev_m["flow_mse"]
                        save_ckpt(
                            args.out_dir / "best.pt", model, None,
                            step=step, epoch=epoch, batch_in_epoch=b_idx + 1,
                            target_frames=total_target_frames, best_dev_mse=best_dev_mse,
                            save_optimizer=False,
                        )

                if step % args.save_every == 0 or step == total_steps:
                    save_ckpt(
                        args.out_dir / "last.pt", model, optimizer,
                        step=step, epoch=epoch, batch_in_epoch=b_idx + 1,
                        target_frames=total_target_frames, best_dev_mse=best_dev_mse,
                        save_optimizer=True,
                    )
                    if step % args.save_every == 0:
                        save_ckpt(
                            args.out_dir / f"step{step:06d}.pt", model, None,
                            step=step, epoch=epoch, batch_in_epoch=b_idx + 1,
                            target_frames=total_target_frames, best_dev_mse=best_dev_mse,
                            save_optimizer=False,
                        )

                if args.max_steps > 0 and step >= args.max_steps:
                    done_flag = True
                    break

        resume_batch = 0
        # End-of-epoch checkpoint (skip per-epoch disk thrashing on tiny fit16 runs)
        if not done_flag and (steps_per_epoch >= 100 or epoch + 1 == args.epochs):
            save_ckpt(
                args.out_dir / "last.pt", model, optimizer,
                step=step, epoch=epoch + 1, batch_in_epoch=0,
                target_frames=total_target_frames, best_dev_mse=best_dev_mse,
                save_optimizer=True,
            )

    print(f"[done] Training finished at step={step}, total_target_frames={total_target_frames}, best_dev_mse={best_dev_mse:.4f}", flush=True)


if __name__ == "__main__":
    main()
