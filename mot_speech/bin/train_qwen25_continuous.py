"""Train Phase 0a Full-FT Qwen25ContinuousLM on official Qwen2.5-0.5B-Instruct + .original.txt."""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from mot_speech.bin.train_continuous_lm import (
    ContinuousPairDataset,
    collate_continuous_pairs,
    combine_latent_stats,
    estimate_continuous_costs,
    save_ckpt,
)
from mot_speech.dataset.bucket_sampler import LengthBucketBatchSampler
from mot_speech.llm.qwen25_continuous_lm import (
    Qwen25ContinuousConfig,
    Qwen25ContinuousLM,
    load_pretrained_qwen25_continuous_lm,
    tokenize_text_pair,
)


def batch_to_qwen25_inputs(batch: dict, tokenizer, device: torch.device):
    tokens = [
        tokenize_text_pair(tokenizer, p, t, device)
        for p, t in zip(batch["prompt_text"], batch["target_text"])
    ]
    cond_ids, uncond_ids = zip(*tokens)
    kwargs = {}
    if "prompt_speaker_emb" in batch:
        kwargs["speaker_emb"] = batch["prompt_speaker_emb"].to(device, non_blocking=True)
    args = (
        cond_ids,
        uncond_ids,
        batch["prompt_z"].to(device, non_blocking=True),
        batch["prompt_lengths"],
        batch["target_z"].to(device, non_blocking=True),
        batch["target_lengths"],
    )
    return args, kwargs


@torch.no_grad()
def probe_checkpoint(
    model: Qwen25ContinuousLM,
    dev_ds: Dataset,
    tokenizer,
    device: torch.device,
    name: str,
    amp_dtype: torch.dtype | None = None,
    step: int | None = None,
    n_probe_max: int = 32,
) -> dict:
    model.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"
    n_probe = min(n_probe_max, len(dev_ds))
    rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(12345)
    if device.type == "cuda":
        torch.cuda.manual_seed(12345)

    try:
        flow_mses, flow_l1s, stop_bces, cont_ps, final_ps = [], [], [], [], []
        shuf_mses, sample_cos_list, sample_l1_list = [], [], []
        stride = max(1, len(dev_ds) // max(1, n_probe))
        probe_indices = [i * stride for i in range(n_probe) if i * stride < len(dev_ds)]

        for k, idx in enumerate(probe_indices):
            sample = dev_ds[idx]
            batch = collate_continuous_pairs([sample])
            args, kwargs = batch_to_qwen25_inputs(batch, tokenizer, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(*args, apply_hist_noise=False, **kwargs)
            flow_mses.append(out["flow_mse"].item())
            flow_l1s.append(out["flow_l1"].item())
            stop_bces.append(out["stop_bce"].item())
            cont_ps.append(out["continue_stop_prob"].item())
            final_ps.append(out["final_stop_prob"].item())

            if k < 8 and len(probe_indices) > 1:
                other = dev_ds[probe_indices[(k + 1) % len(probe_indices)]]
                shuf_sample = dict(sample)
                shuf_sample["target_text"] = other["target_text"]
                s_batch = collate_continuous_pairs([shuf_sample])
                s_args, s_kwargs = batch_to_qwen25_inputs(s_batch, tokenizer, device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    s_out = model(*s_args, apply_hist_noise=False, **s_kwargs)
                shuf_mses.append(s_out["flow_mse"].item())

            if k < 4:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    ex = model.frame_conditions(
                        *args, speaker_emb=kwargs.get("speaker_emb"), apply_hist_noise=False,
                    )
                    gen = torch.Generator(device=device).manual_seed(12345 + k)
                    if hasattr(model.flow_head, "encode_prompt_kv"):
                        kp_b, vp_b, pm_b = model.flow_head.encode_prompt_kv(
                            ex["prompt_z_norm"].to(dtype=ex["condition"].dtype), ex["prompt_mask"]
                        )
                        fidx = ex["frame_batch_idx"]
                        z_hat = model.flow_head.sample_with_prompt(
                            ex["condition"], None, (kp_b[fidx], vp_b[fidx], pm_b[fidx]),
                            cfg_scale=1.0, nfe=8, noise_scale=0.8, sway_coef=-0.5, generator=gen,
                        )
                    else:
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
        text_sens = (sum(shuf_mses) / len(shuf_mses) - sum(flow_mses[:len(shuf_mses)]) / len(shuf_mses)) if shuf_mses else 0.0
        s_cos = sum(sample_cos_list) / max(1, len(sample_cos_list))
        s_l1 = sum(sample_l1_list) / max(1, len(sample_l1_list))
        tag = f"{name} step={step}" if step is not None else name
        print(
            f"[probe:{tag} n={len(probe_indices)}] flow_mse={mean_mse:.4f} flow_l1={mean_l1:.4f} "
            f"text_sens={text_sens:+.4f} stop_bce={mean_stop:.4f} "
            f"cont_p={mean_cont_p:.3f} fin_p={mean_fin_p:.3f} "
            f"ode_cos={s_cos:.4f} ode_l1={s_l1:.4f}",
            flush=True,
        )
        return {"flow_mse": mean_mse, "flow_l1": mean_l1, "text_sens": text_sens, "ode_cos": s_cos, "stop_bce": sum(stop_bces) / max(1, len(stop_bces))}
    finally:
        torch.random.set_rng_state(rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, device)
        model.train()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=Path("../pretrained_models/Qwen2.5-0.5B-Instruct"))
    p.add_argument("--train-dataset", type=Path, nargs="+", required=True)
    p.add_argument("--train-latents", type=Path, nargs="+", required=True)
    p.add_argument("--dev-dataset", type=Path, required=True)
    p.add_argument("--dev-latents", type=Path, required=True)
    p.add_argument("--speaker-embeddings", type=Path, default=None)
    p.add_argument("--dev-speaker-embeddings", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")

    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--flow-hidden", type=int, default=512)
    p.add_argument("--flow-ffn", type=int, default=1024)
    p.add_argument("--flow-layers", type=int, default=3)
    p.add_argument("--flow-mult", type=int, default=4)
    p.add_argument("--hist-noise-max", type=float, default=0.25)
    p.add_argument("--hist-noise-prob", type=float, default=0.80)
    p.add_argument("--stop-loss-weight", type=float, default=0.2)
    p.add_argument("--cfg-text-drop-prob", type=float, default=0.1)

    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-train-pairs", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone-lr", type=float, default=8e-5)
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
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--probe-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else None

    print("[data] Loading training manifests (.original.txt) and RAM latents...", flush=True)
    t_d0 = time.perf_counter()
    train_parts = [
        ContinuousPairDataset(ds_p, lat_p, speaker_embeddings_path=args.speaker_embeddings)
        for ds_p, lat_p in zip(args.train_dataset, args.train_latents)
    ]
    z_mean, z_std = combine_latent_stats(train_parts)
    train_full: Dataset = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    train_ds: Dataset = Subset(train_full, list(range(min(args.max_train_pairs, len(train_full))))) if args.max_train_pairs > 0 else train_full

    dev_ds = ContinuousPairDataset(args.dev_dataset, args.dev_latents, speaker_embeddings_path=args.dev_speaker_embeddings)
    print(f"[data] Loaded {len(train_ds)} train pairs, {len(dev_ds)} dev pairs in {time.perf_counter() - t_d0:.2f}s", flush=True)

    cfg = Qwen25ContinuousConfig(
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
    model, tokenizer = load_pretrained_qwen25_continuous_lm(cfg)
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
        f"[model] Qwen25ContinuousLM (Full-FT) ready: backbone={n_bb/1e6:.2f}M (lr={args.backbone_lr}), "
        f"heads+flow={n_hd/1e6:.2f}M (lr={args.lr}), total={(n_bb+n_hd)/1e6:.2f}M, "
        f"speech_norm_init={model.speech_norm.weight.mean().item():.5f}",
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
    print(f"[sched] batches/epoch={batches_per_epoch} grad_accum={args.grad_accum} steps/epoch={steps_per_epoch} total_steps={total_steps} warmup={warmup_steps}", flush=True)

    step, start_epoch, resume_batch, total_target_frames, best_dev_mse = 0, 0, 0, 0, float("inf")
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
        print(f"[resume] Loaded {last_ckpt} at step={step} epoch={start_epoch} batch={resume_batch}", flush=True)

    def set_lr(cur_step: int) -> None:
        if cur_step < warmup_steps:
            scale = float(cur_step + 1) / float(max(1, warmup_steps))
        else:
            prog = min(1.0, float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
            scale = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * scale

    if step == 0:
        probe_checkpoint(model, dev_ds, tokenizer, device, "dev200", amp_dtype=amp_dtype, step=0)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_count, accum_frames, steps_since_log = 0, 0, 0
    log_stats = {"loss": 0.0, "flow_mse": 0.0, "flow_l1": 0.0, "stop_bce": 0.0, "n": 0}
    t_win = time.perf_counter()
    done_flag = (args.max_steps > 0 and step >= args.max_steps)

    for epoch in range(start_epoch, args.epochs):
        if done_flag:
            break
        sampler = LengthBucketBatchSampler(
            costs, max_tokens=args.max_batch_tokens, max_batch_size=args.max_batch_size, seed=args.seed, epoch=epoch,
        )
        loader = DataLoader(
            train_ds, batch_sampler=sampler, num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"), collate_fn=collate_continuous_pairs,
        )
        for b_idx, batch in enumerate(loader):
            if epoch == start_epoch and b_idx < resume_batch:
                continue

            m_args, m_kwargs = batch_to_qwen25_inputs(batch, tokenizer, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model(*m_args, **m_kwargs)

            n_fr = max(1, int(out["target_frames"]))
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
                accum_count, accum_frames = 0, 0

                if step % args.log_every == 0 or step == 1 or step == total_steps:
                    dt = max(1e-6, time.perf_counter() - t_win)
                    n_s = max(1, log_stats["n"])
                    mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    l_tot = log_stats["loss"] / n_s
                    l_mse = log_stats["flow_mse"] / n_s
                    l_l1 = log_stats["flow_l1"] / n_s
                    l_stp = log_stats["stop_bce"] / n_s
                    lr_bb = optimizer.param_groups[0]["lr"]
                    lr_hd = optimizer.param_groups[1]["lr"]
                    sec_st = dt / max(1, steps_since_log)
                    print(
                        f"[train] ep={epoch+1}/{args.epochs} step={step}/{total_steps} "
                        f"loss={l_tot:.4f} flow_mse={l_mse:.4f} "
                        f"flow_l1={l_l1:.4f} stop={l_stp:.4f} gn={gn:.3f} "
                        f"lr_bb={lr_bb:.2e} lr_hd={lr_hd:.2e} "
                        f"sec/step={sec_st:.3f} mem={mem_gb:.2f}GB",
                        flush=True,
                    )
                    log_stats = {"loss": 0.0, "flow_mse": 0.0, "flow_l1": 0.0, "stop_bce": 0.0, "n": 0}
                    steps_since_log = 0
                    t_win = time.perf_counter()

                if step % args.probe_every == 0 or step == total_steps:
                    dev_m = probe_checkpoint(model, dev_ds, tokenizer, device, "dev200", amp_dtype=amp_dtype, step=step)
                    if dev_m["flow_mse"] < best_dev_mse:
                        best_dev_mse = dev_m["flow_mse"]
                        save_ckpt(
                            args.out_dir / "best.pt", model, None,
                            step=step, epoch=epoch, batch_in_epoch=b_idx + 1,
                            target_frames=total_target_frames, best_dev_mse=best_dev_mse, save_optimizer=False,
                        )

                if step % args.save_every == 0 or step == total_steps:
                    save_ckpt(
                        args.out_dir / "last.pt", model, optimizer,
                        step=step, epoch=epoch, batch_in_epoch=b_idx + 1,
                        target_frames=total_target_frames, best_dev_mse=best_dev_mse, save_optimizer=True,
                    )
                    if step % args.save_every == 0:
                        save_ckpt(
                            args.out_dir / f"step{step:06d}.pt", model, None,
                            step=step, epoch=epoch, batch_in_epoch=b_idx + 1,
                            target_frames=total_target_frames, best_dev_mse=best_dev_mse, save_optimizer=False,
                        )

                if args.max_steps > 0 and step >= args.max_steps:
                    done_flag = True
                    break

        resume_batch = 0
        if not done_flag and (steps_per_epoch >= 100 or epoch + 1 == args.epochs):
            save_ckpt(
                args.out_dir / "last.pt", model, optimizer,
                step=step, epoch=epoch + 1, batch_in_epoch=0,
                target_frames=total_target_frames, best_dev_mse=best_dev_mse, save_optimizer=True,
            )

    print(f"[done] Training finished at step={step}, total_target_frames={total_target_frames}, best_dev_mse={best_dev_mse:.4f}", flush=True)


if __name__ == "__main__":
    main()
