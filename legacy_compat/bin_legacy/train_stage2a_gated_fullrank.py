"""Stage 2a Trainer: CKA-Guided Modality-Gated Full-Rank L21-L23 (L0-L20 keep LoRA r=16).

Warm-starts losslessly from Exp-6d ep3/last.pt (Step-0 max_abs_diff = 2.289e-05,
OFF mode strictly 0.000e+00 bit-identical to vanilla Qwen2.5-0.5B-Instruct).
Uses the exact same LengthBucketBatchSampler + LibriTTS-R .original.txt data as Exp-6d.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

from mot_speech.bin.train_continuous_lm import ContinuousPairDataset, collate_continuous_pairs, estimate_continuous_costs
from mot_speech.dataset.bucket_sampler import LengthBucketBatchSampler
from mot_speech.bin.train_qwen25_continuous import batch_to_qwen25_inputs, probe_checkpoint
from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.llm.gated_full_rank import upgrade_mot_to_gated_fullrank


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, required=True)
    p.add_argument("--train-dataset", type=Path, nargs="+", required=True)
    p.add_argument("--train-latents", type=Path, nargs="+", required=True)
    p.add_argument("--dev-dataset", type=Path, required=True)
    p.add_argument("--dev-latents", type=Path, required=True)
    p.add_argument("--speaker-embeddings", type=Path, required=True)
    p.add_argument("--dev-speaker-embeddings", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--fullrank-layers", type=int, nargs="+", default=[21, 22, 23])

    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--fullrank-lr", type=float, default=1e-4)
    p.add_argument("--lora-lr", type=float, default=3e-4)
    p.add_argument("--backbone-lr", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-batch-tokens", type=int, default=1600)
    p.add_argument("--max-batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    amp_dtype = torch.bfloat16

    print(f"[Stage2a] init={args.init_ckpt} | fullrank_layers={args.fullrank_layers} | dev={torch.cuda.get_device_name(0)}", flush=True)
    model, tokenizer = load_mot_lm_from_ckpt(str(args.init_ckpt), str(args.model_dir), device=device)
    stats = upgrade_mot_to_gated_fullrank(model, fullrank_layers=tuple(args.fullrank_layers))
    print(
        f"[Stage2a] replaced={stats['replaced']} | fullrank={stats['fullrank_params']/1e6:.3f}M | "
        f"lora={stats['lora_params']/1e6:.3f}M | total_gated={stats['total_gated_params']/1e6:.3f}M "
        f"({stats['total_gated_params']/494.03e6*100:.2f}% of W_text)",
        flush=True,
    )
    model.to(device)

    train_parts = [
        ContinuousPairDataset(ds_p, lat_p, speaker_embeddings_path=args.speaker_embeddings)
        for ds_p, lat_p in zip(args.train_dataset, args.train_latents)
    ]
    train_ds = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    dev_ds = ContinuousPairDataset(args.dev_dataset, args.dev_latents, speaker_embeddings_path=args.dev_speaker_embeddings)
    costs = estimate_continuous_costs(train_ds)
    print(f"[data] train_pairs={len(train_ds)} dev_pairs={len(dev_ds)}", flush=True)

    # Parameter groups: fullrank copy, L0-L20 LoRA, W_speech backbone, flow/stop/norm heads
    fr_params, lr_params, bb_params, hd_params = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "speech_weight" in n:
            fr_params.append(p)
        elif "lora_" in n:
            lr_params.append(p)
        elif n.startswith("speech_decoder."):
            bb_params.append(p)
        else:
            hd_params.append(p)
    assert len(fr_params) > 0 and len(lr_params) > 0 and len(bb_params) > 0
    optimizer = torch.optim.AdamW([
        {"params": fr_params, "lr": args.fullrank_lr, "base_lr": args.fullrank_lr, "name": "fullrank"},
        {"params": lr_params, "lr": args.lora_lr, "base_lr": args.lora_lr, "name": "lora"},
        {"params": bb_params, "lr": args.backbone_lr, "base_lr": args.backbone_lr, "name": "backbone"},
        {"params": hd_params, "lr": args.head_lr, "base_lr": args.head_lr, "name": "head"},
    ], weight_decay=args.weight_decay, betas=(0.9, 0.95))

    # Estimate steps per epoch
    est_sampler = LengthBucketBatchSampler(costs, max_tokens=args.max_batch_tokens, max_batch_size=args.max_batch_size, seed=args.seed, epoch=0)
    steps_per_ep = math.ceil(len(est_sampler) / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_ep
    print(f"[sched] epochs={args.epochs} steps/ep~{steps_per_ep} total_steps={total_steps}", flush=True)

    def set_lr(cur_step: int) -> None:
        if cur_step < args.warmup_steps:
            scale = float(cur_step + 1) / float(max(1, args.warmup_steps))
        else:
            prog = min(1.0, float(cur_step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps)))
            scale = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * scale

    def save_ckpt(path: Path, step: int, epoch: int, dev_mse: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save trainable params + full state (skip frozen text_decoder.base? Keep full for seamless load!)
        torch.save({
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": model.config_dict(),
            "fullrank_layers": list(model.fullrank_layers),
            "step": step,
            "epoch": epoch,
            "best_dev_mse": dev_mse,
        }, path)
        print(f"[save] step={step} ep={epoch} -> {path}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev_m0 = probe_checkpoint(model, dev_ds, tokenizer, device, "dev200", amp_dtype=amp_dtype, step=0)
    best_dev_mse = dev_m0["flow_mse"]

    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = accum_count = accum_frames = 0
    log_stats = {"loss": 0.0, "flow_mse": 0.0, "n": 0}
    t_win = time.perf_counter()
    done = False

    for epoch in range(args.epochs):
        if done:
            break
        sampler = LengthBucketBatchSampler(costs, max_tokens=args.max_batch_tokens, max_batch_size=args.max_batch_size, seed=args.seed, epoch=epoch)
        loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_continuous_pairs)
        for b_idx, batch in enumerate(loader):
            m_args, m_kwargs = batch_to_qwen25_inputs(batch, tokenizer, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(*m_args, **m_kwargs)
            n_fr = max(1, int(out["target_frames"]))
            (out["loss"] * float(n_fr)).backward()
            accum_count += 1
            accum_frames += n_fr
            log_stats["loss"] += out["loss"].item()
            log_stats["flow_mse"] += out["flow_mse"].item()
            log_stats["n"] += 1

            if accum_count >= args.grad_accum or (b_idx + 1 == len(loader)):
                inv = 1.0 / float(max(1, accum_frames))
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(inv)
                set_lr(step)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                accum_count = accum_frames = 0

                if step == 1 or step % args.log_every == 0 or step == total_steps:
                    div = 1.0 if step == 1 else float(args.log_every)
                    dt = (time.perf_counter() - t_win) / div
                    print(
                        f"[ep {epoch+1}/{args.epochs} step {step:05d}/{total_steps}] "
                        f"loss={log_stats['loss']/max(1,log_stats['n']):.4f} "
                        f"flow_mse={log_stats['flow_mse']/max(1,log_stats['n']):.4f} "
                        f"gn={gn:.2f} fr_lr={optimizer.param_groups[0]['lr']:.2e} "
                        f"bb_lr={optimizer.param_groups[2]['lr']:.2e} {dt:.3f}s/st",
                        flush=True,
                    )
                    log_stats = {"loss": 0.0, "flow_mse": 0.0, "n": 0}
                    t_win = time.perf_counter()

                if step % args.eval_every == 0:
                    dm = probe_checkpoint(model, dev_ds, tokenizer, device, "dev200", amp_dtype=amp_dtype, step=step)
                    if dm["flow_mse"] < best_dev_mse:
                        best_dev_mse = dm["flow_mse"]
                    model.train()

                if args.max_steps > 0 and step >= args.max_steps:
                    done = True
                    break

        ep_mse = probe_checkpoint(model, dev_ds, tokenizer, device, "dev200", amp_dtype=amp_dtype, step=step)["flow_mse"]
        save_ckpt(args.out_dir / f"ep{epoch+1}" / "last.pt", step, epoch + 1, ep_mse)
        model.train()

    print(f"[STAGE 2A TRAIN DONE] steps={step}", flush=True)


if __name__ == "__main__":
    main()
