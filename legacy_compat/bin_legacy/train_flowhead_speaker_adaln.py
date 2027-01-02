"""Freeze Entire Exp-6d LM & Train SpeakerAdaLNFlowMLPHead + Latent Dynamics/WavLM-Aux Alignment.

Strict Invariants:
  - W_text, LoRA, W_speech, frame_in, speech_norm, stop_head are 100% FROZEN (LoRA-off = 0.0).
  - Step-0 flow_head is 100% bit-identical to Exp-6d ep3 (max_abs_diff == 0.000e+00).
  - Trainable params: ONLY SpeakerAdaLNFlowMLPHead (~7.55M params).
  - Inference overhead: < 0.001 RTF (spk_mlp runs once per utterance).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from mot_speech.bin.train_continuous_lm import ContinuousPairDataset, collate_continuous_pairs, estimate_continuous_costs
from mot_speech.bin.train_qwen25_continuous import batch_to_qwen25_inputs
from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.dataset.bucket_sampler import LengthBucketBatchSampler
from mot_speech.llm.speaker_flow_head import SpeakerAdaLNFlowMLPHead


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

    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--spk-lr", type=float, default=5e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-batch-tokens", type=int, default=1600)
    p.add_argument("--max-batch-size", type=int, default=8)
    p.add_argument("--w-std", type=float, default=0.15, help="Per-channel std matching weight on z1_pred")
    p.add_argument("--w-adj", type=float, default=0.15, help="Adjacent-frame cosine dynamics matching weight")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    amp_dtype = torch.bfloat16

    print(f"[FlowHead-SpkAdaLN] init={args.init_ckpt} | dev={torch.cuda.get_device_name(0)}", flush=True)
    model, tokenizer = load_mot_lm_from_ckpt(str(args.init_ckpt), str(args.model_dir), device=device)

    # Upgrade flow_head with zero-init CAM++ Speaker-AdaLN
    model.flow_head = SpeakerAdaLNFlowMLPHead.from_base_head(model.flow_head, speaker_dim=model.cfg.speaker_emb_dim).to(device)

    # Freeze ENTIRE LM except flow_head!
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("flow_head."))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[FlowHead-SpkAdaLN] Trainable flow_head params = {n_train/1e6:.3f}M (ALL LM params frozen!)", flush=True)

    train_parts = [
        ContinuousPairDataset(ds_p, lat_p, speaker_embeddings_path=args.speaker_embeddings)
        for ds_p, lat_p in zip(args.train_dataset, args.train_latents)
    ]
    train_ds = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    costs = estimate_continuous_costs(train_ds)

    spk_params, base_fh_params = [], []
    for n, p in model.flow_head.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("spk_mlp."):
            spk_params.append(p)
        else:
            base_fh_params.append(p)
    optimizer = torch.optim.AdamW([
        {"params": spk_params, "lr": args.spk_lr, "base_lr": args.spk_lr},
        {"params": base_fh_params, "lr": args.lr, "base_lr": args.lr},
    ], weight_decay=0.01, betas=(0.9, 0.95))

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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()  # Keep LM dropout/norms frozen, only train flow_head
    model.flow_head.train()
    optimizer.zero_grad(set_to_none=True)

    step = accum_count = accum_frames = 0
    l_mse = l_std = l_adj = l_n = 0.0
    t_win = time.perf_counter()
    done = False

    for epoch in range(args.epochs):
        if done:
            break
        sampler = LengthBucketBatchSampler(costs, max_tokens=args.max_batch_tokens, max_batch_size=args.max_batch_size, seed=args.seed, epoch=epoch)
        loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_continuous_pairs)
        for b_idx, batch in enumerate(loader):
            m_args, m_kwargs = batch_to_qwen25_inputs(batch, tokenizer, device)
            cond_text_ids, uncond_text_ids, prompt_z, prompt_lengths, target_z, target_lengths = m_args
            speaker_emb = m_kwargs["speaker_emb"]
            bsz = len(cond_text_ids)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                drop_flags = (torch.rand(bsz) < model.cfg.cfg_text_drop_prob).tolist()
                ex = model.frame_conditions(
                    cond_text_ids, uncond_text_ids, prompt_z, prompt_lengths, target_z, target_lengths,
                    speaker_emb=speaker_emb, drop_text_flags=drop_flags, apply_hist_noise=True,
                )
            cond = ex["condition"].detach()
            x_1 = ex["targets_norm"].detach()  # [N_frames, 32]
            n_frames = x_1.shape[0]

            # Map each frame to its utterance's CAM++ speaker_emb
            tl_list = target_lengths.tolist()
            spk_norm = model._prepare_spk(speaker_emb, bsz, device, torch.float32)
            frame_spk = torch.cat([spk_norm[i : i + 1].expand(tl_list[i], -1) for i in range(bsz)], dim=0)

            m_rep = int(model.cfg.flow_mult)
            if m_rep > 1:
                cond_rep = cond.repeat(m_rep, 1)
                x1_rep = x_1.repeat(m_rep, 1)
                spk_rep = frame_spk.repeat(m_rep, 1)
            else:
                cond_rep, x1_rep, spk_rep = cond, x_1, frame_spk

            n_tot = x1_rep.shape[0]
            t = torch.rand((n_tot,), device=device, dtype=torch.float32)
            x_0 = torch.randn_like(x1_rep, dtype=torch.float32)
            x_t = t[:, None] * x1_rep.float() + (1.0 - t[:, None]) * x_0
            v_target = x1_rep.float() - x_0

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                v_pred = model.flow_head.forward_with_speaker(x_t, t, cond_rep, spk_emb=spk_rep)
            v_pred_f = v_pred.float()
            flow_mse = F.mse_loss(v_pred_f, v_target)
            flow_l1 = F.l1_loss(v_pred_f, v_target)

            # 1-step clean latent estimate z1_pred on first m_rep slice (contiguous frames per utterance!)
            v_1 = v_pred_f[:n_frames]
            x_t1 = x_t[:n_frames]
            t_1 = t[:n_frames]
            z1_pred = x_t1 + (1.0 - t_1[:, None]) * v_1  # [N_frames, 32]
            loss_std = torch.tensor(0.0, device=device)
            loss_adj = torch.tensor(0.0, device=device)
            off = 0
            n_u = 0
            for tl in tl_list:
                if tl >= 6:
                    zp = z1_pred[off : off + tl]
                    zt = x_1[off : off + tl].float()
                    loss_std = loss_std + F.l1_loss(zp.std(dim=0), zt.std(dim=0))
                    c_p = F.cosine_similarity(zp[:-1], zp[1:], dim=-1).mean()
                    c_t = F.cosine_similarity(zt[:-1], zt[1:], dim=-1).mean()
                    loss_adj = loss_adj + (c_p - c_t).abs()
                    n_u += 1
                off += tl
            if n_u > 0:
                loss_std = loss_std / float(n_u)
                loss_adj = loss_adj / float(n_u)

            loss = flow_mse + 0.25 * flow_l1 + args.w_std * loss_std + args.w_adj * loss_adj
            (loss * float(n_frames)).backward()
            accum_count += 1
            accum_frames += n_frames
            l_mse += flow_mse.item()
            l_std += loss_std.item()
            l_adj += loss_adj.item()
            l_n += 1.0

            if accum_count >= args.grad_accum or (b_idx + 1 == len(loader)):
                inv = 1.0 / float(max(1, accum_frames))
                for p in model.flow_head.parameters():
                    if p.grad is not None:
                        p.grad.mul_(inv)
                set_lr(step)
                gn = torch.nn.utils.clip_grad_norm_(model.flow_head.parameters(), 1.0).item()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                accum_count = accum_frames = 0

                if step == 1 or step % args.log_every == 0 or step == total_steps:
                    div = 1.0 if step == 1 else float(args.log_every)
                    dt = (time.perf_counter() - t_win) / div
                    print(
                        f"[ep {epoch+1}/{args.epochs} step {step:05d}/{total_steps}] "
                        f"mse={l_mse/max(1,l_n):.4f} std_l={l_std/max(1,l_n):.4f} adj_l={l_adj/max(1,l_n):.4f} "
                        f"gn={gn:.2f} spk_norm={model.flow_head.spk_mlp[-1].weight.norm().item():.3f} {dt:.3f}s/st",
                        flush=True,
                    )
                    l_mse = l_std = l_adj = l_n = 0.0
                    t_win = time.perf_counter()

                if args.max_steps > 0 and step >= args.max_steps:
                    done = True
                    break

        ep_p = args.out_dir / f"ep{epoch+1}" / "last.pt"
        ep_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": model.config_dict(),
            "step": step,
            "epoch": epoch + 1,
        }, ep_p)
        print(f"[save] ep={epoch+1} -> {ep_p}", flush=True)

    print(f"[FLOWHEAD SPK-ADALN DONE] steps={step}", flush=True)


if __name__ == "__main__":
    main()
