"""Train Phase 0b / Exp-5 / Exp-6 MoTContinuousLM (Frozen W_text + Trainable W_speech + optional Adapters/LoRA)."""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from mot_speech.bin.train_continuous_lm import (
    ContinuousPairDataset,
    collate_continuous_pairs,
    combine_latent_stats,
    estimate_continuous_costs,
    save_ckpt,
)
from mot_speech.bin.train_qwen25_continuous import batch_to_qwen25_inputs, probe_checkpoint
from mot_speech.dataset.bucket_sampler import LengthBucketBatchSampler
from mot_speech.llm.mot_continuous_lm import (
    MoTContinuousConfig,
    load_lora_into_mot_state,
    load_pretrained_mot_continuous_lm,
)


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
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--init-skip-mismatch", action="store_true")
    p.add_argument("--resume", action="store_true")

    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--flow-hidden", type=int, default=512)
    p.add_argument("--flow-ffn", type=int, default=1024)
    p.add_argument("--flow-layers", type=int, default=3)
    p.add_argument("--flow-mult", type=int, default=4)
    p.add_argument("--flow-head-type", choices=("adaln", "prompt_xattn"), default="adaln")
    p.add_argument("--flow-cos-weight", type=float, default=0.0)
    p.add_argument("--tla-target-dim", type=int, default=0)
    p.add_argument("--tla-loss-weight", type=float, default=0.0)
    p.add_argument("--freeze-lm", action="store_true")
    p.add_argument("--unfreeze-stop-head", action="store_true", help="Keep stop_head trainable when --freeze-lm is set")
    p.add_argument("--hist-noise-max", type=float, default=0.25)
    p.add_argument("--hist-noise-prob", type=float, default=0.80)
    p.add_argument("--hist-mask-prob", type=float, default=0.0)
    p.add_argument("--stop-loss-weight", type=float, default=0.2)
    p.add_argument("--cfg-text-drop-prob", type=float, default=0.1)
    p.add_argument("--kv-adapter-layers", type=int, nargs="*", default=[])
    p.add_argument("--kv-adapter-hidden", type=int, default=128)
    p.add_argument("--text-lora-layers", type=int, nargs="*", default=[])
    p.add_argument("--text-lora-rank", type=int, default=16)
    p.add_argument("--text-lora-alpha", type=float, default=32.0)
    p.add_argument("--text-lora-targets", type=str, nargs="+", default=["q_proj", "k_proj", "v_proj"])
    p.add_argument("--text-embed-lora-rank", type=int, default=0)
    p.add_argument("--text-embed-lora-alpha", type=float, default=32.0)
    p.add_argument("--teacher-ckpt", type=Path, default=None, help="Full-FT Qwen25ContinuousLM teacher ckpt for attn KL")
    p.add_argument("--teacher-latents", type=Path, nargs="*", default=[], help="32d latents .pt files matching teacher")
    p.add_argument("--attn-distill-layers", type=int, nargs="+", default=[13, 21, 22, 23])
    p.add_argument("--attn-distill-weight", type=float, default=0.0)
    p.add_argument("--save-step0", action="store_true", help="Save step000000.pt before training for step-0 WER verification")

    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-train-pairs", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone-lr", type=float, default=8e-5)
    p.add_argument("--adapter-lr", type=float, default=1e-3)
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
    p.add_argument("--probe-samples", type=int, default=200)
    p.add_argument("--min-best-step", type=int, default=-1, help="Min step before updating best_stop.pt (-1 = 1 epoch)")
    p.add_argument("--keep-init-latent-stats", action="store_true", help="Keep z_mean/z_std from init-ckpt instead of recomputed train stats")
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
    print(f"[stats] latent_dim={z_mean.numel()} z_mean=[{z_mean.min():.3f}, {z_mean.median():.3f}, {z_mean.max():.3f}] z_std=[{z_std.min():.3f}, {z_std.median():.3f}, {z_std.max():.3f}]", flush=True)
    train_full: Dataset = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    train_ds: Dataset = Subset(train_full, list(range(min(args.max_train_pairs, len(train_full))))) if args.max_train_pairs > 0 else train_full

    if args.speaker_embeddings is not None and args.dev_speaker_embeddings is None:
        raise ValueError("--speaker-embeddings is set (speaker_emb_dim=192) but --dev-speaker-embeddings is None; provide dev speaker embeddings to avoid zero-embedding dev probes.")
    dev_ds = ContinuousPairDataset(args.dev_dataset, args.dev_latents, speaker_embeddings_path=args.dev_speaker_embeddings)
    print(f"[data] Loaded {len(train_ds)} train pairs, {len(dev_ds)} dev pairs in {time.perf_counter() - t_d0:.2f}s", flush=True)

    cfg = MoTContinuousConfig(
        model_dir=str(args.model_dir),
        latent_dim=args.latent_dim,
        flow_hidden=args.flow_hidden,
        flow_ffn=args.flow_ffn,
        flow_layers=args.flow_layers,
        flow_mult=args.flow_mult,
        flow_head_type=args.flow_head_type,
        flow_cos_weight=args.flow_cos_weight,
        tla_target_dim=args.tla_target_dim,
        tla_loss_weight=args.tla_loss_weight,
        freeze_lm=args.freeze_lm,
        hist_noise_max=args.hist_noise_max,
        hist_noise_prob=args.hist_noise_prob,
        hist_mask_prob=args.hist_mask_prob,
        stop_loss_weight=args.stop_loss_weight,
        cfg_text_drop_prob=args.cfg_text_drop_prob,
        speaker_emb_dim=192 if args.speaker_embeddings is not None else 0,
        kv_adapter_layers=tuple(int(x) for x in args.kv_adapter_layers),
        kv_adapter_hidden=args.kv_adapter_hidden,
        text_lora_layers=tuple(int(x) for x in args.text_lora_layers),
        text_lora_rank=args.text_lora_rank,
        text_lora_alpha=args.text_lora_alpha,
        text_lora_targets=tuple(str(x) for x in args.text_lora_targets),
        text_embed_lora_rank=args.text_embed_lora_rank,
        text_embed_lora_alpha=args.text_embed_lora_alpha,
    )
    model, tokenizer = load_pretrained_mot_continuous_lm(cfg)
    model.set_latent_stats(z_mean, z_std)

    will_resume = bool(args.resume and (args.out_dir / "last.pt").exists())
    if args.init_ckpt is not None and args.init_ckpt.exists() and not will_resume:
        init_pkg = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        raw_sd = dict(init_pkg["model"])
        if not args.keep_init_latent_stats:
            raw_sd.pop("z_mean", None)
            raw_sd.pop("z_std", None)
        if args.init_skip_mismatch:
            target_set = set(model.cfg.text_lora_targets)
            layer_set = set(int(x) for x in model.cfg.text_lora_layers)
            has_emb_lora = int(getattr(model.cfg, "text_embed_lora_rank", 0)) > 0
            msd = model.state_dict()
            filtered, skipped = {}, []
            for k, v in raw_sd.items():
                mapped = k
                if has_emb_lora and k == "text_decoder.embed_tokens.weight":
                    mapped = "text_decoder.embed_tokens.base.weight"
                elif k.startswith("text_decoder.layers."):
                    parts = k.split(".")
                    if len(parts) == 6 and parts[3] in ("self_attn", "mlp") and parts[5] in ("weight", "bias"):
                        if int(parts[2]) in layer_set and parts[4] in target_set:
                            mapped = ".".join(parts[:5] + ["base", parts[5]])
                if mapped in msd and msd[mapped].shape == v.shape:
                    filtered[mapped] = v
                else:
                    skipped.append(k)
            missing, unexpected = model.load_state_dict(filtered, strict=False)
            print(f"[init] Partial warm-start from {args.init_ckpt} | loaded={len(filtered)} skipped_mismatch={len(skipped)} missing={len(missing)} keep_stats={args.keep_init_latent_stats}", flush=True)
        else:
            missing, unexpected = load_lora_into_mot_state(model, raw_sd)
            print(f"[init] Warm-started from {args.init_ckpt} | missing={len(missing)} unexpected={len(unexpected)} keep_stats={args.keep_init_latent_stats}", flush=True)
            if unexpected:
                raise RuntimeError(f"Unexpected keys in init-ckpt: {unexpected}")

    if args.freeze_lm:
        keep_prefixes = ("flow_head.", "stop_head.") if args.unfreeze_stop_head else ("flow_head.",)
        for name, param in model.named_parameters():
            if not name.startswith(keep_prefixes):
                param.requires_grad_(False)
        model.speech_decoder.eval()
        print(f"[freeze_lm] Frozen LM; training ONLY {keep_prefixes}.", flush=True)

    model.to(device)

    frozen_params = sum(p.numel() for p in model.text_decoder.parameters() if not p.requires_grad)
    backbone_params, head_params, adapter_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("speech_decoder."):
            backbone_params.append(p)
        elif name.startswith("kv_adapters.") or "lora_" in name:
            adapter_params.append(p)
        else:
            head_params.append(p)
    n_bb = sum(p.numel() for p in backbone_params)
    n_hd = sum(p.numel() for p in head_params)
    n_ad = sum(p.numel() for p in adapter_params)
    print(
        f"[model] MoTContinuousLM ready: frozen_W_text={frozen_params/1e6:.2f}M, "
        f"trainable_W_speech={n_bb/1e6:.2f}M (lr={args.backbone_lr}), "
        f"heads+flow={n_hd/1e6:.2f}M (lr={args.lr}), "
        f"adapters/lora={n_ad/1e6:.3f}M (lr={args.adapter_lr}) "
        f"text_lora_layers={cfg.text_lora_layers} r={cfg.text_lora_rank} targets={cfg.text_lora_targets}",
        flush=True,
    )

    param_groups = []
    if backbone_params:
        param_groups.append({"name": "backbone", "params": backbone_params, "lr": args.backbone_lr, "base_lr": args.backbone_lr})
    if head_params:
        param_groups.append({"name": "head", "params": head_params, "lr": args.lr, "base_lr": args.lr})
    if adapter_params:
        param_groups.append({"name": "adapter", "params": adapter_params, "lr": args.adapter_lr, "base_lr": args.adapter_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    costs = estimate_continuous_costs(train_ds)
    epoch_step_counts = [
        max(1, math.ceil(len(LengthBucketBatchSampler(
            costs, max_tokens=args.max_batch_tokens, max_batch_size=args.max_batch_size, seed=args.seed, epoch=ep,
        )) / max(1, args.grad_accum)))
        for ep in range(args.epochs)
    ]
    steps_per_epoch = epoch_step_counts[0] if epoch_step_counts else 1
    total_steps = args.max_steps if args.max_steps > 0 else sum(epoch_step_counts)
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 4))
    min_best_step = (steps_per_epoch if total_steps >= steps_per_epoch else 1) if args.min_best_step < 0 else args.min_best_step
    print(f"[sched] grad_accum={args.grad_accum} steps/epoch={epoch_step_counts} total_steps={total_steps} warmup={warmup_steps} min_best_step={min_best_step}", flush=True)

    step, start_epoch, resume_batch, total_target_frames, best_dev_mse, best_dev_stop = 0, 0, 0, 0, float("inf"), float("inf")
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
        best_dev_stop = float(ckpt.get("best_dev_stop", float("inf")))
        print(f"[resume] Loaded {last_ckpt} at step={step} epoch={start_epoch} batch={resume_batch} best_mse={best_dev_mse:.4f} best_stop={best_dev_stop:.4f}", flush=True)

    def set_lr(cur_step: int) -> None:
        if cur_step < warmup_steps:
            scale = float(cur_step + 1) / float(max(1, warmup_steps))
        else:
            prog = min(1.0, float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
            scale = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * scale

    if step == 0:
        dev_m0 = probe_checkpoint(model, dev_ds, tokenizer, device, "dev200", amp_dtype=amp_dtype, step=0, n_probe_max=args.probe_samples)
        best_dev_mse = dev_m0["flow_mse"]
        best_dev_stop = float("inf")
        if args.save_step0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model": model.state_dict(),
                "config": model.config_dict(),
                "step": 0,
                "epoch": 0,
                "best_dev_mse": best_dev_mse,
            }, args.out_dir / "step000000.pt")
            print(f"[save] Saved step0 checkpoint -> {args.out_dir / 'step000000.pt'}", flush=True)

    use_attn_distill = args.teacher_ckpt is not None and args.attn_distill_weight > 0
    teacher = None
    teacher_lats: dict[str, torch.Tensor] = {}
    if use_attn_distill:
        from mot_speech.cli.qwen25_continuous_tts import load_qwen25_lm_from_ckpt
        teacher, _ = load_qwen25_lm_from_ckpt(str(args.teacher_ckpt), str(args.model_dir), device=str(device), dtype_str="bf16" if amp_dtype == torch.bfloat16 else "fp32")
        teacher.requires_grad_(False)
        teacher.eval()
        if hasattr(teacher.decoder, "set_attn_implementation"):
            teacher.decoder.set_attn_implementation("eager")
        if hasattr(model.speech_decoder, "set_attn_implementation"):
            model.speech_decoder.set_attn_implementation("eager")
        for lp in args.teacher_latents:
            pkg = torch.load(lp, map_location="cpu", weights_only=True)
            teacher_lats.update(pkg["latents"])
        print(f"[distill] Teacher={args.teacher_ckpt.name} | teacher_latents={len(teacher_lats)} | layers={args.attn_distill_layers} | w={args.attn_distill_weight}", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_count, accum_frames, steps_since_log = 0, 0, 0
    log_stats = {"loss": 0.0, "flow_mse": 0.0, "flow_l1": 0.0, "stop_bce": 0.0, "attn_kl": 0.0, "tla_loss": 0.0, "n": 0}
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
                out = model(*m_args, return_attentions=use_attn_distill, **m_kwargs)
                loss_total = out["loss"]
                kl_val = 0.0
                if use_attn_distill:
                    cond_ids_b, uncond_ids_b, _, _, _, t_lens_b = m_args
                    drop_flags = out.get("drop_text_flags") or [False] * len(cond_ids_b)
                    p_uids = batch["prompt_utt_id"]
                    t_uids = batch["target_utt_id"]
                    elig = [
                        i for i in range(len(cond_ids_b))
                        if (not drop_flags[i])
                        and (p_uids[i] in teacher_lats)
                        and (t_uids[i] in teacher_lats)
                        and (int(cond_ids_b[i].numel()) > int(uncond_ids_b[i].numel()))
                    ]
                    if elig:
                        spk_b = m_kwargs.get("speaker_emb")
                        t_seqs, t_meta = [], []
                        with torch.no_grad():
                            spk_t = teacher._prepare_spk(spk_b, len(cond_ids_b), device, teacher.start_speech.dtype) if spk_b is not None else None
                            for i in elig:
                                pz32 = teacher_lats[p_uids[i]].to(device=device, dtype=torch.float32)
                                tz32 = teacher_lats[t_uids[i]].to(device=device, dtype=torch.float32)
                                spk_i = spk_t[i] if spk_t is not None else None
                                pref_t = teacher.make_prefix(cond_ids_b[i], teacher.norm_z(pz32), speaker_emb=spk_i)
                                tin_t = teacher.embed_latents(teacher.norm_z(tz32)).to(dtype=pref_t.dtype)
                                t_seqs.append(torch.cat((pref_t, tin_t), dim=0))
                                t_meta.append((i, int(uncond_ids_b[i].numel()), int(cond_ids_b[i].numel()), len(pref_t), int(tz32.shape[0])))
                            t_pad = pad_sequence(t_seqs, batch_first=True)
                            t_lens_seq = torch.tensor([len(s) for s in t_seqs], device=device, dtype=torch.long)
                            t_mask = (torch.arange(t_pad.shape[1], device=device)[None, :] < t_lens_seq[:, None]).long()
                            t_attns = teacher.decoder(inputs_embeds=t_pad, attention_mask=t_mask, output_attentions=True, use_cache=False).attentions
                            t_targets = {}
                            for l_idx in args.attn_distill_layers:
                                t_layer = t_attns[l_idx]
                                t_targets[l_idx] = {}
                                for j, (bi, lu, lc, plen_t, t_fr) in enumerate(t_meta):
                                    l_tgt = lc - lu
                                    t_fr_eff = min(t_fr, int(t_lens_b[bi].item()))
                                    if t_fr_eff <= 0 or l_tgt <= 0:
                                        continue
                                    a_t = t_layer[j, :, plen_t - 1:plen_t - 1 + t_fr_eff, lu:lc].float()
                                    t_targets[l_idx][j] = a_t / (a_t.sum(dim=-1, keepdim=True) + 1e-8)
                            del t_attns, t_pad, t_mask

                        s_attns = out["attentions"]
                        max_t = out["max_t"]
                        sp_pre_lens = out["sp_prefix_lens"]
                        kl_sum, kl_cnt = loss_total.new_zeros(()), 0
                        for l_idx in args.attn_distill_layers:
                            s_layer = s_attns[l_idx]
                            for j, (bi, lu, lc, plen_t, t_fr) in enumerate(t_meta):
                                p_t = t_targets[l_idx].get(j)
                                if p_t is None:
                                    continue
                                l_tgt = lc - lu
                                t_fr_eff = p_t.shape[1]
                                sp_l = sp_pre_lens[bi]
                                a_s = s_layer[bi, :, sp_l - 1:sp_l - 1 + t_fr_eff, max_t - l_tgt:max_t].float()
                                p_s = a_s / (a_s.sum(dim=-1, keepdim=True) + 1e-8)
                                kl = (p_t * ((p_t + 1e-8).log() - (p_s + 1e-8).log())).sum(dim=-1).mean()
                                kl_sum = kl_sum + kl
                                kl_cnt += 1
                        if kl_cnt > 0:
                            kl_loss = kl_sum / float(kl_cnt)
                            loss_total = loss_total + args.attn_distill_weight * kl_loss
                            kl_val = float(kl_loss.detach().item())

            n_fr = max(1, int(out["target_frames"]))
            (loss_total * float(n_fr)).backward()
            accum_count += 1
            accum_frames += n_fr
            log_stats["loss"] += loss_total.item()
            log_stats["flow_mse"] += out["flow_mse"].item()
            log_stats["flow_l1"] += out["flow_l1"].item()
            log_stats["stop_bce"] += out["stop_bce"].item()
            log_stats["attn_kl"] += kl_val
            log_stats["tla_loss"] += float(out["tla_loss"].item()) if "tla_loss" in out else 0.0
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
                    l_kl = log_stats["attn_kl"] / n_s
                    l_tla = log_stats["tla_loss"] / n_s
                    lr_by_name = {g.get("name", str(i)): g["lr"] for i, g in enumerate(optimizer.param_groups)}
                    lr_bb = lr_by_name.get("backbone", 0.0)
                    lr_hd = lr_by_name.get("head", 0.0)
                    lr_ad = lr_by_name.get("adapter", 0.0)
                    sec_st = dt / max(1, steps_since_log)
                    print(
                        f"[train] ep={epoch+1}/{args.epochs} step={step}/{total_steps} "
                        f"loss={l_tot:.4f} flow_mse={l_mse:.4f} flow_l1={l_l1:.4f} stop={l_stp:.4f} attn_kl={l_kl:.4f} tla={l_tla:.4f} "
                        f"gn={gn:.3f} lr_bb={lr_bb:.2e} lr_hd={lr_hd:.2e} lr_ad={lr_ad:.2e} sec/step={sec_st:.3f} mem={mem_gb:.2f}GB",
                        flush=True,
                    )
                    log_stats = {"loss": 0.0, "flow_mse": 0.0, "flow_l1": 0.0, "stop_bce": 0.0, "attn_kl": 0.0, "tla_loss": 0.0, "n": 0}
                    steps_since_log = 0
                    t_win = time.perf_counter()

                if step % args.probe_every == 0 or step == total_steps:
                    dev_m = probe_checkpoint(model, dev_ds, tokenizer, device, "dev200", amp_dtype=amp_dtype, step=step, n_probe_max=args.probe_samples)
                    if dev_m["flow_mse"] < best_dev_mse:
                        best_dev_mse = dev_m["flow_mse"]
                        save_ckpt(
                            args.out_dir / "best.pt", model, None,
                            step=step, epoch=epoch, batch_in_epoch=b_idx + 1,
                            target_frames=total_target_frames, best_dev_mse=best_dev_mse, best_dev_stop=best_dev_stop, save_optimizer=False,
                        )
                    if step >= min_best_step and dev_m["stop_bce"] < best_dev_stop:
                        best_dev_stop = dev_m["stop_bce"]
                        save_ckpt(
                            args.out_dir / "best_stop.pt", model, None,
                            step=step, epoch=epoch, batch_in_epoch=b_idx + 1,
                            target_frames=total_target_frames, best_dev_mse=best_dev_mse, best_dev_stop=best_dev_stop, save_optimizer=False,
                        )

                if step % args.save_every == 0 or step == total_steps:
                    save_ckpt(
                        args.out_dir / "last.pt", model, optimizer,
                        step=step, epoch=epoch, batch_in_epoch=b_idx + 1,
                        target_frames=total_target_frames, best_dev_mse=best_dev_mse, best_dev_stop=best_dev_stop, save_optimizer=True,
                    )
                    if step % args.save_every == 0:
                        save_ckpt(
                            args.out_dir / f"step{step:06d}.pt", model, None,
                            step=step, epoch=epoch, batch_in_epoch=b_idx + 1,
                            target_frames=total_target_frames, best_dev_mse=best_dev_mse, best_dev_stop=best_dev_stop, save_optimizer=False,
                        )

                if args.max_steps > 0 and step >= args.max_steps:
                    done_flag = True
                    break

        resume_batch = 0
        if not done_flag and (steps_per_epoch >= 100 or epoch + 1 == args.epochs):
            save_ckpt(
                args.out_dir / "last.pt", model, optimizer,
                step=step, epoch=epoch + 1, batch_in_epoch=0,
                target_frames=total_target_frames, best_dev_mse=best_dev_mse, best_dev_stop=best_dev_stop, save_optimizer=True,
            )

    print(f"[done] Training finished at step={step}, total_target_frames={total_target_frames}, best_dev_mse={best_dev_mse:.4f}", flush=True)


if __name__ == "__main__":
    main()
