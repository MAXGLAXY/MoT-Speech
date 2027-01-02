"""Phase 7 I1: Train Two-Timescale Block-AR MoT LM (6.25 Hz Speech Expert + 12.5 Hz Flow).

Reuses 100% of cached 511h EN + 494.1h ZH 128d latents (zero extra feature extraction) and warm-starts
from locked lm_bilingual_p2_494h_30k/best.pt. Preserves W_text 100% frozen (LoRA-OFF diff == 0.0).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from transformers import AutoTokenizer, Qwen2Config, Qwen2Model

from mot_speech.llm.block_ar_lm import BlockMoTContinuousLM
from mot_speech.llm.mot_continuous_lm import MoTContinuousConfig
from tools.train_bilingual_mot_lm import (
    BilingualPairDataset,
    batch_to_qwen25_inputs,
    make_infinite_loader,
    verify_lora_off_exact,
)
from mot_speech.bin.train_continuous_lm import ContinuousPairDataset, collate_continuous_pairs, estimate_continuous_costs


@torch.no_grad()
def probe_block_dev(
    model: BlockMoTContinuousLM,
    dev_ds: Dataset,
    tokenizer,
    device: torch.device,
    *,
    amp_dtype,
    n_probe_max: int = 64,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    n = min(len(dev_ds), n_probe_max)
    sub = [dev_ds[i] for i in range(n)]
    mse_sum, stop_sum, frames_tot = 0.0, 0.0, 0
    for i in range(0, n, 8):
        batch = collate_continuous_pairs(sub[i : i + 8])
        m_args, m_kwargs = batch_to_qwen25_inputs(batch, tokenizer, device)
        m_kwargs["apply_hist_noise"] = False
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = model(*m_args, **m_kwargs)
        nf = max(1, int(out["target_frames"]))
        mse_sum += float(out["flow_mse"].item()) * nf
        stop_sum += float(out["stop_bce"].item()) * nf
        frames_tot += nf
    if was_training:
        model.train()
    return {
        "flow_mse": mse_sum / max(1, frames_tot),
        "stop_bce": stop_sum / max(1, frames_tot),
    }


def save_block_ckpt(path: Path, model: BlockMoTContinuousLM, optimizer, step: int, best_mse: float, target_frames: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pkg = {
        "step": step,
        "target_frames": target_frames,
        "best_dev_mse": best_mse,
        "block_mode": model.block_mode,
        "config": model.cfg.__dict__,
        "model": model.state_dict(),
    }
    if optimizer is not None:
        pkg["optimizer"] = optimizer.state_dict()
    tmp = path.with_suffix(".pt.tmp")
    torch.save(pkg, tmp)
    tmp.rename(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--en-train-dataset", type=Path, nargs="+", required=True)
    p.add_argument("--en-train-latents", type=Path, nargs="+", required=True)
    p.add_argument("--en-speaker-embeddings", type=Path, required=True)
    p.add_argument("--zh-train-dataset", type=Path, required=True)
    p.add_argument("--zh-train-latents", type=Path, required=True)
    p.add_argument("--zh-speaker-embeddings", type=Path, required=True)
    p.add_argument("--en-dev-dataset", type=Path, required=True)
    p.add_argument("--en-dev-latents", type=Path, required=True)
    p.add_argument("--en-dev-speaker-embeddings", type=Path, required=True)
    p.add_argument("--zh-dev-dataset", type=Path, required=True)
    p.add_argument("--zh-dev-latents", type=Path, required=True)
    p.add_argument("--zh-dev-speaker-embeddings", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--block-mode", type=str, default="micro_ar", choices=["micro_ar", "joint256"])

    p.add_argument("--max-steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--backbone-lr", type=float, default=6e-5)
    p.add_argument("--adapter-lr", type=float, default=1.5e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-batch-tokens", type=int, default=1600)
    p.add_argument("--max-batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--probe-every", type=int, default=1000)
    p.add_argument("--probe-samples", type=int, default=64)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--stop-loss-step", type=int, default=6000)
    p.add_argument("--stop-loss-max-mse", type=float, default=0.65)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-warmup-steps", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.grad_accum % 2 != 0:
        raise ValueError("--grad-accum must be even for 1:1 EN/ZH balance")
    if args.smoke:
        args.max_steps = 8
        args.warmup_steps = 2
        args.log_every = 2
        args.probe_every = 4
        args.probe_samples = 8
        args.save_every = 8
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.dtype == "bf16" and device.type == "cuda") else None
    args.out_dir.mkdir(parents=True, exist_ok=True)

    en_parts = [
        ContinuousPairDataset(ds_p, lat_p, speaker_embeddings_path=args.en_speaker_embeddings)
        for ds_p, lat_p in zip(args.en_train_dataset, args.en_train_latents)
    ]
    en_ds: Dataset = en_parts[0] if len(en_parts) == 1 else ConcatDataset(en_parts)
    zh_ds = BilingualPairDataset(
        args.zh_train_dataset, args.zh_train_latents,
        speaker_embeddings_path=args.zh_speaker_embeddings,
        fallback_mean=en_parts[0].lat_mean, fallback_std=en_parts[0].lat_std,
    )
    en_dev = ContinuousPairDataset(args.en_dev_dataset, args.en_dev_latents, speaker_embeddings_path=args.en_dev_speaker_embeddings)
    zh_dev = ContinuousPairDataset(args.zh_dev_dataset, args.zh_dev_latents, speaker_embeddings_path=args.zh_dev_speaker_embeddings)
    print(f"[I1 {args.block_mode}] EN train={len(en_ds)} | ZH train={len(zh_ds)} | EN dev={len(en_dev)} | ZH dev={len(zh_dev)}", flush=True)

    init_pkg = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    cfg_dict = dict(init_pkg["config"])
    cfg_dict["model_dir"] = str(args.model_dir)
    cfg = MoTContinuousConfig(**cfg_dict)
    q_cfg = Qwen2Config.from_pretrained(str(args.model_dir), local_files_only=True)
    q_cfg._attn_implementation = "sdpa"
    text_qwen = Qwen2Model.from_pretrained(str(args.model_dir), config=q_cfg, torch_dtype=torch.float32)
    speech_qwen = Qwen2Model(q_cfg).to(dtype=torch.float32)
    model = BlockMoTContinuousLM(text_qwen, speech_qwen, cfg, block_mode=args.block_mode)
    model.init_from_125hz_ckpt(str(args.init_ckpt))

    # Freeze legacy 128d input modules (and legacy 128d flow_head in joint256) to avoid unused grads
    for p in list(model.frame_in.parameters()) + list(model.speech_norm.parameters()):
        p.requires_grad_(False)
    if args.block_mode == "joint256":
        for p in model.flow_head.parameters():
            p.requires_grad_(False)

    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    wd, hd = verify_lora_off_exact(model, tokenizer, device, model_dir=args.model_dir)
    print(f"[guard] W_text base_diff={wd:.3e} | LoRA-OFF hidden_diff={hd:.3e}", flush=True)

    backbone_params, head_params, adapter_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name or "kv_adapters" in name or "text_embed_lora" in name:
            adapter_params.append(p)
        elif name.startswith("speech_decoder."):
            backbone_params.append(p)
        else:
            head_params.append(p)
    print(f"[params] W_speech={sum(p.numel() for p in backbone_params)/1e6:.2f}M | heads={sum(p.numel() for p in head_params)/1e6:.2f}M | lora={sum(p.numel() for p in adapter_params)/1e6:.3f}M", flush=True)

    optimizer = torch.optim.AdamW([
        {"name": "backbone", "params": backbone_params, "lr": args.backbone_lr, "base_lr": args.backbone_lr},
        {"name": "head", "params": head_params, "lr": args.lr, "base_lr": args.lr},
        {"name": "adapter", "params": adapter_params, "lr": args.adapter_lr, "base_lr": args.adapter_lr},
    ], weight_decay=args.weight_decay, betas=(0.9, 0.95))

    step, resume_step, total_target_frames, best_mean_mse = 0, 0, 0, float("inf")
    last_ckpt = args.out_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        step = int(ck.get("step", 0))
        resume_step = step
        total_target_frames = int(ck.get("target_frames", 0))
        best_mean_mse = float(ck.get("best_dev_mse", float("inf")))
        print(f"[resume] step={step}, best_mean_mse={best_mean_mse:.4f}", flush=True)

    en_costs = estimate_continuous_costs(en_ds)
    zh_costs = estimate_continuous_costs(zh_ds)
    en_iter = make_infinite_loader(en_ds, en_costs, args.max_batch_tokens, args.max_batch_size, args.seed + step, args.num_workers, device.type == "cuda")
    zh_iter = make_infinite_loader(zh_ds, zh_costs, args.max_batch_tokens, args.max_batch_size, args.seed + 1000 + step, args.num_workers, device.type == "cuda")

    warmup_steps = min(args.warmup_steps, max(1, args.max_steps // 4))
    def set_lr(cur_step: int) -> None:
        if cur_step < warmup_steps:
            scale = float(cur_step + 1) / float(max(1, warmup_steps))
        else:
            prog = min(1.0, float(cur_step - warmup_steps) / float(max(1, args.max_steps - warmup_steps)))
            scale = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
            if resume_step > 0 and args.resume_warmup_steps > 0 and (cur_step - resume_step) < args.resume_warmup_steps:
                rw_prog = float(cur_step - resume_step + 1) / float(args.resume_warmup_steps)
                scale = args.min_lr_ratio + (scale - args.min_lr_ratio) * rw_prog
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * scale

    if step == 0:
        m_en0 = probe_block_dev(model, en_dev, tokenizer, device, amp_dtype=amp_dtype, n_probe_max=args.probe_samples)
        m_zh0 = probe_block_dev(model, zh_dev, tokenizer, device, amp_dtype=amp_dtype, n_probe_max=args.probe_samples)
        best_mean_mse = 0.5 * (m_en0["flow_mse"] + m_zh0["flow_mse"])
        print(f"[probe step=0] en_mse={m_en0['flow_mse']:.4f} zh_mse={m_zh0['flow_mse']:.4f} mean={best_mean_mse:.4f}", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    log_file = args.out_dir / "train_log.jsonl"
    stats = {"en_loss": 0.0, "en_mse": 0.0, "en_n": 0, "zh_loss": 0.0, "zh_mse": 0.0, "zh_n": 0}
    t_win = time.perf_counter()
    steps_since_log = 0

    while step < args.max_steps:
        accum_frames = 0
        en_ep = zh_ep = 0
        for micro in range(args.grad_accum):
            lang = "en" if (micro % 2 == 0) else "zh"
            ep, batch = next(en_iter if lang == "en" else zh_iter)
            if lang == "en": en_ep = ep
            else: zh_ep = ep
            m_args, m_kwargs = batch_to_qwen25_inputs(batch, tokenizer, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model(*m_args, **m_kwargs)
                loss_total = out["loss"]
            n_fr = max(1, int(out["target_frames"]))
            (loss_total * float(n_fr)).backward()
            accum_frames += n_fr
            stats[f"{lang}_loss"] += float(loss_total.item())
            stats[f"{lang}_mse"] += float(out["flow_mse"].item())
            stats[f"{lang}_n"] += 1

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

        if step % args.log_every == 0 or step == 1 or step == args.max_steps:
            dt = max(1e-6, time.perf_counter() - t_win)
            en_l = stats["en_loss"] / max(1, stats["en_n"])
            en_m = stats["en_mse"] / max(1, stats["en_n"])
            zh_l = stats["zh_loss"] / max(1, stats["zh_n"])
            zh_m = stats["zh_mse"] / max(1, stats["zh_n"])
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            print(f"[train] step={step}/{args.max_steps} ep=({en_ep+1},{zh_ep+1}) EN({en_l:.4f}/{en_m:.4f}) ZH({zh_l:.4f}/{zh_m:.4f}) gn={gn:.3f} s/step={dt/max(1,steps_since_log):.3f} mem={mem_gb:.2f}GB", flush=True)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "en_loss": round(en_l,4), "en_mse": round(en_m,4), "zh_loss": round(zh_l,4), "zh_mse": round(zh_m,4)}) + "\n")
            stats = {"en_loss": 0.0, "en_mse": 0.0, "en_n": 0, "zh_loss": 0.0, "zh_mse": 0.0, "zh_n": 0}
            steps_since_log = 0
            t_win = time.perf_counter()

        if step % args.probe_every == 0 or step == args.max_steps:
            m_en = probe_block_dev(model, en_dev, tokenizer, device, amp_dtype=amp_dtype, n_probe_max=args.probe_samples)
            m_zh = probe_block_dev(model, zh_dev, tokenizer, device, amp_dtype=amp_dtype, n_probe_max=args.probe_samples)
            mean_mse = 0.5 * (m_en["flow_mse"] + m_zh["flow_mse"])
            print(f"[probe step={step}] en_mse={m_en['flow_mse']:.4f} zh_mse={m_zh['flow_mse']:.4f} mean={mean_mse:.4f}", flush=True)
            if mean_mse < best_mean_mse:
                best_mean_mse = mean_mse
                save_block_ckpt(args.out_dir / "best.pt", model, None, step, best_mean_mse, total_target_frames)
            if (not args.smoke) and args.stop_loss_step > 0 and step >= args.stop_loss_step and best_mean_mse > args.stop_loss_max_mse:
                print(f"[STOP-LOSS TRIGGERED] step={step} best_mean_mse={best_mean_mse:.4f} > {args.stop_loss_max_mse:.4f}; aborting early!", flush=True)
                break

        if step % args.save_every == 0 or step == args.max_steps:
            save_block_ckpt(args.out_dir / "last.pt", model, optimizer, step, best_mean_mse, total_target_frames)

    print(f"[done I1 {args.block_mode}] step={step} best_mean_mse={best_mean_mse:.4f}", flush=True)


if __name__ == "__main__":
    main()
