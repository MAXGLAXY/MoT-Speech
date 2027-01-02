"""Step 5.3: Bilingual (1:1 EN+ZH) MoT Continuous-AR LM Training.

Warm-starts from locked English 2.1b (phase2-1b-prompt-xattn-2ep/best.pt),
keeps W_text (494M) 100% frozen (LoRA-OFF diff == 0.0), and trains W_speech,
Gated LoRA r=16, stop_head, and PromptCrossAttnFlowHead with strict 50% EN + 50% ZH
micro-batches per optimizer step.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from mot_speech.bin.train_continuous_lm import (
    ContinuousPairDataset,
    collate_continuous_pairs,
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




class BilingualPairDataset(ContinuousPairDataset):
    """ContinuousPairDataset supporting latent caches without mean/std keys."""

    def __init__(
        self,
        manifest_path: str | Path,
        latents_path: str | Path,
        *,
        speaker_embeddings_path: str | Path | None = None,
        fallback_mean: torch.Tensor | None = None,
        fallback_std: torch.Tensor | None = None,
    ):
        Dataset.__init__(self)
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.utterances: dict[str, dict] = manifest["utterances"]
        self.pairs: list[dict] = manifest["pairs"]

        lat_pkg = torch.load(latents_path, map_location="cpu", weights_only=True)
        self.latents: dict[str, torch.Tensor] = lat_pkg["latents"]
        if "mean" in lat_pkg and "std" in lat_pkg:
            self.lat_mean = lat_pkg["mean"].float()
            self.lat_std = lat_pkg["std"].float()
        elif "lat_mean" in lat_pkg and "lat_std" in lat_pkg:
            self.lat_mean = lat_pkg["lat_mean"].float()
            self.lat_std = lat_pkg["lat_std"].float()
        else:
            assert fallback_mean is not None and fallback_std is not None
            self.lat_mean = fallback_mean.float()
            self.lat_std = fallback_std.float()
        self.total_frames: int = int(lat_pkg.get("total_frames", 0))

        valid_pairs = []
        for pr in self.pairs:
            p_z = self.latents.get(pr["prompt_utt_id"])
            t_z = self.latents.get(pr["target_utt_id"])
            if p_z is not None and t_z is not None and p_z.shape[0] > 0 and t_z.shape[0] > 0:
                valid_pairs.append(pr)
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
            n_miss = sum(
                1 for pr in self.pairs
                if (pr["prompt_utt_id"] not in self._speaker_embeddings
                    and str(self.utterances[pr["prompt_utt_id"]].get("speaker_id", pr["prompt_utt_id"].split("_")[0])) not in self._spk_by_speaker)
            )
            print(f"[dataset:{Path(manifest_path).name}] pairs={len(self.pairs)} spks={len(self._spk_by_speaker)} missing_spk={n_miss}", flush=True)
            if n_miss > 0:
                raise ValueError(f"Missing {n_miss} speaker embeddings in {Path(manifest_path).name}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Bilingual 1:1 EN+ZH MoTContinuousLM")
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

    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--flow-hidden", type=int, default=512)
    p.add_argument("--flow-ffn", type=int, default=1024)
    p.add_argument("--flow-layers", type=int, default=3)
    p.add_argument("--flow-mult", type=int, default=8)
    p.add_argument("--flow-head-type", type=str, default="prompt_xattn")
    p.add_argument("--flow-cos-weight", type=float, default=0.1)
    p.add_argument("--hist-noise-max", type=float, default=0.25)
    p.add_argument("--hist-noise-prob", type=float, default=0.80)
    p.add_argument("--hist-mask-prob", type=float, default=0.25)
    p.add_argument("--stop-loss-weight", type=float, default=0.2)
    p.add_argument("--cfg-text-drop-prob", type=float, default=0.1)

    p.add_argument("--text-lora-layers", type=int, nargs="+", default=list(range(24)))
    p.add_argument("--text-lora-rank", type=int, default=16)
    p.add_argument("--text-lora-alpha", type=float, default=32.0)
    p.add_argument(
        "--text-lora-targets",
        type=str,
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    p.add_argument("--max-steps", type=int, default=25000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--backbone-lr", type=float, default=8e-5)
    p.add_argument("--adapter-lr", type=float, default=3e-4)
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
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def make_infinite_loader(
    ds: Dataset,
    costs: list[int],
    max_tokens: int,
    max_batch_size: int,
    seed: int,
    num_workers: int,
    pin_memory: bool,
):
    epoch = 0
    while True:
        sampler = LengthBucketBatchSampler(
            costs, max_tokens=max_tokens, max_batch_size=max_batch_size, seed=seed, epoch=epoch,
        )
        loader = DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_continuous_pairs,
        )
        for batch in loader:
            yield epoch, batch
        epoch += 1


@torch.no_grad()
def verify_lora_off_exact(model, tokenizer, device, model_dir: Path | None = None) -> tuple[float, float]:
    """Verifies W_text is 100% frozen and bit-exact with base Qwen2.5 weights, and LoRA-OFF matches base forward."""
    was_training = model.training
    model.eval()
    n_trainable_wtext = sum(
        p.numel() for n, p in model.text_decoder.named_parameters()
        if ("lora_" not in n) and p.requires_grad
    )
    if n_trainable_wtext != 0:
        raise RuntimeError(f"W_text has {n_trainable_wtext} trainable params!")
    ids = tokenizer("Hello world! 你好世界！", return_tensors="pt").input_ids.to(device)
    model.set_text_lora_enabled(False)
    out_off = model.text_decoder(input_ids=ids).last_hidden_state.float()
    max_w_diff = 0.0
    max_h_diff = 0.0
    if model_dir is not None:
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=next(model.text_decoder.parameters()).dtype)
        base_sd = base.model.state_dict()
        cur_sd = model.text_decoder.state_dict()
        for k, bv in base_sd.items():
            # Handle LoRA-wrapped linear modules whose base weight lives at *.base.weight
            ck = k if k in cur_sd else k.replace(".weight", ".base.weight").replace(".bias", ".base.bias")
            if ck not in cur_sd:
                raise RuntimeError(f"Missing W_text parameter {k} (tried {ck}) in text_decoder!")
            wd = float((cur_sd[ck].detach().cpu().float() - bv.float()).abs().max().item())
            if wd > max_w_diff:
                max_w_diff = wd
        base.model.to(device).eval()
        base_h = base.model(input_ids=ids).last_hidden_state.float()
        max_h_diff = float((out_off - base_h).abs().max().item())
        del base
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if max_w_diff != 0.0 or max_h_diff != 0.0:
            raise RuntimeError(f"W_text/LoRA-OFF mismatch vs base LLM: weight_diff={max_w_diff:.3e}, hidden_diff={max_h_diff:.3e}")
    model.set_text_lora_enabled(True)
    if was_training:
        model.train()
    return max_w_diff, max_h_diff


def main() -> None:
    args = parse_args()
    if args.grad_accum % 2 != 0:
        raise ValueError(f"--grad-accum must be even for 1:1 EN/ZH balance, got {args.grad_accum}")

    if args.smoke:
        args.max_steps = 10
        args.warmup_steps = 2
        args.log_every = 2
        args.probe_every = 5
        args.probe_samples = 8
        args.save_every = 10
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.dtype == "bf16" and device.type == "cuda") else None
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[data] Loading EN and ZH training datasets...", flush=True)
    en_parts = [
        ContinuousPairDataset(ds_p, lat_p, speaker_embeddings_path=args.en_speaker_embeddings)
        for ds_p, lat_p in zip(args.en_train_dataset, args.en_train_latents)
    ]
    en_ds: Dataset = en_parts[0] if len(en_parts) == 1 else ConcatDataset(en_parts)
    zh_ds = BilingualPairDataset(
        args.zh_train_dataset,
        args.zh_train_latents,
        speaker_embeddings_path=args.zh_speaker_embeddings,
        fallback_mean=en_parts[0].lat_mean,
        fallback_std=en_parts[0].lat_std,
    )
    en_dev = ContinuousPairDataset(
        args.en_dev_dataset, args.en_dev_latents, speaker_embeddings_path=args.en_dev_speaker_embeddings
    )
    zh_dev = ContinuousPairDataset(
        args.zh_dev_dataset, args.zh_dev_latents, speaker_embeddings_path=args.zh_dev_speaker_embeddings
    )
    print(f"[data] EN train={len(en_ds)} | ZH train={len(zh_ds)} | EN dev={len(en_dev)} | ZH dev={len(zh_dev)}", flush=True)

    cfg = MoTContinuousConfig(
        model_dir=str(args.model_dir),
        latent_dim=args.latent_dim,
        flow_hidden=args.flow_hidden,
        flow_ffn=args.flow_ffn,
        flow_layers=args.flow_layers,
        flow_mult=args.flow_mult,
        flow_head_type=args.flow_head_type,
        flow_cos_weight=args.flow_cos_weight,
        freeze_lm=False,
        hist_noise_max=args.hist_noise_max,
        hist_noise_prob=args.hist_noise_prob,
        hist_mask_prob=args.hist_mask_prob,
        stop_loss_weight=args.stop_loss_weight,
        cfg_text_drop_prob=args.cfg_text_drop_prob,
        speaker_emb_dim=192,
        text_lora_layers=tuple(int(x) for x in args.text_lora_layers),
        text_lora_rank=args.text_lora_rank,
        text_lora_alpha=args.text_lora_alpha,
        text_lora_targets=tuple(str(x) for x in args.text_lora_targets),
    )
    model, tokenizer = load_pretrained_mot_continuous_lm(cfg)

    init_pkg = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    raw_sd = dict(init_pkg["model"])
    missing, unexpected = load_lora_into_mot_state(model, raw_sd)
    print(f"[init] Warm-started from {args.init_ckpt} (keep z_mean/z_std) | missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if missing or unexpected:
        raise RuntimeError(f"State mismatch from init_ckpt: missing={missing}, unexpected={unexpected}")

    model.to(device)
    w_diff, h_diff = verify_lora_off_exact(model, tokenizer, device, model_dir=args.model_dir)
    print(f"[guard] W_text trainable=0 | base_weight_diff={w_diff:.3e} | LoRA-OFF_vs_base_diff={h_diff:.3e}", flush=True)

    frozen_params = sum(p.numel() for p in model.text_decoder.parameters() if not p.requires_grad)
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
    print(
        f"[model] frozen_W_text={frozen_params/1e6:.2f}M | W_speech={sum(p.numel() for p in backbone_params)/1e6:.2f}M "
        f"| heads+flow={sum(p.numel() for p in head_params)/1e6:.2f}M | lora={sum(p.numel() for p in adapter_params)/1e6:.3f}M",
        flush=True,
    )

    param_groups = [
        {"name": "backbone", "params": backbone_params, "lr": args.backbone_lr, "base_lr": args.backbone_lr},
        {"name": "head", "params": head_params, "lr": args.lr, "base_lr": args.lr},
        {"name": "adapter", "params": adapter_params, "lr": args.adapter_lr, "base_lr": args.adapter_lr},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    step, total_target_frames, best_mean_mse = 0, 0, float("inf")
    last_ckpt = args.out_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        step = int(ckpt.get("step", 0))
        total_target_frames = int(ckpt.get("target_frames", 0))
        best_mean_mse = float(ckpt.get("best_dev_mse", float("inf")))
        print(f"[resume] Loaded {last_ckpt} at step={step} best_mean_mse={best_mean_mse:.4f}", flush=True)

    en_costs = estimate_continuous_costs(en_ds)
    zh_costs = estimate_continuous_costs(zh_ds)
    # Offset sampler seeds on resume so restarted runs do not replay epoch-0 batch-0
    en_iter = make_infinite_loader(en_ds, en_costs, args.max_batch_tokens, args.max_batch_size, args.seed + step, args.num_workers, device.type == "cuda")
    zh_iter = make_infinite_loader(zh_ds, zh_costs, args.max_batch_tokens, args.max_batch_size, args.seed + 1000 + step, args.num_workers, device.type == "cuda")

    warmup_steps = min(args.warmup_steps, max(1, args.max_steps // 4))

    def set_lr(cur_step: int) -> None:
        if cur_step < warmup_steps:
            scale = float(cur_step + 1) / float(max(1, warmup_steps))
        else:
            prog = min(1.0, float(cur_step - warmup_steps) / float(max(1, args.max_steps - warmup_steps)))
            scale = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * scale

    if step == 0:
        m_en0 = probe_checkpoint(model, en_dev, tokenizer, device, "en_dev200", amp_dtype=amp_dtype, step=0, n_probe_max=args.probe_samples)
        m_zh0 = probe_checkpoint(model, zh_dev, tokenizer, device, "zh_dev200", amp_dtype=amp_dtype, step=0, n_probe_max=args.probe_samples)
        best_mean_mse = 0.5 * (m_en0["flow_mse"] + m_zh0["flow_mse"])
        print(f"[probe step=0] en_mse={m_en0['flow_mse']:.4f} zh_mse={m_zh0['flow_mse']:.4f} mean_mse={best_mean_mse:.4f}", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    log_file = args.out_dir / "train_log.jsonl"
    stats = {"en_loss": 0.0, "en_mse": 0.0, "en_n": 0, "zh_loss": 0.0, "zh_mse": 0.0, "zh_n": 0}
    t_win = time.perf_counter()
    steps_since_log = 0

    while step < args.max_steps:
        accum_frames = 0
        en_ep, zh_ep = 0, 0
        for micro in range(args.grad_accum):
            lang = "en" if (micro % 2 == 0) else "zh"
            ep, batch = next(en_iter if lang == "en" else zh_iter)
            if lang == "en":
                en_ep = ep
            else:
                zh_ep = ep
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
            lr_ad = optimizer.param_groups[2]["lr"]
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"[train] step={step}/{args.max_steps} en_ep={en_ep+1} zh_ep={zh_ep+1} "
                f"EN(loss={en_l:.4f} mse={en_m:.4f}) ZH(loss={zh_l:.4f} mse={zh_m:.4f}) "
                f"gn={gn:.3f} lr_ad={lr_ad:.2e} sec/step={dt/max(1,steps_since_log):.3f} mem={mem_gb:.2f}GB",
                flush=True,
            )
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "step": step, "en_ep": en_ep + 1, "zh_ep": zh_ep + 1,
                    "en_loss": round(en_l, 4), "en_mse": round(en_m, 4),
                    "zh_loss": round(zh_l, 4), "zh_mse": round(zh_m, 4),
                    "gn": round(gn, 3), "lr_ad": lr_ad,
                }) + "\n")
            stats = {"en_loss": 0.0, "en_mse": 0.0, "en_n": 0, "zh_loss": 0.0, "zh_mse": 0.0, "zh_n": 0}
            steps_since_log = 0
            t_win = time.perf_counter()

        if step % args.probe_every == 0 or step == args.max_steps:
            m_en = probe_checkpoint(model, en_dev, tokenizer, device, "en_dev200", amp_dtype=amp_dtype, step=step, n_probe_max=args.probe_samples)
            m_zh = probe_checkpoint(model, zh_dev, tokenizer, device, "zh_dev200", amp_dtype=amp_dtype, step=step, n_probe_max=args.probe_samples)
            mean_mse = 0.5 * (m_en["flow_mse"] + m_zh["flow_mse"])
            print(f"[probe step={step}] en_mse={m_en['flow_mse']:.4f} zh_mse={m_zh['flow_mse']:.4f} mean_mse={mean_mse:.4f}", flush=True)
            if mean_mse < best_mean_mse:
                best_mean_mse = mean_mse
                save_ckpt(
                    args.out_dir / "best.pt", model, None,
                    step=step, epoch=en_ep, batch_in_epoch=0,
                    target_frames=total_target_frames, best_dev_mse=best_mean_mse, best_dev_stop=0.0, save_optimizer=False,
                )

        if step % args.save_every == 0 or step == args.max_steps:
            save_ckpt(
                args.out_dir / "last.pt", model, optimizer,
                step=step, epoch=en_ep, batch_in_epoch=0,
                target_frames=total_target_frames, best_dev_mse=best_mean_mse, best_dev_stop=0.0, save_optimizer=True,
            )
            if step % args.save_every == 0:
                save_ckpt(
                    args.out_dir / f"step{step:06d}.pt", model, None,
                    step=step, epoch=en_ep, batch_in_epoch=0,
                    target_frames=total_target_frames, best_dev_mse=best_mean_mse, best_dev_stop=0.0, save_optimizer=False,
                )

    print(f"[done] Bilingual MoT LM finished at step={step} | best_mean_mse={best_mean_mse:.4f}", flush=True)


if __name__ == "__main__":
    main()
