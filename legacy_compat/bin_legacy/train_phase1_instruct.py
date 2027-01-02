"""Phase 1 Trainer: Per-Segment Modality-Gated LoRA Deworded Implicit Instruct TTS.

Warm-starts from Exp-6d ep3 (L0-L23 q/k/v/o + gate/up/down, r=16, 8.798M).
Sequence layout (strictly matched between train and infer):
  [OFF: ChatML system + deworded situation (lora_mask = 0.0 -> bit-exact frozen Qwen2.5-0.5B-Instruct)]
  [ON : prompt_text + " " + target_text    (lora_mask = 1.0 -> Modality-Gated LoRA active)]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from mot_speech.llm.mot_continuous_lm import (
    MoTContinuousConfig,
    load_lora_into_mot_state,
    load_pretrained_mot_continuous_lm,
)
from mot_speech.llm.phase1_deworded_prompts import (
    EXPRESSO_TEMPLATES,
    PARLER_TEMPLATES,
    map_parler_to_bucket,
    tokenize_phase1_pair_cpu,
    verify_all_prompts_deworded,
)

CORE_EXPRESSO_STYLES = ("default", "whisper", "happy", "sad", "laughing", "confused", "enunciated", "emphasis")


def clean_spoken_text(txt: str) -> str:
    t = txt.replace("*", "").strip()
    return re.sub(r"\s+", " ", t)


class Phase1InstructDataset(Dataset):
    """Balanced anti-shortcut dataset combining Expresso + LibriTTS-Parler with deworded situations."""

    def __init__(
        self,
        expresso_json: Path,
        expresso_latents: Path,
        expresso_spk: Path,
        libri_jsons: list[Path],
        libri_latents: list[Path],
        libri_spk: Path,
        parler_tags_json: Path,
        tokenizer,
        n_expresso_per_style: int = 1000,
        n_libri_total: int = 8000,
        inst_drop_prob: float = 0.10,
        seed: int = 42,
    ):
        self.tokenizer = tokenizer
        self.inst_drop_prob = float(inst_drop_prob)
        self.seed = int(seed)
        self.epoch = 0

        exp_d = json.loads(expresso_json.read_text(encoding="utf-8"))
        self.exp_utts = exp_d["utterances"]
        self.exp_lat = torch.load(expresso_latents, map_location="cpu", weights_only=True)["latents"]
        self.exp_spk = torch.load(expresso_spk, map_location="cpu", weights_only=True)

        self.exp_by_style: dict[str, list[dict]] = defaultdict(list)
        for p in exp_d["pairs"]:
            st = p.get("style", "")
            if st in CORE_EXPRESSO_STYLES and p["prompt_utt_id"] in self.exp_lat and p["target_utt_id"] in self.exp_lat:
                self.exp_by_style[st].append(p)
        print("[data] Expresso core styles: " + ", ".join(f"{s}={len(self.exp_by_style[s])}" for s in CORE_EXPRESSO_STYLES), flush=True)

        self.libri_utts: dict[str, dict] = {}
        self.libri_lat: dict[str, torch.Tensor] = {}
        for lp in libri_latents:
            pkg = torch.load(lp, map_location="cpu", weights_only=True)
            self.libri_lat.update(pkg["latents"])

        self.libri_spk = torch.load(libri_spk, map_location="cpu", weights_only=True)
        parler_tags = json.loads(parler_tags_json.read_text(encoding="utf-8"))

        self.libri_by_bucket: dict[str, list[dict]] = defaultdict(list)
        for lj in libri_jsons:
            d = json.loads(lj.read_text(encoding="utf-8"))
            self.libri_utts.update(d["utterances"])
            for p in d["pairs"]:
                pu, tu = p["prompt_utt_id"], p["target_utt_id"]
                if pu not in self.libri_lat or tu not in self.libri_lat or pu not in self.libri_spk:
                    continue
                tag = parler_tags.get(tu)
                bkt = map_parler_to_bucket(tag) if tag else "default"
                self.libri_by_bucket[bkt].append(p)
        print("[data] LibriTTS-Parler buckets: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(self.libri_by_bucket.items())), flush=True)

        self.n_expresso_per_style = int(n_expresso_per_style)
        self.n_libri_total = int(n_libri_total)
        self.active_items: list[tuple[str, str, dict]] = []
        self.resample_epoch(0)

    def resample_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        rng = random.Random(self.seed + epoch * 1009)
        items: list[tuple[str, str, dict]] = []

        for st in CORE_EXPRESSO_STYLES:
            pool = self.exp_by_style[st]
            if not pool:
                continue
            k = self.n_expresso_per_style
            chosen = rng.sample(pool, k) if len(pool) >= k else [rng.choice(pool) for _ in range(k)]
            for p in chosen:
                items.append(("expresso", st, p))

        quotas = {
            "default": int(self.n_libri_total * 0.40),
            "fast": int(self.n_libri_total * 0.15),
            "slow": int(self.n_libri_total * 0.15),
            "expressive": int(self.n_libri_total * 0.15),
            "monotone": int(self.n_libri_total * 0.15),
        }
        for bkt, q in quotas.items():
            pool = self.libri_by_bucket.get(bkt, [])
            if not pool or q <= 0:
                continue
            chosen = rng.sample(pool, q) if len(pool) >= q else [rng.choice(pool) for _ in range(q)]
            for p in chosen:
                items.append(("libri", bkt, p))

        rng.shuffle(items)
        self.active_items = items

    def __len__(self) -> int:
        return len(self.active_items)

    def __getitem__(self, idx: int) -> dict:
        src, style, pair = self.active_items[idx]
        rng = random.Random(self.seed * 100003 + self.epoch * 9973 + idx)

        if src == "expresso":
            pu = self.exp_utts[pair["prompt_utt_id"]]
            tu = self.exp_utts[pair["target_utt_id"]]
            p_z = self.exp_lat[pair["prompt_utt_id"]].float()
            t_z = self.exp_lat[pair["target_utt_id"]].float()
            spk = self.exp_spk[pair["prompt_utt_id"]].float()
            sit = rng.choice(EXPRESSO_TEMPLATES["default"]["train"]) if rng.random() < self.inst_drop_prob else rng.choice(EXPRESSO_TEMPLATES[style]["train"])
        else:
            pu = self.libri_utts[pair["prompt_utt_id"]]
            tu = self.libri_utts[pair["target_utt_id"]]
            p_z = self.libri_lat[pair["prompt_utt_id"]].float()
            t_z = self.libri_lat[pair["target_utt_id"]].float()
            spk = self.libri_spk[pair["prompt_utt_id"]].float()
            sit = rng.choice(EXPRESSO_TEMPLATES["default"]["train"]) if (style == "default" or rng.random() < self.inst_drop_prob) else rng.choice(PARLER_TEMPLATES[style]["train"])

        c_ids, u_ids, c_mask, u_mask, _ = tokenize_phase1_pair_cpu(self.tokenizer, sit, clean_spoken_text(pu["text"]), clean_spoken_text(tu["text"]))
        return {
            "cond_ids": c_ids,
            "uncond_ids": u_ids,
            "cond_mask": c_mask,
            "uncond_mask": u_mask,
            "prompt_z": p_z,
            "target_z": t_z,
            "speaker_emb": spk,
        }


def collate_phase1(items: list[dict]) -> dict:
    return {
        "cond_ids": tuple(it["cond_ids"] for it in items),
        "uncond_ids": tuple(it["uncond_ids"] for it in items),
        "cond_masks": tuple(it["cond_mask"] for it in items),
        "uncond_masks": tuple(it["uncond_mask"] for it in items),
        "prompt_z": pad_sequence([it["prompt_z"] for it in items], batch_first=True),
        "prompt_lengths": torch.tensor([it["prompt_z"].shape[0] for it in items], dtype=torch.long),
        "target_z": pad_sequence([it["target_z"] for it in items], batch_first=True),
        "target_lengths": torch.tensor([it["target_z"].shape[0] for it in items], dtype=torch.long),
        "speaker_emb": torch.stack([it["speaker_emb"] for it in items], dim=0),
    }


def save_ckpt(path: Path, model, optimizer, step: int, epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pkg = {"model": model.state_dict(), "config": model.config_dict(), "step": step, "epoch": epoch}
    if optimizer is not None:
        pkg["optimizer"] = optimizer.state_dict()
    torch.save(pkg, tmp)
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, required=True)
    p.add_argument("--expresso-json", type=Path, required=True)
    p.add_argument("--expresso-latents", type=Path, required=True)
    p.add_argument("--expresso-spk", type=Path, required=True)
    p.add_argument("--libri-jsons", type=Path, nargs="+", required=True)
    p.add_argument("--libri-latents", type=Path, nargs="+", required=True)
    p.add_argument("--libri-spk", type=Path, required=True)
    p.add_argument("--parler-tags", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--n-expresso-per-style", type=int, default=1000)
    p.add_argument("--n-libri-total", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr", type=float, default=5e-5)
    p.add_argument("--adapter-lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--flow-mult", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    verify_all_prompts_deworded()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_pkg = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    icfg = init_pkg["config"]
    cfg = MoTContinuousConfig(
        model_dir=str(args.model_dir),
        latent_dim=int(icfg.get("latent_dim", 32)),
        flow_hidden=int(icfg.get("flow_hidden", 512)),
        flow_ffn=int(icfg.get("flow_ffn", 1024)),
        flow_layers=int(icfg.get("flow_layers", 3)),
        flow_mult=args.flow_mult,
        hist_noise_max=float(icfg.get("hist_noise_max", 0.25)),
        hist_noise_prob=float(icfg.get("hist_noise_prob", 0.80)),
        stop_loss_weight=float(icfg.get("stop_loss_weight", 0.2)),
        cfg_text_drop_prob=float(icfg.get("cfg_text_drop_prob", 0.1)),
        speaker_emb_dim=int(icfg.get("speaker_emb_dim", 192)),
        text_lora_layers=tuple(int(x) for x in icfg.get("text_lora_layers", list(range(24)))),
        text_lora_rank=int(icfg.get("text_lora_rank", 16)),
        text_lora_alpha=float(icfg.get("text_lora_alpha", 32.0)),
        text_lora_targets=tuple(str(x) for x in icfg.get("text_lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])),
    )
    model, tokenizer = load_pretrained_mot_continuous_lm(cfg)
    missing, unexpected = load_lora_into_mot_state(model, init_pkg["model"])
    print(f"[init] Warm-started from {args.init_ckpt} | missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    assert len(missing) == 0 and len(unexpected) == 0
    model.to(device)

    ds = Phase1InstructDataset(
        expresso_json=args.expresso_json,
        expresso_latents=args.expresso_latents,
        expresso_spk=args.expresso_spk,
        libri_jsons=args.libri_jsons,
        libri_latents=args.libri_latents,
        libri_spk=args.libri_spk,
        parler_tags_json=args.parler_tags,
        tokenizer=tokenizer,
        n_expresso_per_style=args.n_expresso_per_style,
        n_libri_total=args.n_libri_total,
        seed=args.seed,
    )
    print(f"[data] Inherited z_mean/z_std from Exp-6d | pairs/epoch={len(ds)}", flush=True)

    bb_params, head_params, lora_params = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("speech_decoder."):
            bb_params.append(p)
        elif "lora_" in n:
            lora_params.append(p)
        else:
            head_params.append(p)
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": args.backbone_lr, "base_lr": args.backbone_lr},
        {"params": head_params, "lr": args.lr, "base_lr": args.lr},
        {"params": lora_params, "lr": args.adapter_lr, "base_lr": args.adapter_lr},
    ], weight_decay=args.weight_decay, betas=(0.9, 0.95))

    steps_per_epoch = math.ceil(len(ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    print(f"[sched] epochs={args.epochs} steps/epoch={steps_per_epoch} total_steps={total_steps}", flush=True)

    def set_lr(cur_step: int) -> None:
        if cur_step < args.warmup_steps:
            scale = float(cur_step + 1) / float(max(1, args.warmup_steps))
        else:
            prog = min(1.0, float(cur_step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps)))
            scale = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * scale

    args.out_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)
    t_win = time.perf_counter()
    log_loss = log_mse = log_n = 0.0
    accum = 0
    done = False

    for epoch in range(args.epochs):
        if done:
            break
        ds.resample_epoch(epoch)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_phase1)
        for batch in loader:
            c_ids = tuple(x.to(device, non_blocking=True) for x in batch["cond_ids"])
            u_ids = tuple(x.to(device, non_blocking=True) for x in batch["uncond_ids"])
            c_msk = tuple(x.to(device, non_blocking=True) for x in batch["cond_masks"])
            u_msk = tuple(x.to(device, non_blocking=True) for x in batch["uncond_masks"])
            pz = batch["prompt_z"].to(device, non_blocking=True)
            pl = batch["prompt_lengths"].to(device, non_blocking=True)
            tz = batch["target_z"].to(device, non_blocking=True)
            tl = batch["target_lengths"].to(device, non_blocking=True)
            spk = batch["speaker_emb"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(c_ids, u_ids, pz, pl, tz, tl, speaker_emb=spk, cond_lora_masks=c_msk, uncond_lora_masks=u_msk)
            (out["loss"] / float(args.grad_accum)).backward()
            log_loss += out["loss"].item()
            log_mse += out["flow_mse"].item()
            log_n += 1.0
            accum += 1

            if accum >= args.grad_accum:
                set_lr(step)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                accum = 0
                if step == 1 or step % args.log_every == 0 or step == total_steps:
                    dt = (time.perf_counter() - t_win) / max(1, (1 if step == 1 else args.log_every))
                    print(
                        f"[ep {epoch+1}/{args.epochs} step {step:04d}/{total_steps}] "
                        f"loss={log_loss/max(1.0,log_n):.4f} flow_mse={log_mse/max(1.0,log_n):.4f} "
                        f"gn={gn:.2f} bb_lr={optimizer.param_groups[0]['lr']:.2e} {dt:.3f}s/st",
                        flush=True,
                    )
                    log_loss = log_mse = log_n = 0.0
                    t_win = time.perf_counter()
                if args.max_steps > 0 and step >= args.max_steps:
                    done = True
                    break

        ep_dir = args.out_dir / f"ep{epoch+1}"
        save_ckpt(ep_dir / "last.pt", model, optimizer, step, epoch + 1)
        save_ckpt(args.out_dir / "last.pt", model, optimizer, step, epoch + 1)
        print(f"[save] Epoch {epoch+1} saved -> {ep_dir / 'last.pt'}", flush=True)

    print(f"[done] Phase 1 training finished at step={step}", flush=True)


if __name__ == "__main__":
    main()
