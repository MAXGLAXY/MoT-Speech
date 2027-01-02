"""Phase 6 #4: Train Bilingual A1 Adapter on 100h EN (z_tf) + 494h ZH (Phase-2 LM z_tf).

Memory-safe sharded trainer:
  - Keeps EN 100h cache (~5.0GB) + ZH 494h z_gt/spk (~5.8GB) + val_shard (~0.6GB) + 3-shard sliding window (~1.8GB)
    => ~13.2 GB peak RAM (safe inside 62 GB host).
  - Strictly 1:1 gradient steps: 0.5 * loss_en + 0.5 * loss_zh.
  - Both EN and ZH use 80% real LM z_tf + 20% noisy GT mu (gt_noise_std=0.15).
  - Warm-starts from read-only a1_bilingual_200h/best.pt; NEVER overwrites locked checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import torch

from mot_speech.codec.cosyvoice2_z128_flow import CosyVoice2Z128FlowBridge
from tools.train_and_eval_p0_a1 import collate_batch_capped

ROOT = Path.home() / "projects/cosyvoice2-speed"
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
EN_TRAIN_CACHE = ROOT / "runs/mot-v1/p0_a1_100h/train_100h_cache.pt"
P2_DIR = ROOT / "runs/mot-v2-bilingual/data_phase2"
DEFAULT_WARM_CKPT = ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt"


def collate_zh_sharded_capped(
    uids: list[str],
    shard_map: dict,
    zh_zgt: dict,
    zh_spk: dict,
    lat_std: torch.Tensor,
    rng: random.Random,
    device: torch.device,
    use_ztf_prob: float = 0.80,
    gt_noise_std: float = 0.15,
    max_z_frames: int = 150,
) -> tuple[torch.Tensor, ...]:
    z_list, s3_list, mel_list, spk_list = [], [], [], []
    zl, tl, ml = [], [], []
    for u in uids:
        if rng.random() < use_ztf_prob:
            z = shard_map["z_tf"][u].float()
        else:
            z = zh_zgt[u].float()
            if gt_noise_std > 0.0:
                z = z + torch.randn_like(z) * (gt_noise_std * lat_std)
        s3 = shard_map["s3_tok"][u].long()
        mel = shard_map["mel_80"][u].float()
        spk = zh_spk[u].float()
        if z.shape[0] > max_z_frames:
            max_start = min(
                z.shape[0] - max_z_frames,
                max(0, s3.shape[0] // 2 - max_z_frames),
                max(0, mel.shape[0] // 4 - max_z_frames),
            )
            st = rng.randint(0, max(0, max_start))
            z = z[st : st + max_z_frames]
            s3 = s3[st * 2 : (st + max_z_frames) * 2]
            mel = mel[st * 4 : (st + max_z_frames) * 4]
        z_list.append(z); s3_list.append(s3); mel_list.append(mel); spk_list.append(spk)
        zl.append(z.shape[0]); tl.append(s3.shape[0]); ml.append(mel.shape[0])

    B = len(uids)
    Lz, Lt, Lm = max(zl), max(tl), max(ml)
    z_b = torch.zeros((B, Lz, 128), dtype=torch.float32)
    s3_b = torch.zeros((B, Lt), dtype=torch.long)
    mel_b = torch.zeros((B, Lm, 80), dtype=torch.float32)
    spk_b = torch.stack(spk_list, dim=0)
    for i in range(B):
        z_b[i, : zl[i]] = z_list[i]
        s3_b[i, : tl[i]] = s3_list[i]
        mel_b[i, : ml[i]] = mel_list[i]
    return (
        z_b.to(device),
        torch.tensor(zl, device=device, dtype=torch.long),
        s3_b.to(device),
        torch.tensor(tl, device=device, dtype=torch.long),
        mel_b.to(device),
        torch.tensor(ml, device=device, dtype=torch.long),
        spk_b.to(device),
    )


class ZhShardPool:
    """Sliding N-shard window over disk shards for uniform 494h sampling within <2GB RAM."""

    def __init__(self, shard_dir: Path, shard_names: list[str], window_size: int = 3, seed: int = 42):
        self.shard_dir = shard_dir
        self.shard_names = list(shard_names)
        self.window_size = min(window_size, len(self.shard_names))
        self.rng = random.Random(seed)
        self.order = list(self.shard_names)
        self.rng.shuffle(self.order)
        self.cursor = 0
        self.active_shards: list[dict] = []
        self.uid_to_shard: list[tuple[str, dict]] = []
        for _ in range(self.window_size):
            self._push_next()

    def _next_name(self) -> str:
        if self.cursor >= len(self.order):
            self.rng.shuffle(self.order)
            self.cursor = 0
        name = self.order[self.cursor]
        self.cursor += 1
        return name

    def _push_next(self) -> None:
        name = self._next_name()
        ck = torch.load(self.shard_dir / name, map_location="cpu", weights_only=True)
        self.active_shards.append(ck)
        if len(self.active_shards) > self.window_size:
            self.active_shards.pop(0)
            gc.collect()
        self.uid_to_shard = []
        for s in self.active_shards:
            for u in s["uids"]:
                self.uid_to_shard.append((u, s))

    def rotate(self) -> None:
        if len(self.shard_names) > self.window_size:
            self._push_next()

    def sample_batch(self, k: int, rng: random.Random):
        picks = rng.choices(self.uid_to_shard, k=k)
        return picks


@torch.no_grad()
def run_dual_val_ztf(
    bridge: CosyVoice2Z128FlowBridge,
    en_val_uids: list[str],
    en_cache: dict,
    zh_val_shard: dict,
    zh_zgt: dict,
    zh_spk: dict,
    lat_std: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
    max_utts: int = 400,
) -> dict:
    bridge.eval()
    rng = random.Random(123)
    res = {}

    # 1. EN val (100% z_tf)
    sub_en = en_val_uids[:max_utts]
    tot_tok = tot_h = tot_tcos = tot_hcos = 0.0
    nb = 0
    for i in range(0, len(sub_en), batch_size):
        bu = sub_en[i : i + batch_size]
        if not bu:
            continue
        z, zl, s3, tl, mel, ml, spk = collate_batch_capped(bu, en_cache, rng, device, use_ztf_prob=1.0, gt_noise_std=0.0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = bridge.forward_loss(z, zl, s3, tl, mel, ml, spk, streaming=True, tok_weight=1.0, h_weight=1.0, cfm_weight=0.0)
        tot_tok += float(out["loss_tok"].item()); tot_h += float(out["loss_h"].item())
        tot_tcos += float(out["tok_cos"].item()); tot_hcos += float(out["h_cos"].item())
        nb += 1
    d = max(1, nb)
    res.update({
        "en_loss_tok": round(tot_tok / d, 4), "en_loss_h": round(tot_h / d, 4),
        "en_tok_cos": round(tot_tcos / d, 4), "en_h_cos": round(tot_hcos / d, 4),
    })

    # 2. ZH val (100% Phase-2 LM z_tf)
    sub_zh = list(zh_val_shard["uids"])[:max_utts]
    tot_tok = tot_h = tot_tcos = tot_hcos = 0.0
    nb = 0
    for i in range(0, len(sub_zh), batch_size):
        bu = sub_zh[i : i + batch_size]
        if not bu:
            continue
        z, zl, s3, tl, mel, ml, spk = collate_zh_sharded_capped(
            bu, zh_val_shard, zh_zgt, zh_spk, lat_std, rng, device, use_ztf_prob=1.0, gt_noise_std=0.0
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = bridge.forward_loss(z, zl, s3, tl, mel, ml, spk, streaming=True, tok_weight=1.0, h_weight=1.0, cfm_weight=0.0)
        tot_tok += float(out["loss_tok"].item()); tot_h += float(out["loss_h"].item())
        tot_tcos += float(out["tok_cos"].item()); tot_hcos += float(out["h_cos"].item())
        nb += 1
    d = max(1, nb)
    res.update({
        "zh_loss_tok": round(tot_tok / d, 4), "zh_loss_h": round(tot_h / d, 4),
        "zh_tok_cos": round(tot_tcos / d, 4), "zh_h_cos": round(tot_hcos / d, 4),
    })
    res["mean_loss_h"] = round(0.5 * (res["en_loss_h"] + res["zh_loss_h"]), 4)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", type=Path, default=P2_DIR / "zh_a1_494h_shards")
    ap.add_argument("--warm-ckpt", type=Path, default=DEFAULT_WARM_CKPT)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_494h_ztf")
    ap.add_argument("--steps", type=int, default=35000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--shard-window", type=int, default=3)
    ap.add_argument("--shard-rotate-steps", type=int, default=400)
    ap.add_argument("--en-ztf-prob", type=float, default=0.80)
    ap.add_argument("--zh-ztf-prob", type=float, default=0.80)
    ap.add_argument("--max-z-frames", type=int, default=150)
    ap.add_argument("--tok-weight", type=float, default=0.5)
    ap.add_argument("--h-weight", type=float, default=2.0)
    ap.add_argument("--cfm-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.shard_dir = P2_DIR / "zh_a1_494h_shards_smoke"
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")
        args.steps = 6
        args.batch_size = 4
        args.warmup_steps = 2
        args.val_every = 3
        args.shard_rotate_steps = 3

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((args.shard_dir / "manifest.json").read_text(encoding="utf-8"))
    lat_stats = torch.load(args.shard_dir / "lat_stats.pt", map_location="cpu", weights_only=True)
    lat_mean = lat_stats["lat_mean"].float()
    lat_std = lat_stats["lat_std"].float()

    en_cache = torch.load(EN_TRAIN_CACHE, map_location="cpu", weights_only=True)
    assert torch.allclose(en_cache["lat_mean"].float(), lat_mean, atol=1e-5)
    assert torch.allclose(en_cache["lat_std"].float(), lat_std, atol=1e-5)

    en_uids = list(en_cache["uids"])
    en_spks = sorted(set(en_cache["spk_ids"].values()))
    r_sp = random.Random(args.seed)
    r_sp.shuffle(en_spks)
    en_vspks = set(en_spks[: max(1, int(0.03 * len(en_spks)))])
    en_val = [u for u in en_uids if en_cache["spk_ids"][u] in en_vspks]
    en_tr = [u for u in en_uids if en_cache["spk_ids"][u] not in en_vspks]

    zh_zgt = torch.load(P2_DIR / "latents_zh_phase2_128d.pt", map_location="cpu", weights_only=True)["latents"]
    zh_spk = torch.load(P2_DIR / "spk_zh_phase2.pt", map_location="cpu", weights_only=True)
    zh_val_shard = torch.load(args.shard_dir / manifest["val_shard"], map_location="cpu", weights_only=True)
    zh_pool = ZhShardPool(args.shard_dir, manifest["train_shards"], window_size=args.shard_window, seed=args.seed)
    print(
        f"[#4 Train] EN tr={len(en_tr)} val={len(en_val)} | ZH 494h tr={manifest['n_train_utts']} ({len(manifest['train_shards'])} shards) val={manifest['n_val_utts']}",
        flush=True,
    )

    bridge = CosyVoice2Z128FlowBridge.from_pretrained(
        CV2_DIR, device=device, lat_mean=lat_mean, lat_std=lat_std,
        freeze_all_flow=True, pre_dilations=(1, 2, 1), post_dilations=(1, 2, 1, 2), kernel_size=3,
    )
    warm_ck = torch.load(args.warm_ckpt, map_location="cpu", weights_only=True)
    bridge.adapter.load_state_dict(warm_ck["adapter"])
    non_ad = sum(p.numel() for n, p in bridge.named_parameters() if p.requires_grad and not n.startswith("adapter."))
    assert non_ad == 0, f"Frozen flow has {non_ad} trainable params!"

    # Causality check
    bridge.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        zs = torch.randn(1, 20, 128, device=device)
        zl = torch.cat([zs, torch.randn(1, 15, 128, device=device) * 10.0], dim=1)
        pdiff = float((bridge.adapter(zs) - bridge.adapter(zl)[:, :40, :]).abs().max().item())
        bridge.adapter.double()
        pdiff64 = float((bridge.adapter(zs.double()) - bridge.adapter(zl.double())[:, :40, :]).abs().max().item())
        bridge.adapter.float()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert pdiff < 1e-5 and pdiff64 < 1e-12
    print(f"[#4 PreCheck] Warm-started from {args.warm_ckpt} | prefix_diff(fp32)={pdiff:.3e}, (fp64)={pdiff64:.3e}", flush=True)

    v0 = run_dual_val_ztf(bridge, en_val, en_cache, zh_val_shard, zh_zgt, zh_spk, lat_std, device, batch_size=args.batch_size, max_utts=(16 if args.smoke else 400))
    print(f"  [VAL step=0 (200h A1 baseline on real z_tf)] {v0}", flush=True)

    trainable = list(bridge.adapter.parameters())
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)

    def lr_lambda(st: int) -> float:
        if st < args.warmup_steps:
            return float(st + 1) / float(max(1, args.warmup_steps))
        prog = (st - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(args.seed)

    best_val = float("inf")
    best_ckpt = args.out_dir / "best.pt"
    acc = {"en_loss": 0.0, "zh_loss": 0.0, "en_hcos": 0.0, "zh_hcos": 0.0}
    log_n = 0
    log_every = 2 if args.smoke else 500
    tlog = args.out_dir / "train_log.jsonl"
    if tlog.exists():
        tlog.unlink()

    bridge.train()
    for step in range(1, args.steps + 1):
        if step > 1 and step % args.shard_rotate_steps == 0:
            zh_pool.rotate()

        opt.zero_grad(set_to_none=True)
        streaming = rng.random() < 0.70

        # Micro-batch 1: English (50% weight)
        bu_en = rng.choices(en_tr, k=min(args.batch_size, len(en_tr)))
        z, zl, s3, tl, mel, ml, spk = collate_batch_capped(
            bu_en, en_cache, rng, device, use_ztf_prob=args.en_ztf_prob, gt_noise_std=0.15, max_z_frames=args.max_z_frames
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_en = bridge.forward_loss(
                z, zl, s3, tl, mel, ml, spk, streaming=streaming,
                tok_weight=args.tok_weight, h_weight=args.h_weight, cfm_weight=args.cfm_weight,
            )
        (out_en["loss"] * 0.5).backward()

        # Micro-batch 2: Chinese 494h (50% weight)
        picks = zh_pool.sample_batch(args.batch_size, rng)
        # Collate per-pick from active shard dicts cleanly
        use_map = {"z_tf": {}, "s3_tok": {}, "mel_80": {}}
        bu_zh = []
        for uid, s_dict in picks:
            bu_zh.append(uid)
            use_map["z_tf"][uid] = s_dict["z_tf"][uid]
            use_map["s3_tok"][uid] = s_dict["s3_tok"][uid]
            use_map["mel_80"][uid] = s_dict["mel_80"][uid]
        z, zl, s3, tl, mel, ml, spk = collate_zh_sharded_capped(
            bu_zh, use_map, zh_zgt, zh_spk, lat_std, rng, device,
            use_ztf_prob=args.zh_ztf_prob, gt_noise_std=0.15, max_z_frames=args.max_z_frames,
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_zh = bridge.forward_loss(
                z, zl, s3, tl, mel, ml, spk, streaming=streaming,
                tok_weight=args.tok_weight, h_weight=args.h_weight, cfm_weight=args.cfm_weight,
            )
        (out_zh["loss"] * 0.5).backward()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        acc["en_loss"] += float(out_en["loss"].item())
        acc["zh_loss"] += float(out_zh["loss"].item())
        acc["en_hcos"] += float(out_en["h_cos"].item())
        acc["zh_hcos"] += float(out_zh["h_cos"].item())
        log_n += 1

        if step % log_every == 0 or step == args.steps:
            d = max(1, log_n)
            lr_now = sched.get_last_lr()[0]
            rec = {
                "step": step, "en_loss": round(acc["en_loss"]/d, 4), "zh_loss": round(acc["zh_loss"]/d, 4),
                "en_hcos": round(acc["en_hcos"]/d, 4), "zh_hcos": round(acc["zh_hcos"]/d, 4),
                "lr": round(lr_now, 6), "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            with tlog.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec) + "\n")
            print(f"  step={step:5d}/{args.steps} | EN {rec['en_loss']:.4f}/{rec['en_hcos']:.4f} | ZH {rec['zh_loss']:.4f}/{rec['zh_hcos']:.4f} | lr={lr_now:.2e} ({rec['elapsed_sec']:.0f}s)", flush=True)
            acc = {k: 0.0 for k in acc}
            log_n = 0

        if step % args.val_every == 0 or step == args.steps:
            vm = run_dual_val_ztf(bridge, en_val, en_cache, zh_val_shard, zh_zgt, zh_spk, lat_std, device, batch_size=args.batch_size, max_utts=(16 if args.smoke else 400))
            print(f"  [VAL step={step}] {vm}", flush=True)
            if vm["mean_loss_h"] < best_val:
                best_val = vm["mean_loss_h"]
                torch.save({
                    "step": step, "val": vm,
                    "adapter_cfg": bridge.adapter.get_config(),
                    "adapter": bridge.adapter.state_dict(),
                }, best_ckpt)
            bridge.train()

    torch.save({
        "step": args.steps,
        "adapter_cfg": bridge.adapter.get_config(),
        "adapter": bridge.adapter.state_dict(),
    }, args.out_dir / "last.pt")
    summary = {
        "smoke": args.smoke,
        "warm_ckpt": str(args.warm_ckpt),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "best_val": best_val,
        "step0_val": v0,
        "prefix_diff_fp32": pdiff,
        "prefix_diff_fp64": pdiff64,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[#4 Train COMPLETE in {summary['elapsed_sec']}s] best mean_loss_h={best_val:.4f} (vs step0={v0['mean_loss_h']:.4f})", flush=True)


if __name__ == "__main__":
    main()
