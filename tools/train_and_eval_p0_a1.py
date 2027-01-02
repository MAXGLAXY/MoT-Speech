"""P0 Route A - Step A1 (100h Scaling & CG512 RTF Closure):
- Adapter: 10.07M strictly causal Z128ToFlow25HzAdapter (`pre=(1,2,1)`, `post=(1,2,1,2)`)
- Frozen: 100% of CosyVoice2 flow.pt (`.eval()`, zero trainable params) + 2.1b LM
- Data: ~100h speaker-disjoint, 80% real 2.1b z_tf + 20% noisy GT mu
- Loss: 0.5*tok + 2.0*h + 0.5*cfm (zero |h - mel| bug)
- Eval: exact same-setting StaticCUDAGraphDecoder(max_cache_len=512) AR z_hat on dev200 + ls100
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from mot_speech.codec.cosyvoice2_z128_flow import CosyVoice2Z128FlowBridge
from mot_speech.codec.mel_hift import load_cosyvoice2_hift
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.train_and_eval_p0_a0_1 import eval_adapter_split


def collate_batch_capped(
    uids: list[str],
    cache: dict,
    rng: random.Random,
    device: torch.device,
    use_ztf_prob: float = 0.80,
    gt_noise_std: float = 0.15,
    max_z_frames: int = 150,
) -> tuple[torch.Tensor, ...]:
    lat_std = cache["lat_std"].float()
    z_list, s3_list, mel_list, spk_list = [], [], [], []
    zl, tl, ml = [], [], []
    for u in uids:
        if rng.random() < use_ztf_prob:
            z = cache["z_tf"][u].float()
        else:
            z = cache["z_gt"][u].float()
            if gt_noise_std > 0.0:
                z = z + torch.randn_like(z) * (gt_noise_std * lat_std)
        s3 = cache["s3_tok"][u].long()
        mel = cache["mel_80"][u].float()
        spk = cache["spk_192"][u].float()
        if z.shape[0] > max_z_frames:
            # Random contiguous crop aligned across 12.5Hz / 25Hz / 50Hz
            max_start = min(z.shape[0] - max_z_frames, max(0, s3.shape[0] // 2 - max_z_frames), max(0, mel.shape[0] // 4 - max_z_frames))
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

ROOT = Path.home() / "projects/cosyvoice2-speed"
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"


@torch.no_grad()
def run_val_a1(
    bridge: CosyVoice2Z128FlowBridge,
    val_uids: list[str],
    cache: dict,
    device: torch.device,
    batch_size: int = 16,
    max_val_utts: int = 640,
) -> dict:
    bridge.eval()
    rng = random.Random(123)
    sub = val_uids[:max_val_utts]
    tot_tok = tot_h = tot_tcos = tot_hcos = 0.0
    n_batches = 0
    for i in range(0, len(sub), batch_size):
        bu = sub[i : i + batch_size]
        if not bu:
            continue
        z, zl, s3, tl, mel, ml, spk = collate_batch_capped(bu, cache, rng, device, use_ztf_prob=1.0, gt_noise_std=0.0, max_z_frames=150)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = bridge.forward_loss(z, zl, s3, tl, mel, ml, spk, streaming=True, tok_weight=1.0, h_weight=1.0, cfm_weight=0.0)
        tot_tok += float(out["loss_tok"].item())
        tot_h += float(out["loss_h"].item())
        tot_tcos += float(out["tok_cos"].item())
        tot_hcos += float(out["h_cos"].item())
        n_batches += 1
    d = max(1, n_batches)
    return {
        "val_loss_tok": round(tot_tok / d, 4),
        "val_loss_h": round(tot_h / d, 4),
        "val_tok_cos": round(tot_tcos / d, 4),
        "val_h_cos": round(tot_hcos / d, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", type=Path, required=True)
    ap.add_argument("--s3-mel-cache", type=Path, required=True)
    ap.add_argument("--zhat-cache", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-z-frames", type=int, default=150)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--tok-weight", type=float, default=0.5)
    ap.add_argument("--h-weight", type=float, default=2.0)
    ap.add_argument("--cfm-weight", type=float, default=0.5)
    ap.add_argument("--ztf-prob", type=float, default=0.80)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--max-dev", type=int, default=200)
    ap.add_argument("--max-ls", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cache = torch.load(args.train_cache, map_location="cpu", weights_only=True)
    all_uids = list(cache["uids"])
    spks_sorted = sorted(set(cache["spk_ids"].values()))
    rng_sp = random.Random(args.seed)
    rng_sp.shuffle(spks_sorted)
    n_val_spk = max(1, int(0.03 * len(spks_sorted)))
    val_spks = set(spks_sorted[:n_val_spk])
    val_uids = [u for u in all_uids if cache["spk_ids"][u] in val_spks]
    tr_uids = [u for u in all_uids if cache["spk_ids"][u] not in val_spks]
    if not tr_uids:
        tr_uids = all_uids
    print(f"[A1] Data={cache.get('hours', 0)}h | Train={len(tr_uids)} utts, Val={len(val_uids)} utts ({n_val_spk} held-out spks) | steps={args.steps}", flush=True)

    pre_dil = (1, 2, 1)
    post_dil = (1, 2, 1, 2)
    bridge = CosyVoice2Z128FlowBridge.from_pretrained(
        CV2_DIR,
        device=device,
        lat_mean=cache["lat_mean"],
        lat_std=cache["lat_std"],
        freeze_all_flow=True,
        pre_dilations=pre_dil,
        post_dilations=post_dil,
        kernel_size=3,
    )

    non_ad = sum(p.numel() for n, p in bridge.named_parameters() if p.requires_grad and not n.startswith("adapter."))
    n_ad = sum(p.numel() for p in bridge.adapter.parameters() if p.requires_grad)
    assert non_ad == 0, f"Expected 0 trainable flow params, got {non_ad}"
    bridge.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        zs = torch.randn(1, 20, 128, device=device)
        zl = torch.cat([zs, torch.randn(1, 15, 128, device=device) * 10.0], dim=1)
        pdiff = float((bridge.adapter(zs) - bridge.adapter(zl)[:, :40, :]).abs().max().item())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert pdiff < 1e-5, f"Causality test failed! prefix_diff={pdiff}"
    print(f"[A1 PreCheck] adapter={n_ad/1e6:.2f}M, non_adapter=0, prefix_diff={pdiff:.3e} (<1e-5) PASSED", flush=True)

    trainable = list(bridge.adapter.parameters())
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)

    def lr_lambda(st: int) -> float:
        if st < args.warmup_steps:
            return float(st + 1) / float(max(1, args.warmup_steps))
        prog = (st - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(args.seed)

    best_val = float("inf")
    best_ckpt = args.out_dir / "best.pt"
    acc = {"loss": 0.0, "tok": 0.0, "h": 0.0, "cfm": 0.0, "tcos": 0.0, "hcos": 0.0}
    log_n = 0

    bridge.train()
    assert not bridge.flow.training
    log_every = max(1, min(500, args.val_every))

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        ga = max(1, args.grad_accum)
        for _ in range(ga):
            bu = rng.choices(tr_uids, k=min(args.batch_size, len(tr_uids)))
            z, zl, s3, tl, mel, ml, spk = collate_batch_capped(
                bu, cache, rng, device, use_ztf_prob=args.ztf_prob, gt_noise_std=0.15, max_z_frames=args.max_z_frames
            )
            streaming = rng.random() < 0.7
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = bridge.forward_loss(
                    z, zl, s3, tl, mel, ml, spk,
                    streaming=streaming,
                    tok_weight=args.tok_weight,
                    h_weight=args.h_weight,
                    cfm_weight=args.cfm_weight,
                )
            (out["loss"] / ga).backward()
            acc["loss"] += float(out["loss"].item()) / ga
            acc["tok"] += float(out["loss_tok"].item()) / ga
            acc["h"] += float(out["loss_h"].item()) / ga
            acc["cfm"] += float(out["loss_cfm"].item()) / ga
            acc["tcos"] += float(out["tok_cos"].item()) / ga
            acc["hcos"] += float(out["h_cos"].item()) / ga

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        log_n += 1

        if step % log_every == 0 or step == args.steps:
            d = max(1, log_n)
            lr_now = sched.get_last_lr()[0]
            print(
                f"  step={step:5d}/{args.steps} | loss={acc['loss']/d:.4f} "
                f"(tok={acc['tok']/d:.4f}, h={acc['h']/d:.4f}, cfm={acc['cfm']/d:.4f}) "
                f"| tok_cos={acc['tcos']/d:.4f}, h_cos={acc['hcos']/d:.4f} | lr={lr_now:.2e} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            acc = {k: 0.0 for k in acc}
            log_n = 0

        if step % args.val_every == 0 or step == args.steps:
            vm = run_val_a1(bridge, val_uids, cache, device, batch_size=args.batch_size)
            vscore = vm["val_loss_h"]
            print(f"  [VAL step={step}] {vm}", flush=True)
            if vscore < best_val:
                best_val = vscore
                torch.save({
                    "step": step,
                    "val": vm,
                    "adapter_cfg": bridge.adapter.get_config(),
                    "adapter": bridge.adapter.state_dict(),
                }, best_ckpt)
            bridge.train()

    torch.save({
        "step": args.steps,
        "adapter_cfg": bridge.adapter.get_config(),
        "adapter": bridge.adapter.state_dict(),
    }, args.out_dir / "last.pt")
    print(f"[A1] Training done in {time.perf_counter()-t0:.1f}s (best val_loss_h={best_val:.4f})", flush=True)

    ck = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    bridge.adapter.load_state_dict(ck["adapter"])
    bridge.eval()

    hift = load_cosyvoice2_hift(CV2_DIR / "hift.pt", device)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    eval_cache = torch.load(args.s3_mel_cache, map_location="cpu", weights_only=True)
    zhat_cache = torch.load(args.zhat_cache, map_location="cpu", weights_only=True)

    dev_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    ls_ds = json.loads((BENCH_DIR / "ls_test100_sentcase.json").read_text(encoding="utf-8"))
    dev_pairs = dev_ds["pairs"][: args.max_dev]
    ls_pairs = ls_ds["pairs"][: args.max_ls]
    dev_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    dev_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)
    ls_lats = torch.load(BENCH_DIR / "latents_ls_test100_128d.pt", map_location="cpu", weights_only=True)["latents"]
    ls_spks = torch.load(BENCH_DIR / "spk_ls_test100.pt", map_location="cpu", weights_only=True)

    eval_specs = [
        ("dev200_ar_ad_nfe10", dev_ds, dev_pairs, eval_cache["dev_s3"], eval_cache["dev_mel"], dev_lats, dev_spks, zhat_cache["dev"], "ar_zhat", "adapter", 10),
        ("dev200_ar_ad_nfe6",  dev_ds, dev_pairs, eval_cache["dev_s3"], eval_cache["dev_mel"], dev_lats, dev_spks, zhat_cache["dev"], "ar_zhat", "adapter", 6),
        ("dev200_ar_ad_nfe4",  dev_ds, dev_pairs, eval_cache["dev_s3"], eval_cache["dev_mel"], dev_lats, dev_spks, zhat_cache["dev"], "ar_zhat", "adapter", 4),
        ("dev200_ar_s3_nfe6",  dev_ds, dev_pairs, eval_cache["dev_s3"], eval_cache["dev_mel"], dev_lats, dev_spks, zhat_cache["dev"], "ar_zhat", "s3", 6),
        ("ls100_ar_ad_nfe10",  ls_ds,  ls_pairs,  eval_cache["ls_s3"],  eval_cache["ls_mel"],  ls_lats,  ls_spks,  zhat_cache["ls"],  "ar_zhat", "adapter", 10),
        ("ls100_ar_ad_nfe6",   ls_ds,  ls_pairs,  eval_cache["ls_s3"],  eval_cache["ls_mel"],  ls_lats,  ls_spks,  zhat_cache["ls"],  "ar_zhat", "adapter", 6),
        ("ls100_ar_s3_nfe6",   ls_ds,  ls_pairs,  eval_cache["ls_s3"],  eval_cache["ls_mel"],  ls_lats,  ls_spks,  zhat_cache["ls"],  "ar_zhat", "s3", 6),
    ]
    report = {
        "best_step": ck["step"],
        "best_val": ck["val"],
        "adapter_cfg": ck["adapter_cfg"],
        "prefix_diff": pdiff,
        "cg512_dev_fallbacks": zhat_cache["dev"].get("eager_fallbacks", 0),
        "cg512_ls_fallbacks": zhat_cache["ls"].get("eager_fallbacks", 0),
        "evals": {},
    }
    for tag, ds, pairs, s3m, melm, lats, spks, zh, imode, pmode, nfe in eval_specs:
        summ = eval_adapter_split(
            bridge, hift, spk_ext, ds, pairs, s3m, melm, lats, spks, zh,
            args.out_dir / f"eval_{tag}",
            input_mode=imode, prompt_mode=pmode, nfe=nfe, streaming=True, device=device,
        )
        ov = summ["overall"]
        report["evals"][tag] = {"overall": ov, "hard_text": summ["hard_text"]}
        print(
            f"[A1 {tag:18s}] WER={ov['wer']*100:.2f}% | Hard={summ['hard_text']['wer']*100:.2f}% "
            f"| PLR={ov['plr_pct']:.3f}% | CAM++={ov['sim']:.4f} "
            f"| AR_RTF={ov['ar_rtf']:.4f} + DEC_RTF={ov['dec_rtf']:.4f} = TOTAL={ov['total_rtf']:.4f}",
            flush=True,
        )

    (args.out_dir / "a1_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[A1] All evals saved -> {args.out_dir / 'a1_eval_report.json'} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
