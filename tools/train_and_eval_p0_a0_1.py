"""P0 Route A - Step A0-1:
Train ONLY strictly causal Z128ToFlow25HzAdapter (6.12M) into 100% FROZEN CosyVoice2 flow.pt:
  - ZERO `|h - mel|` bug: loss = L_tok(tok_emb, tok_emb_gt) + L_h(h, h_gt) + cfm_weight * L_cfm
  - 70% REAL 2.1b teacher-forced z_tf + 30% mildly noisy 128d GT mu
  - Built-in strict causality check (prefix_diff < 1e-5) & freeze check before step 1
  - Full evaluation on REAL 2.1b AR z_hat (dev200 cfg=2.0 + ls_test100 cfg=1.5), both prompt_mode=s3 & adapter!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import soundfile as sf
import torch

from mot_speech.codec.cosyvoice2_z128_flow import CosyVoice2Z128FlowBridge
from mot_speech.codec.mel_hift import load_cosyvoice2_hift
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.run_p0_a0_0_oracle import eval_wavs_and_save_summary

ROOT = Path.home() / "projects/cosyvoice2-speed"
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
SR = 24000


def collate_batch(
    uids: list[str],
    cache: dict,
    rng: random.Random,
    device: torch.device,
    use_ztf_prob: float = 0.7,
    gt_noise_std: float = 0.15,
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


@torch.no_grad()
def run_val(bridge: CosyVoice2Z128FlowBridge, val_uids: list[str], cache: dict, device: torch.device, batch_size: int = 16) -> dict:
    bridge.eval()
    rng = random.Random(123)
    tot_tok = tot_h = tot_tcos = tot_hcos = 0.0
    n_batches = 0
    for i in range(0, len(val_uids), batch_size):
        bu = val_uids[i : i + batch_size]
        if not bu:
            continue
        z, zl, s3, tl, mel, ml, spk = collate_batch(bu, cache, rng, device, use_ztf_prob=1.0, gt_noise_std=0.0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = bridge.forward_loss(z, zl, s3, tl, mel, ml, spk, streaming=True, cfm_weight=0.0)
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


def eval_adapter_split(
    bridge: CosyVoice2Z128FlowBridge,
    hift: torch.nn.Module,
    spk_ext: CampplusExtractor,
    ds: dict,
    pairs: list[dict],
    s3_map: dict,
    mel_map: dict,
    gt_lats: dict,
    spks: dict,
    zhat_split: dict,
    out_dir: Path,
    *,
    input_mode: str = "ar_zhat",  # "ar_zhat" | "gt_mu"
    prompt_mode: str = "s3",      # "s3" | "adapter"
    nfe: int = 10,
    streaming: bool = True,
    device: torch.device,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_paths, durs, ar_secs, dec_secs = [], [], [], []
    # Warmup 1
    p0 = pairs[0]
    gz0 = (zhat_split["z_hat"][p0["pair_id"]] if input_mode == "ar_zhat" else gt_lats[p0["target_utt_id"]]).float().unsqueeze(0).to(device)
    pm0 = mel_map[p0["prompt_utt_id"]].float().unsqueeze(0).to(device)
    sp0 = spks[p0["prompt_utt_id"]].float().unsqueeze(0).to(device)
    _ = bridge.inference_from_z128(
        gz0, pm0, sp0,
        prompt_s3_tok=s3_map[p0["prompt_utt_id"]].long().unsqueeze(0).to(device) if prompt_mode == "s3" else None,
        prompt_z128=gt_lats[p0["prompt_utt_id"]].float().unsqueeze(0).to(device) if prompt_mode == "adapter" else None,
        n_timesteps=nfe, streaming=streaming,
    )
    torch.cuda.synchronize()

    for i, p in enumerate(pairs):
        pu_id, tu_id, pid = p["prompt_utt_id"], p["target_utt_id"], p["pair_id"]
        gz = (zhat_split["z_hat"][pid] if input_mode == "ar_zhat" else gt_lats[tu_id]).float().unsqueeze(0).to(device)
        pm = mel_map[pu_id].float().unsqueeze(0).to(device)
        sp = spks[pu_id].float().unsqueeze(0).to(device)
        p_s3 = s3_map[pu_id].long().unsqueeze(0).to(device) if prompt_mode == "s3" else None
        p_z = gt_lats[pu_id].float().unsqueeze(0).to(device) if prompt_mode == "adapter" else None

        torch.cuda.synchronize()
        ts = time.perf_counter()
        gen_mel = bridge.inference_from_z128(gz, pm, sp, prompt_s3_tok=p_s3, prompt_z128=p_z, n_timesteps=nfe, streaming=streaming)
        wav_rec, _ = hift.inference(speech_feat=gen_mel)
        torch.cuda.synchronize()
        dec_s = float(time.perf_counter() - ts)

        y = wav_rec[0].clamp(-1.0, 1.0).cpu().float().numpy()
        wp = out_dir / f"{i:03d}.wav"
        sf.write(str(wp), y, SR, subtype="PCM_16")
        wav_paths.append(str(wp))
        durs.append(len(y) / SR)
        ar_secs.append(float(zhat_split["ar_sec"][pid]) if input_mode == "ar_zhat" else 0.0)
        dec_secs.append(dec_s)

    return eval_wavs_and_save_summary(ds, pairs, wav_paths, durs, ar_secs, dec_secs, spks, spk_ext, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", type=Path, required=True)
    ap.add_argument("--a0-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--cfm-weight", type=float, default=0.25)
    ap.add_argument("--val-every", type=int, default=1000)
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
    # Speaker-disjoint 95% train / 5% val split
    spks_sorted = sorted(set(cache["spk_ids"].values()))
    rng_sp = random.Random(args.seed)
    rng_sp.shuffle(spks_sorted)
    n_val_spk = max(1, int(0.05 * len(spks_sorted)))
    val_spks = set(spks_sorted[:n_val_spk])
    val_uids = [u for u in all_uids if cache["spk_ids"][u] in val_spks]
    tr_uids = [u for u in all_uids if cache["spk_ids"][u] not in val_spks]
    if not tr_uids:
        tr_uids = all_uids
    print(f"[A0-1] Train={len(tr_uids)} utts, Val={len(val_uids)} utts ({n_val_spk} held-out spks) | steps={args.steps}, bs={args.batch_size}", flush=True)

    bridge = CosyVoice2Z128FlowBridge.from_pretrained(
        CV2_DIR, device=device, lat_mean=cache["lat_mean"], lat_std=cache["lat_std"], freeze_all_flow=True
    )

    # Mandatory pre-train checks: freeze + causality
    non_ad = sum(p.numel() for n, p in bridge.named_parameters() if p.requires_grad and not n.startswith("adapter."))
    assert non_ad == 0, f"Expected 0 trainable flow params, got {non_ad}"
    bridge.eval()
    # Check exact fp32 causality with TF32 disabled (avoids TF32 10-bit GEMM tile-size rounding noise)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        zs = torch.randn(1, 20, 128, device=device)
        zl = torch.cat([zs, torch.randn(1, 15, 128, device=device) * 10.0], dim=1)
        pdiff = float((bridge.adapter(zs) - bridge.adapter(zl)[:, :40, :]).abs().max().item())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert pdiff < 1e-5, f"Causality test failed! prefix_diff={pdiff}"
    print(f"[A0-1 PreCheck] non_adapter_trainable=0, prefix_diff={pdiff:.3e} PASSED", flush=True)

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
    assert not bridge.flow.training, "Frozen flow must remain in eval mode!"

    for step in range(1, args.steps + 1):
        bu = rng.choices(tr_uids, k=min(args.batch_size, len(tr_uids)))
        z, zl, s3, tl, mel, ml, spk = collate_batch(bu, cache, rng, device, use_ztf_prob=0.7, gt_noise_std=0.15)
        streaming = rng.random() < 0.7

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = bridge.forward_loss(z, zl, s3, tl, mel, ml, spk, streaming=streaming, cfm_weight=args.cfm_weight)

        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        acc["loss"] += float(out["loss"].item())
        acc["tok"] += float(out["loss_tok"].item())
        acc["h"] += float(out["loss_h"].item())
        acc["cfm"] += float(out["loss_cfm"].item())
        acc["tcos"] += float(out["tok_cos"].item())
        acc["hcos"] += float(out["h_cos"].item())
        log_n += 1

        if step % max(1, min(250, args.val_every)) == 0 or step == args.steps:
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
            vm = run_val(bridge, val_uids, cache, device, batch_size=args.batch_size)
            vscore = vm["val_loss_tok"] + vm["val_loss_h"]
            print(f"  [VAL step={step}] {vm}", flush=True)
            if vscore < best_val:
                best_val = vscore
                torch.save({"step": step, "val": vm, "adapter": bridge.adapter.state_dict()}, best_ckpt)
            bridge.train()

    torch.save({"step": args.steps, "adapter": bridge.adapter.state_dict()}, args.out_dir / "last.pt")
    print(f"[A0-1] Training done in {time.perf_counter()-t0:.1f}s (best val_tok+h={best_val:.4f})", flush=True)

    # Load best checkpoint for evaluation
    ck = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    bridge.adapter.load_state_dict(ck["adapter"])
    bridge.eval()

    hift = load_cosyvoice2_hift(CV2_DIR / "hift.pt", device)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    eval_cache = torch.load(args.a0_dir / "cache_eval_s3_mel.pt", map_location="cpu", weights_only=True)
    zhat_cache = torch.load(args.a0_dir / "cache_eval_21b_zhat.pt", map_location="cpu", weights_only=True)

    dev_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    ls_ds = json.loads((BENCH_DIR / "ls_test100_sentcase.json").read_text(encoding="utf-8"))
    dev_pairs = dev_ds["pairs"][: args.max_dev]
    ls_pairs = ls_ds["pairs"][: args.max_ls]
    dev_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    dev_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)
    ls_lats = torch.load(BENCH_DIR / "latents_ls_test100_128d.pt", map_location="cpu", weights_only=True)["latents"]
    ls_spks = torch.load(BENCH_DIR / "spk_ls_test100.pt", map_location="cpu", weights_only=True)

    eval_specs = [
        ("dev200_ar_s3_nfe10", dev_ds, dev_pairs, eval_cache["dev_s3"], eval_cache["dev_mel"], dev_lats, dev_spks, zhat_cache["dev"], "ar_zhat", "s3", 10),
        ("dev200_ar_s3_nfe6",  dev_ds, dev_pairs, eval_cache["dev_s3"], eval_cache["dev_mel"], dev_lats, dev_spks, zhat_cache["dev"], "ar_zhat", "s3", 6),
        ("dev200_ar_ad_nfe10", dev_ds, dev_pairs, eval_cache["dev_s3"], eval_cache["dev_mel"], dev_lats, dev_spks, zhat_cache["dev"], "ar_zhat", "adapter", 10),
        ("dev200_gt_s3_nfe10", dev_ds, dev_pairs, eval_cache["dev_s3"], eval_cache["dev_mel"], dev_lats, dev_spks, zhat_cache["dev"], "gt_mu",   "s3", 10),
        ("ls100_ar_s3_nfe10",  ls_ds,  ls_pairs,  eval_cache["ls_s3"],  eval_cache["ls_mel"],  ls_lats,  ls_spks,  zhat_cache["ls"],  "ar_zhat", "s3", 10),
        ("ls100_ar_s3_nfe6",   ls_ds,  ls_pairs,  eval_cache["ls_s3"],  eval_cache["ls_mel"],  ls_lats,  ls_spks,  zhat_cache["ls"],  "ar_zhat", "s3", 6),
    ]
    report = {"best_step": ck["step"], "best_val": ck["val"], "prefix_diff": pdiff, "evals": {}}
    for tag, ds, pairs, s3m, melm, lats, spks, zh, imode, pmode, nfe in eval_specs:
        summ = eval_adapter_split(
            bridge, hift, spk_ext, ds, pairs, s3m, melm, lats, spks, zh,
            args.out_dir / f"eval_{tag}",
            input_mode=imode, prompt_mode=pmode, nfe=nfe, streaming=True, device=device,
        )
        ov = summ["overall"]
        report["evals"][tag] = {"overall": ov, "hard_text": summ["hard_text"]}
        print(
            f"[A0-1 {tag:18s}] WER={ov['wer']*100:.2f}% | Hard={summ['hard_text']['wer']*100:.2f}% "
            f"| PLR={ov['plr_pct']:.3f}% | CAM++={ov['sim']:.4f} "
            f"| AR_RTF={ov['ar_rtf']:.4f} + DEC_RTF={ov['dec_rtf']:.4f} = TOTAL={ov['total_rtf']:.4f}",
            flush=True,
        )

    (args.out_dir / "a0_1_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[A0-1] All evals saved -> {args.out_dir / 'a0_1_eval_report.json'} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
