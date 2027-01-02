"""Phase 7 I2: Streaming-Chunk-Consistent 1-Step CFG-Free Flow Distillation.

Warm-starts `CausalConditionalDecoder` (71.30M) from frozen CosyVoice2 `flow.pt`
and distills `teacher_nfe` (default 8, CFG=0.7, streaming=True) trajectories into
a 1-step CFG-free student (`inference_cfg_rate=0.0, nfe=1`) with:
  1. Deterministic Teacher Endpoint + Temporal/Spectral Gradient Sharpness Loss
  2. Flow Trajectory Consistency (t=0 65% + t~U(0.05,0.75) 35%)
  3. Streaming Chunk-Prefix Self-Consistency & Boundary Alignment Loss (`L_chunk`)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mot_speech.codec.cosyvoice2_z128_flow import CosyVoice2Z128FlowBridge
from mot_speech.utils.mask import make_pad_mask
from tools.train_and_eval_bilingual_a1 import (
    CV2_DIR,
    EN_TRAIN_CACHE,
    ZH_DATA_DIR,
    collate_zh_batch_capped,
)
from tools.train_and_eval_p0_a1 import collate_batch_capped

ROOT = Path.home() / "projects/cosyvoice2-speed"
DEFAULT_ADAPTER = ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt"


def disable_dropout(m: nn.Module) -> None:
    if isinstance(m, nn.Dropout):
        m.p = 0.0


def split_spks(cache: dict, seed: int) -> tuple[list[str], list[str], int]:
    uids = list(cache["uids"])
    spks = sorted(set(cache["spk_ids"].values()))
    r = random.Random(seed)
    r.shuffle(spks)
    n_v = max(1, int(0.03 * len(spks)))
    vspks = set(spks[:n_v])
    v_u = [u for u in uids if cache["spk_ids"][u] in vspks]
    t_u = [u for u in uids if cache["spk_ids"][u] not in vspks]
    return (t_u if t_u else uids), v_u, n_v


@torch.no_grad()
def prepare_flow_inputs(
    bridge: CosyVoice2Z128FlowBridge,
    z128: torch.Tensor,
    z_len: torch.Tensor,
    s3_tok: torch.Tensor,
    tok_len: torch.Tensor,
    mel: torch.Tensor,
    mel_len: torch.Tensor,
    spk_emb: torch.Tensor,
    rng: random.Random,
    *,
    zero_prompt_prob: float = 0.10,
) -> dict[str, torch.Tensor]:
    device = z128.device
    eff_tok_len = torch.minimum(z_len * 2, tok_len).clamp_min(2)
    T_25 = int(eff_tok_len.max().item())
    tok_mask = (~make_pad_mask(eff_tok_len, max_len=T_25)).unsqueeze(-1).to(device=device, dtype=torch.float32)

    tok_emb_hat = bridge.adapter(z128.float())[:, :T_25, :] * tok_mask
    h_hat, _ = bridge.flow.encoder(tok_emb_hat, eff_tok_len, streaming=True)
    h_hat = bridge.flow.encoder_proj(h_hat)  # [B, T_50_max, 80]

    eff_h_len = (eff_tok_len * 2).clamp_max(h_hat.shape[1])
    T_50 = min(h_hat.shape[1], mel.shape[1])
    eff_mel_len = torch.minimum(eff_h_len, mel_len).clamp_max(T_50)

    mu = h_hat[:, :T_50, :].transpose(1, 2).contiguous().float()
    mel_gt = mel[:, :T_50, :].transpose(1, 2).contiguous().float()
    m_mask = (~make_pad_mask(eff_mel_len, max_len=T_50)).unsqueeze(1).to(device=device, dtype=torch.float32)
    spks = bridge.flow.spk_embed_affine_layer(F.normalize(spk_emb.float(), dim=1))

    B = z128.shape[0]
    conds = torch.zeros_like(mel_gt)
    tgt_weight = m_mask.clone()
    prompt_ends = []
    for i, j in enumerate(eff_mel_len.tolist()):
        if j < 32 or rng.random() < zero_prompt_prob:
            p_end = 0
        else:
            lo = min(j // 4, 24)
            hi = max(lo, int(0.45 * j))
            p_end = rng.randint(lo, hi)
        if p_end > 0:
            conds[i, :, :p_end] = mel_gt[i, :, :p_end]
            tgt_weight[i, :, :p_end] = 0.1  # Light prompt reconstruction weight, full weight on target
        prompt_ends.append(p_end)

    return {
        "mu": mu * m_mask,
        "mel_gt": mel_gt * m_mask,
        "mask": m_mask,
        "spks": spks,
        "conds": conds,
        "tgt_weight": tgt_weight,
        "eff_mel_len": eff_mel_len,
        "prompt_ends": torch.tensor(prompt_ends, device=device, dtype=torch.long),
    }


@torch.no_grad()
def batched_teacher_solve_euler(
    teacher_estimator: nn.Module,
    z0: torch.Tensor,
    mask: torch.Tensor,
    mu: torch.Tensor,
    spks: torch.Tensor,
    cond: torch.Tensor,
    *,
    n_timesteps: int = 8,
    cfg_rate: float = 0.7,
    t_scheduler: str = "cosine",
    streaming: bool = True,
) -> torch.Tensor:
    device, dtype = z0.device, z0.dtype
    t_span = torch.linspace(0.0, 1.0, n_timesteps + 1, device=device, dtype=dtype)
    if t_scheduler == "cosine":
        t_span = 1.0 - torch.cos(t_span * 0.5 * math.pi)

    B = z0.shape[0]
    x = z0.clone()
    zeros_mu = torch.zeros_like(mu)
    zeros_spks = torch.zeros_like(spks)
    zeros_cond = torch.zeros_like(cond)
    mask_in = torch.cat([mask, mask], dim=0)
    mu_in = torch.cat([mu, zeros_mu], dim=0)
    spks_in = torch.cat([spks, zeros_spks], dim=0)
    cond_in = torch.cat([cond, zeros_cond], dim=0)

    t_cur = t_span[0]
    for step in range(1, len(t_span)):
        dt = t_span[step] - t_cur
        x_in = torch.cat([x, x], dim=0)
        t_in = t_cur.expand(2 * B)
        v_all = teacher_estimator(x_in, mask_in, mu_in, t_in, spks_in, cond_in, streaming=streaming)
        v_cond, v_uncond = v_all[:B], v_all[B:]
        v = (1.0 + cfg_rate) * v_cond - cfg_rate * v_uncond
        x = x + dt * v
        t_cur = t_span[step]
    return x * mask


def masked_mel_losses(pred: torch.Tensor, target: torch.Tensor, weight_mask: torch.Tensor, bin_mask: torch.Tensor) -> dict[str, torch.Tensor]:
    w_denom = weight_mask.sum().clamp_min(1.0) * float(pred.shape[1])
    l1 = ((pred - target).abs() * weight_mask).sum() / w_denom
    mse = ((pred - target).pow(2) * weight_mask).sum() / w_denom

    # Temporal & spectral sharpness derivatives
    if pred.shape[-1] > 1:
        dt_w = bin_mask[:, :, 1:] * bin_mask[:, :, :-1]
        dt_den = dt_w.sum().clamp_min(1.0) * float(pred.shape[1])
        dt_l1 = (((pred[:, :, 1:] - pred[:, :, :-1]) - (target[:, :, 1:] - target[:, :, :-1])).abs() * dt_w).sum() / dt_den
    else:
        dt_l1 = pred.new_zeros(())
    df_den = bin_mask.sum().clamp_min(1.0) * float(max(1, pred.shape[1] - 1))
    df_l1 = (((pred[:, 1:, :] - pred[:, :-1, :]) - (target[:, 1:, :] - target[:, :-1, :])).abs() * bin_mask).sum() / df_den

    return {"l1": l1, "mse": mse, "dt_l1": dt_l1, "df_l1": df_l1, "spec": 0.5 * (dt_l1 + df_l1)}


@torch.no_grad()
def run_dual_val(
    bridge: CosyVoice2Z128FlowBridge,
    teacher_est: nn.Module,
    student_est: nn.Module,
    en_val_uids: list[str],
    en_cache: dict,
    zh_val_uids: list[str],
    zh_cache: dict,
    device: torch.device,
    *,
    teacher_nfe: int = 8,
    batch_size: int = 4,
    max_utts: int = 64,
) -> dict:
    student_est.eval()
    rng = random.Random(777)
    gen = torch.Generator(device=device).manual_seed(777)
    res = {}
    for lang, uids, cache, is_zh in [("en", en_val_uids, en_cache, False), ("zh", zh_val_uids, zh_cache, True)]:
        sub = uids[:max_utts]
        l1_tot = mse_tot = chunk_tot = 0.0
        nb = 0
        for i in range(0, len(sub), batch_size):
            bu = sub[i : i + batch_size]
            if not bu:
                continue
            if is_zh:
                z, zl, s3, tl, mel, ml, spk = collate_zh_batch_capped(bu, cache, rng, device, noisy_prob=0.0, gt_noise_std=0.0, max_z_frames=100)
            else:
                z, zl, s3, tl, mel, ml, spk = collate_batch_capped(bu, cache, rng, device, use_ztf_prob=1.0, gt_noise_std=0.0, max_z_frames=100)
            inp = prepare_flow_inputs(bridge, z, zl, s3, tl, mel, ml, spk, rng, zero_prompt_prob=0.0)
            z0 = torch.randn(inp["mu"].shape, device=device, dtype=torch.float32, generator=gen) * inp["mask"]
            x_tea = batched_teacher_solve_euler(
                teacher_est, z0, inp["mask"], inp["mu"], inp["spks"], inp["conds"],
                n_timesteps=teacher_nfe, cfg_rate=0.7, streaming=True,
            )
            t0 = torch.zeros((z0.shape[0],), device=device, dtype=torch.float32)
            v_stu = student_est(z0, inp["mask"], inp["mu"], t0, inp["spks"], inp["conds"], streaming=True)
            x_stu = (z0 + v_stu) * inp["mask"]

            # Target region only (drop prompt)
            t_only = (inp["tgt_weight"] > 0.5).float()
            mloss = masked_mel_losses(x_stu, x_tea, t_only, t_only)
            l1_tot += float(mloss["l1"].item())
            mse_tot += float(mloss["mse"].item())

            # Measure streaming prefix self-consistency at first chunk (~32 mel frames past prompt)
            p_max = int(inp["prompt_ends"].max().item())
            l_cut = min(inp["mu"].shape[-1], max(32, p_max + 32))
            if l_cut > 16:
                v_chk = student_est(z0[:, :, :l_cut], inp["mask"][:, :, :l_cut], inp["mu"][:, :, :l_cut], t0, inp["spks"], inp["conds"][:, :, :l_cut], streaming=True)
                x_chk = (z0[:, :, :l_cut] + v_chk) * inp["mask"][:, :, :l_cut]
                cmask = t_only[:, :, :l_cut]
                cden = cmask.sum().clamp_min(1.0) * float(x_chk.shape[1])
                chunk_l1 = ((x_chk - x_stu[:, :, :l_cut]).abs() * cmask).sum() / cden
                chunk_tot += float(chunk_l1.item())
            nb += 1
        d = max(1, nb)
        res[f"{lang}_l1"] = round(l1_tot / d, 4)
        res[f"{lang}_mse"] = round(mse_tot / d, 4)
        res[f"{lang}_chunk_drift"] = round(chunk_tot / d, 4)
    res["mean_l1"] = round(0.5 * (res["en_l1"] + res["zh_l1"]), 4)
    res["mean_chunk_drift"] = round(0.5 * (res["en_chunk_drift"] + res["zh_chunk_drift"]), 4)
    student_est.train()
    student_est.apply(disable_dropout)
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter-ckpt", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--max-z-frames", type=int, default=100)
    p.add_argument("--teacher-nfe", type=int, default=8)
    p.add_argument("--chunk-weight", type=float, default=0.5)
    p.add_argument("--t0-prob", type=float, default=0.65)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.steps = 10
        args.warmup_steps = 2
        args.val_every = 5
        args.log_every = 2
        args.batch_size = 2
        if not str(args.out_dir).endswith("_smoke"):
            args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[I2 Flow] Loading EN + ZH 100h caches (smoke={args.smoke})...", flush=True)
    en_cache = torch.load(EN_TRAIN_CACHE, map_location="cpu", weights_only=True)
    zh_cache = torch.load(ZH_DATA_DIR / "zh_a1_100h_cache.pt", map_location="cpu", weights_only=True)
    en_tr, en_val, en_nv = split_spks(en_cache, args.seed)
    zh_tr, zh_val, zh_nv = split_spks(zh_cache, args.seed + 1)
    print(f"[Data] EN tr={len(en_tr)} val={len(en_val)}/{en_nv}spks | ZH tr={len(zh_tr)} val={len(zh_val)}/{zh_nv}spks", flush=True)

    ad_ck = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=True)
    ad_cfg = ad_ck.get("adapter_cfg", {"pre_dilations": [1, 2, 1], "post_dilations": [1, 2, 1, 2], "kernel_size": 3})
    bridge = CosyVoice2Z128FlowBridge.from_pretrained(
        CV2_DIR, device=device,
        lat_mean=en_cache["lat_mean"], lat_std=en_cache["lat_std"],
        freeze_all_flow=True,
        pre_dilations=tuple(ad_cfg["pre_dilations"]),
        post_dilations=tuple(ad_cfg["post_dilations"]),
        kernel_size=int(ad_cfg["kernel_size"]),
    )
    bridge.adapter.load_state_dict(ad_ck["adapter"])
    for p in bridge.parameters():
        p.requires_grad_(False)
    bridge.eval()

    teacher_est = copy.deepcopy(bridge.flow.decoder.estimator).to(device).eval()
    for p in teacher_est.parameters():
        p.requires_grad_(False)

    student_est = copy.deepcopy(bridge.flow.decoder.estimator).to(device)
    student_est.apply(disable_dropout)
    student_est.train()
    for p in student_est.parameters():
        p.requires_grad_(True)
    n_params = sum(p.numel() for p in student_est.parameters()) / 1e6
    print(f"[Model] Warm-started CausalConditionalDecoder student: {n_params:.2f}M trainable params (chunk_weight={args.chunk_weight})", flush=True)

    # Sanity verification: batched_teacher_solve_euler(B=1) == CosyVoice2 solve_euler
    with torch.no_grad():
        mz = torch.randn(1, 80, 64, device=device)
        mm = torch.ones(1, 1, 64, device=device)
        ms = torch.randn(1, 80, device=device)
        mc = torch.zeros(1, 80, 64, device=device)
        m_noise = torch.randn(1, 80, 64, device=device)
        ts = 1.0 - torch.cos(torch.linspace(0, 1, args.teacher_nfe + 1, device=device) * 0.5 * math.pi)
        ref = bridge.flow.decoder.solve_euler(m_noise.clone(), ts, mz, mm, ms, mc, streaming=True)
        bat = batched_teacher_solve_euler(teacher_est, m_noise.clone(), mm, mz, ms, mc, n_timesteps=args.teacher_nfe, cfg_rate=0.7, streaming=True)
        tdiff = float((ref - bat).abs().max().item())
        assert tdiff < 1e-4, f"Teacher solver mismatch: {tdiff}"
        print(f"[PreCheck] Batched teacher B=1 max_abs_diff vs solve_euler = {tdiff:.3e} PASSED", flush=True)

    opt = torch.optim.AdamW(student_est.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.95))
    def lr_lambda(st: int) -> float:
        if st < args.warmup_steps:
            return float(st + 1) / float(max(1, args.warmup_steps))
        prog = (st - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    start_step, best_l1 = 0, float("inf")
    last_p = args.out_dir / "last.pt"
    best_p = args.out_dir / "best.pt"
    if args.resume and last_p.exists():
        ck = torch.load(last_p, map_location="cpu", weights_only=True)
        student_est.load_state_dict(ck["estimator"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_step = int(ck.get("step", 0))
        best_l1 = float(ck.get("best_l1", float("inf")))
        print(f"[Resume] step={start_step}, best_l1={best_l1:.4f}", flush=True)

    v0 = run_dual_val(
        bridge, teacher_est, student_est, en_val, en_cache, zh_val, zh_cache, device,
        teacher_nfe=args.teacher_nfe, batch_size=args.batch_size, max_utts=(8 if args.smoke else 40),
    )
    print(f"[VAL step={start_step}] {v0}", flush=True)
    if start_step == 0 and v0["mean_l1"] < best_l1:
        best_l1 = v0["mean_l1"]

    rng = random.Random(args.seed + start_step)
    tlog = args.out_dir / "train_log.jsonl"
    acc = {"full": 0.0, "l1": 0.0, "spec": 0.0, "chunk": 0.0}
    n_acc = 0
    t_win = time.perf_counter()

    for step in range(start_step + 1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for micro in range(args.grad_accum):
            if micro % 2 == 0:
                bu = rng.choices(en_tr, k=min(args.batch_size, len(en_tr)))
                z, zl, s3, tl, mel, ml, spk = collate_batch_capped(bu, en_cache, rng, device, use_ztf_prob=0.80, gt_noise_std=0.15, max_z_frames=args.max_z_frames)
            else:
                bu = rng.choices(zh_tr, k=min(args.batch_size, len(zh_tr)))
                z, zl, s3, tl, mel, ml, spk = collate_zh_batch_capped(bu, zh_cache, rng, device, noisy_prob=0.80, gt_noise_std=0.15, max_z_frames=args.max_z_frames)

            inp = prepare_flow_inputs(bridge, z, zl, s3, tl, mel, ml, spk, rng, zero_prompt_prob=0.10)
            mu, mask, spks, conds = inp["mu"], inp["mask"], inp["spks"], inp["conds"]
            B, _, T_50 = mu.shape
            z0 = torch.randn_like(mu) * mask

            x_tea = batched_teacher_solve_euler(
                teacher_est, z0, mask, mu, spks, conds,
                n_timesteps=args.teacher_nfe, cfg_rate=0.7, streaming=True,
            )

            # Sample exact t=0 on first n_t0 items (>=1) for crisp 1-step & chunk-consistency reuse
            n_t0 = max(1, int(round(B * args.t0_prob)))
            t_vec = torch.zeros((B,), device=device, dtype=torch.float32)
            if n_t0 < B:
                t_vec[n_t0:] = torch.rand((B - n_t0,), device=device, dtype=torch.float32) * 0.75 + 0.05
            y_t = ((1.0 - t_vec[:, None, None]) * z0 + t_vec[:, None, None] * x_tea) * mask

            v_pred = student_est(y_t, mask, mu, t_vec, spks, conds, streaming=True)
            x_pred = (y_t + (1.0 - t_vec[:, None, None]) * v_pred) * mask
            mloss = masked_mel_losses(x_pred, x_tea, inp["tgt_weight"], mask)
            loss_full = mloss["l1"] + 0.5 * mloss["mse"] + 0.5 * mloss["spec"]

            # Streaming Chunk-Prefix Consistency Loss (L_chunk) on t=0 items
            loss_chunk = mu.new_zeros(())
            if args.chunk_weight > 0.0:
                p_max = int(inp["prompt_ends"][:n_t0].max().item())
                min_eff = int(inp["eff_mel_len"][:n_t0].min().item())
                c_span = rng.choice([24, 32, 40, 48, 64])
                l_cut = min(T_50 - 4, max(24, p_max + c_span))
                if l_cut >= 24 and min_eff >= p_max + 8:
                    z0_c = z0[:n_t0, :, :l_cut]
                    m_c = mask[:n_t0, :, :l_cut]
                    mu_c = mu[:n_t0, :, :l_cut]
                    c_c = conds[:n_t0, :, :l_cut]
                    t0_c = t_vec[:n_t0]
                    v_chk = student_est(z0_c, m_c, mu_c, t0_c, spks[:n_t0], c_c, streaming=True)
                    x_chk = (z0_c + v_chk) * m_c

                    w_chk = inp["tgt_weight"][:n_t0, :, :l_cut].clone()
                    # Extra 2x emphasis on trailing 12-frame streaming chunk boundary
                    b_st = max(0, l_cut - 12)
                    w_chk[:, :, b_st:] = w_chk[:, :, b_st:] * 2.0

                    x_full_ref = x_pred[:n_t0, :, :l_cut].detach()
                    l_self = masked_mel_losses(x_chk, x_full_ref, w_chk, m_c)["l1"]
                    l_tea_c = masked_mel_losses(x_chk, x_tea[:n_t0, :, :l_cut], w_chk, m_c)["l1"]
                    loss_chunk = l_self + 0.5 * l_tea_c

            loss_micro = (loss_full + args.chunk_weight * loss_chunk) / float(args.grad_accum)
            loss_micro.backward()

            acc["full"] += float(loss_full.item()) / float(args.grad_accum)
            acc["l1"] += float(mloss["l1"].item()) / float(args.grad_accum)
            acc["spec"] += float(mloss["spec"].item()) / float(args.grad_accum)
            acc["chunk"] += float(loss_chunk.item()) / float(args.grad_accum)

        gn = torch.nn.utils.clip_grad_norm_(student_est.parameters(), 1.0).item()
        opt.step()
        sched.step()
        n_acc += 1

        if step % args.log_every == 0 or step == args.steps:
            dt = time.perf_counter() - t_win
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            rec = {
                "step": step,
                "loss_full": round(acc["full"] / n_acc, 4),
                "l1": round(acc["l1"] / n_acc, 4),
                "spec": round(acc["spec"] / n_acc, 4),
                "chunk": round(acc["chunk"] / n_acc, 4),
                "gn": round(gn, 3),
                "lr": round(opt.param_groups[0]["lr"], 7),
                "sec_per_step": round(dt / n_acc, 3),
                "mem_gb": round(mem_gb, 2),
            }
            with open(tlog, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[train] step={step}/{args.steps} l1={rec['l1']:.4f} spec={rec['spec']:.4f} chunk={rec['chunk']:.4f} lr={rec['lr']:.2e} gn={rec['gn']:.2f} s/step={rec['sec_per_step']:.3f} mem={rec['mem_gb']:.2f}GB", flush=True)
            acc = {"full": 0.0, "l1": 0.0, "spec": 0.0, "chunk": 0.0}
            n_acc = 0
            t_win = time.perf_counter()

        if step % args.val_every == 0 or step == args.steps:
            vr = run_dual_val(
                bridge, teacher_est, student_est, en_val, en_cache, zh_val, zh_cache, device,
                teacher_nfe=args.teacher_nfe, batch_size=args.batch_size, max_utts=(8 if args.smoke else 40),
            )
            print(f"[VAL step={step}] {vr}", flush=True)
            ckpt_payload = {
                "step": step,
                "estimator": student_est.state_dict(),
                "chunk_weight": args.chunk_weight,
                "teacher_nfe": args.teacher_nfe,
                "best_l1": min(best_l1, vr["mean_l1"]),
                "val": vr,
            }
            if vr["mean_l1"] <= best_l1:
                best_l1 = vr["mean_l1"]
                torch.save(ckpt_payload, best_p)
                print(f"  -> Saved new best.pt (mean_l1={best_l1:.4f}, chunk_drift={vr['mean_chunk_drift']:.4f})", flush=True)
            torch.save({
                **ckpt_payload,
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
            }, last_p)

    print(f"[DONE I2] steps={args.steps} best_mean_l1={best_l1:.4f}", flush=True)


if __name__ == "__main__":
    main()
