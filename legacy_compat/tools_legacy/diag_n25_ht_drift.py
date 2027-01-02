"""N2.5 Attribution: Measure h_t drift (Linear CKA, cosine, relative L2) across 2.1b, 2.2, and Full-FT 5ep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.cli.qwen25_continuous_tts import load_qwen25_lm_from_ckpt
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair

ROOT = Path.home() / "projects/cosyvoice2-speed"


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Exact centered Linear CKA in float64 using O(N*D^2) covariance form."""
    x64 = x.double()
    y64 = y.double()
    x64 = x64 - x64.mean(dim=0, keepdim=True)
    y64 = y64 - y64.mean(dim=0, keepdim=True)
    xy = x64.T @ y64
    xx = x64.T @ x64
    yy = y64.T @ y64
    num = (xy * xy).sum()
    den = torch.sqrt((xx * xx).sum() * (yy * yy).sum()).clamp_min(1e-12)
    return float((num / den).item())


def compare_repr(a: torch.Tensor, b: torch.Tensor) -> dict:
    n = min(a.shape[0], b.shape[0])
    a, b = a[:n].float(), b[:n].float()
    cos = float(F.cosine_similarity(a, b, dim=-1).mean().item())
    rel_l2 = float((a - b).norm() / a.norm().clamp_min(1e-12))
    cka = linear_cka(a, b)
    return {
        "n_frames": int(n),
        "linear_cka": round(cka, 4),
        "mean_cos": round(cos, 4),
        "rel_l2_diff": round(rel_l2, 4),
    }


@torch.no_grad()
def collect_ht(model, tok, ds: dict, lats: dict, spks: dict, device: torch.device, n_samples: int) -> torch.Tensor:
    hs = []
    for p in ds["pairs"][:n_samples]:
        pu, tu = ds["utterances"][p["prompt_utt_id"]], ds["utterances"][p["target_utt_id"]]
        c_ids, u_ids = tokenize_text_pair(tok, pu["text"], tu["text"], device)
        pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        tz = lats[p["target_utt_id"]].to(device=device, dtype=torch.float32)
        spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        p_len = torch.tensor([pz.shape[0]], device=device, dtype=torch.long)
        t_len = torch.tensor([tz.shape[0]], device=device, dtype=torch.long)
        ex = model.frame_conditions(
            (c_ids,), (u_ids,), pz.unsqueeze(0), p_len, tz.unsqueeze(0), t_len,
            speaker_emb=spk.unsqueeze(0), drop_text_flags=[False], apply_hist_noise=False,
        )
        hs.append(ex["condition"].float().cpu())
    return torch.cat(hs, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=60)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir = str(ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct")
    bench = ROOT / "runs/mot-v1/benchmarks"
    ds = json.loads((bench / "dev200.json").read_text(encoding="utf-8"))
    lats_128 = torch.load(bench / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    lats_32 = torch.load(bench / "latents_dev200.pt", map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(bench / "spk_dev200.pt", map_location="cpu", weights_only=True)

    m21b, tok = load_mot_lm_from_ckpt(str(ROOT / "runs/mot-v1/phase2-1b-prompt-xattn-2ep/best.pt"), model_dir, device=str(device))
    h_21b = collect_ht(m21b, tok, ds, lats_128, spks, device, args.n_samples)
    del m21b; torch.cuda.empty_cache()

    m22, tok = load_mot_lm_from_ckpt(str(ROOT / "runs/mot-v1/phase2-2-attn-distill/best.pt"), model_dir, device=str(device))
    h_22 = collect_ht(m22, tok, ds, lats_128, spks, device, args.n_samples)
    del m22; torch.cuda.empty_cache()

    mft, tok = load_qwen25_lm_from_ckpt(str(ROOT / "runs/mot-v1/phase0a-fullft-2ep/best.pt"), model_dir, device=str(device))
    h_ft = collect_ht(mft, tok, ds, lats_32, spks, device, args.n_samples)
    del mft; torch.cuda.empty_cache()

    res = {
        "n_samples": args.n_samples,
        "2.2_vs_2.1b": compare_repr(h_21b, h_22),
        "2.2_vs_fullft": compare_repr(h_ft, h_22),
        "2.1b_vs_fullft": compare_repr(h_ft, h_21b),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
