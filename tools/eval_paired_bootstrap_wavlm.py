"""Paired Bootstrap (n_boot=5000) WavLM-TDNN SIM-o comparison between named wav dirs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from tools.eval_stage0_wavlm_sim import DEFAULT_ECAPA, get_emb, load_local_wavlm_tdnn


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> tuple[float, list[float], float]:
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    d = float(diff.mean())
    ci = [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]
    p = float(2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))
    return round(d, 4), ci, round(min(1.0, p), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--items", nargs="+", required=True, help="name=dir pairs")
    ap.add_argument("--pairs", nargs="*", default=[], help="a:b comparison pairs")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_local_wavlm_tdnn(DEFAULT_ECAPA, device)
    ds = json.loads(args.manifest.read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"]
    resamplers, pcache = {}, {}

    scores_by_idx: dict[str, dict[int, float]] = {}
    summary = {}
    for item in args.items:
        name, d_str = item.split("=", 1)
        d = Path(d_str)
        idx_map: dict[int, float] = {}
        for idx, p in enumerate(pairs):
            cand = next((d / nm for nm in (f"{idx:03d}.wav", f"pair-{idx:04d}/generated.wav") if (d / nm).exists()), None)
            if cand is None:
                continue
            pw = utts[p["prompt_utt_id"]].get("wav_path") or utts[p["prompt_utt_id"]].get("path")
            if pw not in pcache:
                pcache[pw] = get_emb(model, pw, device, resamplers)
            g = get_emb(model, str(cand), device, resamplers)
            idx_map[idx] = F.cosine_similarity(g, pcache[pw])[0].item()
        scores_by_idx[name] = idx_map
        np_arr = np.array(list(idx_map.values()), dtype=np.float64)
        summary[name] = {"n": len(idx_map), "mean": round(float(np_arr.mean()), 4), "std": round(float(np_arr.std()), 4)} if len(idx_map) else {"n": 0, "mean": 0.0, "std": 0.0}
        if len(idx_map) < len(pairs):
            print(f"  WARN: {name} matched only {len(idx_map)}/{len(pairs)} pairs in {d}")
        print(f"  {name:24s} | n={len(idx_map):3d} | WavLM SIM-o = {summary[name]['mean']:.4f} ± {summary[name]['std']:.4f}")

    comps = {}
    for cp in args.pairs:
        a_n, b_n = cp.split(":", 1)
        if a_n in scores_by_idx and b_n in scores_by_idx:
            common = sorted(set(scores_by_idx[a_n].keys()) & set(scores_by_idx[b_n].keys()))
            if not common:
                print(f"  WARN: 0 common aligned pairs between {a_n} and {b_n}")
                continue
            if len(common) != len(scores_by_idx[a_n]) or len(common) != len(scores_by_idx[b_n]):
                print(f"  WARN: aligning {a_n} ({len(scores_by_idx[a_n])}) & {b_n} ({len(scores_by_idx[b_n])}) on {len(common)} common indices")
            a_arr = np.array([scores_by_idx[a_n][i] for i in common], dtype=np.float64)
            b_arr = np.array([scores_by_idx[b_n][i] for i in common], dtype=np.float64)
            d, ci, pv = paired_boot(a_arr, b_arr)
            comps[f"{b_n} - {a_n}"] = {"n": len(common), "d": d, "ci95": ci, "p": pv}
            print(f"  {b_n:18s} - {a_n:18s} | n={len(common):3d} d={d:+.4f} (95%CI [{ci[0]:+.4f}, {ci[1]:+.4f}]), p={pv:.4f}")

    args.out_json.write_text(json.dumps({"summary": summary, "comparisons": comps}, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
