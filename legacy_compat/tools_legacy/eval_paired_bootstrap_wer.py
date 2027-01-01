"""Paired Bootstrap (n_boot=5000) WER comparison between named summary.json files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def boot_wer(err_a: np.ndarray, nw_a: np.ndarray, err_b: np.ndarray, nw_b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    wa = float(err_a.sum() / max(1.0, nw_a.sum())) * 100.0
    wb = float(err_b.sum() / max(1.0, nw_b.sum())) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(err_a), size=(n_boot, len(err_a)))
    boot_a = (err_a[idx].sum(axis=1) / np.maximum(1.0, nw_a[idx].sum(axis=1))) * 100.0
    boot_b = (err_b[idx].sum(axis=1) / np.maximum(1.0, nw_b[idx].sum(axis=1))) * 100.0
    diffs = boot_b - boot_a
    p = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "n": int(len(err_a)),
        "wer_a_pct": round(wa, 2),
        "wer_b_pct": round(wb, 2),
        "diff_pt": round(wb - wa, 2),
        "ci95_pt": [round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)],
        "p": round(min(1.0, p), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True, help="name=summary.json pairs")
    ap.add_argument("--pairs", nargs="+", required=True, help="a:b comparison pairs")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    by_name: dict[str, dict[int, dict]] = {}
    for item in args.items:
        name, p_str = item.split("=", 1)
        d = json.loads(Path(p_str).read_text(encoding="utf-8"))
        by_name[name] = {int(r["pair_index"]): r for r in d["records"]}

    out = {}
    for cp in args.pairs:
        a_n, b_n = cp.split(":", 1)
        common = sorted(set(by_name[a_n]) & set(by_name[b_n]))
        err_a = np.array([by_name[a_n][i]["S"] + by_name[a_n][i]["D"] + by_name[a_n][i]["I"] for i in common], dtype=np.float64)
        nw_a = np.array([by_name[a_n][i]["n_words"] for i in common], dtype=np.float64)
        err_b = np.array([by_name[b_n][i]["S"] + by_name[b_n][i]["D"] + by_name[b_n][i]["I"] for i in common], dtype=np.float64)
        nw_b = np.array([by_name[b_n][i]["n_words"] for i in common], dtype=np.float64)
        ov = boot_wer(err_a, nw_a, err_b, nw_b)

        hard_idx = [i for i in common if by_name[a_n][i].get("is_hard_text")]
        hard_res = None
        if hard_idx:
            ea_h = np.array([by_name[a_n][i]["S"] + by_name[a_n][i]["D"] + by_name[a_n][i]["I"] for i in hard_idx], dtype=np.float64)
            nwa_h = np.array([by_name[a_n][i]["n_words"] for i in hard_idx], dtype=np.float64)
            eb_h = np.array([by_name[b_n][i]["S"] + by_name[b_n][i]["D"] + by_name[b_n][i]["I"] for i in hard_idx], dtype=np.float64)
            nwb_h = np.array([by_name[b_n][i]["n_words"] for i in hard_idx], dtype=np.float64)
            hard_res = boot_wer(ea_h, nwa_h, eb_h, nwb_h)

        out[f"{b_n} - {a_n}"] = {"overall": ov, "hard_text": hard_res}
        print(f"  {b_n} - {a_n} | overall: {ov['wer_a_pct']:.2f}% -> {ov['wer_b_pct']:.2f}% (diff={ov['diff_pt']:+.2f}pt, CI={ov['ci95_pt']}, p={ov['p']:.4f})", flush=True)
        if hard_res:
            print(f"    hard_text (n={hard_res['n']}): {hard_res['wer_a_pct']:.2f}% -> {hard_res['wer_b_pct']:.2f}% (diff={hard_res['diff_pt']:+.2f}pt, CI={hard_res['ci95_pt']}, p={hard_res['p']:.4f})", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
