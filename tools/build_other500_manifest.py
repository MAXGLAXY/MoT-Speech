"""Build train_other500_orig.json matching train_{100h,360h}_orig.json schema:
- Uses .original.txt
- Enforces speaker-disjointness against dev200 & test300
- Computes total duration (hours), utterance/speaker counts, and checks Parler tag overlap
"""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torchaudio

ROOT = Path.home() / "projects/cosyvoice2-speed"
OTHER_DIR = ROOT / "data/LibriTTS/train-other-500"
OUT_PATH = ROOT / "runs/mot-v1/manifests/train_other500_orig.json"


def main() -> None:
    t0 = time.perf_counter()
    dev = json.loads((ROOT / "runs/mot-v1/benchmarks/dev200.json").read_text(encoding="utf-8"))
    test = json.loads((ROOT / "runs/mot-v1/benchmarks/test300.json").read_text(encoding="utf-8"))
    blocked_spks = {u["speaker_id"] for u in dev["utterances"].values()} | {u["speaker_id"] for u in test["utterances"].values()}

    wavs = sorted(OTHER_DIR.rglob("*.wav"))
    utts = {}
    by_spk = defaultdict(list)
    tot_samples = 0
    skipped_short = 0
    for idx, wp in enumerate(wavs):
        spk = wp.parts[-3]
        if spk in blocked_spks:
            continue
        uid = wp.stem
        orig_p = wp.with_suffix(".original.txt")
        norm_p = wp.with_suffix(".normalized.txt")
        if not orig_p.exists():
            continue
        text = orig_p.read_text(encoding="utf-8").strip()
        if not text:
            continue
        norm_text = norm_p.read_text(encoding="utf-8").strip() if norm_p.exists() else text
        info = torchaudio.info(str(wp))
        ns = int(info.num_frames)
        sr = int(info.sample_rate)
        if ns < int(0.3 * sr):
            skipped_short += 1
            continue
        utts[uid] = {
            "utt_id": uid,
            "split": "train-other-500",
            "speaker_id": spk,
            "wav_path": str(wp),
            "text": text,
            "sample_rate": sr,
            "num_samples": ns,
            "normalized_text": norm_text,
            "is_hard_text": text != norm_text,
        }
        by_spk[spk].append(uid)
        tot_samples += ns
        if (idx + 1) % 50000 == 0:
            print(f"  [Manifest] {idx + 1}/{len(wavs)} ({time.perf_counter()-t0:.1f}s)")

    rng = random.Random(42)
    pairs = []
    for spk, lst in sorted(by_spk.items()):
        if len(lst) < 2:
            continue
        shuf = list(lst)
        rng.shuffle(shuf)
        for i, tid in enumerate(lst):
            pid = shuf[(i + 1) % len(shuf)]
            if pid == tid:
                pid = shuf[(i + 2) % len(shuf)]
            pairs.append({"pair_id": tid, "prompt_utt_id": pid, "target_utt_id": tid})

    # Check Parler tag overlap if available
    parler_p = ROOT / "runs/mot-v1/manifests/libritts_parler_prosody_tags.json"
    parler_hits = 0
    if parler_p.exists():
        ptags = json.loads(parler_p.read_text(encoding="utf-8"))
        parler_hits = sum(1 for uid in utts if uid in ptags)

    out = {"split": "train-other-500", "codec": "pending_128d", "utterances": utts, "pairs": pairs, "failures": []}
    OUT_PATH.write_text(json.dumps(out), encoding="utf-8")
    hours = tot_samples / 24000.0 / 3600.0
    print(f"Saved -> {OUT_PATH} | utts={len(utts)} | pairs={len(pairs)} | spks={len(by_spk)} | hours={hours:.2f}h | skipped_short={skipped_short} | parler_hits={parler_hits} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
