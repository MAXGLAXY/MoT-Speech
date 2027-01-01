"""Prepare .original.txt training manifests and frozen dev200 / test300 / ls_test100 / dev40 benchmarks."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torchaudio


ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
OUT_MAN = ROOT / "runs/mot-v1/manifests"
OUT_BENCH = ROOT / "runs/mot-v1/benchmarks"


def convert_manifest_to_original(src_json: Path, dst_json: Path) -> dict:
    data = json.loads(src_json.read_text(encoding="utf-8"))
    n_changed = 0
    for uid, u in data["utterances"].items():
        wp = Path(u["wav_path"])
        orig_p = wp.with_suffix(".original.txt")
        norm_p = wp.with_suffix(".normalized.txt")
        norm_txt = norm_p.read_text(encoding="utf-8").strip() if norm_p.exists() else u["text"].strip()
        orig_txt = orig_p.read_text(encoding="utf-8").strip() if orig_p.exists() else norm_txt
        if orig_txt != norm_txt:
            n_changed += 1
        u["normalized_text"] = norm_txt
        u["text"] = orig_txt
        u["is_hard_text"] = (orig_txt != norm_txt)
    dst_json.parent.mkdir(parents=True, exist_ok=True)
    dst_json.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[manifest] {dst_json.name}: utts={len(data['utterances'])}, pairs={len(data['pairs'])}, hard_text_utts={n_changed}")
    return data


def scan_libritts_split(split_dir: Path, split_name: str) -> list[dict]:
    utts = []
    for wav_p in sorted(split_dir.rglob("*.wav")):
        orig_p = wav_p.with_suffix(".original.txt")
        norm_p = wav_p.with_suffix(".normalized.txt")
        if not orig_p.exists() or not norm_p.exists():
            continue
        info = torchaudio.info(str(wav_p))
        dur = info.num_frames / float(info.sample_rate)
        parts = wav_p.stem.split("_")
        spk_id = parts[0]
        chap_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else parts[0]
        orig_txt = orig_p.read_text(encoding="utf-8").strip()
        norm_txt = norm_p.read_text(encoding="utf-8").strip()
        utts.append({
            "utt_id": wav_p.stem,
            "split": split_name,
            "speaker_id": spk_id,
            "chapter_id": chap_id,
            "wav_path": str(wav_p),
            "text": orig_txt,
            "normalized_text": norm_txt,
            "is_hard_text": (orig_txt != norm_txt),
            "sample_rate": int(info.sample_rate),
            "num_samples": int(info.num_frames),
            "duration": dur,
        })
    return utts


def build_libritts_pairs(utts: list[dict], target_count: int, seed: int, min_hard: int = 0) -> dict:
    rng = random.Random(seed)
    by_spk: dict[str, list[dict]] = {}
    for u in utts:
        by_spk.setdefault(u["speaker_id"], []).append(u)

    prompts_by_spk = {
        s: [u for u in lst if 2.0 <= u["duration"] <= 6.0]
        for s, lst in by_spk.items()
    }
    targets_by_spk = {
        s: [u for u in lst if 1.5 <= u["duration"] <= 12.0 and len(u["normalized_text"].split()) >= 4]
        for s, lst in by_spk.items()
    }

    cand_pairs = []
    for s in sorted(by_spk):
        ps = prompts_by_spk.get(s, [])
        ts = targets_by_spk.get(s, [])
        if not ps or not ts:
            continue
        for t in ts:
            # Prefer cross-chapter prompt if available
            cross = [p for p in ps if p["utt_id"] != t["utt_id"] and p["chapter_id"] != t["chapter_id"]]
            same = [p for p in ps if p["utt_id"] != t["utt_id"]]
            pool = cross if cross else same
            if not pool:
                continue
            p = rng.choice(pool)
            cand_pairs.append((p, t))

    hard_cands = [pt for pt in cand_pairs if pt[1]["is_hard_text"]]
    norm_cands = [pt for pt in cand_pairs if not pt[1]["is_hard_text"]]
    rng.shuffle(hard_cands)
    rng.shuffle(norm_cands)

    chosen = []
    used_t = set()
    # First pick min_hard hard-text targets (diversity across speakers)
    seen_hard_spk = set()
    for p, t in hard_cands:
        if len(chosen) >= min_hard:
            break
        if t["speaker_id"] not in seen_hard_spk and t["utt_id"] not in used_t:
            chosen.append((p, t))
            used_t.add(t["utt_id"])
            seen_hard_spk.add(t["speaker_id"])
    for p, t in hard_cands:
        if len(chosen) >= min_hard:
            break
        if t["utt_id"] not in used_t:
            chosen.append((p, t))
            used_t.add(t["utt_id"])

    # Fill the rest with balanced speaker coverage
    for p, t in norm_cands + hard_cands:
        if len(chosen) >= target_count:
            break
        if t["utt_id"] not in used_t:
            chosen.append((p, t))
            used_t.add(t["utt_id"])

    chosen = chosen[:target_count]
    utt_map = {}
    pairs = []
    for p, t in chosen:
        for u in (p, t):
            utt_map[u["utt_id"]] = {k: v for k, v in u.items() if k not in ("chapter_id", "duration")}
        pairs.append({
            "pair_id": t["utt_id"],
            "prompt_utt_id": p["utt_id"],
            "target_utt_id": t["utt_id"],
        })
    n_hard = sum(1 for _, t in chosen if t["is_hard_text"])
    n_long = sum(1 for _, t in chosen if len(t["normalized_text"].split()) > 10)
    n_cross = sum(1 for p, t in chosen if p["chapter_id"] != t["chapter_id"])
    print(f"[bench] pairs={len(pairs)}, utts={len(utt_map)}, hard_text={n_hard}, long>10={n_long}, cross_chap={n_cross}")
    return {"utterances": utt_map, "pairs": pairs}


def build_librispeech_100(ls_dir: Path, seed: int) -> dict:
    rng = random.Random(seed)
    trans = {}
    for tf in sorted(ls_dir.rglob("*.trans.txt")):
        for line in tf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            uid, txt = line.split(" ", 1)
            trans[uid] = txt.strip()

    by_spk: dict[str, list[dict]] = {}
    for flac_p in sorted(ls_dir.rglob("*.flac")):
        uid = flac_p.stem
        if uid not in trans:
            continue
        info = torchaudio.info(str(flac_p))
        dur = info.num_frames / float(info.sample_rate)
        parts = uid.split("-")
        spk_id = parts[0]
        chap_id = f"{parts[0]}-{parts[1]}"
        txt = trans[uid]
        by_spk.setdefault(spk_id, []).append({
            "utt_id": uid,
            "split": "librispeech-test-clean",
            "speaker_id": spk_id,
            "chapter_id": chap_id,
            "wav_path": str(flac_p),
            "text": txt,
            "normalized_text": txt,
            "is_hard_text": False,
            "sample_rate": int(info.sample_rate),
            "num_samples": int(info.num_frames),
            "duration": dur,
        })

    chosen = []
    for spk in sorted(by_spk):
        ps = [u for u in by_spk[spk] if 2.0 <= u["duration"] <= 6.0]
        ts = [u for u in by_spk[spk] if 1.5 <= u["duration"] <= 12.0 and len(u["text"].split()) >= 5]
        if not ps or not ts:
            continue
        rng.shuffle(ts)
        for t in ts[:3]:
            pool = [p for p in ps if p["utt_id"] != t["utt_id"]]
            if not pool:
                continue
            chosen.append((rng.choice(pool), t))

    rng.shuffle(chosen)
    chosen = chosen[:100]
    utt_map = {}
    pairs = []
    for p, t in chosen:
        for u in (p, t):
            utt_map[u["utt_id"]] = {k: v for k, v in u.items() if k not in ("chapter_id", "duration")}
        pairs.append({"pair_id": t["utt_id"], "prompt_utt_id": p["utt_id"], "target_utt_id": t["utt_id"]})
    print(f"[bench] ls_test100: pairs={len(pairs)}, utts={len(utt_map)}")
    return {"utterances": utt_map, "pairs": pairs}


def main() -> None:
    OUT_MAN.mkdir(parents=True, exist_ok=True)
    OUT_BENCH.mkdir(parents=True, exist_ok=True)

    convert_manifest_to_original(ROOT / "runs/mimi-12hz/encoded-mimi-100h/dataset.json", OUT_MAN / "train_100h_orig.json")
    convert_manifest_to_original(ROOT / "runs/mimi-12hz/encoded-mimi-360h/dataset.json", OUT_MAN / "train_360h_orig.json")
    convert_manifest_to_original(ROOT / "runs/mimi-12hz/encoded-mimi-dev40/dataset.json", OUT_BENCH / "dev40_orig.json")

    dev_utts = scan_libritts_split(ROOT / "data/LibriTTS/dev-clean", "dev-clean")
    dev200 = build_libritts_pairs(dev_utts, 200, seed=42, min_hard=30)
    (OUT_BENCH / "dev200.json").write_text(json.dumps(dev200, indent=2, ensure_ascii=False), encoding="utf-8")

    test_utts = scan_libritts_split(ROOT / "data/LibriTTS/test-clean", "test-clean")
    test300 = build_libritts_pairs(test_utts, 300, seed=123, min_hard=60)
    (OUT_BENCH / "test300.json").write_text(json.dumps(test300, indent=2, ensure_ascii=False), encoding="utf-8")

    ls100 = build_librispeech_100(Path("/home/guozhengwei/datasets/LibriSpeech/test-clean"), seed=456)
    (OUT_BENCH / "ls_test100.json").write_text(json.dumps(ls100, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
