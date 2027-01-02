"""Step 5.1b: Prepare Phase-1 Chinese Bilingual Data (~150h LM + 100h A1 + Sealed Speaker-Disjoint dev_zh200).

Outputs in --out-dir (default: runs/mot-v2-bilingual/data_phase1):
  1. dev_zh200.json                : 200 pairs across 20 strictly test_only AISHELL-3 speakers (0 overlap w/ train!)
  2. dev_zh200_cache.pt            : z_gt (128d fp16), s3_tok (int16), mel_80 (fp16), spk_192 (fp32)
  3. manifest_zh_phase1_train.json : ~150h clean ZH utterances (AISHELL-3 train 174 spks + Emilia-ZH 3 shards 2520 spks)
  4. latents_zh_phase1_128d.pt     : 128d MimiVAE-v1 GT mu for ALL ~150h (ready for Step 5.3 Bilingual LM)
  5. spk_zh_phase1.pt              : CAM++ 192d embeddings for ALL ~150h
  6. zh_a1_100h_cache.pt           : 100h balanced ZH A1 cache (50h AISHELL-3 + 50h Emilia-ZH) matching train_100h_cache.pt
                                     exact schema (z_gt, s3_tok, mel_80, spk_192, uids, spk_ids, lat_mean, lat_std, hours)

Hard Invariants:
  - Strictly speaker-disjoint: train_spks & (dev_zh200_spks | sealed_test_zh_spks) == empty set!
  - Reuses locked Mimi-128d-v1 + locked English lat_mean/lat_std (100% compatible with 511h English cache).
  - Chunk-checkpointed every 5,000 utterances for crash-resumable execution.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import random
import shutil
import sys
import tarfile
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import whisper

from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.utils.speaker_utils import CampplusExtractor
import concurrent.futures
import onnxruntime as ort


def make_fast_s3_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.log_severity_level = 3
    providers = [
        ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
        "CPUExecutionProvider",
    ]
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
from tools.run_phase4_2_llm_probes import CV2_DIR, MIMI_DIR, ROOT, SR, VAE128_CKPT
from tools.run_zh_q1q2_gate import parse_aishell3_content_line

AISHELL3_ROOT = Path("/home/guozhengwei/datasets/AISHELL-3-full/aishell3")
EMILIA_SHARD_DIR = Path("/home/guozhengwei/datasets/Emilia-ZH/shards")
EMILIA_MP3_DIR = Path("/home/guozhengwei/datasets/Emilia-ZH/clean_mp3_phase1")
EN_A1_CACHE = ROOT / "runs/mot-v1/p0_a1_100h/train_100h_cache.pt"


def load_audio_24k_1d(path: str | Path) -> torch.Tensor:
    """Fast soundfile loader supporting both .wav and .mp3 -> mono float32 tensor @ 24 kHz."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    w = torch.from_numpy(np.ascontiguousarray(data))
    if sr != SR:
        w = torchaudio.functional.resample(w.unsqueeze(0), sr, SR).squeeze(0)
    return w


def build_aishell3_splits(a3_root: Path, smoke: bool = False) -> tuple[list[dict], dict, set[str]]:
    """Builds strict speaker-disjoint AISHELL-3 train list (174 spks) and dev_zh200 (20 test_only spks)."""
    tr_spks = sorted([d.name for d in (a3_root / "train/wav").iterdir() if d.is_dir()])
    te_spks = sorted([d.name for d in (a3_root / "test/wav").iterdir() if d.is_dir()])
    tr_set = set(tr_spks)
    test_only_spks = sorted(set(te_spks) - tr_set)
    assert len(tr_set & set(test_only_spks)) == 0
    assert len(test_only_spks) >= 40, f"Expected >=40 test_only speakers, got {len(test_only_spks)}"

    # Hold out first 20 test_only speakers for dev_zh200, remaining 24 sealed for test_zh (NEVER in train!)
    dev_spks = test_only_spks[:20]
    sealed_test_spks = set(test_only_spks[20:])
    held_out_all = set(test_only_spks)

    def read_content(path: Path) -> dict[str, str]:
        mp = {}
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            p = parse_aishell3_content_line(line)
            if p is not None:
                mp[p[0]] = p[1]
        return mp

    tr_txt = read_content(a3_root / "train/content.txt")
    te_txt = read_content(a3_root / "test/content.txt")

    # 1. Build dev_zh200 from 20 strictly test_only speakers (10 pairs/speaker = 200 pairs)
    dev_utts: dict[str, dict] = {}
    dev_pairs: list[dict] = []
    n_dev_spks = 2 if smoke else len(dev_spks)
    pairs_per_spk = 2 if smoke else 10
    for sid in dev_spks[:n_dev_spks]:
        cands = []
        for wp in sorted((a3_root / "test/wav" / sid).glob("*.wav")):
            uid = wp.stem
            txt = te_txt.get(uid, "")
            if not (8 <= len(txt) <= 28):
                continue
            try:
                dur = float(sf.info(str(wp)).duration)
            except Exception:
                continue
            if 2.2 <= dur <= 8.5:
                cands.append({
                    "utt_id": f"a3_{uid}",
                    "raw_utt_id": uid,
                    "speaker_id": f"a3_{sid}",
                    "text": txt,
                    "wav_path": str(wp),
                    "duration": round(dur, 3),
                    "source": "aishell3_dev",
                })
        # Pick 1 prompt + pairs_per_spk targets (or spread pairs across speaker)
        assert len(cands) >= pairs_per_spk + 2, f"Not enough dev cands for {sid}: {len(cands)}"
        step = max(1, len(cands) // (pairs_per_spk + 2))
        picked = cands[::step][: pairs_per_spk + 2]
        # Use 2 distinct prompts alternating across the 10 targets for variety
        prompts = picked[:2]
        targets = picked[2 : 2 + pairs_per_spk]
        for u in prompts + targets:
            dev_utts[u["utt_id"]] = u
        for j, tu in enumerate(targets):
            pu = prompts[j % len(prompts)]
            dev_pairs.append({
                "pair_id": f"zhdev_{len(dev_pairs):03d}",
                "prompt_utt_id": pu["utt_id"],
                "target_utt_id": tu["utt_id"],
                "speaker_id": tu["speaker_id"],
            })

    dev_ds = {
        "name": "dev_zh200",
        "n_pairs": len(dev_pairs),
        "n_speakers": len({p["speaker_id"] for p in dev_pairs}),
        "dev_speakers": dev_spks[:n_dev_spks],
        "sealed_test_speakers": sorted(sealed_test_spks),
        "utterances": dev_utts,
        "pairs": dev_pairs,
    }

    # 2. Build AISHELL-3 train utterances (strictly from the 174 train speakers)
    a3_train: list[dict] = []
    tr_spks_use = tr_spks[:3] if smoke else tr_spks
    for sid in tr_spks_use:
        assert sid not in held_out_all
        spk_items = []
        for wp in sorted((a3_root / "train/wav" / sid).glob("*.wav")):
            uid = wp.stem
            txt = tr_txt.get(uid, "")
            if len(txt) < 4:
                continue
            try:
                dur = float(sf.info(str(wp)).duration)
            except Exception:
                continue
            if 1.8 <= dur <= 9.5:
                spk_items.append({
                    "utt_id": f"a3_{uid}",
                    "speaker_id": f"a3_{sid}",
                    "text": txt,
                    "wav_path": str(wp),
                    "duration": round(dur, 3),
                    "source": "aishell3_train",
                    "dnsmos": 4.0,
                })
                if smoke and len(spk_items) >= 4:
                    break
        if len(spk_items) >= 2:
            a3_train.extend(spk_items)

    return a3_train, dev_ds, {f"a3_{s}" for s in held_out_all}


def prepare_emilia_phase1(
    shard_dir: Path,
    mp3_dir: Path,
    *,
    shards: list[str],
    min_dnsmos: float = 3.2,
    min_dur: float = 1.8,
    max_dur: float = 10.0,
    smoke: bool = False,
) -> list[dict]:
    """Filters Emilia-ZH tar shards (DNSMOS>=3.2, 1.8-10s, spk>=2) and extracts clean mp3 files once."""
    mp3_dir.mkdir(parents=True, exist_ok=True)
    idx_file = mp3_dir / ("emilia_index_smoke.json" if smoke else "emilia_index_phase1.json")
    if idx_file.exists() and not smoke:
        items = json.loads(idx_file.read_text(encoding="utf-8"))
        print(f"[Emilia] Loaded existing clean index: {len(items)} utts ({sum(x['duration'] for x in items)/3600:.1f}h)", flush=True)
        return items

    t0 = time.perf_counter()
    raw_meta: dict[str, tuple[str, dict]] = {}  # id -> (shard_name, meta)
    spk_cnt = collections.Counter()
    use_shards = shards[:1] if smoke else shards

    for sname in use_shards:
        spath = shard_dir / sname
        with tarfile.open(spath, "r") as tf:
            for m in tf:
                if not m.name.endswith(".json"):
                    continue
                d = json.loads(tf.extractfile(m).read().decode("utf-8"))
                dur = float(d.get("duration", 0.0))
                txt = str(d.get("text", "")).strip()
                dns = float(d.get("dnsmos", 0.0))
                if d.get("language") == "zh" and min_dur <= dur <= max_dur and dns >= min_dnsmos and len(txt) >= 4:
                    uid = str(d["id"])
                    spk = str(d["speaker"])
                    raw_meta[uid] = (sname, d)
                    spk_cnt[spk] += 1
                    if smoke and len(raw_meta) >= 60:
                        break

    elig_ids = {uid for uid, (_, d) in raw_meta.items() if spk_cnt[str(d["speaker"])] >= 2}
    if smoke:
        # Take up to 10 items from speakers with >=2 utts
        kept = []
        for uid in sorted(elig_ids):
            kept.append(uid)
            if len(kept) >= 10:
                break
        elig_ids = set(kept)

    print(f"[Emilia] Scanned {len(use_shards)} shards in {time.perf_counter()-t0:.1f}s -> {len(elig_ids)} clean utts to extract", flush=True)

    # Extract only eligible mp3 files (skip if already extracted)
    items: list[dict] = []
    extracted_n = 0
    for sname in use_shards:
        spath = shard_dir / sname
        shard_sub = mp3_dir / spath.stem
        shard_sub.mkdir(parents=True, exist_ok=True)
        with tarfile.open(spath, "r") as tf:
            for m in tf:
                if not m.name.endswith(".mp3"):
                    continue
                uid = Path(m.name).stem
                if uid not in elig_ids:
                    continue
                _, d = raw_meta[uid]
                dst = shard_sub / f"{uid}.mp3"
                if not dst.exists() or dst.stat().st_size < 1000:
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    dst.write_bytes(fobj.read())
                extracted_n += 1
                items.append({
                    "utt_id": f"em_{uid}",
                    "speaker_id": f"em_{d['speaker']}",
                    "text": str(d["text"]).strip(),
                    "wav_path": str(dst),
                    "duration": round(float(d["duration"]), 3),
                    "source": "emilia_zh",
                    "dnsmos": round(float(d["dnsmos"]), 4),
                })
                if extracted_n % 15000 == 0:
                    print(f"  [Emilia extract] {extracted_n}/{len(elig_ids)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    items.sort(key=lambda x: x["utt_id"])
    idx_file.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print(f"[Emilia] Ready: {len(items)} utts ({sum(x['duration'] for x in items)/3600:.1f}h) in {time.perf_counter()-t0:.1f}s", flush=True)
    return items


@torch.inference_mode()
def extract_single_item(
    u: dict,
    vae128,
    spk_ext: CampplusExtractor,
    s3_sess,
    device: torch.device,
    need_a1: bool,
) -> dict | None:
    try:
        w24 = load_audio_24k_1d(u["wav_path"])
        if w24.numel() < int(1.5 * SR) or w24.numel() > int(12.0 * SR):
            return None
        pad_rem = (-w24.shape[0]) % 1920
        w_pad = F.pad(w24, (0, pad_rem)) if pad_rem > 0 else w24
        mu = vae128.encode(w_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu().to(torch.float16)
        spk = spk_ext.extract_waveform(w24.unsqueeze(0), SR).float().reshape(-1).cpu()
        res = {"z_gt": mu, "spk_192": spk}
        if need_a1:
            w16 = torchaudio.functional.resample(w24.unsqueeze(0), SR, 16000)
            if w16.shape[1] > 16000 * 30:
                w16 = w16[:, : 16000 * 30]
            feat = whisper.log_mel_spectrogram(w16, n_mels=128)
            in0, in1 = s3_sess.get_inputs()[0].name, s3_sess.get_inputs()[1].name
            s3 = s3_sess.run(None, {in0: feat.numpy(), in1: np.array([feat.shape[2]], dtype=np.int32)})[0].flatten()
            mel = extract_cosyvoice2_mel(w24.unsqueeze(0).to(device))[0].transpose(0, 1).cpu().to(torch.float16)
            res["s3_tok"] = torch.from_numpy(s3.astype(np.int16))
            res["mel_80"] = mel
        return res
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v2-bilingual/data_phase1")
    ap.add_argument("--a1-target-hours-per-src", type=float, default=50.0, help="50h AISHELL-3 + 50h Emilia-ZH = 100h ZH A1 cache")
    ap.add_argument("--chunk-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir = args.out_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # Load locked English lat_mean / lat_std so bilingual A1 shares identical latent normalization
    en_meta = torch.load(EN_A1_CACHE, map_location="cpu", weights_only=True)
    lat_mean = en_meta["lat_mean"].clone()
    lat_std = en_meta["lat_std"].clone()
    del en_meta
    gc.collect()

    # 1. Build manifests (AISHELL-3 strict disjoint + Emilia-ZH 3 shards)
    a3_train, dev_ds, held_out_a3_spks = build_aishell3_splits(AISHELL3_ROOT, smoke=args.smoke)
    em_train = prepare_emilia_phase1(
        EMILIA_SHARD_DIR, EMILIA_MP3_DIR,
        shards=["ZH-B000000.tar", "ZH-B000001.tar", "ZH-B000002.tar"],
        smoke=args.smoke,
    )

    all_train = a3_train + em_train
    train_spks = {u["speaker_id"] for u in all_train}
    assert len(train_spks & held_out_a3_spks) == 0, "SPEAKER LEAKAGE BETWEEN TRAIN AND HELD-OUT AISHELL-3!"

    a3_h = sum(u["duration"] for u in a3_train) / 3600.0
    em_h = sum(u["duration"] for u in em_train) / 3600.0
    print(f"[Manifest] Disjoint PASSED (0 overlap w/ 44 test_only spks)! "
          f"AISHELL-3 train={len(a3_train)} ({a3_h:.1f}h) + Emilia-ZH={len(em_train)} ({em_h:.1f}h) = {len(all_train)} ({a3_h+em_h:.1f}h, {len(train_spks)} spks) | "
          f"dev_zh200={dev_ds['n_pairs']} pairs ({dev_ds['n_speakers']} spks)", flush=True)

    # Select balanced 100h ZH A1 subset: ~50h AISHELL-3 + ~50h Emilia-ZH (deterministic shuffle)
    rng = random.Random(args.seed)
    a1_uids_set: set[str] = set()
    for src_list, tag in [(a3_train, "aishell3"), (em_train, "emilia")]:
        shuf = list(src_list)
        rng.shuffle(shuf)
        acc_s = 0.0
        target_s = (60.0 if args.smoke else args.a1_target_hours_per_src * 3600.0)
        for u in shuf:
            a1_uids_set.add(u["utt_id"])
            acc_s += u["duration"]
            if acc_s >= target_s:
                break
        print(f"  [A1 subset {tag}] selected {sum(1 for u in src_list if u['utt_id'] in a1_uids_set)} utts ({acc_s/3600:.2f}h)", flush=True)

    (args.out_dir / "dev_zh200.json").write_text(json.dumps(dev_ds, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Load locked Mimi-128d-v1 + CAM++ + S3 tokenizer
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    s3_sess = make_fast_s3_session(CV2_DIR / "speech_tokenizer_v2.onnx")

    # 3. Extract dev_zh200_cache.pt (all unique utterances in dev_zh200 get full z_gt + s3 + mel + spk)
    dev_cache_path = args.out_dir / "dev_zh200_cache.pt"
    dev_c = {"z_gt": {}, "s3_tok": {}, "mel_80": {}, "spk_192": {}, "lat_mean": lat_mean, "lat_std": lat_std}
    for uid, u in sorted(dev_ds["utterances"].items()):
        r = extract_single_item(u, vae128, spk_ext, s3_sess, device, need_a1=True)
        assert r is not None, f"Failed to extract dev_zh utt {uid}"
        for k in ("z_gt", "s3_tok", "mel_80", "spk_192"):
            dev_c[k][uid] = r[k]
    torch.save(dev_c, dev_cache_path)
    print(f"[Dev Cache] Saved {len(dev_c['z_gt'])} unique dev_zh200 utts -> {dev_cache_path}", flush=True)

    # 4. Chunk-checkpointed extraction over all Phase-1 ZH training utterances
    n_tot = len(all_train)
    n_chunks = (n_tot + args.chunk_size - 1) // args.chunk_size
    for ci in range(n_chunks):
        cpath = chunk_dir / f"chunk_{ci:03d}.pt"
        if cpath.exists() and not args.smoke:
            print(f"  [Chunk {ci+1}/{n_chunks}] Exists, skipping: {cpath.name}", flush=True)
            continue
        sub = all_train[ci * args.chunk_size : (ci + 1) * args.chunk_size]
        tc0 = time.perf_counter()
        c_lat, c_spk, c_s3, c_mel, c_ok_meta = {}, {}, {}, {}, []
        def _cpu_prep(u_item: dict):
            uid_i = u_item["utt_id"]
            need_i = (uid_i in a1_uids_set)
            try:
                w24 = load_audio_24k_1d(u_item["wav_path"])
                if w24.numel() < int(1.5 * SR) or w24.numel() > int(12.0 * SR):
                    return None
                spk = spk_ext.extract_waveform(w24.unsqueeze(0), SR).float().reshape(-1).cpu()
                feat_np = None
                if need_i:
                    w16 = torchaudio.functional.resample(w24.unsqueeze(0), SR, 16000)
                    if w16.shape[1] > 16000 * 30:
                        w16 = w16[:, : 16000 * 30]
                    feat_np = whisper.log_mel_spectrogram(w16, n_mels=128).numpy()
                return (u_item, need_i, w24, spk, feat_np)
            except Exception:
                return None

        in0, in1 = s3_sess.get_inputs()[0].name, s3_sess.get_inputs()[1].name
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            with torch.inference_mode():
                for prep in ex.map(_cpu_prep, sub, chunksize=8):
                    if prep is None:
                        continue
                    u, need_a1, w24, spk, feat_np = prep
                    uid = u["utt_id"]
                    pad_rem = (-w24.shape[0]) % 1920
                    w_pad = F.pad(w24, (0, pad_rem)) if pad_rem > 0 else w24
                    w_gpu = w24.unsqueeze(0).to(device)
                    mu = vae128.encode(w_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu().to(torch.float16)
                    c_lat[uid] = mu
                    c_spk[uid] = spk
                    if need_a1:
                        s3 = s3_sess.run(None, {in0: feat_np, in1: np.array([feat_np.shape[2]], dtype=np.int32)})[0].flatten()
                        mel = extract_cosyvoice2_mel(w_gpu)[0].transpose(0, 1).cpu().to(torch.float16)
                        c_s3[uid] = torch.from_numpy(s3.astype(np.int16))
                        c_mel[uid] = mel
                    c_ok_meta.append(u)
        torch.save({"lat": c_lat, "spk": c_spk, "s3": c_s3, "mel": c_mel, "meta": c_ok_meta}, cpath)
        dt = time.perf_counter() - tc0
        print(f"  [Chunk {ci+1:2d}/{n_chunks}] {len(c_ok_meta)}/{len(sub)} ok (a1={len(c_s3)}) in {dt:.1f}s ({len(sub)/max(dt,1e-3):.1f} utt/s)", flush=True)

    # 5. Merge chunks into final clean artifacts for BOTH Step 5.2 (Bilingual A1) and Step 5.3 (Bilingual LM)
    all_lat, all_spk = {}, {}
    a1_zgt, a1_s3, a1_mel, a1_spk, a1_spkids = {}, {}, {}, {}, {}
    manifest_utts = {}
    a1_sec = 0.0
    tot_frames = 0

    for ci in range(n_chunks):
        ck = torch.load(chunk_dir / f"chunk_{ci:03d}.pt", map_location="cpu", weights_only=False)
        for u in ck["meta"]:
            uid = u["utt_id"]
            manifest_utts[uid] = u
            all_lat[uid] = ck["lat"][uid]
            all_spk[uid] = ck["spk"][uid]
            tot_frames += int(ck["lat"][uid].shape[0])
            if uid in ck["s3"]:
                a1_zgt[uid] = ck["lat"][uid]
                a1_s3[uid] = ck["s3"][uid]
                a1_mel[uid] = ck["mel"][uid]
                a1_spk[uid] = ck["spk"][uid]
                a1_spkids[uid] = u["speaker_id"]
                a1_sec += u["duration"]
        del ck
        gc.collect()

    tot_h = sum(u["duration"] for u in manifest_utts.values()) / 3600.0
    (args.out_dir / "manifest_zh_phase1_train.json").write_text(
        json.dumps({
            "name": "zh_phase1_train",
            "n_utterances": len(manifest_utts),
            "n_speakers": len({u["speaker_id"] for u in manifest_utts.values()}),
            "hours": round(tot_h, 2),
            "utterances": manifest_utts,
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    torch.save({
        "vae_checkpoint": str(VAE128_CKPT),
        "latent_dim": 128,
        "frame_rate": 12.5,
        "total_frames": tot_frames,
        "latents": all_lat,
    }, args.out_dir / "latents_zh_phase1_128d.pt")
    torch.save(all_spk, args.out_dir / "spk_zh_phase1.pt")

    torch.save({
        "hours": round(a1_sec / 3600.0, 2),
        "uids": sorted(a1_zgt.keys()),
        "spk_ids": a1_spkids,
        "lat_mean": lat_mean,
        "lat_std": lat_std,
        "z_gt": a1_zgt,
        "s3_tok": a1_s3,
        "mel_80": a1_mel,
        "spk_192": a1_spk,
    }, args.out_dir / "zh_a1_100h_cache.pt")

    print(f"\n[Step 5.1b COMPLETE in {time.perf_counter()-t0:.1f}s]", flush=True)
    print(f"  LM Pool : {len(all_lat)} utts ({tot_h:.2f}h, {tot_frames} frames) -> latents_zh_phase1_128d.pt + spk_zh_phase1.pt", flush=True)
    print(f"  A1 Cache: {len(a1_zgt)} utts ({a1_sec/3600:.2f}h) -> zh_a1_100h_cache.pt", flush=True)
    print(f"  Dev Set : {dev_ds['n_pairs']} pairs ({dev_ds['n_speakers']} unseen AISHELL-3 spks) -> dev_zh200.json + dev_zh200_cache.pt", flush=True)


if __name__ == "__main__":
    main()
