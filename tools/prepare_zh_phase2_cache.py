"""Phase-2 Incremental Chinese Feature Extraction (ZH-B000003..014.tar) & Merge with Phase-1.

Extracts 128d MimiVAE-v1 GT mu + CAM++ 192d speaker embeddings for the 12 new Emilia-ZH shards
using chunk-resumable 5,000-utt checkpoints, then merges with data_phase1/ into data_phase2/:
  - latents_zh_phase2_128d.pt
  - spk_zh_phase2.pt
  - manifest_zh_phase2_train_pairs.json
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gc
import json
import random
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import torch
import torch.nn.functional as F

from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.prepare_zh_phase1_cache import (
    EMILIA_SHARD_DIR,
    EN_A1_CACHE,
    load_audio_24k_1d,
    prepare_emilia_phase1,
)
from tools.run_phase4_2_llm_probes import CV2_DIR, MIMI_DIR, ROOT, SR, VAE128_CKPT

EMILIA_MP3_DIR_P2 = Path("/home/guozhengwei/datasets/Emilia-ZH/clean_mp3_phase2")
P1_DIR = ROOT / "runs/mot-v2-bilingual/data_phase1"


def cpu_prefetch(u: dict, spk_ext: CampplusExtractor) -> dict | None:
    try:
        w24 = load_audio_24k_1d(u["wav_path"])
        if w24.numel() < int(1.5 * SR) or w24.numel() > int(12.0 * SR):
            return None
        pad_rem = (-w24.shape[0]) % 1920
        w_pad = F.pad(w24, (0, pad_rem)) if pad_rem > 0 else w24
        spk = spk_ext.extract_waveform(w24.unsqueeze(0), SR).float().reshape(-1).cpu()
        return {"u": u, "w_pad": w_pad, "spk": spk}
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v2-bilingual/data_phase2")
    ap.add_argument("--chunk-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")
        args.chunk_size = 5

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir = args.out_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    shards = [f"ZH-B{idx:06d}.tar" for idx in range(3, 15)]
    em_p2 = prepare_emilia_phase1(
        EMILIA_SHARD_DIR,
        EMILIA_MP3_DIR_P2,
        shards=shards,
        smoke=args.smoke,
    )
    print(f"[Phase-2] Target new Emilia utts={len(em_p2)} ({sum(x['duration'] for x in em_p2)/3600:.1f}h)", flush=True)

    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")

    n_chunks = (len(em_p2) + args.chunk_size - 1) // args.chunk_size
    for c_idx in range(n_chunks):
        c_path = chunk_dir / f"chunk_{c_idx:04d}.pt"
        if c_path.exists():
            print(f"  [chunk {c_idx+1}/{n_chunks}] Exists -> skip", flush=True)
            continue
        sub = em_p2[c_idx * args.chunk_size : (c_idx + 1) * args.chunk_size]
        z_map, spk_map, kept_utts = {}, {}, []
        t_c = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for item in ex.map(lambda x: cpu_prefetch(x, spk_ext), sub):
                if item is None:
                    continue
                u = item["u"]
                with torch.inference_mode():
                    mu = vae128.encode(item["w_pad"].unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu().to(torch.float16)
                z_map[u["utt_id"]] = mu
                spk_map[u["utt_id"]] = item["spk"]
                kept_utts.append(u)
        torch.save({"z_gt": z_map, "spk_192": spk_map, "utts": kept_utts}, c_path)
        dt = max(1e-3, time.perf_counter() - t_c)
        print(f"  [chunk {c_idx+1}/{n_chunks}] saved {len(kept_utts)}/{len(sub)} utts in {dt:.1f}s ({len(sub)/dt:.1f} utts/s)", flush=True)

    del vae128, spk_ext
    torch.cuda.empty_cache()

    if args.smoke:
        print(f"[SMOKE] Phase-2 extraction ok in {time.perf_counter()-t0:.1f}s", flush=True)
        return

    # Merge Phase-1 + Phase-2
    print("[Merge] Loading Phase-1 caches & chunks...", flush=True)
    en_meta = torch.load(EN_A1_CACHE, map_location="cpu", weights_only=True)
    lat_mean = en_meta["lat_mean"].clone().float()
    lat_std = en_meta["lat_std"].clone().float()
    del en_meta

    p1_lats = torch.load(P1_DIR / "latents_zh_phase1_128d.pt", map_location="cpu", weights_only=True)["latents"]
    p1_spk = torch.load(P1_DIR / "spk_zh_phase1.pt", map_location="cpu", weights_only=True)
    p1_man = json.loads((P1_DIR / "manifest_zh_phase1_train.json").read_text(encoding="utf-8"))
    all_utts: dict[str, dict] = dict(p1_man["utterances"])
    all_lats: dict[str, torch.Tensor] = dict(p1_lats)
    all_spk: dict[str, torch.Tensor] = dict(p1_spk)
    del p1_lats, p1_spk, p1_man
    gc.collect()

    for c_path in sorted(chunk_dir.glob("chunk_*.pt")):
        ck = torch.load(c_path, map_location="cpu", weights_only=False)
        for u in ck["utts"]:
            uid = u["utt_id"]
            all_utts[uid] = u
            all_lats[uid] = ck["z_gt"][uid]
            all_spk[uid] = ck["spk_192"][uid]

    by_spk = collections.defaultdict(list)
    for uid, u in all_utts.items():
        if uid in all_lats and uid in all_spk:
            by_spk[u["speaker_id"]].append(uid)

    rng = random.Random(args.seed)
    pairs = []
    p_idx = 0
    for sid, uids in sorted(by_spk.items()):
        if len(uids) < 2:
            continue
        shuf = list(uids)
        rng.shuffle(shuf)
        for i, t_uid in enumerate(uids):
            p_uid = shuf[i]
            if p_uid == t_uid:
                p_uid = shuf[(i + 1) % len(shuf)]
            pairs.append({
                "pair_id": f"zh2_{p_idx:06d}",
                "prompt_utt_id": p_uid,
                "target_utt_id": t_uid,
                "speaker_id": sid,
            })
            p_idx += 1

    total_frames = sum(int(v.shape[0]) for v in all_lats.values())
    total_hours = sum(float(all_utts[u]["duration"]) for u in all_lats if u in all_utts) / 3600.0
    torch.save({
        "vae_checkpoint": str(VAE128_CKPT),
        "latent_dim": 128,
        "frame_rate": 12.5,
        "total_frames": total_frames,
        "mean": lat_mean,
        "std": lat_std,
        "latents": all_lats,
    }, args.out_dir / "latents_zh_phase2_128d.pt")
    torch.save(all_spk, args.out_dir / "spk_zh_phase2.pt")
    man_out = {
        "name": "zh_phase2_train_pairs",
        "n_utterances": len(all_utts),
        "n_pairs": len(pairs),
        "n_speakers": len(by_spk),
        "hours": round(total_hours, 2),
        "utterances": all_utts,
        "pairs": pairs,
    }
    (args.out_dir / "manifest_zh_phase2_train_pairs.json").write_text(json.dumps(man_out, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Phase-2 ZH Ready: {len(all_utts)} utts ({total_hours:.2f}h), {len(pairs)} pairs, {len(by_spk)} spks in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
