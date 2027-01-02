"""P0 Route A - Step A1 Data Prep (~100h speaker-disjoint from 100h + 360h + other500 + CG512 eval cache):
1. Builds `cache_eval_21b_zhat_cg512.pt` for dev200 (n=200, cfg=2.0) and ls_test100 (n=100, cfg=1.5)
   using StaticCUDAGraphDecoder(max_cache_len=512) with eager fallback if seq > 512.
2. Builds chunk-checkpointed `train_100h_cache.pt` (~85k utts / ~100h):
   - All eligible clean utts from train_100h + train_360h (44.57h)
   - Additional eligible utts from train_other500 until target hours (~100h) reached
   - Strict speaker-disjointness against dev200, test300, ls_test100_sentcase
   - Uses batched cond+uncond `frame_conditions` (~20.4 utts/s) for 2.1b z_tf extraction.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
import whisper

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
from tools.bench_compile_rtf import StaticCUDAGraphDecoder, generate_latents_cudagraph
from tools.run_p0_a0_0_oracle import load_wav_mono, make_s3_session

ROOT = Path.home() / "projects/cosyvoice2-speed"
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"


def build_cg512_eval_cache(lm_ckpt: Path, out_path: Path, max_dev: int, max_ls: int, device: torch.device) -> None:
    if out_path.exists():
        print(f"[A1-Prep] Loaded existing CG512 eval cache: {out_path}", flush=True)
        return
    t0 = time.perf_counter()
    print("[A1-Prep] Generating 2.1b AR z_hat via StaticCUDAGraphDecoder(max_cache_len=512)...", flush=True)
    model, tok = load_mot_lm_from_ckpt(lm_ckpt, MODEL_DIR, str(device), "fp32")
    cg_dec = StaticCUDAGraphDecoder(model.speech_decoder, max_cache_len=512, device=device, dtype=torch.float32)

    dev_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    ls_ds = json.loads((BENCH_DIR / "ls_test100_sentcase.json").read_text(encoding="utf-8"))

    def run_split(ds: dict, pairs: list[dict], lat_pt: Path, spk_pt: Path, cfg: float) -> dict:
        lats = torch.load(lat_pt, map_location="cpu", weights_only=True)["latents"]
        spks = torch.load(spk_pt, map_location="cpu", weights_only=True)
        out = {"z_hat": {}, "ar_sec": {}, "reason": {}, "eager_fallbacks": 0}
        # Warmup 2 steps so CUDAGraph capture isn't billed
        p0 = pairs[0]
        c0, u0 = tokenize_text_pair(tok, ds["utterances"][p0["prompt_utt_id"]]["text"], ds["utterances"][p0["target_utt_id"]]["text"], device)
        for _ in range(2):
            _ = generate_latents_cudagraph(
                model, cg_dec, c0, u0, lats[p0["prompt_utt_id"]].to(device=device, dtype=torch.float32),
                speaker_emb=spks[p0["prompt_utt_id"]].to(device=device, dtype=torch.float32),
                min_frames=4, max_frames=200, cfg_scale=cfg, nfe=4, noise_scale=0.5, sway_coef=-0.5,
                generator=torch.Generator(device=device).manual_seed(42),
            )
        torch.cuda.synchronize()
        for i, p in enumerate(pairs):
            pu, tu = ds["utterances"][p["prompt_utt_id"]], ds["utterances"][p["target_utt_id"]]
            cid, uid = tokenize_text_pair(tok, pu["text"], tu["text"], device)
            pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
            spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
            cond_tot = int(cid.shape[-1]) + int(pz.shape[0]) + 4
            gen = torch.Generator(device=device).manual_seed(42 + i)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            if cond_tot + 200 + 1 <= 512:
                gz, reason, _ = generate_latents_cudagraph(
                    model, cg_dec, cid, uid, pz, speaker_emb=spk,
                    min_frames=4, max_frames=200, cfg_scale=cfg, nfe=4, noise_scale=0.5, sway_coef=-0.5, generator=gen,
                )
            else:
                out["eager_fallbacks"] += 1
                gz, reason, _ = model.generate_latents(
                    cid, uid, pz, speaker_emb=spk,
                    min_frames=4, max_frames=200, cfg_scale=cfg, nfe=4, noise_scale=0.5, sway_coef=-0.5, generator=gen,
                )
            torch.cuda.synchronize()
            out["z_hat"][p["pair_id"]] = gz.cpu().to(torch.float16)
            out["ar_sec"][p["pair_id"]] = float(time.perf_counter() - ts)
            out["reason"][p["pair_id"]] = reason
        return out

    dev_zh = run_split(dev_ds, dev_ds["pairs"][:max_dev], BENCH_DIR / "latents_dev200_128d.pt", BENCH_DIR / "spk_dev200.pt", cfg=2.0)
    ls_zh = run_split(ls_ds, ls_ds["pairs"][:max_ls], BENCH_DIR / "latents_ls_test100_128d.pt", BENCH_DIR / "spk_ls_test100.pt", cfg=1.5)
    dev_dur = sum(v.shape[0] / 12.5 for v in dev_zh["z_hat"].values())
    ls_dur = sum(v.shape[0] / 12.5 for v in ls_zh["z_hat"].values())
    print(
        f"[A1-Prep CG512] dev AR+Flow RTF={sum(dev_zh['ar_sec'].values())/max(1e-6, dev_dur):.4f} (fallbacks={dev_zh['eager_fallbacks']}) | "
        f"ls AR+Flow RTF={sum(ls_zh['ar_sec'].values())/max(1e-6, ls_dur):.4f} (fallbacks={ls_zh['eager_fallbacks']}) ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    torch.save({"dev": dev_zh, "ls": ls_zh}, out_path)
    del cg_dec, model
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--target-hours", type=float, default=100.0)
    ap.add_argument("--max-utts", type=int, default=0)
    ap.add_argument("--chunk-size", type=int, default=10000)
    ap.add_argument("--max-dev", type=int, default=200)
    ap.add_argument("--max-ls", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. CG512 eval cache
    build_cg512_eval_cache(args.lm_ckpt, args.out_dir / "cache_eval_21b_zhat_cg512.pt", args.max_dev, args.max_ls, device)

    out_pt = args.out_dir / "train_100h_cache.pt"
    if out_pt.exists():
        print(f"[A1-Prep] Already exists: {out_pt}", flush=True)
        return

    # 2. Forbidden speakers & utterances
    forb_spks, forb_utts = set(), set()
    for bname in ("dev200.json", "test300.json", "ls_test100_sentcase.json"):
        bp = BENCH_DIR / bname
        if bp.exists():
            bd = json.loads(bp.read_text(encoding="utf-8"))
            for uid, u in bd["utterances"].items():
                forb_utts.add(uid)
                forb_spks.add(str(u.get("speaker_id", uid.split("_")[0])))

    spks = torch.load(ROOT / "runs/mot-v1/aux/train_511h/speaker_embeddings.pt", map_location="cpu", weights_only=True)

    def collect_split(mn: str, ln: str):
        ds = json.loads((ROOT / "runs/mot-v1/manifests" / mn).read_text(encoding="utf-8"))
        pkg = torch.load(ROOT / "runs/mimi-vae/latents-128d-v1" / ln, map_location="cpu", weights_only=True)
        lats = pkg["latents"]
        utts = ds["utterances"]
        rows = []
        seen = set()
        for p in ds["pairs"]:
            puid, tuid = p["prompt_utt_id"], p["target_utt_id"]
            if tuid in seen or puid in forb_utts or tuid in forb_utts:
                continue
            if puid not in lats or tuid not in lats or puid not in spks or tuid not in spks:
                continue
            pu, tu = utts.get(puid), utts.get(tuid)
            if pu is None or tu is None:
                continue
            pspk = str(pu.get("speaker_id", puid.split("_")[0]))
            tspk = str(tu.get("speaker_id", tuid.split("_")[0]))
            if pspk in forb_spks or tspk in forb_spks:
                continue
            pz_len = int(lats[puid].shape[0])
            tz_len = int(lats[tuid].shape[0])
            if 12 <= pz_len <= 200 and 12 <= tz_len <= 250:
                seen.add(tuid)
                rows.append((puid, tuid, pu["text"], tu["text"], tu["wav_path"], tspk, lats[puid], lats[tuid]))
        return rows, pkg["mean"].float(), pkg["std"].float()

    clean_100, lat_mean, lat_std = collect_split("train_100h_orig.json", "latents_100h.pt")
    clean_360, _, _ = collect_split("train_360h_orig.json", "latents_360h.pt")
    rng = random.Random(args.seed)
    clean_all = clean_100 + clean_360
    rng.shuffle(clean_all)

    chosen = []
    tot_frames = 0
    for r in clean_all:
        chosen.append(r)
        tot_frames += int(r[7].shape[0])
        if args.max_utts > 0 and len(chosen) >= args.max_utts:
            break

    cur_hours = tot_frames / 12.5 / 3600.0
    if (args.max_utts == 0 or len(chosen) < args.max_utts) and cur_hours < args.target_hours:
        other, _, _ = collect_split("train_other500_orig.json", "latents_other500.pt")
        rng.shuffle(other)
        for r in other:
            chosen.append(r)
            tot_frames += int(r[7].shape[0])
            cur_hours = tot_frames / 12.5 / 3600.0
            if args.max_utts > 0 and len(chosen) >= args.max_utts:
                break
            if args.max_utts == 0 and cur_hours >= args.target_hours:
                break

    spk_set = {r[5] for r in chosen}
    print(f"[A1-Prep] Selected {len(chosen)} speaker-disjoint utts across {len(spk_set)} speakers ({cur_hours:.2f}h) in {time.perf_counter()-t0:.1f}s", flush=True)

    chunk_dir = args.out_dir / "_prep_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = (len(chosen) + args.chunk_size - 1) // args.chunk_size
    missing_chunks = [ci for ci in range(n_chunks) if not (chunk_dir / f"chunk_{ci:04d}.pt").exists()]

    if missing_chunks:
        s3_sess = make_s3_session(CV2_DIR / "speech_tokenizer_v2.onnx")
        in0 = s3_sess.get_inputs()[0].name
        in1 = s3_sess.get_inputs()[1].name
        lm, tok = load_mot_lm_from_ckpt(args.lm_ckpt, MODEL_DIR, str(device), "fp32")
        lm.eval()

        for ci in missing_chunks:
            c_rows = chosen[ci * args.chunk_size : (ci + 1) * args.chunk_size]
            tc = time.perf_counter()
            z_gt_m, z_tf_m, s3_m, mel_m, spk_m, spkid_m = {}, {}, {}, {}, {}, {}
            uids_c = []
            with torch.inference_mode():
                for idx, (puid, tuid, ptxt, ttxt, wav_p, tspk, pz_cpu, tz_cpu) in enumerate(c_rows, 1):
                    w24 = load_wav_mono(wav_p, 24000)
                    w16 = torchaudio.functional.resample(w24, 24000, 16000)
                    if w16.shape[1] > 16000 * 30:
                        w16 = w16[:, : 16000 * 30]
                    feat = whisper.log_mel_spectrogram(w16, n_mels=128)
                    s3_np = s3_sess.run(None, {in0: feat.numpy(), in1: np.array([feat.shape[2]], dtype=np.int32)})[0].flatten()
                    s3_m[tuid] = torch.from_numpy(s3_np.astype(np.int16))
                    mel_m[tuid] = extract_cosyvoice2_mel(w24.to(device))[0].transpose(0, 1).cpu().to(torch.float16)

                    cid, uid = tokenize_text_pair(tok, ptxt, ttxt, device)
                    pz = pz_cpu.to(device=device, dtype=torch.float32)
                    tz = tz_cpu.to(device=device, dtype=torch.float32)
                    pspk = spks[puid].to(device=device, dtype=torch.float32)
                    pl = torch.tensor([pz.shape[0]], device=device, dtype=torch.long)
                    tl = torch.tensor([tz.shape[0]], device=device, dtype=torch.long)

                    both = lm.frame_conditions(
                        (cid, cid), (uid, uid),
                        pz.unsqueeze(0).expand(2, -1, -1), pl.expand(2),
                        tz.unsqueeze(0).expand(2, -1, -1), tl.expand(2),
                        speaker_emb=pspk.unsqueeze(0).expand(2, -1),
                        drop_text_flags=[False, True], apply_hist_noise=False,
                    )["condition"]
                    T = tz.shape[0]
                    p_kv = lm.flow_head.encode_prompt_kv(lm.norm_z(pz).unsqueeze(0), None)
                    gen = torch.Generator(device=device).manual_seed(args.seed + ci * 100000 + idx)
                    zn = lm.flow_head.sample_with_prompt(
                        both[:T], both[T:], p_kv,
                        cfg_scale=2.0, nfe=4, noise_scale=0.5, sway_coef=-0.5, generator=gen,
                    )
                    z_tf_m[tuid] = lm.denorm_z(zn).cpu().to(torch.float16)
                    z_gt_m[tuid] = tz_cpu.to(torch.float16)
                    spk_m[tuid] = spks[tuid].to(torch.float16)
                    spkid_m[tuid] = tspk
                    uids_c.append(tuid)
                    if idx % 2000 == 0 or idx == len(c_rows):
                        print(f"  [Chunk {ci+1}/{n_chunks}] {idx}/{len(c_rows)} ({time.perf_counter()-tc:.1f}s)", flush=True)

            torch.save({
                "uids": uids_c, "spk_ids": spkid_m,
                "z_gt": z_gt_m, "z_tf": z_tf_m,
                "s3_tok": s3_m, "mel_80": mel_m, "spk_192": spk_m,
            }, chunk_dir / f"chunk_{ci:04d}.pt")
            del z_gt_m, z_tf_m, s3_m, mel_m, spk_m, spkid_m
            gc.collect()

        del s3_sess, lm
        torch.cuda.empty_cache()

    print("[A1-Prep] Merging chunks...", flush=True)
    # Free raw latent dicts before merging
    del chosen, clean_100, clean_360, clean_all, spks
    gc.collect()

    all_uids, all_spkids = [], {}
    all_zgt, all_ztf, all_s3, all_mel, all_spk = {}, {}, {}, {}, {}
    for ci in range(n_chunks):
        ck = torch.load(chunk_dir / f"chunk_{ci:04d}.pt", map_location="cpu", weights_only=True)
        all_uids.extend(ck["uids"])
        all_spkids.update(ck["spk_ids"])
        all_zgt.update(ck["z_gt"])
        all_ztf.update(ck["z_tf"])
        all_s3.update(ck["s3_tok"])
        all_mel.update(ck["mel_80"])
        all_spk.update(ck["spk_192"])
        del ck

    torch.save({
        "uids": all_uids,
        "spk_ids": all_spkids,
        "z_gt": all_zgt,
        "z_tf": all_ztf,
        "s3_tok": all_s3,
        "mel_80": all_mel,
        "spk_192": all_spk,
        "lat_mean": lat_mean,
        "lat_std": lat_std,
        "hours": round(cur_hours, 2),
        "n_speakers": len(spk_set),
    }, out_pt)
    shutil.rmtree(chunk_dir, ignore_errors=True)
    print(f"[A1-Prep] Saved {len(all_uids)} utts ({cur_hours:.2f}h) -> {out_pt} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
