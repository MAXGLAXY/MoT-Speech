"""P0 Route A - Step A0-1 Data Prep (~15h / 8,000 speaker-disjoint utterances from train-clean-100):
Extracts & caches:
  - z_gt   : 128d GT mu (12.5Hz, fp16)
  - z_tf   : REAL 2.1b best.pt teacher-forced latent (cfg=2.0, nfe=4, ns=0.5, 12.5Hz, fp16)
  - s3_tok : CosyVoice2 S3Token (speech_tokenizer_v2.onnx on GPU 1, 25Hz, int16)
  - mel_80 : CosyVoice2 24kHz 80-bin log-Mel (50Hz, fp16)
  - spk_192: CAM++ 192d speaker embedding (fp16)
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
import whisper

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
from tools.run_p0_a0_0_oracle import load_wav_mono, make_s3_session

ROOT = Path.home() / "projects/cosyvoice2-speed"
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, required=True)
    ap.add_argument("--out-pt", type=Path, required=True)
    ap.add_argument("--max-utts", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.out_pt.exists():
        print(f"[A0-Prep] Already exists: {args.out_pt}", flush=True)
        return

    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    # 1. Strict forbidden speaker & utterance sets (dev200, test300, ls_test100)
    forb_spks, forb_utts = set(), set()
    for bname in ("dev200.json", "test300.json", "ls_test100_sentcase.json"):
        bp = BENCH_DIR / bname
        if bp.exists():
            bd = json.loads(bp.read_text(encoding="utf-8"))
            for uid, u in bd["utterances"].items():
                forb_utts.add(uid)
                forb_spks.add(str(u.get("speaker_id", uid.split("_")[0])))

    # 2. Load train_100h_orig + 128d latents + CAM++ spk
    tr_ds = json.loads((ROOT / "runs/mot-v1/manifests/train_100h_orig.json").read_text(encoding="utf-8"))
    utts = tr_ds["utterances"]
    pairs = list(tr_ds["pairs"])
    lat_pkg = torch.load(ROOT / "runs/mimi-vae/latents-128d-v1/latents_100h.pt", map_location="cpu", weights_only=True)
    lats = lat_pkg["latents"]
    lat_mean = lat_pkg["mean"].float()
    lat_std = lat_pkg["std"].float()
    spks = torch.load(ROOT / "runs/mot-v1/aux/train_511h/speaker_embeddings.pt", map_location="cpu", weights_only=True)

    # 3. Select strictly speaker-disjoint pairs (1.5s - 12s target & prompt, unique target_utt_id)
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    chosen = []
    seen_tuid, spk_set = set(), set()
    tot_frames = 0
    for p in pairs:
        puid, tuid = p["prompt_utt_id"], p["target_utt_id"]
        if tuid in seen_tuid or puid in forb_utts or tuid in forb_utts:
            continue
        pu, tu = utts.get(puid), utts.get(tuid)
        if pu is None or tu is None:
            continue
        pspk = str(pu.get("speaker_id", puid.split("_")[0]))
        tspk = str(tu.get("speaker_id", tuid.split("_")[0]))
        if pspk in forb_spks or tspk in forb_spks:
            continue
        if puid not in lats or tuid not in lats or puid not in spks or tuid not in spks:
            continue
        pz_len = int(lats[puid].shape[0])
        tz_len = int(lats[tuid].shape[0])
        if pz_len < 18 or pz_len > 150 or tz_len < 18 or tz_len > 150:
            continue
        seen_tuid.add(tuid)
        spk_set.add(tspk)
        tot_frames += tz_len
        chosen.append(p)
        if len(chosen) >= args.max_utts:
            break

    hours = tot_frames / 12.5 / 3600.0
    print(f"[A0-Prep] Selected {len(chosen)} speaker-disjoint utts across {len(spk_set)} speakers ({hours:.2f}h) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 4. Extract S3Token (GPU ORT) + 80-bin Mel (GPU)
    s3_sess = make_s3_session(CV2_DIR / "speech_tokenizer_v2.onnx")
    in0 = s3_sess.get_inputs()[0].name
    in1 = s3_sess.get_inputs()[1].name
    s3_map, mel_map = {}, {}
    t_s3 = time.perf_counter()
    for idx, p in enumerate(chosen, 1):
        tuid = p["target_utt_id"]
        w24 = load_wav_mono(utts[tuid]["wav_path"], 24000)
        w16 = torchaudio.functional.resample(w24, 24000, 16000)
        if w16.shape[1] > 16000 * 30:
            w16 = w16[:, : 16000 * 30]
        feat = whisper.log_mel_spectrogram(w16, n_mels=128)
        tok = s3_sess.run(None, {in0: feat.numpy(), in1: np.array([feat.shape[2]], dtype=np.int32)})[0].flatten()
        s3_map[tuid] = torch.from_numpy(tok.astype(np.int16))
        with torch.inference_mode():
            mel_map[tuid] = extract_cosyvoice2_mel(w24.to(device))[0].transpose(0, 1).cpu().to(torch.float16)
        if idx % 1000 == 0 or idx == len(chosen):
            print(f"  [S3+Mel] {idx}/{len(chosen)} ({time.perf_counter()-t_s3:.1f}s)", flush=True)
    del s3_sess
    torch.cuda.empty_cache()

    # 5. Extract REAL 2.1b teacher-forced z_tf (cfg=2.0, nfe=4, ns=0.5)
    print("[A0-Prep] Extracting REAL 2.1b teacher-forced z_tf (cfg=2.0, nfe=4, ns=0.5)...", flush=True)
    lm, tok = load_mot_lm_from_ckpt(args.lm_ckpt, MODEL_DIR, str(device), "fp32")
    lm.eval()
    z_gt_map, z_tf_map, spk_map, spk_id_map = {}, {}, {}, {}
    t_ztf = time.perf_counter()
    with torch.inference_mode():
        for idx, p in enumerate(chosen, 1):
            puid, tuid = p["prompt_utt_id"], p["target_utt_id"]
            pu, tu = utts[puid], utts[tuid]
            cid, uid = tokenize_text_pair(tok, pu["text"], tu["text"], device)
            pz = lats[puid].to(device=device, dtype=torch.float32)
            tz = lats[tuid].to(device=device, dtype=torch.float32)
            spk = spks[puid].to(device=device, dtype=torch.float32)
            p_len = torch.tensor([pz.shape[0]], device=device, dtype=torch.long)
            t_len = torch.tensor([tz.shape[0]], device=device, dtype=torch.long)

            ex_c = lm.frame_conditions(
                (cid,), (uid,), pz.unsqueeze(0), p_len, tz.unsqueeze(0), t_len,
                speaker_emb=spk.unsqueeze(0), drop_text_flags=[False], apply_hist_noise=False,
            )
            ex_u = lm.frame_conditions(
                (cid,), (uid,), pz.unsqueeze(0), p_len, tz.unsqueeze(0), t_len,
                speaker_emb=spk.unsqueeze(0), drop_text_flags=[True], apply_hist_noise=False,
            )
            p_kv = lm.flow_head.encode_prompt_kv(lm.norm_z(pz).unsqueeze(0), None)
            gen = torch.Generator(device=device).manual_seed(args.seed + idx)
            zn = lm.flow_head.sample_with_prompt(
                ex_c["condition"], ex_u["condition"], p_kv,
                cfg_scale=2.0, nfe=4, noise_scale=0.5, sway_coef=-0.5, generator=gen,
            )
            z_tf = lm.denorm_z(zn)

            z_gt_map[tuid] = lats[tuid].to(torch.float16)
            z_tf_map[tuid] = z_tf.cpu().to(torch.float16)
            spk_map[tuid] = spks[tuid].to(torch.float16)
            spk_id_map[tuid] = str(tu.get("speaker_id", tuid.split("_")[0]))
            if idx % 1000 == 0 or idx == len(chosen):
                print(f"  [2.1b z_tf] {idx}/{len(chosen)} ({time.perf_counter()-t_ztf:.1f}s)", flush=True)

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "uids": [p["target_utt_id"] for p in chosen],
        "spk_ids": spk_id_map,
        "z_gt": z_gt_map,
        "z_tf": z_tf_map,
        "s3_tok": s3_map,
        "mel_80": mel_map,
        "spk_192": spk_map,
        "lat_mean": lat_mean,
        "lat_std": lat_std,
        "hours": round(hours, 2),
        "n_speakers": len(spk_set),
    }, args.out_pt)
    print(f"[A0-Prep] Saved {len(chosen)} utts ({hours:.2f}h) -> {args.out_pt} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
