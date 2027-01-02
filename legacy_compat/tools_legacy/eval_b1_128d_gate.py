"""Two-Layer Gate B1 for 128d Continuous MimiVAE (dev200, n=200):
  Gate B1-a: Linear Ridge R2 of 128d GT mu -> orig_rvq32_512 (target >= 0.85)
  Gate B1-b: Decode 128d GT mu -> wav on dev200 (n=200): Whisper WER & decoder RTF
             (followed by score_b1_wavlm.py for WavLM-TDNN SIM-o vs orig_mimi_nq32 0.6124)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

import torch.nn.functional as F
from mot_speech.codec.mimi_vae import HOP, load_mimi_vae
from mot_speech.codec.mimi_vae_v2 import load_mimi_vae_v2
from mot_speech.utils.wer_eval import compute_sdi, normalize_wer_text, transcribe_batch_faster_whisper
from tools.probe_32d_vs_512d_h1_h2 import fit_ridge_torch, r2_and_cos

ROOT = Path.home() / "projects/cosyvoice2-speed"
MIMI_DIR = ROOT / "pretrained_models/mimi"
WHISPER_DIR = Path("/home/guozhengwei/projects/DiTReducio/checkpoints/eval/faster-whisper-large-v3")
WHISPER_PY = "/home/guozhengwei/projects/DiTReducio/.venv/bin/python"
SR = 24000


@torch.no_grad()
def encode_mu_wav(vae, wav_path: str, device: torch.device, resamplers: dict[int, torchaudio.transforms.Resample]) -> torch.Tensor:
    wav, sr = torchaudio.load(wav_path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != SR:
        if sr not in resamplers:
            resamplers[sr] = torchaudio.transforms.Resample(sr, SR)
        wav = resamplers[sr](wav)
    n = wav.shape[-1]
    l_f = (n + HOP - 1) // HOP
    pad = l_f * HOP - n
    if pad > 0:
        wav = F.pad(wav, (0, pad))
    return vae.encode(wav.unsqueeze(0).to(device), sample=False)["mu"][0, :l_f].cpu().float()  # [T, 128]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--v1-ckpt", type=Path, default=None)
    ap.add_argument("--warm-decode", action="store_true", help="Prefix prompt_z before decoding to match AR warm_decode=True")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    vae = load_mimi_vae_v2(str(args.ckpt), device=str(device), mimi_dir=str(MIMI_DIR), v1_checkpoint=str(args.v1_ckpt)) if args.v1_ckpt is not None else load_mimi_vae(str(args.ckpt), device=str(device), mimi_dir=str(MIMI_DIR))
    resamplers: dict[int, torchaudio.transforms.Resample] = {}

    # 1. Gate B1-a: 128d GT mu -> orig_rvq32_512 linear R2
    tr_cache = torch.load(ROOT / "runs/mot-v1/phase1a_cfm_cache/train_12k_cache.pt", map_location="cpu", weights_only=True)
    tr_512 = tr_cache["feat_512"]
    ds_tr = json.loads((ROOT / "runs/mot-v1/manifests/phase1a_cfm_12k.json").read_text(encoding="utf-8"))
    tr_uids = sorted(tr_512.keys())[:2000]

    X_tr, Y_tr = [], []
    for u in tr_uids:
        mu = encode_mu_wav(vae, ds_tr["utterances"][u]["wav_path"], device, resamplers)
        T = min(mu.shape[0], tr_512[u].shape[0])
        step = max(1, T // 15)
        X_tr.append(mu[:T:step])
        Y_tr.append(tr_512[u][:T:step].float())
    X_tr_t = torch.cat(X_tr, dim=0).to(device)
    Y_tr_t = torch.cat(Y_tr, dim=0).to(device)

    ds_dev = json.loads((ROOT / "runs/mot-v1/benchmarks/dev200.json").read_text(encoding="utf-8"))
    dev_512 = torch.load(ROOT / "runs/mot-v1/phase1a_cfm_cache/dev200_512.pt", map_location="cpu", weights_only=True)
    dev_t_uids = sorted({p["target_utt_id"] for p in ds_dev["pairs"]})
    dev_mus = {}
    X_te, Y_te = [], []
    for u in dev_t_uids:
        info = ds_dev["utterances"][u]
        wp = info.get("wav_path") or info.get("path")
        mu = encode_mu_wav(vae, wp, device, resamplers)
        dev_mus[u] = mu
        T = min(mu.shape[0], dev_512[u].shape[0])
        X_te.append(mu[:T])
        Y_te.append(dev_512[u][:T].float())
    X_te_t = torch.cat(X_te, dim=0).to(device)
    Y_te_t = torch.cat(Y_te, dim=0).to(device)

    Y_pred = fit_ridge_torch(X_tr_t, Y_tr_t, X_te_t, lam=10.0)
    r2_b1a, cos_b1a = r2_and_cos(Y_te_t, Y_pred)
    print(f"[Gate B1-a] 128d GT mu -> orig_512 | R2={r2_b1a:.4f} (target >= 0.85) | cos={cos_b1a:.4f}")

    # 2. Gate B1-b: Decode 200 dev200 target utterances & measure WER + decoder RTF
    wavs = []
    t0 = time.perf_counter()
    tot_s = 0.0
    prompt_mus = {}
    if args.warm_decode:
        for p in ds_dev["pairs"]:
            pu_id = p["prompt_utt_id"]
            if pu_id not in prompt_mus:
                info = ds_dev["utterances"][pu_id]
                prompt_mus[pu_id] = encode_mu_wav(vae, info.get("wav_path") or info.get("path"), device, resamplers)
    with torch.inference_mode():
        for i, p in enumerate(ds_dev["pairs"]):
            tu_id = p["target_utt_id"]
            mu = dev_mus[tu_id].to(device=device, dtype=torch.float32)
            if args.warm_decode:
                pmu = prompt_mus[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                w, _ = vae.decode(torch.cat([pmu, mu], dim=0).unsqueeze(0))
                y = w[0, 0, pmu.shape[0] * HOP:].clamp(-1.0, 1.0).cpu().float().numpy()
            else:
                w, _ = vae.decode(mu.unsqueeze(0))
                y = w[0, 0].clamp(-1.0, 1.0).cpu().float().numpy()
            wp = wav_dir / f"{i:03d}.wav"
            sf.write(str(wp), y, SR, subtype="PCM_16")
            wavs.append(str(wp))
            tot_s += len(y) / SR
    dt = time.perf_counter() - t0
    rtf = dt / max(1e-6, tot_s)
    hyps = transcribe_batch_faster_whisper(wavs, WHISPER_DIR, WHISPER_PY)
    sdis = [
        compute_sdi(normalize_wer_text(ds_dev["utterances"][p["target_utt_id"]]["text"]).split(), normalize_wer_text(h).split())
        for p, h in zip(ds_dev["pairs"], hyps)
    ]
    wer = sum(s + d + ins for s, d, ins, _ in sdis) / max(1, sum(n for _, _, _, n in sdis)) * 100.0
    print(f"[Gate B1-b] dev200 (n=200) GT-mu WER={wer:.2f}% | decoder RTF={rtf:.4f}")

    summary = {"r2_128d_to_orig512": r2_b1a, "cos_128d_to_orig512": cos_b1a, "wer": round(wer, 2), "decoder_rtf": round(rtf, 4)}
    (args.out_dir / "gate_b1_wer_r2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
