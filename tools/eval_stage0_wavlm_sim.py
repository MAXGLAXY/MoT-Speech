"""Stage 0: Seed-TTS / F5-TTS Standard WavLM-TDNN (ECAPA_TDNN_SMALL + wavlm_large_finetune.pth) SIM-o.

Uses the local offline checkpoint at ~/projects/DiTReducio/checkpoints/eval/wavlm_large_finetune.pth
(zero network needed). Run with:
  CUDA_VISIBLE_DEVICES=1 /home/guozhengwei/projects/DiTReducio/.venv/bin/python \
      tools/eval_stage0_wavlm_sim.py --dirs <dir1> <dir2> ...
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

ROOT = Path.home() / "projects/cosyvoice2-speed"
DEFAULT_ECAPA = Path("/home/guozhengwei/projects/DiTReducio/checkpoints/eval/wavlm_large_finetune.pth")


def load_local_wavlm_tdnn(ckpt_path: Path, device: torch.device):
    # Ensure s3prl/torchaudio uses local cached hub if available
    s3prl_dir = Path("/home/guozhengwei/projects/DiTReducio/checkpoints/eval/s3prl_hub")
    _orig_hub_load = torch.hub.load
    def _local_hub_load(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir == "s3prl/s3prl" and s3prl_dir.exists():
            return _orig_hub_load(str(s3prl_dir), model, source="local", *args, **kwargs)
        return _orig_hub_load(repo_or_dir, model, *args, **kwargs)
    torch.hub.load = _local_hub_load
    from ditreducio.backends.f5tts.ecapa_tdnn import ECAPA_TDNN_SMALL

    model = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=None)
    state_dict = torch.load(str(ckpt_path), weights_only=True, map_location="cpu")
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    model.load_state_dict(state_dict, strict=False)
    return model.to(device).eval()


@torch.no_grad()
def get_emb(model, wav_path: str, device: torch.device, resamplers: dict[int, torchaudio.transforms.Resample]) -> torch.Tensor:
    wav, sr = torchaudio.load(wav_path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != 16000:
        if sr not in resamplers:
            resamplers[sr] = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
        wav = resamplers[sr](wav)
    return model(wav.to(device)).float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--manifest", type=Path, default=ROOT / "runs/mot-v1/benchmarks/dev200.json")
    ap.add_argument("--ecapa-ckpt", type=Path, default=DEFAULT_ECAPA)
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/mot-v1/stage0_wavlm_sim.json")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[WavLM-TDNN SIM-o] ckpt={args.ecapa_ckpt} | device={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}")
    model = load_local_wavlm_tdnn(args.ecapa_ckpt, device)

    ds = json.loads(args.manifest.read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"]
    resamplers: dict[int, torchaudio.transforms.Resample] = {}
    prompt_cache: dict[str, torch.Tensor] = {}

    results = {}
    for d_str in args.dirs:
        d = Path(d_str)
        if not d.exists():
            print(f"  SKIP missing: {d}")
            continue
        sims = []
        for idx, p in enumerate(pairs):
            cand = None
            for nm in (f"{idx:03d}.wav", f"pair-{idx:04d}/generated.wav", f"pair_{idx:03d}.wav", f"{p['target_utt_id']}.wav"):
                cp = d / nm
                if cp.exists():
                    cand = cp
                    break
            if cand is None:
                continue
            pu = utts[p["prompt_utt_id"]]
            pw = pu.get("wav_path") or pu.get("path") or pu.get("audio_path")
            if not pw or not Path(pw).exists():
                continue
            if pw not in prompt_cache:
                prompt_cache[pw] = get_emb(model, pw, device, resamplers)
            g_emb = get_emb(model, str(cand), device, resamplers)
            sims.append(F.cosine_similarity(g_emb, prompt_cache[pw])[0].item())
        if sims:
            results[str(d)] = {
                "n": len(sims),
                "wavlm_tdnn_sim_mean": round(float(np.mean(sims)), 4),
                "wavlm_tdnn_sim_std": round(float(np.std(sims)), 4),
            }
            print(f"  {d.name:35s} | n={len(sims):3d} | WavLM-TDNN SIM-o = {np.mean(sims):.4f} ± {np.std(sims):.4f}")
        else:
            print(f"  WARN: matched 0 wavs in {d}")

    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
