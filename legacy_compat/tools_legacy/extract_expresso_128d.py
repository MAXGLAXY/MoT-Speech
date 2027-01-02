"""Extract 128d MimiVAE-v1 GT mu latents for Expresso train (10,424 utts) and dev (1,169 utts)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import torch
import torch.nn.functional as F

from mot_speech.codec.mimi_vae import load_mimi_vae
from tools.run_phase4_2_llm_probes import EXPRESSO_DEV, MIMI_DIR, ROOT, SR, VAE128_CKPT, load_wav_1d

EXPRESSO_TRAIN = ROOT / "runs/mot-v1/manifests/phase1_expresso_train.json"
OUT_DIR_DEFAULT = ROOT / "runs/mimi-vae/latents-128d-v1"


@torch.inference_mode()
def extract_split(manifest_path: Path, out_pt: Path, vae128, device: torch.device, overwrite: bool = False) -> None:
    if out_pt.exists() and not overwrite:
        print(f"[Extract Expresso 128d] Exists, skipping: {out_pt}", flush=True)
        return
    t0 = time.perf_counter()
    ds = json.loads(manifest_path.read_text(encoding="utf-8"))
    utts = ds["utterances"]
    latents: dict[str, torch.Tensor] = {}
    total_frames = 0
    for idx, (uid, u) in enumerate(utts.items(), start=1):
        w24 = load_wav_1d(u["wav_path"], SR)
        pad_rem = (-w24.shape[0]) % 1920
        w_pad = F.pad(w24, (0, pad_rem)) if pad_rem > 0 else w24
        mu = vae128.encode(w_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu()
        latents[uid] = mu.to(torch.float16)
        total_frames += int(mu.shape[0])
        if idx % 2000 == 0 or idx == len(utts):
            print(f"  [{manifest_path.stem}] {idx}/{len(utts)} utts ({total_frames} frames, {time.perf_counter()-t0:.1f}s)", flush=True)

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "vae_checkpoint": str(VAE128_CKPT),
        "latent_dim": 128,
        "frame_rate": 12.5,
        "total_frames": total_frames,
        "latents": latents,
    }, out_pt)
    print(f"[Extract Expresso 128d] Saved {len(latents)} utts -> {out_pt} ({time.perf_counter()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()
    extract_split(EXPRESSO_TRAIN, args.out_dir / "latents_expresso_train_128d.pt", vae128, device, args.overwrite)
    extract_split(EXPRESSO_DEV, args.out_dir / "latents_expresso_dev_128d.pt", vae128, device, args.overwrite)


if __name__ == "__main__":
    main()
