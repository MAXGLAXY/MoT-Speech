"""Evaluate official CosyVoice2-0.5B zero-shot on dev200 / ls_test100_sentcase in exact MoT dir layout."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_REPO_ROOT = Path(__file__).resolve().parents[1]
_MATCHA = _REPO_ROOT / "third_party/Matcha-TTS"
_MATCHA_ALT = Path("/home/guozhengwei/projects/cosyvoice3/third_party/Matcha-TTS")
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
for mp in (_MATCHA, _MATCHA_ALT):
    if (mp / "matcha").exists() and str(mp) not in sys.path:
        sys.path.insert(0, str(mp))

import torch
import torchaudio

from cosyvoice.cli.cosyvoice import CosyVoice2
from cosyvoice.utils.common import set_all_random_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cosyvoice = CosyVoice2(str(args.model_dir), load_jit=False, load_trt=False, fp16=False)
    sr = int(cosyvoice.sample_rate)

    ds = json.loads(args.dataset.read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"]
    if args.limit_pairs > 0:
        pairs = pairs[:args.limit_pairs]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    def synth_pair(pair: dict, seed: int):
        p_u = utts[pair["prompt_utt_id"]]
        t_u = utts[pair["target_utt_id"]]
        pw = p_u.get("wav_path") or p_u.get("path")
        set_all_random_seed(seed)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        chunks = []
        for out in cosyvoice.inference_zero_shot(
            t_u["text"], p_u["text"], pw, stream=False, text_frontend=True
        ):
            chunks.append(out["tts_speech"].cpu())
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        wav = torch.cat(chunks, dim=1) if len(chunks) > 1 else (chunks[0] if chunks else torch.zeros(1, sr // 2))
        dur = max(1e-6, wav.shape[-1] / float(sr))
        return wav, dur, elapsed

    if args.warmup > 0 and pairs:
        for _ in range(args.warmup):
            synth_pair(pairs[0], args.seed)

    tot_sec, tot_dur = 0.0, 0.0
    for idx, pair in enumerate(pairs):
        wav, dur, elapsed = synth_pair(pair, args.seed + idx)
        pdir = args.out_dir / f"pair-{idx:04d}"
        pdir.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(pdir / "generated.wav"), wav, sr)
        meta = {
            "pair_index": idx,
            "pair_id": pair["pair_id"],
            "prompt_utt_id": pair["prompt_utt_id"],
            "target_utt_id": pair["target_utt_id"],
            "num_frames": 0,
            "duration_sec": dur,
            "reason": "model_stop",
            "timing_sec": {"ar": elapsed, "flow": 0.0, "vae_decode": 0.0, "total": elapsed},
            "rtf": elapsed / dur,
        }
        (pdir / "generation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tot_sec += elapsed
        tot_dur += dur
        if (idx + 1) % 25 == 0 or (idx + 1) == len(pairs):
            print(f"[cv2-eval] {idx + 1}/{len(pairs)} done | running_RTF={tot_sec / max(1e-6, tot_dur):.4f}", flush=True)

    print(f"[cv2-summary] pairs={len(pairs)} total_dur={tot_dur:.2f}s TOTAL_RTF={tot_sec / max(1e-6, tot_dur):.4f}", flush=True)


if __name__ == "__main__":
    main()
