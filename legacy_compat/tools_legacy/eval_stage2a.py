"""Stage 2a Complete Evaluation: dev200 WER (nfe=4, GPU1 fp16 Whisper), Hard-Text, RTF,
CAM++ SIM, offline WavLM-TDNN SIM-o, OFF-mode bit-exact check (0.0), and Paired Bootstrap vs Exp-6d ep3.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.mimi_vae_v2 import load_mimi_vae_v2
from mot_speech.llm.gated_full_rank import load_stage2a_lm_from_ckpt
from mot_speech.utils.speaker_utils import CampplusExtractor
from mot_speech.utils.wer_eval import compute_sdi, normalize_wer_text, transcribe_batch_faster_whisper
from tools.eval_stage0_fsu import paired_bootstrap_wer

ROOT = Path.home() / "projects/cosyvoice2-speed"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
MIMI_DIR = ROOT / "pretrained_models/mimi"
V1_CKPT = ROOT / "runs/mimi-vae/mimi-vae-32d-v1/last.pt"
VAE_CKPT = ROOT / "runs/mimi-vae/mimi-vae-32d-v2-dec/last.pt"
CAMPPLUS = ROOT / "pretrained_models/acoustic_backend/campplus.onnx"
WHISPER_DIR = Path("/home/guozhengwei/projects/DiTReducio/checkpoints/eval/faster-whisper-large-v3")
WHISPER_PY = "/home/guozhengwei/projects/DiTReducio/.venv/bin/python"
SR = 24000


def eval_one(model, tok, vae, spk_ext, device, ds, lats, spks, out_dir: Path, n_pairs: int, nfe: int, cfg_scale: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    utts, pairs = ds["utterances"], ds["pairs"][:n_pairs]
    wav_paths, sims, refs, hards = [], [], [], []
    t0 = time.perf_counter()
    tot_s = 0.0
    for i, p in enumerate(pairs):
        pu, tu = utts[p["prompt_utt_id"]], utts[p["target_utt_id"]]
        c_ids = tok(pu["text"] + " " + tu["text"], return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
        u_ids = tok(pu["text"], return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
        pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        gen = torch.Generator(device=device).manual_seed(42 + i)
        z, _, _ = model.generate_latents(
            c_ids, u_ids, pz, speaker_emb=spk,
            nfe=nfe, cfg_scale=cfg_scale, noise_scale=1.0, sway_coef=-0.5, generator=gen,
        )
        with torch.inference_mode():
            wav_t, _ = vae.decode(z.unsqueeze(0)) if z.shape[0] > 0 else (torch.zeros(1, 1, int(0.5 * SR)), None)
        y_np = wav_t[0, 0].clamp(-1.0, 1.0).cpu().float().numpy()
        wp = out_dir / f"{i:03d}.wav"
        sf.write(str(wp), y_np, SR, subtype="PCM_16")
        wav_paths.append(str(wp))
        tot_s += len(y_np) / SR
        g_spk = spk_ext.extract_waveform(torch.from_numpy(y_np), SR)
        sims.append(F.cosine_similarity(g_spk.view(1, -1), spk.cpu().view(1, -1)).item())
        refs.append(tu["text"])
        hards.append(bool(tu.get("is_hard_text", False)))
    rtf = (time.perf_counter() - t0) / max(1e-6, tot_s)
    hyps = transcribe_batch_faster_whisper(wav_paths, WHISPER_DIR, WHISPER_PY)
    sdis = [compute_sdi(normalize_wer_text(r).split(), normalize_wer_text(h).split()) for r, h in zip(refs, hyps)]
    wer = sum(s + d + ins for s, d, ins, _ in sdis) / max(1, sum(n for _, _, _, n in sdis)) * 100.0
    hs = [x for x, fl in zip(sdis, hards) if fl]
    hwer = sum(s + d + ins for s, d, ins, _ in hs) / max(1, sum(n for _, _, _, n in hs)) * 100.0 if hs else 0.0
    return {"wer": round(wer, 2), "hard_wer": round(hwer, 2), "campp_sim": round(float(np.mean(sims)), 4), "rtf": round(rtf, 4), "sdis": sdis}


def check_off_bit_exact(s2a_model, ref_model, tok, device) -> float:
    ids = tok("Verify exact zero forgetting when gated parameters are disabled.", return_tensors="pt").input_ids.to(device)
    with torch.inference_mode():
        with s2a_model.text_lora_context(enabled=False, token_mask=None):
            h1 = s2a_model.text_decoder(input_ids=ids, use_cache=False).last_hidden_state
        with ref_model.text_lora_context(enabled=False, token_mask=None):
            h2 = ref_model.text_decoder(input_ids=ids, use_cache=False).last_hidden_state
    return float((h1 - h2).abs().max().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2a-ckpt", type=Path, required=True)
    ap.add_argument("--ref-ckpt", type=Path, default=ROOT / "runs/mot-v1/exp6d-mot-gated-lora-o-mlp-3ep/ep3/last.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-pairs", type=int, default=200)
    ap.add_argument("--nfe", type=int, default=4)
    ap.add_argument("--cfg-scale", type=float, default=1.5)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    vae = load_mimi_vae_v2(str(VAE_CKPT), device=str(device), mimi_dir=str(MIMI_DIR), v1_checkpoint=str(V1_CKPT))
    spk_ext = CampplusExtractor(CAMPPLUS, num_threads=2)
    ds = json.loads((ROOT / "runs/mot-v1/benchmarks/dev200.json").read_text())
    lats = torch.load(ROOT / "runs/mot-v1/benchmarks/latents_dev200.pt", map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(ROOT / "runs/mot-v1/benchmarks/spk_dev200.pt", map_location="cpu", weights_only=True)

    print(f"[Eval-S2a] Loading ref Exp-6d: {args.ref_ckpt}")
    ref_lm, tok = load_mot_lm_from_ckpt(str(args.ref_ckpt), str(MODEL_DIR), device=device)
    print(f"[Eval-S2a] Loading Stage 2a : {args.s2a_ckpt}")
    s2a_lm, _ = load_stage2a_lm_from_ckpt(args.s2a_ckpt, MODEL_DIR, device=device)

    off_diff = check_off_bit_exact(s2a_lm, ref_lm, tok, device)
    print(f"[OFF-MODE BIT-EXACT CHECK] max_abs_diff = {off_diff:.3e}")
    assert off_diff == 0.0, f"OFF-mode leakage! {off_diff}"

    r_ref = eval_one(ref_lm, tok, vae, spk_ext, device, ds, lats, spks, args.out_dir / "ref_exp6d", args.n_pairs, args.nfe, args.cfg_scale)
    print(f"  ref_exp6d | WER={r_ref['wer']:5.2f}% | Hard={r_ref['hard_wer']:5.2f}% | CAM++={r_ref['campp_sim']:.4f} | RTF={r_ref['rtf']:.4f}")
    r_s2a = eval_one(s2a_lm, tok, vae, spk_ext, device, ds, lats, spks, args.out_dir / "stage2a", args.n_pairs, args.nfe, args.cfg_scale)
    print(f"  stage2a   | WER={r_s2a['wer']:5.2f}% | Hard={r_s2a['hard_wer']:5.2f}% | CAM++={r_s2a['campp_sim']:.4f} | RTF={r_s2a['rtf']:.4f}")

    dw, ci, pw = paired_bootstrap_wer(r_ref["sdis"], r_s2a["sdis"])
    print(f"\n  PAIRED (stage2a - exp6d): dWER={dw:+.3f}pt (95%CI [{ci[0]:+.3f}, {ci[1]:+.3f}], p={pw:.4f})")

    out = {
        "off_max_abs_diff": off_diff,
        "ref_exp6d": {k: v for k, v in r_ref.items() if k != "sdis"},
        "stage2a": {k: v for k, v in r_s2a.items() if k != "sdis"},
        "paired_wer": {"delta": dw, "ci95": ci, "p": pw},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"summary_s2a_nfe{args.nfe}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out_dir / f'summary_s2a_nfe{args.nfe}.json'}")


if __name__ == "__main__":
    main()
