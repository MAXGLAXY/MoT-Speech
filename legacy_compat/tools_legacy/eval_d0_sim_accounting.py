"""D0 Unified SIM Accounting (dev200, exact same n=200 pairs):
Generates 4 reconstruction/synthesis wav dirs for unified WavLM-TDNN SIM-o comparison:
  1. orig_mimi_nq32 : MimiModel(nq=32) encode -> decode
  2. v2_gt_mu       : MimiVAEV2(v2_last20k) decode(GT mu)
  3. exp6d_z_tf     : Exp-6d ep3 teacher-forced frame_conditions -> flow_head.sample -> v2 decode
  4. exp6d_ar_z_hat : Exp-6d ep3 AR generate_latents -> v2 decode
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from transformers import MimiModel

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.mimi_vae_v2 import load_mimi_vae_v2

ROOT = Path.home() / "projects/cosyvoice2-speed"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
MIMI_DIR = ROOT / "pretrained_models/mimi"
V1_CKPT = ROOT / "runs/mimi-vae/mimi-vae-32d-v1/last.pt"
VAE_CKPT = ROOT / "runs/mimi-vae/mimi-vae-32d-v2-dec/last.pt"
EXP6D_CKPT = ROOT / "runs/mot-v1/exp6d-mot-gated-lora-o-mlp-3ep/ep3/last.pt"
OUT_ROOT = ROOT / "runs/mot-v1/d0_sim_accounting"
SR = 24000


def save_wav(path: Path, wav_t: torch.Tensor) -> None:
    y = wav_t.reshape(-1).clamp(-1.0, 1.0).cpu().float().numpy()
    sf.write(str(path), y, SR, subtype="PCM_16")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for sub in ("orig_mimi_nq32", "v2_gt_mu", "exp6d_z_tf", "exp6d_ar_z_hat"):
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

    ds = json.loads((ROOT / "runs/mot-v1/benchmarks/dev200.json").read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"][:args.limit]
    lats = torch.load(ROOT / "runs/mot-v1/benchmarks/latents_dev200.pt", map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(ROOT / "runs/mot-v1/benchmarks/spk_dev200.pt", map_location="cpu", weights_only=True)

    print(f"[D0] Loading MimiModel, MimiVAEV2(v2_last20k), and Exp-6d ep3 on {torch.cuda.get_device_name(0)} (n={len(pairs)})...")
    orig_mimi = MimiModel.from_pretrained(str(MIMI_DIR), local_files_only=True).to(device).eval()
    vae = load_mimi_vae_v2(str(VAE_CKPT), device=str(device), mimi_dir=str(MIMI_DIR), v1_checkpoint=str(V1_CKPT))
    lm, tok = load_mot_lm_from_ckpt(str(EXP6D_CKPT), str(MODEL_DIR), device=device)

    resamplers: dict[int, torchaudio.transforms.Resample] = {}
    t0 = time.perf_counter()

    with torch.inference_mode():
        for i, p in enumerate(pairs):
            pu, tu = utts[p["prompt_utt_id"]], utts[p["target_utt_id"]]
            tw = tu.get("wav_path") or tu.get("path") or tu.get("audio_path")

            # 1. orig_mimi_nq32
            wav, sr = torchaudio.load(tw)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            if sr != SR:
                if sr not in resamplers:
                    resamplers[sr] = torchaudio.transforms.Resample(sr, SR)
                wav = resamplers[sr](wav)
            wav_in = wav.unsqueeze(0).to(device)
            enc_out = orig_mimi.encode(wav_in, num_quantizers=32)
            dec_out = orig_mimi.decode(enc_out.audio_codes)
            save_wav(OUT_ROOT / "orig_mimi_nq32" / f"{i:03d}.wav", dec_out.audio_values[0, 0])

            # 2. v2_gt_mu
            tz = lats[p["target_utt_id"]].to(device=device, dtype=torch.float32)
            w_mu, _ = vae.decode(tz.unsqueeze(0))
            save_wav(OUT_ROOT / "v2_gt_mu" / f"{i:03d}.wav", w_mu[0, 0])

            # Prepare LM inputs
            c_ids = tok(pu["text"] + " " + tu["text"], return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
            u_ids = tok(pu["text"], return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
            pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
            spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)

            # 3. exp6d_z_tf (teacher-forced conditioning -> flow_head.sample)
            t_len = torch.tensor([tz.shape[0]], device=device, dtype=torch.long)
            p_len = torch.tensor([pz.shape[0]], device=device, dtype=torch.long)
            cond = lm.frame_conditions(
                (c_ids,), (u_ids,), pz.unsqueeze(0), p_len, tz.unsqueeze(0), t_len,
                speaker_emb=spk.unsqueeze(0), drop_text_flags=[False], apply_hist_noise=False,
            )["condition"]
            uncond = lm.frame_conditions(
                (c_ids,), (u_ids,), pz.unsqueeze(0), p_len, tz.unsqueeze(0), t_len,
                speaker_emb=spk.unsqueeze(0), drop_text_flags=[True], apply_hist_noise=False,
            )["condition"]
            gen_tf = torch.Generator(device=device).manual_seed(42 + i)
            z_tf_norm = lm.flow_head.sample(
                cond, uncond, cfg_scale=1.5, nfe=4, noise_scale=1.0, sway_coef=-0.5, generator=gen_tf
            )
            z_tf = lm.denorm_z(z_tf_norm)
            w_tf, _ = vae.decode(z_tf.unsqueeze(0))
            save_wav(OUT_ROOT / "exp6d_z_tf" / f"{i:03d}.wav", w_tf[0, 0])

            # 4. exp6d_ar_z_hat (end-to-end AR)
            gen_ar = torch.Generator(device=device).manual_seed(42 + i)
            z_hat, _, _ = lm.generate_latents(
                c_ids, u_ids, pz, speaker_emb=spk,
                nfe=4, cfg_scale=1.5, noise_scale=1.0, sway_coef=-0.5, generator=gen_ar,
            )
            w_ar, _ = (vae.decode(z_hat.unsqueeze(0)) if z_hat.shape[0] > 0 else (torch.zeros(1, 1, int(0.5 * SR)), None))
            save_wav(OUT_ROOT / "exp6d_ar_z_hat" / f"{i:03d}.wav", w_ar[0, 0])

            if (i + 1) % 50 == 0:
                print(f"  [D0] {i + 1}/{len(pairs)} done ({time.perf_counter() - t0:.1f}s)")

    print(f"[D0] Generation complete in {time.perf_counter() - t0:.1f}s -> {OUT_ROOT}")


if __name__ == "__main__":
    main()
