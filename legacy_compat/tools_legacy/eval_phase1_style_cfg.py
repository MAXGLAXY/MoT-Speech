"""Step 1: Zero-training Style CFG Sweep on 12 Unseen dev200 Speakers + 4 Seen Expresso Speakers.

Compares:
  - baseline: uncond keeps situation (only drops target_text), cfg=1.5
  - style_cfg_1.5 / 2.0 / 2.5: uncond replaces situation with neutral/empty ("") AND drops target_text
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.mimi_vae import SR, load_mimi_vae
from mot_speech.llm.phase1_deworded_prompts import EXPRESSO_TEMPLATES, build_chatml_off_prefix, tokenize_phase1_pair
from mot_speech.utils.speaker_utils import CampplusExtractor
from mot_speech.utils.wer_eval import compute_sdi, normalize_wer_text, transcribe_batch_faster_whisper
from tools.eval_phase1_instruct import acoustic_stats, check_instruction_leakage

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
P1_CKPT = ROOT / "runs/mot-v1/phase1-perseg-instruct-4ep/ep4/last.pt"
VAE_CKPT = ROOT / "runs/mimi-vae/mimi-vae-32d-v2-stageA20k/best.pt"
MIMI_DIR = ROOT / "pretrained_models/mimi"
CAMPPLUS = ROOT / "pretrained_models/acoustic_backend/campplus.onnx"
WHISPER_DIR = Path("/home/guozhengwei/projects/DiTReducio/checkpoints/eval/faster-whisper-large-v3")
WHISPER_PY = "/home/guozhengwei/projects/DiTReducio/.venv/bin/python"

STYLES = ("default", "whisper", "happy", "sad", "laughing")


def make_drop_inst_uncond(tok, prompt_text: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    off_str = build_chatml_off_prefix(tok, "")
    inst_ids = tok.encode(off_str, add_special_tokens=False)
    p_clean = prompt_text.strip()
    p_ids = tok.encode(p_clean, add_special_tokens=False) if p_clean else []
    ids = inst_ids + p_ids
    m = torch.zeros(len(ids), dtype=torch.float32, device=device)
    m[len(inst_ids):] = 1.0
    return torch.tensor(ids, dtype=torch.long, device=device), m


@torch.inference_mode()
def main():
    device = torch.device("cuda:0")
    model, tok = load_mot_lm_from_ckpt(P1_CKPT, MODEL_DIR, str(device), "fp32")
    vae = load_mimi_vae(str(VAE_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    spk_ext = CampplusExtractor(CAMPPLUS, num_threads=2)

    ds = json.loads((ROOT / "runs/mot-v1/benchmarks/dev200.json").read_text())
    utts, pairs = ds["utterances"], ds["pairs"]
    lats = torch.load(ROOT / "runs/mot-v1/benchmarks/latents_dev200.pt", map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(ROOT / "runs/mot-v1/benchmarks/spk_dev200.pt", map_location="cpu", weights_only=True)

    seen_spk, chosen = set(), []
    for p in pairs:
        sid = utts[p["prompt_utt_id"]]["speaker_id"]
        if sid not in seen_spk:
            seen_spk.add(sid)
            chosen.append(p)
        if len(chosen) >= 12:
            break

    out_root = ROOT / "runs/mot-v1/phase1_style_cfg_sweep"
    out_root.mkdir(parents=True, exist_ok=True)
    modes = [
        ("base_keepinst_cfg1.5", False, 1.5),
        ("dropinst_cfg1.5", True, 1.5),
        ("dropinst_cfg2.0", True, 2.0),
        ("dropinst_cfg2.5", True, 2.5),
    ]
    all_summary = {}
    for m_name, drop_inst, cfg_s in modes:
        mdir = out_root / m_name
        mdir.mkdir(exist_ok=True)
        wav_paths, metas = [], []
        for st in STYLES:
            tmpls = EXPRESSO_TEMPLATES[st]["test"]
            for i, p in enumerate(chosen):
                pu, tu = utts[p["prompt_utt_id"]], utts[p["target_utt_id"]]
                sit = tmpls[i % len(tmpls)]
                c_ids, u_ids, c_m, u_m, _ = tokenize_phase1_pair(tok, sit, pu["text"], tu["text"], device)
                if drop_inst:
                    u_ids, u_m = make_drop_inst_uncond(tok, pu["text"], device)
                pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                gen = torch.Generator(device=device).manual_seed(100 + i)
                z, _, _ = model.generate_latents(
                    c_ids, u_ids, pz, speaker_emb=spk,
                    nfe=4, cfg_scale=cfg_s, noise_scale=0.8, sway_coef=-0.5, generator=gen,
                    cond_lora_mask=c_m, uncond_lora_mask=u_m,
                )
                wav_t, _ = vae.decode(z.unsqueeze(0)) if z.shape[0] > 0 else (torch.zeros(1, 1, int(0.5 * SR)), None)
                y_np = wav_t[0, 0].clamp(-1.0, 1.0).cpu().float().numpy()
                wp = mdir / f"{st}_{i:02d}.wav"
                sf.write(str(wp), y_np, SR, subtype="PCM_16")
                wav_paths.append(str(wp))
                n_w = max(1, len(normalize_wer_text(tu["text"]).split()))
                ac = acoustic_stats(y_np, n_w)
                g_spk = spk_ext.extract_waveform(torch.from_numpy(y_np), SR)
                sim = F.cosine_similarity(g_spk.view(1, -1), spk.cpu().view(1, -1)).item()
                metas.append({"style": st, "target": tu["text"], "situation": sit, "sim": sim, **ac})

        hyps = transcribe_batch_faster_whisper(wav_paths, WHISPER_DIR, WHISPER_PY)
        per_st = {}
        for st in STYLES:
            its = [(m, h) for m, h in zip(metas, hyps) if m["style"] == st]
            ss = sd = si = sn = lk = 0
            for m, h in its:
                s, d, ins, n = compute_sdi(normalize_wer_text(m["target"]).split(), normalize_wer_text(h).split())
                ss += s; sd += d; si += ins; sn += n
                if check_instruction_leakage(m["situation"], h, m["target"]):
                    lk += 1
            f0v = [m["f0_mean"] for m, _ in its if m["f0_mean"] > 0]
            per_st[st] = {
                "wer": round((ss + sd + si) / max(1, sn) * 100, 2),
                "ilr": round(lk / max(1, len(its)) * 100, 1),
                "sim": round(float(np.mean([m["sim"] for m, _ in its])), 4),
                "rms_db": round(float(np.mean([m["rms_db"] for m, _ in its])), 2),
                "wps": round(float(np.mean([m["wps"] for m, _ in its])), 2),
                "f0": round(float(np.mean(f0v)) if f0v else 0.0, 1),
                "f0_std": round(float(np.mean([m["f0_std"] for m, _ in its])), 1),
                "vfrac": round(float(np.mean([m["voiced_frac"] for m, _ in its])), 3),
                "hf4k": round(float(np.mean([m["hf4k"] for m, _ in its])), 4),
            }
        all_summary[m_name] = per_st
        print(f"\n=== {m_name} ===")
        for st in STYLES:
            r = per_st[st]
            print(
                f"  {st:9s} | WER={r['wer']:5.2f}% ILR={r['ilr']:4.1f}% SIM={r['sim']:.4f} "
                f"| dB={r['rms_db']:5.1f} wps={r['wps']:4.2f} F0={r['f0']:5.1f} (sd={r['f0_std']:4.1f}) vfrac={r['vfrac']:.3f} HF4k={r['hf4k']:.4f}"
            )
    (out_root / "summary_style_cfg.json").write_text(json.dumps(all_summary, indent=2))
    print(f"\nSaved -> {out_root / 'summary_style_cfg.json'}")


if __name__ == "__main__":
    main()
