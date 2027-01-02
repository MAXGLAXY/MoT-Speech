"""Full 40-pair dev40 Codec Gate for 12.5 Hz Mimi-32d Continuous Gaussian VAE.

Evaluates 3 regimes on the exact same 40 dev-clean zero-shot pairs:
  1. vae_mu      : deterministic z = mu               -> clean continuous VAE ceiling
  2. vae_sample  : stochastic z = mu + std * eps      -> VAE sampling fidelity
  3. vae_noisy25 : perturbed z = mu + 0.25 * N(0, I)  -> Stage-2 Flow Head noise immunity!

Also reports 32d latent per-channel std, KL, adj_cos, WavLM sem_cos, m25 trembling, and fp32 dec_rtf.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from transformers import MimiModel

from mot_speech.codec.mimi_vae import HOP, SR, load_mimi_vae
from mot_speech.utils.speaker_utils import CampplusExtractor
from mot_speech.codec.audio_losses import MultiScaleMel
from mot_speech.utils.wer_eval import compute_sdi, normalize_wer_text, transcribe_batch_faster_whisper


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--mimi-dir", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--campplus-onnx", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--faster-whisper-dir", default="/home/guozhengwei/projects/DiTReducio/checkpoints/eval/faster-whisper-large-v3")
    p.add_argument("--faster-whisper-python", default="/home/guozhengwei/projects/DiTReducio/.venv/bin/python")
    p.add_argument("--limit-pairs", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def audio_tremble_stats(wav_np: np.ndarray, sr: int = SR) -> tuple[float, float]:
    nfft = 1024
    if len(wav_np) < nfft + 256:
        return 0.0, 0.0
    frames = np.lib.stride_tricks.sliding_window_view(wav_np, nfft)[::256] * np.hanning(nfft)
    mag = np.abs(np.fft.rfft(frames, axis=1)) + 1e-8
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    hf_4k = float(np.sum(mag[:, freqs >= 4000] ** 2) / (np.sum(mag ** 2) + 1e-12))

    win, hop = int(sr * 0.01), int(sr * 0.005)
    if len(wav_np) < win + hop * 32:
        return hf_4k, 0.0
    ef = np.lib.stride_tricks.sliding_window_view(wav_np, win)[::hop]
    env = np.sqrt(np.mean(ef ** 2, axis=1) + 1e-10)
    env -= env.mean()
    spec = np.abs(np.fft.rfft(env))
    efreqs = np.fft.rfftfreq(len(env), d=hop / sr)
    tot = np.sum(spec ** 2) + 1e-12
    m25 = float(np.sum(spec[(efreqs >= 23) & (efreqs <= 27)] ** 2) / tot)
    return hf_4k, m25


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae = load_mimi_vae(str(args.checkpoint), device=str(device), mimi_dir=str(args.mimi_dir))
    mimi_ref = MimiModel.from_pretrained(args.mimi_dir, local_files_only=True).to(device).eval()
    mel_fn = MultiScaleMel().to(device)
    spk_ext = CampplusExtractor(args.campplus_onnx, num_threads=2)

    ds = json.loads(args.dataset.read_text(encoding="utf-8"))
    utts = ds["utterances"]
    pairs = ds["pairs"][:args.limit_pairs] if args.limit_pairs else ds["pairs"]

    modes = ["vae_mu", "vae_sample", "vae_noisy25"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for m in modes:
        (args.out_dir / m).mkdir(parents=True, exist_ok=True)

    per_mode = {m: {"mel": [], "sim_resyn": [], "sim_prompt": [], "hf4k": [], "m25": [], "dec_s": 0.0, "dur_s": 0.0} for m in modes}
    mu_all, adj_l, kl_l, sem_cos_l = [], [], [], []
    spk_cache: dict[str, torch.Tensor] = {}

    def get_spk(p: str) -> torch.Tensor:
        if p not in spk_cache:
            spk_cache[p] = spk_ext.extract_file(p)
        return spk_cache[p]

    # Warmup
    u0 = utts[pairs[0]["target_utt_id"]]
    w0, sr0 = torchaudio.load(u0["wav_path"])
    w0 = w0.mean(0)
    if sr0 != SR:
        w0 = torchaudio.functional.resample(w0, sr0, SR)
    w0p = F.pad(w0, (0, (-w0.numel()) % HOP)).unsqueeze(0).unsqueeze(0).to(device)
    _ = vae.decode(vae.encode(w0p, sample=False)["mu"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    gen = torch.Generator(device=device).manual_seed(args.seed)
    for idx, pair in enumerate(pairs):
        pu = utts[pair["prompt_utt_id"]]
        tu = utts[pair["target_utt_id"]]
        wav, sr = torchaudio.load(tu["wav_path"])
        wav = wav.mean(0)
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        orig_n = wav.numel()
        dur_s = orig_n / float(SR)
        w_pad = F.pad(wav, (0, (-orig_n) % HOP)).unsqueeze(0).to(device)

        p_spk = get_spk(pu["wav_path"])
        t_spk = get_spk(tu["wav_path"])

        enc = vae.encode(w_pad.unsqueeze(1), sample=True, generator=gen)
        mu, logvar, z_smp = enc["mu"], enc["logvar"], enc["z"]
        mu_all.append(mu[0].cpu())
        kl_l.append((-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())).mean().item())
        if mu.shape[1] > 1:
            adj_l.append(F.cosine_similarity(mu[0, 1:], mu[0, :-1], dim=-1).mean().item())

        c0 = mimi_ref.encode(w_pad.unsqueeze(1), num_quantizers=1).audio_codes
        z_sem_ref = mimi_ref.quantizer.semantic_residual_vector_quantizer.decode(c0).transpose(1, 2)
        sem_cos_l.append(F.cosine_similarity(vae.sem_head(mu.float()), z_sem_ref.float(), dim=-1).mean().item())

        z_n25 = mu + 0.25 * torch.randn(mu.shape, device=device, dtype=mu.dtype, generator=gen)
        gt_t = wav.unsqueeze(0).to(device)

        for m, z_in in [("vae_mu", mu), ("vae_sample", z_smp), ("vae_noisy25", z_n25)]:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            y_full, _ = vae.decode(z_in)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0

            y = y_full[0, 0, :orig_n].clamp(-1.0, 1.0)
            wav_out = y.unsqueeze(0).cpu()
            torchaudio.save(str(args.out_dir / m / f"pair-{idx:04d}.wav"), wav_out, SR)

            mel_val = mel_fn(y.unsqueeze(0), gt_t).item()
            g_emb = spk_ext.extract_waveform(wav_out, SR)
            sim_r = float(F.cosine_similarity(t_spk.unsqueeze(0), g_emb.unsqueeze(0)).item())
            sim_p = float(F.cosine_similarity(p_spk.unsqueeze(0), g_emb.unsqueeze(0)).item())
            hf4k, m25 = audio_tremble_stats(y.cpu().numpy(), SR)

            st = per_mode[m]
            st["mel"].append(mel_val)
            st["sim_resyn"].append(sim_r)
            st["sim_prompt"].append(sim_p)
            st["hf4k"].append(hf4k)
            st["m25"].append(m25)
            st["dec_s"] += dt
            st["dur_s"] += dur_s

    all_paths = [str(args.out_dir / m / f"pair-{idx:04d}.wav") for m in modes for idx in range(len(pairs))]
    all_hyps = transcribe_batch_faster_whisper(all_paths, args.faster_whisper_dir, args.faster_whisper_python)

    mu_cat = torch.cat(mu_all, dim=0)
    ch_mean = mu_cat.mean(dim=0)
    ch_std = mu_cat.std(dim=0)
    summary = {
        "checkpoint": str(args.checkpoint),
        "n_pairs": len(pairs),
        "latent_dim": vae.cfg.latent_dim,
        "kl": round(float(np.mean(kl_l)), 4),
        "sem_cos": round(float(np.mean(sem_cos_l)), 4),
        "z_adj_cos": round(float(np.mean(adj_l)), 4),
        "z_ch_mean_absmax": round(float(ch_mean.abs().max().item()), 4),
        "z_ch_std": [round(ch_std.min().item(), 4), round(ch_std.median().item(), 4), round(ch_std.max().item(), 4)],
        "modes": {},
    }
    print(
        f"=== Mimi-32d-VAE Latent Health === KL={summary['kl']} sem_cos={summary['sem_cos']} "
        f"adj_cos={summary['z_adj_cos']} ch_std={summary['z_ch_std']} mean_absmax={summary['z_ch_mean_absmax']}",
        flush=True,
    )

    off = 0
    for m in modes:
        hyps = all_hyps[off:off + len(pairs)]
        off += len(pairs)
        S = D = I = R = 0
        for pair, hyp in zip(pairs, hyps):
            ref = utts[pair["target_utt_id"]]["text"]
            s, d, ins, r = compute_sdi(normalize_wer_text(ref).split(), normalize_wer_text(hyp).split())
            S += s; D += d; I += ins; R += r
        st = per_mode[m]
        wer = (S + D + I) / max(1, R)
        row = {
            "wer": round(wer, 4),
            "sdi": f"{S}/{D}/{I}",
            "ref_words": R,
            "sim_resyn": round(float(np.mean(st["sim_resyn"])), 4),
            "sim_prompt": round(float(np.mean(st["sim_prompt"])), 4),
            "mel_l1": round(float(np.mean(st["mel"])), 4),
            "hf_4k": round(float(np.mean(st["hf4k"])), 5),
            "m25": round(float(np.mean(st["m25"])), 5),
            "dec_rtf": round(st["dec_s"] / max(st["dur_s"], 1e-6), 5),
        }
        summary["modes"][m] = row
        print(
            f"[{m:14s}] WER={wer*100:5.2f}% ({row['sdi']}) SIMresyn={row['sim_resyn']:.4f} "
            f"SIMprompt={row['sim_prompt']:.4f} mel={row['mel_l1']:.4f} "
            f"hf4k={row['hf_4k']:.5f} m25={row['m25']:.5f} dec_rtf={row['dec_rtf']:.5f}",
            flush=True,
        )

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
