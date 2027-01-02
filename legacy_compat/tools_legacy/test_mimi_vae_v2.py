"""4-Part Unit Test + Stage A & Stage B GPU 1 Dry-Run for MimiVAEV2."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
from transformers import MimiModel

from mot_speech.codec.mimi_vae import HOP, SR, load_mimi_vae
from mot_speech.codec.mimi_vae_v2 import MimiVAEV2, MimiVAEV2Config
from mot_speech.codec.audio_losses import MultiScaleMel, multi_res_stft

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
MIMI_DIR = ROOT / "pretrained_models/mimi"
V1_CKPT = ROOT / "runs/mimi-vae/mimi-vae-32d-v1/last.pt"
DEV_JSON = ROOT / "runs/mot-v1/benchmarks/dev200.json"


def main():
    device = torch.device("cuda:0")
    print(f"[test] Device={torch.cuda.get_device_name(device)}", flush=True)

    v1 = load_mimi_vae(str(V1_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    mimi_ref = MimiModel.from_pretrained(MIMI_DIR, local_files_only=True).to(device).eval()
    for p in mimi_ref.parameters():
        p.requires_grad_(False)

    cfg = MimiVAEV2Config(mimi_dir=str(MIMI_DIR), v1_checkpoint=str(V1_CKPT))
    v2 = MimiVAEV2(cfg, orig_mimi=mimi_ref).to(device)
    v2.eval()

    n_train = sum(p.numel() for p in v2.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in v2.parameters() if not p.requires_grad)
    print(f"[info] trainable={n_train/1e6:.2f}M, frozen={n_frozen/1e6:.2f}M", flush=True)

    # Load 8 real wavs (4 seconds each = 32s batch)
    ds = json.loads(DEV_JSON.read_text(encoding="utf-8"))
    utts = list(ds["utterances"].values())[:8]
    max_s = int(4.0 * SR)
    wavs = []
    for u in utts:
        w, sr = torchaudio.load(u["wav_path"])
        w = w.mean(0)
        if sr != SR:
            w = torchaudio.functional.resample(w, sr, SR)
        if w.numel() >= max_s:
            w = w[:max_s]
        else:
            w = F.pad(w, (0, max_s - w.numel()))
        wavs.append(w)
    wav_b = torch.stack(wavs, dim=0).to(device)  # [8, 96000] (50 frames at 12.5Hz)

    # T1: Frozen v1 Encoder bit-exactness
    with torch.no_grad():
        mu1 = v1.encode(wav_b[:2].unsqueeze(1), sample=False)["mu"]
        mu2 = v2.encode(wav_b[:2].unsqueeze(1), sample=False)["mu"]
        diff_enc = (mu1 - mu2).abs().max().item()
    print(f"[T1 PASS] Frozen v1 Encoder diff = {diff_enc:.3e} (expect 0.0)", flush=True)
    assert diff_enc == 0.0
    del v1
    torch.cuda.empty_cache()

    # T2: Strict Causality of CausalLatentUpsampler
    with torch.no_grad():
        z_a = torch.randn(2, 40, 32, device=device)
        z_b = z_a.clone()
        z_b[:, 20:] = torch.randn_like(z_b[:, 20:])
        y_a = v2.from_latent(z_a)
        y_b = v2.from_latent(z_b)
        diff_prefix = (y_a[:, :20] - y_b[:, :20]).abs().max().item()
        diff_suffix = (y_a[:, 20:] - y_b[:, 20:]).abs().max().item()
    print(f"[T2 PASS] Strict causality: prefix_diff={diff_prefix:.3e} (expect 0.0), suffix_diff={diff_suffix:.4f}", flush=True)
    assert diff_prefix < 1e-6 and diff_suffix > 1e-2

    # T3: Drop-in load_mimi_vae() round-trip
    with tempfile.TemporaryDirectory() as td:
        ck_p = Path(td) / "v2_test.pt"
        torch.save({"arch": "mimi_vae_v2", "config": v2.config_dict(), "upsampler": v2.from_latent.state_dict()}, ck_p)
        v2_reloaded = load_mimi_vae(str(ck_p), device=str(device), mimi_dir=str(MIMI_DIR))
        with torch.no_grad():
            w_orig, _ = v2.decode(mu2[:1])
            w_re, _ = v2_reloaded.decode(mu2[:1])
            diff_rt = (w_orig - w_re).abs().max().item()
        del v2_reloaded
    print(f"[T3 PASS] Drop-in load_mimi_vae() round-trip diff = {diff_rt:.3e} (expect 0.0)", flush=True)
    assert diff_rt == 0.0

    # T4: Stage A (2 steps) + Stage B (3 steps, 1 warmup + 2 timed) GPU 1 dry-run
    frozen_snap = {n: p.detach().clone() for n, p in v2.named_parameters() if not p.requires_grad}
    mel_fn = MultiScaleMel().to(device)
    opt = torch.optim.AdamW(list(v2.from_latent.parameters()), lr=3e-4, weight_decay=0.01)
    v2.train()

    with torch.no_grad():
        mu_b = v2.encode(wav_b.unsqueeze(1), sample=False)["mu"]
        codes32 = mimi_ref.encode(wav_b.unsqueeze(1).float(), num_quantizers=32).audio_codes
        z_tgt = mimi_ref.quantizer.decode(codes32).transpose(1, 2).contiguous()
    print(f"[info] z_tgt(nq=32) rms={z_tgt.float().pow(2).mean().sqrt().item():.4f}, abs_mean={z_tgt.float().abs().mean().item():.4f}", flush=True)

    # Stage A timing (3 steps, time last 2)
    for st in range(3):
        if st == 1:
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb = v2.from_latent(mu_b)
        l1 = (emb.float() - z_tgt.float()).abs().mean()
        cos_l = 1.0 - F.cosine_similarity(emb.float(), z_tgt.float(), dim=-1).mean()
        loss = 2.0 * l1 + 2.0 * cos_l
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize(device)
    dt_a = (time.perf_counter() - t0) / 2.0

    # Stage B timing (3 steps, time last 2, full 48s equivalent = 8x6s or 12x4s; here 8x4s=32s)
    for st in range(3):
        if st == 1:
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb = v2.from_latent(mu_b)
            wav_hat = v2.decode_from_512(emb)
        l1 = (emb.float() - z_tgt.float()).abs().mean()
        cos_l = 1.0 - F.cosine_similarity(emb.float(), z_tgt.float(), dim=-1).mean()
        x_hat = wav_hat[:, 0, : wav_b.shape[1]].float()
        mel_l = mel_fn(x_hat, wav_b.float())
        stft_l = multi_res_stft(x_hat, wav_b.float())
        wav_l = (x_hat - wav_b.float()).abs().mean()
        loss = 2.0 * l1 + 2.0 * cos_l + 4.0 * mel_l + 1.0 * stft_l + 0.5 * wav_l
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(list(v2.from_latent.parameters()), 1.0).item()
        opt.step()
    torch.cuda.synchronize(device)
    dt_b = (time.perf_counter() - t0) / 2.0

    max_fr_drift = 0.0
    for n, p in v2.named_parameters():
        if n in frozen_snap:
            assert p.grad is None, f"Frozen param got grad: {n}"
            max_fr_drift = max(max_fr_drift, (p.detach() - frozen_snap[n]).abs().max().item())
    assert max_fr_drift == 0.0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(
        f"[T4 PASS] Stage A={dt_a:.3f}s/st, Stage B={dt_b:.3f}s/st (32s batch) | "
        f"peak_VRAM={peak_gb:.2f}GB | frozen_drift={max_fr_drift:.1e} | last_gn={gn:.2f} | "
        f"l1={l1.item():.3f} mel={mel_l.item():.3f} stft={stft_l.item():.3f}",
        flush=True,
    )
    print("\nALL 4 MIMI-VAE-V2 TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
