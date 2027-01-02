"""Zero-training Codec v1 Bottleneck Diagnostic: Encoder Bottleneck vs Decoder Bottleneck?

Evaluates on 40 pairs from dev200.json:
  (A) GT target wav vs prompt wav (Human Oracle SIM_prompt)
  (B) Frozen pretrained 7M-hr GAN Mimi continuous 512d (no RVQ)
  (C) Frozen pretrained 7M-hr GAN Mimi 8-RVQ
  (D) Current mimi-vae-32d-v1 (mu -> v1 from_latent -> v1 fine-tuned decoder)
  (E) Swap-only: v1 mu -> v1 from_latent -> FROZEN original GAN Mimi decoder
  (F) Linear Ridge (v1 mu with +-2 frame context -> orig Mimi 512d continuous & 8-RVQ) -> FROZEN original GAN Mimi decoder!
      Fits Ridge on 150 other dev200 utterances (held-out from the 40 test pairs) to avoid leakage!
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from transformers import MimiModel

from mot_speech.codec.mimi_vae import HOP, SR, load_mimi_vae
from mot_speech.utils.speaker_utils import CampplusExtractor

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
MIMI_DIR = ROOT / "pretrained_models/mimi"
V1_CKPT = ROOT / "runs/mimi-vae/mimi-vae-32d-v1/last.pt"
CAMPPLUS = ROOT / "pretrained_models/acoustic_backend/campplus.onnx"
DEV_JSON = ROOT / "runs/mot-v1/benchmarks/dev200.json"


def load_wav_24k(path: str) -> torch.Tensor:
    w, sr = torchaudio.load(path)
    w = w.mean(0)
    if sr != SR:
        w = torchaudio.functional.resample(w, sr, SR)
    n = w.numel()
    pad = (HOP - (n % HOP)) % HOP
    if pad:
        w = F.pad(w, (0, pad))
    return w


def make_ctx_feats(z: np.ndarray, half_win: int = 2) -> np.ndarray:
    """z: [T, D] -> [T, (2*half_win+1)*D] with edge replicate padding."""
    T, D = z.shape
    zp = np.pad(z, ((half_win, half_win), (0, 0)), mode="edge")
    return np.concatenate([zp[i : i + T] for i in range(2 * half_win + 1)], axis=1)


def fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    # Add bias term
    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    d = Xc.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d, dtype=np.float64), Xc.T @ Yc)
    b = mu_y - mu_x @ W
    return W.astype(np.float32), b.astype(np.float32)


@torch.no_grad()
def mimi_cont_encode(mimi: MimiModel, wav: torch.Tensor) -> torch.Tensor:
    emb = mimi.encoder(wav)
    emb = mimi.encoder_transformer(emb.transpose(1, 2))[0].transpose(1, 2)
    emb = mimi.downsample(emb)
    return emb.transpose(1, 2).contiguous()  # [B, T, 512]


@torch.no_grad()
def mimi_cont_decode(mimi: MimiModel, emb_512: torch.Tensor) -> torch.Tensor:
    emb = mimi.upsample(emb_512.transpose(1, 2).contiguous())
    emb = mimi.decoder_transformer(emb.transpose(1, 2))[0].transpose(1, 2)
    return mimi.decoder(emb)


@torch.no_grad()
def mimi_rvq8_latent(mimi: MimiModel, wav: torch.Tensor) -> torch.Tensor:
    codes = mimi.encode(wav, num_quantizers=8).audio_codes  # [B, 8, T]
    emb = mimi.quantizer.decode(codes)  # [B, 512, T]
    return emb.transpose(1, 2).contiguous()  # [B, T, 512]


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().view(1, -1), b.float().view(1, -1)).item()


@torch.no_grad()
def main():
    device = torch.device("cuda:0")
    print(f"[diag] Device: {torch.cuda.get_device_name(device)}", flush=True)

    mimi = MimiModel.from_pretrained(MIMI_DIR, local_files_only=True).to(device).eval()
    vae = load_mimi_vae(str(V1_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    spk_ext = CampplusExtractor(CAMPPLUS, num_threads=2)

    ds = json.loads(DEV_JSON.read_text(encoding="utf-8"))
    utts = ds["utterances"]
    test_pairs = ds["pairs"][:40]
    test_uids = {p["target_utt_id"] for p in test_pairs} | {p["prompt_utt_id"] for p in test_pairs}
    fit_uids = [uid for uid in utts.keys() if uid not in test_uids][:160]
    print(f"[diag] Fit Ridge on {len(fit_uids)} held-out dev200 utts; test on {len(test_pairs)} pairs.", flush=True)

    # 1. Collect (v1_mu, orig_cont_512, orig_rvq8_512) on fit_uids
    X_fit_list, Yc_fit_list, Yr_fit_list = [], [], []
    for uid in fit_uids:
        w = load_wav_24k(utts[uid]["wav_path"]).to(device).view(1, 1, -1)
        mu = vae.encode(w, sample=False)["mu"][0].float().cpu().numpy()  # [T, 32]
        zc = mimi_cont_encode(mimi, w)[0].float().cpu().numpy()          # [T, 512]
        zr = mimi_rvq8_latent(mimi, w)[0].float().cpu().numpy()          # [T, 512]
        T = min(len(mu), len(zc), len(zr))
        X_fit_list.append(make_ctx_feats(mu[:T], half_win=2))
        Yc_fit_list.append(zc[:T])
        Yr_fit_list.append(zr[:T])

    X_fit = np.concatenate(X_fit_list, axis=0).astype(np.float64)
    Yc_fit = np.concatenate(Yc_fit_list, axis=0).astype(np.float64)
    Yr_fit = np.concatenate(Yr_fit_list, axis=0).astype(np.float64)
    print(f"[diag] Ridge fit frames={X_fit.shape[0]}, feat_dim={X_fit.shape[1]}", flush=True)

    Wc, bc = fit_ridge(X_fit, Yc_fit, lam=100.0)
    Wr, br = fit_ridge(X_fit, Yr_fit, lam=100.0)

    # Also test causal-only context [t-4..t] (zero future lookahead!)
    def make_causal_ctx(z: np.ndarray, k: int = 5) -> np.ndarray:
        T, D = z.shape
        zp = np.pad(z, ((k - 1, 0), (0, 0)), mode="edge")
        return np.concatenate([zp[i : i + T] for i in range(k)], axis=1)

    Xc_fit = np.concatenate([make_causal_ctx(x[:, 64:96], k=5) for x in X_fit_list], axis=0).astype(np.float64)
    Wr_causal, br_causal = fit_ridge(Xc_fit, Yr_fit, lam=100.0)

    # 2. Evaluate all regimes on 40 test pairs
    regimes = [
        "A_gt_oracle",
        "B_orig_mimi_cont512",
        "C_orig_mimi_rvq8",
        "D_v1_vae_current",
        "E_v1_proj_to_orig_mimi_dec",
        "F1_ridge_ctx5_to_orig_cont512",
        "F2_ridge_ctx5_to_orig_rvq8",
        "F3_ridge_causal5_to_orig_rvq8",
    ]
    stats = {r: {"sim_resyn": [], "sim_prompt": []} for r in regimes}
    r2_cont_num, r2_cont_den = 0.0, 0.0
    r2_rvq_num, r2_rvq_den = 0.0, 0.0
    cos_cont_l, cos_rvq_l = [], []
    y_c_mean = Yc_fit.mean(axis=0, keepdims=True)
    y_r_mean = Yr_fit.mean(axis=0, keepdims=True)

    spk_cache: dict[str, torch.Tensor] = {}

    def get_gt_spk(uid: str) -> torch.Tensor:
        if uid not in spk_cache:
            spk_cache[uid] = spk_ext.extract_file(utts[uid]["wav_path"])
        return spk_cache[uid]

    def wav_to_spk(w_tensor: torch.Tensor) -> torch.Tensor:
        # w_tensor: [1, 1, L] at 24kHz -> extract via CampplusExtractor
        w1 = w_tensor.squeeze().detach().cpu().float()
        return spk_ext.extract_waveform(w1, SR)

    for p in test_pairs:
        p_uid, t_uid = p["prompt_utt_id"], p["target_utt_id"]
        spk_p = get_gt_spk(p_uid)
        spk_t = get_gt_spk(t_uid)
        stats["A_gt_oracle"]["sim_resyn"].append(1.0)
        stats["A_gt_oracle"]["sim_prompt"].append(cos_sim(spk_t, spk_p))

        w = load_wav_24k(utts[t_uid]["wav_path"]).to(device).view(1, 1, -1)
        # B: orig mimi cont 512
        zc = mimi_cont_encode(mimi, w)
        wb = mimi_cont_decode(mimi, zc)
        sb = wav_to_spk(wb)
        stats["B_orig_mimi_cont512"]["sim_resyn"].append(cos_sim(sb, spk_t))
        stats["B_orig_mimi_cont512"]["sim_prompt"].append(cos_sim(sb, spk_p))

        # C: orig mimi rvq8
        zr = mimi_rvq8_latent(mimi, w)
        wc = mimi_cont_decode(mimi, zr)
        sc = wav_to_spk(wc)
        stats["C_orig_mimi_rvq8"]["sim_resyn"].append(cos_sim(sc, spk_t))
        stats["C_orig_mimi_rvq8"]["sim_prompt"].append(cos_sim(sc, spk_p))

        # D: v1 current
        mu = vae.encode(w, sample=False)["mu"]
        wd, emb_v1 = vae.decode(mu)
        sd = wav_to_spk(wd)
        stats["D_v1_vae_current"]["sim_resyn"].append(cos_sim(sd, spk_t))
        stats["D_v1_vae_current"]["sim_prompt"].append(cos_sim(sd, spk_p))

        # E: v1 emb_512 -> frozen orig GAN Mimi decoder
        we = mimi_cont_decode(mimi, emb_v1)
        se = wav_to_spk(we)
        stats["E_v1_proj_to_orig_mimi_dec"]["sim_resyn"].append(cos_sim(se, spk_t))
        stats["E_v1_proj_to_orig_mimi_dec"]["sim_prompt"].append(cos_sim(se, spk_p))

        # F1 / F2 / F3: linear Ridge from frozen v1 mu -> orig Mimi 512d -> frozen orig GAN Mimi decoder
        mu_np = mu[0].float().cpu().numpy()
        zc_np = zc[0].float().cpu().numpy()
        zr_np = zr[0].float().cpu().numpy()
        T = min(len(mu_np), len(zc_np), len(zr_np))
        xf = make_ctx_feats(mu_np[:T], half_win=2)
        xc = make_causal_ctx(mu_np[:T], k=5)

        pred_c = xf @ Wc + bc
        pred_r = xf @ Wr + br
        pred_rc = xc @ Wr_causal + br_causal

        r2_cont_num += float(np.sum((zc_np[:T] - pred_c) ** 2))
        r2_cont_den += float(np.sum((zc_np[:T] - y_c_mean) ** 2))
        r2_rvq_num += float(np.sum((zr_np[:T] - pred_r) ** 2))
        r2_rvq_den += float(np.sum((zr_np[:T] - y_r_mean) ** 2))
        cos_cont_l.append(float(np.mean(np.sum(pred_c * zc_np[:T], axis=1) / (np.linalg.norm(pred_c, axis=1) * np.linalg.norm(zc_np[:T], axis=1) + 1e-8))))
        cos_rvq_l.append(float(np.mean(np.sum(pred_r * zr_np[:T], axis=1) / (np.linalg.norm(pred_r, axis=1) * np.linalg.norm(zr_np[:T], axis=1) + 1e-8))))

        for key, pred_arr in [
            ("F1_ridge_ctx5_to_orig_cont512", pred_c),
            ("F2_ridge_ctx5_to_orig_rvq8", pred_r),
            ("F3_ridge_causal5_to_orig_rvq8", pred_rc),
        ]:
            t_emb = torch.from_numpy(pred_arr).unsqueeze(0).to(device=device, dtype=torch.float32)
            wf = mimi_cont_decode(mimi, t_emb)
            sf = wav_to_spk(wf)
            stats[key]["sim_resyn"].append(cos_sim(sf, spk_t))
            stats[key]["sim_prompt"].append(cos_sim(sf, spk_p))

    r2_c = 1.0 - r2_cont_num / max(1e-8, r2_cont_den)
    r2_r = 1.0 - r2_rvq_num / max(1e-8, r2_rvq_den)
    print(f"\n[Ridge Predictability from Frozen v1 mu(32d, ctx5) -> Orig Mimi 512d]")
    print(f"  -> orig_cont_512: R2={r2_c:.4f}, mean_cos={np.mean(cos_cont_l):.4f}")
    print(f"  -> orig_rvq8_512: R2={r2_r:.4f}, mean_cos={np.mean(cos_rvq_l):.4f}")

    print("\n================ CODEC V1 BOTTLENECK DIAGNOSTIC (40 dev200 pairs) ================")
    print(f"{'Regime':34s} | {'SIM_resyn':>10s} | {'SIM_prompt':>10s}")
    print("-" * 62)
    out = {"ridge_r2_cont512": round(r2_c, 4), "ridge_r2_rvq8": round(r2_r, 4), "regimes": {}}
    for r in regimes:
        sr = float(np.mean(stats[r]["sim_resyn"]))
        sp = float(np.mean(stats[r]["sim_prompt"]))
        out["regimes"][r] = {"sim_resyn": round(sr, 4), "sim_prompt": round(sp, 4)}
        print(f"{r:34s} | {sr:10.4f} | {sp:10.4f}")

    out_p = ROOT / "runs/mot-v1/diag_codec_v1_bottleneck.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
