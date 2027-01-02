"""Fast (~2-3 min) Step 3 Review Diagnostics:
  1. Subset audit: how many of the n=20 Step 3 pairs have is_hard_text=True?
  2. U_spk negative control: random isotropic vectors & Parler/Expresso overlap + verify ||v_orth|| == ||v_raw||.
  3. Hidden-state activity check (alpha=0 vs alpha=+8.0 on L7,L8,L14):
     dump per-layer hidden max_abs_diff & rel_l2 AFTER RMSNorm + final W_speech h_t diff + z_hat[0] & full z_hat diff.
  4. CFG cancellation check (n=20 same dev200 pairs):
     (a) cfg=1.0 (no CFG) at baseline(0), parler_exp(+4, +8), parler_fast(+5), expresso_happy(+6)
     (b) cfg=2.0 with cond-only steering (out[0] += alpha*v, out[1] untouched) at parler_exp(+4, +8), parler_fast(+5)
"""
from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
from tools.run_phase4_2_llm_probes import (
    ADAPTER_CKPT,
    CV2_DIR,
    DEV200_JSON,
    DEV200_LAT,
    DEV200_SPK,
    LM_CKPT,
    QWEN_DIR,
    SR,
    extract_prosody_features,
    load_wav_1d,
)
from tools.run_step3_routeA_probe_and_steer import (
    render_from_z,
    speech_steering_hooks,
    wps_from_text_dur,
)

STEP3_DIR = Path("/home/guozhengwei/projects/cosyvoice2-speed/runs/mot-v1/step3_routeA_probe")


@contextlib.contextmanager
def speech_steering_cond_only_hooks(lm, layer_vectors: dict[int, torch.Tensor], alpha: float):
    """Steers ONLY batch index 0 (cond branch) when batch_cfg=True, so CFG amplifies instead of cancelling."""
    if alpha == 0.0 or not layer_vectors:
        yield
        return
    hooks = []
    for l_idx, vec in layer_vectors.items():
        v_add = (float(alpha) * vec).view(1, 1, -1)

        def _make_hook(va: torch.Tensor):
            def _fn(_mod, _inp, out):
                va_d = va.to(device=out.device, dtype=out.dtype)
                out2 = out.clone()
                if out2.shape[1] == 1:
                    out2[0:1, :, :] = out2[0:1, :, :] + va_d
                else:
                    out2[0:1, -1:, :] = out2[0:1, -1:, :] + va_d
                return out2
            return _fn

        hooks.append(lm.speech_decoder.layers[l_idx].self_attn.o_proj.register_forward_hook(_make_hook(v_add)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.inference_mode()
def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Audit n=20 subset & U_spk negative controls
    dev_ds = json.loads(DEV200_JSON.read_text(encoding="utf-8"))
    dev_utts, dev_pairs = dev_ds["utterances"], dev_ds["pairs"]
    r3 = json.loads((STEP3_DIR / "report_step3.json").read_text(encoding="utf-8"))
    s3_rows = r3["cond_rows"]["baseline_a0.0"]
    s3_pidxs = [r["pair_idx"] for r in s3_rows]
    n_hard = sum(1 for i in s3_pidxs if dev_utts[dev_pairs[i]["target_utt_id"]].get("is_hard_text", False))
    n_tot_hard_dev200 = sum(1 for p in dev_pairs if dev_utts[p["target_utt_id"]].get("is_hard_text", False))
    print(f"[1. Subset Audit] Step 3 n={len(s3_pidxs)} pair_idxs={s3_pidxs}", flush=True)
    print(f"    is_hard_text count in Step 3 n=20: {n_hard}/{len(s3_pidxs)} ({100*n_hard/len(s3_pidxs):.1f}%) vs full dev200: {n_tot_hard_dev200}/{len(dev_pairs)} ({100*n_tot_hard_dev200/len(dev_pairs):.1f}%)", flush=True)

    # 2. U_spk negative controls & norm check
    sv = torch.load(STEP3_DIR / "step3_steering_vectors.pt", map_location="cpu", weights_only=True)
    golden = sv["golden_layers"]
    rng = np.random.default_rng(42)
    print("\n[2. U_spk Negative Control & Norm Verification]", flush=True)
    neg_ctrl = {}
    for l in golden:
        U = sv["U_spk_layers"][l].numpy().astype(np.float64)
        rand_v = rng.standard_normal((1000, U.shape[0]))
        rand_v /= (np.linalg.norm(rand_v, axis=1, keepdims=True) + 1e-12)
        rand_ov = float(np.mean(np.sum((rand_v @ U) ** 2, axis=1)))

        v_raw = sv["raw_steering_vecs"]["expresso_happy"][l].numpy().astype(np.float64)
        v_orth = sv["orth_steering_vecs"]["expresso_happy"][l].numpy().astype(np.float64)
        hap_ov = float(np.linalg.norm(U.T @ v_raw) ** 2 / (np.linalg.norm(v_raw) ** 2 + 1e-12))
        orth_ov = float(np.linalg.norm(U.T @ v_orth) ** 2 / (np.linalg.norm(v_orth) ** 2 + 1e-12))
        nratio = float(np.linalg.norm(v_orth) / (np.linalg.norm(v_raw) + 1e-12))

        v_pexp = sv["raw_steering_vecs"]["parler_expressive_vs_monotone"][l].numpy().astype(np.float64)
        pexp_ov = float(np.linalg.norm(U.T @ v_pexp) ** 2 / (np.linalg.norm(v_pexp) ** 2 + 1e-12))
        v_pfast = sv["raw_steering_vecs"]["parler_fast_vs_slow"][l].numpy().astype(np.float64)
        pfast_ov = float(np.linalg.norm(U.T @ v_pfast) ** 2 / (np.linalg.norm(v_pfast) ** 2 + 1e-12))

        neg_ctrl[f"L{l}"] = {
            "rand_isotropic_ov": round(rand_ov, 4),
            "parler_exp_ov": round(pexp_ov, 4),
            "parler_fast_ov": round(pfast_ov, 4),
            "expresso_happy_raw_ov": round(hap_ov, 4),
            "expresso_happy_orth_ov": round(orth_ov, 8),
            "orth_to_raw_norm_ratio": round(nratio, 6),
        }
        print(f"  L{l:02d} | rand_iso={rand_ov:.4f} (theory 32/896=0.0357) | parler_exp={pexp_ov:.4f} | parler_fast={pfast_ov:.4f} | expresso_happy_raw={hap_ov:.4f} | after_orth={orth_ov:.2e} | ||v_orth||/||v_raw||={nratio:.6f}", flush=True)

    # Load model for (3) Hidden-state activity & (4) CFG=1.0 / Cond-only test
    tts = MoTStreamingTTS(LM_CKPT, ADAPTER_CKPT, QWEN_DIR, CV2_DIR, device=device, max_cache_len=512)
    dev_lat = torch.load(DEV200_LAT, map_location="cpu", weights_only=True)["latents"]
    dev_spk = torch.load(DEV200_SPK, map_location="cpu", weights_only=True)

    def get_lvecs(key: str) -> dict[int, torch.Tensor]:
        return {l: sv["orth_steering_vecs"][key][l].to(device=device, dtype=torch.float32) for l in golden}

    # 3. Hidden-State Activity Check (alpha=0 vs alpha=+8.0 on pair 0)
    print("\n[3. Hidden-State Activity Check (alpha=0 vs alpha=+8.0 parler_exp on pair 0)]", flush=True)
    p0 = dev_pairs[s3_pidxs[0]]
    pu0, tu0 = dev_utts[p0["prompt_utt_id"]], dev_utts[p0["target_utt_id"]]
    cid0, uid0 = tokenize_text_pair(tts.tok, pu0["text"], tu0["text"], device)
    pz0 = dev_lat[p0["prompt_utt_id"]].to(device=device, dtype=torch.float32)
    spk0 = dev_spk[p0["prompt_utt_id"]].to(device=device, dtype=torch.float32)
    lvecs_exp = get_lvecs("parler_expressive_vs_monotone")

    def capture_step0_hiddens(alpha: float):
        snaps = {}
        hooks = []
        watch_layers = [7, 8, 9, 14, 15, 23]
        for wl in watch_layers:
            def _mk(idx: int):
                def _fn(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    if idx not in snaps:
                        snaps[idx] = h[:, -1, :].detach().float().cpu()
                return _fn
            hooks.append(tts.lm.speech_decoder.layers[wl].register_forward_hook(_mk(wl)))
        try:
            gen = torch.Generator(device=device).manual_seed(1000 + s3_pidxs[0])
            with speech_steering_hooks(tts.lm, lvecs_exp, alpha, mode="ar"):
                z_hat, reason, _ = tts.lm.generate_latents(
                    cid0, uid0, pz0, speaker_emb=spk0, min_frames=4, max_frames=220,
                    stop_threshold=0.5, cfg_scale=2.0, nfe=4, noise_scale=0.5, sway_coef=-0.5,
                    batch_cfg=True, generator=gen,
                )
        finally:
            for h in hooks:
                h.remove()
        return snaps, z_hat.float().cpu(), reason

    sn0, z0, _ = capture_step0_hiddens(0.0)
    sn8, z8, _ = capture_step0_hiddens(8.0)
    act_report = {}
    for wl in [7, 8, 9, 14, 15, 23]:
        h0, h8 = sn0[wl][0], sn8[wl][0]
        d_max = float((h8 - h0).abs().max().item())
        d_rel = float((h8 - h0).norm().item() / (h0.norm().item() + 1e-12))
        cos_h = float(F.cosine_similarity(h0.unsqueeze(0), h8.unsqueeze(0)).item())
        norm_mod = tts.lm.speech_decoder.layers[wl + 1].input_layernorm if wl < 23 else tts.lm.speech_decoder.norm
        n0 = norm_mod(h0.to(device=device, dtype=tts.lm.start_speech.dtype)).float().cpu()
        n8 = norm_mod(h8.to(device=device, dtype=tts.lm.start_speech.dtype)).float().cpu()
        dn_rel = float((n8 - n0).norm().item() / (n0.norm().item() + 1e-12))
        act_report[f"L{wl}"] = {"max_abs_diff": round(d_max, 4), "rel_l2": round(d_rel, 4), "post_rmsnorm_rel_l2": round(dn_rel, 4), "cos": round(cos_h, 4)}
        print(f"  L{wl:02d} (step0 cond) | h_norm={h0.norm().item():6.2f} | diff_max={d_max:6.3f} | rel_l2={d_rel:.4f} | post_RMSNorm_rel_l2={dn_rel:.4f} | cos={cos_h:.4f}", flush=True)

    diff_c = sn8[23][0] - sn0[23][0]
    diff_u = sn8[23][1] - sn0[23][1]
    cos_cu = float(F.cosine_similarity(diff_c.unsqueeze(0), diff_u.unsqueeze(0)).item())
    t_min = min(z0.shape[0], z8.shape[0])
    z0_f0_rel = float((z8[0] - z0[0]).norm().item() / (z0[0].norm().item() + 1e-12))
    z_all_rel = float((z8[:t_min] - z0[:t_min]).norm().item() / (z0[:t_min].norm().item() + 1e-12))
    print(f"  L23 cond vs uncond shift cosine = {cos_cu:.4f} | z_hat[0] rel_l2 = {z0_f0_rel:.4f} | z_hat[:{t_min}] rel_l2 = {z_all_rel:.4f} | len(a0)={z0.shape[0]} vs len(a8)={z8.shape[0]}", flush=True)

    # 4. CFG=1.0 & Cond-Only CFG=2.0 Sweep on same n=20 dev200 pairs
    print("\n[4. CFG=1.0 & Cond-Only Steering Check (same n=20 dev200 pairs)]", flush=True)
    pcs = {}
    for idx in s3_pidxs:
        pu = dev_utts[dev_pairs[idx]["prompt_utt_id"]]
        w24 = load_wav_1d(pu["wav_path"], SR).to(device)
        pm = extract_cosyvoice2_mel(w24.unsqueeze(0)).transpose(1, 2).contiguous()
        pcs[idx] = tts.prepare_prompt(pu["text"], dev_lat[dev_pairs[idx]["prompt_utt_id"]], pm, dev_spk[dev_pairs[idx]["prompt_utt_id"]])

    cfg_tests = [
        ("cfg1_base_a0", "parler_expressive_vs_monotone", 0.0, 1.0, False),
        ("cfg1_pexp_a+4", "parler_expressive_vs_monotone", 4.0, 1.0, False),
        ("cfg1_pexp_a+8", "parler_expressive_vs_monotone", 8.0, 1.0, False),
        ("cfg1_pfast_a+5", "parler_fast_vs_slow", 5.0, 1.0, False),
        ("cfg1_happy_a+6", "expresso_happy", 6.0, 1.0, False),
        ("cfg2_condonly_pexp_a+4", "parler_expressive_vs_monotone", 4.0, 2.0, True),
        ("cfg2_condonly_pexp_a+8", "parler_expressive_vs_monotone", 8.0, 2.0, True),
        ("cfg2_condonly_pfast_a+5", "parler_fast_vs_slow", 5.0, 2.0, True),
    ]
    cfg_results = {}
    for name, vkey, alp, cfg_s, cond_only in cfg_tests:
        lvecs = get_lvecs(vkey)
        f0s, rmss, wpss, stops = [], [], [], []
        for idx in s3_pidxs:
            p = dev_pairs[idx]
            pu, tu = dev_utts[p["prompt_utt_id"]], dev_utts[p["target_utt_id"]]
            cid, uid = tokenize_text_pair(tts.tok, pu["text"], tu["text"], device)
            gen = torch.Generator(device=device).manual_seed(1000 + idx)
            ctx = speech_steering_cond_only_hooks(tts.lm, lvecs, alp) if cond_only else speech_steering_hooks(tts.lm, lvecs, alp, mode="ar")
            with ctx:
                zh, reason, _ = tts.lm.generate_latents(
                    cid, uid, dev_lat[p["prompt_utt_id"]].to(device=device, dtype=torch.float32),
                    speaker_emb=dev_spk[p["prompt_utt_id"]].to(device=device, dtype=torch.float32),
                    min_frames=4, max_frames=220, stop_threshold=0.5,
                    cfg_scale=cfg_s, nfe=4, noise_scale=0.5, sway_coef=-0.5, batch_cfg=(cfg_s != 1.0), generator=gen,
                )
            wav_np = render_from_z(tts, pcs[idx], zh.float().cpu(), device, seed=2000 + idx, nfe=6)
            ff = extract_prosody_features(wav_np)
            f0s.append(ff["f0_std"])
            rmss.append(ff["rms_db"])
            wpss.append(wps_from_text_dur(tu["text"], ff["dur_sec"]))
            stops.append(1.0 if reason == "model_stop" else 0.0)
        cfg_results[name] = {
            "f0_std_mean": round(float(np.mean(f0s)), 2),
            "rms_db_mean": round(float(np.mean(rmss)), 2),
            "wps_mean": round(float(np.mean(wpss)), 3),
            "stop_rate_pct": round(float(np.mean(stops)) * 100.0, 1),
        }
        print(f"  [{name:25s}] F0_std={cfg_results[name]['f0_std_mean']:5.2f} | WPS={cfg_results[name]['wps_mean']:4.2f} | RMS={cfg_results[name]['rms_db_mean']:5.2f}dB | stop={cfg_results[name]['stop_rate_pct']:5.1f}%", flush=True)

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "subset_audit": {"n": len(s3_pidxs), "n_hard_text": n_hard, "pct_hard_text": round(100 * n_hard / len(s3_pidxs), 1), "dev200_total_hard": n_tot_hard_dev200},
        "u_spk_neg_control": neg_ctrl,
        "hidden_activity_a8_vs_a0": act_report,
        "l23_cond_vs_uncond_shift_cos": round(cos_cu, 4),
        "z_hat_diff_a8_vs_a0": {"frame0_rel_l2": round(z0_f0_rel, 4), "full_rel_l2": round(z_all_rel, 4), "len_a0": int(z0.shape[0]), "len_a8": int(z8.shape[0])},
        "cfg_check_n20": cfg_results,
    }
    (STEP3_DIR / "diag_step3_review_checks.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Diag Done in {out['elapsed_sec']}s] Saved -> {STEP3_DIR / 'diag_step3_review_checks.json'}", flush=True)


if __name__ == "__main__":
    main()
