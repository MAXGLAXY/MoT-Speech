"""Evaluate Route B Stage B1 (Frozen-MoT Zero-Init 8-Layer SALN + GRL) on Unseen dev200 Speakers.

Checks:
  1. Strict Empirical alpha=0.0 Bit-Exact Gate on dev200 (z_max_abs_diff == 0.0 & wav_max_abs_diff == 0.0).
  2. Stratified Balanced dev200 n=30 Unseen-Speaker Style Transfer (4 hard + 26 normal = 13.3% hard,
     matching full dev200 15.0% — avoiding the 80%-hard skew of Step 3!):
     - Unseen Expresso dev styles: default, happy, confused, enunciated, emphasis (alpha=1.0, plus alpha=0.5 on happy)
     - Held-out Parler prosody styles: fast, slow, expressive, monotone (alpha=1.0, plus alpha=0.5 on expressive)
     - Reports WER (faster-whisper), F0_std, F0_mean, RMS_dB, WPS, stop_rate, CAM++ (Target vs Source Expresso),
       L22-L23 attention entropy monitor, and writes wavlm_jobs_stageB1.json for independent blind WavLM-TDNN scoring!
  3. Curates a 6-speaker listening_pack/ with all styles side-by-side.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS, PromptCache
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.llm.prosody_saln import StageB1Config, StageB1Model
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.eval_asr_wer import transcribe_batch_faster_whisper
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_phase4_2_llm_probes import (
    ADAPTER_CKPT,
    CV2_DIR,
    DEV200_JSON,
    DEV200_LAT,
    DEV200_SPK,
    EXPRESSO_DEV,
    LM_CKPT,
    QWEN_DIR,
    ROOT,
    SR,
    extract_prosody_features,
    load_wav_1d,
    score_wer_list,
)
from tools.run_step3_routeA_probe_and_steer import clean_text_no_tags, render_from_z, wps_from_text_dur

LAT_EX_DEV_PT = ROOT / "runs/mimi-vae/latents-128d-v1/latents_expresso_dev_128d.pt"
LAT100_PT = ROOT / "runs/mimi-vae/latents-128d-v1/latents_100h.pt"
TRAIN100_JSON = ROOT / "runs/mot-v1/manifests/train_100h_orig.json"
PARLER_TAGS_JSON = ROOT / "runs/mot-v1/manifests/libritts_parler_prosody_tags.json"


@torch.inference_mode()
def generate_z_saln(
    tts: MoTStreamingTTS,
    b1: StageB1Model,
    prompt_text: str,
    target_text: str,
    prompt_z: torch.Tensor,
    speaker_emb: torch.Tensor,
    e_style: torch.Tensor | None,
    alpha: float,
    device: torch.device,
    *,
    seed: int = 42,
    cfg_scale: float = 2.0,
    nfe: int = 4,
    noise_scale: float = 0.5,
    sway_coef: float = -0.5,
    max_frames: int = 220,
) -> tuple[torch.Tensor, str]:
    cid, uid = tokenize_text_pair(tts.tok, prompt_text, target_text, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    pz_gpu = prompt_z.to(device=device, dtype=torch.float32)
    spk_gpu = speaker_emb.to(device=device, dtype=torch.float32)
    with b1.saln.apply_to_lm(tts.lm, e_style, alpha=alpha, mode="ar"):
        z_hat, reason, _ = tts.lm.generate_latents(
            cid, uid, pz_gpu,
            speaker_emb=spk_gpu,
            min_frames=4,
            max_frames=max_frames,
            stop_threshold=0.5,
            cfg_scale=cfg_scale,
            nfe=nfe,
            noise_scale=noise_scale,
            sway_coef=sway_coef,
            batch_cfg=True,
            generator=gen,
        )
    return z_hat.float().cpu(), reason


@torch.inference_mode()
def measure_attn_entropy_saln(
    lm, tok, b1: StageB1Model, dev_ds: dict, latents: dict, spks: dict,
    e_style: torch.Tensor | None, alpha: float, device: torch.device, n_samples: int = 10,
) -> dict:
    lm.set_text_lora_enabled(True)
    prev_t = getattr(lm.text_decoder.config, "_attn_implementation", "sdpa")
    prev_s = getattr(lm.speech_decoder.config, "_attn_implementation", "sdpa")
    lm.text_decoder.config._attn_implementation = "eager"
    lm.speech_decoder.config._attn_implementation = "eager"
    n_layers = len(lm.speech_decoder.layers)
    ent_layers = np.zeros(n_layers, dtype=np.float64)
    mono_layers = np.zeros(n_layers, dtype=np.float64)
    cnt = 0
    try:
        for p in dev_ds["pairs"][:n_samples]:
            pu, tu = dev_ds["utterances"][p["prompt_utt_id"]], dev_ds["utterances"][p["target_utt_id"]]
            cond_ids, _ = tokenize_text_pair(tok, pu["text"], tu["text"], device)
            uncond_ids, _ = tokenize_text_pair(tok, pu["text"], "", device)
            pz = latents[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
            tz = latents[p["target_utt_id"]].to(device=device, dtype=torch.float32)
            spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32).unsqueeze(0)
            t_txt_start, t_txt_end = int(uncond_ids.numel()), int(cond_ids.numel())
            L_tgt_txt = t_txt_end - t_txt_start
            if L_tgt_txt < 4 or tz.shape[0] < 6:
                continue
            text_kv, text_mask, text_lens = lm._encode_text_kv_left_padded((cond_ids,))
            max_t = int(text_mask.shape[1])
            sp_pre = lm._build_speech_prefix(lm.norm_z(pz), lm._prepare_spk(spk, 1, device, torch.float32)[0])
            sp_seq = torch.cat((sp_pre, lm.embed_latents(lm.norm_z(tz))), dim=0)
            max_s = len(sp_seq)
            q_start, q_end = len(sp_pre) - 1, len(sp_pre) + tz.shape[0] - 1
            pos_ids = text_lens[:, None] + torch.arange(max_s, device=device, dtype=torch.long)[None, :]
            cache_pos = torch.arange(max_t, max_t + max_s, device=device, dtype=torch.long)
            with b1.saln.apply_to_lm(lm, e_style, alpha=alpha, mode="tf", tf_q_start=q_start, tf_q_end=q_end):
                out = lm.speech_decoder(
                    inputs_embeds=sp_seq.unsqueeze(0),
                    attention_mask=torch.ones((1, max_t + max_s), device=device, dtype=torch.long),
                    position_ids=pos_ids, past_key_values=text_kv, cache_position=cache_pos,
                    output_attentions=True, use_cache=True,
                )
            for l_idx, attn in enumerate(out.attentions):
                a_sub = attn[0, :, q_start:q_end, t_txt_start:t_txt_end]
                a_norm = a_sub / (a_sub.sum(dim=-1, keepdim=True) + 1e-8)
                ent = -(a_norm * (a_norm + 1e-8).log()).sum(dim=-1) / math.log(max(2, L_tgt_txt))
                ent_layers[l_idx] += ent.mean().item()
                pos_idx = torch.arange(L_tgt_txt, device=device, dtype=torch.float32)
                exp_pos = (a_norm.mean(dim=0) * pos_idx[None, :]).sum(dim=-1)
                f_idx = torch.arange(exp_pos.numel(), device=device, dtype=torch.float32)
                if exp_pos.std() > 1e-6:
                    c = torch.corrcoef(torch.stack((f_idx, exp_pos)))[0, 1].item()
                    mono_layers[l_idx] += c if not math.isnan(c) else 0.0
            cnt += 1
    finally:
        lm.text_decoder.config._attn_implementation = prev_t
        lm.speech_decoder.config._attn_implementation = prev_s
    return {f"L{l}": {"ent": round(float(ent_layers[l] / max(1, cnt)), 4), "mono": round(float(mono_layers[l] / max(1, cnt)), 4)} for l in [13, 20, 21, 22, 23]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tts = MoTStreamingTTS(LM_CKPT, ADAPTER_CKPT, QWEN_DIR, CV2_DIR, device=device, max_cache_len=512)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")

    ck = torch.load(str(args.b1_ckpt), map_location="cpu", weights_only=False)
    b1_cfg = StageB1Config.from_dict(ck["cfg"])
    b1 = StageB1Model(b1_cfg).to(device)
    b1.load_state_dict(ck["b1_state"])
    b1.eval()
    print(f"[Eval Stage B1] loaded ckpt={args.b1_ckpt} (step={ck.get('step')}) golden_layers={b1_cfg.golden_layers}", flush=True)

    dev_ds = json.loads(DEV200_JSON.read_text(encoding="utf-8"))
    dev_utts, dev_pairs = dev_ds["utterances"], dev_ds["pairs"]
    dev_lat = torch.load(DEV200_LAT, map_location="cpu", weights_only=True)["latents"]
    dev_spk = torch.load(DEV200_SPK, map_location="cpu", weights_only=True)

    # ---- Select Stratified Balanced dev200 n=30 (4 hard + 26 normal = 13.3% hard, matching full dev200 15%) ----
    hard_cands, norm_cands = [], []
    seen_h, seen_n = set(), set()
    for idx, p in enumerate(dev_pairs):
        tu = dev_utts[p["target_utt_id"]]
        sid = str(tu["speaker_id"])
        n_w = len(clean_text_no_tags(tu["text"]).split())
        if not (7 <= n_w <= 25):
            continue
        if tu.get("is_hard_text", False):
            if sid not in seen_h:
                seen_h.add(sid)
                hard_cands.append((idx, p))
        else:
            if sid not in seen_n:
                seen_n.add(sid)
                norm_cands.append((idx, p))
    if args.smoke:
        eval_pairs = norm_cands[:2]
    else:
        eval_pairs = hard_cands[:4] + norm_cands[:26]
    n_hard_eval = sum(1 for idx, p in eval_pairs if dev_utts[p["target_utt_id"]].get("is_hard_text", False))
    n_spks_eval = len({str(dev_utts[p["target_utt_id"]]["speaker_id"]) for _, p in eval_pairs})
    print(f"[Stratified Eval Set] n={len(eval_pairs)} ({n_hard_eval} hard = {100*n_hard_eval/len(eval_pairs):.1f}%, {n_spks_eval} unique unseen dev200 spks)", flush=True)

    dev_pcs: dict[int, PromptCache] = {}
    cam_cache: dict[str, torch.Tensor] = {}

    def cam_emb_file(path: str) -> torch.Tensor:
        if path not in cam_cache:
            w = load_wav_1d(path, SR)
            cam_cache[path] = F.normalize(spk_ext.extract_waveform(w.unsqueeze(0), SR).float().reshape(-1), dim=-1)
        return cam_cache[path]

    for idx, p in eval_pairs:
        pu = dev_utts[p["prompt_utt_id"]]
        w24 = load_wav_1d(pu["wav_path"], SR).to(device)
        pm = extract_cosyvoice2_mel(w24.unsqueeze(0)).transpose(1, 2).contiguous()
        dev_pcs[idx] = tts.prepare_prompt(pu["text"], dev_lat[p["prompt_utt_id"]], pm, dev_spk[p["prompt_utt_id"]])

    # ---- Build Reference Style Prototypes from UNSEEN expresso_dev + Parler ----
    ex_dev_u = json.loads(EXPRESSO_DEV.read_text(encoding="utf-8"))["utterances"]
    ex_dev_lat = torch.load(LAT_EX_DEV_PT, map_location="cpu", weights_only=True)["latents"]

    def encode_style_proto(z_list: list[torch.Tensor]) -> torch.Tensor:
        embs = []
        for z in z_list:
            zn = tts.lm.norm_z(z.to(device=device, dtype=torch.float32)).unsqueeze(0)
            L = torch.tensor([zn.shape[1]], device=device, dtype=torch.long)
            e, _ = b1.style_encoder(zn, L, crop_for_anti_shortcut=False)
            embs.append(e)
        return torch.cat(embs, dim=0).mean(dim=0, keepdim=True)  # [1, 64]

    style_protos: dict[str, torch.Tensor] = {}
    style_src_wavs: dict[str, str] = {}
    for st in ["default", "happy", "confused", "enunciated", "emphasis"]:
        cands = [u for uid, u in sorted(ex_dev_u.items()) if u.get("style") == st and uid in ex_dev_lat and 2.0 <= float(u.get("duration", 0)) <= 6.0]
        pick = cands[: (4 if args.smoke else 16)]
        style_protos[f"ex_{st}"] = encode_style_proto([ex_dev_lat[u["utt_id"]] for u in pick])
        style_src_wavs[f"ex_{st}"] = pick[0]["wav_path"]

    # Parler prototypes from train_100h extreme tags (speaker-disjoint from dev200)
    t100_u = json.loads(TRAIN100_JSON.read_text(encoding="utf-8"))["utterances"]
    p_tags = json.loads(PARLER_TAGS_JSON.read_text(encoding="utf-8"))
    lat100 = torch.load(LAT100_PT, map_location="cpu", weights_only=True)["latents"]
    parler_proto_rules = {
        "par_fast": lambda tg: tg.get("speaking_rate") == "very fast",
        "par_slow": lambda tg: tg.get("speaking_rate") in ("very slowly", "quite slowly"),
        "par_expressive": lambda tg: tg.get("speech_monotony") in ("very expressive", "quite expressive"),
        "par_monotone": lambda tg: tg.get("speech_monotony") == "very monotone",
    }
    for pname, fn in parler_proto_rules.items():
        cands = [u for uid, u in sorted(t100_u.items()) if uid in lat100 and uid in p_tags and fn(p_tags[uid]) and 2.0 <= u["num_samples"] / float(SR) <= 6.0]
        pick = cands[: (4 if args.smoke else 24)]
        style_protos[pname] = encode_style_proto([lat100[u["utt_id"]] for u in pick])
        style_src_wavs[pname] = pick[0]["wav_path"]
    del lat100, t100_u, p_tags
    gc.collect()

    # ---- Gate 1: Strict Empirical alpha=0.0 Bit-Exact Equivalence ----
    p0_idx, p0 = eval_pairs[0]
    pu0, tu0 = dev_utts[p0["prompt_utt_id"]], dev_utts[p0["target_utt_id"]]
    z_clean, _ = generate_z_saln(tts, b1, pu0["text"], tu0["text"], dev_lat[p0["prompt_utt_id"]], dev_spk[p0["prompt_utt_id"]], None, 0.0, device, seed=100)
    z_a0, _ = generate_z_saln(tts, b1, pu0["text"], tu0["text"], dev_lat[p0["prompt_utt_id"]], dev_spk[p0["prompt_utt_id"]], style_protos["ex_happy"], 0.0, device, seed=100)
    w_clean = render_from_z(tts, dev_pcs[p0_idx], z_clean, device, seed=200, nfe=6)
    w_a0 = render_from_z(tts, dev_pcs[p0_idx], z_a0, device, seed=200, nfe=6)
    z_diff_a0 = float((z_clean - z_a0).abs().max().item())
    w_diff_a0 = float(np.max(np.abs(w_clean - w_a0)))
    print(f"[Gate 1: Alpha=0 Bit-Exact] z_max_abs_diff={z_diff_a0:.3e} | wav_max_abs_diff={w_diff_a0:.3e}", flush=True)
    assert z_diff_a0 == 0.0 and w_diff_a0 == 0.0, f"Alpha=0 NOT bit-exact: {z_diff_a0}, {w_diff_a0}"

    # ---- Gate 2: Style Transfer Evaluation Matrix ----
    if args.smoke:
        eval_specs = [
            ("baseline_a0.0", "ex_default", 0.0),
            ("ex_happy_a1.0", "ex_happy", 1.0),
            ("par_fast_a1.0", "par_fast", 1.0),
            ("par_slow_a1.0", "par_slow", 1.0),
        ]
    else:
        eval_specs = [
            ("baseline_a0.0", "ex_default", 0.0),
            ("ex_default_a1.0", "ex_default", 1.0),
            ("ex_happy_a0.5", "ex_happy", 0.5),
            ("ex_happy_a1.0", "ex_happy", 1.0),
            ("ex_confused_a1.0", "ex_confused", 1.0),
            ("ex_enunciated_a1.0", "ex_enunciated", 1.0),
            ("ex_emphasis_a1.0", "ex_emphasis", 1.0),
            ("par_expressive_a0.5", "par_expressive", 0.5),
            ("par_expressive_a1.0", "par_expressive", 1.0),
            ("par_monotone_a1.0", "par_monotone", 1.0),
            ("par_fast_a1.0", "par_fast", 1.0),
            ("par_slow_a1.0", "par_slow", 1.0),
        ]

    wav_root = args.out_dir / "eval_wavs"
    wav_root.mkdir(parents=True, exist_ok=True)
    wavlm_jobs: list[dict] = []
    cond_rows: dict[str, list[dict]] = {}
    cond_wavs: dict[str, list[str]] = {}
    eval_refs = [clean_text_no_tags(dev_utts[p["target_utt_id"]].get("normalized_text", dev_utts[p["target_utt_id"]]["text"])) for _, p in eval_pairs]

    for cname, pkey, alp in eval_specs:
        cdir = wav_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        e_vec = style_protos[pkey]
        src_w = style_src_wavs[pkey]
        rows_c, wavs_c = [], []
        for idx, p in eval_pairs:
            pu, tu = dev_utts[p["prompt_utt_id"]], dev_utts[p["target_utt_id"]]
            z_hat, reason = generate_z_saln(
                tts, b1, pu["text"], tu["text"],
                dev_lat[p["prompt_utt_id"]], dev_spk[p["prompt_utt_id"]],
                e_vec, alp, device, seed=1000 + idx,
            )
            wav_np = render_from_z(tts, dev_pcs[idx], z_hat, device, seed=2000 + idx, nfe=6)
            wp = cdir / f"p{idx:03d}.wav"
            sf.write(str(wp), wav_np, SR)
            wavs_c.append(str(wp))

            ff = extract_prosody_features(wav_np)
            wps = wps_from_text_dur(tu["text"], ff["dur_sec"])
            cam_tgt = round(float(torch.dot(cam_emb_file(str(wp)), cam_emb_file(pu["wav_path"])).item()), 4)
            cam_src = round(float(torch.dot(cam_emb_file(str(wp)), cam_emb_file(src_w)).item()), 4)
            rows_c.append({
                "pair_idx": idx, "spk": str(tu["speaker_id"]),
                "stop_reason": reason, "n_frames": int(z_hat.shape[0]),
                "dur_sec": round(ff["dur_sec"], 3),
                "wps": round(wps, 3),
                "f0_mean": round(ff["f0_mean"], 2),
                "f0_std": round(ff["f0_std"], 2),
                "rms_db": round(ff["rms_db"], 2),
                "voiced_ratio": round(ff["voiced_ratio"], 3),
                "peak_clip_ratio": round(float(np.mean(np.abs(wav_np) >= 0.995)), 6),
                "has_nan": bool(np.isnan(wav_np).any()),
                "cam_tgt": cam_tgt, "cam_src": cam_src,
            })
            wavlm_jobs.append({
                "group": cname, "id": f"{cname}_p{idx:03d}", "pair_idx": idx,
                "tgt_spk": str(tu["speaker_id"]), "gen_wav": str(wp),
                "ref_wav": pu["wav_path"], "src_wav": src_w,
            })
        cond_rows[cname] = rows_c
        cond_wavs[cname] = wavs_c
        print(f"  [{cname:22s}] F0_std={np.mean([r['f0_std'] for r in rows_c]):5.2f} | F0_m={np.mean([r['f0_mean'] for r in rows_c]):5.1f} | "
              f"WPS={np.mean([r['wps'] for r in rows_c]):4.2f} | RMS={np.mean([r['rms_db'] for r in rows_c]):5.2f}dB | "
              f"stop={np.mean([r['stop_reason']=='model_stop' for r in rows_c])*100:5.1f}% | CAM_tgt/src={np.mean([r['cam_tgt'] for r in rows_c]):.3f}/{np.mean([r['cam_src'] for r in rows_c]):.3f}", flush=True)

    # ---- Gate 3: L22-L23 Attention Entropy Monitor ----
    n_attn = 2 if args.smoke else 10
    attn_mon = {}
    for aname, pkey, alp in [("baseline_a0.0", "ex_default", 0.0), ("ex_happy_a1.0", "ex_happy", 1.0), ("par_expressive_a1.0", "par_expressive", 1.0), ("par_fast_a1.0", "par_fast", 1.0)]:
        attn_mon[aname] = measure_attn_entropy_saln(tts.lm, tts.tok, b1, dev_ds, dev_lat, dev_spk, style_protos[pkey], alp, device, n_samples=n_attn)
        print(f"  [Attn {aname:20s}] L22 ent={attn_mon[aname]['L22']['ent']:.4f} mono={attn_mon[aname]['L22']['mono']:.4f} | L23 ent={attn_mon[aname]['L23']['ent']:.4f} mono={attn_mon[aname]['L23']['mono']:.4f}", flush=True)

    # ---- Curate Listening Pack (6 unseen dev200 speakers) ----
    lp_dir = args.out_dir / "listening_pack"
    lp_dir.mkdir(parents=True, exist_ok=True)
    m_lines = [f"Route B Stage B1 Listening Pack | ckpt={args.b1_ckpt}\n"]
    for idx, p in eval_pairs[: min(6, len(eval_pairs))]:
        pu, tu = dev_utts[p["prompt_utt_id"]], dev_utts[p["target_utt_id"]]
        sdir = lp_dir / f"sample_p{idx:03d}_spk{tu['speaker_id']}"
        sdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pu["wav_path"], sdir / "0_prompt.wav")
        m_lines.append(f"\n[p{idx:03d} spk={tu['speaker_id']}] {tu['text']}")
        for cname, _, _ in eval_specs:
            src = wav_root / cname / f"p{idx:03d}.wav"
            if src.exists():
                shutil.copy2(src, sdir / f"{cname}.wav")
    (lp_dir / "manifest.txt").write_text("\n".join(m_lines), encoding="utf-8")

    del tts, b1, spk_ext
    gc.collect()
    torch.cuda.empty_cache()

    # ---- Batch Faster-Whisper ASR ----
    all_wavs, slices = [], {}
    for cname, _, _ in eval_specs:
        a = len(all_wavs)
        all_wavs.extend(cond_wavs[cname])
        slices[cname] = (a, len(all_wavs))
    all_hyps = transcribe_batch_faster_whisper(all_wavs, WHISPER_DIR, WHISPER_PY)

    base_f0s = float(np.mean([r["f0_std"] for r in cond_rows["baseline_a0.0"]]))
    base_wps = float(np.mean([r["wps"] for r in cond_rows["baseline_a0.0"]]))
    summary = {}
    print("\n[STAGE B1 EVAL SUMMARY — Stratified Balanced Unseen dev200 Speakers]", flush=True)
    for cname, pkey, alp in eval_specs:
        a, b = slices[cname]
        wer_pct = round(score_wer_list(eval_refs, all_hyps[a:b])["wer"] * 100.0, 2)
        rs = cond_rows[cname]
        f0s = float(np.mean([r["f0_std"] for r in rs]))
        wps_m = float(np.mean([r["wps"] for r in rs]))
        entry = {
            "style": pkey, "alpha": alp, "n": len(rs),
            "wer_pct": wer_pct,
            "stop_rate_pct": round(float(np.mean([r["stop_reason"] == "model_stop" for r in rs])) * 100.0, 1),
            "f0_std_mean": round(f0s, 2), "f0_std_ratio_vs_base": round(f0s / max(base_f0s, 1e-3), 4),
            "f0_mean": round(float(np.mean([r["f0_mean"] for r in rs])), 2),
            "rms_db_mean": round(float(np.mean([r["rms_db"] for r in rs])), 2),
            "wps_mean": round(wps_m, 3), "wps_ratio_vs_base": round(wps_m / max(base_wps, 1e-3), 4),
            "cam_tgt_mean": round(float(np.mean([r["cam_tgt"] for r in rs])), 4),
            "cam_src_mean": round(float(np.mean([r["cam_src"] for r in rs])), 4),
            "max_clip_ratio": round(max(r["peak_clip_ratio"] for r in rs), 6),
            "nan_count": sum(1 for r in rs if r["has_nan"]),
        }
        summary[cname] = entry
        print(f"  [{cname:22s}] WER={wer_pct:5.2f}% | F0_std={entry['f0_std_mean']:5.2f} ({entry['f0_std_ratio_vs_base']:.3f}x) | "
              f"WPS={entry['wps_mean']:4.2f} ({entry['wps_ratio_vs_base']:.3f}x) | RMS={entry['rms_db_mean']:5.2f}dB | "
              f"CAM_tgt/src={entry['cam_tgt_mean']:.3f}/{entry['cam_src_mean']:.3f} | stop={entry['stop_rate_pct']:5.1f}%", flush=True)

    (args.out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(wavlm_jobs, indent=2), encoding="utf-8")
    report = {
        "smoke": args.smoke,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "b1_ckpt": str(args.b1_ckpt),
        "eval_set": {"n": len(eval_pairs), "n_hard_text": n_hard_eval, "n_speakers": n_spks_eval},
        "alpha0_bit_exact_gate": {"z_max_abs_diff": z_diff_a0, "wav_max_abs_diff": w_diff_a0, "passed": True},
        "summary": summary,
        "attn_entropy_monitor": attn_mon,
        "cond_rows": cond_rows,
    }
    (args.out_dir / "report_stageB1_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Eval Stage B1] Done in {report['elapsed_sec']}s -> {args.out_dir / 'report_stageB1_eval.json'}", flush=True)


if __name__ == "__main__":
    main()
