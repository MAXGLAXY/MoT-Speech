"""Evaluate Route B Stage B1.5 on Unseen dev200 Speakers with Mandatory Dual-Reference Reporting.

Modes:
  - --mode g4_early : Fast n=10 dev200 probe at step 1,000 (checks G4 early-stop gate, saves 3-speaker mini listening pack).
  - --mode full     : Full stratified balanced dev200 n=30 (4 hard 13.3% + 26 normal, 28 unique unseen speakers),
                      evaluating both pure (cfg_style=1.0) and disentangled 3-branch (cfg_style=1.5),
                      strict alpha=0 bit-exact gate, L22-L23 attention entropy, 6-speaker listening pack,
                      and wavlm_jobs_stageB1.json for blind WavLM-TDNN scoring.

Mandatory Dual-Reference Rule (1739 Review):
  Every table & summary entry reports BOTH:
    1. vs alpha=0 baseline (baseline_a0.0)   [PRIMARY gate G2!]
    2. vs same-family weakest (ex_default / par_monotone / par_slow)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import time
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
from mot_speech.llm.prosody_b15 import StageB15Config, StageB15Model, generate_latents_b15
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
def generate_z_b15(
    tts: MoTStreamingTTS,
    b15: StageB15Model,
    prompt_text: str,
    target_text: str,
    prompt_z: torch.Tensor,
    speaker_emb: torch.Tensor,
    e_style: torch.Tensor | None,
    alpha: float,
    device: torch.device,
    *,
    seed: int = 42,
    cfg_text: float = 2.0,
    cfg_style: float = 1.0,
    nfe: int = 4,
    noise_scale: float = 0.5,
    sway_coef: float = -0.5,
    max_frames: int = 220,
) -> tuple[torch.Tensor, str]:
    cid, uid = tokenize_text_pair(tts.tok, prompt_text, target_text, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    pz_gpu = prompt_z.to(device=device, dtype=torch.float32)
    spk_gpu = speaker_emb.to(device=device, dtype=torch.float32)
    z_hat, reason = generate_latents_b15(
        tts.lm, b15, cid, uid, pz_gpu, spk_gpu, e_style, alpha,
        cfg_text=cfg_text, cfg_style=cfg_style, min_frames=4, max_frames=max_frames,
        stop_threshold=0.5, nfe=nfe, noise_scale=noise_scale, sway_coef=sway_coef,
        generator=gen,
    )
    return z_hat.float().cpu(), reason


@torch.inference_mode()
def measure_attn_entropy_b15(
    lm, tok, b15: StageB15Model, dev_ds: dict, latents: dict, spks: dict,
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
            with b15.ctrl.apply_to_lm(lm, e_style, alpha=alpha, mode="tf", tf_q_start=q_start, tf_q_end=q_end):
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
    ap.add_argument("--b15-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["g4_early", "full"], default="full")
    ap.add_argument("--enforce-g4-exit", action="store_true", help="Exit code 42 if G4 early gate fails")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tts = MoTStreamingTTS(LM_CKPT, ADAPTER_CKPT, QWEN_DIR, CV2_DIR, device=device, max_cache_len=512)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")

    ck = torch.load(str(args.b15_ckpt), map_location="cpu", weights_only=False)
    b15_cfg = StageB15Config.from_dict(ck["cfg"])
    b15 = StageB15Model(b15_cfg).to(device)
    b15.load_state_dict(ck["b15_state"])
    b15.eval()
    ckpt_step = int(ck.get("step", -1))
    print(f"[Eval Stage B1.5 mode={args.mode}] ckpt={args.b15_ckpt} (step={ckpt_step}) flow_style={b15_cfg.use_flow_head_style}", flush=True)

    dev_ds = json.loads(DEV200_JSON.read_text(encoding="utf-8"))
    dev_utts, dev_pairs = dev_ds["utterances"], dev_ds["pairs"]
    dev_lat = torch.load(DEV200_LAT, map_location="cpu", weights_only=True)["latents"]
    dev_spk = torch.load(DEV200_SPK, map_location="cpu", weights_only=True)

    # Stratified balanced dev200 set (exact same selection rule as B1)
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
    elif args.mode == "g4_early":
        eval_pairs = hard_cands[:1] + norm_cands[:9]  # n=10 (10% hard, 10 unseen speakers)
    else:
        eval_pairs = hard_cands[:4] + norm_cands[:26]  # n=30 (13.3% hard, 28 unseen speakers)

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

    # Build Reference Style Prototypes (norm-preserved centroid so averaging doesn't shrink amplitude)
    ex_dev_u = json.loads(EXPRESSO_DEV.read_text(encoding="utf-8"))["utterances"]
    ex_dev_lat = torch.load(LAT_EX_DEV_PT, map_location="cpu", weights_only=True)["latents"]

    def encode_style_proto(z_list: list[torch.Tensor], preserve_norm: bool = True) -> tuple[torch.Tensor, float, float]:
        embs = []
        with torch.inference_mode():
            for z in z_list:
                zn = tts.lm.norm_z(z.to(device=device, dtype=torch.float32)).unsqueeze(0)
                L = torch.tensor([zn.shape[1]], device=device, dtype=torch.long)
                e, _ = b15.style_encoder(zn, L, crop_for_anti_shortcut=False)
                embs.append(e)
            E = torch.cat(embs, dim=0)
            s_norm = float(E.norm(dim=-1).mean().item())
            avg = E.mean(dim=0, keepdim=True)
            a_norm = float(avg.norm(dim=-1).item())
            if preserve_norm and a_norm > 1e-4:
                proto = avg * (s_norm / a_norm)
            else:
                proto = avg
        return proto, s_norm, a_norm

    style_protos: dict[str, torch.Tensor] = {}
    style_src_wavs: dict[str, str] = {}
    proto_norms: dict[str, dict] = {}
    for st in ["default", "happy", "confused", "enunciated", "emphasis"]:
        cands = [u for uid, u in sorted(ex_dev_u.items()) if u.get("style") == st and uid in ex_dev_lat and 2.0 <= float(u.get("duration", 0)) <= 6.0]
        pick = cands[: (4 if args.smoke else 16)]
        # Do NOT re-inflate default (it should stay near 0!)
        proto, sn, an = encode_style_proto([ex_dev_lat[u["utt_id"]] for u in pick], preserve_norm=(st != "default"))
        style_protos[f"ex_{st}"] = proto
        style_src_wavs[f"ex_{st}"] = pick[0]["wav_path"]
        proto_norms[f"ex_{st}"] = {"single_norm": round(sn, 3), "avg_norm": round(an, 3), "used_norm": round(float(proto.norm().item()), 3)}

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
        proto, sn, an = encode_style_proto([lat100[u["utt_id"]] for u in pick], preserve_norm=True)
        style_protos[pname] = proto
        style_src_wavs[pname] = pick[0]["wav_path"]
        proto_norms[pname] = {"single_norm": round(sn, 3), "avg_norm": round(an, 3), "used_norm": round(float(proto.norm().item()), 3)}
    del lat100, t100_u, p_tags
    gc.collect()
    print(f"[Proto Norms] {json.dumps(proto_norms)}", flush=True)

    # ---- Gate 1: Strict Empirical alpha=0.0 Bit-Exact Equivalence ----
    p0_idx, p0 = eval_pairs[0]
    pu0, tu0 = dev_utts[p0["prompt_utt_id"]], dev_utts[p0["target_utt_id"]]
    z_clean, _ = generate_z_b15(tts, b15, pu0["text"], tu0["text"], dev_lat[p0["prompt_utt_id"]], dev_spk[p0["prompt_utt_id"]], None, 0.0, device, seed=100, cfg_style=1.0)
    z_a0, _ = generate_z_b15(tts, b15, pu0["text"], tu0["text"], dev_lat[p0["prompt_utt_id"]], dev_spk[p0["prompt_utt_id"]], style_protos["ex_happy"], 0.0, device, seed=100, cfg_style=1.0)
    w_clean = render_from_z(tts, dev_pcs[p0_idx], z_clean, device, seed=200, nfe=6)
    w_a0 = render_from_z(tts, dev_pcs[p0_idx], z_a0, device, seed=200, nfe=6)
    z_diff_a0 = float((z_clean - z_a0).abs().max().item())
    w_diff_a0 = float(np.max(np.abs(w_clean - w_a0)))
    print(f"[Gate G1: Alpha=0 Bit-Exact] z_max_abs_diff={z_diff_a0:.3e} | wav_max_abs_diff={w_diff_a0:.3e}", flush=True)
    assert z_diff_a0 == 0.0 and w_diff_a0 == 0.0, f"Alpha=0 NOT bit-exact: {z_diff_a0}, {w_diff_a0}"

    # ---- Evaluation Matrix: (cname, pkey, alpha, cfg_style, same_family_weak_ref) ----
    if args.smoke:
        eval_specs = [
            ("baseline_a0.0", "ex_default", 0.0, 1.0, None),
            ("ex_default_a1.0", "ex_default", 1.0, 1.0, "ex_default_a1.0"),
            ("ex_happy_a1.0", "ex_happy", 1.0, 1.0, "ex_default_a1.0"),
            ("ex_happy_a1.0_scfg1.5", "ex_happy", 1.0, 1.5, "ex_default_a1.0"),
        ]
    elif args.mode == "g4_early":
        eval_specs = [
            ("baseline_a0.0", "ex_default", 0.0, 1.0, None),
            ("ex_default_a1.0", "ex_default", 1.0, 1.0, "ex_default_a1.0"),
            ("ex_happy_a1.0", "ex_happy", 1.0, 1.0, "ex_default_a1.0"),
            ("ex_happy_a1.0_scfg1.5", "ex_happy", 1.0, 1.5, "ex_default_a1.0"),
            ("ex_enunciated_a1.0", "ex_enunciated", 1.0, 1.0, "ex_default_a1.0"),
            ("ex_emphasis_a1.0", "ex_emphasis", 1.0, 1.0, "ex_default_a1.0"),
            ("par_expressive_a1.0", "par_expressive", 1.0, 1.0, "par_monotone_a1.0"),
            ("par_monotone_a1.0", "par_monotone", 1.0, 1.0, "par_monotone_a1.0"),
            ("par_fast_a1.0", "par_fast", 1.0, 1.0, "par_slow_a1.0"),
            ("par_slow_a1.0", "par_slow", 1.0, 1.0, "par_slow_a1.0"),
        ]
    else:
        eval_specs = [
            ("baseline_a0.0", "ex_default", 0.0, 1.0, None),
            ("ex_default_a1.0", "ex_default", 1.0, 1.0, "ex_default_a1.0"),
            ("ex_happy_a1.0", "ex_happy", 1.0, 1.0, "ex_default_a1.0"),
            ("ex_happy_a1.0_scfg1.5", "ex_happy", 1.0, 1.5, "ex_default_a1.0"),
            ("ex_confused_a1.0", "ex_confused", 1.0, 1.0, "ex_default_a1.0"),
            ("ex_enunciated_a1.0", "ex_enunciated", 1.0, 1.0, "ex_default_a1.0"),
            ("ex_emphasis_a1.0", "ex_emphasis", 1.0, 1.0, "ex_default_a1.0"),
            ("par_expressive_a1.0", "par_expressive", 1.0, 1.0, "par_monotone_a1.0"),
            ("par_expressive_scfg1.5", "par_expressive", 1.0, 1.5, "par_monotone_a1.0"),
            ("par_monotone_a1.0", "par_monotone", 1.0, 1.0, "par_monotone_a1.0"),
            ("par_fast_a1.0", "par_fast", 1.0, 1.0, "par_slow_a1.0"),
            ("par_slow_a1.0", "par_slow", 1.0, 1.0, "par_slow_a1.0"),
        ]

    wav_root = args.out_dir / "eval_wavs"
    wav_root.mkdir(parents=True, exist_ok=True)
    wavlm_jobs: list[dict] = []
    cond_rows: dict[str, list[dict]] = {}
    cond_wavs: dict[str, list[str]] = {}
    eval_refs = [clean_text_no_tags(dev_utts[p["target_utt_id"]].get("normalized_text", dev_utts[p["target_utt_id"]]["text"])) for _, p in eval_pairs]

    for cname, pkey, alp, scfg, _ in eval_specs:
        cdir = wav_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        e_vec = style_protos[pkey]
        src_w = style_src_wavs[pkey]
        rows_c, wavs_c = [], []
        for idx, p in eval_pairs:
            pu, tu = dev_utts[p["prompt_utt_id"]], dev_utts[p["target_utt_id"]]
            z_hat, reason = generate_z_b15(
                tts, b15, pu["text"], tu["text"],
                dev_lat[p["prompt_utt_id"]], dev_spk[p["prompt_utt_id"]],
                e_vec, alp, device, seed=1000 + idx, cfg_text=2.0, cfg_style=scfg,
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

    # L22-L23 attention entropy monitor (in full mode)
    attn_mon = {}
    if args.mode == "full":
        n_attn = 2 if args.smoke else 10
        for aname, pkey, alp in [("baseline_a0.0", "ex_default", 0.0), ("ex_happy_a1.0", "ex_happy", 1.0), ("par_expressive_a1.0", "par_expressive", 1.0), ("par_fast_a1.0", "par_fast", 1.0)]:
            attn_mon[aname] = measure_attn_entropy_b15(tts.lm, tts.tok, b15, dev_ds, dev_lat, dev_spk, style_protos[pkey], alp, device, n_samples=n_attn)
            print(f"  [Attn {aname:20s}] L22 ent={attn_mon[aname]['L22']['ent']:.4f} mono={attn_mon[aname]['L22']['mono']:.4f}", flush=True)

    # Curate Listening Pack (3 speakers for g4_early, 6 for full)
    lp_dir = args.out_dir / "listening_pack"
    lp_dir.mkdir(parents=True, exist_ok=True)
    n_lp = 2 if args.smoke else (3 if args.mode == "g4_early" else 6)
    m_lines = [f"Route B Stage B1.5 ({args.mode}) Listening Pack | ckpt={args.b15_ckpt} (step={ckpt_step})\n"]
    for idx, p in eval_pairs[: min(n_lp, len(eval_pairs))]:
        pu, tu = dev_utts[p["prompt_utt_id"]], dev_utts[p["target_utt_id"]]
        sdir = lp_dir / f"sample_p{idx:03d}_spk{tu['speaker_id']}"
        sdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pu["wav_path"], sdir / "0_prompt.wav")
        m_lines.append(f"\n[p{idx:03d} spk={tu['speaker_id']}] {tu['text']}")
        for cname, _, _, _, _ in eval_specs:
            src = wav_root / cname / f"p{idx:03d}.wav"
            if src.exists():
                shutil.copy2(src, sdir / f"{cname}.wav")
    (lp_dir / "manifest.txt").write_text("\n".join(m_lines), encoding="utf-8")

    del tts, b15, spk_ext
    gc.collect()
    torch.cuda.empty_cache()

    # Batch Faster-Whisper ASR
    all_wavs, slices = [], {}
    for cname, _, _, _, _ in eval_specs:
        a = len(all_wavs)
        all_wavs.extend(cond_wavs[cname])
        slices[cname] = (a, len(all_wavs))
    all_hyps = transcribe_batch_faster_whisper(all_wavs, WHISPER_DIR, WHISPER_PY)

    # Compute raw means first for dual-reference reporting (vs baseline_a0.0 AND vs same-family weakest)
    raw_means = {}
    for cname, _, _, _, _ in eval_specs:
        rs = cond_rows[cname]
        raw_means[cname] = {
            "f0_std": float(np.mean([r["f0_std"] for r in rs])),
            "f0_mean": float(np.mean([r["f0_mean"] for r in rs])),
            "wps": float(np.mean([r["wps"] for r in rs])),
            "rms_db": float(np.mean([r["rms_db"] for r in rs])),
        }
    base_m = raw_means["baseline_a0.0"]

    summary = {}
    print(f"\n[STAGE B1.5 DUAL-REFERENCE SUMMARY — mode={args.mode}, step={ckpt_step}, n={len(eval_pairs)}]", flush=True)
    print(f"  {'Condition':24s} | {'WER':6s} | {'F0_std (vs a0 / vs weak)':27s} | {'WPS (vs a0 / vs weak)':24s} | {'F0_m':6s} | {'RMS':6s} | {'CAM t/s':11s} | {'Stop':5s}", flush=True)
    for cname, pkey, alp, scfg, weak_ref in eval_specs:
        a, b = slices[cname]
        wer_pct = round(score_wer_list(eval_refs, all_hyps[a:b])["wer"] * 100.0, 2)
        rs = cond_rows[cname]
        m = raw_means[cname]
        f0s_vs_a0_pct = (m["f0_std"] / max(base_m["f0_std"], 1e-3) - 1.0) * 100.0
        wps_vs_a0_pct = (m["wps"] / max(base_m["wps"], 1e-3) - 1.0) * 100.0
        f0m_vs_a0_pct = (m["f0_mean"] / max(base_m["f0_mean"], 1e-3) - 1.0) * 100.0
        rms_vs_a0_db = m["rms_db"] - base_m["rms_db"]

        if weak_ref and weak_ref in raw_means:
            wm = raw_means[weak_ref]
            f0s_vs_wk_pct = (m["f0_std"] / max(wm["f0_std"], 1e-3) - 1.0) * 100.0
            wps_vs_wk_pct = (m["wps"] / max(wm["wps"], 1e-3) - 1.0) * 100.0
        else:
            f0s_vs_wk_pct, wps_vs_wk_pct = 0.0, 0.0

        entry = {
            "style": pkey, "alpha": alp, "cfg_style": scfg, "weak_ref": weak_ref, "n": len(rs),
            "wer_pct": wer_pct,
            "stop_rate_pct": round(float(np.mean([r["stop_reason"] == "model_stop" for r in rs])) * 100.0, 1),
            "f0_std_mean": round(m["f0_std"], 2),
            "f0_std_vs_a0_pct": round(f0s_vs_a0_pct, 2),
            "f0_std_vs_weak_pct": round(f0s_vs_wk_pct, 2),
            "f0_mean": round(m["f0_mean"], 2),
            "f0_mean_vs_a0_pct": round(f0m_vs_a0_pct, 2),
            "wps_mean": round(m["wps"], 3),
            "wps_vs_a0_pct": round(wps_vs_a0_pct, 2),
            "wps_vs_weak_pct": round(wps_vs_wk_pct, 2),
            "rms_db_mean": round(m["rms_db"], 2),
            "rms_vs_a0_db": round(rms_vs_a0_db, 2),
            "cam_tgt_mean": round(float(np.mean([r["cam_tgt"] for r in rs])), 4),
            "cam_src_mean": round(float(np.mean([r["cam_src"] for r in rs])), 4),
            "max_clip_ratio": round(max(r["peak_clip_ratio"] for r in rs), 6),
            "nan_count": sum(1 for r in rs if r["has_nan"]),
        }
        summary[cname] = entry
        print(f"  {cname:24s} | {wer_pct:5.2f}% | {m['f0_std']:5.1f} ({f0s_vs_a0_pct:+6.1f}% / {f0s_vs_wk_pct:+6.1f}%) | "
              f"{m['wps']:4.2f} ({wps_vs_a0_pct:+5.1f}% / {wps_vs_wk_pct:+5.1f}%) | {m['f0_mean']:5.1f} | {m['rms_db']:5.1f} | "
              f"{entry['cam_tgt_mean']:.3f}/{entry['cam_src_mean']:.3f} | {entry['stop_rate_pct']:4.0f}%", flush=True)

    # G4 Early Gate Evaluation (at 1k steps)
    g4_result = None
    if args.mode == "g4_early" and not args.smoke:
        hap_f0 = max(summary["ex_happy_a1.0"]["f0_std_vs_a0_pct"], summary["ex_happy_a1.0_scfg1.5"]["f0_std_vs_a0_pct"])
        pexp_f0 = summary["par_expressive_a1.0"]["f0_std_vs_a0_pct"]
        enu_wps = summary["ex_enunciated_a1.0"]["wps_vs_a0_pct"]
        fast_slow_gap = summary["par_fast_a1.0"]["wps_vs_weak_pct"]
        def_f0_drop = summary["ex_default_a1.0"]["f0_std_vs_a0_pct"]
        min_stop = min(v["stop_rate_pct"] for v in summary.values())
        moved = (hap_f0 >= 5.0) or (pexp_f0 >= 5.0) or (enu_wps <= -5.0) or (fast_slow_gap >= 6.0)
        healthy = (min_stop >= 90.0) and (def_f0_drop >= -12.0)
        g4_passed = bool(moved and healthy)
        g4_result = {
            "passed": g4_passed,
            "moved": moved,
            "healthy": healthy,
            "hap_f0_vs_a0_pct": round(hap_f0, 2),
            "par_exp_f0_vs_a0_pct": round(pexp_f0, 2),
            "enu_wps_vs_a0_pct": round(enu_wps, 2),
            "fast_vs_slow_wps_pct": round(fast_slow_gap, 2),
            "ex_default_f0_vs_a0_pct": round(def_f0_drop, 2),
            "min_stop_rate_pct": round(min_stop, 1),
        }
        print(f"\n[G4 EARLY PROBE CHECK @ step={ckpt_step}] {json.dumps(g4_result)}", flush=True)

    # Write wavlm_jobs_stageB1.json (reuses existing blind WavLM scorer directly!)
    (args.out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(wavlm_jobs, indent=2), encoding="utf-8")
    report = {
        "mode": args.mode,
        "smoke": args.smoke,
        "ckpt_step": ckpt_step,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "b15_ckpt": str(args.b15_ckpt),
        "proto_norms": proto_norms,
        "eval_set": {"n": len(eval_pairs), "n_hard_text": n_hard_eval, "n_speakers": n_spks_eval},
        "alpha0_bit_exact_gate": {"z_max_abs_diff": z_diff_a0, "wav_max_abs_diff": w_diff_a0, "passed": True},
        "g4_early_check": g4_result,
        "summary": summary,
        "attn_entropy_monitor": attn_mon,
        "cond_rows": cond_rows,
    }
    (args.out_dir / "report_stageB15_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Eval Stage B1.5] Done in {report['elapsed_sec']}s -> {args.out_dir / 'report_stageB15_eval.json'}", flush=True)

    if args.enforce_g4_exit and g4_result is not None and not g4_result["passed"]:
        print("[G4 EARLY STOP] 1k-step early gate FAILED (no sufficient positive prosody shift or unhealthy neutral/stop). Halting before 6k!", flush=True)
        sys.exit(42)


if __name__ == "__main__":
    main()
