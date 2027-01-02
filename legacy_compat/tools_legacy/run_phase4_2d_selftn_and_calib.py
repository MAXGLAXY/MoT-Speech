"""Phase 4.2d: Single-Instance LoRA-OFF Self-TN -> LoRA-ON + Reviewer Calibration Suite.

1. Self-TN on Stress24 (n=24):
   Same live MoTStreamingTTS instance: LoRA-OFF rewrites raw symbols/digits/abbreviations into spoken English
   (ZERO external wetext/ttsfrd, ZERO extra params) -> LoRA-ON synthesizes (Full nfe=6 & Stream fast8z nfe=4).
   Records Self-TN latency (ms), rewritten text, TTFA, StreamRTF, and exact WER vs 4.2a baselines.
2. Self-TN on dev200 Hard-Text (n=30) + exact wetext diff audit (why CV2 Ext-TN 7.72% > CV2 TN-Free 5.44%).
3. 4.2c Calibrated Think -> (Optional Self-TN) -> Stream Closed-Loop (n=10, max_frames=320, ZERO truncation).
4. 4.2b-2 Expanded Cross-Speaker Timbre-Prosody Decoupling (10 unseen dev200 speakers x 5 styles = 50 samples
   + 10 same-speaker neutral references) for speaker-clustered WavLM-TDNN bootstrap,
   plus 4.2b-3 exact n=30 orig-prompt baseline WavLM job list.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_REPO = Path(__file__).resolve().parents[1]
_MATCHA_ALT = Path("/home/guozhengwei/projects/cosyvoice3/third_party/Matcha-TTS")
for _p in (_REPO, _REPO / "third_party/Matcha-TTS", _MATCHA_ALT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS, SR
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.eval_asr_wer import transcribe_batch_faster_whisper
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_phase4_2_llm_probes import (
    A1_FULL_DIR,
    ADAPTER_CKPT,
    CV2_DIR,
    DEV200_JSON,
    DEV200_LAT,
    DEV200_SPK,
    EXPRESSO_DEV,
    LM_CKPT,
    MIMI_DIR,
    QWEN_DIR,
    ROOT,
    THINK_AND_STREAM_PROMPTS,
    TN_FREE_STRESS_24,
    VAE128_CKPT,
    aligned_contour_corr,
    extract_prosody_features,
    find_pair_wav,
    greedy_generate_from_mot_lora_off,
    load_wav_1d,
    nanmean_safe,
    paired_wer_bootstrap,
    score_wer_list,
)

# Strictly disjoint 3-shot prompt for LoRA-OFF Self-TN (zero overlap with Stress24 or dev200!)
SELF_TN_SYSTEM = (
    "Rewrite the input sentence into natural spoken English words for text-to-speech. "
    "Spell out numbers, years, decimals, fractions, percentages, currency, times, dates, units, and abbreviations into spoken words. "
    "Keep all other words, names, and meaning strictly unchanged. Output ONLY the rewritten sentence."
)
SELF_TN_SHOTS = [
    ("The price rose 12.5% to $1,200 in 2024.",
     "The price rose twelve point five percent to one thousand two hundred dollars in twenty twenty four."),
    ("Dr. Kim arrived at 42 Main Ave., Apt. 2A at 8:30 a.m.",
     "Doctor Kim arrived at forty two Main Avenue, Apartment two A at eight thirty A M."),
    ("Run 5 km in 30 mins on 16 GB RAM at 24 kHz.",
     "Run five kilometers in thirty minutes on sixteen gigabytes RAM at twenty four kilohertz."),
    ("The museum raised $3,500,000 and tickets cost $4.75.",
     "The museum raised three million five hundred thousand dollars and tickets cost four dollars and seventy five cents."),
]


@torch.inference_mode()
def lora_off_self_tn(tts: MoTStreamingTTS, raw_text: str, device: torch.device, max_new_tokens: int = 96) -> tuple[str, float, int]:
    """Zero-external-dependency Self-TN using the SAME live MoTStreamingTTS instance in LoRA-OFF mode."""
    msgs = [{"role": "system", "content": SELF_TN_SYSTEM}]
    for inp_ex, out_ex in SELF_TN_SHOTS:
        msgs.append({"role": "user", "content": inp_ex})
        msgs.append({"role": "assistant", "content": out_ex})
    msgs.append({"role": "user", "content": raw_text})

    prompt_str = tts.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    input_ids = tts.tok(prompt_str, return_tensors="pt").input_ids.to(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    gen_ids, _ = greedy_generate_from_mot_lora_off(tts, input_ids, max_new_tokens=max_new_tokens)
    torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0
    rewritten = tts.tok.decode(gen_ids.tolist(), skip_special_tokens=True).strip()
    # Keep first non-empty line only
    rewritten = next((ln.strip() for ln in rewritten.splitlines() if ln.strip()), raw_text)
    return rewritten, ms, int(len(gen_ids))


def audit_wetext_on_hard30(utts: dict, pairs: list[dict], hard_indices: list[int]) -> dict:
    """Inspect exact wetext + spell_out_number modifications on dev200 Hard-Text n=30."""
    try:
        from wetext import Normalizer as ZhEnNormalizer
        import inflect
        from mot_speech.utils.frontend_utils import spell_out_number
        en_tn = ZhEnNormalizer(lang="en", operator="tn")
        inf_p = inflect.engine()
        diffs = []
        for idx in hard_indices:
            raw = utts[pairs[idx]["target_utt_id"]]["text"]
            normed = spell_out_number(en_tn.normalize(raw), inf_p)
            if raw.strip() != normed.strip():
                diffs.append({"pair_idx": idx, "raw": raw, "wetext": normed})
        return {"ok": True, "n_modified": len(diffs), "n_total": len(hard_indices), "examples": diffs}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    ds = json.loads(DEV200_JSON.read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"]
    lat_map = torch.load(DEV200_LAT, map_location="cpu", weights_only=True)["latents"]
    spk_map = torch.load(DEV200_SPK, map_location="cpu", weights_only=True)
    hard_indices = [i for i, p in enumerate(pairs) if utts[p["target_utt_id"]].get("is_hard_text")]
    stress_items = TN_FREE_STRESS_24[:2] if args.smoke else TN_FREE_STRESS_24
    if args.smoke:
        hard_indices = hard_indices[:2]

    # Same 4 unseen dev200 prompts used in 4.2a
    seen_spks, stress_prompt_pairs = set(), []
    for p in pairs:
        pu = utts[p["prompt_utt_id"]]
        if pu["speaker_id"] not in seen_spks and 2.5 <= pu["num_samples"] / float(SR) <= 5.5:
            seen_spks.add(pu["speaker_id"])
            stress_prompt_pairs.append(p)
        if len(stress_prompt_pairs) == 4:
            break

    # Load SINGLE LIVE MoTStreamingTTS instance
    print("[4.2d] Loading live MoTStreamingTTS (P0-A1)...", flush=True)
    tts = MoTStreamingTTS(LM_CKPT, ADAPTER_CKPT, QWEN_DIR, CV2_DIR, device=device, max_cache_len=512)

    def make_pc_dev(uid: str):
        u = utts[uid]
        w24 = load_wav_1d(u["wav_path"], SR).to(device)
        pm = extract_cosyvoice2_mel(w24.unsqueeze(0)).transpose(1, 2).contiguous()
        return tts.prepare_prompt(u["text"], lat_map[uid], pm, spk_map[uid])

    stress_pcs = [make_pc_dev(pp["prompt_utt_id"]) for pp in stress_prompt_pairs]
    # Warmup CUDAGraph once
    _ = list(tts.synthesize_stream(stress_pcs[0], "Warmup check.", chunk_mode="fast_8z", flow_nfe=4, seed=1))

    # ==========================================================================
    # 1. Self-TN on Stress24 (n=24) -> Full nfe=6 & Stream fast8z nfe=4
    # ==========================================================================
    print(f"\n[4.2d 1/4] LoRA-OFF Self-TN -> LoRA-ON on Stress24 (n={len(stress_items)})...", flush=True)
    d_st = args.out_dir / "stress24_selftn"
    (d_st / "full_nfe6").mkdir(parents=True, exist_ok=True)
    (d_st / "stream_fast8z_nfe4").mkdir(parents=True, exist_ok=True)

    st_rewritten, st_tn_ms, st_tn_toks = [], [], []
    st_wavs_full, st_wavs_stream = [], []
    st_ttfas, st_rtfs = [], []

    for j, it in enumerate(stress_items):
        rew, ms, ntok = lora_off_self_tn(tts, it["raw"], device)
        st_rewritten.append(rew)
        st_tn_ms.append(ms)
        st_tn_toks.append(ntok)
        pc = stress_pcs[j % len(stress_pcs)]

        tts.lm.set_text_lora_enabled(True)
        # Full nfe=6
        chunks_f = list(tts.synthesize_stream(
            pc, rew, chunk_mode="full", cfg_scale=2.0, lm_nfe=4, noise_scale=0.5, sway_coef=-0.5, flow_nfe=6, max_frames=320, seed=100 + j
        ))
        pcm_f = np.concatenate([c.pcm for c in chunks_f]) if chunks_f else np.zeros(SR // 2, dtype=np.float32)
        wp_f = d_st / "full_nfe6" / f"{it['id']}.wav"
        sf.write(str(wp_f), pcm_f, SR)
        st_wavs_full.append(str(wp_f))

        # Stream fast8z nfe=4
        chunks_s = list(tts.synthesize_stream(
            pc, rew, chunk_mode="fast_8z", cfg_scale=2.0, lm_nfe=4, noise_scale=0.5, sway_coef=-0.5, flow_nfe=4, max_frames=320, seed=100 + j
        ))
        pcm_s = np.concatenate([c.pcm for c in chunks_s]) if chunks_s else np.zeros(SR // 2, dtype=np.float32)
        dur_s = max(1e-6, len(pcm_s) / float(SR))
        st_ttfas.append(chunks_s[0].emit_wall_sec * 1000.0 if chunks_s else 0.0)
        st_rtfs.append((chunks_s[-1].emit_wall_sec if chunks_s else 0.0) / dur_s)
        wp_s = d_st / "stream_fast8z_nfe4" / f"{it['id']}.wav"
        sf.write(str(wp_s), pcm_s, SR)
        st_wavs_stream.append(str(wp_s))
        print(f"  [Self-TN {it['id']}] tn={ms:.0f}ms ({ntok}t) | TTFA={st_ttfas[-1]:.0f}ms | REW={rew[:90]!r}", flush=True)

    # ==========================================================================
    # 2. Self-TN on dev200 Hard-Text (n=30) + wetext audit
    # ==========================================================================
    print(f"\n[4.2d 2/4] LoRA-OFF Self-TN -> LoRA-ON on dev200 Hard-Text (n={len(hard_indices)}) + wetext audit...", flush=True)
    wetext_audit = audit_wetext_on_hard30(utts, pairs, hard_indices)
    print(f"  [wetext audit] ok={wetext_audit.get('ok')} modified={wetext_audit.get('n_modified')}/{wetext_audit.get('n_total')}", flush=True)

    d_hd = args.out_dir / "hard30_selftn"
    d_hd.mkdir(parents=True, exist_ok=True)
    hd_rewritten, hd_tn_ms, hd_wavs = [], [], []
    for idx in hard_indices:
        p = pairs[idx]
        raw_t = utts[p["target_utt_id"]]["text"]
        rew, ms, _ = lora_off_self_tn(tts, raw_t, device, max_new_tokens=128)
        hd_rewritten.append(rew)
        hd_tn_ms.append(ms)
        pc = make_pc_dev(p["prompt_utt_id"])
        tts.lm.set_text_lora_enabled(True)
        chunks = list(tts.synthesize_stream(
            pc, rew, chunk_mode="full", cfg_scale=2.0, lm_nfe=4, noise_scale=0.5, sway_coef=-0.5, flow_nfe=6, max_frames=320, seed=42 + idx
        ))
        pcm = np.concatenate([c.pcm for c in chunks]) if chunks else np.zeros(SR // 2, dtype=np.float32)
        wp = d_hd / f"{idx:03d}.wav"
        sf.write(str(wp), pcm, SR)
        hd_wavs.append(str(wp))

    # ==========================================================================
    # 3. 4.2c Calibrated Think -> (Raw vs Self-TN) -> Stream (n=10, max_frames=320)
    # ==========================================================================
    prompts_c = THINK_AND_STREAM_PROMPTS[:2] if args.smoke else THINK_AND_STREAM_PROMPTS
    print(f"\n[4.2d 3/4] 4.2c Calibrated Think -> Raw/Self-TN -> Stream (n={len(prompts_c)}, max_frames=320)...", flush=True)
    d_c = args.out_dir / "42c_calibrated"
    (d_c / "raw_mf320").mkdir(parents=True, exist_ok=True)
    (d_c / "selftn_mf320").mkdir(parents=True, exist_ok=True)

    pc0 = make_pc_dev(pairs[0]["prompt_utt_id"])
    p0_wav = utts[pairs[0]["prompt_utt_id"]]["wav_path"]
    c_rows, c_wavs_raw, c_wavs_tn, c_ans_texts = [], [], [], []
    wavlm_jobs = []

    for j, item in enumerate(prompts_c):
        msgs = [{"role": "user", "content": item["prompt"]}]
        p_str = tts.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tts.tok(p_str, return_tensors="pt").input_ids.to(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        gen_ids, _ = greedy_generate_from_mot_lora_off(tts, inp, max_new_tokens=64)
        torch.cuda.synchronize(device)
        think_ms = (time.perf_counter() - t0) * 1000.0
        ans_txt = tts.tok.decode(gen_ids.tolist(), skip_special_tokens=True).strip()
        n_think_toks = int(len(gen_ids))

        # Self-TN on the LLM's own answer (same live instance, LoRA-OFF!)
        rew_ans, tn_ms, n_tn_toks = lora_off_self_tn(tts, ans_txt, device, max_new_tokens=96)

        tts.lm.set_text_lora_enabled(True)
        # Raw answer @ max_frames=320
        ch_r = list(tts.synthesize_stream(
            pc0, ans_txt, chunk_mode="fast_8z", cfg_scale=2.0, lm_nfe=4, noise_scale=0.5, sway_coef=-0.5, flow_nfe=4, max_frames=320, seed=500 + j
        ))
        pcm_r = np.concatenate([c.pcm for c in ch_r]) if ch_r else np.zeros(SR // 2, dtype=np.float32)
        dur_r = max(1e-6, len(pcm_r) / float(SR))
        wp_r = d_c / "raw_mf320" / f"{item['id']}.wav"
        sf.write(str(wp_r), pcm_r, SR)
        c_wavs_raw.append(str(wp_r))

        # Self-TN answer @ max_frames=320
        ch_t = list(tts.synthesize_stream(
            pc0, rew_ans, chunk_mode="fast_8z", cfg_scale=2.0, lm_nfe=4, noise_scale=0.5, sway_coef=-0.5, flow_nfe=4, max_frames=320, seed=500 + j
        ))
        pcm_t = np.concatenate([c.pcm for c in ch_t]) if ch_t else np.zeros(SR // 2, dtype=np.float32)
        dur_t = max(1e-6, len(pcm_t) / float(SR))
        wp_t = d_c / "selftn_mf320" / f"{item['id']}.wav"
        sf.write(str(wp_t), pcm_t, SR)
        c_wavs_tn.append(str(wp_t))
        c_ans_texts.append(ans_txt)

        c_rows.append({
            "id": item["id"], "cat": item["cat"],
            "answer_raw": ans_txt, "answer_selftn": rew_ans,
            "think_ms": round(think_ms, 1), "think_toks": n_think_toks,
            "selftn_ms": round(tn_ms, 1), "selftn_toks": n_tn_toks,
            "raw_ttfa_ms": round(ch_r[0].emit_wall_sec * 1000.0, 1),
            "raw_dur_sec": round(dur_r, 2),
            "raw_stream_rtf": round(ch_r[-1].emit_wall_sec / dur_r, 4),
            "raw_chunks": len(ch_r),
            "selftn_ttfa_ms": round(ch_t[0].emit_wall_sec * 1000.0, 1),
            "selftn_dur_sec": round(dur_t, 2),
            "selftn_stream_rtf": round(ch_t[-1].emit_wall_sec / dur_t, 4),
            "selftn_chunks": len(ch_t),
        })
        wavlm_jobs.append({"group": "42c_selftn_mf320", "id": item["id"], "tgt_spk": utts[pairs[0]["prompt_utt_id"]]["speaker_id"], "gen_wav": str(wp_t), "ref_wav": p0_wav})

    # ==========================================================================
    # 4. 4.2b-2 Expanded to 10 Unseen dev200 Speakers (+ Same-Speaker Neutral Ref)
    #    & 4.2b-3 Exact n=30 Orig-Prompt Baseline WavLM Jobs
    # ==========================================================================
    n_tgt_spks = 2 if args.smoke else 10
    print(f"\n[4.2d 4/4] 4.2b-2 Expanded Cross-Speaker Swapping ({n_tgt_spks} unseen dev200 speakers x 5 styles)...", flush=True)
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")

    @torch.inference_mode()
    def encode_128(wp: str):
        w24 = load_wav_1d(wp, SR)
        rem = (-w24.shape[0]) % 1920
        w_pad = F.pad(w24, (0, rem)) if rem > 0 else w24
        mu = vae128.encode(w_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu()
        return mu, w24.numpy()

    @torch.inference_mode()
    def render_z(pc, z128: torch.Tensor, seed: int) -> np.ndarray:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        mel = tts.render_mel_chunk(pc, z128.to(device=device, dtype=torch.float32), 0, n_timesteps=6, streaming=True, finalize=True)
        wav, _ = tts.hift.inference(speech_feat=mel, cache_source=torch.zeros(1, 1, 0, device=device))
        return wav[0].clamp(-1.0, 1.0).cpu().float().numpy()

    # Pick 5 expressive Expresso source utts (1 per style across speakers ex01..ex04)
    ed = json.loads(EXPRESSO_DEV.read_text(encoding="utf-8"))
    target_styles = ["default", "happy", "sad", "whisper", "enunciated"]
    spk_st = defaultdict(lambda: defaultdict(list))
    for uid, u in ed["utterances"].items():
        if u.get("style") in target_styles and 2.0 <= float(u.get("duration", 0.0)) <= 5.5:
            spk_st[u["raw_speaker_id"]][u["style"]].append(u)
    ex_spks = sorted(spk_st.keys())
    ex_sources = []
    for s_idx, st in enumerate(target_styles):
        spk_id = ex_spks[s_idx % len(ex_spks)]
        src_u = sorted(spk_st[spk_id][st], key=lambda x: x["utt_id"])[0]
        sz, src_np = encode_128(src_u["wav_path"])
        ex_sources.append((spk_id, st, src_u, sz, extract_prosody_features(src_np)))
    if args.smoke:
        ex_sources = ex_sources[:2]

    # Pick 10 distinct unseen dev200 speakers (each with prompt + a different target utt for same-spk reference!)
    tgt_dev_list = []
    seen_t = set()
    for p in pairs:
        p_uid, t_uid = p["prompt_utt_id"], p["target_utt_id"]
        pu, tu = utts[p_uid], utts[t_uid]
        sid = pu["speaker_id"]
        if sid in seen_t or not (2.5 <= pu["num_samples"] / float(SR) <= 5.5):
            continue
        seen_t.add(sid)
        tgt_dev_list.append((sid, p_uid, t_uid, pu, tu))
        if len(tgt_dev_list) == n_tgt_spks:
            break

    d_b2 = args.out_dir / "42b2_10spk_cross"
    d_b2.mkdir(parents=True, exist_ok=True)
    b2_rows = []
    for s_i, (sid, p_uid, t_uid, pu, tu) in enumerate(tgt_dev_list):
        pc_t = make_pc_dev(p_uid)
        # Same-speaker neutral reference (target speaker's own 128d GT mu rendered with own prompt_mel)
        own_out = render_z(pc_t, lat_map[t_uid].float(), seed=700 + s_i)
        wp_own = d_b2 / f"own_ref_{sid}.wav"
        sf.write(str(wp_own), own_out, SR)
        wavlm_jobs.append({"group": "42b2_10spk_own_gt_mu_ref", "id": sid, "tgt_spk": sid, "gen_wav": str(wp_own), "ref_wav": pu["wav_path"]})

        # Cross-speaker renders with Expresso expressive z_src
        for e_i, (ex_spk, st, src_u, sz, src_f) in enumerate(ex_sources):
            out_np = render_z(pc_t, sz, seed=800 + s_i * 10 + e_i)
            wp_x = d_b2 / f"cross_{sid}__src_{ex_spk}_{st}.wav"
            sf.write(str(wp_x), out_np, SR)
            out_f = extract_prosody_features(out_np)
            corr = aligned_contour_corr(src_f, out_f)
            b2_rows.append({
                "tgt_spk": sid, "src_spk": ex_spk, "style": st,
                "dur_diff_ms": round(abs(out_f["dur_sec"] - src_f["dur_sec"]) * 1000.0, 1),
                "f0_r": round(corr["f0_r"], 4) if not math.isnan(corr["f0_r"]) else None,
                "energy_r": round(corr["energy_r"], 4) if not math.isnan(corr["energy_r"]) else None,
            })
            wavlm_jobs.append({
                "group": "42b2_10spk_cross",
                "id": f"{sid}__{ex_spk}_{st}",
                "tgt_spk": sid,
                "gen_wav": str(wp_x), "ref_wav": pu["wav_path"], "src_wav": src_u["wav_path"],
            })

    # Add 4.2b-3 exact n=30 orig-prompt baseline WavLM jobs (from existing A1 full nfe=6 wavs!)
    r42b_prev = ROOT / "runs/mot-v1/phase4_2_llm_probes/42b_decoupling/report_42b.json"
    if r42b_prev.exists():
        b3_prev_rows = json.loads(r42b_prev.read_text())["42b3_prompt_swap"]["rows"]
        for r in (b3_prev_rows[:2] if args.smoke else b3_prev_rows):
            pidx = r["pair_idx"]
            p = pairs[pidx]
            wavlm_jobs.append({
                "group": "42b3_orig_prompt_baseline_n30",
                "id": f"p{pidx}_orig",
                "tgt_spk": utts[p["target_utt_id"]]["speaker_id"],
                "gen_wav": str(find_pair_wav(A1_FULL_DIR, pidx)),
                "ref_wav": utts[p["prompt_utt_id"]]["wav_path"],
            })

    del tts, vae128
    gc.collect()
    torch.cuda.empty_cache()

    # ==========================================================================
    # Transcribe all new wavs in ONE faster-whisper pass
    # ==========================================================================
    print("\n[4.2d] Transcribing all outputs with faster-whisper-large-v3...", flush=True)
    all_w = st_wavs_full + st_wavs_stream + hd_wavs + c_wavs_raw + c_wavs_tn
    all_h = transcribe_batch_faster_whisper(all_w, WHISPER_DIR, WHISPER_PY)
    n1, n2, n3, n4 = len(st_wavs_full), len(st_wavs_stream), len(hd_wavs), len(c_wavs_raw)
    h_st_full = all_h[:n1]
    h_st_stream = all_h[n1 : n1 + n2]
    h_hd = all_h[n1 + n2 : n1 + n2 + n3]
    h_c_raw = all_h[n1 + n2 + n3 : n1 + n2 + n3 + n4]
    h_c_tn = all_h[n1 + n2 + n3 + n4 :]

    # Score Stress24 Self-TN (identical symmetric metric as 4.2a!)
    st_raw_refs = [it["raw"] for it in stress_items]
    st_spk_refs = [it["spoken"] for it in stress_items]

    def summarize_stress(hyps: list[str]) -> dict:
        sc_raw = score_wer_list(st_raw_refs, hyps, use_tn_norm=True)
        sc_spk = score_wer_list(st_spk_refs, hyps, use_tn_norm=True)
        by_cat = defaultdict(lambda: [0, 0])
        for it, r in zip(stress_items, sc_raw["per_item"]):
            by_cat[it["cat"]][0] += r["S"] + r["D"] + r["I"]
            by_cat[it["cat"]][1] += r["N"]
        return {
            "wer_sym_raw_pct": round(sc_raw["wer"] * 100.0, 2),
            "wer_sym_spoken_pct": round(sc_spk["wer"] * 100.0, 2),
            "S": sc_raw["S"], "D": sc_raw["D"], "I": sc_raw["I"], "N": sc_raw["N"],
            "by_category_pct": {c: round(e / max(1, n) * 100.0, 2) for c, (e, n) in by_cat.items()},
            "per_item": sc_raw["per_item"],
        }

    st_full_sc = summarize_stress(h_st_full)
    st_stream_sc = summarize_stress(h_st_stream)
    print(f"  [Stress24 Self-TN Full   nfe=6] WER(sym_raw)={st_full_sc['wer_sym_raw_pct']:.2f}% | WER(sym_spk)={st_full_sc['wer_sym_spoken_pct']:.2f}% | avg Self-TN={np.mean(st_tn_ms):.1f}ms", flush=True)
    print(f"  [Stress24 Self-TN Stream nfe=4] WER(sym_raw)={st_stream_sc['wer_sym_raw_pct']:.2f}% | WER(sym_spk)={st_stream_sc['wer_sym_spoken_pct']:.2f}% | TTFA p50={np.percentile(st_ttfas, 50):.1f}ms | StreamRTF={np.mean(st_rtfs):.4f}", flush=True)

    # Score dev200 Hard-Text Self-TN (identical metric as 4.2a!)
    hd_refs = [utts[pairs[i]["target_utt_id"]].get("normalized_text", utts[pairs[i]["target_utt_id"]]["text"]) for i in hard_indices]
    hd_sc = score_wer_list(hd_refs, h_hd, use_tn_norm=False)
    print(f"  [dev200 Hard-Text Self-TN n={len(hard_indices)}] WER={hd_sc['wer']*100:.2f}% (S={hd_sc['S']} D={hd_sc['D']} I={hd_sc['I']} N={hd_sc['N']}) | avg Self-TN={np.mean(hd_tn_ms):.1f}ms", flush=True)

    # Score 4.2c Calibrated (max_frames=320: Raw vs Self-TN)
    sc_c_raw = score_wer_list(c_ans_texts, h_c_raw, use_tn_norm=True)
    sc_c_tn = score_wer_list(c_ans_texts, h_c_tn, use_tn_norm=True)
    for r, hr, ht, pr, pt in zip(c_rows, h_c_raw, h_c_tn, sc_c_raw["per_item"], sc_c_tn["per_item"]):
        r["hyp_raw"] = hr; r["wer_raw_pct"] = round(pr["wer"] * 100.0, 2)
        r["hyp_selftn"] = ht; r["wer_selftn_pct"] = round(pt["wer"] * 100.0, 2)
    print(f"  [4.2c Calibrated mf=320 n={len(c_rows)}] Raw WER={sc_c_raw['wer']*100:.2f}% (D={sc_c_raw['D']}) -> Self-TN WER={sc_c_tn['wer']*100:.2f}% (D={sc_c_tn['D']}) | TTFA_p50={np.percentile([r['selftn_ttfa_ms'] for r in c_rows], 50):.1f}ms", flush=True)

    # Paired bootstrap vs 4.2a Stress24 baselines if full run & 4.2a report exists
    st_boot = {}
    r42a_prev = ROOT / "runs/mot-v1/phase4_2_llm_probes/42a_tn_free/report_42a.json"
    if not args.smoke and r42a_prev.exists():
        prev_t = json.loads(r42a_prev.read_text())["stress24"]["transcripts"]
        for base_k in ("mot_a1_full_nfe6", "cv2_tn_free", "cv2_ext_tn"):
            base_rows = score_wer_list(st_raw_refs, [t[base_k] for t in prev_t], use_tn_norm=True)["per_item"]
            st_boot[f"selftn_stream_vs_{base_k}"] = paired_wer_bootstrap(base_rows, st_stream_sc["per_item"])
            st_boot[f"selftn_full_vs_{base_k}"] = paired_wer_bootstrap(base_rows, st_full_sc["per_item"])

    b2_summary = {
        "n_samples": len(b2_rows), "n_unseen_tgt_speakers": len(tgt_dev_list),
        "n_styles": len(ex_sources),
        "mean_f0_r_vs_src": round(nanmean_safe([r["f0_r"] for r in b2_rows]), 4),
        "mean_energy_r_vs_src": round(nanmean_safe([r["energy_r"] for r in b2_rows]), 4),
        "mean_dur_diff_ms": round(float(np.mean([r["dur_diff_ms"] for r in b2_rows])), 1),
    }
    print(f"  [4.2b-2 10-Spk Cross n={len(b2_rows)}] F0_r={b2_summary['mean_f0_r_vs_src']} | Energy_r={b2_summary['mean_energy_r_vs_src']} | dur_diff={b2_summary['mean_dur_diff_ms']}ms", flush=True)

    (args.out_dir / "wavlm_jobs_42d.json").write_text(json.dumps(wavlm_jobs, indent=2), encoding="utf-8")
    report = {
        "smoke": args.smoke,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "stress24_selftn": {
            "n": len(stress_items),
            "selftn_ms_mean": round(float(np.mean(st_tn_ms)), 1),
            "selftn_ms_p50": round(float(np.percentile(st_tn_ms, 50)), 1),
            "selftn_tok_mean": round(float(np.mean(st_tn_toks)), 1),
            "selftn_tok_per_sec": round(float(sum(st_tn_toks) / max(1e-6, sum(st_tn_ms) / 1000.0)), 1),
            "stream_ttfa_p50_ms": round(float(np.percentile(st_ttfas, 50)), 1),
            "stream_rtf_mean": round(float(np.mean(st_rtfs)), 4),
            "full_nfe6": {k: v for k, v in st_full_sc.items() if k != "per_item"},
            "stream_fast8z_nfe4": {k: v for k, v in st_stream_sc.items() if k != "per_item"},
            "paired_bootstrap": st_boot,
            "transcripts": [
                {"id": it["id"], "cat": it["cat"], "raw": it["raw"], "selftn": rew, "tn_ms": round(ms, 1),
                 "hyp_full": hf, "hyp_stream": hs}
                for it, rew, ms, hf, hs in zip(stress_items, st_rewritten, st_tn_ms, h_st_full, h_st_stream)
            ],
        },
        "hard30_selftn": {
            "n": len(hard_indices),
            "wer_pct": round(hd_sc["wer"] * 100.0, 2),
            "S": hd_sc["S"], "D": hd_sc["D"], "I": hd_sc["I"], "N": hd_sc["N"],
            "selftn_ms_mean": round(float(np.mean(hd_tn_ms)), 1),
            "wetext_audit": wetext_audit,
        },
        "42c_calibrated": {
            "max_frames": 320,
            "raw_wer_pct": round(sc_c_raw["wer"] * 100.0, 2),
            "raw_S": sc_c_raw["S"], "raw_D": sc_c_raw["D"], "raw_I": sc_c_raw["I"], "raw_N": sc_c_raw["N"],
            "selftn_wer_pct": round(sc_c_tn["wer"] * 100.0, 2),
            "selftn_S": sc_c_tn["S"], "selftn_D": sc_c_tn["D"], "selftn_I": sc_c_tn["I"], "selftn_N": sc_c_tn["N"],
            "think_tok_mean": round(float(np.mean([r["think_toks"] for r in c_rows])), 1),
            "think_tok_per_sec": round(float(sum(r["think_toks"] for r in c_rows) / max(1e-6, sum(r["think_ms"] for r in c_rows) / 1000.0)), 1),
            "selftn_ms_mean": round(float(np.mean([r["selftn_ms"] for r in c_rows])), 1),
            "selftn_ttfa_p50_ms": round(float(np.percentile([r["selftn_ttfa_ms"] for r in c_rows], 50)), 1),
            "selftn_stream_rtf_mean": round(float(np.mean([r["selftn_stream_rtf"] for r in c_rows])), 4),
            "rows": c_rows,
        },
        "42b2_10spk_cross": {"summary": b2_summary, "rows": b2_rows},
    }
    (args.out_dir / "report_42d.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Phase 4.2d] Saved -> {args.out_dir / 'report_42d.json'} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
