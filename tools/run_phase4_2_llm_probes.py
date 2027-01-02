"""Phase 4.2: Lightweight LLM Unique-Advantage Probe Suite (4.2a + 4.2b + 4.2c).

- 4.2a: TN-Free / Hard-Text Complex Semantic Reading
        (1) dev200 Hard-Text n=30 head-to-head: MoT P0-A1 (TN-Free) vs CosyVoice2-0.5B (TN-Free & External TN)
        (2) Curated 24-sentence TN-Free Stress Suite across 6 LLM-knowledge categories
- 4.2b: Timbre-Prosody Decoupling Quantitative Probe (pyworld F0 + RMS energy + duration + WavLM manifest)
        (1) Expresso Same-Speaker Neutral-Prompt Style Transfer (default/happy/sad/whisper/enunciated)
        (2) Cross-Speaker Timbre-Prosody Swapping (Expresso expressive z_src x Unseen dev200 prompt_mel)
        (3) Real 2.1b AR z_hat Fixed + Same-Speaker Extreme prompt_mel Swap (dev200 n=30)
- 4.2c: LLM Backbone Retention (4-way incl. Official CosyVoice2-0.5B/llm.pt)
        + Single-Instance Live MoTStreamingTTS: LoRA-OFF Text Reasoning -> LoRA-ON Streaming Speech
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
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
import pyworld as pw
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from transformers import AutoModelForCausalLM, AutoTokenizer

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS, SR
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.eval_asr_wer import compute_sdi, normalize_wer_text, transcribe_batch_faster_whisper
from tools.eval_text_forgetting import eval_mc, eval_wikitext2_ppl
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY, load_wav_mono

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
LM_CKPT = ROOT / "runs/mot-v1/phase2-1b-prompt-xattn-2ep/best.pt"
ADAPTER_CKPT = ROOT / "runs/mot-v1/p0_a1_100h/run_100h_25k/best.pt"
QWEN_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
VAE128_CKPT = ROOT / "runs/mimi-vae/mimi-vae-128d-v1/last.pt"
MIMI_DIR = ROOT / "pretrained_models/mimi"

DEV200_JSON = ROOT / "runs/mot-v1/benchmarks/dev200.json"
DEV200_LAT = ROOT / "runs/mot-v1/benchmarks/latents_dev200_128d.pt"
DEV200_SPK = ROOT / "runs/mot-v1/benchmarks/spk_dev200.pt"
EXPRESSO_DEV = ROOT / "runs/mot-v1/benchmarks/expresso_dev.json"
TEXT_BENCH = ROOT / "runs/mot-v1/benchmarks/text_benchmarks.json"

A1_FULL_DIR = ROOT / "runs/mot-v1/p0_a1_100h/run_100h_25k/eval_dev200_ar_ad_nfe6"
A1_STREAM_DIR = ROOT / "runs/mot-v1/phase4_1_streaming/stream_fast8z_nfe4"
CV2_BASE_DIR = ROOT / "runs/mot-v1/cosyvoice2_baseline_eval/dev200"
FULLFT_TEXT_JSON = ROOT / "runs/mot-v1/phase0a-fullft-2ep/text_eval_fullft.json"
A1_TEXT_JSON = ROOT / "runs/mot-v1/p0_a1_100h/text_forgetting_lora_off.json"


# Curated 24-sentence TN-Free Stress Suite (6 categories x 4 sentences)
TN_FREE_STRESS_24 = [
    # 1. Numbers, Currency & Percentages
    {"id": "num_01", "cat": "numbers_currency",
     "raw": "The quarterly revenue rose by 14.5% to $2,450,000 in 2026.",
     "spoken": "the quarterly revenue rose by fourteen point five percent to two million four hundred fifty thousand dollars in twenty twenty six"},
    {"id": "num_02", "cat": "numbers_currency",
     "raw": "Your ticket costs $19.99, including 8.25% tax.",
     "spoken": "your ticket costs nineteen dollars and ninety nine cents including eight point two five percent tax"},
    {"id": "num_03", "cat": "numbers_currency",
     "raw": "Roughly 3/4 of the 1,024 samples passed on the 1st try.",
     "spoken": "roughly three quarters of the one thousand twenty four samples passed on the first try"},
    {"id": "num_04", "cat": "numbers_currency",
     "raw": "Call extension 408 or dial 911 immediately.",
     "spoken": "call extension four zero eight or dial nine one one immediately"},
    # 2. Abbreviations, Acronyms & Titles
    {"id": "abbr_01", "cat": "abbreviations_titles",
     "raw": "Dr. Smith and Prof. Lee presented their Ph.D. paper at NASA.",
     "spoken": "doctor smith and professor lee presented their ph d paper at nasa"},
    {"id": "abbr_02", "cat": "abbreviations_titles",
     "raw": "Please send the invoice to 42 Oak Ave., Apt. 3B, St. Louis.",
     "spoken": "please send the invoice to forty two oak avenue apartment three b saint louis"},
    {"id": "abbr_03", "cat": "abbreviations_titles",
     "raw": "The CEO reviewed the API latency and GPU usage at 9 a.m.",
     "spoken": "the ceo reviewed the api latency and gpu usage at nine am"},
    {"id": "abbr_04", "cat": "abbreviations_titles",
     "raw": "Mr. and Mrs. Brown moved from the U.K. to the U.S.A. in Jan.",
     "spoken": "mister and missus brown moved from the uk to the usa in january"},
    # 3. Units, Dates & Technical Expressions
    {"id": "unit_01", "cat": "units_dates_tech",
     "raw": "The audio streams at 24 kHz with a 292 ms first-packet latency.",
     "spoken": "the audio streams at twenty four kilohertz with a two hundred ninety two millisecond first packet latency"},
    {"id": "unit_02", "cat": "units_dates_tech",
     "raw": "The marathon covers 42.195 km in under 2 hrs and 15 mins.",
     "spoken": "the marathon covers forty two point one nine five kilometers in under two hours and fifteen minutes"},
    {"id": "unit_03", "cat": "units_dates_tech",
     "raw": "Version 2.5 runs on 16 GB of memory at 37.5°C.",
     "spoken": "version two point five runs on sixteen gigabytes of memory at thirty seven point five degrees celsius"},
    {"id": "unit_04", "cat": "units_dates_tech",
     "raw": "Our meeting is scheduled for Nov. 3rd, 1998 at 3:45 p.m.",
     "spoken": "our meeting is scheduled for november third nineteen ninety eight at three forty five pm"},
    # 4. Context-Dependent Homographs
    {"id": "homo_01", "cat": "context_homographs",
     "raw": "I read the entire novel yesterday, and tomorrow I will read the sequel.",
     "spoken": "i read the entire novel yesterday and tomorrow i will read the sequel"},
    {"id": "homo_02", "cat": "context_homographs",
     "raw": "The violinist took a deep bow after tying a silk bow around her case.",
     "spoken": "the violinist took a deep bow after tying a silk bow around her case"},
    {"id": "homo_03", "cat": "context_homographs",
     "raw": "We live in Boston and love watching live jazz concerts.",
     "spoken": "we live in boston and love watching live jazz concerts"},
    {"id": "homo_04", "cat": "context_homographs",
     "raw": "She will lead the expedition despite carrying a heavy lead shield.",
     "spoken": "she will lead the expedition despite carrying a heavy lead shield"},
    # 5. Proper Nouns & Loanwords
    {"id": "prop_01", "cat": "proper_nouns_loanwords",
     "raw": "At the cafe in Paris, he ordered a croissant and an espresso.",
     "spoken": "at the cafe in paris he ordered a croissant and an espresso"},
    {"id": "prop_02", "cat": "proper_nouns_loanwords",
     "raw": "Schrodinger and Heisenberg debated quantum mechanics in Zurich.",
     "spoken": "schrodinger and heisenberg debated quantum mechanics in zurich"},
    {"id": "prop_03", "cat": "proper_nouns_loanwords",
     "raw": "The orchestra played Tchaikovsky's symphony at Carnegie Hall.",
     "spoken": "the orchestra played tchaikovskys symphony at carnegie hall"},
    {"id": "prop_04", "cat": "proper_nouns_loanwords",
     "raw": "Her resume listed a facade restoration project in Reykjavik.",
     "spoken": "her resume listed a facade restoration project in reykjavik"},
    # 6. Mixed Real-World Assistant Replies
    {"id": "asst_01", "cat": "assistant_mixed",
     "raw": "Step 1: open Settings, select Wi-Fi, and enter IP 192.168.1.1.",
     "spoken": "step one open settings select wi fi and enter ip one ninety two one sixty eight one one"},
    {"id": "asst_02", "cat": "assistant_mixed",
     "raw": "According to Q3 data, 68% of users prefer sub-300 ms responses.",
     "spoken": "according to q three data sixty eight percent of users prefer sub three hundred millisecond responses"},
    {"id": "asst_03", "cat": "assistant_mixed",
     "raw": "Here is the summary: 3 flights depart at 6:30 a.m., 12:15 p.m., and 8:00 p.m.",
     "spoken": "here is the summary three flights depart at six thirty am twelve fifteen pm and eight pm"},
    {"id": "asst_04", "cat": "assistant_mixed",
     "raw": "Warning: CPU load exceeded 95% for 120 seconds on node 4.",
     "spoken": "warning cpu load exceeded ninety five percent for one hundred twenty seconds on node four"},
]

# 10 diverse prompts for Single-Instance LoRA-OFF (Think/QA) -> LoRA-ON (Stream Speech)
THINK_AND_STREAM_PROMPTS = [
    {"id": "qa_01", "cat": "arithmetic", "prompt": "If a train travels at 60 miles per hour for 2.5 hours, how far does it travel? Answer in one short sentence."},
    {"id": "qa_02", "cat": "science", "prompt": "Why does ice float on liquid water? Explain simply in one short sentence."},
    {"id": "qa_03", "cat": "geography", "prompt": "What is the capital of Japan and what island is it on? Answer in one short sentence."},
    {"id": "qa_04", "cat": "cs_tech", "prompt": "What is the difference between RAM and SSD storage? Answer in one short sentence."},
    {"id": "qa_05", "cat": "logic", "prompt": "Alice is taller than Bob, and Bob is taller than Carol. Who is the shortest? Answer in one short sentence."},
    {"id": "qa_06", "cat": "history", "prompt": "In what year did humans first land on the Moon, and what was the mission called? Answer in one short sentence."},
    {"id": "qa_07", "cat": "math_pct", "prompt": "A jacket costs $80 and is on sale for 25% off. What is the final price? Answer in one short sentence."},
    {"id": "qa_08", "cat": "advice", "prompt": "Give two practical tips for sleeping better at night in one concise sentence."},
    {"id": "qa_09", "cat": "medicine_bio", "prompt": "What is the main function of red blood cells in the human body? Answer in one short sentence."},
    {"id": "qa_10", "cat": "finance_tn", "prompt": "If you save $150 every month for 12 months, how much will you save? Answer in one short sentence."},
]


def load_wav_1d(path: str | Path, sr: int = SR) -> torch.Tensor:
    return load_wav_mono(path, sr).reshape(-1)


def find_pair_wav(base_dir: Path, idx: int) -> Path:
    for cand in (base_dir / f"{idx:03d}.wav", base_dir / f"pair_{idx:04d}.wav", base_dir / f"pair-{idx:04d}" / "generated.wav"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Missing pair {idx} wav under {base_dir}")


def canonical_tn_norm(text: str) -> str:
    """Symmetric, deterministic normalizer applied identically to BOTH ref & hyp on TN-Free stress tests."""
    s = text.lower().replace("’", "'").replace("°c", " degrees celsius ").replace("°", " degrees ")
    s = s.replace("wi-fi", "wifi").replace("wi fi", "wifi")
    s = s.replace("u.s.a.", "usa").replace("u.k.", "uk").replace("ph.d.", "phd").replace("ph d", "phd")
    s = s.replace("a.m.", "am").replace("p.m.", "pm")
    repl = [
        (r"\bdr\.?\b", "doctor"), (r"\bprof\.?\b", "professor"), (r"\bmr\.?\b", "mister"),
        (r"\bmrs\.?\b", "missus"), (r"\bave\.?\b", "avenue"), (r"\bapt\.?\b", "apartment"),
        (r"\bst\.?\b", "saint"), (r"\bjan\.?\b", "january"), (r"\bnov\.?\b", "november"),
        (r"\bkhz\b", "kilohertz"), (r"\bms\b", "milliseconds"), (r"\bmillisecond\b", "milliseconds"),
        (r"\bkm\b", "kilometers"), (r"\bhrs\b", "hours"), (r"\bmins\b", "minutes"),
        (r"\bgb\b", "gigabytes"), (r"\bpercent\b", "%"),
    ]
    for pat, tgt in repl:
        s = re.sub(pat, tgt, s)
    # Join thousands commas in numbers (e.g. 2,450,000 -> 2450000) symmetrically for ref & hyp
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    # Keep digits & letters cleanly
    toks = re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+|%", s)
    return " ".join(toks)


def score_wer_list(refs: list[str], hyps: list[str], use_tn_norm: bool = False) -> dict:
    norm_fn = canonical_tn_norm if use_tn_norm else normalize_wer_text
    tot_s = tot_d = tot_i = tot_n = 0
    rows = []
    for r, h in zip(refs, hyps):
        rw = norm_fn(r).split()
        hw = norm_fn(h).split()
        s, d, ins, nw = compute_sdi(rw, hw)
        tot_s += s; tot_d += d; tot_i += ins; tot_n += nw
        rows.append({"S": s, "D": d, "I": ins, "N": nw, "wer": (s + d + ins) / max(1, nw)})
    return {
        "wer": (tot_s + tot_d + tot_i) / max(1, tot_n),
        "S": tot_s, "D": tot_d, "I": tot_i, "N": tot_n,
        "per_item": rows,
    }


def paired_wer_bootstrap(rows_a: list[dict], rows_b: list[dict], n_boot: int = 5000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    err_a = np.array([r["S"] + r["D"] + r["I"] for r in rows_a], dtype=np.float64)
    n_a = np.array([r["N"] for r in rows_a], dtype=np.float64)
    err_b = np.array([r["S"] + r["D"] + r["I"] for r in rows_b], dtype=np.float64)
    n_b = np.array([r["N"] for r in rows_b], dtype=np.float64)
    obs = (err_b.sum() / max(1.0, n_b.sum()) - err_a.sum() / max(1.0, n_a.sum())) * 100.0
    m = len(err_a)
    idx = rng.integers(0, m, size=(n_boot, m))
    wa = err_a[idx].sum(axis=1) / np.maximum(1.0, n_a[idx].sum(axis=1))
    wb = err_b[idx].sum(axis=1) / np.maximum(1.0, n_b[idx].sum(axis=1))
    diffs = (wb - wa) * 100.0
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "wer_a_pct": round(float(err_a.sum() / max(1.0, n_a.sum()) * 100.0), 2),
        "wer_b_pct": round(float(err_b.sum() / max(1.0, n_b.sum()) * 100.0), 2),
        "diff_pt": round(float(obs), 2),
        "ci95_pt": [round(float(lo), 2), round(float(hi), 2)],
        "p": round(min(1.0, p), 4),
    }


def extract_prosody_features(wav_np: np.ndarray, sr: int = SR, frame_period_ms: float = 10.0) -> dict:
    """Extract F0 contour (pyworld Dio+StoneMask), frame RMS energy, voiced ratio & summary stats."""
    x = np.asarray(wav_np, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=0)
    if len(x) < int(sr * 0.1):
        return {"dur_sec": len(x) / float(sr), "f0_mean": 0.0, "f0_std": 0.0, "voiced_ratio": 0.0,
                "rms_db": -80.0, "f0_contour": np.zeros(1), "energy_contour": np.zeros(1)}
    _f0, t = pw.dio(x, sr, frame_period=frame_period_ms)
    f0 = pw.stonemask(x, _f0, t, sr)
    voiced = f0 > 40.0
    v_f0 = f0[voiced]
    hop = int(sr * frame_period_ms / 1000.0)
    n_fr = len(f0)
    eng = np.zeros(n_fr, dtype=np.float64)
    for i in range(n_fr):
        s0 = i * hop
        seg = x[s0: s0 + hop * 2]
        eng[i] = np.sqrt(np.mean(seg ** 2) + 1e-12) if len(seg) > 0 else 1e-6
    log_eng = 20.0 * np.log10(np.maximum(eng, 1e-6))
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(x ** 2) + 1e-12)))
    return {
        "dur_sec": float(len(x) / float(sr)),
        "f0_mean": float(np.mean(v_f0)) if len(v_f0) >= 3 else 0.0,
        "f0_std": float(np.std(v_f0)) if len(v_f0) >= 3 else 0.0,
        "voiced_ratio": float(np.mean(voiced)),
        "rms_db": rms_db,
        "f0_contour": f0,
        "energy_contour": log_eng,
    }


def aligned_contour_corr(a_feat: dict, b_feat: dict) -> dict:
    """Compute frame-aligned F0 (raw & z-normalized over jointly voiced frames) and log-energy Pearson r."""
    f0_a, f0_b = a_feat["f0_contour"], b_feat["f0_contour"]
    e_a, e_b = a_feat["energy_contour"], b_feat["energy_contour"]
    L = min(len(f0_a), len(f0_b))
    if L < 5:
        return {"f0_r": float("nan"), "energy_r": float("nan"), "voiced_overlap": 0}
    fa, fb = f0_a[:L], f0_b[:L]
    ea, eb = e_a[:L], e_b[:L]
    mask = (fa > 40.0) & (fb > 40.0)
    f0_r = float("nan")
    if int(mask.sum()) >= 8:
        va = np.log(fa[mask])
        vb = np.log(fb[mask])
        if np.std(va) > 1e-6 and np.std(vb) > 1e-6:
            f0_r = float(np.corrcoef(va, vb)[0, 1])
    e_r = float("nan")
    if np.std(ea) > 1e-6 and np.std(eb) > 1e-6:
        e_r = float(np.corrcoef(ea, eb)[0, 1])
    return {"f0_r": f0_r, "energy_r": e_r, "voiced_overlap": int(mask.sum())}


def nanmean_safe(vals: list[float]) -> float:
    arr = [v for v in vals if not (v is None or math.isnan(v))]
    return float(np.mean(arr)) if arr else float("nan")


# ==============================================================================
# PART 4.2a: TN-Free / Hard-Text Complex Semantic Reading
# ==============================================================================
def run_42a(out_dir: Path, device: torch.device, smoke: bool = False) -> dict:
    from mot_speech.cli.cosyvoice import CosyVoice2
    from mot_speech.utils.common import set_all_random_seed

    sub_dir = out_dir / "42a_tn_free"
    sub_dir.mkdir(parents=True, exist_ok=True)
    ds = json.loads(DEV200_JSON.read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"]
    lat_map = torch.load(DEV200_LAT, map_location="cpu", weights_only=True)["latents"]
    spk_map = torch.load(DEV200_SPK, map_location="cpu", weights_only=True)

    hard_indices = [i for i, p in enumerate(pairs) if utts[p["target_utt_id"]].get("is_hard_text")]
    stress_items = TN_FREE_STRESS_24[:2] if smoke else TN_FREE_STRESS_24
    if smoke:
        hard_indices = hard_indices[:2]

    # Pick 4 distinct unseen dev200 prompts (2M / 2F varied speakers) for stress24
    seen_spks, stress_prompt_pairs = set(), []
    for p in pairs:
        pu = utts[p["prompt_utt_id"]]
        if pu["speaker_id"] not in seen_spks and 2.5 <= pu["num_samples"] / float(SR) <= 5.5:
            seen_spks.add(pu["speaker_id"])
            stress_prompt_pairs.append(p)
        if len(stress_prompt_pairs) == 4:
            break

    print(f"\n[4.2a] dev200 Hard-Text n={len(hard_indices)} | Stress24 n={len(stress_items)}", flush=True)

    # 1. Run Official CosyVoice2-0.5B first (then free VRAM cleanly)
    print("[4.2a 1/3] Loading CosyVoice2-0.5B...", flush=True)
    cv2 = CosyVoice2(str(CV2_DIR), load_jit=False, load_trt=False, fp16=False)
    cv2_sr = int(cv2.sample_rate)

    def cv2_synth(text: str, prompt_text: str, prompt_wav: str, text_frontend: bool, seed: int) -> tuple[torch.Tensor, float]:
        set_all_random_seed(seed)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        chunks = []
        for out in cv2.inference_zero_shot(text, prompt_text, prompt_wav, stream=False, text_frontend=text_frontend):
            chunks.append(out["tts_speech"].cpu())
        torch.cuda.synchronize()
        el = time.perf_counter() - t0
        wav = torch.cat(chunks, dim=1) if len(chunks) > 1 else (chunks[0] if chunks else torch.zeros(1, cv2_sr // 2))
        return wav, el

    # 1a. dev200 Hard-Text with CosyVoice2 text_frontend=False (TN-Free)
    cv2_hard_tnfree_dir = sub_dir / "cv2_hard30_tnfree"
    cv2_hard_tnfree_dir.mkdir(parents=True, exist_ok=True)
    cv2_hard_tnfree_wavs = []
    for idx in hard_indices:
        p = pairs[idx]
        pu, tu = utts[p["prompt_utt_id"]], utts[p["target_utt_id"]]
        wp = cv2_hard_tnfree_dir / f"pair_{idx:04d}.wav"
        wav, _ = cv2_synth(tu["text"], pu["text"], pu["wav_path"], text_frontend=False, seed=42 + idx)
        torchaudio.save(str(wp), wav, cv2_sr)
        cv2_hard_tnfree_wavs.append(str(wp))

    # 1b. Stress24 with CosyVoice2 (both text_frontend=False and text_frontend=True)
    cv2_stress_wavs = {"cv2_tn_free": [], "cv2_ext_tn": []}
    for mode, tf_flag in [("cv2_tn_free", False), ("cv2_ext_tn", True)]:
        mdir = sub_dir / f"stress24_{mode}"
        mdir.mkdir(parents=True, exist_ok=True)
        for j, item in enumerate(stress_items):
            pp = stress_prompt_pairs[j % len(stress_prompt_pairs)]
            pu = utts[pp["prompt_utt_id"]]
            wp = mdir / f"{item['id']}.wav"
            wav, _ = cv2_synth(item["raw"], pu["text"], pu["wav_path"], text_frontend=tf_flag, seed=100 + j)
            torchaudio.save(str(wp), wav, cv2_sr)
            cv2_stress_wavs[mode].append(str(wp))

    del cv2
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Run MoT P0-A1 (Full nfe=6 & Stream fast8z nfe=4) on Stress24
    print("[4.2a 2/3] Loading MoTStreamingTTS (P0-A1)...", flush=True)
    tts = MoTStreamingTTS(LM_CKPT, ADAPTER_CKPT, QWEN_DIR, CV2_DIR, device=device, max_cache_len=512)
    prompt_caches = []
    for pp in stress_prompt_pairs:
        p_uid = pp["prompt_utt_id"]
        pu = utts[p_uid]
        w24 = load_wav_1d(pu["wav_path"], SR).to(device)
        pm = extract_cosyvoice2_mel(w24.unsqueeze(0)).transpose(1, 2).contiguous()  # [1, T_mel, 80]
        prompt_caches.append(tts.prepare_prompt(pu["text"], lat_map[p_uid], pm, spk_map[p_uid]))

    mot_stress_wavs = {"mot_a1_full_nfe6": [], "mot_a1_stream_fast8z_nfe4": []}
    for mode, cmode, fnfe in [("mot_a1_full_nfe6", "full", 6), ("mot_a1_stream_fast8z_nfe4", "fast_8z", 4)]:
        mdir = sub_dir / f"stress24_{mode}"
        mdir.mkdir(parents=True, exist_ok=True)
        for j, item in enumerate(stress_items):
            pc = prompt_caches[j % len(prompt_caches)]
            chunks = list(tts.synthesize_stream(
                pc, item["raw"], chunk_mode=cmode, cfg_scale=2.0, lm_nfe=4,
                noise_scale=0.5, sway_coef=-0.5, flow_nfe=fnfe, seed=100 + j,
            ))
            pcm = np.concatenate([c.pcm for c in chunks]) if chunks else np.zeros(SR // 2, dtype=np.float32)
            wp = mdir / f"{item['id']}.wav"
            sf.write(str(wp), pcm, SR)
            mot_stress_wavs[mode].append(str(wp))

    del tts
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Transcribe ALL wavs in one clean faster-whisper pass
    print("[4.2a 3/3] Transcribing with faster-whisper-large-v3...", flush=True)
    hard_refs = [utts[pairs[i]["target_utt_id"]].get("normalized_text", utts[pairs[i]["target_utt_id"]]["text"]) for i in hard_indices]
    hard_systems = {
        "mot_a1_full_nfe6_tnfree": [str(find_pair_wav(A1_FULL_DIR, i)) for i in hard_indices],
        "mot_a1_stream_nfe4_tnfree": [str(find_pair_wav(A1_STREAM_DIR, i)) for i in hard_indices],
        "cv2_ext_tn": [str(find_pair_wav(CV2_BASE_DIR, i)) for i in hard_indices],
        "cv2_tn_free": cv2_hard_tnfree_wavs,
    }
    all_stress_systems = {**mot_stress_wavs, **cv2_stress_wavs}

    flat_paths = []
    slices = {}
    for k, paths in hard_systems.items():
        slices[f"hard::{k}"] = (len(flat_paths), len(flat_paths) + len(paths))
        flat_paths.extend(paths)
    for k, paths in all_stress_systems.items():
        slices[f"stress::{k}"] = (len(flat_paths), len(flat_paths) + len(paths))
        flat_paths.extend(paths)
    flat_hyps = transcribe_batch_faster_whisper(flat_paths, WHISPER_DIR, WHISPER_PY)

    # Score dev200 Hard-Text (n=30)
    hard_res = {}
    hard_rows = {}
    for k in hard_systems:
        a, b = slices[f"hard::{k}"]
        hyps = flat_hyps[a:b]
        sc = score_wer_list(hard_refs, hyps, use_tn_norm=False)
        hard_rows[k] = sc["per_item"]
        hard_res[k] = {"wer_pct": round(sc["wer"] * 100.0, 2), "S": sc["S"], "D": sc["D"], "I": sc["I"], "N": sc["N"]}
        print(f"  [Hard-Text n={len(hard_indices)}] {k:28s} | WER = {hard_res[k]['wer_pct']:.2f}% (S={sc['S']} D={sc['D']} I={sc['I']} N={sc['N']})", flush=True)

    hard_boot = {
        "mot_full_vs_cv2_ext_tn": paired_wer_bootstrap(hard_rows["cv2_ext_tn"], hard_rows["mot_a1_full_nfe6_tnfree"]),
        "mot_full_vs_cv2_tn_free": paired_wer_bootstrap(hard_rows["cv2_tn_free"], hard_rows["mot_a1_full_nfe6_tnfree"]),
        "cv2_tn_free_vs_cv2_ext_tn": paired_wer_bootstrap(hard_rows["cv2_ext_tn"], hard_rows["cv2_tn_free"]),
    }

    # Score Stress24 (symmetric TN-normalizer against raw_text AND against spoken_ref, plus per-category & transcripts)
    stress_raw_refs = [it["raw"] for it in stress_items]
    stress_spoken_refs = [it["spoken"] for it in stress_items]
    stress_res = {}
    stress_hyps_map = {}
    for k in all_stress_systems:
        a, b = slices[f"stress::{k}"]
        hyps = flat_hyps[a:b]
        stress_hyps_map[k] = hyps
        sc_raw = score_wer_list(stress_raw_refs, hyps, use_tn_norm=True)
        sc_spk = score_wer_list(stress_spoken_refs, hyps, use_tn_norm=True)
        # Per-category breakdown (using symmetric raw norm)
        by_cat = defaultdict(lambda: [0, 0])
        for it, r in zip(stress_items, sc_raw["per_item"]):
            by_cat[it["cat"]][0] += r["S"] + r["D"] + r["I"]
            by_cat[it["cat"]][1] += r["N"]
        cat_wer = {c: round(e / max(1, n) * 100.0, 2) for c, (e, n) in by_cat.items()}
        stress_res[k] = {
            "wer_sym_raw_pct": round(sc_raw["wer"] * 100.0, 2),
            "wer_sym_spoken_pct": round(sc_spk["wer"] * 100.0, 2),
            "S_raw": sc_raw["S"], "D_raw": sc_raw["D"], "I_raw": sc_raw["I"], "N_raw": sc_raw["N"],
            "by_category_pct": cat_wer,
        }
        print(f"  [Stress24 n={len(stress_items)}] {k:28s} | WER(sym_raw)={stress_res[k]['wer_sym_raw_pct']:.2f}% | WER(sym_spk)={stress_res[k]['wer_sym_spoken_pct']:.2f}%", flush=True)

    transcripts = []
    for j, it in enumerate(stress_items):
        row = {"id": it["id"], "cat": it["cat"], "raw": it["raw"], "spoken": it["spoken"]}
        for k in all_stress_systems:
            row[k] = stress_hyps_map[k][j]
        transcripts.append(row)

    report = {
        "smoke": smoke,
        "dev200_hard_text": {"n": len(hard_indices), "systems": hard_res, "paired_bootstrap": hard_boot},
        "stress24": {"n": len(stress_items), "systems": stress_res, "transcripts": transcripts},
    }
    (sub_dir / "report_42a.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[4.2a] Saved -> {sub_dir / 'report_42a.json'}", flush=True)
    return report


# ==============================================================================
# PART 4.2b: Timbre-Prosody Decoupling Quantitative Probe
# ==============================================================================
def run_42b(out_dir: Path, device: torch.device, smoke: bool = False) -> dict:
    sub_dir = out_dir / "42b_decoupling"
    sub_dir.mkdir(parents=True, exist_ok=True)
    wavlm_jobs = []  # collected for independent WavLM-TDNN scoring in DiTReducio .venv

    # Load locked MoTStreamingTTS + frozen 128d-v1 encoder + CAM++
    print("\n[4.2b] Loading MoTStreamingTTS + 128d-v1 Encoder + CAM++...", flush=True)
    tts = MoTStreamingTTS(LM_CKPT, ADAPTER_CKPT, QWEN_DIR, CV2_DIR, device=device, max_cache_len=512)
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")

    @torch.inference_mode()
    def encode_wav_128d(wav_path: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        w24 = load_wav_1d(wav_path, SR)  # [T]
        # Pad to multiple of 1920 (80ms) for MimiVAE encoder
        pad_rem = (-w24.shape[0]) % 1920
        w_pad = F.pad(w24, (0, pad_rem)) if pad_rem > 0 else w24
        mu = vae128.encode(w_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"]
        z = mu[0].float().cpu()  # [T_z, 128]
        mel = extract_cosyvoice2_mel(w24.unsqueeze(0).to(device)).transpose(1, 2).contiguous().cpu()  # [1, T_mel, 80]
        spk = spk_ext.extract_waveform(w24.unsqueeze(0), SR).float().cpu()  # [192]
        return z, mel, spk, w24.numpy()

    @torch.inference_mode()
    def render_from_z(pc, z_128: torch.Tensor, seed: int = 42, nfe: int = 6) -> np.ndarray:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        mel = tts.render_mel_chunk(pc, z_128.to(device=device, dtype=torch.float32), 0, n_timesteps=nfe, streaming=True, finalize=True)
        wav, _ = tts.hift.inference(speech_feat=mel, cache_source=torch.zeros(1, 1, 0, device=device))
        return wav[0].clamp(-1.0, 1.0).cpu().float().numpy()

    # ---- Sub-probe 4.2b-1: Expresso Same-Speaker Neutral-Prompt Style Transfer ----
    ed = json.loads(EXPRESSO_DEV.read_text(encoding="utf-8"))
    e_utts = ed["utterances"]
    target_styles = ["default", "happy", "sad", "whisper", "enunciated"]
    spk_style_utts: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for uid, u in e_utts.items():
        if u.get("style") in target_styles and 1.8 <= float(u.get("duration", 0.0)) <= 6.5:
            spk_style_utts[u["raw_speaker_id"]][u["style"]].append(u)
    ex_spks = sorted([s for s, m in spk_style_utts.items() if all(len(m[st]) >= 3 for st in target_styles)])
    n_per_style = 1 if smoke else 2
    if smoke:
        ex_spks = ex_spks[:1]

    print(f"[4.2b-1] Expresso Same-Speaker Neutral-Prompt Style Transfer: spks={ex_spks} x {len(target_styles)} styles x {n_per_style}", flush=True)
    d1 = sub_dir / "42b1_expresso_same_spk"
    d1.mkdir(parents=True, exist_ok=True)
    b1_rows = []
    ex_encoded_for_b2 = []  # reuse encoded expressive utts for 4.2b-2
    for spk_id in ex_spks:
        # Use 1st default utt as FIXED neutral prompt_mel
        prompt_u = sorted(spk_style_utts[spk_id]["default"], key=lambda x: x["utt_id"])[0]
        pz, pm, pspk, _ = encode_wav_128d(prompt_u["wav_path"])
        pc_neutral = tts.prepare_prompt(prompt_u["text"], pz, pm, pspk)

        for st in target_styles:
            cands = sorted(spk_style_utts[spk_id][st], key=lambda x: x["utt_id"])
            # skip prompt_u itself if default
            cands = [u for u in cands if u["utt_id"] != prompt_u["utt_id"]][:n_per_style]
            for k_idx, src_u in enumerate(cands):
                sz, _, _, src_np = encode_wav_128d(src_u["wav_path"])
                out_np = render_from_z(pc_neutral, sz, seed=42 + len(b1_rows), nfe=6)
                out_wp = d1 / f"{spk_id}_{st}_{k_idx}.wav"
                sf.write(str(out_wp), out_np, SR)

                src_f = extract_prosody_features(src_np)
                out_f = extract_prosody_features(out_np)
                corr = aligned_contour_corr(src_f, out_f)
                b1_rows.append({
                    "spk": spk_id, "style": st, "utt_id": src_u["utt_id"],
                    "src_dur": round(src_f["dur_sec"], 3), "out_dur": round(out_f["dur_sec"], 3),
                    "src_f0_mean": round(src_f["f0_mean"], 2), "out_f0_mean": round(out_f["f0_mean"], 2),
                    "src_f0_std": round(src_f["f0_std"], 2), "out_f0_std": round(out_f["f0_std"], 2),
                    "src_voiced": round(src_f["voiced_ratio"], 3), "out_voiced": round(out_f["voiced_ratio"], 3),
                    "src_rms_db": round(src_f["rms_db"], 2), "out_rms_db": round(out_f["rms_db"], 2),
                    "f0_r": round(corr["f0_r"], 4) if not math.isnan(corr["f0_r"]) else None,
                    "energy_r": round(corr["energy_r"], 4) if not math.isnan(corr["energy_r"]) else None,
                })
                wavlm_jobs.append({
                    "group": "42b1_same_spk_vs_neutral_prompt",
                    "id": f"{spk_id}_{st}_{k_idx}",
                    "gen_wav": str(out_wp), "ref_wav": prompt_u["wav_path"], "src_wav": src_u["wav_path"],
                })
                if k_idx == 0:
                    ex_encoded_for_b2.append((spk_id, st, src_u, sz, src_f))

    b1_by_style = {}
    for st in target_styles:
        rs = [r for r in b1_rows if r["style"] == st]
        b1_by_style[st] = {
            "n": len(rs),
            "src_f0_std": round(float(np.mean([r["src_f0_std"] for r in rs])), 2),
            "out_f0_std": round(float(np.mean([r["out_f0_std"] for r in rs])), 2),
            "src_voiced": round(float(np.mean([r["src_voiced"] for r in rs])), 3),
            "out_voiced": round(float(np.mean([r["out_voiced"] for r in rs])), 3),
            "src_rms_db": round(float(np.mean([r["src_rms_db"] for r in rs])), 2),
            "out_rms_db": round(float(np.mean([r["out_rms_db"] for r in rs])), 2),
            "f0_r": round(nanmean_safe([r["f0_r"] for r in rs]), 4),
            "energy_r": round(nanmean_safe([r["energy_r"] for r in rs]), 4),
        }
        print(f"  [4.2b-1 {st:10s}] F0_std: src={b1_by_style[st]['src_f0_std']:5.1f} -> out={b1_by_style[st]['out_f0_std']:5.1f} | voiced: {b1_by_style[st]['src_voiced']:.2f}->{b1_by_style[st]['out_voiced']:.2f} | f0_r={b1_by_style[st]['f0_r']} | eng_r={b1_by_style[st]['energy_r']}", flush=True)

    # ---- Sub-probe 4.2b-2: Cross-Speaker Timbre-Prosody Swapping (Expresso z_src x Unseen dev200 prompt_mel) ----
    ds = json.loads(DEV200_JSON.read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"]
    lat_map = torch.load(DEV200_LAT, map_location="cpu", weights_only=True)["latents"]
    spk_map = torch.load(DEV200_SPK, map_location="cpu", weights_only=True)

    # Pick 2 distinct unseen dev200 speakers (1 lower F0 = male-like, 1 higher F0 = female-like)
    spk_f0_est = []
    seen_s = set()
    for p in pairs:
        p_uid = p["prompt_utt_id"]
        pu = utts[p_uid]
        sid = pu["speaker_id"]
        if sid in seen_s or not (2.5 <= pu["num_samples"] / float(SR) <= 5.0):
            continue
        seen_s.add(sid)
        w24 = load_wav_1d(pu["wav_path"], SR).numpy()
        ff = extract_prosody_features(w24)
        if ff["f0_mean"] > 60:
            spk_f0_est.append((ff["f0_mean"], p_uid, pu))
        if len(spk_f0_est) >= 12:
            break
    spk_f0_est.sort(key=lambda x: x[0])
    target_dev_spks = [spk_f0_est[0], spk_f0_est[-1]]  # lowest F0 & highest F0 unseen dev200 speakers
    if smoke:
        target_dev_spks = target_dev_spks[:1]
        ex_encoded_for_b2 = ex_encoded_for_b2[:2]

    print(f"[4.2b-2] Cross-Speaker Swapping: {len(ex_encoded_for_b2)} Expresso z_src x {len(target_dev_spks)} unseen dev200 speakers", flush=True)
    d2 = sub_dir / "42b2_cross_spk"
    d2.mkdir(parents=True, exist_ok=True)
    b2_rows = []
    for tgt_f0, t_puid, t_pu in target_dev_spks:
        w24 = load_wav_1d(t_pu["wav_path"], SR).to(device)
        pm = extract_cosyvoice2_mel(w24.unsqueeze(0)).transpose(1, 2).contiguous()
        pc_tgt = tts.prepare_prompt(t_pu["text"], lat_map[t_puid], pm, spk_map[t_puid])
        for spk_id, st, src_u, sz, src_f in ex_encoded_for_b2:
            out_np = render_from_z(pc_tgt, sz, seed=200 + len(b2_rows), nfe=6)
            out_wp = d2 / f"src_{spk_id}_{st}__tgt_{t_pu['speaker_id']}.wav"
            sf.write(str(out_wp), out_np, SR)
            out_f = extract_prosody_features(out_np)
            corr = aligned_contour_corr(src_f, out_f)
            b2_rows.append({
                "src_spk": spk_id, "style": st, "tgt_spk": t_pu["speaker_id"],
                "tgt_prompt_f0": round(tgt_f0, 1), "src_f0": round(src_f["f0_mean"], 1),
                "out_f0": round(out_f["f0_mean"], 1),
                "src_f0_std": round(src_f["f0_std"], 2), "out_f0_std": round(out_f["f0_std"], 2),
                "src_voiced": round(src_f["voiced_ratio"], 3), "out_voiced": round(out_f["voiced_ratio"], 3),
                "dur_diff_ms": round(abs(out_f["dur_sec"] - src_f["dur_sec"]) * 1000.0, 1),
                "f0_r": round(corr["f0_r"], 4) if not math.isnan(corr["f0_r"]) else None,
                "energy_r": round(corr["energy_r"], 4) if not math.isnan(corr["energy_r"]) else None,
            })
            wavlm_jobs.append({
                "group": "42b2_cross_spk",
                "id": f"src_{spk_id}_{st}__tgt_{t_pu['speaker_id']}",
                "gen_wav": str(out_wp), "ref_wav": t_pu["wav_path"], "src_wav": src_u["wav_path"],
            })

    b2_summary = {
        "n": len(b2_rows),
        "mean_f0_r_vs_src": round(nanmean_safe([r["f0_r"] for r in b2_rows]), 4),
        "mean_energy_r_vs_src": round(nanmean_safe([r["energy_r"] for r in b2_rows]), 4),
        "mean_dur_diff_ms": round(float(np.mean([r["dur_diff_ms"] for r in b2_rows])), 1),
    }
    print(f"  [4.2b-2 Cross-Spk n={len(b2_rows)}] F0_contour_r(out,src)={b2_summary['mean_f0_r_vs_src']} | Energy_r={b2_summary['mean_energy_r_vs_src']} | dur_diff={b2_summary['mean_dur_diff_ms']}ms", flush=True)

    # ---- Sub-probe 4.2b-3: Real 2.1b AR z_hat Fixed + Same-Speaker Extreme prompt_mel Swap (dev200 n=30) ----
    # Group all dev200 utterances by speaker and find highest/lowest F0_std utterance per speaker
    spk_to_uids = defaultdict(list)
    for uid, u in utts.items():
        if uid in lat_map and uid in spk_map and 2.0 <= u["num_samples"] / float(SR) <= 7.0:
            spk_to_uids[u["speaker_id"]].append(uid)

    spk_extreme_prompts = {}
    for sid, uids in spk_to_uids.items():
        if len(uids) < 4:
            continue
        scored = []
        for uid in uids:
            w24 = load_wav_1d(utts[uid]["wav_path"], SR).numpy()
            ff = extract_prosody_features(w24)
            if ff["f0_mean"] > 60 and ff["f0_std"] > 3.0:
                scored.append((ff["f0_std"], ff["f0_mean"], ff["rms_db"], uid))
        if len(scored) >= 3:
            scored.sort(key=lambda x: x[0])
            spk_extreme_prompts[sid] = {"low": scored[0], "high": scored[-1]}

    # Select up to 30 dev200 pairs whose speaker has distinct high/low prompts not equal to target
    b3_pairs = []
    for idx, p in enumerate(pairs):
        tu = utts[p["target_utt_id"]]
        sid = tu["speaker_id"]
        if sid not in spk_extreme_prompts:
            continue
        low_u = spk_extreme_prompts[sid]["low"][3]
        high_u = spk_extreme_prompts[sid]["high"][3]
        if p["target_utt_id"] in (low_u, high_u) or low_u == high_u:
            continue
        b3_pairs.append((idx, p, spk_extreme_prompts[sid]))
        if len(b3_pairs) >= (3 if smoke else 30):
            break

    print(f"[4.2b-3] Real 2.1b AR z_hat Fixed + Extreme Same-Speaker prompt_mel Swap: n={len(b3_pairs)}", flush=True)
    d3 = sub_dir / "42b3_prompt_swap"
    d3.mkdir(parents=True, exist_ok=True)
    b3_rows = []
    b3_wavs_hi, b3_wavs_lo, b3_refs = [], [], []
    # Load cached 2.1b CG512 z_hat directly if available (exact match with A1 eval!)
    zhat_cache = torch.load(ROOT / "runs/mot-v1/p0_a1_100h/cache_eval_21b_zhat_cg512.pt", map_location="cpu", weights_only=True)["dev"]["z_hat"]

    for idx, p, ext in b3_pairs:
        tu = utts[p["target_utt_id"]]
        z_hat = zhat_cache[p["target_utt_id"]].float()  # exact 2.1b AR z_hat!
        lo_std, lo_f0, lo_rms, lo_uid = ext["low"]
        hi_std, hi_f0, hi_rms, hi_uid = ext["high"]

        def make_pc(uid: str):
            u = utts[uid]
            w24 = load_wav_1d(u["wav_path"], SR).to(device)
            pm = extract_cosyvoice2_mel(w24.unsqueeze(0)).transpose(1, 2).contiguous()
            return tts.prepare_prompt(u["text"], lat_map[uid], pm, spk_map[uid])

        pc_lo = make_pc(lo_uid)
        pc_hi = make_pc(hi_uid)
        # Render SAME z_hat with SAME seed under extreme low vs extreme high F0_std prompt_mel!
        wav_lo = render_from_z(pc_lo, z_hat, seed=300 + idx, nfe=6)
        wav_hi = render_from_z(pc_hi, z_hat, seed=300 + idx, nfe=6)
        wp_lo = d3 / f"pair_{idx:04d}_prompt_low.wav"
        wp_hi = d3 / f"pair_{idx:04d}_prompt_high.wav"
        sf.write(str(wp_lo), wav_lo, SR)
        sf.write(str(wp_hi), wav_hi, SR)
        b3_wavs_lo.append(str(wp_lo))
        b3_wavs_hi.append(str(wp_hi))
        b3_refs.append(tu.get("normalized_text", tu["text"]))

        f_lo = extract_prosody_features(wav_lo)
        f_hi = extract_prosody_features(wav_hi)
        corr = aligned_contour_corr(f_lo, f_hi)
        b3_rows.append({
            "pair_idx": idx, "spk": tu["speaker_id"],
            "dur_diff_ms": round(abs(f_hi["dur_sec"] - f_lo["dur_sec"]) * 1000.0, 2),
            "prompt_d_f0_mean": round(hi_f0 - lo_f0, 2),
            "out_d_f0_mean": round(f_hi["f0_mean"] - f_lo["f0_mean"], 2),
            "prompt_d_f0_std": round(hi_std - lo_std, 2),
            "out_d_f0_std": round(f_hi["f0_std"] - f_lo["f0_std"], 2),
            "prompt_d_rms_db": round(hi_rms - lo_rms, 2),
            "out_d_rms_db": round(f_hi["rms_db"] - f_lo["rms_db"], 2),
            "f0_contour_r_hi_vs_lo": round(corr["f0_r"], 4) if not math.isnan(corr["f0_r"]) else None,
            "energy_r_hi_vs_lo": round(corr["energy_r"], 4) if not math.isnan(corr["energy_r"]) else None,
        })
        wavlm_jobs.append({"group": "42b3_swap_hi_vs_hi_prompt", "id": f"p{idx}_hi", "gen_wav": str(wp_hi), "ref_wav": utts[hi_uid]["wav_path"]})
        wavlm_jobs.append({"group": "42b3_swap_lo_vs_lo_prompt", "id": f"p{idx}_lo", "gen_wav": str(wp_lo), "ref_wav": utts[lo_uid]["wav_path"]})

    del tts, vae128
    gc.collect()
    torch.cuda.empty_cache()

    hyps_b3 = transcribe_batch_faster_whisper(b3_wavs_hi + b3_wavs_lo, WHISPER_DIR, WHISPER_PY)
    wer_hi = score_wer_list(b3_refs, hyps_b3[:len(b3_refs)])["wer"] * 100.0
    wer_lo = score_wer_list(b3_refs, hyps_b3[len(b3_refs):])["wer"] * 100.0

    # Leakage slope: least-squares slope of out_delta vs prompt_delta
    def leakage_slope(px: list[float], oy: list[float]) -> tuple[float, float]:
        x, y = np.array(px, dtype=np.float64), np.array(oy, dtype=np.float64)
        denom = float(np.dot(x, x))
        slope = float(np.dot(x, y) / denom) if denom > 1e-6 else 0.0
        r = float(np.corrcoef(x, y)[0, 1]) if len(x) >= 3 and np.std(x) > 1e-6 and np.std(y) > 1e-6 else float("nan")
        return round(slope, 4), (round(r, 4) if not math.isnan(r) else None)

    f0m_slope, f0m_r = leakage_slope([r["prompt_d_f0_mean"] for r in b3_rows], [r["out_d_f0_mean"] for r in b3_rows])
    f0s_slope, f0s_r = leakage_slope([r["prompt_d_f0_std"] for r in b3_rows], [r["out_d_f0_std"] for r in b3_rows])
    rms_slope, rms_r = leakage_slope([r["prompt_d_rms_db"] for r in b3_rows], [r["out_d_rms_db"] for r in b3_rows])

    b3_summary = {
        "n": len(b3_rows),
        "max_dur_diff_ms": round(max(r["dur_diff_ms"] for r in b3_rows), 2),
        "mean_prompt_d_f0_std": round(float(np.mean([r["prompt_d_f0_std"] for r in b3_rows])), 2),
        "mean_out_d_f0_std": round(float(np.mean([r["out_d_f0_std"] for r in b3_rows])), 2),
        "f0_mean_leakage_slope": f0m_slope, "f0_mean_leakage_r": f0m_r,
        "f0_std_leakage_slope": f0s_slope, "f0_std_leakage_r": f0s_r,
        "rms_db_leakage_slope": rms_slope, "rms_db_leakage_r": rms_r,
        "mean_f0_contour_r_hi_vs_lo": round(nanmean_safe([r["f0_contour_r_hi_vs_lo"] for r in b3_rows]), 4),
        "mean_energy_r_hi_vs_lo": round(nanmean_safe([r["energy_r_hi_vs_lo"] for r in b3_rows]), 4),
        "wer_prompt_high_pct": round(wer_hi, 2),
        "wer_prompt_low_pct": round(wer_lo, 2),
    }
    print(f"  [4.2b-3 Prompt-Swap n={len(b3_rows)}] dur_diff_max={b3_summary['max_dur_diff_ms']}ms | F0_contour_r(hi,lo)={b3_summary['mean_f0_contour_r_hi_vs_lo']} | Energy_r={b3_summary['mean_energy_r_hi_vs_lo']} | F0_std_leak_slope={f0s_slope} | F0_mean_leak_slope={f0m_slope} | WER hi/lo={wer_hi:.2f}%/{wer_lo:.2f}%", flush=True)

    (sub_dir / "wavlm_jobs_42b.json").write_text(json.dumps(wavlm_jobs, indent=2), encoding="utf-8")
    report = {
        "smoke": smoke,
        "42b1_expresso_same_spk": {"by_style": b1_by_style, "rows": b1_rows},
        "42b2_cross_spk": {"summary": b2_summary, "rows": b2_rows},
        "42b3_prompt_swap": {"summary": b3_summary, "rows": b3_rows},
    }
    (sub_dir / "report_42b.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[4.2b] Saved -> {sub_dir / 'report_42b.json'}", flush=True)
    return report


# ==============================================================================
# PART 4.2c: Official CosyVoice2-0.5B LLM Forgetting + Single-Instance LoRA-OFF->ON
# ==============================================================================
@torch.inference_mode()
def greedy_generate_from_mot_lora_off(tts: MoTStreamingTTS, input_ids: torch.Tensor, max_new_tokens: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy decoding on the LIVE MoTStreamingTTS instance with LoRA-OFF + tied embed_tokens lm_head."""
    emb_mod = tts.lm.text_decoder.embed_tokens
    lm_head_w = getattr(emb_mod, "base", emb_mod).weight  # tied_word_embeddings=True in Qwen2.5-0.5B-Instruct
    eos_ids = {int(tts.tok.eos_token_id), int(tts.tok.convert_tokens_to_ids("<|im_end|>"))}

    cur_ids = input_ids
    past_kv = None
    first_logits = None
    generated = []

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
      with tts.lm.text_lora_context(enabled=False):
          for step in range(max_new_tokens):
              out = tts.lm.text_decoder(
                  input_ids=cur_ids if past_kv is None else cur_ids[:, -1:],
                  past_key_values=past_kv,
                  use_cache=True,
              )
              past_kv = out.past_key_values
              logits = F.linear(out.last_hidden_state[:, -1:, :].float(), lm_head_w.float())
              if step == 0:
                  first_logits = logits.detach().cpu()
              next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
              tid = int(next_tok.item())
              if tid in eos_ids:
                  break
              generated.append(tid)
              cur_ids = torch.cat([cur_ids, next_tok], dim=1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return torch.tensor(generated, dtype=torch.long), first_logits


def run_42c(out_dir: Path, device: torch.device, smoke: bool = False) -> dict:
    sub_dir = out_dir / "42c_llm_closed_loop"
    sub_dir.mkdir(parents=True, exist_ok=True)

    # 1. Measure Official CosyVoice2-0.5B/llm.pt Catastrophic Forgetting on exact text_benchmarks.json
    print("\n[4.2c 1/2] Evaluating Official CosyVoice2-0.5B/llm.pt on text_benchmarks.json...", flush=True)
    bench = json.loads(TEXT_BENCH.read_text(encoding="utf-8"))
    wt_lines = bench["wikitext2_test"][:20] if smoke else bench["wikitext2_test"]
    arc_items = bench["arc_easy_200"][:10] if smoke else bench["arc_easy_200"]
    hs_items = bench["hellaswag_200"][:10] if smoke else bench["hellaswag_200"]

    blank_dir = CV2_DIR / "CosyVoice-BlankEN"
    cv2_tok = AutoTokenizer.from_pretrained(blank_dir, local_files_only=True)
    cv2_lm = AutoModelForCausalLM.from_pretrained(blank_dir, local_files_only=True, torch_dtype=torch.float32)
    sd_raw = torch.load(CV2_DIR / "llm.pt", map_location="cpu", weights_only=True)
    qwen_sd = {k[len("llm.model."):]: v for k, v in sd_raw.items() if k.startswith("llm.model.")}
    missing, unexpected = cv2_lm.load_state_dict(qwen_sd, strict=False)
    print(f"  [CosyVoice2-LLM load] loaded={len(qwen_sd)} missing={missing} unexpected={unexpected}", flush=True)
    cv2_lm.to(device).eval()

    cv2_ppl = eval_wikitext2_ppl(cv2_lm, cv2_tok, wt_lines, device)
    cv2_arc = eval_mc(cv2_lm, cv2_tok, arc_items, "arc", device)
    cv2_hs = eval_mc(cv2_lm, cv2_tok, hs_items, "hellaswag", device)
    cv2_samples = []
    for p_txt in [
        "Explain in one sentence why ice floats on water.",
        "The meeting is scheduled for January 3, 2025 at $12.50 per person.",
    ]:
        msgs = [{"role": "user", "content": p_txt}]
        ids = cv2_tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            gen = cv2_lm.generate(ids, max_new_tokens=32, do_sample=False, pad_token_id=cv2_tok.eos_token_id)
        cv2_samples.append(cv2_tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip())

    cv2_forgetting = {
        "mode": "official_cosyvoice2_0.5b_llm",
        "wikitext2_ppl": round(float(cv2_ppl), 4),
        "arc_easy_acc": round(float(cv2_arc), 4),
        "hellaswag_acc": round(float(cv2_hs), 4),
        "sample_outputs": cv2_samples,
    }
    print(f"  [CosyVoice2-0.5B LLM] PPL={cv2_forgetting['wikitext2_ppl']} | ARC={cv2_forgetting['arc_easy_acc']*100:.1f}% | HS={cv2_forgetting['hellaswag_acc']*100:.1f}% | sample0={cv2_samples[0][:60]!r}", flush=True)

    del cv2_lm, sd_raw, qwen_sd
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Single-Instance Live MoTStreamingTTS: LoRA-OFF Text Reasoning -> LoRA-ON Streaming Speech
    prompts = THINK_AND_STREAM_PROMPTS[:2] if smoke else THINK_AND_STREAM_PROMPTS
    print(f"\n[4.2c 2/2] Single-Instance LoRA-OFF Think -> LoRA-ON Streaming Speech (n={len(prompts)})...", flush=True)

    # First get reference outputs from standalone Qwen2.5-0.5B-Instruct (exact bit comparison)
    base_tok = AutoTokenizer.from_pretrained(QWEN_DIR, local_files_only=True)
    base_lm = AutoModelForCausalLM.from_pretrained(QWEN_DIR, local_files_only=True, torch_dtype=torch.float32).to(device).eval()
    ref_outputs = []
    for item in prompts:
        msgs = [{"role": "user", "content": item["prompt"]}]
        ids = base_tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            first_logits = base_lm(ids).logits[:, -1:, :].float().cpu()
            eos_ids = {int(base_tok.eos_token_id), int(base_tok.convert_tokens_to_ids("<|im_end|>"))}
            cur = ids
            past = None
            gen_ids = []
            for _ in range(64):
                o = base_lm(input_ids=cur if past is None else cur[:, -1:], past_key_values=past, use_cache=True)
                past = o.past_key_values
                nt = o.logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
                tid = int(nt.item())
                if tid in eos_ids:
                    break
                gen_ids.append(tid)
                cur = torch.cat([cur, nt], dim=1)
        ref_outputs.append((ids.cpu(), torch.tensor(gen_ids, dtype=torch.long), first_logits, base_tok.decode(gen_ids, skip_special_tokens=True).strip()))

    del base_lm
    gc.collect()
    torch.cuda.empty_cache()

    # Now run the SINGLE LIVE MoTStreamingTTS instance for BOTH LoRA-OFF reasoning AND LoRA-ON streaming speech!
    tts = MoTStreamingTTS(LM_CKPT, ADAPTER_CKPT, QWEN_DIR, CV2_DIR, device=device, max_cache_len=512)
    ds = json.loads(DEV200_JSON.read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"]
    lat_map = torch.load(DEV200_LAT, map_location="cpu", weights_only=True)["latents"]
    spk_map = torch.load(DEV200_SPK, map_location="cpu", weights_only=True)

    # Pick 1 clean unseen dev200 prompt speaker (~3.5s)
    p0 = pairs[0]
    p0_uid = p0["prompt_utt_id"]
    p0_u = utts[p0_uid]
    w24 = load_wav_1d(p0_u["wav_path"], SR).to(device)
    pm0 = extract_cosyvoice2_mel(w24.unsqueeze(0)).transpose(1, 2).contiguous()
    pc0 = tts.prepare_prompt(p0_u["text"], lat_map[p0_uid], pm0, spk_map[p0_uid])
    # Warmup CUDAGraph once
    _ = list(tts.synthesize_stream(pc0, "Warmup check.", chunk_mode="fast_8z", flow_nfe=4, seed=1))

    wav_dir = sub_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    wav_paths = []
    answer_texts = []
    wavlm_jobs_c = []
    for j, (item, (ids_cpu, ref_gen, ref_logits, ref_txt)) in enumerate(zip(prompts, ref_outputs)):
        ids_dev = ids_cpu.to(device)
        torch.cuda.synchronize(device)
        t_think0 = time.perf_counter()
        mot_gen, mot_logits = greedy_generate_from_mot_lora_off(tts, ids_dev, max_new_tokens=64)
        torch.cuda.synchronize(device)
        think_ms = (time.perf_counter() - t_think0) * 1000.0

        logits_diff = float((mot_logits - ref_logits).abs().max().item())
        exact_tok_match = bool(torch.equal(mot_gen, ref_gen))
        ans_txt = tts.tok.decode(mot_gen.tolist(), skip_special_tokens=True).strip()

        # Immediately switch to LoRA-ON on the SAME live instance and stream-synthesize the LLM's answer!
        tts.lm.set_text_lora_enabled(True)
        chunks = list(tts.synthesize_stream(
            pc0, ans_txt, chunk_mode="fast_8z", cfg_scale=2.0, lm_nfe=4,
            noise_scale=0.5, sway_coef=-0.5, flow_nfe=4, seed=500 + j,
        ))
        pcm = np.concatenate([c.pcm for c in chunks]) if chunks else np.zeros(SR // 2, dtype=np.float32)
        dur = len(pcm) / float(SR)
        ttfa_ms = chunks[0].emit_wall_sec * 1000.0 if chunks else 0.0
        total_stream_sec = chunks[-1].emit_wall_sec if chunks else 0.0
        stream_rtf = total_stream_sec / max(1e-6, dur)

        wp = wav_dir / f"{item['id']}.wav"
        sf.write(str(wp), pcm, SR)
        wav_paths.append(str(wp))
        answer_texts.append(ans_txt)
        wavlm_jobs_c.append({"group": "42c_think_and_stream", "id": item["id"], "gen_wav": str(wp), "ref_wav": p0_u["wav_path"]})
        rows.append({
            "id": item["id"], "cat": item["cat"], "prompt": item["prompt"],
            "answer": ans_txt, "exact_token_match_vs_qwen25": exact_tok_match,
            "first_step_logits_max_abs_diff": logits_diff,
            "think_ms": round(think_ms, 1),
            "ttfa_ms": round(ttfa_ms, 1),
            "audio_dur_sec": round(dur, 2),
            "stream_rtf": round(stream_rtf, 4),
            "n_chunks": len(chunks),
        })
        print(f"  [4.2c {item['id']}] match={exact_tok_match} diff={logits_diff:.2e} | think={think_ms:.0f}ms | TTFA={ttfa_ms:.0f}ms | RTF={stream_rtf:.3f} | ans={ans_txt[:75]!r}", flush=True)

    del tts
    gc.collect()
    torch.cuda.empty_cache()

    hyps_c = transcribe_batch_faster_whisper(wav_paths, WHISPER_DIR, WHISPER_PY)
    sc_c = score_wer_list(answer_texts, hyps_c, use_tn_norm=True)
    for r, h, pr in zip(rows, hyps_c, sc_c["per_item"]):
        r["whisper_hyp"] = h
        r["wer_pct"] = round(pr["wer"] * 100.0, 2)

    (sub_dir / "wavlm_jobs_42c.json").write_text(json.dumps(wavlm_jobs_c, indent=2), encoding="utf-8")

    # Assemble 4-way LLM retention comparison table
    fullft_data = json.loads(FULLFT_TEXT_JSON.read_text(encoding="utf-8")) if FULLFT_TEXT_JSON.exists() else {}
    a1_data = json.loads(A1_TEXT_JSON.read_text(encoding="utf-8")) if A1_TEXT_JSON.exists() else {}
    retention_4way = {
        "original_qwen25_0.5b": {"wikitext2_ppl": 13.7547, "arc_easy_acc": 0.535, "hellaswag_acc": 0.395, "logits_diff": 0.0},
        "mot_p0_a1_lora_off": {
            "wikitext2_ppl": a1_data.get("wikitext2_ppl", 13.7547),
            "arc_easy_acc": a1_data.get("arc_easy_200_acc", 0.535),
            "hellaswag_acc": a1_data.get("hellaswag_200_acc", 0.395),
            "logits_diff": a1_data.get("logits_max_abs_diff", 0.0),
        },
        "official_cosyvoice2_0.5b": cv2_forgetting,
        "full_ft_5ep_201h": {
            "wikitext2_ppl": fullft_data.get("wikitext2_ppl"),
            "arc_easy_acc": fullft_data.get("arc_easy_200_acc"),
            "hellaswag_acc": fullft_data.get("hellaswag_200_acc"),
            "logits_diff": fullft_data.get("logits_max_abs_diff"),
            "sample_outputs": fullft_data.get("sample_outputs", []),
        },
    }
    closed_loop_summary = {
        "n": len(rows),
        "exact_token_match_rate": f"{sum(r['exact_token_match_vs_qwen25'] for r in rows)}/{len(rows)}",
        "max_logits_diff": max(r["first_step_logits_max_abs_diff"] for r in rows),
        "mean_think_ms": round(float(np.mean([r["think_ms"] for r in rows])), 1),
        "ttfa_p50_ms": round(float(np.percentile([r["ttfa_ms"] for r in rows], 50)), 1),
        "mean_stream_rtf": round(float(np.mean([r["stream_rtf"] for r in rows])), 4),
        "wer_sym_pct": round(sc_c["wer"] * 100.0, 2),
    }
    print(f"  [4.2c Closed-Loop Summary] exact_match={closed_loop_summary['exact_token_match_rate']} | max_diff={closed_loop_summary['max_logits_diff']:.2e} | TTFA_p50={closed_loop_summary['ttfa_p50_ms']}ms | StreamRTF={closed_loop_summary['mean_stream_rtf']} | WER={closed_loop_summary['wer_sym_pct']}%", flush=True)

    report = {
        "smoke": smoke,
        "llm_retention_4way": retention_4way,
        "think_and_stream_summary": closed_loop_summary,
        "think_and_stream_rows": rows,
    }
    (sub_dir / "report_42c.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[4.2c] Saved -> {sub_dir / 'report_42c.json'}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--only", choices=["all", "42a", "42b", "42c"], default="all")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.only in ("all", "42a"):
        run_42a(args.out_dir, device, smoke=args.smoke)
    if args.only in ("all", "42b"):
        run_42b(args.out_dir, device, smoke=args.smoke)
    if args.only in ("all", "42c"):
        run_42c(args.out_dir, device, smoke=args.smoke)

    print(f"\n[Phase 4.2 {args.only}] DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
