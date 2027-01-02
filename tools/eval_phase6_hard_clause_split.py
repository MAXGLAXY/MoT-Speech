"""Phase 6 #5: Long-Text Clause-Split + Safe Trim Stitching on seed-tts-eval test_zh-hard (n=400) + dev_zh200 sanity.

Compares Single-Pass (max_frames=400, nfe=4, cfg=2.0, ns=0.5) vs Clause-Split (per-clause max_frames=250,
safe trim -55 dB (80/100ms + 10ms fade), 50ms inter-clause gap) on locked a1_bilingual_200h + lm_bilingual_p2_494h_30k.
Writes wavlm_jobs_stageB1.json for blind WavLM-TDNN SIM-o & 5,000-resample Paired Bootstrap.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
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

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS, SR
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.eval_goal5_think_and_speak_ab import (
    _edge_sil_ms,
    _first_active_offset_ms,
    _safe_trim_and_fade,
    _seam_jump_db,
)
from tools.eval_paired_bootstrap_wavlm import paired_boot
from tools.eval_phase6_a1_494h_gate import utt_errs_pct
from tools.eval_step54_bilingual_e2e import pct_stats, transcribe_paraformer_zh
from tools.run_phase4_2_llm_probes import CV2_DIR, MIMI_DIR, ROOT, VAE128_CKPT
from tools.run_zh_q1q2_gate import compute_cer, load_wav_1d

MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
ZH_DIR = ROOT / "runs/mot-v2-bilingual/data_phase1"
SEED_ZH_DIR = Path("/home/guozhengwei/datasets/seed-tts-eval/zh")
_PUNCT_STRIP = " \t\n\r\"'“”‘’()（）[]【】《》，,。！？!?;；：:、·—"


def split_zh_clauses(text: str, *, trigger_len: int = 24, min_chars: int = 12, target_max: int = 34) -> list[str]:
    """Split long Chinese text into natural punctuation-aligned clauses inside training length range."""
    s = re.sub(r"\s+", " ", text.strip())
    if len(s) <= trigger_len:
        return [s] if s.strip(_PUNCT_STRIP) else []

    raw_parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;，,、])", s) if p.strip()]
    merged: list[str] = []
    buf = ""
    for part in raw_parts:
        if not buf:
            buf = part
            continue
        strong_prev = buf[-1] in "。！？!?"
        if len(buf) < min_chars or (not strong_prev and len(buf) + len(part) <= target_max):
            buf += part
        else:
            merged.append(buf)
            buf = part
    if buf:
        if merged and len(buf.strip(_PUNCT_STRIP)) < 6:
            merged[-1] += buf
        else:
            merged.append(buf)

    # Hard fallback split if an unpunctuated span exceeds 44 chars
    final_clauses: list[str] = []
    for cl in merged:
        cl_s = cl.strip()
        if not cl_s.strip(_PUNCT_STRIP):
            continue
        if len(cl_s) <= 44:
            final_clauses.append(cl_s)
        else:
            # Cut cleanly around 32-char chunks if unpunctuated
            idx = 0
            while idx < len(cl_s):
                sub = cl_s[idx : idx + 32].strip()
                if len(cl_s) - (idx + 32) <= 10:
                    sub = cl_s[idx:].strip()
                    idx = len(cl_s)
                else:
                    idx += 32
                if sub.strip(_PUNCT_STRIP):
                    final_clauses.append(sub)
    return final_clauses


def run_single(tts: MoTStreamingTTS, pc, text: str, seed: int, max_frames: int) -> dict:
    chunks = []
    tc_ms = ta_ms = None
    t0 = time.perf_counter()
    for ch in tts.synthesize_stream(pc, text, chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=4, max_frames=max_frames, seed=seed):
        if tc_ms is None:
            tc_ms = ch.emit_wall_sec * 1000.0
        if ta_ms is None:
            off = _first_active_offset_ms(ch.pcm)
            if off is not None:
                ta_ms = ch.emit_wall_sec * 1000.0 + off
        chunks.append(ch.pcm)
    tot = time.perf_counter() - t0
    wav = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.float32)
    dur = len(wav) / float(SR)
    return {
        "wav": wav, "dur": dur, "rtf": tot / max(1e-6, dur),
        "ttfa_chunk_ms": tc_ms or tot * 1000.0,
        "ttfa_audible_ms": ta_ms or tot * 1000.0,
        "truncated": dur >= (max_frames / 12.5 - 0.25),
    }


def run_clause_split(tts: MoTStreamingTTS, pc, text: str, seed: int, clause_max_frames: int = 250) -> dict:
    clauses = split_zh_clauses(text)
    if len(clauses) <= 1:
        r = run_single(tts, pc, text, seed=seed, max_frames=max(250, clause_max_frames))
        r["n_clauses"] = 1
        r["seam_gaps_ms"] = []
        r["seam_jumps_db"] = []
        return r

    gap = np.zeros(int(0.05 * SR), dtype=np.float32)
    wavs_trim: list[np.ndarray] = []
    seam_gaps, seam_jumps = [], []
    tc_ms = ta_ms = None
    tot_wall = 0.0
    any_trunc = False

    for ci, cl in enumerate(clauses):
        t_c = time.perf_counter()
        chunks = []
        c_tc = c_ta = None
        for ch in tts.synthesize_stream(pc, cl, chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=4, max_frames=clause_max_frames, seed=seed + ci):
            if c_tc is None:
                c_tc = ch.emit_wall_sec * 1000.0
            if c_ta is None:
                off = _first_active_offset_ms(ch.pcm)
                if off is not None:
                    c_ta = ch.emit_wall_sec * 1000.0 + off
            chunks.append(ch.pcm)
        tot_wall += time.perf_counter() - t_c
        w_raw = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.float32)
        if len(w_raw) / float(SR) >= (clause_max_frames / 12.5 - 0.25):
            any_trunc = True
        w_f = _safe_trim_and_fade(w_raw)
        if ci == 0:
            tc_ms = c_tc or tot_wall * 1000.0
            ta_ms = c_ta or tot_wall * 1000.0
        if wavs_trim and w_f.size > 0:
            seam_jumps.append(_seam_jump_db(wavs_trim[-1], w_f))
            seam_gaps.append(_edge_sil_ms(wavs_trim[-1])[1] + 50.0 + _edge_sil_ms(w_f)[0])
        if w_f.size > 0:
            if wavs_trim:
                wavs_trim.append(gap)
            wavs_trim.append(w_f)

    full = np.concatenate(wavs_trim, axis=0) if wavs_trim else np.zeros(0, dtype=np.float32)
    dur = len(full) / float(SR)
    return {
        "wav": full, "dur": dur, "rtf": tot_wall / max(1e-6, dur),
        "ttfa_chunk_ms": tc_ms or tot_wall * 1000.0,
        "ttfa_audible_ms": ta_ms or tot_wall * 1000.0,
        "truncated": any_trunc, "n_clauses": len(clauses),
        "seam_gaps_ms": seam_gaps, "seam_jumps_db": seam_jumps,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt")
    ap.add_argument("--adapter-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v2-bilingual/eval_phase6_hard_clause_split")
    ap.add_argument("--n-hard", type=int, default=400)
    ap.add_argument("--n-dev", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_hard = 4
        args.n_dev = 4
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tts = MoTStreamingTTS(args.lm_ckpt, args.adapter_ckpt, MODEL_DIR, CV2_DIR, device=device, max_cache_len=768)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()

    # Load test_zh-hard & dev_zh200
    hard_lines = [l.strip() for l in (SEED_ZH_DIR / "hardcase.lst").read_text(encoding="utf-8").splitlines() if l.strip()][:args.n_hard]
    dev_ds = json.loads((ZH_DIR / "dev_zh200.json").read_text(encoding="utf-8"))
    dev_cache = torch.load(ZH_DIR / "dev_zh200_cache.pt", map_location="cpu", weights_only=True)

    # Warmup
    p0 = dev_ds["pairs"][0]
    pc0 = tts.prepare_prompt(dev_ds["utterances"][p0["prompt_utt_id"]]["text"], dev_cache["z_gt"][p0["prompt_utt_id"]], dev_cache["mel_80"][p0["prompt_utt_id"]], dev_cache["spk_192"][p0["prompt_utt_id"]])
    for _ in range(2):
        _ = run_single(tts, pc0, dev_ds["utterances"][p0["target_utt_id"]]["text"], seed=42, max_frames=200)

    hard_items = []
    sd_prm = {}
    for line in hard_lines:
        uid, p_text, p_rel, t_text = line.split("|")
        p_wav = str(SEED_ZH_DIR / p_rel)
        if p_wav not in sd_prm:
            pw = load_wav_1d(p_wav, SR)
            pad_n = (1920 - (pw.numel() % 1920)) % 1920
            pw_pad = F.pad(pw, (0, pad_n)) if pad_n > 0 else pw
            with torch.no_grad():
                pz = vae128.encode(pw_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu()
            pmel = extract_cosyvoice2_mel(pw.unsqueeze(0)).squeeze(0).transpose(0, 1).cpu()
            pspk = spk_ext.extract_waveform(pw.unsqueeze(0), SR).float().reshape(-1).cpu()
            sd_prm[p_wav] = tts.prepare_prompt(p_text, pz, pmel, pspk)
        pc = sd_prm[p_wav]
        hard_items.append({
            "id": uid, "pc": pc, "ref": t_text, "spk": uid.split("-")[0],
            "prompt_wav": p_wav, "spk_norm": F.normalize(pc.speaker_emb.float().cpu(), dim=-1),
        })

    dev_prm = {}
    dev_items = []
    for p in dev_ds["pairs"][:args.n_dev]:
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = dev_ds["utterances"][pu], dev_ds["utterances"][tu]
        if pu not in dev_prm:
            dev_prm[pu] = tts.prepare_prompt(putt["text"], dev_cache["z_gt"][pu], dev_cache["mel_80"][pu], dev_cache["spk_192"][pu])
        dev_items.append({
            "id": p["pair_id"], "pc": dev_prm[pu], "ref": tutt["text"], "spk": str(tutt["speaker_id"]),
            "prompt_wav": putt["wav_path"], "spk_norm": F.normalize(dev_cache["spk_192"][pu].float(), dim=-1),
        })

    def eval_split(split_name: str, items: list[dict], single_mf: int) -> tuple[dict, dict]:
        meta = {}
        raw_data = {}
        for mode in ("single_pass", "clause_split"):
            mdir = args.out_dir / split_name / mode
            mdir.mkdir(parents=True, exist_ok=True)
            wavs, refs, rtf_l, tc_l, ta_l, cam_l, dur_l, trunc_l, ncl_l, sg_l, sj_l, jobs = [], [], [], [], [], [], [], [], [], [], [], []
            for idx, it in enumerate(items):
                r = run_single(tts, it["pc"], it["ref"], seed=5000 + idx, max_frames=single_mf) if mode == "single_pass" else run_clause_split(tts, it["pc"], it["ref"], seed=5000 + idx, clause_max_frames=250)
                wp = mdir / f"{idx:04d}.wav"
                sf.write(str(wp), r["wav"], SR)
                wavs.append(str(wp)); refs.append(it["ref"])
                rtf_l.append(r["rtf"]); tc_l.append(r["ttfa_chunk_ms"]); ta_l.append(r["ttfa_audible_ms"])
                dur_l.append(r["dur"]); trunc_l.append(1.0 if r["truncated"] else 0.0)
                ncl_l.append(r.get("n_clauses", 1))
                sg_l.extend(r.get("seam_gaps_ms", [])); sj_l.extend(r.get("seam_jumps_db", []))
                ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(r["wav"]).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
                cam_l.append(float(torch.dot(ge, it["spk_norm"]).item()))
                jobs.append({
                    "group": f"{split_name}_{mode}", "id": it["id"], "pair_idx": idx,
                    "tgt_spk": it["spk"], "gen_wav": str(wp),
                    "ref_wav": it["prompt_wav"], "src_wav": it["prompt_wav"],
                })
            meta[mode] = {
                "n": len(items), "stream_rtf_mean": round(float(np.mean(rtf_l)), 4),
                "ttfa_chunk_p50_ms": pct_stats(tc_l)["p50_ms"], "ttfa_audible_p50_ms": pct_stats(ta_l)["p50_ms"],
                "dur_mean_sec": round(float(np.mean(dur_l)), 2),
                "trunc_rate_pct": round(float(np.mean(trunc_l) * 100.0), 2),
                "cam_sim": round(float(np.mean(cam_l)), 4),
                "mean_clauses": round(float(np.mean(ncl_l)), 2),
                "seam_gap_mean_ms": round(float(np.mean(sg_l)), 1) if sg_l else None,
                "max_seam_jump_db": round(float(np.max(sj_l)), 2) if sj_l else None,
            }
            raw_data[mode] = {"wavs": wavs, "refs": refs, "jobs": jobs, "durs": np.array(dur_l, dtype=np.float64)}
        return meta, raw_data

    hard_meta, hard_raw = eval_split("test_zh_hard", hard_items, single_mf=400)
    dev_meta, dev_raw = eval_split("dev_zh200", dev_items, single_mf=200)

    all_jobs = []
    for raw in (hard_raw, dev_raw):
        for m in ("single_pass", "clause_split"):
            all_jobs.extend(raw[m]["jobs"])
    (args.out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(all_jobs, indent=2), encoding="utf-8")

    del tts, vae128
    gc.collect()
    torch.cuda.empty_cache()

    all_wavs = (
        hard_raw["single_pass"]["wavs"] + hard_raw["clause_split"]["wavs"]
        + dev_raw["single_pass"]["wavs"] + dev_raw["clause_split"]["wavs"]
    )
    hyps = transcribe_paraformer_zh(all_wavs)
    nh, nd = len(hard_items), len(dev_items)
    splits_hyps = {
        ("test_zh_hard", "single_pass"): hyps[:nh],
        ("test_zh_hard", "clause_split"): hyps[nh : 2 * nh],
        ("dev_zh200", "single_pass"): hyps[2 * nh : 2 * nh + nd],
        ("dev_zh200", "clause_split"): hyps[2 * nh + nd :],
    }

    boot = {}
    for sname, smeta, sraw in [("test_zh_hard", hard_meta, hard_raw), ("dev_zh200", dev_meta, dev_raw)]:
        errs = {}
        for m in ("single_pass", "clause_split"):
            rs = sraw[m]["refs"]
            hs = splits_hyps[(sname, m)]
            smeta[m]["cer_pct"] = compute_cer(rs, hs)["cer_pct"]
            errs[m] = utt_errs_pct(rs, hs, "zh")
        d_c, ci_c, p_c = paired_boot(errs["single_pass"], errs["clause_split"], n_boot=5000, seed=42)
        d_d, ci_d, p_d = paired_boot(sraw["single_pass"]["durs"], sraw["clause_split"]["durs"], n_boot=5000, seed=42)
        boot[sname] = {
            "cer_utt_d_split_minus_single": round(float(d_c), 3), "cer_ci95": [round(float(ci_c[0]), 3), round(float(ci_c[1]), 3)], "cer_p": round(float(p_c), 4),
            "dur_d_split_minus_single": round(float(d_d), 3), "dur_ci95": [round(float(ci_d[0]), 3), round(float(ci_d[1]), 3)], "dur_p": round(float(p_d), 4),
        }

    # Sub-analysis on >= 28 chars subset in test_zh_hard
    long_idx = [i for i, it in enumerate(hard_items) if len(it["ref"]) > 24]
    if long_idx:
        hs_l = [splits_hyps[("test_zh_hard", "single_pass")][i] for i in long_idx]
        hc_l = [splits_hyps[("test_zh_hard", "clause_split")][i] for i in long_idx]
        rl = [hard_raw["single_pass"]["refs"][i] for i in long_idx]
        es = utt_errs_pct(rl, hs_l, "zh")
        ec = utt_errs_pct(rl, hc_l, "zh")
        d_l, ci_l, p_l = paired_boot(es, ec, n_boot=5000, seed=42)
        hard_meta["gt24chars_subset"] = {
            "n": len(long_idx),
            "single_cer_pct": compute_cer(rl, hs_l)["cer_pct"],
            "split_cer_pct": compute_cer(rl, hc_l)["cer_pct"],
            "utt_d": round(float(d_l), 3), "ci95": [round(float(ci_l[0]), 3), round(float(ci_l[1]), 3)], "p": round(float(p_l), 4),
        }

    rep = {
        "smoke": args.smoke, "elapsed_sec": round(time.perf_counter() - t0, 1),
        "test_zh_hard": hard_meta, "dev_zh200_sanity": dev_meta, "paired_bootstrap": boot,
    }
    (args.out_dir / "phase6_hard_clause_split_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
