"""Phase 6 #4 Matched-Protocol Gate: Baseline (200h A1) vs Candidate (494h+z_tf A1).

Evaluates BOTH adapters side-by-side under IDENTICAL conditions:
  - LM: lm_bilingual_p2_494h_30k/best.pt
  - Decoding: cfg=2.0, noise_scale=0.5, chunk_mode="fast_8z", max_cache_len=768, shared seed=3000+idx
  - Subsets:
      1) zh_dev200 (n=200, flow_nfe=4) -> Paraformer CER + CAM++ + RTF + TTFA + 5k Paired Bootstrap
      2) en_dev200_nfe6 (n=200, flow_nfe=6) -> Whisper WER + Hard WER + CAM++ + RTF + TTFA + 5k Paired Bootstrap
      3) en_dev200_nfe4 (n=200, flow_nfe=4) -> Whisper WER + Hard WER + CAM++ + RTF + TTFA + 5k Paired Bootstrap
      4) seed_tts_zh (n=200, flow_nfe=4) -> Paraformer CER + CAM++ + RTF + TTFA + 5k Paired Bootstrap
  - Prepares wavlm_jobs_stageB1.json for blind WavLM-TDNN SIM-o scoring & Paired Bootstrap.
"""
from __future__ import annotations

import argparse
import gc
import json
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
from tools.eval_asr_wer import transcribe_batch_faster_whisper
from tools.eval_paired_bootstrap_wavlm import paired_boot
from tools.eval_phase6_prompt_trim import first_active_offset_ms
from tools.eval_step54_bilingual_e2e import compute_en_wer, norm_en_words, pct_stats, transcribe_paraformer_zh
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_zh_q1q2_gate import compute_cer, load_wav_1d, normalize_zh_chars

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
ZH_DIR = ROOT / "runs/mot-v2-bilingual/data_phase1"
SEED_ZH_DIR = Path("/home/guozhengwei/datasets/seed-tts-eval/zh")
MIMI_DIR = ROOT / "pretrained_models/mimi"
from tools.run_phase4_2_llm_probes import VAE128_CKPT


def levenshtein(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = prev if ai == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def utt_errs_pct(refs: list[str], hyps: list[str], lang: str) -> np.ndarray:
    errs = []
    for r, h in zip(refs, hyps):
        if lang == "zh":
            rc = list(normalize_zh_chars(r))
            hc = list(normalize_zh_chars(h))
        else:
            rc = norm_en_words(r)
            hc = norm_en_words(h)
        errs.append(100.0 * levenshtein(rc, hc) / max(1, len(rc)))
    return np.array(errs, dtype=np.float64)


def run_arm(
    arm_name: str,
    lm_ckpt: Path,
    adapter_ckpt: Path,
    out_dir: Path,
    device: torch.device,
    n_en: int,
    n_zh: int,
    n_seed_zh: int,
) -> dict:
    tts = MoTStreamingTTS(lm_ckpt, adapter_ckpt, MODEL_DIR, CV2_DIR, device=device, max_cache_len=768)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()

    # Load datasets
    en_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    en_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    en_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)
    en_mel = torch.load(ROOT / "runs/mot-v1/p0_a0_cv2flow/cache_eval_s3_mel.pt", map_location="cpu", weights_only=True)["dev_mel"]

    zh_ds = json.loads((ZH_DIR / "dev_zh200.json").read_text(encoding="utf-8"))
    zh_cache = torch.load(ZH_DIR / "dev_zh200_cache.pt", map_location="cpu", weights_only=True)

    sd_lines = (SEED_ZH_DIR / "meta.lst").read_text(encoding="utf-8").splitlines()[:n_seed_zh]

    # Warmup CUDAGraph
    p0 = en_ds["pairs"][0]
    pc0 = tts.prepare_prompt(en_ds["utterances"][p0["prompt_utt_id"]]["text"], en_lats[p0["prompt_utt_id"]], en_mel[p0["prompt_utt_id"]], en_spks[p0["prompt_utt_id"]])
    for _ in range(2):
        for _c in tts.synthesize_stream(pc0, en_ds["utterances"][p0["target_utt_id"]]["text"], chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=4, seed=42):
            pass

    def _run_items(sub_tag: str, items: list[dict], flow_nfe: int) -> dict:
        sdir = out_dir / arm_name / sub_tag
        sdir.mkdir(parents=True, exist_ok=True)
        wavs, refs, rtf_l, tc_l, ta_l, cam_l, hard_l, jobs = [], [], [], [], [], [], [], []
        for idx, it in enumerate(items):
            chunks = []
            tc_ms = ta_ms = None
            t0 = time.perf_counter()
            for ch in tts.synthesize_stream(it["pc"], it["ref"], chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=flow_nfe, seed=3000 + idx):
                if tc_ms is None:
                    tc_ms = ch.emit_wall_sec * 1000.0
                if ta_ms is None:
                    off = first_active_offset_ms(ch.pcm)
                    if off is not None:
                        ta_ms = ch.emit_wall_sec * 1000.0 + off
                chunks.append(ch.pcm)
            tot = time.perf_counter() - t0
            wav = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.float32)
            dur = len(wav) / float(SR)
            wp = sdir / f"{idx:03d}.wav"
            sf.write(str(wp), wav, SR)
            wavs.append(str(wp))
            refs.append(it["ref"])
            rtf_l.append(tot / max(1e-6, dur))
            tc_l.append(tc_ms or tot * 1000.0)
            ta_l.append(ta_ms or tot * 1000.0)
            hard_l.append(it.get("hard", False))
            ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
            cam_l.append(float(torch.dot(ge, it["spk_norm"]).item()))
            jobs.append({
                "group": f"{arm_name}_{sub_tag}", "id": it["id"], "pair_idx": idx,
                "tgt_spk": it["spk"], "gen_wav": str(wp),
                "ref_wav": it["prompt_wav"], "src_wav": it["prompt_wav"],
            })
        return {
            "wavs": wavs, "refs": refs, "hard": hard_l, "jobs": jobs,
            "stream_rtf_mean": round(float(np.mean(rtf_l)), 4),
            "ttfa_chunk": pct_stats(tc_l),
            "ttfa_audible": pct_stats(ta_l),
            "cam_sim": round(float(np.mean(cam_l)), 4),
        }

    # Build item caches per arm
    en_prm = {}
    en_items = []
    for p in en_ds["pairs"][:n_en]:
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = en_ds["utterances"][pu], en_ds["utterances"][tu]
        if pu not in en_prm:
            en_prm[pu] = tts.prepare_prompt(putt["text"], en_lats[pu], en_mel[pu], en_spks[pu])
        en_items.append({
            "pc": en_prm[pu], "ref": tutt["text"], "id": p["pair_id"], "hard": bool(p.get("is_hard_text", False)),
            "spk": str(tutt.get("speaker_id", tu.split("_")[0])),
            "prompt_wav": putt["wav_path"], "spk_norm": F.normalize(en_spks[pu].float(), dim=-1),
        })

    zh_prm = {}
    zh_items = []
    for p in zh_ds["pairs"][:n_zh]:
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = zh_ds["utterances"][pu], zh_ds["utterances"][tu]
        if pu not in zh_prm:
            zh_prm[pu] = tts.prepare_prompt(putt["text"], zh_cache["z_gt"][pu], zh_cache["mel_80"][pu], zh_cache["spk_192"][pu])
        zh_items.append({
            "pc": zh_prm[pu], "ref": tutt["text"], "id": p["pair_id"],
            "spk": str(tutt["speaker_id"]),
            "prompt_wav": putt["wav_path"], "spk_norm": F.normalize(zh_cache["spk_192"][pu].float(), dim=-1),
        })

    sd_prm = {}
    sd_items = []
    for line in sd_lines:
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
        sd_items.append({
            "pc": pc, "ref": t_text, "id": uid, "spk": uid.split("-")[0],
            "prompt_wav": p_wav, "spk_norm": F.normalize(pc.speaker_emb.float().cpu(), dim=-1),
        })

    res = {
        "zh_dev200_nfe4": _run_items("zh_dev200_nfe4", zh_items, flow_nfe=4),
        "seed_zh_nfe4": _run_items("seed_zh_nfe4", sd_items, flow_nfe=4),
        "en_dev200_nfe4": _run_items("en_dev200_nfe4", en_items, flow_nfe=4),
        "en_dev200_nfe6": _run_items("en_dev200_nfe6", en_items, flow_nfe=6),
    }

    del tts, vae128
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt")
    ap.add_argument("--base-adapter", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt")
    ap.add_argument("--cand-adapter", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_494h_ztf/best.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v2-bilingual/eval_phase6_a1_494h_gate")
    ap.add_argument("--n-en", type=int, default=200)
    ap.add_argument("--n-zh", type=int, default=200)
    ap.add_argument("--n-seed-zh", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_en = 4
        args.n_zh = 4
        args.n_seed_zh = 4
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")
        cand = ROOT / "runs/mot-v2-bilingual/a1_bilingual_494h_ztf_smoke/best.pt"
        if cand.exists():
            args.cand_adapter = cand

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    arms = {
        "base_200h": run_arm("base_200h", args.lm_ckpt, args.base_adapter, args.out_dir, device, args.n_en, args.n_zh, args.n_seed_zh),
        "cand_494h": run_arm("cand_494h", args.lm_ckpt, args.cand_adapter, args.out_dir, device, args.n_en, args.n_zh, args.n_seed_zh),
    }

    # Combine wavlm jobs for blind Stage B1 scoring
    all_jobs = []
    for arm_res in arms.values():
        for sub in arm_res.values():
            all_jobs.extend(sub["jobs"])
    (args.out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(all_jobs, indent=2), encoding="utf-8")

    # ASR scoring
    zh_subs = ["zh_dev200_nfe4", "seed_zh_nfe4"]
    en_subs = ["en_dev200_nfe4", "en_dev200_nfe6"]

    all_zh_wavs = [w for a in ("base_200h", "cand_494h") for s in zh_subs for w in arms[a][s]["wavs"]]
    all_en_wavs = [w for a in ("base_200h", "cand_494h") for s in en_subs for w in arms[a][s]["wavs"]]
    zh_hyps = transcribe_paraformer_zh(all_zh_wavs)
    en_hyps = transcribe_batch_faster_whisper(all_en_wavs, WHISPER_DIR, WHISPER_PY)

    rep = {"smoke": args.smoke, "base_adapter": str(args.base_adapter), "cand_adapter": str(args.cand_adapter), "results": {}}
    z_off = 0
    e_off = 0
    utt_errs = {}
    for a in ("base_200h", "cand_494h"):
        rep["results"][a] = {}
        for s in zh_subs:
            n = len(arms[a][s]["wavs"])
            hs = zh_hyps[z_off : z_off + n]
            z_off += n
            rs = arms[a][s]["refs"]
            cer = compute_cer(rs, hs)["cer_pct"]
            utt_errs[(a, s)] = utt_errs_pct(rs, hs, "zh")
            rep["results"][a][s] = {
                "n": n, "cer_pct": cer, "cam_sim": arms[a][s]["cam_sim"],
                "stream_rtf_mean": arms[a][s]["stream_rtf_mean"],
                "ttfa_chunk_p50_ms": arms[a][s]["ttfa_chunk"]["p50_ms"],
                "ttfa_audible_p50_ms": arms[a][s]["ttfa_audible"]["p50_ms"],
            }
        for s in en_subs:
            n = len(arms[a][s]["wavs"])
            hs = en_hyps[e_off : e_off + n]
            e_off += n
            rs = arms[a][s]["refs"]
            hr = arms[a][s]["hard"]
            wer = compute_en_wer(rs, hs, hr)
            utt_errs[(a, s)] = utt_errs_pct(rs, hs, "en")
            rep["results"][a][s] = {
                "n": n, "wer_pct": wer["wer_pct"], "hard_wer_pct": wer.get("hard_wer_pct"),
                "cam_sim": arms[a][s]["cam_sim"],
                "stream_rtf_mean": arms[a][s]["stream_rtf_mean"],
                "ttfa_chunk_p50_ms": arms[a][s]["ttfa_chunk"]["p50_ms"],
                "ttfa_audible_p50_ms": arms[a][s]["ttfa_audible"]["p50_ms"],
            }

    boot = {}
    for s in zh_subs + en_subs:
        d, ci, pv = paired_boot(utt_errs[("base_200h", s)], utt_errs[("cand_494h", s)], n_boot=5000, seed=42)
        boot[s] = {"utt_d_cand_minus_base": round(float(d), 3), "ci95": [round(float(ci[0]), 3), round(float(ci[1]), 3)], "p": round(float(pv), 4)}
    rep["paired_bootstrap_asr"] = boot
    rep["elapsed_sec"] = round(time.perf_counter() - t0, 1)

    (args.out_dir / "phase6_a1_494h_gate_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
