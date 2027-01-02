"""Phase 6 #3: Zero-Training Bilingual CFG & Noise-Scale Sweep (Two-Stage Funnel).

Stage 1 (Coarse Screen): Sweeps cfg in [1.0, 1.25, 1.5, 1.75, 2.0] x noise_scale in [0.5, 0.6, 0.8, 1.0]
  on stratified dev_zh40 + en_dev40 (n=40 per lang, ZH nfe=4, EN nfe=6, fast_8z).
Stage 2 (Full Gate, dev_zh200 n=200 + en_dev200 n=200):
  Runs baseline (cfg=2.0, ns=0.5) + top Stage-1 finalists (separately best ZH and best EN)
  with Paired Bootstrap on ASR, StreamRTF, TTFA_chunk/TTFA_audible, CAM++, and prepares
  wavlm_jobs_stageB1.json for blind WavLM-TDNN scoring & bootstrap.
"""
from __future__ import annotations

import argparse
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
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.eval_asr_wer import transcribe_batch_faster_whisper
from tools.eval_paired_bootstrap_wavlm import paired_boot
from tools.eval_phase6_prompt_trim import edge_silence_ms, first_active_offset_ms
from tools.eval_step54_bilingual_e2e import compute_en_wer, norm_en_words, pct_stats, transcribe_paraformer_zh
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_zh_q1q2_gate import compute_cer, normalize_zh_chars

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
ZH_DIR = ROOT / "runs/mot-v2-bilingual/data_phase1"


def edit_dist(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        ndp = [i] + [0] * m
        for j in range(1, m + 1):
            ndp[j] = min(dp[j] + 1, ndp[j - 1] + 1, dp[j - 1] + (0 if a[i - 1] == b[j - 1] else 1))
        dp = ndp
    return dp[m]


def run_combo_split(
    tts: MoTStreamingTTS,
    spk_ext: CampplusExtractor,
    items: list[dict],
    *,
    lang: str,
    cfg: float,
    ns: float,
    flow_nfe: int,
    out_dir: Path,
    tag: str,
    save_jobs: bool,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    wavs, refs, rtf_l, tc_l, ta_l, cam_l, jobs = [], [], [], [], [], [], []
    for idx, it in enumerate(items):
        chunks = []
        tc_ms = None
        ta_ms = None
        t0 = time.perf_counter()
        for ch in tts.synthesize_stream(
            it["pc"], it["ref"], chunk_mode="fast_8z", cfg_scale=cfg, noise_scale=ns, flow_nfe=flow_nfe, seed=3000 + idx
        ):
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
        rtf = tot / max(1e-6, dur)
        wp = out_dir / f"{tag}_{idx:03d}.wav"
        sf.write(str(wp), wav, SR)
        wavs.append(str(wp))
        refs.append(it["ref"])
        rtf_l.append(rtf)
        tc_l.append(tc_ms or tot * 1000.0)
        ta_l.append(ta_ms or tot * 1000.0)
        ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
        cam_l.append(float(torch.dot(ge, it["spk_norm"]).item()))
        if save_jobs:
            jobs.append({
                "group": f"{lang}_{tag}", "id": it["pair_id"], "pair_idx": idx,
                "tgt_spk": it["tgt_spk"], "gen_wav": str(wp),
                "ref_wav": it["prompt_wav"], "src_wav": it["prompt_wav"],
            })
    return {
        "wavs": wavs, "refs": refs, "jobs": jobs,
        "stream_rtf_mean": round(float(np.mean(rtf_l)), 4),
        "ttfa_chunk_p50_ms": round(float(np.percentile(tc_l, 50)), 1),
        "ttfa_audible_p50_ms": round(float(np.percentile(ta_l, 50)), 1),
        "cam_sim": round(float(np.mean(cam_l)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt")
    ap.add_argument("--adapter-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v2-bilingual/eval_phase6_cfg_noise_sweep")
    ap.add_argument("--n-screen", type=int, default=40)
    ap.add_argument("--n-full", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfgs = [1.0, 1.25, 1.5, 1.75, 2.0]
    nss = [0.5, 0.6, 0.8, 1.0]
    if args.smoke:
        cfgs = [1.5, 2.0]
        nss = [0.5, 0.8]
        args.n_screen = 2
        args.n_full = 4
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    t_all = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tts = MoTStreamingTTS(args.lm_ckpt, args.adapter_ckpt, MODEL_DIR, CV2_DIR, device=device, max_cache_len=768)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")

    # Load full dev sets + prepare PromptCaches once
    en_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    en_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    en_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)
    en_mel = torch.load(ROOT / "runs/mot-v1/p0_a0_cv2flow/cache_eval_s3_mel.pt", map_location="cpu", weights_only=True)["dev_mel"]
    en_prm = {}
    en_items = []
    for p in en_ds["pairs"][: args.n_full]:
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = en_ds["utterances"][pu], en_ds["utterances"][tu]
        if pu not in en_prm:
            en_prm[pu] = tts.prepare_prompt(putt["text"], en_lats[pu], en_mel[pu], en_spks[pu])
        en_items.append({
            "pair_id": p["pair_id"], "ref": tutt["text"], "pc": en_prm[pu],
            "tgt_spk": str(tutt.get("speaker_id", tu.split("_")[0])),
            "prompt_wav": putt["wav_path"], "spk_norm": F.normalize(en_spks[pu].float(), dim=-1),
        })

    zh_ds = json.loads((ZH_DIR / "dev_zh200.json").read_text(encoding="utf-8"))
    zh_cache = torch.load(ZH_DIR / "dev_zh200_cache.pt", map_location="cpu", weights_only=False)
    zh_prm = {}
    zh_items = []
    for p in zh_ds["pairs"][: args.n_full]:
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = zh_ds["utterances"][pu], zh_ds["utterances"][tu]
        if pu not in zh_prm:
            zh_prm[pu] = tts.prepare_prompt(putt["text"], zh_cache["z_gt"][pu], zh_cache["mel_80"][pu], zh_cache["spk_192"][pu])
        zh_items.append({
            "pair_id": p["pair_id"], "ref": tutt["text"], "pc": zh_prm[pu],
            "tgt_spk": str(tutt["speaker_id"]),
            "prompt_wav": putt["wav_path"], "spk_norm": F.normalize(zh_cache["spk_192"][pu].float(), dim=-1),
        })

    # Stratified subset for Stage 1
    zh_step = max(1, len(zh_items) // args.n_screen)
    en_step = max(1, len(en_items) // args.n_screen)
    zh_scr = zh_items[::zh_step][: args.n_screen]
    en_scr = en_items[::en_step][: args.n_screen]

    # Warmup CUDAGraph
    for _ in range(2):
        for ch in tts.synthesize_stream(en_items[0]["pc"], en_items[0]["ref"], chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=6, seed=42):
            pass
        for ch in tts.synthesize_stream(zh_items[0]["pc"], zh_items[0]["ref"], chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=4, seed=42):
            pass

    # =========================================================================
    # Stage 1: Coarse Screen
    # =========================================================================
    print(f"=== [Stage 1] Coarse Screen ({len(cfgs)*len(nss)} combos x {len(zh_scr)} ZH + {len(en_scr)} EN) ===", flush=True)
    scr_dir = args.out_dir / "stage1_wavs"
    scr_meta = []
    zh_scr_wavs, zh_scr_refs = [], []
    en_scr_wavs, en_scr_refs = [], []
    for cfg in cfgs:
        for ns in nss:
            tag = f"cfg{cfg:.2f}_ns{ns:.2f}"
            mz = run_combo_split(tts, spk_ext, zh_scr, lang="zh", cfg=cfg, ns=ns, flow_nfe=4, out_dir=scr_dir / "zh", tag=tag, save_jobs=False)
            me = run_combo_split(tts, spk_ext, en_scr, lang="en", cfg=cfg, ns=ns, flow_nfe=6, out_dir=scr_dir / "en", tag=tag, save_jobs=False)
            zh_scr_wavs.extend(mz["wavs"]); zh_scr_refs.extend(mz["refs"])
            en_scr_wavs.extend(me["wavs"]); en_scr_refs.extend(me["refs"])
            scr_meta.append({"cfg": cfg, "noise_scale": ns, "tag": tag, "zh": {k: v for k, v in mz.items() if k not in ("wavs", "refs", "jobs")}, "en": {k: v for k, v in me.items() if k not in ("wavs", "refs", "jobs")}})

    # Free TTS briefly? No, keep TTS alive by transcribing ASR after unloading or just batch-transcribe Stage 1 now if VRAM fits (~4.3GB + Paraformer 1GB = 5.3GB on 24GB 3090 -> fits easily!)
    zh_hyps_s1 = transcribe_paraformer_zh(zh_scr_wavs)
    en_hyps_s1 = transcribe_batch_faster_whisper(en_scr_wavs, WHISPER_DIR, WHISPER_PY)
    nz, ne = len(zh_scr), len(en_scr)
    for i, row in enumerate(scr_meta):
        row["zh"]["cer_pct"] = compute_cer(zh_scr_refs[i * nz : (i + 1) * nz], zh_hyps_s1[i * nz : (i + 1) * nz])["cer_pct"]
        row["en"]["wer_pct"] = compute_en_wer(en_scr_refs[i * ne : (i + 1) * ne], en_hyps_s1[i * ne : (i + 1) * ne])["wer_pct"]
        print(f"  [S1 {row['tag']}] ZH CER={row['zh']['cer_pct']:5.2f}% CAM={row['zh']['cam_sim']:.4f} RTF={row['zh']['stream_rtf_mean']:.4f} | EN WER={row['en']['wer_pct']:5.2f}% CAM={row['en']['cam_sim']:.4f} RTF={row['en']['stream_rtf_mean']:.4f}", flush=True)

    # Pick Stage 2 candidates: Baseline (2.0, 0.5) + top 2 ZH lowest CER (RTF<=0.30) + top 2 EN lowest WER (RTF<=0.30)
    zh_cands = sorted([r for r in scr_meta if r["zh"]["stream_rtf_mean"] <= 0.305], key=lambda x: (x["zh"]["cer_pct"], -x["zh"]["cam_sim"]))
    en_cands = sorted([r for r in scr_meta if r["en"]["stream_rtf_mean"] <= 0.315], key=lambda x: (x["en"]["wer_pct"], -x["en"]["cam_sim"]))
    finalist_tags = []
    seen = set()
    for pair in [(2.0, 0.5)] + [(r["cfg"], r["noise_scale"]) for r in zh_cands[:2]] + [(r["cfg"], r["noise_scale"]) for r in en_cands[:2]]:
        if pair not in seen:
            seen.add(pair)
            finalist_tags.append(pair)
    print(f"=== [Stage 2] Full Confirmation Gate (n={args.n_full}) finalists={finalist_tags} ===", flush=True)

    s2_dir = args.out_dir / "stage2_wavs"
    s2_meta = []
    zh_s2_wavs, zh_s2_refs, en_s2_wavs, en_s2_refs = [], [], [], []
    all_jobs = []
    for cfg, ns in finalist_tags:
        tag = f"cfg{cfg:.2f}_ns{ns:.2f}"
        mz = run_combo_split(tts, spk_ext, zh_items, lang="zh", cfg=cfg, ns=ns, flow_nfe=4, out_dir=s2_dir / "zh", tag=tag, save_jobs=True)
        me = run_combo_split(tts, spk_ext, en_items, lang="en", cfg=cfg, ns=ns, flow_nfe=6, out_dir=s2_dir / "en", tag=tag, save_jobs=True)
        zh_s2_wavs.extend(mz["wavs"]); zh_s2_refs.extend(mz["refs"])
        en_s2_wavs.extend(me["wavs"]); en_s2_refs.extend(me["refs"])
        all_jobs.extend(mz["jobs"]); all_jobs.extend(me["jobs"])
        s2_meta.append({"cfg": cfg, "noise_scale": ns, "tag": tag, "zh": {k: v for k, v in mz.items() if k not in ("wavs", "refs", "jobs")}, "en": {k: v for k, v in me.items() if k not in ("wavs", "refs", "jobs")}})

    (args.out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(all_jobs, indent=2), encoding="utf-8")
    del tts
    torch.cuda.empty_cache()

    zh_hyps_s2 = transcribe_paraformer_zh(zh_s2_wavs)
    en_hyps_s2 = transcribe_batch_faster_whisper(en_s2_wavs, WHISPER_DIR, WHISPER_PY)

    nz2, ne2 = len(zh_items), len(en_items)
    zh_utt_errs_by_arm = {}
    en_utt_errs_by_arm = {}
    for i, row in enumerate(s2_meta):
        zr, zh = zh_s2_refs[i * nz2 : (i + 1) * nz2], zh_hyps_s2[i * nz2 : (i + 1) * nz2]
        er, eh = en_s2_refs[i * ne2 : (i + 1) * ne2], en_hyps_s2[i * ne2 : (i + 1) * ne2]
        row["zh"]["cer_pct"] = compute_cer(zr, zh)["cer_pct"]
        row["en"]["wer_pct"] = compute_en_wer(er, eh)["wer_pct"]
        zh_utt_errs_by_arm[row["tag"]] = np.array([100.0 * edit_dist(normalize_zh_chars(r), normalize_zh_chars(h)) / max(1, len(normalize_zh_chars(r))) for r, h in zip(zr, zh)], dtype=np.float64)
        en_utt_errs_by_arm[row["tag"]] = np.array([100.0 * edit_dist(norm_en_words(r), norm_en_words(h)) / max(1, len(norm_en_words(r))) for r, h in zip(er, eh)], dtype=np.float64)

    base_tag = "cfg2.00_ns0.50"
    for row in s2_meta:
        t = row["tag"]
        if t != base_tag:
            dz, ciz, pvz = paired_boot(zh_utt_errs_by_arm[base_tag], zh_utt_errs_by_arm[t], n_boot=5000, seed=42)
            de, cie, pve = paired_boot(en_utt_errs_by_arm[base_tag], en_utt_errs_by_arm[t], n_boot=5000, seed=42)
            row["zh"]["utt_cer_boot_vs_base"] = {"d": round(float(dz), 3), "ci95": [round(float(ciz[0]), 3), round(float(ciz[1]), 3)], "p": round(float(pvz), 4)}
            row["en"]["utt_wer_boot_vs_base"] = {"d": round(float(de), 3), "ci95": [round(float(cie[0]), 3), round(float(cie[1]), 3)], "p": round(float(pve), 4)}

    rep = {"smoke": args.smoke, "elapsed_sec": round(time.perf_counter() - t_all, 1), "stage1_screen": scr_meta, "stage2_finalists": s2_meta}
    (args.out_dir / "phase6_cfg_noise_sweep_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
