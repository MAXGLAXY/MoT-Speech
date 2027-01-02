"""Phase 7 I2 Evaluation: Teacher (nfe=4, cfg=0.7) vs Naive 1-Step vs I2 1-Step (12.5Hz & 6.25Hz).

Measures true streaming fast_8z E2E metrics:
  - TTFA_chunk p50, TTFA_audible p50, StreamRTF, exact first-chunk flow_cfm_ms
  - Paired Bootstrap on ASR (Paraformer ZH / faster-whisper EN) and CAM++ / WavLM jobs
"""
from __future__ import annotations

import argparse
import copy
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
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.eval_asr_wer import transcribe_batch_faster_whisper
from tools.eval_paired_bootstrap_wavlm import paired_boot
from tools.eval_phase6_a1_494h_gate import utt_errs_pct
from tools.eval_phase6_prompt_trim import first_active_offset_ms
from tools.eval_phase7_i1_block_ar import BlockStreamingTTS
from tools.eval_step54_bilingual_e2e import compute_en_wer, pct_stats, transcribe_paraformer_zh
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_phase4_2_llm_probes import CV2_DIR, ROOT
from tools.run_zh_q1q2_gate import compute_cer

MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
ZH_DIR = ROOT / "runs/mot-v2-bilingual/data_phase1"


def attach_flow_profiler_and_ckpt(tts_host: MoTStreamingTTS, flow_ckpt: Path | None, cfg_rate: float) -> dict:
    """Optionally replaces Flow estimator weights, sets inference_cfg_rate, and times decoder calls."""
    dec = tts_host.bridge.flow.decoder
    if flow_ckpt is not None:
        ck = torch.load(str(flow_ckpt), map_location="cpu", weights_only=True)
        sd = ck.get("estimator", ck)
        dec.estimator.load_state_dict(sd, strict=True)
    dec.inference_cfg_rate = float(cfg_rate)
    dec.eval()

    stats = {"call_ms": [], "first_chunk_ms": None}
    orig_forward = dec.forward

    def timed_forward(*args, **kwargs):
        torch.cuda.synchronize(tts_host.device)
        t0 = time.perf_counter()
        out = orig_forward(*args, **kwargs)
        torch.cuda.synchronize(tts_host.device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        stats["call_ms"].append(dt_ms)
        if stats["first_chunk_ms"] is None:
            stats["first_chunk_ms"] = dt_ms
        return out

    dec.forward = timed_forward
    return stats



@torch.inference_mode()
def measure_chunk_mel_drift(tts_host: MoTStreamingTTS, pc, z_seq: torch.Tensor, *, flow_nfe: int, chunk_tok: int = 16) -> float:
    """Measures E2E streaming chunk-1 vs full-utterance Mel L1 drift on [0 : chunk_tok*2] target mel frames."""
    if z_seq.shape[0] * 2 < chunk_tok + 4:
        return 0.0
    nz_chk = (chunk_tok + tts_host.pre_lookahead_len + 1) // 2
    if nz_chk >= z_seq.shape[0]:
        return 0.0
    mel_chk = tts_host.render_mel_chunk(pc, z_seq[:nz_chk], 0, n_timesteps=flow_nfe, streaming=True, finalize=False)
    mel_full = tts_host.render_mel_chunk(pc, z_seq, 0, n_timesteps=flow_nfe, streaming=True, finalize=True)
    lc = min(mel_chk.shape[-1], mel_full.shape[-1])
    if lc <= 0:
        return 0.0
    return float((mel_chk[:, :, :lc] - mel_full[:, :, :lc]).abs().mean().item())


def run_arm(
    tag: str,
    lm_ckpt: Path,
    adapter_ckpt: Path,
    flow_ckpt: Path | None,
    flow_nfe: int,
    cfg_rate: float,
    is_block: bool,
    out_dir: Path,
    n_en: int,
    n_zh: int,
    device: torch.device,
) -> dict:
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    en_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    en_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    en_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)
    en_mel = torch.load(ROOT / "runs/mot-v1/p0_a0_cv2flow/cache_eval_s3_mel.pt", map_location="cpu", weights_only=True)["dev_mel"]

    zh_ds = json.loads((ZH_DIR / "dev_zh200.json").read_text(encoding="utf-8"))
    zh_cache = torch.load(ZH_DIR / "dev_zh200_cache.pt", map_location="cpu", weights_only=True)

    if is_block:
        tts_obj = BlockStreamingTTS(lm_ckpt, adapter_ckpt, device=device, max_cache_len=768)
        tts_host = tts_obj._host
    else:
        tts_obj = MoTStreamingTTS(lm_ckpt, adapter_ckpt, MODEL_DIR, CV2_DIR, device=device, max_cache_len=768)
        tts_host = tts_obj

    prof = attach_flow_profiler_and_ckpt(tts_host, flow_ckpt, cfg_rate)

    # Warmup (excluded from stats)
    p0 = en_ds["pairs"][0]
    pc0 = tts_obj.prepare_prompt(en_ds["utterances"][p0["prompt_utt_id"]]["text"], en_lats[p0["prompt_utt_id"]], en_mel[p0["prompt_utt_id"]], en_spks[p0["prompt_utt_id"]])
    for _ in range(2):
        if is_block:
            _ = tts_obj.synthesize_stream(pc0, en_ds["utterances"][p0["target_utt_id"]]["text"], flow_nfe=flow_nfe, seed=42)
        else:
            for _c in tts_obj.synthesize_stream(pc0, en_ds["utterances"][p0["target_utt_id"]]["text"], chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=flow_nfe, seed=42):
                pass

    def _run_items(sub_tag: str, items: list[dict]) -> dict:
        sdir = out_dir / tag / sub_tag
        sdir.mkdir(parents=True, exist_ok=True)
        wavs, refs, rtf_l, tc_l, ta_l, cam_l, fcm_l, cdrift_l, jobs = [], [], [], [], [], [], [], [], []
        for idx, it in enumerate(items):
            prof["call_ms"].clear()
            prof["first_chunk_ms"] = None
            if is_block:
                r = tts_obj.synthesize_stream(it["pc"], it["ref"], flow_nfe=flow_nfe, seed=3000 + idx)
                wav, tc_ms, ta_ms, rtf = r["wav"], r["ttfa_chunk_ms"], r["ttfa_audible_ms"], r["rtf"]
            else:
                chunks = []
                tc_ms = ta_ms = None
                t0 = time.perf_counter()
                for ch in tts_obj.synthesize_stream(it["pc"], it["ref"], chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=flow_nfe, seed=3000 + idx):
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
                tc_ms = tc_ms or tot * 1000.0
                ta_ms = ta_ms or tot * 1000.0

            if prof["first_chunk_ms"] is not None:
                fcm_l.append(prof["first_chunk_ms"])
            wp = sdir / f"{idx:03d}.wav"
            sf.write(str(wp), wav, SR)
            wavs.append(str(wp)); refs.append(it["ref"]); rtf_l.append(rtf); tc_l.append(tc_ms); ta_l.append(ta_ms)
            ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
            cam_l.append(float(torch.dot(ge, it["spk_norm"]).item()))
            jobs.append({
                "group": f"{tag}_{sub_tag}", "id": it["id"], "pair_idx": idx,
                "tgt_spk": it["spk"], "gen_wav": str(wp),
                "ref_wav": it["prompt_wav"], "src_wav": it["prompt_wav"],
            })
        return {
            "wavs": wavs, "refs": refs, "jobs": jobs,
            "stream_rtf_mean": round(float(np.mean(rtf_l)), 4),
            "ttfa_chunk_p50_ms": pct_stats(tc_l)["p50_ms"],
            "ttfa_audible_p50_ms": pct_stats(ta_l)["p50_ms"],
            "flow_cfm_first_p50_ms": pct_stats(fcm_l)["p50_ms"] if fcm_l else None,
            "chunk_mel_drift_l1": round(float(np.mean(cdrift_l)), 4) if cdrift_l else None,
            "cam_sim": round(float(np.mean(cam_l)), 4),
        }

    zh_prm, zh_items = {}, []
    for p in zh_ds["pairs"][:n_zh]:
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = zh_ds["utterances"][pu], zh_ds["utterances"][tu]
        if pu not in zh_prm:
            zh_prm[pu] = tts_obj.prepare_prompt(putt["text"], zh_cache["z_gt"][pu], zh_cache["mel_80"][pu], zh_cache["spk_192"][pu])
        zh_items.append({"pc": zh_prm[pu], "ref": tutt["text"], "id": p["pair_id"], "spk": str(tutt["speaker_id"]), "prompt_wav": putt["wav_path"], "spk_norm": F.normalize(zh_cache["spk_192"][pu].float(), dim=-1), "z_gt": zh_cache["z_gt"][tu].float()})

    en_prm, en_items = {}, []
    for p in en_ds["pairs"][:n_en]:
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = en_ds["utterances"][pu], en_ds["utterances"][tu]
        if pu not in en_prm:
            en_prm[pu] = tts_obj.prepare_prompt(putt["text"], en_lats[pu], en_mel[pu], en_spks[pu])
        en_items.append({"pc": en_prm[pu], "ref": tutt["text"], "id": p["pair_id"], "spk": str(tutt.get("speaker_id", tu.split("_")[0])), "prompt_wav": putt["wav_path"], "spk_norm": F.normalize(en_spks[pu].float(), dim=-1), "z_gt": en_lats[tu].float()})

    # Measure deterministic E2E streaming chunk-1 vs full-utterance Mel drift on first 20 pairs per lang
    zh_drift = [measure_chunk_mel_drift(tts_host, it["pc"], it["z_gt"].to(device), flow_nfe=flow_nfe) for it in zh_items[:20]]
    en_drift = [measure_chunk_mel_drift(tts_host, it["pc"], it["z_gt"].to(device), flow_nfe=flow_nfe) for it in en_items[:20]]
    res = {
        "zh_dev": _run_items("zh_dev", zh_items),
        "en_dev": _run_items("en_dev", en_items),
    }
    res["zh_dev"]["chunk_mel_drift_l1"] = round(float(np.mean(zh_drift)), 4) if zh_drift else None
    res["en_dev"]["chunk_mel_drift_l1"] = round(float(np.mean(en_drift)), 4) if en_drift else None
    del tts_obj; gc.collect(); torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-lm", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt")
    ap.add_argument("--joint256-lm", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_phase7_i1_joint256/best.pt")
    ap.add_argument("--adapter-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt")
    ap.add_argument("--flow-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-zh", type=int, default=50)
    ap.add_argument("--n-en", type=int, default=50)
    ap.add_argument("--skip-naive", action="store_true")
    ap.add_argument("--include-nfe2", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_zh = 4
        args.n_en = 4
        if not str(args.out_dir).endswith("_smoke"):
            args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    arms_spec = [
        ("base_125hz_nfe4", args.base_lm, None, 4, 0.7, False),
    ]
    if not args.skip_naive:
        arms_spec.append(("naive_125hz_nfe1", args.base_lm, None, 1, 0.0, False))
    arms_spec.append(("i2_125hz_nfe1", args.base_lm, args.flow_ckpt, 1, 0.0, False))
    if args.include_nfe2:
        arms_spec.append(("i2_125hz_nfe2", args.base_lm, args.flow_ckpt, 2, 0.0, False))
    arms_spec.append(("i2_joint256_nfe1", args.joint256_lm, args.flow_ckpt, 1, 0.0, True))

    raw = {}
    all_jobs = []
    for tag, lmp, fcp, nfe, cfgr, is_blk in arms_spec:
        print(f"=== Running arm: {tag} (nfe={nfe}, cfg={cfgr}, block={is_blk}) ===", flush=True)
        raw[tag] = run_arm(tag, lmp, args.adapter_ckpt, fcp, nfe, cfgr, is_blk, args.out_dir, args.n_en, args.n_zh, device)
        for s in raw[tag].values():
            all_jobs.extend(s["jobs"])
    (args.out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(all_jobs, indent=2), encoding="utf-8")

    # ASR across all arms
    zh_all, zh_slices = [], {}
    en_all, en_slices = [], {}
    for tag, _, _, _, _, _ in arms_spec:
        z0 = len(zh_all); zh_all.extend(raw[tag]["zh_dev"]["wavs"]); zh_slices[tag] = (z0, len(zh_all))
        e0 = len(en_all); en_all.extend(raw[tag]["en_dev"]["wavs"]); en_slices[tag] = (e0, len(en_all))
    zh_hyps = transcribe_paraformer_zh(zh_all)
    en_hyps = transcribe_batch_faster_whisper(en_all, WHISPER_DIR, WHISPER_PY)

    rep = {"smoke": args.smoke, "n_zh": args.n_zh, "n_en": args.n_en, "flow_ckpt": str(args.flow_ckpt), "results": {}, "paired_bootstrap_asr": {}}
    utt_e = {}
    for tag, _, _, _, _, _ in arms_spec:
        rep["results"][tag] = {}
        zs, ze = zh_slices[tag]
        es, ee = en_slices[tag]
        z_refs, z_hs = raw[tag]["zh_dev"]["refs"], zh_hyps[zs:ze]
        e_refs, e_hs = raw[tag]["en_dev"]["refs"], en_hyps[es:ee]
        rep["results"][tag]["zh_dev"] = {k: v for k, v in raw[tag]["zh_dev"].items() if k not in ("wavs", "refs", "jobs")}
        rep["results"][tag]["zh_dev"]["err_pct"] = compute_cer(z_refs, z_hs)["cer_pct"]
        utt_e[(tag, "zh_dev")] = utt_errs_pct(z_refs, z_hs, "zh")
        rep["results"][tag]["en_dev"] = {k: v for k, v in raw[tag]["en_dev"].items() if k not in ("wavs", "refs", "jobs")}
        rep["results"][tag]["en_dev"]["err_pct"] = compute_en_wer(e_refs, e_hs)["wer_pct"]
        utt_e[(tag, "en_dev")] = utt_errs_pct(e_refs, e_hs, "en")

    for tag, _, _, _, _, _ in arms_spec:
        if tag == "base_125hz_nfe4":
            continue
        rep["paired_bootstrap_asr"][tag] = {}
        for sub in ("zh_dev", "en_dev"):
            d, ci, pv = paired_boot(utt_e[("base_125hz_nfe4", sub)], utt_e[(tag, sub)], n_boot=5000, seed=42)
            rep["paired_bootstrap_asr"][tag][sub] = {
                "utt_d_cand_minus_base": round(float(d), 3),
                "ci95": [round(float(ci[0]), 3), round(float(ci[1]), 3)],
                "p": round(float(pv), 4),
            }

    rep["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (args.out_dir / "phase7_i2_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PHASE 7 I2 REPORT:", json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
