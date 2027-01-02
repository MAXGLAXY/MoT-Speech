"""Step 5.4: End-to-End True Streaming Bilingual Evaluation.

Evaluates Bilingual MoT LM (Step 5.3) + Bilingual A1 (Step 5.2) + Frozen Flow/HiFT
in true chunk-by-chunk streaming (`chunk_mode="fast_8z", flow_nfe=6`) across:
  1. English dev200 (n=200): WER, Hard-Text WER, PLR, CAM++, TTFA p50/p90, StreamRTF
  2. Chinese dev_zh200 (n=200, 20 unseen AISHELL-3 spks): Paraformer-zh CER, PLR, F0_r, ST_MAE, CAM++, TTFA, StreamRTF + 10-utt listening pack
  3. Chinese seed-tts-eval test_zh (n=200): Paraformer-zh CER, PLR, CAM++, TTFA, StreamRTF
Writes `wavlm_jobs_stageB1.json` in each eval subdir for blind WavLM-TDNN SIM-o scoring.
"""
from __future__ import annotations

import argparse
import json
import re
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

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS, SR
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.eval_asr_wer import transcribe_batch_faster_whisper
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_zh_q1q2_gate import compare_tone_contours, compute_cer, load_wav_1d, nanmean_round

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
MIMI_DIR = ROOT / "pretrained_models/mimi"
VAE128_CKPT = ROOT / "runs/mimi-vae/mimi-vae-128d-v1/last.pt"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
ZH_DIR = ROOT / "runs/mot-v2-bilingual/data_phase1"
SEED_ZH_DIR = Path("/home/guozhengwei/datasets/seed-tts-eval/zh")


def pct_stats(vals_ms: list[float]) -> dict:
    arr = np.asarray(vals_ms, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean_ms": round(float(arr.mean()), 1),
        "p50_ms": round(float(np.percentile(arr, 50)), 1),
        "p90_ms": round(float(np.percentile(arr, 90)), 1),
        "p95_ms": round(float(np.percentile(arr, 95)), 1),
    }


def norm_en_words(s: str) -> list[str]:
    s = re.sub(r"[^a-z0-9\s\x27]", " ", s.lower())
    return [w for w in s.split() if w]


def compute_en_wer(refs: list[str], hyps: list[str], is_hard: list[bool] | None = None) -> dict:
    tot_err, tot_n = 0, 0
    h_err, h_n = 0, 0
    for idx, (r, h) in enumerate(zip(refs, hyps)):
        rw, hw = norm_en_words(r), norm_en_words(h)
        n, m = len(rw), len(hw)
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            ndp = [i] + [0] * m
            for j in range(1, m + 1):
                cost = 0 if rw[i - 1] == hw[j - 1] else 1
                ndp[j] = min(dp[j] + 1, ndp[j - 1] + 1, dp[j - 1] + cost)
            dp = ndp
        tot_err += dp[m]
        tot_n += n
        if is_hard is not None and is_hard[idx]:
            h_err += dp[m]
            h_n += n
    out = {"wer_pct": round((tot_err / max(1, tot_n)) * 100.0, 2), "n": len(refs)}
    if is_hard is not None and h_n > 0:
        out["hard_wer_pct"] = round((h_err / h_n) * 100.0, 2)
    return out


def transcribe_paraformer_zh(wav_paths: list[str]) -> list[str]:
    from funasr import AutoModel
    model = AutoModel(
        model="iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        disable_update=True,
        device="cuda:0",
    )
    hyps = []
    for p in wav_paths:
        res = model.generate(input=p, batch_size_s=60)
        txt = res[0]["text"] if res and len(res) > 0 else ""
        hyps.append(txt.replace(" ", ""))
    del model
    torch.cuda.empty_cache()
    return hyps


def run_stream_utterance(tts: MoTStreamingTTS, pc, text: str, seed: int, flow_nfe: int = 6, max_frames: int = 200) -> tuple[np.ndarray, float, float, float]:
    chunks = []
    ttfa_ms = None
    t0 = time.perf_counter()
    for ch in tts.synthesize_stream(pc, text, chunk_mode="fast_8z", flow_nfe=flow_nfe, max_frames=max_frames, seed=seed):
        if ttfa_ms is None:
            ttfa_ms = ch.emit_wall_sec * 1000.0
        chunks.append(ch.pcm)
    total_sec = time.perf_counter() - t0
    wav = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.float32)
    dur_sec = len(wav) / float(SR)
    rtf = total_sec / max(1e-6, dur_sec)
    return wav, (ttfa_ms if ttfa_ms is not None else total_sec * 1000.0), rtf, dur_sec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_bilingual_1to1_25k/best.pt")
    ap.add_argument("--adapter-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v2-bilingual/eval_step54_e2e")
    ap.add_argument("--max-en", type=int, default=200)
    ap.add_argument("--max-zh-dev", type=int, default=200)
    ap.add_argument("--max-seed-zh", type=int, default=200)
    ap.add_argument("--flow-nfe", type=int, default=6)
    ap.add_argument("--run-tag", type=str, default="step54")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.max_en = 4
        args.max_zh_dev = 4
        args.max_seed_zh = 4
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    t_all = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tts = MoTStreamingTTS(args.lm_ckpt, args.adapter_ckpt, MODEL_DIR, CV2_DIR, device=device, max_cache_len=512)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()

    # === 1. English dev200 ===
    print(f"=== [1/3] English dev200 (n={args.max_en}, streaming fast_8z, nfe={args.flow_nfe}) ===", flush=True)
    en_dir = args.out_dir / "en_dev200"
    en_dir.mkdir(parents=True, exist_ok=True)
    en_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    en_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    en_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)
    en_mel = torch.load(ROOT / "runs/mot-v1/p0_a0_cv2flow/cache_eval_s3_mel.pt", map_location="cpu", weights_only=True)["dev_mel"]
    en_pairs = en_ds["pairs"][: args.max_en]

    # Warmup CUDA graph
    p0 = en_pairs[0]
    pc0 = tts.prepare_prompt(en_ds["utterances"][p0["prompt_utt_id"]]["text"], en_lats[p0["prompt_utt_id"]], en_mel[p0["prompt_utt_id"]], en_spks[p0["prompt_utt_id"]])
    for _ in range(2):
        _ = run_stream_utterance(tts, pc0, en_ds["utterances"][p0["target_utt_id"]]["text"], seed=42, flow_nfe=args.flow_nfe)

    en_wavs, en_refs, en_hard, en_ttfa, en_rtfs, en_cams, en_plrs, en_jobs = [], [], [], [], [], [], [], []
    for idx, p in enumerate(en_pairs):
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        pc = tts.prepare_prompt(en_ds["utterances"][pu]["text"], en_lats[pu], en_mel[pu], en_spks[pu])
        wav, ttfa_ms, rtf, dur = run_stream_utterance(tts, pc, en_ds["utterances"][tu]["text"], seed=1000 + idx, flow_nfe=args.flow_nfe)
        wp = en_dir / f"{idx:03d}.wav"
        sf.write(str(wp), wav, SR)
        en_wavs.append(str(wp))
        en_refs.append(en_ds["utterances"][tu]["text"])
        en_hard.append(bool(p.get("is_hard_text", False)))
        en_ttfa.append(ttfa_ms)
        en_rtfs.append(rtf)
        en_plrs.append(1.0 if dur >= 15.8 else 0.0)
        ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
        en_cams.append(float(torch.dot(ge, F.normalize(en_spks[pu].float(), dim=-1)).item()))
        en_jobs.append({
            "group": f"en_dev200_{args.run_tag}", "id": p["pair_id"], "pair_idx": idx,
            "tgt_spk": str(en_ds["utterances"][tu].get("speaker_id", tu.split("_")[0])),
            "gen_wav": str(wp), "ref_wav": en_ds["utterances"][pu]["wav_path"], "src_wav": en_ds["utterances"][pu]["wav_path"],
        })
    (en_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(en_jobs, indent=2), encoding="utf-8")

    # === 2. Chinese dev_zh200 ===
    print(f"=== [2/3] Chinese dev_zh200 (n={args.max_zh_dev}, 20 unseen spks, streaming fast_8z, nfe={args.flow_nfe}) ===", flush=True)
    zh_dir = args.out_dir / "zh_dev200"
    zh_dir.mkdir(parents=True, exist_ok=True)
    zh_ds = json.loads((ZH_DIR / "dev_zh200.json").read_text(encoding="utf-8"))
    zh_cache = torch.load(ZH_DIR / "dev_zh200_cache.pt", map_location="cpu", weights_only=False)
    zh_pairs = zh_ds["pairs"][: args.max_zh_dev]
    zh_wavs, zh_refs, zh_ttfa, zh_rtfs, zh_cams, zh_tones, zh_plrs, zh_jobs = [], [], [], [], [], [], [], []
    lp_dir = zh_dir / "listening_pack_e2e_zh"
    lp_dir.mkdir(parents=True, exist_ok=True)
    lp_lines = ["Step 5.4 End-to-End Zero-Shot Chinese Streaming Pack\n"]

    for idx, p in enumerate(zh_pairs):
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = zh_ds["utterances"][pu], zh_ds["utterances"][tu]
        pc = tts.prepare_prompt(putt["text"], zh_cache["z_gt"][pu], zh_cache["mel_80"][pu], zh_cache["spk_192"][pu])
        wav, ttfa_ms, rtf, dur = run_stream_utterance(tts, pc, tutt["text"], seed=2000 + idx, flow_nfe=args.flow_nfe)
        wp = zh_dir / f"{idx:03d}_{tu}.wav"
        sf.write(str(wp), wav, SR)
        zh_wavs.append(str(wp))
        zh_refs.append(tutt["text"])
        zh_ttfa.append(ttfa_ms)
        zh_rtfs.append(rtf)
        zh_plrs.append(1.0 if dur >= 15.8 else 0.0)
        ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
        zh_cams.append(float(torch.dot(ge, F.normalize(zh_cache["spk_192"][pu].float(), dim=-1)).item()))
        gt_np = load_wav_1d(tutt["wav_path"], SR).numpy()
        zh_tones.append(compare_tone_contours(gt_np, wav, SR))
        zh_jobs.append({
            "group": f"zh_dev200_{args.run_tag}", "id": p["pair_id"], "pair_idx": idx,
            "tgt_spk": tutt["speaker_id"], "gen_wav": str(wp),
            "ref_wav": putt["wav_path"], "src_wav": tutt["wav_path"],
        })
        if idx < 10:
            sdir = lp_dir / f"sample_{idx:02d}_{tutt['speaker_id']}"
            sdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(putt["wav_path"], sdir / "0_prompt.wav")
            shutil.copy2(tutt["wav_path"], sdir / "1_gt.wav")
            shutil.copy2(wp, sdir / "2_bilingual_e2e_stream.wav")
            lp_lines.append(f"[{idx:02d} {tutt['speaker_id']}] {tutt['text']}")
    (lp_dir / "manifest.txt").write_text("\n".join(lp_lines), encoding="utf-8")
    (zh_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(zh_jobs, indent=2), encoding="utf-8")

    # === 3. Chinese seed-tts-eval test_zh ===
    print(f"=== [3/3] seed-tts-eval test_zh (n={args.max_seed_zh}, streaming fast_8z, nfe={args.flow_nfe}) ===", flush=True)
    seed_dir = args.out_dir / "seed_tts_zh"
    seed_dir.mkdir(parents=True, exist_ok=True)
    meta_lines = [l.strip() for l in (SEED_ZH_DIR / "meta.lst").read_text(encoding="utf-8").splitlines() if l.strip()]
    meta_lines = meta_lines[: args.max_seed_zh]
    prm_cache = {}
    sd_wavs, sd_refs, sd_ttfa, sd_rtfs, sd_cams, sd_plrs, sd_jobs = [], [], [], [], [], [], []
    for idx, line in enumerate(meta_lines):
        uid, p_text, p_rel, t_text = line.split("|")
        p_wav_path = str(SEED_ZH_DIR / p_rel)
        if p_wav_path not in prm_cache:
            pw = load_wav_1d(p_wav_path, SR)
            pad_n = (1920 - (pw.numel() % 1920)) % 1920
            pw_pad = F.pad(pw, (0, pad_n)) if pad_n > 0 else pw
            with torch.no_grad():
                pz = vae128.encode(pw_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu()
            pmel = extract_cosyvoice2_mel(pw.unsqueeze(0)).squeeze(0).transpose(0, 1).cpu()
            pspk = spk_ext.extract_waveform(pw.unsqueeze(0), SR).float().reshape(-1).cpu()
            prm_cache[p_wav_path] = tts.prepare_prompt(p_text, pz, pmel, pspk)
        pc = prm_cache[p_wav_path]
        wav, ttfa_ms, rtf, dur = run_stream_utterance(tts, pc, t_text, seed=3000 + idx, flow_nfe=args.flow_nfe)
        wp = seed_dir / f"{idx:03d}_{uid}.wav"
        sf.write(str(wp), wav, SR)
        sd_wavs.append(str(wp))
        sd_refs.append(t_text)
        sd_ttfa.append(ttfa_ms)
        sd_rtfs.append(rtf)
        sd_plrs.append(1.0 if dur >= 15.8 else 0.0)
        ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
        sd_cams.append(float(torch.dot(ge, F.normalize(pc.speaker_emb.float().cpu(), dim=-1)).item()))
        sd_jobs.append({
            "group": f"seed_tts_zh_{args.run_tag}", "id": uid, "pair_idx": idx,
            "tgt_spk": uid.split("-")[0], "gen_wav": str(wp),
            "ref_wav": p_wav_path, "src_wav": p_wav_path,
        })
    (seed_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(sd_jobs, indent=2), encoding="utf-8")

    del tts, vae128
    torch.cuda.empty_cache()

    # ASR Scoring
    en_hyps = transcribe_batch_faster_whisper(en_wavs, WHISPER_DIR, WHISPER_PY)
    en_wer = compute_en_wer(en_refs, en_hyps, en_hard)

    all_zh_wavs = zh_wavs + sd_wavs
    all_zh_hyps = transcribe_paraformer_zh(all_zh_wavs)
    zh_hyps = all_zh_hyps[: len(zh_wavs)]
    sd_hyps = all_zh_hyps[len(zh_wavs) :]

    rep = {
        "smoke": args.smoke,
        "run_tag": args.run_tag,
        "flow_nfe": args.flow_nfe,
        "lm_ckpt": str(args.lm_ckpt),
        "adapter_ckpt": str(args.adapter_ckpt),
        "en_dev200": {
            **en_wer,
            "plr_pct": round(float(np.mean(en_plrs) * 100.0), 2),
            "cam_sim": round(float(np.mean(en_cams)), 4),
            "ttfa": pct_stats(en_ttfa),
            "stream_rtf_mean": round(float(np.mean(en_rtfs)), 4),
        },
        "zh_dev200": {
            "n": len(zh_wavs),
            "paraformer_cer_pct": compute_cer(zh_refs, zh_hyps)["cer_pct"],
            "plr_pct": round(float(np.mean(zh_plrs) * 100.0), 2),
            "f0_r": nanmean_round([t["f0_r"] for t in zh_tones], 4),
            "semitone_mae": nanmean_round([t["semitone_mae"] for t in zh_tones], 3),
            "energy_r": nanmean_round([t["energy_r"] for t in zh_tones], 4),
            "cam_sim": round(float(np.mean(zh_cams)), 4),
            "ttfa": pct_stats(zh_ttfa),
            "stream_rtf_mean": round(float(np.mean(zh_rtfs)), 4),
            "sample_hyps": [{"ref": zh_refs[i], "hyp": zh_hyps[i]} for i in range(min(5, len(zh_refs)))],
        },
        "seed_tts_zh": {
            "n": len(sd_wavs),
            "paraformer_cer_pct": compute_cer(sd_refs, sd_hyps)["cer_pct"],
            "plr_pct": round(float(np.mean(sd_plrs) * 100.0), 2),
            "cam_sim": round(float(np.mean(sd_cams)), 4),
            "ttfa": pct_stats(sd_ttfa),
            "stream_rtf_mean": round(float(np.mean(sd_rtfs)), 4),
            "sample_hyps": [{"ref": sd_refs[i], "hyp": sd_hyps[i]} for i in range(min(5, len(sd_refs)))],
        },
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    (args.out_dir / "step54_e2e_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
