"""Phase 6 Step #2: Controlled Prompt-Trim Causal Mechanism & Quality Gate.

Part A (Causal Intervention & LM vs Flow Path Disentanglement, n=10 ZH + n=10 EN):
  - A_orig:        Untrimmed prompt -> LM + Flow
  - B_add400ms:    +0.40s digital leading silence on prompt -> LM + Flow
  - C_trim:        Trimmed prompt (lead->0ms, trail->80ms, 10ms fade) -> LM + Flow
  - D_lmA_flowC:   LM uses Untrimmed prompt (A), Flow renders with Trimmed prompt (C)
  - E_lmC_flowA:   LM uses Trimmed prompt (C), Flow renders with Untrimmed prompt (A)

Part B (Paired Quality, Audible TTFA & Similarity Gate, sealed_test_zh n=50 + sealed_test300_en n=50):
  Compare A_orig vs C_trim on:
    - lead_sil_ms, trail_sil_ms (-45 dB, 20 ms frame)
    - TTFA_chunk_ms vs TTFA_audible_ms (first chunk containing > -45 dB frame)
    - StreamRTF, Paraformer CER / Whisper WER, CAM++ SIM
    - Writes wavlm_jobs_stageB1.json for blind WavLM-TDNN paired bootstrap.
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

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS, PromptCache, SR, tokenize_text_pair
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.eval_asr_wer import transcribe_batch_faster_whisper
from tools.eval_paired_bootstrap_wavlm import paired_boot
from tools.eval_step54_bilingual_e2e import compute_en_wer, pct_stats, transcribe_paraformer_zh
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_zh_q1q2_gate import compute_cer, load_wav_1d

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
MIMI_DIR = ROOT / "pretrained_models/mimi"
VAE128_CKPT = ROOT / "runs/mimi-vae/mimi-vae-128d-v1/last.pt"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
SEALED_ZH_JSON = ROOT / "runs/mot-v2-bilingual/data_phase2/sealed_test_zh.json"


def trim_prompt_wav(pw: torch.Tensor, *, lead_keep_ms: float = 0.0, trail_keep_ms: float = 80.0, fade_ms: float = 10.0, db_thresh: float = -45.0) -> torch.Tensor:
    arr = pw.detach().cpu().float().numpy()
    frm = int(0.02 * SR)
    n = len(arr) // frm
    if n <= 2:
        return pw
    rms = np.sqrt(np.mean(arr[: n * frm].reshape(n, frm) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-9)
    act = np.where(db > db_thresh)[0]
    if len(act) == 0:
        return pw
    s_idx = max(0, act[0] * frm - int(lead_keep_ms * SR / 1000.0))
    e_idx = min(len(arr), (act[-1] + 1) * frm + int(trail_keep_ms * SR / 1000.0))
    if e_idx - s_idx < int(0.5 * SR):
        return pw
    out = arr[s_idx:e_idx].copy()
    nf = min(int(fade_ms * SR / 1000.0), len(out) // 6)
    if nf > 1:
        ramp = np.linspace(0.0, 1.0, nf, dtype=np.float32)
        out[:nf] *= ramp
        out[-nf:] *= ramp[::-1]
    return torch.from_numpy(out).float()


def edge_silence_ms(wav: np.ndarray, db_thresh: float = -45.0) -> tuple[float, float]:
    frm = int(0.02 * SR)
    n = len(wav) // frm
    if n == 0:
        return 0.0, 0.0
    rms = np.sqrt(np.mean(wav[: n * frm].reshape(n, frm) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-9)
    act = np.where(db > db_thresh)[0]
    if len(act) == 0:
        return round(1000.0 * len(wav) / SR, 1), 0.0
    return round(act[0] * 20.0, 1), round((n - 1 - act[-1]) * 20.0, 1)


def first_active_offset_ms(pcm: np.ndarray, db_thresh: float = -45.0) -> float | None:
    frm = int(0.02 * SR)
    n = len(pcm) // frm
    if n == 0:
        return None
    rms = np.sqrt(np.mean(pcm[: n * frm].reshape(n, frm) ** 2, axis=1) + 1e-12)
    act = np.where(20.0 * np.log10(rms + 1e-9) > db_thresh)[0]
    if len(act) == 0:
        return None
    return float(act[0] * 20.0)


def encode_prompt_cache(
    tts: MoTStreamingTTS,
    vae128,
    spk_ext: CampplusExtractor,
    device: torch.device,
    p_text: str,
    pw: torch.Tensor,
) -> PromptCache:
    pad_n = (1920 - (pw.numel() % 1920)) % 1920
    pw_pad = F.pad(pw, (0, pad_n)) if pad_n > 0 else pw
    with torch.no_grad():
        pz = vae128.encode(pw_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu()
    pmel = extract_cosyvoice2_mel(pw.unsqueeze(0)).squeeze(0).transpose(0, 1).cpu()
    pspk = spk_ext.extract_waveform(pw.unsqueeze(0), SR).float().reshape(-1).cpu()
    return tts.prepare_prompt(p_text, pz, pmel, pspk)


def run_stream_with_audible(
    tts: MoTStreamingTTS,
    pc_lm: PromptCache,
    text: str,
    *,
    seed: int,
    flow_nfe: int,
    pc_flow: PromptCache | None = None,
) -> tuple[np.ndarray, float, float, float, float]:
    """Streaming synthesis supporting decoupled LM prompt vs Flow prompt and measuring TTFA_chunk vs TTFA_audible."""
    chunks = []
    ttfa_chunk_ms = None
    ttfa_audible_ms = None
    t0 = time.perf_counter()
    if pc_flow is None:
        cum_audio_ms = 0.0
        for ch in tts.synthesize_stream(pc_lm, text, chunk_mode="fast_8z", flow_nfe=flow_nfe, seed=seed):
            if ttfa_chunk_ms is None:
                ttfa_chunk_ms = ch.emit_wall_sec * 1000.0
            if ttfa_audible_ms is None:
                off_ms = first_active_offset_ms(ch.pcm)
                if off_ms is not None:
                    # Ear time = chunk arrival + speech offset within that chunk (or stream playback time if already buffered)
                    ttfa_audible_ms = ch.emit_wall_sec * 1000.0 + off_ms
            cum_audio_ms += 1000.0 * len(ch.pcm) / float(SR)
            chunks.append(ch.pcm)
        wav = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.float32)
        tot = time.perf_counter() - t0
    else:
        # Cross-path disentanglement: generate z_hat conditioned on pc_lm, then stream-render with pc_flow
        gen = torch.Generator(device=tts.device).manual_seed(seed)
        cid, uid = tokenize_text_pair(tts.tok, pc_lm.prompt_text, text, tts.device)
        tts.lm.set_text_lora_enabled(True)
        gz, _, _ = tts.lm.generate_latents(
            cid, uid, pc_lm.prompt_z, speaker_emb=pc_lm.speaker_emb,
            min_frames=4, max_frames=200, stop_threshold=0.5, cfg_scale=2.0,
            nfe=4, noise_scale=0.5, sway_coef=-0.5, generator=gen,
        )
        wav, _, _ = tts.render_from_zhat_stream(pc_flow, gz, chunk_mode="fast_8z", n_timesteps=flow_nfe)
        tot = time.perf_counter() - t0
        ttfa_chunk_ms = tot * 1000.0
        ttfa_audible_ms = tot * 1000.0
    dur = len(wav) / float(SR)
    rtf = tot / max(1e-6, dur)
    return wav, (ttfa_chunk_ms or tot * 1000.0), (ttfa_audible_ms or tot * 1000.0), rtf, dur


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt")
    ap.add_argument("--adapter-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v2-bilingual/eval_phase6_prompt_trim")
    ap.add_argument("--n-mech", type=int, default=10)
    ap.add_argument("--n-gate", type=int, default=50)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_mech = 2
        args.n_gate = 4
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tts = MoTStreamingTTS(args.lm_ckpt, args.adapter_ckpt, MODEL_DIR, CV2_DIR, device=device, max_cache_len=768)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()

    sz_ds = json.loads(SEALED_ZH_JSON.read_text(encoding="utf-8"))
    t3_ds = json.loads((BENCH_DIR / "test300.json").read_text(encoding="utf-8"))

    # Warmup
    p0 = sz_ds["pairs"][0]
    pw0 = load_wav_1d(sz_ds["utterances"][p0["prompt_utt_id"]]["wav_path"], SR)
    pc0 = encode_prompt_cache(tts, vae128, spk_ext, device, sz_ds["utterances"][p0["prompt_utt_id"]]["text"], pw0)
    for _ in range(2):
        _ = run_stream_with_audible(tts, pc0, sz_ds["utterances"][p0["target_utt_id"]]["text"], seed=42, flow_nfe=4)

    # =========================================================================
    # Part A: 5-Arm Causal Mechanism & Path Disentanglement
    # =========================================================================
    print(f"=== [Part A] 5-Arm Causal Intervention (n={args.n_mech} ZH + n={args.n_mech} EN) ===", flush=True)
    mech_rows = {"zh": [], "en": []}
    for lang, ds, nfe in [("zh", sz_ds, 4), ("en", t3_ds, 6)]:
        for idx, p in enumerate(ds["pairs"][: args.n_mech]):
            putt, tutt = ds["utterances"][p["prompt_utt_id"]], ds["utterances"][p["target_utt_id"]]
            pw_orig = load_wav_1d(putt["wav_path"], SR)
            pw_add = torch.cat([torch.zeros(int(0.40 * SR), dtype=torch.float32), pw_orig], dim=0)
            pw_trim = trim_prompt_wav(pw_orig, lead_keep_ms=0.0, trail_keep_ms=80.0, fade_ms=10.0)

            pc_A = encode_prompt_cache(tts, vae128, spk_ext, device, putt["text"], pw_orig)
            pc_B = encode_prompt_cache(tts, vae128, spk_ext, device, putt["text"], pw_add)
            pc_C = encode_prompt_cache(tts, vae128, spk_ext, device, putt["text"], pw_trim)

            pl_A, pt_A = edge_silence_ms(pw_orig.numpy())
            pl_C, pt_C = edge_silence_ms(pw_trim.numpy())

            wA, *_ = run_stream_with_audible(tts, pc_A, tutt["text"], seed=9000 + idx, flow_nfe=nfe)
            wB, *_ = run_stream_with_audible(tts, pc_B, tutt["text"], seed=9000 + idx, flow_nfe=nfe)
            wC, *_ = run_stream_with_audible(tts, pc_C, tutt["text"], seed=9000 + idx, flow_nfe=nfe)
            wD, *_ = run_stream_with_audible(tts, pc_A, tutt["text"], seed=9000 + idx, flow_nfe=nfe, pc_flow=pc_C)
            wE, *_ = run_stream_with_audible(tts, pc_C, tutt["text"], seed=9000 + idx, flow_nfe=nfe, pc_flow=pc_A)

            mech_rows[lang].append({
                "prompt_orig_sil": [pl_A, pt_A],
                "prompt_trim_sil": [pl_C, pt_C],
                "A_orig": edge_silence_ms(wA),
                "B_add400ms": edge_silence_ms(wB),
                "C_trim": edge_silence_ms(wC),
                "D_lmA_flowC": edge_silence_ms(wD),
                "E_lmC_flowA": edge_silence_ms(wE),
            })

    mech_summary = {}
    for lang in ["zh", "en"]:
        rows = mech_rows[lang]
        mech_summary[lang] = {
            k: [round(float(np.mean([r[k][0] for r in rows])), 1), round(float(np.mean([r[k][1] for r in rows])), 1)]
            for k in ["prompt_orig_sil", "prompt_trim_sil", "A_orig", "B_add400ms", "C_trim", "D_lmA_flowC", "E_lmC_flowA"]
        }
    print("Part A Means [lead_ms, trail_ms]:", json.dumps(mech_summary, indent=2), flush=True)

    # =========================================================================
    # Part B: Paired Gate (sealed_test_zh n=50 + sealed_test300_en n=50)
    # =========================================================================
    print(f"=== [Part B] Paired Gate (sealed_zh n={args.n_gate}, test300_en n={args.n_gate}) ===", flush=True)
    gate_data = {}
    wavs_zh_all, refs_zh_all = [], []
    wavs_en_all, refs_en_all = [], []
    jobs_all = []

    for lang, ds, nfe in [("zh", sz_ds, 4), ("en", t3_ds, 6)]:
        sub_dir = args.out_dir / f"gate_{lang}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        prm_orig_cache, prm_trim_cache = {}, {}
        arms = {"orig": [], "trim": []}
        for idx, p in enumerate(ds["pairs"][: args.n_gate]):
            pu, tu = p["prompt_utt_id"], p["target_utt_id"]
            putt, tutt = ds["utterances"][pu], ds["utterances"][tu]
            if pu not in prm_orig_cache:
                pw_orig = load_wav_1d(putt["wav_path"], SR)
                pw_trim = trim_prompt_wav(pw_orig, lead_keep_ms=0.0, trail_keep_ms=80.0, fade_ms=10.0)
                prm_orig_cache[pu] = encode_prompt_cache(tts, vae128, spk_ext, device, putt["text"], pw_orig)
                prm_trim_cache[pu] = encode_prompt_cache(tts, vae128, spk_ext, device, putt["text"], pw_trim)
                orig_emb = F.normalize(prm_orig_cache[pu].speaker_emb.float().cpu(), dim=-1)
                prm_orig_cache[pu]._orig_emb = orig_emb
                prm_trim_cache[pu]._orig_emb = orig_emb

            for arm_name, prm_cache in [("orig", prm_orig_cache), ("trim", prm_trim_cache)]:
                pc = prm_cache[pu]
                wav, tc_ms, ta_ms, rtf, dur = run_stream_with_audible(tts, pc, tutt["text"], seed=9500 + idx, flow_nfe=nfe)
                wp = sub_dir / f"{arm_name}_{idx:04d}.wav"
                sf.write(str(wp), wav, SR)
                ls, ts = edge_silence_ms(wav)
                ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
                cam = float(torch.dot(ge, pc._orig_emb).item())
                arms[arm_name].append({
                    "wav": str(wp), "ref": tutt["text"], "lead_ms": ls, "trail_ms": ts,
                    "ttfa_chunk_ms": tc_ms, "ttfa_audible_ms": ta_ms, "rtf": rtf, "dur": dur, "cam": cam,
                })
                if lang == "zh":
                    wavs_zh_all.append(str(wp)); refs_zh_all.append(tutt["text"])
                else:
                    wavs_en_all.append(str(wp)); refs_en_all.append(tutt["text"])
                jobs_all.append({
                    "group": f"gate_{lang}_{arm_name}", "id": p["pair_id"], "pair_idx": idx,
                    "tgt_spk": str(tutt.get("speaker_id", tu.split("_")[0])),
                    "gen_wav": str(wp), "ref_wav": putt["wav_path"], "src_wav": putt["wav_path"],
                })
        gate_data[lang] = arms

    (args.out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(jobs_all, indent=2), encoding="utf-8")

    del tts, vae128
    torch.cuda.empty_cache()

    zh_hyps = transcribe_paraformer_zh(wavs_zh_all)
    en_hyps = transcribe_batch_faster_whisper(wavs_en_all, WHISPER_DIR, WHISPER_PY)

    # Split interleaved orig/trim hyps (loop ran orig then trim per idx)
    gate_summary = {}
    for lang, hyps_all, is_zh in [("zh", zh_hyps, True), ("en", en_hyps, False)]:
        arms = gate_data[lang]
        res_lang = {}
        for arm_i, arm_name in enumerate(["orig", "trim"]):
            rows = arms[arm_name]
            hyps = hyps_all[arm_i::2]
            refs = [r["ref"] for r in rows]
            asr = compute_cer(refs, hyps)["cer_pct"] if is_zh else compute_en_wer(refs, hyps)["wer_pct"]
            res_lang[arm_name] = {
                "n": len(rows),
                "asr_err_pct": asr,
                "lead_sil_ms_mean": round(float(np.mean([r["lead_ms"] for r in rows])), 1),
                "trail_sil_ms_mean": round(float(np.mean([r["trail_ms"] for r in rows])), 1),
                "ttfa_chunk_p50_ms": round(float(np.percentile([r["ttfa_chunk_ms"] for r in rows], 50)), 1),
                "ttfa_audible_p50_ms": round(float(np.percentile([r["ttfa_audible_ms"] for r in rows], 50)), 1),
                "ttfa_audible_mean_ms": round(float(np.mean([r["ttfa_audible_ms"] for r in rows])), 1),
                "stream_rtf_mean": round(float(np.mean([r["rtf"] for r in rows])), 4),
                "cam_sim_mean": round(float(np.mean([r["cam"] for r in rows])), 4),
            }
        # Paired bootstrap for CAM++
        c_o = np.array([r["cam"] for r in arms["orig"]], dtype=np.float64)
        c_t = np.array([r["cam"] for r in arms["trim"]], dtype=np.float64)
        dc, cic, pvc = paired_boot(c_o, c_t, n_boot=5000, seed=42)
        res_lang["cam_boot_trim_minus_orig"] = {"d": round(float(dc), 4), "ci95": [round(float(cic[0]), 4), round(float(cic[1]), 4)], "p": round(float(pvc), 4)}
        gate_summary[lang] = res_lang

    rep = {"smoke": args.smoke, "part_a_mechanism": mech_summary, "part_b_gate": gate_summary}
    (args.out_dir / "phase6_prompt_trim_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
