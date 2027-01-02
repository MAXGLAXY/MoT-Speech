"""P0 Route A - Step A0-0:
1. Cache S3Token (speech_tokenizer_v2.onnx on GPU) & 80-bin Mel (24kHz) for dev200 and ls_test100_sentcase.
2. Cache REAL 2.1b AR z_hat (StaticCUDAGraphDecoder) for dev200 (cfg=2.0, ns=0.5) & ls100 (cfg=1.5, ns=0.5).
3. Run native frozen CosyVoice2 flow.pt + hift.pt (streaming=True, nfe=10 & nfe=6) on dev200 GT S3Tokens:
   - Measures exact Oracle ceiling (WER, Hard WER, PLR, CAM++ SIM, Flow+HiFT RTF; WavLM run by shell).
   - Prints h_gt vs mel distribution stats directly proving the historical `mu_l1 = |h - mel|` bug.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torchaudio
import whisper

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.cosyvoice2_z128_flow import CosyVoice2Z128FlowBridge
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel, load_cosyvoice2_hift
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
from mot_speech.utils.speaker_utils import CampplusExtractor
from mot_speech.utils.wer_eval import compute_sdi, normalize_wer_text, transcribe_batch_faster_whisper
from tools.bench_compile_rtf import StaticCUDAGraphDecoder, generate_latents_cudagraph

ROOT = Path.home() / "projects/cosyvoice2-speed"
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
WHISPER_DIR = Path("/home/guozhengwei/projects/DiTReducio/checkpoints/eval/faster-whisper-large-v3")
WHISPER_PY = "/home/guozhengwei/projects/DiTReducio/.venv/bin/python"
SR = 24000


def make_s3_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)


def load_wav_mono(path: str | Path, target_sr: int) -> torch.Tensor:
    wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav  # [1, T]


def extract_s3_and_mel(
    utts: dict,
    s3_sess: ort.InferenceSession,
    device: torch.device,
    uids: list[str] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    in0 = s3_sess.get_inputs()[0].name
    in1 = s3_sess.get_inputs()[1].name
    s3_map, mel_map = {}, {}
    target_uids = uids if uids is not None else sorted(utts.keys())
    for uid in target_uids:
        wp = utts[uid]["wav_path"]
        w24 = load_wav_mono(wp, 24000)
        w16 = torchaudio.functional.resample(w24, 24000, 16000)
        if w16.shape[1] > 16000 * 30:
            w16 = w16[:, : 16000 * 30]
        feat = whisper.log_mel_spectrogram(w16, n_mels=128)  # [1, 128, T]
        tok = s3_sess.run(None, {in0: feat.numpy(), in1: np.array([feat.shape[2]], dtype=np.int32)})[0].flatten()
        s3_map[uid] = torch.from_numpy(tok.astype(np.int16))
        with torch.inference_mode():
            mel = extract_cosyvoice2_mel(w24.to(device))[0].transpose(0, 1).cpu().to(torch.float16)  # [T_50, 80]
        mel_map[uid] = mel
    return s3_map, mel_map


def eval_wavs_and_save_summary(
    ds: dict,
    pairs: list[dict],
    wav_paths: list[str],
    durs: list[float],
    ar_secs: list[float],
    dec_secs: list[float],
    spks: dict,
    spk_ext: CampplusExtractor,
    out_dir: Path,
) -> dict:
    hyps = transcribe_batch_faster_whisper(wav_paths, WHISPER_DIR, WHISPER_PY)
    records = []
    tot_s = tot_d = tot_i = tot_n = 0
    h_s = h_d = h_i = h_n = 0
    leak_w = tot_hw = 0
    cam_sims = []
    for i, (p, wp, hyp, dur, ar_s, dec_s) in enumerate(zip(pairs, wav_paths, hyps, durs, ar_secs, dec_secs)):
        pu, tu = ds["utterances"][p["prompt_utt_id"]], ds["utterances"][p["target_utt_id"]]
        ref_txt = tu.get("normalized_text", tu["text"])
        rw = normalize_wer_text(ref_txt).split()
        hw = normalize_wer_text(hyp).split()
        pw = set(normalize_wer_text(pu.get("normalized_text", pu["text"])).split())
        tw = set(rw)
        s, d, ins, nw = compute_sdi(rw, hw)
        tot_s += s; tot_d += d; tot_i += ins; tot_n += nw
        is_hard = bool(tu.get("is_hard_text", False))
        if is_hard:
            h_s += s; h_d += d; h_i += ins; h_n += nw
        tot_hw += len(hw)
        leak_w += sum(1 for w in hw if w in pw and w not in tw)

        w_out, _ = torchaudio.load(wp)
        p_spk = torch.nn.functional.normalize(spks[p["prompt_utt_id"]].float(), dim=-1)
        g_spk = torch.nn.functional.normalize(spk_ext.extract_waveform(w_out, SR).float(), dim=-1)
        cam_sim = float(torch.dot(p_spk, g_spk).item())
        cam_sims.append(cam_sim)
        records.append({
            "pair_index": i,
            "pair_id": p["pair_id"],
            "n_words": nw, "S": s, "D": d, "I": ins,
            "wer": (s + d + ins) / max(1, nw),
            "ref": ref_txt, "hyp": hyp,
            "sim": cam_sim, "duration_sec": dur,
            "ar_sec": ar_s, "dec_sec": dec_s,
            "total_sec": ar_s + dec_s,
            "rtf": (ar_s + dec_s) / max(1e-6, dur),
            "is_hard_text": is_hard,
        })

    tot_dur = max(1e-6, sum(durs))
    overall = {
        "count": len(pairs),
        "wer": (tot_s + tot_d + tot_i) / max(1, tot_n),
        "S": tot_s, "D": tot_d, "I": tot_i, "N": tot_n,
        "plr_pct": round(leak_w / max(1, tot_hw) * 100.0, 4),
        "sim": float(np.mean(cam_sims)),
        "ar_rtf": float(sum(ar_secs) / tot_dur),
        "dec_rtf": float(sum(dec_secs) / tot_dur),
        "total_rtf": float((sum(ar_secs) + sum(dec_secs)) / tot_dur),
    }
    hard_text = {
        "count": sum(1 for r in records if r["is_hard_text"]),
        "wer": (h_s + h_d + h_i) / max(1, h_n) if h_n > 0 else 0.0,
        "S": h_s, "D": h_d, "I": h_i, "N": h_n,
    }
    summary = {"overall": overall, "hard_text": hard_text, "records": records}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-dev", type=int, default=200)
    ap.add_argument("--max-ls", type=int, default=100)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dev_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    ls_ds = json.loads((BENCH_DIR / "ls_test100_sentcase.json").read_text(encoding="utf-8"))
    dev_pairs = dev_ds["pairs"][: args.max_dev]
    ls_pairs = ls_ds["pairs"][: args.max_ls]

    # 1. Cache S3Token & 80-bin Mel for dev200 + ls100
    s3_mel_path = args.out_dir / "cache_eval_s3_mel.pt"
    if s3_mel_path.exists():
        eval_cache = torch.load(s3_mel_path, map_location="cpu", weights_only=True)
        n_dev_s3 = len(eval_cache["dev_s3"])
        n_ls_s3 = len(eval_cache["ls_s3"])
        print(f"[A0-0] Loaded cached S3+Mel ({n_dev_s3} dev, {n_ls_s3} ls)", flush=True)
    else:
        print("[A0-0 1/3] Extracting S3Token (GPU) & 80-bin Mel for dev200 + ls100...", flush=True)
        s3_sess = make_s3_session(CV2_DIR / "speech_tokenizer_v2.onnx")
        dev_uids = sorted({p["prompt_utt_id"] for p in dev_pairs} | {p["target_utt_id"] for p in dev_pairs})
        ls_uids = sorted({p["prompt_utt_id"] for p in ls_pairs} | {p["target_utt_id"] for p in ls_pairs})
        dev_s3, dev_mel = extract_s3_and_mel(dev_ds["utterances"], s3_sess, device, dev_uids)
        ls_s3, ls_mel = extract_s3_and_mel(ls_ds["utterances"], s3_sess, device, ls_uids)
        eval_cache = {"dev_s3": dev_s3, "dev_mel": dev_mel, "ls_s3": ls_s3, "ls_mel": ls_mel}
        torch.save(eval_cache, s3_mel_path)
        del s3_sess
        print(f"[A0-0] Cached S3+Mel in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Cache REAL 2.1b AR z_hat via StaticCUDAGraphDecoder (exact 0.0 diff vs eager)
    zhat_path = args.out_dir / "cache_eval_21b_zhat.pt"
    if zhat_path.exists():
        print("[A0-0] Loaded cached 2.1b AR z_hat", flush=True)
    else:
        print("[A0-0 2/3] Generating & caching 2.1b AR z_hat via StaticCUDAGraphDecoder...", flush=True)
        model, tok = load_mot_lm_from_ckpt(args.lm_ckpt, MODEL_DIR, str(device), "fp32")
        cg_dec = StaticCUDAGraphDecoder(model.speech_decoder, max_cache_len=1024, device=device, dtype=torch.float32)

        def run_split(ds: dict, pairs: list[dict], lat_pt: Path, spk_pt: Path, cfg: float) -> dict:
            lats = torch.load(lat_pt, map_location="cpu", weights_only=True)["latents"]
            spks = torch.load(spk_pt, map_location="cpu", weights_only=True)
            out = {"z_hat": {}, "ar_sec": {}, "reason": {}}
            p0 = pairs[0]
            c0, u0 = tokenize_text_pair(tok, ds["utterances"][p0["prompt_utt_id"]]["text"], ds["utterances"][p0["target_utt_id"]]["text"], device)
            _ = generate_latents_cudagraph(
                model, cg_dec, c0, u0, lats[p0["prompt_utt_id"]].to(device=device, dtype=torch.float32),
                speaker_emb=spks[p0["prompt_utt_id"]].to(device=device, dtype=torch.float32),
                min_frames=4, max_frames=200, cfg_scale=cfg, nfe=4, noise_scale=0.5, sway_coef=-0.5,
                generator=torch.Generator(device=device).manual_seed(42),
            )
            torch.cuda.synchronize()
            for i, p in enumerate(pairs):
                pu, tu = ds["utterances"][p["prompt_utt_id"]], ds["utterances"][p["target_utt_id"]]
                cid, uid = tokenize_text_pair(tok, pu["text"], tu["text"], device)
                pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                cond_tot = int(cid.shape[-1]) + int(pz.shape[0]) + 4
                safe_max = max(32, min(200, 1024 - cond_tot - 4))
                gen = torch.Generator(device=device).manual_seed(42 + i)
                torch.cuda.synchronize()
                ts = time.perf_counter()
                gz, reason, _ = generate_latents_cudagraph(
                    model, cg_dec, cid, uid, pz, speaker_emb=spk,
                    min_frames=4, max_frames=safe_max, cfg_scale=cfg, nfe=4, noise_scale=0.5, sway_coef=-0.5, generator=gen,
                )
                torch.cuda.synchronize()
                out["z_hat"][p["pair_id"]] = gz.cpu().to(torch.float16)
                out["ar_sec"][p["pair_id"]] = float(time.perf_counter() - ts)
                out["reason"][p["pair_id"]] = reason
            return out

        dev_zh = run_split(dev_ds, dev_pairs, BENCH_DIR / "latents_dev200_128d.pt", BENCH_DIR / "spk_dev200.pt", cfg=2.0)
        ls_zh = run_split(ls_ds, ls_pairs, BENCH_DIR / "latents_ls_test100_128d.pt", BENCH_DIR / "spk_ls_test100.pt", cfg=1.5)
        torch.save({"dev": dev_zh, "ls": ls_zh}, zhat_path)
        del cg_dec, model
        torch.cuda.empty_cache()
        print(f"[A0-0] Cached 2.1b AR z_hat in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. Run Oracle frozen CosyVoice2 flow.pt + hift.pt (nfe=10 & nfe=6) + h_gt vs mel stats
    print("[A0-0 3/3] Running Oracle CosyVoice2 flow.pt + hift.pt on dev200 GT S3Tokens...", flush=True)
    bridge = CosyVoice2Z128FlowBridge.from_pretrained(CV2_DIR, device=device, freeze_all_flow=True).eval()
    hift = load_cosyvoice2_hift(CV2_DIR / "hift.pt", device)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    dev_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)

    oracle_report = {}
    h_vals, mel_vals, l1_diffs = [], [], []
    for nfe in (10, 6):
        sub_dir = args.out_dir / f"oracle_s3_nfe{nfe}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        wav_paths, durs, dec_secs = [], [], []
        p0 = dev_pairs[0]
        _ = bridge.inference_oracle_s3(
            eval_cache["dev_s3"][p0["target_utt_id"]].long().unsqueeze(0).to(device),
            eval_cache["dev_s3"][p0["prompt_utt_id"]].long().unsqueeze(0).to(device),
            eval_cache["dev_mel"][p0["prompt_utt_id"]].float().unsqueeze(0).to(device),
            dev_spks[p0["prompt_utt_id"]].float().unsqueeze(0).to(device),
            n_timesteps=nfe, streaming=True,
        )
        torch.cuda.synchronize()
        for i, p in enumerate(dev_pairs):
            pu_id, tu_id = p["prompt_utt_id"], p["target_utt_id"]
            p_s3 = eval_cache["dev_s3"][pu_id].long().unsqueeze(0).to(device)
            t_s3 = eval_cache["dev_s3"][tu_id].long().unsqueeze(0).to(device)
            p_mel = eval_cache["dev_mel"][pu_id].float().unsqueeze(0).to(device)
            t_mel = eval_cache["dev_mel"][tu_id].float().unsqueeze(0).to(device)
            spk = dev_spks[pu_id].float().unsqueeze(0).to(device)

            torch.cuda.synchronize()
            ts = time.perf_counter()
            gen_mel, h_full = bridge.inference_oracle_s3(t_s3, p_s3, p_mel, spk, n_timesteps=nfe, streaming=True)
            wav_rec, _ = hift.inference(speech_feat=gen_mel)
            torch.cuda.synchronize()
            dec_s = float(time.perf_counter() - ts)

            if nfe == 10 and i < 40:
                lp = min(p_s3.shape[1], p_mel.shape[1] // 2) * 2
                h_tgt = h_full[0, lp:]
                L = min(h_tgt.shape[0], t_mel.shape[1])
                h_vals.append(h_tgt[:L].cpu())
                mel_vals.append(t_mel[0, :L].cpu())
                l1_diffs.append(float((h_tgt[:L] - t_mel[0, :L]).abs().mean().item()))

            y = wav_rec[0].clamp(-1.0, 1.0).cpu().float().numpy()
            wp = sub_dir / f"{i:03d}.wav"
            sf.write(str(wp), y, SR, subtype="PCM_16")
            wav_paths.append(str(wp))
            durs.append(len(y) / SR)
            dec_secs.append(dec_s)

        summ = eval_wavs_and_save_summary(
            dev_ds, dev_pairs, wav_paths, durs, [0.0] * len(dev_pairs), dec_secs, dev_spks, spk_ext, sub_dir
        )
        oracle_report[f"oracle_nfe{nfe}"] = {"overall": summ["overall"], "hard_text": summ["hard_text"]}
        ov = summ["overall"]
        wer_pct = ov["wer"] * 100.0
        hwer_pct = summ["hard_text"]["wer"] * 100.0
        plr_pct = ov["plr_pct"]
        cam = ov["sim"]
        drtf = ov["dec_rtf"]
        print(
            f"[A0-0 Oracle nfe={nfe}] WER={wer_pct:.2f}% | Hard={hwer_pct:.2f}% "
            f"| PLR={plr_pct:.3f}% | CAM++={cam:.4f} | Flow+HiFT RTF={drtf:.4f}",
            flush=True,
        )

    h_cat = torch.cat(h_vals, dim=0)
    m_cat = torch.cat(mel_vals, dim=0)
    oracle_report["h_gt_vs_mel_proof"] = {
        "h_gt_mean": round(float(h_cat.mean().item()), 4),
        "h_gt_std": round(float(h_cat.std().item()), 4),
        "h_gt_min": round(float(h_cat.min().item()), 4),
        "h_gt_max": round(float(h_cat.max().item()), 4),
        "mel_mean": round(float(m_cat.mean().item()), 4),
        "mel_std": round(float(m_cat.std().item()), 4),
        "mel_min": round(float(m_cat.min().item()), 4),
        "mel_max": round(float(m_cat.max().item()), 4),
        "mean_abs_diff_h_vs_mel": round(float(np.mean(l1_diffs)), 4),
    }
    oracle_report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (args.out_dir / "a0_0_oracle_stats.json").write_text(json.dumps(oracle_report, indent=2), encoding="utf-8")
    print("[A0-0 h_gt vs mel proof]", json.dumps(oracle_report["h_gt_vs_mel_proof"], indent=2), flush=True)


if __name__ == "__main__":
    main()
