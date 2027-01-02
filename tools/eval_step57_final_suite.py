"""Step 5.7: Final Bilingual Comprehensive Evaluation Suite.

Evaluates the final Bilingual MoT system (Step 5.6 best.pt + Step 5.2 A1 best.pt) across:
  1. seed-tts-eval test_zh FULL (n=2020, nfe=4)
  2. seed-tts-eval test_zh-hard (n=400, nfe=4)
  3. seed-tts-eval test_en FULL (n=1088, nfe=6)
  4. sealed_test_zh (n=240 across 24 never-seen AISHELL-3 speakers, nfe=4)
  5. sealed test300 EN (n=300, nfe=6)
  6. Bilingual Think-and-Speak Demo (LoRA-OFF text -> clause-interleaved LoRA-ON streaming speech)
Writes wavlm_jobs_stageB1.json per subset for blind WavLM-TDNN SIM-o scoring.
"""
from __future__ import annotations

import argparse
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
from tools.eval_asr_wer import transcribe_batch_faster_whisper
from tools.eval_step54_bilingual_e2e import (
    compute_en_wer, pct_stats, run_stream_utterance, transcribe_paraformer_zh,
)
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_zh_q1q2_gate import compute_cer, load_wav_1d

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
MIMI_DIR = ROOT / "pretrained_models/mimi"
VAE128_CKPT = ROOT / "runs/mimi-vae/mimi-vae-128d-v1/last.pt"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
SEED_DIR = Path("/home/guozhengwei/datasets/seed-tts-eval")
SEALED_ZH_JSON = ROOT / "runs/mot-v2-bilingual/data_phase2/sealed_test_zh.json"


def eval_seed_split(
    name: str,
    meta_path: Path,
    base_dir: Path,
    lang: str,
    flow_nfe: int,
    tts: MoTStreamingTTS,
    vae128,
    spk_ext: CampplusExtractor,
    device: torch.device,
    out_dir: Path,
    max_n: int,
    max_frames: int = 200,
) -> tuple[dict, list[str], list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [l.strip() for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_n > 0:
        lines = lines[:max_n]
    trunc_sec = (max_frames / 12.5) - 0.2
    prm_cache = {}
    wavs, refs, ttfas, rtfs, cams, plrs, jobs = [], [], [], [], [], [], []
    for idx, line in enumerate(lines):
        uid, p_text, p_rel, t_text = line.split("|")
        p_wav_path = str(base_dir / p_rel)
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
        wav, ttfa_ms, rtf, dur = run_stream_utterance(tts, pc, t_text, seed=4000 + idx, flow_nfe=flow_nfe, max_frames=max_frames)
        wp = out_dir / f"{idx:04d}.wav"
        sf.write(str(wp), wav, SR)
        wavs.append(str(wp))
        refs.append(t_text)
        ttfas.append(ttfa_ms)
        rtfs.append(rtf)
        plrs.append(1.0 if dur >= trunc_sec else 0.0)
        ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
        cams.append(float(torch.dot(ge, F.normalize(pc.speaker_emb.float().cpu(), dim=-1)).item()))
        jobs.append({
            "group": name, "id": uid, "pair_idx": idx,
            "tgt_spk": uid.split("-")[0], "gen_wav": str(wp),
            "ref_wav": p_wav_path, "src_wav": p_wav_path,
        })
        if (idx + 1) % 250 == 0:
            print(f"  [{name}] {idx+1}/{len(lines)} done", flush=True)
    (out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    trunc_pct = round(float(np.mean(plrs) * 100.0), 2)
    meta = {
        "n": len(wavs), "flow_nfe": flow_nfe, "max_frames": max_frames,
        "plr_pct": trunc_pct, "trunc_rate_pct": trunc_pct,
        "cam_sim": round(float(np.mean(cams)), 4), "ttfa": pct_stats(ttfas),
        "stream_rtf_mean": round(float(np.mean(rtfs)), 4),
    }
    return meta, wavs, refs


def _is_clause_boundary(buf: str, lang: str) -> bool:
    s = buf.strip()
    if not s:
        return False
    if s[-1] in "。！？!?":
        return True
    if s[-1] == "." and len(s) >= 12 and not s[-2].isdigit():
        return True
    min_comma_chars = 12 if lang == "zh" else 28
    if s[-1] in "，,;；" and len(s) >= min_comma_chars:
        return True
    return False


def run_think_and_speak(tts: MoTStreamingTTS, pc_en, pc_zh, out_dir: Path) -> list[dict]:
    """Demonstrates Goal 5: KV-cached LoRA-OFF LLM reasoning interleaved online with LoRA-ON streaming speech."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [
        ("zh", pc_zh, "请用两句简洁的话解释为什么流式语音合成需要因果卷积。"),
        ("en", pc_en, "Explain in two short sentences why preserving frozen LLM weights matters."),
        ("zh", pc_zh, "请用两句话向用户汇报本次中英文双语语音模型的测试结果。"),
    ]
    results = []
    for idx, (lang, pc, user_q) in enumerate(prompts):
        nfe = 4 if lang == "zh" else 6
        chat = [{"role": "user", "content": user_q}]
        inp = tts.tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        ids = tts.tok(inp, return_tensors="pt").input_ids.to(tts.device)

        # Online KV-cached LoRA-OFF decode -> trigger LoRA-ON streaming TTS at every clause boundary
        clauses: list[str] = []
        wavs_c: list[np.ndarray] = []
        gen_ids: list[int] = []
        emitted_len = 0
        total_llm_sec = 0.0
        first_clause_llm_sec: float | None = None
        first_clause_ttfa_ms: float | None = None
        query_to_first_audio_sec: float | None = None

        t_query = time.perf_counter()
        past_kv = None
        next_in = ids
        with torch.no_grad():
            for _ in range(80):
                tts.lm.set_text_lora_enabled(False)
                t_step = time.perf_counter()
                out = tts.lm.text_decoder(input_ids=next_in, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                h = out.last_hidden_state[:, -1, :]
                logits = F.linear(h, tts.lm.text_decoder.embed_tokens.weight)
                nxt = int(logits.argmax(dim=-1).item())
                if tts.device.type == "cuda":
                    torch.cuda.synchronize(tts.device)
                total_llm_sec += time.perf_counter() - t_step
                if nxt == tts.tok.eos_token_id:
                    break
                gen_ids.append(nxt)
                next_in = torch.tensor([[nxt]], device=tts.device, dtype=torch.long)
                cur_full = tts.tok.decode(gen_ids, skip_special_tokens=True)
                pending = cur_full[emitted_len:]
                if _is_clause_boundary(pending, lang):
                    cl = pending.strip()
                    emitted_len = len(cur_full)
                    if first_clause_llm_sec is None:
                        first_clause_llm_sec = total_llm_sec
                    tts.lm.set_text_lora_enabled(True)
                    w, ttfa_ms, _, _ = run_stream_utterance(tts, pc, cl, seed=7000 + idx * 10 + len(clauses), flow_nfe=nfe)
                    if first_clause_ttfa_ms is None:
                        first_clause_ttfa_ms = ttfa_ms
                        query_to_first_audio_sec = first_clause_llm_sec + (ttfa_ms / 1000.0)
                    clauses.append(cl)
                    wavs_c.append(w)

        llm_txt = tts.tok.decode(gen_ids, skip_special_tokens=True).strip()
        tail = llm_txt[emitted_len:].strip()
        tts.lm.set_text_lora_enabled(True)
        if tail:
            if first_clause_llm_sec is None:
                first_clause_llm_sec = total_llm_sec
            w, ttfa_ms, _, _ = run_stream_utterance(tts, pc, tail, seed=7000 + idx * 10 + len(clauses), flow_nfe=nfe)
            if first_clause_ttfa_ms is None:
                first_clause_ttfa_ms = ttfa_ms
                query_to_first_audio_sec = first_clause_llm_sec + (ttfa_ms / 1000.0)
            clauses.append(tail)
            wavs_c.append(w)

        full_wav = np.concatenate(wavs_c, axis=0) if wavs_c else np.zeros(0, dtype=np.float32)
        wp = out_dir / f"tns_{idx:02d}_{lang}.wav"
        sf.write(str(wp), full_wav, SR)
        results.append({
            "lang": lang, "prompt": user_q, "llm_response": llm_txt,
            "n_clauses": len(clauses), "clauses": clauses,
            "first_clause_llm_sec": round(first_clause_llm_sec or total_llm_sec, 3),
            "llm_sec": round(total_llm_sec, 3),
            "first_clause_ttfa_ms": round(first_clause_ttfa_ms or 0.0, 1),
            "query_to_first_audio_sec": round(query_to_first_audio_sec or 0.0, 3),
            "total_wall_sec": round(time.perf_counter() - t_query, 3),
            "audio_sec": round(len(full_wav) / SR, 2), "wav": str(wp),
        })
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt")
    ap.add_argument("--adapter-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v2-bilingual/eval_step57_final")
    ap.add_argument("--en-seed-nfe", type=int, default=4)
    ap.add_argument("--hard-max-frames", type=int, default=400)
    ap.add_argument("--think-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    max_zh = 3 if args.smoke else 0
    max_hard = 3 if args.smoke else 0
    max_en = 3 if args.smoke else 0
    max_seal_zh = 3 if args.smoke else 240
    max_test300 = 3 if args.smoke else 300
    if args.smoke and not args.think_only:
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tts = MoTStreamingTTS(args.lm_ckpt, args.adapter_ckpt, MODEL_DIR, CV2_DIR, device=device, max_cache_len=768)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()

    # Warmup
    en_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    en_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    en_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)
    en_mel = torch.load(ROOT / "runs/mot-v1/p0_a0_cv2flow/cache_eval_s3_mel.pt", map_location="cpu", weights_only=True)["dev_mel"]
    p0 = en_ds["pairs"][0]
    pc_en0 = tts.prepare_prompt(en_ds["utterances"][p0["prompt_utt_id"]]["text"], en_lats[p0["prompt_utt_id"]], en_mel[p0["prompt_utt_id"]], en_spks[p0["prompt_utt_id"]])
    for _ in range(2):
        _ = run_stream_utterance(tts, pc_en0, en_ds["utterances"][p0["target_utt_id"]]["text"], seed=42, flow_nfe=6)

    if args.think_only:
        sz_ds = json.loads(SEALED_ZH_JSON.read_text(encoding="utf-8"))
        p_zh0 = sz_ds["pairs"][0]
        putt0 = sz_ds["utterances"][p_zh0["prompt_utt_id"]]
        pw = load_wav_1d(putt0["wav_path"], SR)
        pad_n = (1920 - (pw.numel() % 1920)) % 1920
        pw_pad = F.pad(pw, (0, pad_n)) if pad_n > 0 else pw
        with torch.no_grad():
            pz = vae128.encode(pw_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu()
        pmel = extract_cosyvoice2_mel(pw.unsqueeze(0)).squeeze(0).transpose(0, 1).cpu()
        pspk = spk_ext.extract_waveform(pw.unsqueeze(0), SR).float().reshape(-1).cpu()
        pc_zh0 = tts.prepare_prompt(putt0["text"], pz, pmel, pspk)
        tns_res = run_think_and_speak(tts, pc_en0, pc_zh0, args.out_dir / "think_and_speak_kv")
        (args.out_dir / "think_and_speak_kv_report.json").write_text(
            json.dumps(tns_res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(tns_res, indent=2, ensure_ascii=False), flush=True)
        return

    # 1-3: seed-tts-eval full splits
    m_szh, w_szh, r_szh = eval_seed_split("seed_tts_zh_full", SEED_DIR / "zh/meta.lst", SEED_DIR / "zh", "zh", 4, tts, vae128, spk_ext, device, args.out_dir / "seed_tts_zh_full", max_zh, max_frames=200)
    m_hrd, w_hrd, r_hrd = eval_seed_split("seed_tts_zh_hard", SEED_DIR / "zh/hardcase.lst", SEED_DIR / "zh", "zh", 4, tts, vae128, spk_ext, device, args.out_dir / "seed_tts_zh_hard", max_hard, max_frames=args.hard_max_frames)
    m_sen, w_sen, r_sen = eval_seed_split("seed_tts_en_full", SEED_DIR / "en/meta.lst", SEED_DIR / "en", "en", args.en_seed_nfe, tts, vae128, spk_ext, device, args.out_dir / "seed_tts_en_full", max_en, max_frames=200)

    # 4: sealed_test_zh (24 never-seen AISHELL-3 speakers)
    sz_ds = json.loads(SEALED_ZH_JSON.read_text(encoding="utf-8"))
    sz_dir = args.out_dir / "sealed_test_zh"
    sz_dir.mkdir(parents=True, exist_ok=True)
    sz_prm, w_seal_zh, r_seal_zh, sz_ttfa, sz_rtf, sz_cam, sz_plr, sz_jobs = {}, [], [], [], [], [], [], []
    for idx, p in enumerate(sz_ds["pairs"][:max_seal_zh]):
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = sz_ds["utterances"][pu], sz_ds["utterances"][tu]
        if pu not in sz_prm:
            pw = load_wav_1d(putt["wav_path"], SR)
            pad_n = (1920 - (pw.numel() % 1920)) % 1920
            pw_pad = F.pad(pw, (0, pad_n)) if pad_n > 0 else pw
            with torch.no_grad():
                pz = vae128.encode(pw_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu()
            pmel = extract_cosyvoice2_mel(pw.unsqueeze(0)).squeeze(0).transpose(0, 1).cpu()
            pspk = spk_ext.extract_waveform(pw.unsqueeze(0), SR).float().reshape(-1).cpu()
            sz_prm[pu] = tts.prepare_prompt(putt["text"], pz, pmel, pspk)
        pc = sz_prm[pu]
        wav, ttfa_ms, rtf, dur = run_stream_utterance(tts, pc, tutt["text"], seed=5000 + idx, flow_nfe=4)
        wp = sz_dir / f"{idx:04d}.wav"
        sf.write(str(wp), wav, SR)
        w_seal_zh.append(str(wp)); r_seal_zh.append(tutt["text"])
        sz_ttfa.append(ttfa_ms); sz_rtf.append(rtf); sz_plr.append(1.0 if dur >= 15.8 else 0.0)
        ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
        sz_cam.append(float(torch.dot(ge, F.normalize(pc.speaker_emb.float().cpu(), dim=-1)).item()))
        sz_jobs.append({"group": "sealed_test_zh", "id": p["pair_id"], "pair_idx": idx, "tgt_spk": tutt["speaker_id"], "gen_wav": str(wp), "ref_wav": putt["wav_path"], "src_wav": putt["wav_path"]})
    (sz_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(sz_jobs, indent=2), encoding="utf-8")
    m_seal_zh = {"n": len(w_seal_zh), "flow_nfe": 4, "plr_pct": round(float(np.mean(sz_plr) * 100.0), 2), "cam_sim": round(float(np.mean(sz_cam)), 4), "ttfa": pct_stats(sz_ttfa), "stream_rtf_mean": round(float(np.mean(sz_rtf)), 4)}

    # 5: sealed test300 EN
    t3_ds = json.loads((BENCH_DIR / "test300.json").read_text(encoding="utf-8"))
    t3_lats = torch.load(BENCH_DIR / "latents_test300_128d.pt", map_location="cpu", weights_only=True)["latents"]
    t3_spks = torch.load(BENCH_DIR / "spk_test300.pt", map_location="cpu", weights_only=True)
    t3_dir = args.out_dir / "sealed_test300_en"
    t3_dir.mkdir(parents=True, exist_ok=True)
    t3_prm, w_t3, r_t3, t3_hard, t3_ttfa, t3_rtf, t3_cam, t3_plr, t3_jobs = {}, [], [], [], [], [], [], [], []
    for idx, p in enumerate(t3_ds["pairs"][:max_test300]):
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = t3_ds["utterances"][pu], t3_ds["utterances"][tu]
        if pu not in t3_prm:
            pw = load_wav_1d(putt["wav_path"], SR)
            pmel = extract_cosyvoice2_mel(pw.unsqueeze(0)).squeeze(0).transpose(0, 1).cpu()
            t3_prm[pu] = tts.prepare_prompt(putt["text"], t3_lats[pu], pmel, t3_spks[pu])
        pc = t3_prm[pu]
        wav, ttfa_ms, rtf, dur = run_stream_utterance(tts, pc, tutt["text"], seed=6000 + idx, flow_nfe=6)
        wp = t3_dir / f"{idx:04d}.wav"
        sf.write(str(wp), wav, SR)
        w_t3.append(str(wp)); r_t3.append(tutt["text"]); t3_hard.append(bool(p.get("is_hard_text", False)))
        t3_ttfa.append(ttfa_ms); t3_rtf.append(rtf); t3_plr.append(1.0 if dur >= 15.8 else 0.0)
        ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
        t3_cam.append(float(torch.dot(ge, F.normalize(t3_spks[pu].float(), dim=-1)).item()))
        t3_jobs.append({"group": "sealed_test300_en", "id": p["pair_id"], "pair_idx": idx, "tgt_spk": str(tutt.get("speaker_id", tu.split("_")[0])), "gen_wav": str(wp), "ref_wav": putt["wav_path"], "src_wav": putt["wav_path"]})
    (t3_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(t3_jobs, indent=2), encoding="utf-8")
    m_t3 = {"n": len(w_t3), "flow_nfe": 6, "plr_pct": round(float(np.mean(t3_plr) * 100.0), 2), "cam_sim": round(float(np.mean(t3_cam)), 4), "ttfa": pct_stats(t3_ttfa), "stream_rtf_mean": round(float(np.mean(t3_rtf)), 4)}

    # 6: Bilingual Think-and-Speak
    pc_zh0 = next(iter(sz_prm.values()))
    tns_res = run_think_and_speak(tts, pc_en0, pc_zh0, args.out_dir / "think_and_speak")

    del tts, vae128
    torch.cuda.empty_cache()

    # ASR scoring
    en_all_h = transcribe_batch_faster_whisper(w_sen + w_t3, WHISPER_DIR, WHISPER_PY)
    h_sen, h_t3 = en_all_h[:len(w_sen)], en_all_h[len(w_sen):]
    m_sen.update(compute_en_wer(r_sen, h_sen))
    m_t3.update(compute_en_wer(r_t3, h_t3, t3_hard))

    zh_all_h = transcribe_paraformer_zh(w_szh + w_hrd + w_seal_zh)
    n1, n2 = len(w_szh), len(w_hrd)
    m_szh["paraformer_cer_pct"] = compute_cer(r_szh, zh_all_h[:n1])["cer_pct"]
    m_hrd["paraformer_cer_pct"] = compute_cer(r_hrd, zh_all_h[n1:n1+n2])["cer_pct"]
    m_seal_zh["paraformer_cer_pct"] = compute_cer(r_seal_zh, zh_all_h[n1+n2:])["cer_pct"]

    rep = {
        "smoke": args.smoke,
        "seed_tts_zh_full": m_szh,
        "seed_tts_zh_hard": m_hrd,
        "seed_tts_en_full": m_sen,
        "sealed_test_zh": m_seal_zh,
        "sealed_test300_en": m_t3,
        "think_and_speak": tns_res,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "step57_final_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
