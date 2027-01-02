"""Goal 5 Closure: Paper-Grade Controlled A/B Benchmark (n=30, 15 ZH + 15 EN across 10 speakers)
with Paired Bootstrap Significance Tests — Sequential vs Clause-Interleaved Think-and-Speak.

Compares on the exact same frozen-W_text 0.5B MoT model (zero model switching):
  Arm A (Sequential): LoRA-OFF KV-cached LLM generates full response -> LoRA-ON streaming TTS (max_frames=400).
  Arm B (Clause-Interleaved): LoRA-OFF KV-cached LLM emits 1st clause at fine-grained boundary
    (comma/period/question/excl/semicolon after >=6 tokens, or <=10 tokens on 1st clause) -> immediately
    triggers LoRA-ON streaming TTS, interleaving thinking & speaking clause-by-clause (max_frames=400).
"""
from __future__ import annotations

import argparse
import json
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
from tools.eval_paired_bootstrap_wavlm import paired_boot
from tools.eval_step54_bilingual_e2e import compute_en_wer, transcribe_paraformer_zh
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_zh_q1q2_gate import compute_cer, load_wav_1d

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
MIMI_DIR = ROOT / "pretrained_models/mimi"
VAE128_CKPT = ROOT / "runs/mimi-vae/mimi-vae-128d-v1/last.pt"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
SEALED_ZH_JSON = ROOT / "runs/mot-v2-bilingual/data_phase2/sealed_test_zh.json"

ZH_PROMPTS = [
    "请用两句简洁的话解释为什么流式语音合成需要因果卷积。",
    "请简要说明为什么在语音大模型中冻结原始文本权重很重要。",
    "请用两句话向用户汇报本次中英文双语语音模型的测试结果。",
    "请用两句话说明为什么连续自回归帧率减半可以提升合成速度。",
    "请简短回答：说话人音色克隆在零样本语音合成中主要依赖什么信息？",
    "请用两句话解释为什么子句级交错输出比整句生成后再合成延迟更低。",
    "请用简洁的中文解释什么是多专家混合架构中的文本冻结机制。",
    "请用两句话告诉用户今天天气不错，适合出门散步和锻炼身体。",
    "请用简短的两句话介绍一下语音大模型在智能客服中的应用优势。",
    "请用两句话说明流式音频渲染中首包延迟和实时率分别代表什么。",
    "请简要说明为什么在流式语音合成中不能使用未来帧信息。",
    "请用两句通俗的话向听众解释什么叫零样本说话人相似性。",
    "请简短介绍中英双语语音助手在日常对话中的两个典型使用场景。",
    "请用两句话说明为什么端到端延迟对实时语音交互非常关键。",
    "请用简洁的两句话总结一下轻量低秩适配微调相比全量微调的好处。",
]

EN_PROMPTS = [
    "Explain in two short sentences why preserving frozen LLM weights matters.",
    "Briefly describe why causal streaming synthesis reduces first-audio latency.",
    "Give a two-sentence summary of our bilingual streaming speech model.",
    "In two short sentences, explain why half-frame-rate decoding speeds up generation.",
    "Briefly explain how zero-shot voice cloning preserves the reference speaker identity.",
    "In two short sentences, tell the user why clause-level interleaving lowers response delay.",
    "Briefly describe what Mixture-of-Transformers achieves by separating text and speech experts.",
    "Give two short sentences welcoming the listener to a bilingual voice assistant demo.",
    "In two concise sentences, explain the difference between time-to-first-audio and real-time factor.",
    "Briefly describe why future-frame lookahead must be avoided in causal audio adapters.",
    "Explain in two short sentences how KV caching speeds up autoregressive text generation.",
    "In two brief sentences, mention two everyday applications of low-latency bilingual speech synthesis.",
    "Explain shortly why speaker-disjoint test splits are necessary for fair evaluation.",
    "In two brief sentences, describe how flow matching generates continuous acoustic latents.",
    "Briefly explain why parameter-efficient LoRA adapters avoid catastrophic text forgetting.",
]


_PUNCT_STRIP = "，,。！？!?;；：: \n\t\r"


def _clause_split_ready(
    pending: str,
    n_toks_in_clause: int,
    lang: str,
    is_first_clause: bool,
    at_en_word_end: bool = True,
) -> bool:
    """Fine-grained clause trigger: punctuation or 6-10 tok 1st-clause cap (never splits mid-word in EN)."""
    s = pending.strip()
    if not s.strip(_PUNCT_STRIP) or n_toks_in_clause < 6:
        return False
    last_ch = s[-1]
    if last_ch in "，,。！？!?;；：:":
        return True
    if last_ch == "." and len(s) >= 2 and not s[-2].isdigit():
        return True
    if lang == "zh":
        cap = 10 if is_first_clause else 18
        return n_toks_in_clause >= cap
    # English: wait for a clean word boundary so BPE subwords (e.g. auto+regressive) are never split
    cap = 10 if is_first_clause else 18
    return n_toks_in_clause >= cap and at_en_word_end


def _first_active_offset_ms(pcm: np.ndarray, db_thresh: float = -45.0) -> float | None:
    frm = int(0.02 * SR)
    n = len(pcm) // frm
    if n == 0:
        return None
    rms = np.sqrt(np.mean(pcm[: n * frm].reshape(n, frm) ** 2, axis=1) + 1e-12)
    act = np.where(20.0 * np.log10(rms + 1e-9) > db_thresh)[0]
    return float(act[0] * 20.0) if len(act) > 0 else None


def _edge_sil_ms(wav: np.ndarray, db_thresh: float = -45.0) -> tuple[float, float]:
    frm = int(0.02 * SR)
    n = len(wav) // frm
    if n == 0:
        return 0.0, 0.0
    rms = np.sqrt(np.mean(wav[: n * frm].reshape(n, frm) ** 2, axis=1) + 1e-12)
    act = np.where(20.0 * np.log10(rms + 1e-9) > db_thresh)[0]
    if len(act) == 0:
        return 1000.0 * len(wav) / SR, 0.0
    return float(act[0] * 20.0), float((n - 1 - act[-1]) * 20.0)


def _run_stream_dual_ttfa(
    tts: MoTStreamingTTS, pc, text: str, seed: int, flow_nfe: int, max_frames: int
) -> tuple[np.ndarray, float, float, float, float]:
    chunks = []
    ttfa_chunk_ms = None
    ttfa_audible_ms = None
    t0 = time.perf_counter()
    for ch in tts.synthesize_stream(pc, text, chunk_mode="fast_8z", flow_nfe=flow_nfe, max_frames=max_frames, seed=seed):
        if ttfa_chunk_ms is None:
            ttfa_chunk_ms = ch.emit_wall_sec * 1000.0
        if ttfa_audible_ms is None:
            off = _first_active_offset_ms(ch.pcm)
            if off is not None:
                ttfa_audible_ms = ch.emit_wall_sec * 1000.0 + off
        chunks.append(ch.pcm)
    tot = time.perf_counter() - t0
    wav = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.float32)
    dur = len(wav) / float(SR)
    rtf = tot / max(1e-6, dur)
    return wav, (ttfa_chunk_ms or tot * 1000.0), (ttfa_audible_ms or tot * 1000.0), rtf, dur


def _safe_trim_and_fade(
    wav: np.ndarray, *, lead_keep_ms: float = 80.0, trail_keep_ms: float = 100.0, fade_ms: float = 10.0, db_thresh: float = -55.0
) -> np.ndarray:
    """Gentle output-side trim calibrated in Phase 6 #2 (-55 dB, 80/100ms + 10ms fade)."""
    if wav.size == 0:
        return wav
    arr = wav.astype(np.float32, copy=False)
    frm = int(0.02 * SR)
    n = len(arr) // frm
    if n > 2:
        rms = np.sqrt(np.mean(arr[: n * frm].reshape(n, frm) ** 2, axis=1) + 1e-12)
        act = np.where(20.0 * np.log10(rms + 1e-9) > db_thresh)[0]
        if len(act) > 0:
            s = max(0, act[0] * frm - int(lead_keep_ms * SR / 1000.0))
            e = min(len(arr), (act[-1] + 1) * frm + int(trail_keep_ms * SR / 1000.0))
            if e - s >= int(0.15 * SR):
                arr = arr[s:e]
    out = arr.astype(np.float32, copy=True)
    n_fade = min(int(SR * fade_ms / 1000.0), out.size // 6)
    if n_fade > 1:
        ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
        out[:n_fade] *= ramp
        out[-n_fade:] *= ramp[::-1]
    return out


def _seam_jump_db(w_prev: np.ndarray, w_next: np.ndarray) -> float:
    if w_prev.size < 16 or w_next.size < 16:
        return -80.0
    rms = float(np.sqrt(np.mean(np.concatenate([w_prev[-240:], w_next[:240]]) ** 2) + 1e-12))
    jump = float(abs(w_next[0] - w_prev[-1]))
    return round(float(20.0 * np.log10((jump + 1e-7) / (rms + 1e-7))), 2)


def _boot_stats(seq_vals: list[float], int_vals: list[float]) -> dict:
    a = np.asarray(seq_vals, dtype=np.float64)
    b = np.asarray(int_vals, dtype=np.float64)
    d, ci, pv = paired_boot(a, b, n_boot=5000, seed=42)
    return {
        "n": int(len(seq_vals)),
        "seq_mean": round(float(a.mean()), 4),
        "int_mean": round(float(b.mean()), 4),
        "delta_int_minus_seq": round(float(d), 4),
        "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
        "p": round(float(pv), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt")
    ap.add_argument("--adapter-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v2-bilingual/eval_goal5_ab_n30")
    ap.add_argument("--n-per-lang", type=int, default=15)
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_per_lang = 1
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lp_dir = args.out_dir / "listening_pack"
    lp_dir.mkdir(parents=True, exist_ok=True)

    tts = MoTStreamingTTS(args.lm_ckpt, args.adapter_ckpt, MODEL_DIR, CV2_DIR, device=device, max_cache_len=768)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()

    # Load 5 distinct EN speakers from dev200
    en_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    en_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    en_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)
    en_mel = torch.load(ROOT / "runs/mot-v1/p0_a0_cv2flow/cache_eval_s3_mel.pt", map_location="cpu", weights_only=True)["dev_mel"]
    en_prompts_pool = []
    seen_en_spk = set()
    for p in en_ds["pairs"]:
        pu = p["prompt_utt_id"]
        sid = str(en_ds["utterances"][pu].get("speaker_id", pu.split("_")[0]))
        if sid not in seen_en_spk:
            seen_en_spk.add(sid)
            pc = tts.prepare_prompt(en_ds["utterances"][pu]["text"], en_lats[pu], en_mel[pu], en_spks[pu])
            en_prompts_pool.append((sid, en_ds["utterances"][pu]["wav_path"], pc))
            if len(en_prompts_pool) >= 5:
                break

    # Load 5 distinct unseen ZH speakers from sealed_test_zh
    sz_ds = json.loads(SEALED_ZH_JSON.read_text(encoding="utf-8"))
    zh_prompts_pool = []
    seen_zh_spk = set()
    for p in sz_ds["pairs"]:
        pu = p["prompt_utt_id"]
        putt = sz_ds["utterances"][pu]
        sid = str(putt["speaker_id"])
        if sid not in seen_zh_spk:
            seen_zh_spk.add(sid)
            pw = load_wav_1d(putt["wav_path"], SR)
            pad_n = (1920 - (pw.numel() % 1920)) % 1920
            pw_pad = F.pad(pw, (0, pad_n)) if pad_n > 0 else pw
            with torch.no_grad():
                pz = vae128.encode(pw_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu()
            pmel = extract_cosyvoice2_mel(pw.unsqueeze(0)).squeeze(0).transpose(0, 1).cpu()
            pspk = spk_ext.extract_waveform(pw.unsqueeze(0), SR).float().reshape(-1).cpu()
            pc = tts.prepare_prompt(putt["text"], pz, pmel, pspk)
            zh_prompts_pool.append((sid, putt["wav_path"], pc))
            if len(zh_prompts_pool) >= 5:
                break

    # Warmup CUDAGraph & KV cache
    for _ in range(2):
        _ = _run_stream_dual_ttfa(tts, en_prompts_pool[0][2], "Warmup streaming synthesis.", seed=42, flow_nfe=6, max_frames=args.max_frames)
        _ = _run_stream_dual_ttfa(tts, zh_prompts_pool[0][2], "预热流式语音合成。", seed=42, flow_nfe=4, max_frames=args.max_frames)

    cases_spec = []
    for i in range(args.n_per_lang):
        sid, wpath, pc = zh_prompts_pool[i % len(zh_prompts_pool)]
        cases_spec.append(("zh", sid, pc, wpath, ZH_PROMPTS[i % len(ZH_PROMPTS)]))
    for i in range(args.n_per_lang):
        sid, wpath, pc = en_prompts_pool[i % len(en_prompts_pool)]
        cases_spec.append(("en", sid, pc, wpath, EN_PROMPTS[i % len(EN_PROMPTS)]))

    records = []
    manifest_lines = [f"Goal 5 Controlled A/B (n={len(cases_spec)}, {args.n_per_lang} ZH + {args.n_per_lang} EN)\n"]

    for idx, (lang, spk_id, pc, prm_wav, user_q) in enumerate(cases_spec):
        nfe = 4 if lang == "zh" else 6
        chat = [{"role": "user", "content": user_q}]
        inp = tts.tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        ids = tts.tok(inp, return_tensors="pt").input_ids.to(tts.device)

        # Arm A: Sequential (Full KV-cached LoRA-OFF -> LoRA-ON stream)
        tts.lm.set_text_lora_enabled(False)
        past_kv = None
        next_in = ids
        seq_gen_ids: list[int] = []
        t_seq0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(80):
                out = tts.lm.text_decoder(input_ids=next_in, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                h = out.last_hidden_state[:, -1, :]
                logits = F.linear(h, tts.lm.text_decoder.embed_tokens.weight)
                nxt = int(logits.argmax(dim=-1).item())
                if nxt == tts.tok.eos_token_id:
                    break
                seq_gen_ids.append(nxt)
                next_in = torch.tensor([[nxt]], device=tts.device, dtype=torch.long)
        if tts.device.type == "cuda":
            torch.cuda.synchronize(tts.device)
        seq_llm_sec = time.perf_counter() - t_seq0
        seq_txt = tts.tok.decode(seq_gen_ids, skip_special_tokens=True).strip()

        tts.lm.set_text_lora_enabled(True)
        seq_wav, seq_ttfa_ms, seq_aud_ms, _, seq_dur = _run_stream_dual_ttfa(tts, pc, seq_txt, seed=8000 + idx, flow_nfe=nfe, max_frames=args.max_frames)
        seq_total_wall = time.perf_counter() - t_seq0
        seq_q2a_sec = seq_llm_sec + (seq_ttfa_ms / 1000.0)
        seq_q2a_aud_sec = seq_llm_sec + (seq_aud_ms / 1000.0)
        seq_wp = args.out_dir / f"case_{idx:02d}_{lang}_seq.wav"
        sf.write(str(seq_wp), seq_wav, SR)

        # Arm B: Clause-Interleaved (6-10 tok / punctuation online trigger)
        past_kv = None
        next_in = ids
        int_gen_ids: list[int] = []
        clauses: list[str] = []
        clause_wavs: list[np.ndarray] = []
        clause_embs: list[torch.Tensor] = []
        seam_jumps_db: list[float] = []
        emitted_len = 0
        clause_tok_cnt = 0
        llm_sec_acc = 0.0
        first_clause_tokens = 0
        first_clause_llm_sec: float | None = None
        first_clause_ttfa_ms: float | None = None
        first_clause_aud_ms: float | None = None
        int_q2a_sec: float | None = None
        int_q2a_aud_sec: float | None = None
        seam_gaps_ms: list[float] = []
        t_int0 = time.perf_counter()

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
                llm_sec_acc += time.perf_counter() - t_step
                if nxt == tts.tok.eos_token_id:
                    break
                tok_piece = tts.tok.decode([nxt])
                # For EN, if token starts with space and pending before it already hit cap, flush BEFORE adding nxt
                if (
                    lang == "en"
                    and tok_piece.startswith((" ", "\n"))
                    and _clause_split_ready(
                        tts.tok.decode(int_gen_ids, skip_special_tokens=True)[emitted_len:],
                        clause_tok_cnt,
                        lang,
                        is_first_clause=(len(clauses) == 0),
                        at_en_word_end=True,
                    )
                ):
                    cur_prev = tts.tok.decode(int_gen_ids, skip_special_tokens=True)
                    cl = cur_prev[emitted_len:].strip()
                    tts_in = cl.strip(_PUNCT_STRIP)
                    emitted_len = len(cur_prev)
                    if tts_in:
                        if first_clause_llm_sec is None:
                            first_clause_llm_sec = llm_sec_acc
                            first_clause_tokens = clause_tok_cnt
                        tts.lm.set_text_lora_enabled(True)
                        w, ttfa_ms, aud_ms, _, _ = _run_stream_dual_ttfa(tts, pc, tts_in, seed=8100 + idx * 10 + len(clauses), flow_nfe=nfe, max_frames=args.max_frames)
                        w_faded = _safe_trim_and_fade(w)
                        if first_clause_ttfa_ms is None:
                            first_clause_ttfa_ms = ttfa_ms
                            first_clause_aud_ms = aud_ms
                            int_q2a_sec = first_clause_llm_sec + (ttfa_ms / 1000.0)
                            int_q2a_aud_sec = first_clause_llm_sec + (aud_ms / 1000.0)
                        if clause_wavs and w_faded.size > 0:
                            seam_jumps_db.append(_seam_jump_db(clause_wavs[-1], w_faded))
                            seam_gaps_ms.append(_edge_sil_ms(clause_wavs[-1])[1] + 50.0 + _edge_sil_ms(w_faded)[0])
                        clauses.append(cl)
                        clause_wavs.append(w_faded)
                        if w.size >= int(0.4 * SR):
                            ce = F.normalize(spk_ext.extract_waveform(torch.from_numpy(w).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
                            clause_embs.append(ce)
                    clause_tok_cnt = 0

                int_gen_ids.append(nxt)
                clause_tok_cnt += 1
                next_in = torch.tensor([[nxt]], device=tts.device, dtype=torch.long)
                cur_full = tts.tok.decode(int_gen_ids, skip_special_tokens=True)
                pending = cur_full[emitted_len:]
                if _clause_split_ready(
                    pending,
                    clause_tok_cnt,
                    lang,
                    is_first_clause=(len(clauses) == 0),
                    at_en_word_end=(lang == "zh"),
                ):
                    cl = pending.strip()
                    emitted_len = len(cur_full)
                    tts_in = cl.strip(_PUNCT_STRIP)
                    if not tts_in:
                        clause_tok_cnt = 0
                        continue
                    if first_clause_llm_sec is None:
                        first_clause_llm_sec = llm_sec_acc
                        first_clause_tokens = clause_tok_cnt
                    tts.lm.set_text_lora_enabled(True)
                    w, ttfa_ms, aud_ms, _, _ = _run_stream_dual_ttfa(tts, pc, tts_in, seed=8100 + idx * 10 + len(clauses), flow_nfe=nfe, max_frames=args.max_frames)
                    w_faded = _safe_trim_and_fade(w)
                    if first_clause_ttfa_ms is None:
                        first_clause_ttfa_ms = ttfa_ms
                        first_clause_aud_ms = aud_ms
                        int_q2a_sec = first_clause_llm_sec + (ttfa_ms / 1000.0)
                        int_q2a_aud_sec = first_clause_llm_sec + (aud_ms / 1000.0)
                    if clause_wavs and w_faded.size > 0:
                        seam_jumps_db.append(_seam_jump_db(clause_wavs[-1], w_faded))
                        seam_gaps_ms.append(_edge_sil_ms(clause_wavs[-1])[1] + 50.0 + _edge_sil_ms(w_faded)[0])
                    clauses.append(cl)
                    clause_wavs.append(w_faded)
                    if w.size >= int(0.4 * SR):
                        ce = F.normalize(spk_ext.extract_waveform(torch.from_numpy(w).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
                        clause_embs.append(ce)
                    clause_tok_cnt = 0

        int_txt = tts.tok.decode(int_gen_ids, skip_special_tokens=True).strip()
        tail = int_txt[emitted_len:].strip()
        tts.lm.set_text_lora_enabled(True)
        tail_clean = tail.strip(_PUNCT_STRIP) if tail else ""
        if tail_clean:
            if first_clause_llm_sec is None:
                first_clause_llm_sec = llm_sec_acc
                first_clause_tokens = max(1, clause_tok_cnt)
            tts_in = tail_clean
            w, ttfa_ms, aud_ms, _, _ = _run_stream_dual_ttfa(tts, pc, tts_in, seed=8100 + idx * 10 + len(clauses), flow_nfe=nfe, max_frames=args.max_frames)
            w_faded = _safe_trim_and_fade(w)
            if first_clause_ttfa_ms is None:
                first_clause_ttfa_ms = ttfa_ms
                first_clause_aud_ms = aud_ms
                int_q2a_sec = first_clause_llm_sec + (ttfa_ms / 1000.0)
                int_q2a_aud_sec = first_clause_llm_sec + (aud_ms / 1000.0)
            if clause_wavs and w_faded.size > 0:
                seam_jumps_db.append(_seam_jump_db(clause_wavs[-1], w_faded))
                seam_gaps_ms.append(_edge_sil_ms(clause_wavs[-1])[1] + 50.0 + _edge_sil_ms(w_faded)[0])
            clauses.append(tail)
            clause_wavs.append(w_faded)
            if w.size >= int(0.4 * SR):
                ce = F.normalize(spk_ext.extract_waveform(torch.from_numpy(w).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
                clause_embs.append(ce)

        pause = np.zeros(int(0.05 * SR), dtype=np.float32)
        parts = []
        for ci, cw in enumerate(clause_wavs):
            if ci > 0:
                parts.append(pause)
            parts.append(cw)
        int_wav = np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float32)
        int_total_wall = time.perf_counter() - t_int0
        int_wp = args.out_dir / f"case_{idx:02d}_{lang}_interleaved.wav"
        sf.write(str(int_wp), int_wav, SR)

        prm_emb = F.normalize(pc.speaker_emb.float().cpu(), dim=-1)
        seq_cam = float(torch.dot(F.normalize(spk_ext.extract_waveform(torch.from_numpy(seq_wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1), prm_emb).item())
        int_cam = float(torch.dot(F.normalize(spk_ext.extract_waveform(torch.from_numpy(int_wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1), prm_emb).item())
        cross_clause_sim = None
        if len(clause_embs) >= 2:
            sims = [float(torch.dot(clause_embs[0], ce).item()) for ce in clause_embs[1:]]
            cross_clause_sim = round(float(np.mean(sims)), 4)

        if idx < 5 or (idx >= args.n_per_lang and idx < args.n_per_lang + 5):
            sdir = lp_dir / f"case_{idx:02d}_{lang}"
            sdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prm_wav, sdir / "0_prompt.wav")
            shutil.copy2(seq_wp, sdir / "1_sequential.wav")
            shutil.copy2(int_wp, sdir / "2_clause_interleaved.wav")
            manifest_lines.append(
                f"[case_{idx:02d}_{lang} spk={spk_id}] Q={user_q}\n"
                f"  Clauses({len(clauses)})={clauses}\n"
                f"  Sequential q->1st={seq_q2a_sec:.3f}s | Interleaved q->1st={int_q2a_sec:.3f}s\n"
            )

        records.append({
            "idx": idx, "lang": lang, "speaker_id": spk_id, "prompt": user_q, "llm_response": seq_txt,
            "sequential": {
                "llm_sec": round(seq_llm_sec, 3),
                "ttfa_ms": round(seq_ttfa_ms, 1),
                "ttfa_audible_ms": round(seq_aud_ms, 1),
                "query_to_first_audio_sec": round(seq_q2a_sec, 3),
                "query_to_first_audible_sec": round(seq_q2a_aud_sec, 3),
                "total_wall_sec": round(seq_total_wall, 3),
                "audio_sec": round(seq_dur, 2),
                "cam_sim": round(seq_cam, 4),
                "wav": str(seq_wp),
            },
            "interleaved": {
                "n_clauses": len(clauses),
                "clauses": clauses,
                "first_clause_tokens": first_clause_tokens,
                "first_clause_llm_sec": round(first_clause_llm_sec or 0.0, 3),
                "first_clause_ttfa_ms": round(first_clause_ttfa_ms or 0.0, 1),
                "first_clause_audible_ms": round(first_clause_aud_ms or 0.0, 1),
                "query_to_first_audio_sec": round(int_q2a_sec or 0.0, 3),
                "query_to_first_audible_sec": round(int_q2a_aud_sec or 0.0, 3),
                "total_wall_sec": round(int_total_wall, 3),
                "audio_sec": round(len(int_wav) / SR, 2),
                "cam_sim": round(int_cam, 4),
                "cross_clause_cam_sim": cross_clause_sim,
                "seam_gap_ms_mean": round(float(np.mean(seam_gaps_ms)), 1) if seam_gaps_ms else None,
                "max_seam_jump_db": max(seam_jumps_db) if seam_jumps_db else None,
                "wav": str(int_wp),
            },
        })
        if (idx + 1) % 5 == 0:
            print(f"[progress] {idx+1}/{len(cases_spec)} cases synthesized", flush=True)

    (lp_dir / "manifest.txt").write_text("\n".join(manifest_lines), encoding="utf-8")
    del tts, vae128
    torch.cuda.empty_cache()

    zh_recs = [r for r in records if r["lang"] == "zh"]
    en_recs = [r for r in records if r["lang"] == "en"]
    if zh_recs:
        zh_wavs = [r["sequential"]["wav"] for r in zh_recs] + [r["interleaved"]["wav"] for r in zh_recs]
        zh_hyps = transcribe_paraformer_zh(zh_wavs)
        n_z = len(zh_recs)
        for i, r in enumerate(zh_recs):
            r["sequential"]["asr_err_pct"] = compute_cer([r["llm_response"]], [zh_hyps[i]])["cer_pct"]
            r["interleaved"]["asr_err_pct"] = compute_cer([r["llm_response"]], [zh_hyps[n_z + i]])["cer_pct"]
            r["sequential"]["asr_hyp"] = zh_hyps[i]
            r["interleaved"]["asr_hyp"] = zh_hyps[n_z + i]
    if en_recs:
        en_wavs = [r["sequential"]["wav"] for r in en_recs] + [r["interleaved"]["wav"] for r in en_recs]
        en_hyps = transcribe_batch_faster_whisper(en_wavs, WHISPER_DIR, WHISPER_PY)
        n_e = len(en_recs)
        for i, r in enumerate(en_recs):
            r["sequential"]["asr_err_pct"] = compute_en_wer([r["llm_response"]], [en_hyps[i]])["wer_pct"]
            r["interleaved"]["asr_err_pct"] = compute_en_wer([r["llm_response"]], [en_hyps[n_e + i]])["wer_pct"]
            r["sequential"]["asr_hyp"] = en_hyps[i]
            r["interleaved"]["asr_hyp"] = en_hyps[n_e + i]

    def agg_group(sub: list[dict]) -> dict:
        if not sub:
            return {}
        q2a = _boot_stats(
            [r["sequential"]["query_to_first_audio_sec"] for r in sub],
            [r["interleaved"]["query_to_first_audio_sec"] for r in sub],
        )
        q2a_aud = _boot_stats(
            [r["sequential"]["query_to_first_audible_sec"] for r in sub],
            [r["interleaved"]["query_to_first_audible_sec"] for r in sub],
        )
        dur_boot = _boot_stats(
            [r["sequential"]["audio_sec"] for r in sub],
            [r["interleaved"]["audio_sec"] for r in sub],
        )
        cam = _boot_stats(
            [r["sequential"]["cam_sim"] for r in sub],
            [r["interleaved"]["cam_sim"] for r in sub],
        )
        asr = _boot_stats(
            [r["sequential"]["asr_err_pct"] for r in sub],
            [r["interleaved"]["asr_err_pct"] for r in sub],
        )
        cc_sims = [r["interleaved"]["cross_clause_cam_sim"] for r in sub if r["interleaved"]["cross_clause_cam_sim"] is not None]
        gaps = [r["interleaved"]["seam_gap_ms_mean"] for r in sub if r["interleaved"]["seam_gap_ms_mean"] is not None]
        seams = [r["interleaved"]["max_seam_jump_db"] for r in sub if r["interleaved"]["max_seam_jump_db"] is not None]
        wins = sum(1 for r in sub if r["interleaved"]["asr_err_pct"] < r["sequential"]["asr_err_pct"] - 1e-6)
        ties = sum(1 for r in sub if abs(r["interleaved"]["asr_err_pct"] - r["sequential"]["asr_err_pct"]) <= 1e-6)
        worse = sum(1 for r in sub if r["interleaved"]["asr_err_pct"] > r["sequential"]["asr_err_pct"] + 1e-6)
        return {
            "n": len(sub),
            "first_clause_tokens_mean": round(float(np.mean([r["interleaved"]["first_clause_tokens"] for r in sub])), 2),
            "first_clause_llm_sec_mean": round(float(np.mean([r["interleaved"]["first_clause_llm_sec"] for r in sub])), 3),
            "query_to_first_audio_sec_boot": q2a,
            "q2a_reduction_pct": round(100.0 * (1.0 - q2a["int_mean"] / max(1e-6, q2a["seq_mean"])), 1),
            "query_to_first_audible_sec_boot": q2a_aud,
            "q2a_audible_reduction_pct": round(100.0 * (1.0 - q2a_aud["int_mean"] / max(1e-6, q2a_aud["seq_mean"])), 1),
            "audio_sec_boot": dur_boot,
            "cam_sim_boot": cam,
            "asr_err_pct_boot": asr,
            "asr_win_tie_worse": {"win": wins, "tie": ties, "worse": worse},
            "cross_clause_cam_sim_mean": round(float(np.mean(cc_sims)), 4) if cc_sims else None,
            "seam_gap_ms_mean": round(float(np.mean(gaps)), 1) if gaps else None,
            "max_seam_jump_db_mean": round(float(np.mean(seams)), 2) if seams else None,
        }

    summary = {
        "n_total": len(records),
        "max_frames_both_arms": args.max_frames,
        "overall": agg_group(records),
        "zh": agg_group(zh_recs),
        "en": agg_group(en_recs),
        "cases": records,
    }
    (args.out_dir / "goal5_ab_n30_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    # Print compact summary without all 30 verbose wav/hyp blobs
    compact = {k: v for k, v in summary.items() if k != "cases"}
    print(json.dumps(compact, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
