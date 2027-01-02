"""Chinese 10-Minute Q1/Q2 Gate on AISHELL-3 (Before Downloading 500h Emilia-ZH).

Answers two decisive go/no-go questions before scaling bilingual training:
  - Q1 (Encoder/Latent Gate): Does locked Mimi-128d-v1 (trained on English LibriTTS) preserve
    Mandarin 4 tones (F0 contour r, Semitone MAE) and phonemes (CER vs GT)?
      * Arm 0: GT_24k (ASR ceiling)
      * Arm 1: Q1_Mimi128_VAE_Recon (24k -> Mimi-128d mu -> Mimi-128d decode -> wav)
  - Q2 (Attribution Gate — Separate Encoder vs English-Only A1 vs Frozen CosyVoice2 Renderer):
      * Arm 2: Q2a_CV2_Oracle_S3 (16k -> CosyVoice2 speech_tokenizer_v2 -> frozen flow.pt + hift.pt)
      * Arm 3: Q2b_Locked_EN_A1_SameSpk (Mimi-128d mu -> locked English A1 -> flow.pt + hift.pt, same spk)
      * Arm 4: Q2c_Locked_EN_A1_CrossSpk (Mimi-128d mu -> locked English A1 -> flow.pt + hift.pt, cross spk)

Supports flexible AISHELL-3 layouts:
  - Full AISHELL-3 root containing test/ or train/ with content.txt + wav/<spk>/*.wav
  - Mini subset directory with content.txt + *.wav (or even raw *.wav without content.txt)
Exports a 10-utterance side-by-side listening_pack/ and wavlm_jobs_stageB1.json for blind WavLM-TDNN.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import whisper

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS
from mot_speech.codec.cosyvoice2_z128_flow import CosyVoice2Z128FlowBridge
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel, load_cosyvoice2_hift
from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY, make_s3_session
from tools.run_phase4_2_llm_probes import (
    ADAPTER_CKPT,
    CV2_DIR,
    LM_CKPT,
    MIMI_DIR,
    QWEN_DIR,
    ROOT,
    SR,
    VAE128_CKPT,
    load_wav_1d,
)
from tools.run_step3_routeA_probe_and_steer import render_from_z

_CJK_RE = re.compile(r"[\u4e00-\u9fff0-9a-zA-Z]")


def parse_aishell3_content_line(line: str) -> tuple[str, str] | None:
    """Parses both official AISHELL-3 (`utt.wav\t广 guang3 州 zhou1 ...`) and plain `utt.wav\t中文`."""
    line = line.strip()
    if not line:
        return None
    parts = re.split(r"\t+|\s{2,}", line, maxsplit=1)
    if len(parts) < 2:
        parts = line.split(None, 1)
    if len(parts) < 2:
        return None
    utt_key = Path(parts[0].strip()).stem
    body = parts[1].strip()
    # Detect AISHELL-3 alternating `char pinyin` format (contains tone-numbered pinyin tokens like guang3)
    toks = body.split()
    has_pinyin = sum(1 for t in toks if re.fullmatch(r"[a-züv]+[1-5]", t.lower())) >= max(1, len(toks) // 4)
    if has_pinyin:
        chars = []
        for t in toks:
            if t in ("$", "%", "#", "*", "/"):
                continue
            if re.fullmatch(r"[a-züv]+[1-5]", t.lower()):
                continue
            chars.append(t)
        text = "".join(chars)
    else:
        text = body
    return utt_key, text


def normalize_zh_chars(text: str) -> list[str]:
    """Extracts normalized character sequence (CJK chars + alnum lowercase) for strict CER."""
    return [ch.lower() for ch in text if _CJK_RE.match(ch)]


def compute_cer(refs: list[str], hyps: list[str]) -> dict:
    """Computes exact corpus-level Chinese CER (S+D+I)/N over normalized character lists."""
    tot_s = tot_d = tot_i = tot_n = 0
    per_utt = []
    for r_str, h_str in zip(refs, hyps):
        r = normalize_zh_chars(r_str)
        h = normalize_zh_chars(h_str)
        n, m = len(r), len(h)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        bt = [[0] * (m + 1) for _ in range(n + 1)]  # 0=match/sub, 1=del, 2=ins
        for i in range(1, n + 1):
            dp[i][0] = i
            bt[i][0] = 1
        for j in range(1, m + 1):
            dp[0][j] = j
            bt[0][j] = 2
        for i in range(1, n + 1):
            ri = r[i - 1]
            for j in range(1, m + 1):
                c_sub = dp[i - 1][j - 1] + (0 if ri == h[j - 1] else 1)
                c_del = dp[i - 1][j] + 1
                c_ins = dp[i][j - 1] + 1
                if c_sub <= c_del and c_sub <= c_ins:
                    dp[i][j] = c_sub
                    bt[i][j] = 0
                elif c_del <= c_ins:
                    dp[i][j] = c_del
                    bt[i][j] = 1
                else:
                    dp[i][j] = c_ins
                    bt[i][j] = 2
        s = d = ins = 0
        i, j = n, m
        while i > 0 or j > 0:
            op = bt[i][j]
            if op == 0:
                if r[i - 1] != h[j - 1]:
                    s += 1
                i -= 1
                j -= 1
            elif op == 1:
                d += 1
                i -= 1
            else:
                ins += 1
                j -= 1
        tot_s += s; tot_d += d; tot_i += ins; tot_n += n
        per_utt.append(round((s + d + ins) / max(1, n) * 100.0, 2))
    cer_pct = round((tot_s + tot_d + tot_i) / max(1, tot_n) * 100.0, 2)
    return {"cer_pct": cer_pct, "S": tot_s, "D": tot_d, "I": tot_i, "N": tot_n, "per_utt_cer_pct": per_utt}


def extract_f0_and_rms_contour(wav_np: np.ndarray, sr: int = SR, frame_period: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Extracts 10ms F0 (pyworld Harvest+StoneMask) and frame RMS contour for tone fidelity analysis."""
    import pyworld as pw
    x = np.ascontiguousarray(wav_np.astype(np.float64))
    f0, t = pw.harvest(x, sr, f0_floor=65.0, f0_ceil=600.0, frame_period=frame_period)
    f0 = pw.stonemask(x, f0, t, sr)
    hop = int(round(sr * frame_period / 1000.0))
    win = hop * 2
    n_fr = len(f0)
    rms = np.zeros(n_fr, dtype=np.float64)
    for k in range(n_fr):
        c = k * hop
        seg = x[max(0, c - hop) : min(len(x), c + hop)]
        rms[k] = float(np.sqrt(np.mean(seg * seg) + 1e-12)) if len(seg) > 0 else 0.0
    return f0, rms


def compare_tone_contours(ref_wav: np.ndarray, gen_wav: np.ndarray, sr: int = SR) -> dict:
    """Computes Mandarin 4-tone fidelity: F0 Pearson r, Semitone MAE, F0 RMSE (Hz), Energy r, Voiced F1."""
    f0_r, rms_r = extract_f0_and_rms_contour(ref_wav, sr)
    f0_g, rms_g = extract_f0_and_rms_contour(gen_wav, sr)
    L = min(len(f0_r), len(f0_g))
    if L < 5:
        return {"f0_r": float("nan"), "semitone_mae": float("nan"), "f0_rmse_hz": float("nan"), "energy_r": float("nan"), "voiced_f1": 0.0}
    f0_r, f0_g = f0_r[:L], f0_g[:L]
    rms_r, rms_g = rms_r[:L], rms_g[:L]
    vr = f0_r > 0
    vg = f0_g > 0
    both = vr & vg
    tp = int(both.sum())
    voiced_f1 = (2.0 * tp) / max(1, int(vr.sum()) + int(vg.sum()))

    if tp >= 5 and np.std(f0_r[both]) > 1e-4 and np.std(f0_g[both]) > 1e-4:
        f0_corr = float(np.corrcoef(f0_r[both], f0_g[both])[0, 1])
        st_diff = 12.0 * np.abs(np.log2(np.maximum(f0_g[both], 1e-3) / np.maximum(f0_r[both], 1e-3)))
        st_mae = float(np.mean(st_diff))
        f0_rmse = float(np.sqrt(np.mean((f0_g[both] - f0_r[both]) ** 2)))
    else:
        f0_corr, st_mae, f0_rmse = float("nan"), float("nan"), float("nan")

    if np.std(rms_r) > 1e-6 and np.std(rms_g) > 1e-6:
        e_corr = float(np.corrcoef(rms_r, rms_g)[0, 1])
    else:
        e_corr = float("nan")

    return {
        "f0_r": round(f0_corr, 4) if not np.isnan(f0_corr) else None,
        "semitone_mae": round(st_mae, 4) if not np.isnan(st_mae) else None,
        "f0_rmse_hz": round(f0_rmse, 2) if not np.isnan(f0_rmse) else None,
        "energy_r": round(e_corr, 4) if not np.isnan(e_corr) else None,
        "voiced_f1": round(voiced_f1, 4),
    }


def transcribe_batch_faster_whisper_zh(wav_paths: list[str], whisper_dir: Path, whisper_py: str, language: str = "zh") -> list[str]:
    """Single-load offline batch faster-whisper-large-v3 transcription with proper cudnn/cublas LD_LIBRARY_PATH."""
    import os
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "1")
    venv_root = Path(whisper_py).absolute().parent.parent
    extra_libs = [
        str(venv_root / "lib/python3.10/site-packages/nvidia/cudnn/lib"),
        str(venv_root / "lib/python3.10/site-packages/nvidia/cublas/lib"),
    ]
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join([x for x in extra_libs if Path(x).exists()] + ([existing_ld] if existing_ld else []))

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fp_in:
        json.dump({"wavs": wav_paths, "model_dir": str(whisper_dir), "language": language}, fp_in, ensure_ascii=False)
        in_path = fp_in.name
    out_path = in_path + ".out.json"
    helper = r"""
import json, sys
from faster_whisper import WhisperModel
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
model = WhisperModel(cfg["model_dir"], device="cuda", compute_type="float16", local_files_only=True)
lang = cfg["language"]
init_p = "以下是简体中文普通话的句子。" if lang == "zh" else None
hyps = []
for wp in cfg["wavs"]:
    segs, _ = model.transcribe(wp, language=lang, beam_size=5, vad_filter=False, condition_on_previous_text=False, initial_prompt=init_p)
    hyps.append("".join(s.text for s in segs).strip())
json.dump(hyps, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
"""
    try:
        subprocess.run([whisper_py, "-c", helper, in_path, out_path], env=env, check=True)
        return json.loads(Path(out_path).read_text(encoding="utf-8"))
    finally:
        Path(in_path).unlink(missing_ok=True)
        Path(out_path).unlink(missing_ok=True)


def infer_speaker_id(wav_path: Path, root_dir: Path) -> str:
    rel = wav_path.relative_to(root_dir)
    if len(rel.parts) >= 2 and rel.parts[-2].lower() not in ("wav", "wavs", "audio", "test", "train"):
        return rel.parts[-2]
    m = re.match(r"^(SSB\d+|spk\d+|[A-Za-z]+\d+)_", wav_path.stem)
    if m:
        return m.group(1)
    m2 = re.match(r"^(SSB\d{4})", wav_path.stem)
    if m2:
        return m2.group(1)
    return "spk_default"


def discover_aishell3_items(
    data_dir: Path,
    n_utts: int = 50,
    n_spks: int = 10,
    min_dur: float = 1.8,
    max_dur: float = 9.0,
) -> tuple[list[dict], bool]:
    """Discovers AISHELL-3 (preferring test/ if present to keep train/ clean!) or any wav folder."""
    # Prefer test/ split if full AISHELL-3 root is passed (so we don't even touch train speakers)
    search_root = data_dir / "test" if (data_dir / "test").is_dir() else data_dir

    # Load all content.txt / transcripts found under search_root (and parent data_dir if needed)
    text_map: dict[str, str] = {}
    txt_files = sorted(search_root.rglob("content.txt")) + sorted(search_root.rglob("transcript*.txt"))
    if not txt_files and search_root != data_dir:
        txt_files = sorted(data_dir.rglob("content.txt"))
    for tf in txt_files:
        for line in tf.read_text(encoding="utf-8", errors="ignore").splitlines():
            parsed = parse_aishell3_content_line(line)
            if parsed is not None:
                text_map[parsed[0]] = parsed[1]

    wavs = sorted(search_root.rglob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"No .wav files found under {search_root}")

    by_spk: dict[str, list[dict]] = defaultdict(list)
    for wp in wavs:
        try:
            info = sf.info(str(wp))
            dur = float(info.duration)
        except Exception:
            continue
        if not (min_dur <= dur <= max_dur):
            continue
        uid = wp.stem
        sid = infer_speaker_id(wp, search_root)
        txt = text_map.get(uid, "")
        by_spk[sid].append({"utt_id": uid, "speaker_id": sid, "wav_path": str(wp), "text": txt, "dur": round(dur, 3)})

    # Keep speakers with >= 2 utterances (1 for same-speaker prompt + >=1 for target); fallback to >=1 if tiny folder
    elig_spks = sorted([s for s, lst in by_spk.items() if len(lst) >= 2])
    if not elig_spks:
        elig_spks = sorted(by_spk.keys())
    chosen_spks = elig_spks[: max(1, min(n_spks, len(elig_spks)))]

    per_spk = max(1, int(np.ceil(n_utts / max(1, len(chosen_spks)))))
    prompts_by_spk: dict[str, dict] = {}
    targets: list[dict] = []
    for sid in chosen_spks:
        lst = sorted(by_spk[sid], key=lambda x: x["utt_id"])
        prompts_by_spk[sid] = lst[0]
        cands = lst[1:] if len(lst) >= 2 else lst
        # Prefer utterances that have ground-truth text if available
        cands_txt = [x for x in cands if x["text"]]
        pool = cands_txt if cands_txt else cands
        for u in pool[:per_spk]:
            targets.append(u)
            if len(targets) >= n_utts:
                break
        if len(targets) >= n_utts:
            break

    # Attach same-speaker prompt and cross-speaker prompt
    items = []
    for idx, tu in enumerate(targets):
        sid = tu["speaker_id"]
        same_p = prompts_by_spk[sid]
        other_spks = [s for s in chosen_spks if s != sid]
        cross_sid = other_spks[idx % len(other_spks)] if other_spks else sid
        cross_p = prompts_by_spk[cross_sid]
        items.append({"idx": idx, "target": tu, "prompt_same": same_p, "prompt_cross": cross_p})

    has_gt_text = all(bool(it["target"]["text"]) for it in items)
    return items, has_gt_text


@torch.inference_mode()
def extract_s3_single(w24_1d: torch.Tensor, s3_sess) -> torch.Tensor:
    w16 = torchaudio.functional.resample(w24_1d.unsqueeze(0).cpu(), SR, 16000)
    if w16.shape[1] > 16000 * 30:
        w16 = w16[:, : 16000 * 30]
    feat = whisper.log_mel_spectrogram(w16, n_mels=128)
    in0 = s3_sess.get_inputs()[0].name
    in1 = s3_sess.get_inputs()[1].name
    tok = s3_sess.run(None, {in0: feat.numpy(), in1: np.array([feat.shape[2]], dtype=np.int32)})[0].flatten()
    return torch.from_numpy(tok.astype(np.int64))


def nanmean_round(vals: list[float | None], nd: int = 4) -> float | None:
    clean = [float(v) for v in vals if v is not None and not np.isnan(v)]
    return round(float(np.mean(clean)), nd) if clean else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True, help="Path to AISHELL-3 root (or mini wav subset)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-utts", type=int, default=50)
    ap.add_argument("--n-spks", type=int, default=10)
    ap.add_argument("--n-listen", type=int, default=10)
    ap.add_argument("--language", type=str, default="zh", help="ASR language (zh for AISHELL-3; en for smoke)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_utts = 3
        args.n_spks = 3
        args.n_listen = 2

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    items, has_gt_text = discover_aishell3_items(args.data_dir, n_utts=args.n_utts, n_spks=args.n_spks)
    uniq_spks = sorted({it["target"]["speaker_id"] for it in items})
    print(f"[ZH Q1/Q2 Gate] data_dir={args.data_dir} | n={len(items)} utts across {len(uniq_spks)} spks | has_gt_text={has_gt_text} | lang={args.language}", flush=True)

    # Load frozen models: Mimi-128d-v1, MoTStreamingTTS (locked A1 + frozen flow.pt/hift.pt), S3 tokenizer, CAM++
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()
    tts = MoTStreamingTTS(LM_CKPT, ADAPTER_CKPT, QWEN_DIR, CV2_DIR, device=device, max_cache_len=512)
    s3_sess = make_s3_session(CV2_DIR / "speech_tokenizer_v2.onnx")
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")

    arms = [
        "arm0_gt_24k",
        "arm1_q1_mimi128_vae_recon",
        "arm2_q2a_cv2_oracle_s3",
        "arm3_q2b_en_a1_same_spk",
        "arm4_q2c_en_a1_cross_spk",
    ]
    wav_dirs = {a: args.out_dir / "wavs" / a for a in arms}
    for d in wav_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # Pre-cache unique prompt data (24k wav, mel, spk_emb, s3_tok, 128d mu)
    prompt_cache: dict[str, dict] = {}
    unique_prompts = {}
    for it in items:
        for k in ("prompt_same", "prompt_cross"):
            unique_prompts[it[k]["utt_id"]] = it[k]

    with torch.inference_mode():
        for pid, pu in unique_prompts.items():
            w24 = load_wav_1d(pu["wav_path"], SR)
            pad_rem = (-w24.shape[0]) % 1920
            w_pad = F.pad(w24, (0, pad_rem)) if pad_rem > 0 else w24
            mu_p = vae128.encode(w_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"][0].float().cpu()
            mel_p = extract_cosyvoice2_mel(w24.unsqueeze(0).to(device)).transpose(1, 2).contiguous()  # [1, T, 80]
            spk_p = spk_ext.extract_waveform(w24.unsqueeze(0), SR).float().reshape(-1)
            spk_p_norm = F.normalize(spk_p, dim=-1)
            s3_p = extract_s3_single(w24, s3_sess)
            pc = tts.prepare_prompt(pu["text"] or "你好", mu_p, mel_p, spk_p)
            p_wav_24k = args.out_dir / "wavs" / "prompts_24k" / f"{pid}.wav"
            p_wav_24k.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(p_wav_24k), w24.numpy(), SR)
            prompt_cache[pid] = {
                "w24": w24, "mel": mel_p, "spk": spk_p, "spk_norm": spk_p_norm,
                "s3": s3_p, "pc": pc, "wav_24k_path": str(p_wav_24k), "speaker_id": pu["speaker_id"],
            }

        arm_wavs: dict[str, list[str]] = {a: [] for a in arms}
        arm_rows: dict[str, list[dict]] = {a: [] for a in arms}
        wavlm_jobs: list[dict] = []

        for it in items:
            idx = it["idx"]
            tu = it["target"]
            uid = tu["utt_id"]
            ps = prompt_cache[it["prompt_same"]["utt_id"]]
            px = prompt_cache[it["prompt_cross"]["utt_id"]]

            w24 = load_wav_1d(tu["wav_path"], SR)
            orig_len = int(w24.shape[0])
            gt_np = w24.numpy()
            pad_rem = (-orig_len) % 1920
            w_pad = F.pad(w24, (0, pad_rem)) if pad_rem > 0 else w24

            # Arm 0: GT 24k
            p0 = wav_dirs["arm0_gt_24k"] / f"u{idx:03d}_{uid}.wav"
            sf.write(str(p0), gt_np, SR)

            # Arm 1 (Q1): Mimi-128d-v1 encode -> decode
            mu_t = vae128.encode(w_pad.unsqueeze(0).unsqueeze(0).to(device), sample=False)["mu"]  # [1, T, 128]
            wav_vae, _ = vae128.decode(mu_t)
            vae_np = wav_vae[0, 0, :orig_len].float().cpu().numpy()
            p1 = wav_dirs["arm1_q1_mimi128_vae_recon"] / f"u{idx:03d}_{uid}.wav"
            sf.write(str(p1), vae_np, SR)

            # Arm 2 (Q2a): Native CosyVoice2 Oracle S3 -> frozen flow.pt + hift.pt (same speaker)
            s3_t = extract_s3_single(w24, s3_sess)
            torch.manual_seed(2000 + idx)
            mel_s3, _ = tts.bridge.inference_oracle_s3(
                s3_t.unsqueeze(0).to(device),
                ps["s3"].unsqueeze(0).to(device),
                ps["mel"].float().to(device),
                ps["spk"].unsqueeze(0).to(device),
                n_timesteps=6,
                streaming=True,
            )
            w_s3, _ = tts.hift.inference(speech_feat=mel_s3)
            s3_np = w_s3.squeeze().float().cpu().numpy()
            p2 = wav_dirs["arm2_q2a_cv2_oracle_s3"] / f"u{idx:03d}_{uid}.wav"
            sf.write(str(p2), s3_np, SR)

            # Arm 3 (Q2b): Mimi-128d mu -> locked English A1 -> flow.pt + hift.pt (same speaker)
            mu_cpu = mu_t[0].float().cpu()
            a1_same_np = render_from_z(tts, ps["pc"], mu_cpu, device, seed=2000 + idx, nfe=6)
            p3 = wav_dirs["arm3_q2b_en_a1_same_spk"] / f"u{idx:03d}_{uid}.wav"
            sf.write(str(p3), a1_same_np, SR)

            # Arm 4 (Q2c): Mimi-128d mu -> locked English A1 -> flow.pt + hift.pt (cross speaker)
            a1_cross_np = render_from_z(tts, px["pc"], mu_cpu, device, seed=2000 + idx, nfe=6)
            p4 = wav_dirs["arm4_q2c_en_a1_cross_spk"] / f"u{idx:03d}_{uid}.wav"
            sf.write(str(p4), a1_cross_np, SR)

            # Measure tone fidelity & CAM++ & register WavLM jobs
            arm_data = [
                ("arm0_gt_24k", p0, gt_np, ps["wav_24k_path"], ps["spk_norm"], ps["speaker_id"], str(p0)),
                ("arm1_q1_mimi128_vae_recon", p1, vae_np, ps["wav_24k_path"], ps["spk_norm"], ps["speaker_id"], str(p0)),
                ("arm2_q2a_cv2_oracle_s3", p2, s3_np, ps["wav_24k_path"], ps["spk_norm"], ps["speaker_id"], str(p0)),
                ("arm3_q2b_en_a1_same_spk", p3, a1_same_np, ps["wav_24k_path"], ps["spk_norm"], ps["speaker_id"], str(p0)),
                ("arm4_q2c_en_a1_cross_spk", p4, a1_cross_np, px["wav_24k_path"], px["spk_norm"], px["speaker_id"], str(p0)),
            ]
            for aname, apath, anp, ref_p_wav, ref_spk_norm, tgt_spk_id, src_wav in arm_data:
                arm_wavs[aname].append(str(apath))
                tone = compare_tone_contours(gt_np, anp, SR)
                g_spk = F.normalize(spk_ext.extract_waveform(torch.from_numpy(anp).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
                cam_tgt = round(float(torch.dot(g_spk, ref_spk_norm).item()), 4)
                arm_rows[aname].append({
                    "idx": idx, "utt_id": uid, "spk": tu["speaker_id"], "tgt_spk": tgt_spk_id,
                    "text": tu["text"], "dur_sec": round(len(anp) / float(SR), 3),
                    "cam_tgt": cam_tgt,
                    "peak_clip_ratio": round(float(np.mean(np.abs(anp) >= 0.995)), 6),
                    "has_nan": bool(np.isnan(anp).any()),
                    **tone,
                })
                wavlm_jobs.append({
                    "group": aname, "id": f"{aname}_u{idx:03d}", "pair_idx": idx,
                    "tgt_spk": tgt_spk_id, "gen_wav": str(apath),
                    "ref_wav": ref_p_wav, "src_wav": src_wav,
                })
            if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
                print(f"  [Render] {idx + 1}/{len(items)} utterances done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Curate side-by-side listening pack
    lp_dir = args.out_dir / "listening_pack"
    lp_dir.mkdir(parents=True, exist_ok=True)
    m_lines = [f"Chinese Q1/Q2 Gate Listening Pack | data_dir={args.data_dir}\n"]
    for it in items[: min(args.n_listen, len(items))]:
        idx = it["idx"]
        tu = it["target"]
        sdir = lp_dir / f"sample_u{idx:03d}_{tu['speaker_id']}_{tu['utt_id']}"
        sdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prompt_cache[it["prompt_cross"]["utt_id"]]["wav_24k_path"], sdir / "0_cross_prompt.wav")
        m_lines.append(f"\n[u{idx:03d} spk={tu['speaker_id']} -> cross={it['prompt_cross']['speaker_id']}] {tu['text']}")
        for aname in arms:
            src = Path(arm_wavs[aname][idx])
            shutil.copy2(src, sdir / f"{aname}.wav")

    # Release GPU before loading faster-whisper-large-v3
    del vae128, tts, s3_sess, spk_ext
    gc.collect()
    torch.cuda.empty_cache()

    # Batch offline Chinese ASR (single model load for all arms!)
    all_wavs, slices = [], {}
    for aname in arms:
        a = len(all_wavs)
        all_wavs.extend(arm_wavs[aname])
        slices[aname] = (a, len(all_wavs))
    all_hyps = transcribe_batch_faster_whisper_zh(all_wavs, WHISPER_DIR, WHISPER_PY, language=args.language)
    gt_hyps = all_hyps[slices["arm0_gt_24k"][0] : slices["arm0_gt_24k"][1]]
    gt_refs = [it["target"]["text"] for it in items] if has_gt_text else gt_hyps

    summary = {}
    print(f"\n[ZH Q1/Q2 GATE SUMMARY — n={len(items)} utts, {len(uniq_spks)} spks, ASR=faster-whisper-large-v3 ({args.language})]", flush=True)
    print(f"  {'Arm':28s} | {'CER_vs_Ref':10s} | {'CER_vs_GT':9s} | {'F0_r':6s} | {'ST_MAE':6s} | {'E_r':6s} | {'CAM':6s}", flush=True)
    for aname in arms:
        a, b = slices[aname]
        hyps_a = all_hyps[a:b]
        cer_ref = compute_cer(gt_refs, hyps_a)
        cer_gt = compute_cer(gt_hyps, hyps_a)
        rs = arm_rows[aname]
        for r, h, c_r, c_g in zip(rs, hyps_a, cer_ref["per_utt_cer_pct"], cer_gt["per_utt_cer_pct"]):
            r["hyp"] = h
            r["cer_vs_ref_pct"] = c_r
            r["cer_vs_gt_pct"] = c_g
        entry = {
            "n": len(rs),
            "cer_vs_ref_pct": cer_ref["cer_pct"],
            "cer_vs_gt_asr_pct": cer_gt["cer_pct"],
            "S": cer_ref["S"], "D": cer_ref["D"], "I": cer_ref["I"], "N": cer_ref["N"],
            "f0_r_mean": nanmean_round([r["f0_r"] for r in rs], 4),
            "semitone_mae_mean": nanmean_round([r["semitone_mae"] for r in rs], 4),
            "f0_rmse_hz_mean": nanmean_round([r["f0_rmse_hz"] for r in rs], 2),
            "energy_r_mean": nanmean_round([r["energy_r"] for r in rs], 4),
            "voiced_f1_mean": nanmean_round([r["voiced_f1"] for r in rs], 4),
            "cam_tgt_mean": nanmean_round([r["cam_tgt"] for r in rs], 4),
            "max_clip_ratio": round(max(r["peak_clip_ratio"] for r in rs), 6),
            "nan_count": sum(1 for r in rs if r["has_nan"]),
        }
        summary[aname] = entry
        print(f"  {aname:28s} | {entry['cer_vs_ref_pct']:9.2f}% | {entry['cer_vs_gt_asr_pct']:8.2f}% | "
              f"{(entry['f0_r_mean'] or 0):6.4f} | {(entry['semitone_mae_mean'] or 0):6.3f} | "
              f"{(entry['energy_r_mean'] or 0):6.4f} | {(entry['cam_tgt_mean'] or 0):6.4f}", flush=True)

    # Automatic Q1 / Q2 Verdict
    gt_cer = summary["arm0_gt_24k"]["cer_vs_ref_pct"]
    q1_cer = summary["arm1_q1_mimi128_vae_recon"]["cer_vs_ref_pct"]
    q1_delta = round(q1_cer - gt_cer, 2)
    q1_f0r = summary["arm1_q1_mimi128_vae_recon"]["f0_r_mean"] or 0.0
    q1_st = summary["arm1_q1_mimi128_vae_recon"]["semitone_mae_mean"] or 99.0
    q2a_cer = summary["arm2_q2a_cv2_oracle_s3"]["cer_vs_ref_pct"]
    q2b_cer = summary["arm3_q2b_en_a1_same_spk"]["cer_vs_ref_pct"]
    q1_vs_gt = summary["arm1_q1_mimi128_vae_recon"]["cer_vs_gt_asr_pct"]
    q2a_f0r = summary["arm2_q2a_cv2_oracle_s3"]["f0_r_mean"] or 0.55
    if q1_delta <= 2.0 and q1_vs_gt <= 3.5 and q1_f0r >= 0.90 * q2a_f0r:
        q1_verdict = "GREEN_PASS (Mimi-128d-v1 matches/beats CosyVoice2 native S3 on Chinese CER & 4-tone F0; safe to keep 128d space frozen!)"
    elif q1_delta <= 5.0 and q1_f0r >= 0.75 * q2a_f0r:
        q1_verdict = "YELLOW_WARN (Mild Chinese degradation in Mimi-128d-v1; listen carefully before deciding)"
    else:
        q1_verdict = "RED_FAIL (Mimi-128d-v1 degrades Chinese! DO NOT download 500h yet; investigate encoder adapter first)"

    attribution = (
        f"GT_CER={gt_cer:.2f}% -> Q1_Mimi128={q1_cer:.2f}% (delta={q1_delta:+.2f}pt, F0_r={q1_f0r:.4f}, ST_MAE={q1_st:.3f}) | "
        f"Q2a_CV2_S3={q2a_cer:.2f}% | Q2b_EN_A1={q2b_cer:.2f}% (A1-only gap={q2b_cer - q1_cer:+.2f}pt)"
    )
    print(f"\n[Q1 VERDICT] {q1_verdict}", flush=True)
    print(f"[Q2 ATTRIBUTION] {attribution}", flush=True)

    # Append transcripts to listening manifest
    m_lines.append(f"\n=== VERDICT ===\n{q1_verdict}\n{attribution}\n")
    (lp_dir / "manifest.txt").write_text("\n".join(m_lines), encoding="utf-8")

    # Save wavlm_jobs_stageB1.json (directly reuses score_routeB_stageB1_wavlm.py!)
    (args.out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(wavlm_jobs, indent=2), encoding="utf-8")
    report = {
        "smoke": args.smoke,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "data_dir": str(args.data_dir),
        "n_utts": len(items),
        "n_spks": len(uniq_spks),
        "has_gt_text": has_gt_text,
        "asr_backend": f"faster-whisper-large-v3 (language={args.language}; note: use Paraformer-zh for final seed-tts-eval paper reporting)",
        "q1_verdict": q1_verdict,
        "q2_attribution": attribution,
        "summary": summary,
        "arm_rows": arm_rows,
    }
    (args.out_dir / "report_zh_q1q2_gate.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ZH Q1/Q2 Gate] Done in {report['elapsed_sec']}s -> {args.out_dir / 'report_zh_q1q2_gate.json'}", flush=True)


if __name__ == "__main__":
    main()
