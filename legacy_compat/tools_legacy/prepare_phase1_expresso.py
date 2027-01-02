"""Phase 1 Data Prep: Download Expresso (hf-mirror), Resample 48k->24k, Run v1/v2 VAE OOD Gate,
Extract Latents + CAM++ Embeddings, and Build Anti-Shortcut Phase 1 Manifests (LibriTTS-Parler + Expresso).
"""

from __future__ import annotations

import io
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from huggingface_hub import HfApi, hf_hub_download

from mot_speech.codec.mimi_vae import HOP, SR, load_mimi_vae
from mot_speech.utils.speaker_utils import CampplusExtractor
from mot_speech.codec.audio_losses import MultiScaleMel
from mot_speech.utils.wer_eval import compute_sdi, normalize_wer_text, transcribe_batch_faster_whisper

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
DATASETS = Path("/home/guozhengwei/datasets")
EXP_HF_DIR = DATASETS / "expresso_hf"
EXP_WAV_DIR = DATASETS / "expresso_24k/wavs"
PARLER_DIR = DATASETS / "parler_libritts_r_tags"

MAN_DIR = ROOT / "runs/mot-v1/manifests"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
V2_CKPT = ROOT / "runs/mimi-vae/mimi-vae-32d-v2-dec/last.pt"
MIMI_DIR = ROOT / "pretrained_models/mimi"
CAMPPLUS = ROOT / "pretrained_models/acoustic_backend/campplus.onnx"
WHISPER_DIR = Path("/home/guozhengwei/projects/DiTReducio/checkpoints/eval/faster-whisper-large-v3")
WHISPER_PY = "/home/guozhengwei/projects/DiTReducio/.venv/bin/python"


def download_expresso() -> list[Path]:
    EXP_HF_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi(endpoint="https://hf-mirror.com")
    info = api.dataset_info("ylacombe/expresso", files_metadata=True)
    parquets = sorted(f.rfilename for f in info.siblings if f.rfilename.startswith("read/") and f.rfilename.endswith(".parquet"))
    print(f"[Expresso] Found {len(parquets)} read parquet shards on hf-mirror.com", flush=True)
    local_files = []
    for idx, fn in enumerate(parquets):
        dst = EXP_HF_DIR / fn
        if dst.exists() and dst.stat().st_size > 1_000_000:
            print(f"  [{idx+1}/{len(parquets)}] Cached: {fn}", flush=True)
            local_files.append(dst)
            continue
        print(f"  [{idx+1}/{len(parquets)}] Downloading {fn}...", flush=True)
        p = hf_hub_download(
            "ylacombe/expresso",
            filename=fn,
            repo_type="dataset",
            local_dir=str(EXP_HF_DIR),
        )
        local_files.append(Path(p))
        time.sleep(1.5)
    return local_files


def decode_and_resample_expresso(parquet_files: list[Path]) -> dict[str, dict]:
    EXP_WAV_DIR.mkdir(parents=True, exist_ok=True)
    meta_cache = EXP_WAV_DIR.parent / "utterances_24k.json"
    if meta_cache.exists():
        utts = json.loads(meta_cache.read_text(encoding="utf-8"))
        print(f"[Expresso] Loaded cached 24k metadata: {len(utts)} utts", flush=True)
        return utts

    utts: dict[str, dict] = {}
    style_counts = Counter()
    spk_counts = Counter()
    skipped = 0

    for pf in parquet_files:
        tbl = pq.read_table(pf)
        cols = tbl.column_names
        print(f"[Expresso] Processing {pf.name}: rows={tbl.num_rows}, cols={cols}", flush=True)
        n_rows = tbl.num_rows
        for i in range(n_rows):
            uid = str(tbl["id"][i].as_py())
            text = str(tbl["text"][i].as_py() or "").strip()
            style = str(tbl["style"][i].as_py() or "default").strip().lower()
            spk = str(tbl["speaker_id"][i].as_py() or uid.split("_")[0]).strip()
            if not text:
                skipped += 1
                continue

            wav_p = EXP_WAV_DIR / f"{uid}.wav"
            if not wav_p.exists():
                audio_obj = tbl["audio"][i].as_py()
                if isinstance(audio_obj, dict) and audio_obj.get("bytes") is not None:
                    data, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
                elif isinstance(audio_obj, dict) and audio_obj.get("array") is not None:
                    data = np.asarray(audio_obj["array"], dtype=np.float32)
                    sr = int(audio_obj["sampling_rate"])
                else:
                    skipped += 1
                    continue
                if data.ndim > 1:
                    data = data.mean(axis=-1)
                w = torch.from_numpy(data)
                if sr != SR:
                    w = torchaudio.functional.resample(w, sr, SR)
                dur = w.numel() / float(SR)
                if dur < 0.5 or dur > 15.0:
                    skipped += 1
                    continue
                # Peak normalize only if clipping
                pk = w.abs().max().item()
                if pk > 0.99:
                    w = w * (0.99 / pk)
                sf.write(str(wav_p), w.numpy(), SR, subtype="PCM_16")
                num_samples = w.numel()
            else:
                info = sf.info(str(wav_p))
                num_samples = info.frames
                dur = num_samples / float(SR)
                if dur < 0.5 or dur > 15.0:
                    skipped += 1
                    continue

            utts[uid] = {
                "utt_id": uid,
                "split": "expresso-read",
                "speaker_id": f"exp_{spk}",
                "raw_speaker_id": spk,
                "style": style,
                "wav_path": str(wav_p),
                "text": text,
                "normalized_text": text,
                "sample_rate": SR,
                "num_samples": int(num_samples),
                "duration": round(dur, 4),
            }
            style_counts[style] += 1
            spk_counts[spk] += 1

    meta_cache.write_text(json.dumps(utts, indent=2, ensure_ascii=False), encoding="utf-8")
    tot_h = sum(u["duration"] for u in utts.values()) / 3600.0
    print(f"[Expresso] Saved {len(utts)} utts ({tot_h:.2f}h), skipped={skipped}", flush=True)
    print(f"  Speakers: {dict(spk_counts)}", flush=True)
    print(f"  Styles  : {dict(style_counts)}", flush=True)
    return utts


@torch.no_grad()
def run_expresso_vae_ood_gate(utts: dict[str, dict], vae, spk_ext: CampplusExtractor, device: torch.device) -> dict:
    """Test frozen v1 encoder + v2_last20k decoder on 5 clips per Expresso style (check OOD!)."""
    by_style: dict[str, list[dict]] = defaultdict(list)
    for u in sorted(utts.values(), key=lambda x: x["utt_id"]):
        by_style[u["style"]].append(u)

    mel_fn = MultiScaleMel().to(device)
    out_dir = ROOT / "runs/mot-v1/phase1_expresso_vae_ood_wavs"
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = []
    for st in sorted(by_style.keys()):
        # Pick 5 clips spread across speakers
        cands = by_style[st]
        step = max(1, len(cands) // 5)
        for u in cands[::step][:5]:
            selected.append(u)

    wav_paths = []
    recs = []
    for u in selected:
        w_np, sr = sf.read(u["wav_path"], dtype="float32")
        w = torch.from_numpy(w_np)
        orig_n = w.numel()
        w_pad = F.pad(w, (0, (-orig_n) % HOP)).to(device).view(1, 1, -1)
        mu = vae.encode(w_pad, sample=False)["mu"]
        y_hat, _ = vae.decode(mu)
        y = y_hat[0, 0, :orig_n].clamp(-1.0, 1.0)
        mel_v = mel_fn(y.unsqueeze(0), w.unsqueeze(0).to(device)).item()

        y_cpu = y.cpu().float()
        out_wav = out_dir / f"{u['style']}__{u['utt_id']}.wav"
        sf.write(str(out_wav), y_cpu.numpy(), SR, subtype="PCM_16")
        wav_paths.append(str(out_wav))

        s_gt = spk_ext.extract_file(u["wav_path"])
        s_re = spk_ext.extract_waveform(y_cpu, SR)
        sim_r = F.cosine_similarity(s_gt.view(1, -1), s_re.view(1, -1)).item()
        recs.append({"utt_id": u["utt_id"], "style": u["style"], "text": u["text"], "mel": mel_v, "sim_resyn": sim_r})

    hyps = transcribe_batch_faster_whisper(wav_paths, WHISPER_DIR, WHISPER_PY)
    per_style: dict[str, dict] = defaultdict(lambda: {"S": 0, "D": 0, "I": 0, "N": 0, "mel": [], "sim": []})
    for r, hyp in zip(recs, hyps):
        ref_w = normalize_wer_text(r["text"]).split()
        hyp_w = normalize_wer_text(hyp).split()
        s, d, ins, n = compute_sdi(ref_w, hyp_w)
        r["hyp"] = hyp
        r["wer"] = (s + d + ins) / max(1, n)
        ps = per_style[r["style"]]
        ps["S"] += s; ps["D"] += d; ps["I"] += ins; ps["N"] += n
        ps["mel"].append(r["mel"]); ps["sim"].append(r["sim_resyn"])

    summary = {}
    print("\n=== [Expresso OOD Gate] Frozen v1 Encoder + v2_last20k Decoder (5 clips/style) ===", flush=True)
    for st in sorted(per_style.keys()):
        ps = per_style[st]
        wer = (ps["S"] + ps["D"] + ps["I"]) / max(1, ps["N"])
        mel_m = sum(ps["mel"]) / len(ps["mel"])
        sim_m = sum(ps["sim"]) / len(ps["sim"])
        summary[st] = {"n": len(ps["mel"]), "wer": round(wer, 4), "mel_l1": round(mel_m, 4), "sim_resyn": round(sim_m, 4)}
        print(f"  style={st:12s} | n={len(ps['mel'])} | WER={wer*100:5.2f}% | mel_l1={mel_m:.4f} | SIM_resyn={sim_m:.4f}", flush=True)

    out_json = ROOT / "runs/mot-v1/phase1_expresso_vae_ood.json"
    out_json.write_text(json.dumps({"per_style": summary, "records": recs}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved OOD gate -> {out_json}", flush=True)
    return summary


@torch.no_grad()
def extract_expresso_latents_and_spk(utts: dict[str, dict], vae, spk_ext: CampplusExtractor, device: torch.device):
    lat_path = MAN_DIR / "latents_expresso.pt"
    spk_path = MAN_DIR / "spk_expresso.pt"
    if lat_path.exists() and spk_path.exists():
        print(f"[Expresso] Latents & spk already exist: {lat_path}, {spk_path}", flush=True)
        return

    latents = {}
    spks = {}
    uids = sorted(utts.keys())
    t0 = time.perf_counter()
    for idx, uid in enumerate(uids):
        u = utts[uid]
        w_np, _ = sf.read(u["wav_path"], dtype="float32")
        w = torch.from_numpy(w_np)
        pad = (HOP - (w.numel() % HOP)) % HOP
        w_pad = F.pad(w, (0, pad)).to(device).view(1, 1, -1)
        mu = vae.encode(w_pad, sample=False)["mu"][0].cpu().to(torch.float16)
        latents[uid] = mu
        spks[uid] = spk_ext.extract_file(u["wav_path"]).cpu().float()
        if (idx + 1) % 1000 == 0 or (idx + 1) == len(uids):
            print(f"  [extract] {idx+1}/{len(uids)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    torch.save({"latents": latents, "latent_dim": 32, "hz": 12.5, "source": "expresso_read_v1enc"}, lat_path)
    torch.save(spks, spk_path)
    print(f"[Expresso] Saved {len(latents)} latents -> {lat_path} & spks -> {spk_path}", flush=True)


def build_expresso_manifests(utts: dict[str, dict]):
    """Build Neutral->Expressive anti-shortcut train & dev manifests for Expresso."""
    rng = random.Random(42)
    by_spk_style: dict[tuple[str, str], list[str]] = defaultdict(list)
    for uid, u in sorted(utts.items()):
        by_spk_style[(u["speaker_id"], u["style"])].append(uid)

    train_uids, dev_uids = set(), set()
    for (spk, st), lst in sorted(by_spk_style.items()):
        lst_s = list(lst)
        rng.shuffle(lst_s)
        n_dev = max(2, int(round(len(lst_s) * 0.10)))
        dev_uids.update(lst_s[:n_dev])
        train_uids.update(lst_s[n_dev:])

    # Index default (neutral) prompts per speaker for train and dev separately (strict zero leakage!)
    def make_pairs(uid_set: set[str], split_name: str) -> dict:
        def_by_spk: dict[str, list[str]] = defaultdict(list)
        all_by_spk: dict[str, list[str]] = defaultdict(list)
        for uid in sorted(uid_set):
            u = utts[uid]
            all_by_spk[u["speaker_id"]].append(uid)
            if u["style"] == "default":
                def_by_spk[u["speaker_id"]].append(uid)

        pairs = []
        sub_utts = {}
        for uid in sorted(uid_set):
            u = utts[uid]
            spk = u["speaker_id"]
            cands = [c for c in def_by_spk.get(spk, []) if c != uid]
            if not cands:
                cands = [c for c in all_by_spk[spk] if c != uid]
            if not cands:
                continue
            p_uid = rng.choice(cands)
            sub_utts[uid] = u
            sub_utts[p_uid] = utts[p_uid]
            pairs.append({
                "prompt_utt_id": p_uid,
                "target_utt_id": uid,
                "speaker_id": spk,
                "source": "expresso",
                "style": u["style"],
                "prompt_style": utts[p_uid]["style"],
            })
        return {"split": split_name, "utterances": sub_utts, "pairs": pairs}

    tr_pkg = make_pairs(train_uids, "expresso_train")
    dv_pkg = make_pairs(dev_uids, "expresso_dev")
    (MAN_DIR / "phase1_expresso_train.json").write_text(json.dumps(tr_pkg, indent=2, ensure_ascii=False), encoding="utf-8")
    (BENCH_DIR / "expresso_dev.json").write_text(json.dumps(dv_pkg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Expresso] Manifests ready: train_pairs={len(tr_pkg['pairs'])}, dev_pairs={len(dv_pkg['pairs'])}", flush=True)


def build_libritts_parler_tags():
    """Attach Parler-TTS prosody tags (speaking_rate, pitch, speech_monotony) to our 201.3h manifests
    and build anti-shortcut cross-prosody prompt pairs."""
    tags: dict[str, dict] = {}
    for pf in sorted(PARLER_DIR.rglob("*.parquet")):
        tbl = pq.read_table(pf, columns=["id", "speaking_rate", "pitch", "speech_monotony", "gender", "utterance_pitch_mean", "utterance_pitch_std"])
        ids = tbl["id"].to_pylist()
        rates = tbl["speaking_rate"].to_pylist()
        pitches = tbl["pitch"].to_pylist()
        monos = tbl["speech_monotony"].to_pylist()
        genders = tbl["gender"].to_pylist()
        f0m = tbl["utterance_pitch_mean"].to_pylist()
        f0s = tbl["utterance_pitch_std"].to_pylist()
        for i, uid in enumerate(ids):
            tags[str(uid)] = {
                "speaking_rate": str(rates[i] or "moderate speed"),
                "pitch": str(pitches[i] or "moderate pitch"),
                "speech_monotony": str(monos[i] or "moderate intonation"),
                "gender": str(genders[i] or ""),
                "f0_mean": float(f0m[i]) if f0m[i] is not None else 0.0,
                "f0_std": float(f0s[i]) if f0s[i] is not None else 0.0,
            }

    out_p = MAN_DIR / "libritts_parler_prosody_tags.json"
    matched_tags = {}
    for mf in ["train_100h_orig.json", "train_360h_orig.json"]:
        d = json.loads((MAN_DIR / mf).read_text(encoding="utf-8"))
        for uid in d["utterances"].keys():
            if uid in tags:
                matched_tags[uid] = tags[uid]
    out_p.write_text(json.dumps(matched_tags, ensure_ascii=False), encoding="utf-8")
    print(f"[LibriTTS-Parler] Saved prosody tags for {len(matched_tags)} utts -> {out_p}", flush=True)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 1 Prep] Device={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}", flush=True)

    build_libritts_parler_tags()
    parquets = download_expresso()
    utts = decode_and_resample_expresso(parquets)

    vae = load_mimi_vae(str(V2_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    spk_ext = CampplusExtractor(CAMPPLUS, num_threads=2)

    run_expresso_vae_ood_gate(utts, vae, spk_ext, device)
    extract_expresso_latents_and_spk(utts, vae, spk_ext, device)
    build_expresso_manifests(utts)
    print("\n[Phase 1 Data Prep DONE]", flush=True)


if __name__ == "__main__":
    main()
