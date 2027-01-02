"""Phase 7 Sealed Test-Set Evaluation in Unified Eager (NO CUDAGraph) Mode.

Evaluates Base (12.5 Hz, NFE=4, CFG=0.7), Quality-Tier (I2 + 12.5 Hz, NFE=1, CFG=0.0),
and Fast-Tier (I1 joint256 + I2, NFE=1, CFG=0.0) on:
  - sealed_test_zh (n=240 across 24 never-seen AISHELL-3 speakers)
  - sealed_test300_en (n=300 EN pairs)
with StaticCUDAGraphDecoder completely disabled (pure eager PyTorch forward) on ALL arms
for strictly fair, same-unit RTF, TTFA_chunk, TTFA_audible, ASR, CAM++, and WavLM-TDNN comparison.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import types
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
from tools.eval_phase6_a1_494h_gate import utt_errs_pct
from tools.eval_phase6_prompt_trim import first_active_offset_ms
from tools.eval_phase7_i1_block_ar import BlockStreamingTTS
from tools.eval_phase7_i2_flow import attach_flow_profiler_and_ckpt
from tools.eval_step54_bilingual_e2e import compute_en_wer, load_wav_1d, pct_stats, transcribe_paraformer_zh
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_phase4_2_llm_probes import CV2_DIR, ROOT
from tools.run_zh_q1q2_gate import compute_cer

MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
MIMI_DIR = ROOT / "pretrained_models/mimi"
VAE128_CKPT = ROOT / "runs/mimi-vae/mimi-vae-128d-v1/last.pt"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
SEALED_ZH_JSON = ROOT / "runs/mot-v2-bilingual/data_phase2/sealed_test_zh.json"


def disable_cudagraph(cg_dec) -> None:
    """Replaces CUDAGraph replay with direct eager speech_decoder forward on all arms."""
    @torch.inference_mode()
    def eager_step(self_cg, step_emb: torch.Tensor, cache_idx: int, pos_2: torch.Tensor) -> torch.Tensor:
        self_cg.buf_mask[:, :, :, cache_idx] = 0.0
        self_cg.buf_cpos.fill_(cache_idx)
        self_cg.buf_pos[:, 0].copy_(pos_2)
        out = self_cg.speech_decoder(
            inputs_embeds=step_emb,
            attention_mask=self_cg.buf_mask,
            position_ids=self_cg.buf_pos,
            past_key_values=self_cg.static_cache,
            cache_position=self_cg.buf_cpos,
            use_cache=True,
        )
        return out.last_hidden_state[:, -1]

    cg_dec.step = types.MethodType(eager_step, cg_dec)


def run_arm(
    tag: str,
    lm_ckpt: Path,
    adapter_ckpt: Path,
    flow_ckpt: Path | None,
    flow_nfe: int,
    cfg_rate: float,
    is_block: bool,
    out_dir: Path,
    n_zh: int,
    n_en: int,
    device: torch.device,
) -> dict:
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    vae128 = load_mimi_vae(str(VAE128_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
    vae128.eval()

    sz_ds = json.loads(SEALED_ZH_JSON.read_text(encoding="utf-8"))
    t3_ds = json.loads((BENCH_DIR / "test300.json").read_text(encoding="utf-8"))
    t3_lats = torch.load(BENCH_DIR / "latents_test300_128d.pt", map_location="cpu", weights_only=True)["latents"]
    t3_spks = torch.load(BENCH_DIR / "spk_test300.pt", map_location="cpu", weights_only=True)

    if is_block:
        tts_obj = BlockStreamingTTS(lm_ckpt, adapter_ckpt, device=device, max_cache_len=768)
        tts_host = tts_obj._host
    else:
        tts_obj = MoTStreamingTTS(lm_ckpt, adapter_ckpt, MODEL_DIR, CV2_DIR, device=device, max_cache_len=768)
        tts_host = tts_obj

    disable_cudagraph(tts_obj.cg_dec)
    prof = attach_flow_profiler_and_ckpt(tts_host, flow_ckpt, cfg_rate)

    # Warmup 2 utts (excluded from stats)
    p0 = t3_ds["pairs"][0]
    pu0 = p0["prompt_utt_id"]
    pw0 = load_wav_1d(t3_ds["utterances"][pu0]["wav_path"], SR)
    pm0 = extract_cosyvoice2_mel(pw0.unsqueeze(0)).squeeze(0).transpose(0, 1).cpu()
    pc0 = tts_obj.prepare_prompt(t3_ds["utterances"][pu0]["text"], t3_lats[pu0], pm0, t3_spks[pu0])
    for _ in range(2):
        if is_block:
            _ = tts_obj.synthesize_stream(pc0, t3_ds["utterances"][p0["target_utt_id"]]["text"], flow_nfe=flow_nfe, seed=42)
        else:
            for _c in tts_obj.synthesize_stream(pc0, t3_ds["utterances"][p0["target_utt_id"]]["text"], chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=flow_nfe, seed=42):
                pass

    def _run_items(sub_tag: str, items: list[dict], seed_base: int) -> dict:
        sdir = out_dir / tag / sub_tag
        sdir.mkdir(parents=True, exist_ok=True)
        wavs, refs, rtf_l, tc_l, ta_l, cam_l, plr_l, fcm_l, jobs = [], [], [], [], [], [], [], [], []
        for idx, it in enumerate(items):
            prof["call_ms"].clear()
            prof["first_chunk_ms"] = None
            if is_block:
                r = tts_obj.synthesize_stream(it["pc"], it["ref"], flow_nfe=flow_nfe, seed=seed_base + idx)
                wav, tc_ms, ta_ms, rtf = r["wav"], r["ttfa_chunk_ms"], r["ttfa_audible_ms"], r["rtf"]
            else:
                chunks = []
                tc_ms = ta_ms = None
                t0 = time.perf_counter()
                for ch in tts_obj.synthesize_stream(it["pc"], it["ref"], chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=flow_nfe, seed=seed_base + idx):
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

            dur_s = len(wav) / float(SR)
            if prof["first_chunk_ms"] is not None:
                fcm_l.append(prof["first_chunk_ms"])
            wp = sdir / f"{idx:04d}.wav"
            sf.write(str(wp), wav, SR)
            wavs.append(str(wp)); refs.append(it["ref"]); rtf_l.append(rtf); tc_l.append(tc_ms); ta_l.append(ta_ms)
            plr_l.append(1.0 if dur_s >= 15.8 else 0.0)
            ge = F.normalize(spk_ext.extract_waveform(torch.from_numpy(wav).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
            cam_l.append(float(torch.dot(ge, it["spk_norm"]).item()))
            jobs.append({
                "group": f"{tag}_{sub_tag}", "id": it["id"], "pair_idx": idx,
                "tgt_spk": it["spk"], "gen_wav": str(wp),
                "ref_wav": it["prompt_wav"], "src_wav": it["prompt_wav"],
            })
        return {
            "wavs": wavs, "refs": refs, "jobs": jobs,
            "n": len(wavs),
            "stream_rtf_mean": round(float(np.mean(rtf_l)), 4),
            "ttfa_chunk_p50_ms": pct_stats(tc_l)["p50_ms"],
            "ttfa_audible_p50_ms": pct_stats(ta_l)["p50_ms"],
            "flow_cfm_first_p50_ms": pct_stats(fcm_l)["p50_ms"] if fcm_l else None,
            "cam_sim": round(float(np.mean(cam_l)), 4),
            "plr_pct": round(float(np.mean(plr_l) * 100.0), 2),
        }

    sz_prm, sz_items = {}, []
    for p in sz_ds["pairs"][:n_zh]:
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
            sz_prm[pu] = tts_obj.prepare_prompt(putt["text"], pz, pmel, pspk)
        sz_items.append({
            "pc": sz_prm[pu], "ref": tutt["text"], "id": p["pair_id"], "spk": str(tutt["speaker_id"]),
            "prompt_wav": putt["wav_path"], "spk_norm": F.normalize(sz_prm[pu].speaker_emb.float().cpu(), dim=-1),
        })

    t3_prm, t3_items = {}, []
    for p in t3_ds["pairs"][:n_en]:
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = t3_ds["utterances"][pu], t3_ds["utterances"][tu]
        if pu not in t3_prm:
            pw = load_wav_1d(putt["wav_path"], SR)
            pmel = extract_cosyvoice2_mel(pw.unsqueeze(0)).squeeze(0).transpose(0, 1).cpu()
            t3_prm[pu] = tts_obj.prepare_prompt(putt["text"], t3_lats[pu], pmel, t3_spks[pu])
        t3_items.append({
            "pc": t3_prm[pu], "ref": tutt["text"], "id": p["pair_id"],
            "spk": str(tutt.get("speaker_id", tu.split("_")[0])),
            "prompt_wav": putt["wav_path"], "spk_norm": F.normalize(t3_spks[pu].float(), dim=-1),
        })

    res = {
        "sealed_test_zh": _run_items("sealed_test_zh", sz_items, 5000),
        "sealed_test300_en": _run_items("sealed_test300_en", t3_items, 6000),
    }
    del tts_obj, vae128; gc.collect(); torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-lm", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt")
    ap.add_argument("--joint256-lm", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_phase7_i1_joint256/best.pt")
    ap.add_argument("--adapter-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt")
    ap.add_argument("--flow-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/flow_phase7_i2_full/best.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-zh", type=int, default=240)
    ap.add_argument("--n-en", type=int, default=300)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_zh = 2
        args.n_en = 2
        if not str(args.out_dir).endswith("_smoke"):
            args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    arms_spec = [
        ("base_125hz_nfe4", args.base_lm, None, 4, 0.7, False),
        ("i2_125hz_nfe1", args.base_lm, args.flow_ckpt, 1, 0.0, False),
        ("i2_joint256_nfe1", args.joint256_lm, args.flow_ckpt, 1, 0.0, True),
    ]

    raw = {}
    all_jobs = []
    for tag, lmp, fcp, nfe, cfgr, is_blk in arms_spec:
        print(f"=== Running Eager (NO CUDAGraph) arm: {tag} (nfe={nfe}, cfg={cfgr}, block={is_blk}) ===", flush=True)
        raw[tag] = run_arm(tag, lmp, args.adapter_ckpt, fcp, nfe, cfgr, is_blk, args.out_dir, args.n_zh, args.n_en, device)
        for s in raw[tag].values():
            all_jobs.extend(s["jobs"])
    (args.out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(all_jobs, indent=2), encoding="utf-8")

    zh_all, zh_slices = [], {}
    en_all, en_slices = [], {}
    for tag, _, _, _, _, _ in arms_spec:
        z0 = len(zh_all); zh_all.extend(raw[tag]["sealed_test_zh"]["wavs"]); zh_slices[tag] = (z0, len(zh_all))
        e0 = len(en_all); en_all.extend(raw[tag]["sealed_test300_en"]["wavs"]); en_slices[tag] = (e0, len(en_all))

    zh_hyps = transcribe_paraformer_zh(zh_all)
    en_hyps = transcribe_batch_faster_whisper(en_all, WHISPER_DIR, WHISPER_PY)

    summary, boot_asr = {}, {}
    utt_base = {}
    for tag, _, _, _, _, _ in arms_spec:
        summary[tag] = {}
        z0, z1 = zh_slices[tag]
        e0, e1 = en_slices[tag]
        zh_refs = raw[tag]["sealed_test_zh"]["refs"]
        en_refs = raw[tag]["sealed_test300_en"]["refs"]
        zh_m = compute_cer(zh_refs, zh_hyps[z0:z1])
        en_m = compute_en_wer(en_refs, en_hyps[e0:e1])
        zh_u = utt_errs_pct(zh_refs, zh_hyps[z0:z1], "zh")
        en_u = utt_errs_pct(en_refs, en_hyps[e0:e1], "en")

        for sub_k, err_val in [("sealed_test_zh", zh_m["cer_pct"]), ("sealed_test300_en", en_m["wer_pct"])]:
            d = dict(raw[tag][sub_k])
            d.pop("wavs"); d.pop("refs"); d.pop("jobs")
            d["err_pct"] = err_val
            summary[tag][sub_k] = d

        if tag == "base_125hz_nfe4":
            utt_base["sealed_test_zh"] = zh_u
            utt_base["sealed_test300_en"] = en_u
        else:
            d_z, ci_z, p_z = paired_boot(utt_base["sealed_test_zh"], zh_u, n_boot=5000, seed=42)
            d_e, ci_e, p_e = paired_boot(utt_base["sealed_test300_en"], en_u, n_boot=5000, seed=42)
            boot_asr[tag] = {
                "sealed_test_zh": {"utt_d_cand_minus_base": round(d_z, 3), "ci95": [round(ci_z[0], 3), round(ci_z[1], 3)], "p": round(p_z, 4)},
                "sealed_test300_en": {"utt_d_cand_minus_base": round(d_e, 3), "ci95": [round(ci_e[0], 3), round(ci_e[1], 3)], "p": round(p_e, 4)},
            }

    rep = {
        "smoke": args.smoke,
        "cudagraph": False,
        "n_zh": args.n_zh,
        "n_en": args.n_en,
        "flow_ckpt": str(args.flow_ckpt),
        "results": summary,
        "paired_bootstrap_asr": boot_asr,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "phase7_sealed_eager_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
