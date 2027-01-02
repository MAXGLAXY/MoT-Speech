"""Phase 7 I1 E2E Streaming Benchmark & Gate (6.25 Hz Block-AR vs Locked 12.5 Hz Baseline).

Uses StaticCUDAGraphDecoder (max_cache_len=768) for TRUE chunk-by-chunk fast_8z streaming,
measuring stage-by-stage AR_ms, FlowHead_ms, TTFA_chunk, TTFA_audible, StreamRTF, CER/WER,
CAM++, wavlm_jobs_stageB1.json, and 5,000-resample Paired Bootstrap.
"""
from __future__ import annotations

import argparse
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

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS, PromptCache, SR
from mot_speech.codec.cosyvoice2_z128_flow import CosyVoice2Z128FlowBridge
from mot_speech.codec.mel_hift import load_cosyvoice2_hift
from mot_speech.llm.block_ar_lm import build_block_mot_from_ckpt, pack_z_blocks
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.bench_compile_rtf import StaticCUDAGraphDecoder
from tools.eval_asr_wer import transcribe_batch_faster_whisper
from tools.eval_paired_bootstrap_wavlm import paired_boot
from tools.eval_phase6_a1_494h_gate import utt_errs_pct
from tools.eval_phase6_prompt_trim import first_active_offset_ms
from tools.eval_step54_bilingual_e2e import compute_en_wer, pct_stats, transcribe_paraformer_zh
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_phase4_2_llm_probes import CV2_DIR, ROOT
from tools.run_zh_q1q2_gate import compute_cer

MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
ZH_DIR = ROOT / "runs/mot-v2-bilingual/data_phase1"


class BlockStreamingTTS:
    """Chunk-by-chunk fast_8z streamer for 6.25 Hz BlockMoTContinuousLM (StaticCUDAGraphDecoder)."""

    def __init__(self, lm_ckpt: Path, adapter_ckpt: Path, device: torch.device, max_cache_len: int = 768):
        self.device = device
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        self.lm, self.tok = build_block_mot_from_ckpt(str(lm_ckpt), str(MODEL_DIR), device, "fp32")
        self.cg_dec = StaticCUDAGraphDecoder(self.lm.speech_decoder, max_cache_len=max_cache_len, device=device, dtype=torch.float32)
        self.max_cache_len = max_cache_len

        ck = torch.load(str(adapter_ckpt), map_location="cpu", weights_only=True)
        cfg = ck["adapter_cfg"]
        self.bridge = CosyVoice2Z128FlowBridge.from_pretrained(
            CV2_DIR, device=device, freeze_all_flow=True,
            pre_dilations=tuple(cfg["pre_dilations"]), post_dilations=tuple(cfg["post_dilations"]), kernel_size=int(cfg["kernel_size"]),
        )
        self.bridge.adapter.load_state_dict(ck["adapter"])
        self.bridge.eval()
        self.hift = load_cosyvoice2_hift(CV2_DIR / "hift.pt", device)

        # Reuse exact prompt/render/hift helpers via a lightweight host wrapper
        self._host = object.__new__(MoTStreamingTTS)
        self._host.device = device
        self._host.lm = self.lm
        self._host.tok = self.tok
        self._host.bridge = self.bridge
        self._host.hift = self.hift
        self._host.mel_cache_len = 8
        self._host.source_cache_len = 8 * 480
        self._host.speech_window = np.hamming(2 * 8 * 480)
        self._host.pre_lookahead_len = int(getattr(self.bridge.flow, "pre_lookahead_len", 3))
        self._host.token_mel_ratio = int(getattr(self.bridge.flow, "token_mel_ratio", 2))
        self._host.static_chunk_tok = 25

    def prepare_prompt(self, prompt_text: str, prompt_z: torch.Tensor, prompt_mel: torch.Tensor, speaker_emb: torch.Tensor) -> PromptCache:
        return self._host.prepare_prompt(prompt_text, prompt_z, prompt_mel, speaker_emb)

    @torch.inference_mode()
    def synthesize_stream(
        self,
        pc: PromptCache,
        target_text: str,
        *,
        cfg_scale: float = 2.0,
        lm_nfe: int = 4,
        noise_scale: float = 0.5,
        sway_coef: float = -0.5,
        flow_nfe: int = 4,
        min_blocks: int = 2,
        max_blocks: int = 100,
        stop_threshold: float = 0.5,
        seed: int = 42,
    ) -> dict:
        torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        cid, uid = tokenize_text_pair(self.tok, pc.prompt_text, target_text, self.device)
        dtype = self.lm.start_speech.dtype
        neg_inf = torch.finfo(dtype).min
        spk = self.lm._prepare_spk(pc.speaker_emb, 1, self.device, dtype)
        p_norm = self.lm.norm_z(pc.prompt_z)
        lp = int(p_norm.shape[0])
        p_blk, _, _ = pack_z_blocks(p_norm.unsqueeze(0), torch.tensor([lp], device=self.device))
        p_blk_2d = p_blk[0]
        sp_prefix = self.lm._build_blk_prefix(p_blk_2d, spk[0] if spk is not None else None)
        len_sp_pre = len(sp_prefix)

        self.cg_dec.static_cache.reset()
        text_kv, text_mask, text_lens = self.lm._encode_text_kv_left_padded((cid, uid))
        max_t = int(text_mask.shape[1])
        len_cond_total = max_t + len_sp_pre
        assert len_cond_total + max_blocks + 1 <= self.max_cache_len, "Exceeded max_cache_len"

        for l_idx in range(len(text_kv.key_cache)):
            self.cg_dec.static_cache.key_cache[l_idx][:, :, :max_t, :].copy_(text_kv.key_cache[l_idx])
            self.cg_dec.static_cache.value_cache[l_idx][:, :, :max_t, :].copy_(text_kv.value_cache[l_idx])

        valid_kv = torch.zeros((2, self.max_cache_len), device=self.device, dtype=torch.bool)
        valid_kv[:, :max_t] = text_mask.bool()
        valid_kv[:, max_t:len_cond_total] = True
        s_off = torch.arange(len_sp_pre, device=self.device)
        prefill_pos = text_lens[:, None] + s_off[None, :]
        prefill_cpos = torch.arange(max_t, len_cond_total, device=self.device)
        k_idx = torch.arange(self.max_cache_len, device=self.device)[None, :]
        allow_pre = valid_kv[:, None, :] & (k_idx[None, :, :] <= prefill_cpos[:, None])
        pmask_4d = torch.where(allow_pre[:, None, :, :], torch.zeros((), device=self.device, dtype=dtype), torch.full((), neg_inf, device=self.device, dtype=dtype))
        sp_out = self.lm.speech_decoder(
            inputs_embeds=sp_prefix.unsqueeze(0).expand(2, -1, -1),
            attention_mask=pmask_4d, position_ids=prefill_pos,
            past_key_values=self.cg_dec.static_cache, cache_position=prefill_cpos, use_cache=True,
        )
        cur_hidden = sp_out.last_hidden_state[:, -1]
        base_pos = text_lens + len_sp_pre
        self.cg_dec.buf_mask.copy_(torch.where(valid_kv[:, None, None, :], torch.zeros((), device=self.device, dtype=dtype), torch.full((), neg_inf, device=self.device, dtype=dtype)))

        if self.lm.block_mode == "micro_ar":
            prompt_kv = self.lm.flow_head.encode_prompt_kv(p_norm.to(dtype=dtype).unsqueeze(0), None)
        else:
            prompt_kv = self.lm.flow_head_256.encode_prompt_kv(p_blk_2d.to(dtype=dtype).unsqueeze(0), None)

        gen = torch.Generator(device=self.device).manual_seed(seed)
        first_hop, hop_tok, max_hop, scale = self._host._schedule_params("fast_8z", pc.prompt_tok_len)
        frames_norm: list[torch.Tensor] = []
        token_offset = 0
        hift_cache = None
        pcm_parts = []
        ttfa_chunk_ms = ttfa_audible_ms = None
        ar_sec = fh_sec = 0.0

        for step_idx in range(max_blocks):
            c_h = cur_hidden[0:1]
            u_h = cur_hidden[1:2]
            if step_idx >= min_blocks and self.lm.stop_head(c_h).float().sigmoid().item() >= stop_threshold:
                break

            tf0 = time.perf_counter()
            if self.lm.block_mode == "micro_ar":
                z0 = self.lm.flow_head.sample_with_prompt(c_h, u_h, prompt_kv, cfg_scale=cfg_scale, nfe=lm_nfe, noise_scale=noise_scale, sway_coef=sway_coef, generator=gen)
                h1_in = torch.cat([cur_hidden.float(), z0.float().expand(2, -1)], dim=-1).to(dtype=dtype)
                c1_both = cur_hidden + self.lm.sub_gate.to(dtype=dtype) * self.lm.sub_cond_mlp(h1_in)
                z1 = self.lm.flow_head.sample_with_prompt(c1_both[0:1], c1_both[1:2], prompt_kv, cfg_scale=cfg_scale, nfe=lm_nfe, noise_scale=noise_scale, sway_coef=sway_coef, generator=gen)
                z_blk = torch.cat([z0, z1], dim=-1)
            else:
                z_blk = self.lm.flow_head_256.sample_with_prompt(c_h, u_h, prompt_kv, cfg_scale=cfg_scale, nfe=lm_nfe, noise_scale=noise_scale, sway_coef=sway_coef, generator=gen)
                z0, z1 = z_blk[:, :128], z_blk[:, 128:]
            fh_sec += time.perf_counter() - tf0

            frames_norm.append(z0)
            frames_norm.append(z1)

            cur_z_len = len(frames_norm)
            this_hop = first_hop if token_offset == 0 else hop_tok
            need_tok = token_offset + this_hop + self._host.pre_lookahead_len
            need_z = (need_tok + 1) // 2
            if cur_z_len >= need_z:
                z_prefix = self.lm.denorm_z(torch.cat(frames_norm, dim=0))
                new_mel = self._host.render_mel_chunk(pc, z_prefix, token_offset, n_timesteps=flow_nfe, streaming=True, finalize=False)
                pcm, hift_cache = self._host._mel_to_pcm_with_cache(new_mel, hift_cache, finalize=False)
                committed_tok = (cur_z_len * 2 - self._host.pre_lookahead_len) - token_offset
                token_offset += committed_tok
                hop_tok = min(max_hop, hop_tok * scale)
                pcm_parts.append(pcm)
                if ttfa_chunk_ms is None:
                    torch.cuda.synchronize(self.device)
                    ttfa_chunk_ms = (time.perf_counter() - t_start) * 1000.0
                    off = first_active_offset_ms(pcm)
                    if off is not None:
                        ttfa_audible_ms = ttfa_chunk_ms + off
                elif ttfa_audible_ms is None:
                    off = first_active_offset_ms(pcm)
                    if off is not None:
                        ttfa_audible_ms = (time.perf_counter() - t_start) * 1000.0 + off

            if step_idx + 1 < max_blocks:
                ta0 = time.perf_counter()
                step_emb = self.lm.embed_blocks(z_blk).to(dtype=dtype).unsqueeze(1).expand(2, -1, -1)
                cur_hidden = self.cg_dec.step(step_emb, len_cond_total + step_idx, base_pos + step_idx)
                ar_sec += time.perf_counter() - ta0

        if frames_norm:
            z_all = self.lm.denorm_z(torch.cat(frames_norm, dim=0))
            if token_offset < len(frames_norm) * 2:
                new_mel = self._host.render_mel_chunk(pc, z_all, token_offset, n_timesteps=flow_nfe, streaming=True, finalize=True)
                pcm, _ = self._host._mel_to_pcm_with_cache(new_mel, hift_cache, finalize=True)
                pcm_parts.append(pcm)
            elif hift_cache is not None:
                pcm_parts.append(hift_cache["speech"][0].clamp(-1.0, 1.0).cpu().float().numpy())

        torch.cuda.synchronize(self.device)
        tot = time.perf_counter() - t_start
        wav = np.concatenate(pcm_parts, axis=0) if pcm_parts else np.zeros(0, dtype=np.float32)
        dur = len(wav) / float(SR)
        return {
            "wav": wav, "dur": dur, "rtf": tot / max(1e-6, dur),
            "ttfa_chunk_ms": ttfa_chunk_ms or tot * 1000.0,
            "ttfa_audible_ms": ttfa_audible_ms or tot * 1000.0,
            "ar_rtf": ar_sec / max(1e-6, dur),
            "fh_rtf": fh_sec / max(1e-6, dur),
        }


def run_eval_arm(tag: str, tts_obj, is_block: bool, out_dir: Path, n_en: int, n_zh: int) -> dict:
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")
    en_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    en_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    en_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)
    en_mel = torch.load(ROOT / "runs/mot-v1/p0_a0_cv2flow/cache_eval_s3_mel.pt", map_location="cpu", weights_only=True)["dev_mel"]

    zh_ds = json.loads((ZH_DIR / "dev_zh200.json").read_text(encoding="utf-8"))
    zh_cache = torch.load(ZH_DIR / "dev_zh200_cache.pt", map_location="cpu", weights_only=True)

    # Warmup
    p0 = en_ds["pairs"][0]
    pc0 = tts_obj.prepare_prompt(en_ds["utterances"][p0["prompt_utt_id"]]["text"], en_lats[p0["prompt_utt_id"]], en_mel[p0["prompt_utt_id"]], en_spks[p0["prompt_utt_id"]])
    for _ in range(2):
        if is_block:
            _ = tts_obj.synthesize_stream(pc0, en_ds["utterances"][p0["target_utt_id"]]["text"], flow_nfe=4, seed=42)
        else:
            for _c in tts_obj.synthesize_stream(pc0, en_ds["utterances"][p0["target_utt_id"]]["text"], chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=4, seed=42):
                pass

    def _run_items(sub_tag: str, items: list[dict], flow_nfe: int) -> dict:
        sdir = out_dir / tag / sub_tag
        sdir.mkdir(parents=True, exist_ok=True)
        wavs, refs, rtf_l, tc_l, ta_l, cam_l, ar_l, fh_l, jobs = [], [], [], [], [], [], [], [], []
        for idx, it in enumerate(items):
            if is_block:
                r = tts_obj.synthesize_stream(it["pc"], it["ref"], flow_nfe=flow_nfe, seed=3000 + idx)
                wav, tc_ms, ta_ms, rtf = r["wav"], r["ttfa_chunk_ms"], r["ttfa_audible_ms"], r["rtf"]
                ar_l.append(r["ar_rtf"]); fh_l.append(r["fh_rtf"])
            else:
                chunks = []
                tc_ms = ta_ms = None
                t0 = time.perf_counter()
                for ch in tts_obj.synthesize_stream(it["pc"], it["ref"], chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=flow_nfe, seed=3000 + idx):
                    if tc_ms is None: tc_ms = ch.emit_wall_sec * 1000.0
                    if ta_ms is None:
                        off = first_active_offset_ms(ch.pcm)
                        if off is not None: ta_ms = ch.emit_wall_sec * 1000.0 + off
                    chunks.append(ch.pcm)
                tot = time.perf_counter() - t0
                wav = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.float32)
                dur = len(wav) / float(SR)
                rtf = tot / max(1e-6, dur)
                tc_ms = tc_ms or tot * 1000.0
                ta_ms = ta_ms or tot * 1000.0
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
        out = {
            "wavs": wavs, "refs": refs, "jobs": jobs,
            "stream_rtf_mean": round(float(np.mean(rtf_l)), 4),
            "ttfa_chunk_p50_ms": pct_stats(tc_l)["p50_ms"],
            "ttfa_audible_p50_ms": pct_stats(ta_l)["p50_ms"],
            "cam_sim": round(float(np.mean(cam_l)), 4),
        }
        if ar_l:
            out["ar_rtf_mean"] = round(float(np.mean(ar_l)), 4)
            out["fh_rtf_mean"] = round(float(np.mean(fh_l)), 4)
        return out

    en_prm, en_items = {}, []
    for p in en_ds["pairs"][:n_en]:
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = en_ds["utterances"][pu], en_ds["utterances"][tu]
        if pu not in en_prm:
            en_prm[pu] = tts_obj.prepare_prompt(putt["text"], en_lats[pu], en_mel[pu], en_spks[pu])
        en_items.append({"pc": en_prm[pu], "ref": tutt["text"], "id": p["pair_id"], "spk": str(tutt.get("speaker_id", tu.split("_")[0])), "prompt_wav": putt["wav_path"], "spk_norm": F.normalize(en_spks[pu].float(), dim=-1)})

    zh_prm, zh_items = {}, []
    for p in zh_ds["pairs"][:n_zh]:
        pu, tu = p["prompt_utt_id"], p["target_utt_id"]
        putt, tutt = zh_ds["utterances"][pu], zh_ds["utterances"][tu]
        if pu not in zh_prm:
            zh_prm[pu] = tts_obj.prepare_prompt(putt["text"], zh_cache["z_gt"][pu], zh_cache["mel_80"][pu], zh_cache["spk_192"][pu])
        zh_items.append({"pc": zh_prm[pu], "ref": tutt["text"], "id": p["pair_id"], "spk": str(tutt["speaker_id"]), "prompt_wav": putt["wav_path"], "spk_norm": F.normalize(zh_cache["spk_192"][pu].float(), dim=-1)})

    return {
        "zh_dev200_nfe4": _run_items("zh_dev200_nfe4", zh_items, flow_nfe=4),
        "en_dev200_nfe4": _run_items("en_dev200_nfe4", en_items, flow_nfe=4),
        "en_dev200_nfe6": _run_items("en_dev200_nfe6", en_items, flow_nfe=6),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-lm", type=Path, default=ROOT / "runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt")
    ap.add_argument("--cand-lm", type=Path, required=True)
    ap.add_argument("--adapter-ckpt", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-en", type=int, default=200)
    ap.add_argument("--n-zh", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_en = 4
        args.n_zh = 4
        if not str(args.out_dir).endswith("_smoke"):
            args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_tts = MoTStreamingTTS(args.base_lm, args.adapter_ckpt, MODEL_DIR, CV2_DIR, device=device, max_cache_len=768)
    base_res = run_eval_arm("base_125hz", base_tts, False, args.out_dir, args.n_en, args.n_zh)
    del base_tts; gc.collect(); torch.cuda.empty_cache()

    cand_tts = BlockStreamingTTS(args.cand_lm, args.adapter_ckpt, device=device, max_cache_len=768)
    cand_res = run_eval_arm("cand_625hz", cand_tts, True, args.out_dir, args.n_en, args.n_zh)
    block_mode = cand_tts.lm.block_mode
    del cand_tts; gc.collect(); torch.cuda.empty_cache()

    all_jobs = []
    for res in (base_res, cand_res):
        for s in res.values():
            all_jobs.extend(s["jobs"])
    (args.out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(all_jobs, indent=2), encoding="utf-8")

    zh_hyps = transcribe_paraformer_zh(base_res["zh_dev200_nfe4"]["wavs"] + cand_res["zh_dev200_nfe4"]["wavs"])
    en_hyps = transcribe_batch_faster_whisper(
        base_res["en_dev200_nfe4"]["wavs"] + base_res["en_dev200_nfe6"]["wavs"]
        + cand_res["en_dev200_nfe4"]["wavs"] + cand_res["en_dev200_nfe6"]["wavs"],
        WHISPER_DIR, WHISPER_PY,
    )
    nz, ne = len(base_res["zh_dev200_nfe4"]["wavs"]), len(base_res["en_dev200_nfe4"]["wavs"])
    hyps_map = {
        ("base_125hz", "zh_dev200_nfe4"): zh_hyps[:nz],
        ("cand_625hz", "zh_dev200_nfe4"): zh_hyps[nz:],
        ("base_125hz", "en_dev200_nfe4"): en_hyps[:ne],
        ("base_125hz", "en_dev200_nfe6"): en_hyps[ne : 2*ne],
        ("cand_625hz", "en_dev200_nfe4"): en_hyps[2*ne : 3*ne],
        ("cand_625hz", "en_dev200_nfe6"): en_hyps[3*ne :],
    }

    rep = {"smoke": args.smoke, "block_mode": block_mode, "cand_lm": str(args.cand_lm), "results": {}, "paired_bootstrap_asr": {}}
    utt_e = {}
    for arm, r in [("base_125hz", base_res), ("cand_625hz", cand_res)]:
        rep["results"][arm] = {}
        for sub, sd in r.items():
            lang = "zh" if sub.startswith("zh") else "en"
            hs = hyps_map[(arm, sub)]
            rs = sd["refs"]
            err = compute_cer(rs, hs)["cer_pct"] if lang == "zh" else compute_en_wer(rs, hs)["wer_pct"]
            utt_e[(arm, sub)] = utt_errs_pct(rs, hs, lang)
            rep["results"][arm][sub] = {k: v for k, v in sd.items() if k not in ("wavs", "refs", "jobs")}
            rep["results"][arm][sub]["err_pct"] = err

    for sub in ("zh_dev200_nfe4", "en_dev200_nfe4", "en_dev200_nfe6"):
        d, ci, pv = paired_boot(utt_e[("base_125hz", sub)], utt_e[("cand_625hz", sub)], n_boot=5000, seed=42)
        rep["paired_bootstrap_asr"][sub] = {"utt_d_cand_minus_base": round(float(d), 3), "ci95": [round(float(ci[0]), 3), round(float(ci[1]), 3)], "p": round(float(pv), 4)}
    rep["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (args.out_dir / "phase7_i1_gate_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
