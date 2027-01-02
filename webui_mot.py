from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_REPO = Path(__file__).resolve().parent
_MATCHA = _REPO / "third_party/Matcha-TTS"
for p in (str(_REPO), str(_MATCHA)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from aiohttp import web

from mot_speech.cli.mot_streaming_tts import MoTStreamingTTS, PromptCache, SR
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.codec.mimi_vae import load_mimi_vae
from mot_speech.llm.block_ar_lm import pack_z_blocks
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.eval_goal5_think_and_speak_ab import _PUNCT_STRIP, _clause_split_ready, _safe_trim_and_fade
from tools.eval_phase6_hard_clause_split import split_zh_clauses
from tools.eval_phase7_i1_block_ar import BlockStreamingTTS
from tools.eval_phase7_i2_flow import attach_flow_profiler_and_ckpt
from tools.run_phase4_2_llm_probes import CV2_DIR, ROOT

MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
ZH_DIR = ROOT / "runs/mot-v2-bilingual/data_phase1"

LM_QUALITY = ROOT / "runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt"
LM_FAST = ROOT / "runs/mot-v2-bilingual/lm_phase7_i1_joint256/best.pt"
A1_CKPT = ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h/best.pt"
FLOW_I2 = ROOT / "runs/mot-v2-bilingual/flow_phase7_i2_full/best.pt"
VAE_CKPT = ROOT / "runs/mimi-vae/mimi-vae-128d-v1/last.pt"
MIMI_DIR = ROOT / "pretrained_models/mimi"
CAMPPLUS_ONNX = CV2_DIR / "campplus.onnx"

MIMI_HOP = 1920  # 24kHz / 12.5Hz = 1920 samples per frame


def _make_eager_step(cg_dec, speech_decoder):
    @torch.inference_mode()
    def eager_step(step_emb: torch.Tensor, cache_idx: int, pos_2: torch.Tensor) -> torch.Tensor:
        cg_dec.buf_emb.copy_(step_emb)
        cg_dec.buf_mask[:, :, :, cache_idx] = 0.0
        cg_dec.buf_cpos.fill_(cache_idx)
        cg_dec.buf_pos[:, 0].copy_(pos_2)
        out = speech_decoder(
            inputs_embeds=cg_dec.buf_emb,
            attention_mask=cg_dec.buf_mask,
            position_ids=cg_dec.buf_pos,
            past_key_values=cg_dec.static_cache,
            cache_position=cg_dec.buf_cpos,
            use_cache=True,
        ).last_hidden_state[:, -1]
        cg_dec.buf_out.copy_(out)
        return cg_dec.buf_out
    return eager_step


def _wav_bytes_to_24k(audio_bytes: bytes, max_sec: float = 12.0) -> torch.Tensor:
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.mean(axis=1))  # mono 1D
    if sr != SR:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, SR).squeeze(0)
    peak = wav.abs().max().item()
    if peak > 0.99:
        wav = wav * (0.95 / peak)
    max_samples = int(max_sec * SR)
    if wav.numel() > max_samples:
        wav = wav[:max_samples]
    return wav


def _pcm_to_wav_b64(pcm: np.ndarray, sr: int = SR) -> str:
    buf = io.BytesIO()
    sf.write(buf, pcm.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _detect_lang(text: str) -> str:
    zh_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    return "zh" if zh_chars >= 2 else "en"


def _split_long_text(text: str, clause_split: bool) -> list[str]:
    if not clause_split:
        return [text]
    if _detect_lang(text) == "zh":
        return split_zh_clauses(text) if len(text) > 24 else [text]
    if len(text) <= 130:
        return [text]
    parts = [p.strip() for p in re.split(r"(?<=[.!?;])\s+", text.replace("\n", " ")) if p.strip()]
    merged: list[str] = []
    for p in parts:
        if merged and len(merged[-1]) + len(p) + 1 <= 130:
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged or [text]



@torch.inference_mode()
def iter_fast_stream(
    btts: BlockStreamingTTS,
    pc: PromptCache,
    target_text: str,
    *,
    cfg_scale: float = 2.0,
    lm_nfe: int = 4,
    noise_scale: float = 0.5,
    sway_coef: float = -0.5,
    flow_nfe: int = 1,
    min_blocks: int = 2,
    max_blocks: int = 100,
    stop_threshold: float = 0.5,
    seed: int = 42,
):
    cid, uid = tokenize_text_pair(btts.tok, pc.prompt_text, target_text, btts.device)
    dtype = btts.lm.start_speech.dtype
    neg_inf = torch.finfo(dtype).min
    spk = btts.lm._prepare_spk(pc.speaker_emb, 1, btts.device, dtype)
    p_norm = btts.lm.norm_z(pc.prompt_z)
    lp = int(p_norm.shape[0])
    p_blk, _, _ = pack_z_blocks(p_norm.unsqueeze(0), torch.tensor([lp], device=btts.device))
    p_blk_2d = p_blk[0]
    sp_prefix = btts.lm._build_blk_prefix(p_blk_2d, spk[0] if spk is not None else None)
    len_sp_pre = len(sp_prefix)

    btts.cg_dec.static_cache.reset()
    text_kv, text_mask, text_lens = btts.lm._encode_text_kv_left_padded((cid, uid))
    max_t = int(text_mask.shape[1])
    len_cond_total = max_t + len_sp_pre
    assert len_cond_total + max_blocks + 1 <= btts.max_cache_len, "Exceeded max_cache_len"

    for l_idx in range(len(text_kv.key_cache)):
        btts.cg_dec.static_cache.key_cache[l_idx][:, :, :max_t, :].copy_(text_kv.key_cache[l_idx])
        btts.cg_dec.static_cache.value_cache[l_idx][:, :, :max_t, :].copy_(text_kv.value_cache[l_idx])

    valid_kv = torch.zeros((2, btts.max_cache_len), device=btts.device, dtype=torch.bool)
    valid_kv[:, :max_t] = text_mask.bool()
    valid_kv[:, max_t:len_cond_total] = True
    s_off = torch.arange(len_sp_pre, device=btts.device)
    prefill_pos = text_lens[:, None] + s_off[None, :]
    prefill_cpos = torch.arange(max_t, len_cond_total, device=btts.device)
    k_idx = torch.arange(btts.max_cache_len, device=btts.device)[None, :]
    allow_pre = valid_kv[:, None, :] & (k_idx[None, :, :] <= prefill_cpos[:, None])
    pmask_4d = torch.where(allow_pre[:, None, :, :], torch.zeros((), device=btts.device, dtype=dtype), torch.full((), neg_inf, device=btts.device, dtype=dtype))
    sp_out = btts.lm.speech_decoder(
        inputs_embeds=sp_prefix.unsqueeze(0).expand(2, -1, -1),
        attention_mask=pmask_4d, position_ids=prefill_pos,
        past_key_values=btts.cg_dec.static_cache, cache_position=prefill_cpos, use_cache=True,
    )
    cur_hidden = sp_out.last_hidden_state[:, -1]
    base_pos = text_lens + len_sp_pre
    btts.cg_dec.buf_mask.copy_(torch.where(valid_kv[:, None, None, :], torch.zeros((), device=btts.device, dtype=dtype), torch.full((), neg_inf, device=btts.device, dtype=dtype)))

    prompt_kv = btts.lm.flow_head_256.encode_prompt_kv(p_blk_2d.to(dtype=dtype).unsqueeze(0), None)
    gen = torch.Generator(device=btts.device).manual_seed(seed)
    first_hop, hop_tok, max_hop, scale = btts._host._schedule_params("fast_8z", pc.prompt_tok_len)
    frames_norm: list[torch.Tensor] = []
    token_offset = 0
    hift_cache = None

    for step_idx in range(max_blocks):
        c_h = cur_hidden[0:1]
        u_h = cur_hidden[1:2]
        if step_idx >= min_blocks and btts.lm.stop_head(c_h).float().sigmoid().item() >= stop_threshold:
            break
        z_blk = btts.lm.flow_head_256.sample_with_prompt(
            c_h, u_h, prompt_kv, cfg_scale=cfg_scale, nfe=lm_nfe, noise_scale=noise_scale, sway_coef=sway_coef, generator=gen
        )
        z0, z1 = z_blk[:, :128], z_blk[:, 128:]
        frames_norm.append(z0)
        frames_norm.append(z1)

        cur_z_len = len(frames_norm)
        this_hop = first_hop if token_offset == 0 else hop_tok
        need_tok = token_offset + this_hop + btts._host.pre_lookahead_len
        need_z = (need_tok + 1) // 2
        if cur_z_len >= need_z:
            z_prefix = btts.lm.denorm_z(torch.cat(frames_norm, dim=0))
            new_mel = btts._host.render_mel_chunk(pc, z_prefix, token_offset, n_timesteps=flow_nfe, streaming=True, finalize=False)
            pcm, hift_cache = btts._host._mel_to_pcm_with_cache(new_mel, hift_cache, finalize=False)
            committed_tok = (cur_z_len * 2 - btts._host.pre_lookahead_len) - token_offset
            token_offset += committed_tok
            hop_tok = min(max_hop, hop_tok * scale)
            torch.cuda.synchronize(btts.device)
            yield pcm, False

        if step_idx + 1 < max_blocks:
            step_emb = btts.lm.embed_blocks(z_blk).to(dtype=dtype).unsqueeze(1).expand(2, -1, -1)
            cur_hidden = btts.cg_dec.step(step_emb, len_cond_total + step_idx, base_pos + step_idx)

    if frames_norm:
        z_all = btts.lm.denorm_z(torch.cat(frames_norm, dim=0))
        if token_offset < len(frames_norm) * 2:
            new_mel = btts._host.render_mel_chunk(pc, z_all, token_offset, n_timesteps=flow_nfe, streaming=True, finalize=True)
            pcm, _ = btts._host._mel_to_pcm_with_cache(new_mel, hift_cache, finalize=True)
            torch.cuda.synchronize(btts.device)
            yield pcm, True
        elif hift_cache is not None:
            pcm = hift_cache["speech"][0].clamp(-1.0, 1.0).cpu().float().numpy()
            torch.cuda.synchronize(btts.device)
            yield pcm, True


class MoTEngine:
    def __init__(self, device: torch.device):
        self.device = device
        self.lock = asyncio.Lock()

        print("[WebUI] Loading Quality-Tier (12.5 Hz + I2 1-Step)...", flush=True)
        self.tts_q = MoTStreamingTTS(LM_QUALITY, A1_CKPT, MODEL_DIR, CV2_DIR, device=device, max_cache_len=768)
        attach_flow_profiler_and_ckpt(self.tts_q, FLOW_I2, 0.0)
        self.q_cg_step = self.tts_q.cg_dec.step
        self.q_eager_step = _make_eager_step(self.tts_q.cg_dec, self.tts_q.lm.speech_decoder)

        print("[WebUI] Loading Fast-Tier (6.25 Hz joint256 + I2 1-Step)...", flush=True)
        self.tts_f = BlockStreamingTTS(LM_FAST, A1_CKPT, device=device, max_cache_len=768)
        attach_flow_profiler_and_ckpt(self.tts_f._host, FLOW_I2, 0.0)
        self.f_cg_step = self.tts_f.cg_dec.step
        self.f_eager_step = _make_eager_step(self.tts_f.cg_dec, self.tts_f.lm.speech_decoder)

        print("[WebUI] Loading 128d MimiVAE + CAM++ for custom audio uploads...", flush=True)
        self.vae128 = load_mimi_vae(str(VAE_CKPT), device=str(device), mimi_dir=str(MIMI_DIR))
        self.vae128.eval()
        self.spk_ext = CampplusExtractor(CAMPPLUS_ONNX)

        self.presets: dict[str, dict] = {}
        self._load_presets()
        self._warmup()
        print("[WebUI] Ready!", flush=True)

    @torch.inference_mode()
    def _extract_wav_features(self, wav_path: str | Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        w24 = torch.from_numpy(data.mean(axis=1))
        if sr != SR:
            w24 = torchaudio.functional.resample(w24.unsqueeze(0), sr, SR).squeeze(0)
        if w24.numel() > int(12.0 * SR):
            w24 = w24[:int(12.0 * SR)]
        pad_rem = (-w24.shape[0]) % MIMI_HOP
        w_pad = F.pad(w24, (0, pad_rem)) if pad_rem > 0 else w24
        mu = self.vae128.encode(w_pad.unsqueeze(0).unsqueeze(0).to(self.device), sample=False)["mu"][0].float().cpu()
        mel = extract_cosyvoice2_mel(w24.unsqueeze(0).to(self.device))[0].transpose(0, 1).float().cpu()
        spk_np = self.spk_ext.extract_waveform(w24.unsqueeze(0), SR)
        spk = spk_np if torch.is_tensor(spk_np) else torch.from_numpy(np.asarray(spk_np, dtype=np.float32)).reshape(-1)
        return mu, mel, spk

    def _load_presets(self):
        en_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
        en_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
        en_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)
        en_mel = torch.load(ROOT / "runs/mot-v1/p0_a0_cv2flow/cache_eval_s3_mel.pt", map_location="cpu", weights_only=True)["dev_mel"]

        zh_ds = json.loads((ZH_DIR / "dev_zh200.json").read_text(encoding="utf-8"))
        zh_cache = torch.load(ZH_DIR / "dev_zh200_cache.pt", map_location="cpu", weights_only=True)
        sealed_zh = json.loads((ROOT / "runs/mot-v2-bilingual/data_phase2/sealed_test_zh.json").read_text(encoding="utf-8"))

        # 1. Chinese Male voices (verified F0 < 155 Hz)
        zh_male_specs = [
            ("zh_m1", "中文男声 1 · 沉稳 (a3_SSB1187)", "a3_SSB11870003", zh_ds, zh_cache),
            ("zh_m2", "中文男声 2 · 低沉 (a3_SSB1328)", "a3_SSB13280432", sealed_zh, None),
            ("zh_m3", "中文男声 3 · 标准 (a3_SSB1239)", "a3_SSB12390370", sealed_zh, None),
            ("zh_m4", "中文男声 4 · 清亮 (a3_SSB1365)", "a3_SSB13650243", sealed_zh, None),
        ]
        for pid, label, pu, ds_ref, cache_ref in zh_male_specs:
            if pu not in ds_ref["utterances"]:
                continue
            u = ds_ref["utterances"][pu]
            if cache_ref is not None:
                z, mel, spk = cache_ref["z_gt"][pu], cache_ref["mel_80"][pu], cache_ref["spk_192"][pu]
            else:
                z, mel, spk = self._extract_wav_features(u["wav_path"])
            self.presets[pid] = {
                "id": pid, "label": label, "lang": "zh",
                "prompt_text": u["text"], "wav_path": u["wav_path"],
                "z": z, "mel": mel, "spk": spk,
            }

        # 2. Chinese Female voices (verified F0 > 220 Hz)
        zh_female_pus = [
            ("zh_f1", "中文女声 1 · 清脆 (a3_SSB0749)", "a3_SSB07490003"),
            ("zh_f2", "中文女声 2 · 知性 (a3_SSB1000)", "a3_SSB10000004"),
            ("zh_f3", "中文女声 3 · 柔和 (a3_SSB1176)", "a3_SSB11760001"),
            ("zh_f4", "中文女声 4 · 标准 (a3_SSB0716)", "a3_SSB07160003"),
        ]
        for pid, label, pu in zh_female_pus:
            if pu not in zh_ds["utterances"]:
                continue
            u = zh_ds["utterances"][pu]
            self.presets[pid] = {
                "id": pid, "label": label, "lang": "zh",
                "prompt_text": u["text"], "wav_path": u["wav_path"],
                "z": zh_cache["z_gt"][pu], "mel": zh_cache["mel_80"][pu], "spk": zh_cache["spk_192"][pu],
            }

        # 2.5 Chinese Celebrity voices (Step-Audio open prompt clips, Whisper-verified)
        zh_celeb_specs = [
            ("celeb_yuqian", "中文名人 · 于谦 (相声原声)", ROOT / "runs/mot-v2-bilingual/webui_celeb_voices/yuqian_24k.wav",
             "叫做秋风起蟹脚痒，什么意思呢，就是说这秋风一起啊，螃蟹就该上市了"),
            ("celeb_zhaobenshan", "中文名人 · 赵本山 (原声)", ROOT / "runs/mot-v2-bilingual/webui_celeb_voices/zhaobenshan_24k.wav",
             "本人虽说村长落选，但思想工作还是要搞，在家开个心理诊所"),
            ("celeb_lixueqin", "中文名人 · 李雪琴 (原声)", ROOT / "runs/mot-v2-bilingual/webui_celeb_voices/lixueqin_24k.wav",
             "所以不要相信别人劝你走出舒适区"),
        ]
        for pid, label, wp, ptxt in zh_celeb_specs:
            if Path(wp).exists():
                z, mel, spk = self._extract_wav_features(wp)
                self.presets[pid] = {
                    "id": pid, "label": label, "lang": "zh",
                    "prompt_text": ptxt, "wav_path": str(wp),
                    "z": z, "mel": mel, "spk": spk,
                }

        # 3. English Celebrity voices (real speech clips)
        celeb_specs = [
            ("celeb_trump", "英文演讲 · Donald Trump (特朗普)", ROOT / "runs/mot-v2-bilingual/webui_celeb_voices/trump_24k.wav",
             "It's amazing when you stand up here, it's just like the love. I could say the stupidest things and you'd clap."),
            ("celeb_obama", "英文演讲 · Barack Obama (奥巴马)", ROOT / "runs/mot-v2-bilingual/webui_celeb_voices/obama_24k.wav",
             "government deeply in debt. Experts from across the political spectrum warn that if we did not act,"),
        ]
        for pid, label, wp, ptxt in celeb_specs:
            if Path(wp).exists():
                z, mel, spk = self._extract_wav_features(wp)
                self.presets[pid] = {
                    "id": pid, "label": label, "lang": "en",
                    "prompt_text": ptxt, "wav_path": str(wp),
                    "z": z, "mel": mel, "spk": spk,
                }

        # 3.5 Clean solo English animation character clips (SFX/screaming clips removed)
        anim_specs = [
            ("anim_mrkrabs", "英文动画 · 蟹老板 Mr. Krabs (清晰完整句)", ROOT / "runs/mot-v2-bilingual/webui_celeb_voices/mrkrabs_24k.wav",
             "How can you make money with such a stupid idea and how can you not make money with such a brilliant idea?"),
            ("anim_squidward", "英文动画 · 章鱼哥 Squidward (清晰台词)", ROOT / "runs/mot-v2-bilingual/webui_celeb_voices/squidward_24k.wav",
             "You bottom feeders! You don't even know talent!"),
        ]
        for pid, label, wp, ptxt in anim_specs:
            if Path(wp).exists():
                z, mel, spk = self._extract_wav_features(wp)
                self.presets[pid] = {
                    "id": pid, "label": label, "lang": "en",
                    "prompt_text": ptxt, "wav_path": str(wp),
                    "z": z, "mel": mel, "spk": spk,
                }

        # 4. English Male & Female voices (verified F0)
        en_specs = [
            ("en_m1", "English Male 1 · Deep (3000)", "3000_15664_000036_000000"),
            ("en_m2", "English Male 2 · Warm (6295)", "6295_244435_000027_000001"),
            ("en_m3", "English Male 3 · Clear (777)", "777_126732_000076_000002"),
            ("en_f1", "English Female 1 · Bright (84)", "84_121123_000011_000007"),
            ("en_f2", "English Female 2 · Natural (2035)", "2035_147961_000014_000002"),
            ("en_f3", "English Female 3 · Soft (1462)", "1462_170145_000026_000000"),
        ]
        for pid, label, pu in en_specs:
            if pu not in en_ds["utterances"]:
                continue
            u = en_ds["utterances"][pu]
            self.presets[pid] = {
                "id": pid, "label": label, "lang": "en",
                "prompt_text": u["text"], "wav_path": u.get("wav_path") or u.get("path"),
                "z": en_lats[pu], "mel": en_mel[pu], "spk": en_spks[pu],
            }

    def _warmup(self):
        first_p = next(iter(self.presets.values()))
        pc_q = self.tts_q.prepare_prompt(first_p["prompt_text"], first_p["z"], first_p["mel"], first_p["spk"])
        for _ in self.tts_q.synthesize_stream(pc_q, "你好，系统预热。", chunk_mode="fast_8z", flow_nfe=1, seed=42):
            pass
        pc_f = self.tts_f.prepare_prompt(first_p["prompt_text"], first_p["z"], first_p["mel"], first_p["spk"])
        _ = self.tts_f.synthesize_stream(pc_f, "你好，系统预热。", flow_nfe=1, seed=42)

    @torch.inference_mode()
    def build_prompt_from_audio(self, tier_obj, prompt_text: str, audio_b64: str) -> PromptCache:
        raw = base64.b64decode(audio_b64.split(",")[-1])
        w24 = _wav_bytes_to_24k(raw)
        pad_rem = (-w24.shape[0]) % MIMI_HOP
        w_pad = F.pad(w24, (0, pad_rem)) if pad_rem > 0 else w24
        mu = self.vae128.encode(w_pad.unsqueeze(0).unsqueeze(0).to(self.device), sample=False)["mu"][0].float().cpu()
        mel = extract_cosyvoice2_mel(w24.unsqueeze(0).to(self.device))[0].transpose(0, 1).float().cpu()
        spk_np = self.spk_ext.extract_waveform(w24.unsqueeze(0), SR)
        spk = spk_np if torch.is_tensor(spk_np) else torch.from_numpy(np.asarray(spk_np, dtype=np.float32)).reshape(-1)
        return tier_obj.prepare_prompt(prompt_text, mu, mel, spk)

    def get_prompt(self, tier: str, preset_id: str | None, prompt_text: str, audio_b64: str | None) -> PromptCache:
        tier_obj = self.tts_q if tier == "quality" else self.tts_f
        if audio_b64:
            return self.build_prompt_from_audio(tier_obj, prompt_text or "参考音频。", audio_b64)
        p = self.presets.get(preset_id or "zh_m1") or next(iter(self.presets.values()))
        pt = prompt_text.strip() or p["prompt_text"]
        return tier_obj.prepare_prompt(pt, p["z"], p["mel"], p["spk"])

    def set_cudagraph(self, tier: str, enabled: bool):
        if tier == "quality":
            self.tts_q.cg_dec.step = self.q_cg_step if enabled else self.q_eager_step
        else:
            self.tts_f.cg_dec.step = self.f_cg_step if enabled else self.f_eager_step


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MoT-Speech · 零遗忘中英双语真流式语音合成系统</title>
<style>
  :root { --bg: #f6f8fb; --card: #ffffff; --bd: #dce2ec; --red: #a61c1c; --blue: #1d4e89; --green: #1e6b34; --text: #1f2937; --muted: #5a6578; }
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Segoe UI", sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); }
  .header { background: #fff; border-bottom: 3px solid var(--red); padding: 14px 28px; display: flex; align-items: center; justify-content: space-between; }
  .header h1 { margin: 0; font-size: 20px; color: var(--text); }
  .header span { font-size: 13px; color: var(--muted); }
  .wrap { max-width: 1120px; margin: 22px auto; padding: 0 18px; }
  .tabs { display: flex; gap: 10px; margin-bottom: 16px; }
  .tab { padding: 10px 20px; border-radius: 8px; border: 1px solid var(--bd); background: #fff; cursor: pointer; font-weight: 600; color: var(--muted); }
  .tab.active { background: var(--red); color: #fff; border-color: var(--red); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--bd); border-radius: 10px; padding: 18px; box-shadow: 0 2px 6px rgba(0,0,0,0.03); }
  .card h3 { margin: 0 0 12px 0; font-size: 15px; color: var(--text); border-left: 4px solid var(--red); padding-left: 8px; }
  label { display: block; font-size: 13px; font-weight: 600; color: var(--muted); margin: 10px 0 5px; }
  textarea, input[type=text], input[type=number], select { width: 100%; padding: 9px 11px; border: 1px solid var(--bd); border-radius: 7px; font-size: 14px; background: #fff; }
  textarea { resize: vertical; min-height: 92px; line-height: 1.5; }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .btn { padding: 10px 18px; border: none; border-radius: 7px; font-size: 14px; font-weight: 600; cursor: pointer; background: var(--red); color: #fff; }
  .btn:disabled { opacity: 0.55; cursor: not-allowed; }
  .btn.sec { background: #eef2f7; color: var(--text); border: 1px solid var(--bd); }
  .btn.rec { background: var(--blue); }
  .btn.rec.recording { background: #d97706; }
  .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 12px; }
  .mbox { background: #f8fafc; border: 1px solid var(--bd); border-radius: 8px; padding: 10px; text-align: center; }
  .mbox .v { font-size: 18px; font-weight: 700; color: var(--blue); }
  .mbox .k { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .chatbox { background: #f8fafc; border: 1px solid var(--bd); border-radius: 8px; padding: 12px; min-height: 150px; max-height: 280px; overflow-y: auto; white-space: pre-wrap; line-height: 1.6; font-size: 14px; }
  audio { width: 100%; margin-top: 10px; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 600; background: #eef6ef; color: var(--green); }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>MoT-Speech · 中英双语零遗忘真流式语音合成</h1>
    <span>Quality-Tier (12.5 Hz + I2 1-Step) &nbsp;|&nbsp; Fast-Tier (6.25 Hz joint256 + I2 1-Step) &nbsp;|&nbsp; LoRA-OFF 零遗忘边想边说</span>
  </div>
  <span class="pill" id="statusPill">就绪</span>
</div>

<div class="wrap">
  <div class="tabs">
    <button class="tab active" onclick="switchTab('tts', this)">零样本流式声音克隆（TTS）</button>
    <button class="tab" onclick="switchTab('think', this)">流式「边想边说」语音助手</button>
  </div>

  <div class="grid">
    <!-- Left: Voice Prompt & Inference Settings -->
    <div class="card">
      <h3>1. 参考音色与模型档位</h3>
      <label>选择内置参考音色（或下方上传 / 录音覆盖）</label>
      <select id="presetSel" onchange="onPresetChange()"></select>

      <label>参考音频对应文本（Prompt Text）</label>
      <input type="text" id="promptText" placeholder="上传自定义音频时请填写该参考音频说的话" />

      <label>上传自定义参考音频（WAV / FLAC / MP3，建议 3–10 秒）</label>
      <div class="row">
        <input type="file" id="audioFile" accept=".mp3,.wav,.flac,.m4a,.ogg,.aac,audio/*" onchange="onUploadFile(this)" style="flex:1;" />
        <button class="btn rec" id="recBtn" onclick="toggleRecord()">麦克风录音</button>
        <button class="btn sec" onclick="clearCustomAudio()">恢复预设</button>
      </div>
      <div id="customAudioState" style="font-size:12px;color:var(--muted);margin-top:4px;">当前使用：内置预设音色</div>
      <audio id="promptPlayer" controls></audio>

      <label>推理档位（Tier）</label>
      <select id="tierSel">
        <option value="quality">Quality-Tier（12.5 Hz + I2 1-Step · 最稳音质 · TTFA ~215ms）</option>
        <option value="fast">Fast-Tier（6.25 Hz joint256 + I2 1-Step · 极限流式 · TTFA ~158ms）</option>
      </select>

      <div class="row" style="margin-top:10px;">
        <div style="flex:1;">
          <label>随机种子 (Seed)</label>
          <input type="number" id="seedInput" value="42" />
        </div>
        <div style="flex:1;">
          <label>LLM CUDA Graph</label>
          <select id="cgSel">
            <option value="true">开启 CUDA Graph（默认）</option>
            <option value="false">关闭（纯 PyTorch Eager）</option>
          </select>
        </div>
      </div>
    </div>

    <!-- Right: Tab 1 TTS / Tab 2 Think-and-Speak -->
    <div class="card">
      <div id="panelTts">
        <h3>2. 输入目标文本（支持中英混合 / 长句自动切分）</h3>
        <label>合成文本</label>
        <textarea id="ttsText">你好，欢迎体验基于双栈 MoT 架构的中英双语连续流式语音合成系统。In addition, it switches smoothly to English with low latency.</textarea>
        <div class="row" style="margin-top:12px;">
          <button class="btn" id="ttsBtn" onclick="runTTS()">流式合成并播放</button>
          <label style="margin:0; display:flex; align-items:center; gap:5px; font-weight:500;">
            <input type="checkbox" id="clauseSplitChk" checked /> 长句自动分句（&gt;24字）
          </label>
        </div>
      </div>

      <div id="panelThink" class="hidden">
        <h3>2. 向同实例大模型提问（边思考边流式发声）</h3>
        <label>输入问题 / 指令（中英文均可）</label>
        <textarea id="thinkQuery">请用两句话简单介绍一下什么是连续自回归语音合成，以及它为什么更快。</textarea>
        <div class="row" style="margin-top:12px;">
          <button class="btn" id="thinkBtn" onclick="runThink()">开始边想边说</button>
          <select id="thinkLang" style="width:140px;">
            <option value="auto">自动识别语种</option>
            <option value="zh">中文回复</option>
            <option value="en">English Reply</option>
          </select>
        </div>
        <label style="margin-top:12px;">模型实时输出文本（LoRA-OFF 生成）</label>
        <div class="chatbox" id="thinkOut"></div>
      </div>

      <h3 style="margin-top:18px;">3. 实时流式性能与音频输出</h3>
      <div class="metrics">
        <div class="mbox"><div class="v" id="mTtfa">—</div><div class="k">首包延迟 TTFA</div></div>
        <div class="mbox"><div class="v" id="mRtf">—</div><div class="k">流式 StreamRTF</div></div>
        <div class="mbox"><div class="v" id="mDur">—</div><div class="k">音频时长</div></div>
      </div>
      <audio id="outPlayer" controls></audio>
      <div class="row" style="margin-top:8px;">
        <a id="dlLink" class="btn sec hidden" download="mot_speech_out.wav" style="text-decoration:none;">下载完整 WAV</a>
      </div>
    </div>
  </div>
</div>

<script>
let presets = [];
let customAudioB64 = null;
let audioCtx = null;
let pcmQueue = [];
let pcmReadPos = 0;
let bufferedSamples = 0;
let playbackStarted = false;
let scriptNode = null;
const PREBUFFER_SAMPLES = 6000; // 250ms @ 24kHz
let mediaRec = null;
let recChunks = [];

function setStatus(txt) { document.getElementById('statusPill').textContent = txt; }

function switchTab(t, el) {
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  el.classList.add('active');
  document.getElementById('panelTts').classList.toggle('hidden', t !== 'tts');
  document.getElementById('panelThink').classList.toggle('hidden', t !== 'think');
}

async function initPresets() {
  const res = await fetch('/api/presets');
  presets = await res.json();
  const sel = document.getElementById('presetSel');
  sel.innerHTML = presets.map(p => `<option value="${p.id}">${p.label}</option>`).join('');
  onPresetChange();
}

function onPresetChange() {
  if (customAudioB64) return;
  const pid = document.getElementById('presetSel').value;
  const p = presets.find(x => x.id === pid);
  if (p) {
    document.getElementById('promptText').value = p.prompt_text;
    document.getElementById('promptPlayer').src = '/api/preset_wav?id=' + encodeURIComponent(pid);
  }
}

async function autoTranscribePrompt(wavB64) {
  const ptEl = document.getElementById('promptText');
  ptEl.value = '';
  ptEl.placeholder = '正在自动识别参考音频文本，请稍候...';
  try {
    const resp = await fetch('/api/transcribe', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({audio_b64: wavB64})
    });
    const d = await resp.json();
    if (d.text) {
      ptEl.value = d.text;
    } else {
      ptEl.placeholder = '未能自动识别，请手动填写参考音频里实际说的话';
    }
  } catch (e) {
    ptEl.placeholder = '请手动填写参考音频里实际说的话';
  }
}

async function onUploadFile(inp) {
  const f = inp.files[0];
  if (!f) return;
  document.getElementById('promptText').value = '';
  document.getElementById('customAudioState').textContent = '正在解码音频：' + f.name + ' ...';
  try {
    const ab = await f.arrayBuffer();
    const tmpCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
    const decoded = await tmpCtx.decodeAudioData(ab);
    const wavB64 = encodeWavFromBuffer(decoded);
    customAudioB64 = wavB64;
    document.getElementById('customAudioState').textContent = '当前使用自定义上传（已转 24kHz WAV）：' + f.name;
    document.getElementById('promptPlayer').src = wavB64;
    await autoTranscribePrompt(wavB64);
  } catch (err) {
    alert('音频解码失败，请确认文件为有效 MP3/WAV/FLAC/M4A：' + err);
    document.getElementById('customAudioState').textContent = '解码失败，请重试';
  }
}

function clearCustomAudio() {
  customAudioB64 = null;
  document.getElementById('audioFile').value = '';
  document.getElementById('customAudioState').textContent = '当前使用：内置预设音色';
  onPresetChange();
}

async function toggleRecord() {
  const btn = document.getElementById('recBtn');
  if (mediaRec && mediaRec.state === 'recording') {
    mediaRec.stop();
    btn.textContent = '麦克风录音';
    btn.classList.remove('recording');
    return;
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  recChunks = [];
  mediaRec = new MediaRecorder(stream);
  mediaRec.ondataavailable = e => recChunks.push(e.data);
  mediaRec.onstop = async () => {
    const blob = new Blob(recChunks, { type: 'audio/webm' });
    const ab = await blob.arrayBuffer();
    const tmpCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
    const decoded = await tmpCtx.decodeAudioData(ab);
    const wavB64 = encodeWavFromBuffer(decoded);
    customAudioB64 = wavB64;
    document.getElementById('customAudioState').textContent = '当前使用：浏览器麦克风录音';
    document.getElementById('promptPlayer').src = wavB64;
    await autoTranscribePrompt(wavB64);
    stream.getTracks().forEach(t => t.stop());
  };
  mediaRec.start();
  btn.textContent = '停止录音';
  btn.classList.add('recording');
}

function encodeWavFromBuffer(audioBuffer) {
  const ch = audioBuffer.getChannelData(0);
  const buf = new ArrayBuffer(44 + ch.length * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF'); view.setUint32(4, 36 + ch.length * 2, true);
  writeStr(8, 'WAVE'); writeStr(12, 'fmt '); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, audioBuffer.sampleRate, true);
  view.setUint32(28, audioBuffer.sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, 'data'); view.setUint32(40, ch.length * 2, true);
  let off = 44;
  for (let i = 0; i < ch.length; i++, off += 2) {
    let s = Math.max(-1, Math.min(1, ch[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  const bytes = new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return 'data:audio/wav;base64,' + btoa(bin);
}

function ensureAudioCtx() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
  }
  if (audioCtx.state === 'suspended') audioCtx.resume();
  pcmQueue = [];
  pcmReadPos = 0;
  bufferedSamples = 0;
  playbackStarted = false;
  if (!scriptNode) {
    scriptNode = audioCtx.createScriptProcessor(2048, 0, 1);
    scriptNode.onaudioprocess = (ev) => {
      const out = ev.outputBuffer.getChannelData(0);
      if (!playbackStarted) {
        out.fill(0);
        return;
      }
      let outIdx = 0;
      while (outIdx < out.length && pcmQueue.length > 0) {
        const cur = pcmQueue[0];
        const avail = cur.length - pcmReadPos;
        const need = out.length - outIdx;
        const take = Math.min(avail, need);
        out.set(cur.subarray(pcmReadPos, pcmReadPos + take), outIdx);
        outIdx += take;
        pcmReadPos += take;
        bufferedSamples -= take;
        if (pcmReadPos >= cur.length) {
          pcmQueue.shift();
          pcmReadPos = 0;
        }
      }
      while (outIdx < out.length) {
        out[outIdx++] = 0;
      }
    };
    scriptNode.connect(audioCtx.destination);
  }
}

function playPcmF32B64(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const i16 = new Int16Array(bytes.buffer);
  if (i16.length === 0) return;
  const f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768.0;
  pcmQueue.push(f32);
  bufferedSamples += f32.length;
  if (!playbackStarted && bufferedSamples >= PREBUFFER_SAMPLES) {
    playbackStarted = true;
  }
}

function resetOutputs() {
  document.getElementById('mTtfa').textContent = '…';
  document.getElementById('mRtf').textContent = '…';
  document.getElementById('mDur').textContent = '…';
  document.getElementById('dlLink').classList.add('hidden');
}

function runTTS() {
  ensureAudioCtx();
  resetOutputs();
  setStatus('流式合成中…');
  document.getElementById('ttsBtn').disabled = true;
  const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${wsProto}//${location.host}/ws/tts`);
  ws.onopen = () => {
    ws.send(JSON.stringify({
      tier: document.getElementById('tierSel').value,
      text: document.getElementById('ttsText').value,
      prompt_text: document.getElementById('promptText').value,
      preset_id: document.getElementById('presetSel').value,
      audio_b64: customAudioB64,
      seed: parseInt(document.getElementById('seedInput').value || '42'),
      use_cudagraph: document.getElementById('cgSel').value === 'true',
      clause_split: document.getElementById('clauseSplitChk').checked,
    }));
  };
  ws.onmessage = ev => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'chunk') {
      playPcmF32B64(msg.pcm_b64);
      if (msg.ttfa_ms !== undefined) document.getElementById('mTtfa').textContent = msg.ttfa_ms.toFixed(1) + ' ms';
    } else if (msg.type === 'done') {
      playbackStarted = true;
      document.getElementById('mTtfa').textContent = msg.ttfa_ms.toFixed(1) + ' ms';
      document.getElementById('mRtf').textContent = msg.rtf.toFixed(4);
      document.getElementById('mDur').textContent = msg.dur_s.toFixed(2) + ' s';
      const url = 'data:audio/wav;base64,' + msg.wav_b64;
      document.getElementById('outPlayer').src = url;
      const dl = document.getElementById('dlLink');
      dl.href = url;
      dl.classList.remove('hidden');
      setStatus('就绪');
      document.getElementById('ttsBtn').disabled = false;
      ws.close();
    } else if (msg.type === 'error') {
      alert(msg.message);
      setStatus('出错');
      document.getElementById('ttsBtn').disabled = false;
      ws.close();
    }
  };
  ws.onerror = () => { setStatus('连接断开'); document.getElementById('ttsBtn').disabled = false; };
}

function runThink() {
  ensureAudioCtx();
  resetOutputs();
  document.getElementById('thinkOut').textContent = '';
  setStatus('边想边说中…');
  document.getElementById('thinkBtn').disabled = true;
  const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${wsProto}//${location.host}/ws/think`);
  ws.onopen = () => {
    ws.send(JSON.stringify({
      tier: document.getElementById('tierSel').value,
      query: document.getElementById('thinkQuery').value,
      lang: document.getElementById('thinkLang').value,
      prompt_text: document.getElementById('promptText').value,
      preset_id: document.getElementById('presetSel').value,
      audio_b64: customAudioB64,
      seed: parseInt(document.getElementById('seedInput').value || '42'),
      use_cudagraph: document.getElementById('cgSel').value === 'true',
    }));
  };
  ws.onmessage = ev => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'text_delta') {
      const box = document.getElementById('thinkOut');
      box.textContent += msg.text;
      box.scrollTop = box.scrollHeight;
    } else if (msg.type === 'chunk') {
      playPcmF32B64(msg.pcm_b64);
      if (msg.ttfa_ms !== undefined) document.getElementById('mTtfa').textContent = msg.ttfa_ms.toFixed(1) + ' ms';
    } else if (msg.type === 'done') {
      playbackStarted = true;
      document.getElementById('mTtfa').textContent = msg.ttfa_ms.toFixed(1) + ' ms';
      document.getElementById('mRtf').textContent = msg.rtf.toFixed(4);
      document.getElementById('mDur').textContent = msg.dur_s.toFixed(2) + ' s';
      const url = 'data:audio/wav;base64,' + msg.wav_b64;
      document.getElementById('outPlayer').src = url;
      const dl = document.getElementById('dlLink');
      dl.href = url;
      dl.classList.remove('hidden');
      setStatus('就绪');
      document.getElementById('thinkBtn').disabled = false;
      ws.close();
    } else if (msg.type === 'error') {
      alert(msg.message);
      setStatus('出错');
      document.getElementById('thinkBtn').disabled = false;
      ws.close();
    }
  };
  ws.onerror = () => { setStatus('连接断开'); document.getElementById('thinkBtn').disabled = false; };
}

initPresets();
</script>
</body>
</html>
"""



WHISPER_PY = "/home/guozhengwei/projects/DiTReducio/.venv/bin/python"
WHISPER_DIR = "/home/guozhengwei/projects/DiTReducio/checkpoints/eval/faster-whisper-large-v3"


async def handle_transcribe(request: web.Request) -> web.Response:
    import subprocess, tempfile
    data = await request.json()
    audio_b64 = data.get("audio_b64") or ""
    if not audio_b64:
        return web.json_response({"text": ""})
    raw = base64.b64decode(audio_b64.split(",")[-1])
    w24 = _wav_bytes_to_24k(raw)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_path = tf.name
    try:
        sf.write(tmp_path, w24.numpy(), SR)
        code = (
            "from faster_whisper import WhisperModel; "
            f"m = WhisperModel({WHISPER_DIR!r}, device='cpu', compute_type='int8'); "
            f"segs, _ = m.transcribe({tmp_path!r}); "
            "print(''.join(s.text for s in segs).strip())"
        )
        proc = await asyncio.create_subprocess_exec(
            WHISPER_PY, "-c", code,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        txt = out.decode("utf-8", "ignore").strip() if proc.returncode == 0 else ""
        return web.json_response({"text": txt})
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


async def handle_index(request: web.Request) -> web.Response:
    return web.Response(text=HTML_PAGE, content_type="text/html", charset="utf-8")


async def handle_presets(request: web.Request) -> web.Response:
    eng: MoTEngine = request.app["engine"]
    out = [
        {"id": p["id"], "label": p["label"], "lang": p["lang"], "prompt_text": p["prompt_text"]}
        for p in eng.presets.values()
    ]
    return web.json_response(out)


async def handle_preset_wav(request: web.Request) -> web.Response:
    eng: MoTEngine = request.app["engine"]
    pid = request.query.get("id", "zh_m1")
    p = eng.presets.get(pid)
    if not p or not Path(p["wav_path"]).exists():
        raise web.HTTPNotFound()
    return web.FileResponse(p["wav_path"])


async def handle_ws_tts(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=32 * 1024 * 1024)
    await ws.prepare(request)
    eng: MoTEngine = request.app["engine"]
    try:
        req = await ws.receive_json()
        tier = req.get("tier", "quality")
        text = (req.get("text") or "").strip()
        if not text:
            await ws.send_json({"type": "error", "message": "请输入目标文本"})
            return ws
        prompt_text = req.get("prompt_text") or ""
        preset_id = req.get("preset_id")
        audio_b64 = req.get("audio_b64")
        seed = int(req.get("seed", 42))
        use_cg = bool(req.get("use_cudagraph", True))
        clause_split = bool(req.get("clause_split", True))

        async with eng.lock:
            eng.set_cudagraph(tier, use_cg)
            pc = eng.get_prompt(tier, preset_id, prompt_text, audio_b64)
            clauses = _split_long_text(text, clause_split)

            all_pcms: list[np.ndarray] = []
            ttfa_ms: float | None = None
            net_sec = 0.0
            t_start = time.perf_counter()

            for c_idx, cl in enumerate(clauses):
                if tier == "quality":
                    for ch in eng.tts_q.synthesize_stream(
                        pc, cl, chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=1, seed=seed + c_idx
                    ):
                        pcm = ch.pcm
                        if len(clauses) > 1 and ch.is_final:
                            pcm = _safe_trim_and_fade(pcm)
                        elif c_idx > 0 and ch.chunk_index == 0 and pcm.size > 240:
                            pcm = pcm.copy()
                            pcm[:240] *= np.linspace(0.0, 1.0, 240, dtype=np.float32)
                        if pcm.size > 0:
                            if ttfa_ms is None:
                                ttfa_ms = (time.perf_counter() - t_start - net_sec) * 1000.0
                            all_pcms.append(pcm)
                            b64 = base64.b64encode((np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()).decode("ascii")
                            ts0 = time.perf_counter()
                            await ws.send_json({"type": "chunk", "pcm_b64": b64, "ttfa_ms": ttfa_ms})
                            net_sec += time.perf_counter() - ts0
                else:
                    for pcm, is_fin in iter_fast_stream(eng.tts_f, pc, cl, flow_nfe=1, seed=seed + c_idx):
                        if len(clauses) > 1 and is_fin:
                            pcm = _safe_trim_and_fade(pcm)
                        if pcm.size > 0:
                            if ttfa_ms is None:
                                ttfa_ms = (time.perf_counter() - t_start - net_sec) * 1000.0
                            all_pcms.append(pcm)
                            b64 = base64.b64encode((np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()).decode("ascii")
                            ts0 = time.perf_counter()
                            await ws.send_json({"type": "chunk", "pcm_b64": b64, "ttfa_ms": ttfa_ms})
                            net_sec += time.perf_counter() - ts0

            tot = max(1e-6, time.perf_counter() - t_start - net_sec)
            full_wav = np.concatenate(all_pcms, axis=0) if all_pcms else np.zeros(0, dtype=np.float32)
            dur_s = len(full_wav) / float(SR)
            rtf = tot / max(1e-6, dur_s)
            await ws.send_json({
                "type": "done",
                "ttfa_ms": ttfa_ms or tot * 1000.0,
                "rtf": rtf,
                "dur_s": dur_s,
                "wav_b64": _pcm_to_wav_b64(full_wav),
            })
    except Exception as exc:
        if not ws.closed:
            await ws.send_json({"type": "error", "message": str(exc)})
    finally:
        await ws.close()
    return ws


async def handle_ws_think(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=32 * 1024 * 1024)
    await ws.prepare(request)
    eng: MoTEngine = request.app["engine"]
    try:
        req = await ws.receive_json()
        tier = req.get("tier", "quality")
        query = (req.get("query") or "").strip()
        if not query:
            await ws.send_json({"type": "error", "message": "请输入问题或指令"})
            return ws
        lang = req.get("lang", "auto")
        if lang == "auto":
            lang = _detect_lang(query)
        prompt_text = req.get("prompt_text") or ""
        preset_id = req.get("preset_id")
        audio_b64 = req.get("audio_b64")
        seed = int(req.get("seed", 42))
        use_cg = bool(req.get("use_cudagraph", True))

        async with eng.lock:
            eng.set_cudagraph(tier, use_cg)
            pc = eng.get_prompt(tier, preset_id, prompt_text, audio_b64)
            tts_host = eng.tts_q if tier == "quality" else eng.tts_f
            lm = tts_host.lm
            tok = eng.tts_q.tok

            sys_prompt = "你是一个简洁友好的语音助手，请用简短清晰的口语直接回答用户问题，不要使用Markdown符号或列表。" if lang == "zh" else "You are a concise, helpful voice assistant. Answer directly in clear spoken sentences without markdown."
            chat = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": query}]
            prompt_str = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt_str, return_tensors="pt").input_ids.to(eng.device)

            past_kv = None
            next_in = ids
            gen_ids: list[int] = []
            clauses: list[str] = []
            clause_wavs: list[np.ndarray] = []
            emitted_len = 0
            clause_tok_cnt = 0
            ttfa_ms: float | None = None
            t_start = time.perf_counter()

            async def _speak_clause(cl_text: str, c_idx: int):
                nonlocal ttfa_ms
                tts_in = cl_text.strip().strip(_PUNCT_STRIP)
                if not tts_in:
                    return
                lm.set_text_lora_enabled(True)
                c_pcms: list[np.ndarray] = []
                if tier == "quality":
                    for ch in eng.tts_q.synthesize_stream(
                        pc, tts_in, chunk_mode="fast_8z", cfg_scale=2.0, noise_scale=0.5, flow_nfe=1, seed=seed + c_idx
                    ):
                        if ch.pcm.size > 0:
                            c_pcms.append(ch.pcm)
                else:
                    r = eng.tts_f.synthesize_stream(pc, tts_in, flow_nfe=1, seed=seed + c_idx)
                    if r["wav"].size > 0:
                        c_pcms.append(r["wav"])
                w = np.concatenate(c_pcms, axis=0) if c_pcms else np.zeros(0, dtype=np.float32)
                w = _safe_trim_and_fade(w)
                if w.size > 0:
                    if ttfa_ms is None:
                        ttfa_ms = (time.perf_counter() - t_start) * 1000.0
                    clause_wavs.append(w)
                    b64 = base64.b64encode((np.clip(w, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()).decode("ascii")
                    await ws.send_json({"type": "chunk", "pcm_b64": b64, "ttfa_ms": ttfa_ms})

            with torch.no_grad():
                for _ in range(100):
                    lm.set_text_lora_enabled(False)
                    out = lm.text_decoder(input_ids=next_in, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    h = out.last_hidden_state[:, -1, :]
                    logits = F.linear(h, lm.text_decoder.embed_tokens.weight)
                    nxt = int(logits.argmax(dim=-1).item())
                    if nxt == tok.eos_token_id:
                        break
                    tok_piece = tok.decode([nxt])
                    if (
                        lang == "en"
                        and tok_piece.startswith((" ", "\n"))
                        and _clause_split_ready(
                            tok.decode(gen_ids, skip_special_tokens=True)[emitted_len:],
                            clause_tok_cnt, lang, is_first_clause=(len(clauses) == 0), at_en_word_end=True,
                        )
                    ):
                        cur_prev = tok.decode(gen_ids, skip_special_tokens=True)
                        cl = cur_prev[emitted_len:].strip()
                        emitted_len = len(cur_prev)
                        clauses.append(cl)
                        clause_tok_cnt = 0
                        await _speak_clause(cl, len(clauses) - 1)

                    gen_ids.append(nxt)
                    clause_tok_cnt += 1
                    next_in = torch.tensor([[nxt]], device=eng.device, dtype=torch.long)
                    await ws.send_json({"type": "text_delta", "text": tok_piece})

                    cur_full = tok.decode(gen_ids, skip_special_tokens=True)
                    pending = cur_full[emitted_len:]
                    if lang == "zh" and _clause_split_ready(
                        pending, clause_tok_cnt, lang, is_first_clause=(len(clauses) == 0), at_en_word_end=True
                    ):
                        cl = pending.strip()
                        emitted_len = len(cur_full)
                        clauses.append(cl)
                        clause_tok_cnt = 0
                        await _speak_clause(cl, len(clauses) - 1)

                rem = tok.decode(gen_ids, skip_special_tokens=True)[emitted_len:].strip()
                if rem:
                    clauses.append(rem)
                    await _speak_clause(rem, len(clauses) - 1)
                lm.set_text_lora_enabled(True)

            tot = time.perf_counter() - t_start
            full_wav = np.concatenate(clause_wavs, axis=0) if clause_wavs else np.zeros(0, dtype=np.float32)
            dur_s = len(full_wav) / float(SR)
            rtf = tot / max(1e-6, dur_s)
            await ws.send_json({
                "type": "done",
                "ttfa_ms": ttfa_ms or tot * 1000.0,
                "rtf": rtf,
                "dur_s": dur_s,
                "wav_b64": _pcm_to_wav_b64(full_wav),
            })
    except Exception as exc:
        if not ws.closed:
            await ws.send_json({"type": "error", "message": str(exc)})
    finally:
        await ws.close()
    return ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    eng = MoTEngine(device)

    app = web.Application(client_max_size=32 * 1024 * 1024)
    app["engine"] = eng
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/presets", handle_presets)
    app.router.add_get("/api/preset_wav", handle_preset_wav)
    app.router.add_post("/api/transcribe", handle_transcribe)
    app.router.add_get("/ws/tts", handle_ws_tts)
    app.router.add_get("/ws/think", handle_ws_think)

    print(f"[WebUI] Listening on http://{args.host}:{args.port}", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
