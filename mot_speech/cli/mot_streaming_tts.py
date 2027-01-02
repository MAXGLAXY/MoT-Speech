"""Phase 4.1: True End-to-End Chunk-by-Chunk Streaming TTS Pipeline.

Pipeline (100% causal streaming, ZERO S3Tokenizer ONNX at runtime, LoRA-OFF = 0.0):
  Text Tokens -> MoT Continuous-AR LM (2.1b, StaticCUDAGraph CG512, 12.5 Hz 128d z_hat)
              -> Strictly Causal Z128->25Hz Adapter (A1, 10.07M, fp64 prefix_diff = 2.22e-16)
              -> 100% Frozen CosyVoice2 flow.pt (Chunk-Causal Encoder + CFM, streaming=True, nfe=6/4)
              -> 100% Frozen CosyVoice2 hift.pt (HiFT vocoder + 8-mel-frame overlap-fade cache)
              -> Chunk-by-Chunk 24 kHz PCM waveform yield
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.cosyvoice2_z128_flow import CosyVoice2Z128FlowBridge
from mot_speech.codec.mel_hift import load_cosyvoice2_hift
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
from mot_speech.utils.common import fade_in_out
from tools.bench_compile_rtf import StaticCUDAGraphDecoder

SR = 24000
MEL_HOP = 480


@dataclass
class PromptCache:
    """Per-speaker precomputed prompt features (computed once per reference speaker)."""
    prompt_text: str
    prompt_z: torch.Tensor          # [T_pz, 128] float32 on device
    prompt_mel: torch.Tensor        # [1, 4*T_pz, 80] float32 on device
    speaker_emb: torch.Tensor       # [192] float32 on device
    spk_flow_emb: torch.Tensor      # [1, 80] float32 on device
    prompt_tok_len: int             # 2 * T_pz
    prep_sec: float


@dataclass
class StreamChunk:
    chunk_index: int
    pcm: np.ndarray                 # 1D float32 [-1, 1] at 24 kHz
    emit_wall_sec: float            # wall-clock seconds since text-ready start
    token_offset_end: int           # 25 Hz tokens committed through this chunk
    is_final: bool


class MoTStreamingTTS:
    """True chunk-by-chunk streaming synthesizer combining MoT 2.1b (CG512) + A1 Adapter + Frozen Flow/HiFT."""

    def __init__(
        self,
        lm_ckpt: str | Path,
        adapter_ckpt: str | Path,
        model_dir: str | Path,
        cv2_dir: str | Path,
        device: str | torch.device = "cuda:0",
        max_cache_len: int = 512,
    ):
        self.device = torch.device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # 1. Load 2.1b MoT LM + StaticCache CUDAGraph
        self.lm, self.tok = load_mot_lm_from_ckpt(str(lm_ckpt), str(model_dir), str(self.device), "fp32")
        self.lm.eval()
        self.max_cache_len = max_cache_len
        self.cg_dec = StaticCUDAGraphDecoder(
            self.lm.speech_decoder, max_cache_len=max_cache_len, device=self.device, dtype=torch.float32
        )

        # 2. Load A1 Causal Adapter + 100% Frozen CosyVoice2 flow.pt
        ck = torch.load(str(adapter_ckpt), map_location="cpu", weights_only=True)
        cfg = ck.get("adapter_cfg", {"pre_dilations": [1, 1], "post_dilations": [1, 1], "kernel_size": 3})
        self.bridge = CosyVoice2Z128FlowBridge.from_pretrained(
            cv2_dir,
            device=self.device,
            freeze_all_flow=True,
            pre_dilations=tuple(cfg["pre_dilations"]),
            post_dilations=tuple(cfg["post_dilations"]),
            kernel_size=int(cfg["kernel_size"]),
        )
        self.bridge.adapter.load_state_dict(ck["adapter"])
        self.bridge.eval()

        # 3. Load 100% Frozen CosyVoice2 hift.pt + CosyVoice2 overlap-fade cache constants
        self.hift = load_cosyvoice2_hift(Path(cv2_dir) / "hift.pt", self.device)
        self.mel_cache_len = 8
        self.source_cache_len = self.mel_cache_len * MEL_HOP  # 3840 samples = 160 ms
        self.speech_window = np.hamming(2 * self.source_cache_len)
        self.pre_lookahead_len = int(getattr(self.bridge.flow, "pre_lookahead_len", 3))
        self.token_mel_ratio = int(getattr(self.bridge.flow, "token_mel_ratio", 2))
        self.static_chunk_tok = int(getattr(self.bridge.flow.encoder, "static_chunk_size", 25))

    @torch.inference_mode()
    def prepare_prompt(
        self,
        prompt_text: str,
        prompt_z: torch.Tensor,
        prompt_mel: torch.Tensor,
        speaker_emb: torch.Tensor,
    ) -> PromptCache:
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        pz = prompt_z.to(device=self.device, dtype=torch.float32)
        pm = prompt_mel.to(device=self.device, dtype=torch.float32)
        if pm.dim() == 2:
            pm = pm.unsqueeze(0)
        lp_z = min(pz.shape[0], pm.shape[1] // 4)
        pz = pz[:lp_z]
        pm = pm[:, : lp_z * 4, :]
        spk = speaker_emb.to(device=self.device, dtype=torch.float32)
        spk_flow = self.bridge.flow.spk_embed_affine_layer(F.normalize(spk.unsqueeze(0), dim=1))
        torch.cuda.synchronize(self.device)
        return PromptCache(
            prompt_text=prompt_text,
            prompt_z=pz,
            prompt_mel=pm,
            speaker_emb=spk,
            spk_flow_emb=spk_flow,
            prompt_tok_len=lp_z * 2,
            prep_sec=time.perf_counter() - t0,
        )

    @torch.inference_mode()
    def render_mel_chunk(
        self,
        prompt_cache: PromptCache,
        gen_z_prefix: torch.Tensor,  # [T_gz, 128] on device
        token_offset: int,
        *,
        n_timesteps: int = 6,
        streaming: bool = True,
        finalize: bool = False,
    ) -> torch.Tensor:
        """Renders target Mel [1, 80, T_new_mel] starting from `token_offset` (25Hz tokens)."""
        z_cat = torch.cat([prompt_cache.prompt_z, gen_z_prefix], dim=0).unsqueeze(0)
        tok_emb = self.bridge.adapter(z_cat)  # [1, prompt_tok_len + 2*T_gz, 512]
        if finalize:
            tok_len = torch.tensor([tok_emb.shape[1]], device=self.device, dtype=torch.long)
            h, _ = self.bridge.flow.encoder(tok_emb, tok_len, streaming=streaming)
        else:
            main_emb = tok_emb[:, : -self.pre_lookahead_len, :]
            ctx_emb = tok_emb[:, -self.pre_lookahead_len :, :]
            tok_len = torch.tensor([main_emb.shape[1]], device=self.device, dtype=torch.long)
            h, _ = self.bridge.flow.encoder(main_emb, tok_len, context=ctx_emb, streaming=streaming)
        h = self.bridge.flow.encoder_proj(h)

        mel_len1 = prompt_cache.prompt_mel.shape[1]
        mel_len2 = h.shape[1] - mel_len1
        conds = torch.zeros((1, mel_len1 + mel_len2, 80), device=self.device, dtype=h.dtype)
        conds[:, :mel_len1] = prompt_cache.prompt_mel.to(h.dtype)
        mask = torch.ones((1, 1, mel_len1 + mel_len2), device=self.device, dtype=h.dtype)

        feat, _ = self.bridge.flow.decoder(
            mu=h.transpose(1, 2).contiguous(),
            mask=mask,
            spks=prompt_cache.spk_flow_emb.to(h.dtype),
            cond=conds.transpose(1, 2).contiguous(),
            n_timesteps=n_timesteps,
            streaming=streaming,
        )
        # Drop prompt mel + previously emitted target mel frames
        start_mel = mel_len1 + token_offset * self.token_mel_ratio
        return feat[:, :, start_mel:].float()

    @torch.inference_mode()
    def _mel_to_pcm_with_cache(
        self,
        new_mel: torch.Tensor,
        hift_cache: Optional[dict],
        finalize: bool,
    ) -> tuple[np.ndarray, Optional[dict]]:
        if hift_cache is not None:
            mel_in = torch.cat([hift_cache["mel"], new_mel], dim=2)
            cache_source = hift_cache["source"]
        else:
            mel_in = new_mel
            cache_source = torch.zeros(1, 1, 0, device=self.device)

        tts_speech, tts_source = self.hift.inference(speech_feat=mel_in, cache_source=cache_source)
        if hift_cache is not None:
            tts_speech = fade_in_out(tts_speech, hift_cache["speech"], self.speech_window)

        if not finalize:
            new_cache = {
                "mel": mel_in[:, :, -self.mel_cache_len :],
                "source": tts_source[:, :, -self.source_cache_len :],
                "speech": tts_speech[:, -self.source_cache_len :],
            }
            out_speech = tts_speech[:, : -self.source_cache_len]
            return out_speech[0].clamp(-1.0, 1.0).cpu().float().numpy(), new_cache
        else:
            return tts_speech[0].clamp(-1.0, 1.0).cpu().float().numpy(), None

    @torch.inference_mode()
    def render_from_zhat_stream(
        self,
        prompt_cache: PromptCache,
        full_zhat: torch.Tensor,
        *,
        chunk_mode: str = "fast_8z",
        n_timesteps: int = 6,
    ) -> tuple[np.ndarray, torch.Tensor, list[int]]:
        """Deterministic chunk-by-chunk renderer on a fixed `full_zhat` (for consistency testing)."""
        full_zhat = full_zhat.to(device=self.device, dtype=torch.float32)
        if chunk_mode == "full":
            mel = self.render_mel_chunk(prompt_cache, full_zhat, 0, n_timesteps=n_timesteps, streaming=True, finalize=True)
            wav, _ = self.hift.inference(speech_feat=mel)
            return wav[0].clamp(-1.0, 1.0).cpu().float().numpy(), mel.cpu(), [full_zhat.shape[0] * 2]

        first_hop, hop_tok, max_hop, scale = self._schedule_params(chunk_mode, prompt_cache.prompt_tok_len)
        token_offset = 0
        hift_cache = None
        pcm_parts, mel_parts, boundaries = [], [], []
        tot_z = full_zhat.shape[0]

        for step_z in range(1, tot_z + 1):
            cur_tok = step_z * 2
            this_hop = first_hop if token_offset == 0 else hop_tok
            # Ensure even token boundary aligned to 12.5Hz z frames & enough lookahead (pre_lookahead_len=3 -> 4 tokens = 2 z)
            if cur_tok - token_offset >= this_hop + self.pre_lookahead_len:
                # Commit exact `commit_tok` (even, or exact `this_hop`) with exact `pre_lookahead_len` lookahead
                need_tok = token_offset + this_hop + self.pre_lookahead_len
                need_z = (need_tok + 1) // 2
                if need_z <= step_z:
                    z_sub = full_zhat[:need_z]
                    new_mel = self.render_mel_chunk(
                        prompt_cache, z_sub, token_offset, n_timesteps=n_timesteps, streaming=True, finalize=False
                    )
                    # Note: when need_tok is odd, z_sub*2 = need_tok+1, so main_emb has 1 extra token beyond this_hop
                    committed_tok = (need_z * 2 - self.pre_lookahead_len) - token_offset
                    mel_parts.append(new_mel.cpu())
                    pcm, hift_cache = self._mel_to_pcm_with_cache(new_mel, hift_cache, finalize=False)
                    pcm_parts.append(pcm)
                    token_offset += committed_tok
                    boundaries.append(token_offset)
                    hop_tok = min(max_hop, hop_tok * scale)

        # Final tail
        if token_offset < tot_z * 2:
            new_mel = self.render_mel_chunk(
                prompt_cache, full_zhat, token_offset, n_timesteps=n_timesteps, streaming=True, finalize=True
            )
            mel_parts.append(new_mel.cpu())
            pcm, hift_cache = self._mel_to_pcm_with_cache(new_mel, hift_cache, finalize=True)
            pcm_parts.append(pcm)
            boundaries.append(tot_z * 2)
        elif hift_cache is not None:
            # Edge case: flush remaining tail cache if exact boundary hit
            pcm_parts.append(hift_cache["speech"][0].clamp(-1.0, 1.0).cpu().float().numpy())

        full_pcm = np.concatenate(pcm_parts) if pcm_parts else np.zeros(0, dtype=np.float32)
        full_mel = torch.cat(mel_parts, dim=2) if mel_parts else torch.zeros(1, 80, 0, dtype=torch.float32)
        return full_pcm, full_mel, boundaries

    def _schedule_params(self, chunk_mode: str, prompt_tok_len: int) -> tuple[int, int, int, int]:
        """Returns (first_hop_tok, next_hop_tok, max_hop_tok, scale_factor)."""
        if chunk_mode == "fast_6z":
            return 12, 24, 96, 2
        if chunk_mode == "fast_8z":
            return 16, 32, 96, 2
        if chunk_mode == "aligned_25tok":
            # Align first boundary strictly to static_chunk_size=25 (exact CosyVoice2 block alignment)
            pad = (self.static_chunk_tok - (prompt_tok_len % self.static_chunk_tok)) % self.static_chunk_tok
            first = self.static_chunk_tok + pad if pad < 10 else pad
            return first, self.static_chunk_tok, 4 * self.static_chunk_tok, 2
        raise ValueError(f"Unknown chunk_mode: {chunk_mode}")

    @torch.inference_mode()
    def synthesize_stream(
        self,
        prompt_cache: PromptCache,
        target_text: str,
        *,
        chunk_mode: str = "fast_8z",
        cfg_scale: float = 2.0,
        lm_nfe: int = 4,
        noise_scale: float = 0.5,
        sway_coef: float = -0.5,
        flow_nfe: int = 6,
        min_frames: int = 4,
        max_frames: int = 200,
        stop_threshold: float = 0.5,
        seed: int = 42,
    ) -> Iterator[StreamChunk]:
        """TRUE chunk-by-chunk end-to-end streaming generator.

        Clock starts at `t_start` right after text string arrives (including tokenization & prefill).
        Yields `StreamChunk` immediately as each chunk's PCM is ready on CPU.
        """
        torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        cid, uid = tokenize_text_pair(self.tok, prompt_cache.prompt_text, target_text, self.device)
        dtype = self.lm.start_speech.dtype
        spk = self.lm._prepare_spk(prompt_cache.speaker_emb, 1, self.device, dtype)
        spk_single = spk[0] if spk is not None else None
        prompt_norm = self.lm.norm_z(prompt_cache.prompt_z)
        sp_prefix = self.lm._build_speech_prefix(prompt_norm, spk_single)
        len_sp_pre = len(sp_prefix)

        self.cg_dec.static_cache.reset()
        text_kv, text_mask, text_lens = self.lm._encode_text_kv_left_padded((cid, uid))
        max_t = int(text_mask.shape[1])
        len_cond_total = max_t + len_sp_pre

        use_cg = (len_cond_total + max_frames + 1 <= self.max_cache_len)
        gen = torch.Generator(device=self.device).manual_seed(seed)

        if use_cg:
            for l_idx in range(len(text_kv.key_cache)):
                self.cg_dec.static_cache.key_cache[l_idx][:, :, :max_t, :].copy_(text_kv.key_cache[l_idx])
                self.cg_dec.static_cache.value_cache[l_idx][:, :, :max_t, :].copy_(text_kv.value_cache[l_idx])

            neg_inf = torch.finfo(dtype).min
            valid_kv = torch.zeros((2, self.max_cache_len), device=self.device, dtype=torch.bool)
            valid_kv[:, :max_t] = text_mask.bool()
            valid_kv[:, max_t:len_cond_total] = True

            s_off = torch.arange(len_sp_pre, device=self.device, dtype=torch.long)
            prefill_pos = text_lens[:, None] + s_off[None, :]
            prefill_cpos = torch.arange(max_t, len_cond_total, device=self.device, dtype=torch.long)
            k_idx = torch.arange(self.max_cache_len, device=self.device, dtype=torch.long)[None, :]
            allow_prefill = valid_kv[:, None, :] & (k_idx[None, :, :] <= prefill_cpos[:, None])
            prefill_mask_4d = torch.where(
                allow_prefill[:, None, :, :],
                torch.zeros((), device=self.device, dtype=dtype),
                torch.full((), neg_inf, device=self.device, dtype=dtype),
            )
            sp_out = self.lm.speech_decoder(
                inputs_embeds=sp_prefix.unsqueeze(0).expand(2, -1, -1),
                attention_mask=prefill_mask_4d,
                position_ids=prefill_pos,
                past_key_values=self.cg_dec.static_cache,
                cache_position=prefill_cpos,
                use_cache=True,
            )
            cur_hidden = sp_out.last_hidden_state[:, -1]
            base_pos = text_lens + len_sp_pre
            self.cg_dec.buf_mask.copy_(
                torch.where(
                    valid_kv[:, None, None, :],
                    torch.zeros((), device=self.device, dtype=dtype),
                    torch.full((), neg_inf, device=self.device, dtype=dtype),
                )
            )
            prompt_kv = self.lm.flow_head.encode_prompt_kv(prompt_norm.to(dtype=dtype).unsqueeze(0), None)
        else:
            # Safe eager fallback for ultra-long sequences (>512)
            gz, _, _ = self.lm.generate_latents(
                cid, uid, prompt_cache.prompt_z, speaker_emb=prompt_cache.speaker_emb,
                min_frames=min_frames, max_frames=max_frames, stop_threshold=stop_threshold,
                cfg_scale=cfg_scale, nfe=lm_nfe, noise_scale=noise_scale, sway_coef=sway_coef, generator=gen,
            )
            mel = self.render_mel_chunk(prompt_cache, gz, 0, n_timesteps=flow_nfe, streaming=True, finalize=True)
            wav, _ = self.hift.inference(speech_feat=mel)
            torch.cuda.synchronize(self.device)
            yield StreamChunk(0, wav[0].clamp(-1.0, 1.0).cpu().float().numpy(), time.perf_counter() - t_start, gz.shape[0] * 2, True)
            return

        if chunk_mode != "full":
            first_hop, hop_tok, max_hop, scale = self._schedule_params(chunk_mode, prompt_cache.prompt_tok_len)
        else:
            first_hop = hop_tok = max_hop = 10**9
            scale = 1

        frames_norm: list[torch.Tensor] = []
        token_offset = 0
        chunk_idx = 0
        hift_cache = None

        for step_idx in range(max_frames):
            condition = cur_hidden[0:1]
            uncond_condition = cur_hidden[1:2]
            if step_idx >= min_frames:
                if self.lm.stop_head(condition).float().sigmoid().item() >= stop_threshold:
                    break

            z_next = self.lm.flow_head.sample_with_prompt(
                condition, uncond_condition, prompt_kv,
                cfg_scale=cfg_scale, nfe=lm_nfe, noise_scale=noise_scale, sway_coef=sway_coef, generator=gen,
            )
            frames_norm.append(z_next)

            # Immediately check if chunk threshold is reached BEFORE waiting for full utterance!
            if chunk_mode != "full":
                cur_z_len = len(frames_norm)
                this_hop = first_hop if token_offset == 0 else hop_tok
                need_tok = token_offset + this_hop + self.pre_lookahead_len
                need_z = (need_tok + 1) // 2
                if cur_z_len >= need_z:
                    z_prefix = self.lm.denorm_z(torch.cat(frames_norm, dim=0))
                    new_mel = self.render_mel_chunk(
                        prompt_cache, z_prefix, token_offset, n_timesteps=flow_nfe, streaming=True, finalize=False
                    )
                    pcm, hift_cache = self._mel_to_pcm_with_cache(new_mel, hift_cache, finalize=False)
                    committed_tok = (cur_z_len * 2 - self.pre_lookahead_len) - token_offset
                    token_offset += committed_tok
                    hop_tok = min(max_hop, hop_tok * scale)
                    torch.cuda.synchronize(self.device)
                    yield StreamChunk(chunk_idx, pcm, time.perf_counter() - t_start, token_offset, False)
                    chunk_idx += 1

            if step_idx + 1 < max_frames:
                step_emb = self.lm.embed_latents(z_next).to(dtype=dtype).unsqueeze(1).expand(2, -1, -1)
                cur_hidden = self.cg_dec.step(step_emb, len_cond_total + step_idx, base_pos + step_idx)

        # Final flush
        if frames_norm:
            z_full = self.lm.denorm_z(torch.cat(frames_norm, dim=0))
            if token_offset < z_full.shape[0] * 2:
                new_mel = self.render_mel_chunk(
                    prompt_cache, z_full, token_offset, n_timesteps=flow_nfe, streaming=True, finalize=True
                )
                pcm, _ = self._mel_to_pcm_with_cache(new_mel, hift_cache, finalize=True)
                torch.cuda.synchronize(self.device)
                yield StreamChunk(chunk_idx, pcm, time.perf_counter() - t_start, z_full.shape[0] * 2, True)
            elif hift_cache is not None:
                pcm = hift_cache["speech"][0].clamp(-1.0, 1.0).cpu().float().numpy()
                torch.cuda.synchronize(self.device)
                yield StreamChunk(chunk_idx, pcm, time.perf_counter() - t_start, token_offset, True)
