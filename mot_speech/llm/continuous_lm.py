"""0-LocalTransformer Continuous Autoregressive Speech LM (Qwen2-0.5B + Per-Frame AdaLN MLP Flow Head).

Streamlined 12.5 Hz Mimi-32d-VAE continuous TTS architecture:
  - Pretrained CosyVoice 2 Qwen2-0.5B + SOS/TASK control weights + speech_rms normalization
  - CAM++ 192d speaker prefix + CFG (null_text_embed) + DynamicCache (B=2)
  - Per-frame 3-layer AdaLN-Zero ResMLP Flow Head (~2.8M params) via stratified OT-CFM
  - Self-contained: zero modifications to dac_lm.py or any existing module.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import Qwen2Config, Qwen2Model
from transformers.cache_utils import DynamicCache


@dataclass
class ContinuousLMConfig:
    model_dir: str = "../pretrained_models/acoustic_backend"
    attn_implementation: str = "sdpa"
    latent_dim: int = 32
    frame_hidden: int = 256
    flow_hidden: int = 512
    flow_ffn: int = 1024
    flow_layers: int = 3
    flow_mult: int = 4             # Parallel OT-CFM samples per frame during training
    sigma_min: float = 1e-4
    hist_noise_max: float = 0.25   # Exposure-bias noise augmentation on target input history
    hist_noise_prob: float = 0.80
    stop_loss_weight: float = 0.2
    cfg_text_drop_prob: float = 0.1
    speaker_emb_dim: int = 192
    speaker_dropout: float = 0.1
    speaker_noise_std: float = 0.02


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(dtype=x.dtype)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 256, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = (t.float() * 1000.0)[:, None] * freqs[None, :]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype=t.dtype)


class AdaLNResMLPBlock(nn.Module):
    """Per-frame AdaLN-Zero residual MLP block (no sequence attention, ~0.8M params)."""

    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )
        self.adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 3 * dim),
        )
        nn.init.zeros_(self.adaln[-1].weight)
        nn.init.zeros_(self.adaln[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaln(c).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.ffn(h)


class AdaLNFlowMLPHead(nn.Module):
    """Per-frame 3-layer AdaLN-Zero ResMLP OT-CFM head mapping h_t [N, 896] -> z_t [N, 32]."""

    def __init__(self, cond_dim: int, latent_dim: int, hidden_dim: int = 512, ffn_dim: int = 1024, num_layers: int = 3):
        super().__init__()
        self.latent_dim = latent_dim
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(cond_dim),
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embed = SinusoidalTimeEmb(256)
        self.time_mlp = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.x_proj = nn.Linear(latent_dim, hidden_dim)
        self.blocks = nn.ModuleList([AdaLNResMLPBlock(hidden_dim, ffn_dim) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim))
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def project_cond(self, cond: torch.Tensor) -> torch.Tensor:
        return self.cond_proj(cond)

    def forward_from_projected(self, x_t: torch.Tensor, t: torch.Tensor, c_cond: torch.Tensor) -> torch.Tensor:
        c = c_cond + self.time_mlp(self.time_embed(t).to(dtype=x_t.dtype))
        h = self.x_proj(x_t)
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.final_adaln(c).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h)

    @staticmethod
    def _time_schedule(nfe: int, sway_coef: float, device: torch.device) -> torch.Tensor:
        u = torch.linspace(0.0, 1.0, nfe + 1, device=device, dtype=torch.float32)
        if sway_coef != 0.0:
            t = u + sway_coef * (torch.cos(0.5 * math.pi * u) - 1.0 + u)
            t[0] = 0.0
            t[-1] = 1.0
            return t
        return u

    @torch.inference_mode()
    def sample(
        self,
        cond: torch.Tensor,
        uncond: torch.Tensor | None = None,
        *,
        cfg_scale: float = 1.5,
        nfe: int = 8,
        noise_scale: float = 1.0,
        sway_coef: float = -0.5,
        solver: str = "euler",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample latent frame(s) [B, latent_dim] via OT-CFM ODE integration."""
        device = cond.device
        dtype = cond.dtype
        bsz = cond.shape[0]
        use_cfg = uncond is not None and cfg_scale != 1.0

        # Project Qwen conditioning ONCE before ODE loop
        if use_cfg:
            c_both = self.project_cond(torch.cat([cond, uncond], dim=0))  # [2*B, H]
        else:
            c_one = self.project_cond(cond)  # [B, H]

        x = torch.randn((bsz, self.latent_dim), device=device, dtype=dtype, generator=generator) * float(noise_scale)
        ts = self._time_schedule(nfe, sway_coef, device)

        if solver == "euler":
            # Pure-Eager optimization: precompute time embeddings and AdaLN parameters for all NFE steps in 1 batched pass.
            t_embs = self.time_mlp(self.time_embed(ts[:-1]).to(dtype=dtype))  # [nfe, H]
            c_base = c_both if use_cfg else c_one                             # [M, H]
            c_all = c_base.unsqueeze(0) + t_embs.unsqueeze(1)                 # [nfe, M, H]
            blk_params = [blk.adaln(c_all).chunk(3, dim=-1) for blk in self.blocks]
            f_shift, f_scale = self.final_adaln(c_all).chunk(2, dim=-1)
            dts = (ts[1:] - ts[:-1]).to(dtype=dtype)

            for i in range(nfe):
                x_in = torch.cat([x, x], dim=0) if use_cfg else x
                h = self.x_proj(x_in)
                for b_idx, blk in enumerate(self.blocks):
                    sh, sc, gt = blk_params[b_idx]
                    h = h + gt[i] * blk.ffn(blk.norm(h) * (1.0 + sc[i]) + sh[i])
                v_all = self.out_proj(self.final_norm(h) * (1.0 + f_scale[i]) + f_shift[i])
                v = (v_all[bsz:] + cfg_scale * (v_all[:bsz] - v_all[bsz:])) if use_cfg else v_all
                x = x + dts[i] * v
            return x

        def _vel(x_cur: torch.Tensor, t_val: torch.Tensor) -> torch.Tensor:
            if use_cfg:
                v_all = self.forward_from_projected(torch.cat([x_cur, x_cur], dim=0), t_val.expand(2 * bsz), c_both)
                return v_all[bsz:] + cfg_scale * (v_all[:bsz] - v_all[bsz:])
            return self.forward_from_projected(x_cur, t_val.expand(bsz), c_one)

        for i in range(nfe):
            t0 = ts[i]
            dt = (ts[i + 1] - ts[i]).to(dtype=dtype)
            v0 = _vel(x, t0)
            if solver == "midpoint":
                v_mid = _vel(x + (0.5 * dt) * v0, t0 + 0.5 * (ts[i + 1] - ts[i]))
                x = x + dt * v_mid
            else:
                x = x + dt * v0
        return x


class ContinuousSpeechLM(nn.Module):
    """Qwen2-0.5B + Per-Frame AdaLN MLP Flow Head for 12.5 Hz Mimi-32d-VAE TTS."""

    def __init__(self, qwen: Qwen2Model, cfg: ContinuousLMConfig):
        super().__init__()
        self.cfg = cfg
        self.decoder = qwen
        hidden = qwen.config.hidden_size

        # Exact CosyVoice 2 control embeddings [SOS, TASK]
        self.control = nn.Embedding(2, hidden)

        # Per-channel latent normalization stats (set from train stats.pt, saved in ckpt)
        self.register_buffer("z_mean", torch.zeros(cfg.latent_dim))
        self.register_buffer("z_std", torch.ones(cfg.latent_dim))

        # Continuous latent frame input projection -> matched to Qwen speech_rms
        self.frame_in = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.frame_hidden),
            nn.SiLU(),
            nn.Linear(cfg.frame_hidden, hidden),
        )
        self.speech_norm = RMSNorm(hidden)

        # CAM++ speaker prefix conditioning
        if cfg.speaker_emb_dim > 0:
            self.speaker_prefix_mlp = nn.Sequential(
                nn.Linear(cfg.speaker_emb_dim, min(512, hidden)),
                nn.SiLU(),
                nn.Linear(min(512, hidden), hidden),
            )
        else:
            self.speaker_prefix_mlp = None

        self.stop_head = nn.Linear(hidden, 1)

        # Null target text token for CFG
        self.null_text_embed = nn.Parameter(torch.randn(1, hidden) * 0.02)

        # Per-frame AdaLN ResMLP Flow Head (0-LocalTransformer!)
        self.flow_head = AdaLNFlowMLPHead(
            cond_dim=hidden,
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.flow_hidden,
            ffn_dim=cfg.flow_ffn,
            num_layers=cfg.flow_layers,
        )

    def set_latent_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.z_mean.copy_(mean.float())
        self.z_std.copy_(std.float().clamp_min(1e-3))

    def norm_z(self, z: torch.Tensor) -> torch.Tensor:
        return (z.float() - self.z_mean) / self.z_std

    def denorm_z(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm.float() * self.z_std + self.z_mean

    def embed_latents(self, z_norm: torch.Tensor) -> torch.Tensor:
        return self.speech_norm(self.frame_in(z_norm.to(dtype=self.frame_in[0].weight.dtype)))

    def _prepare_spk(self, speaker_emb: torch.Tensor | None, bsz: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if self.cfg.speaker_emb_dim <= 0:
            return None
        if speaker_emb is None:
            return torch.zeros((bsz, self.cfg.speaker_emb_dim), device=device, dtype=dtype)
        spk = speaker_emb.to(device=device, dtype=torch.float32)
        if spk.ndim == 1:
            spk = spk.unsqueeze(0)
        if spk.shape[0] == 1 and bsz > 1:
            spk = spk.expand(bsz, -1)
        spk = F.normalize(spk, dim=-1)
        if self.training:
            if self.cfg.speaker_noise_std > 0:
                spk = spk + self.cfg.speaker_noise_std * torch.randn_like(spk)
            if self.cfg.speaker_dropout > 0:
                drop = torch.rand(spk.shape[0], device=device) < self.cfg.speaker_dropout
                if drop.any():
                    spk = torch.where(drop[:, None], torch.zeros_like(spk), spk)
        return spk.to(dtype=dtype)

    def make_prefix(
        self,
        text_ids: torch.Tensor,
        prompt_z_norm: torch.Tensor,
        *,
        speaker_emb: torch.Tensor | None = None,
        target_text_length: int | None = None,
        drop_target_text: bool = False,
    ) -> torch.Tensor:
        text = self.decoder.get_input_embeddings()(text_ids)
        if drop_target_text:
            if target_text_length is None:
                raise ValueError("target_text_length is required when dropping target text.")
            prompt_part = text[:len(text) - target_text_length] if target_text_length < len(text) else text[:0]
            null_tok = self.null_text_embed.to(device=text.device, dtype=text.dtype)
            text = torch.cat((prompt_part, null_tok), dim=0)
        control = self.control.weight
        parts = [control[:1]]
        if self.speaker_prefix_mlp is not None:
            spk_in = (
                control.new_zeros((1, self.cfg.speaker_emb_dim))
                if speaker_emb is None
                else speaker_emb.view(1, -1).to(device=control.device, dtype=control.dtype)
            )
            parts.append(self.speaker_prefix_mlp(spk_in))
        parts.extend([text, control[1:], self.embed_latents(prompt_z_norm)])
        return torch.cat(parts, dim=0)

    def frame_conditions(
        self,
        text_ids: tuple[torch.Tensor, ...],
        prompt_z: torch.Tensor,
        prompt_lengths: torch.Tensor,
        target_z: torch.Tensor,
        target_lengths: torch.Tensor,
        target_text_lengths: torch.Tensor,
        *,
        speaker_emb: torch.Tensor | None = None,
        drop_text_flags: list[bool] | None = None,
        apply_hist_noise: bool = True,
    ) -> dict:
        device = prompt_z.device
        bsz = len(text_ids)
        spk_batch = self._prepare_spk(speaker_emb, bsz, device, self.control.weight.dtype)

        sequences, prefix_lengths, targets_norm = [], [], []
        for i in range(bsz):
            p_len = int(prompt_lengths[i])
            t_len = int(target_lengths[i])
            t_cnt = int(target_text_lengths[i])
            drop_t = bool(drop_text_flags[i]) if drop_text_flags is not None else False
            spk_i = spk_batch[i] if spk_batch is not None else None

            p_norm = self.norm_z(prompt_z[i, :p_len])
            t_norm = self.norm_z(target_z[i, :t_len])

            prefix = self.make_prefix(
                text_ids[i], p_norm, speaker_emb=spk_i, target_text_length=t_cnt, drop_target_text=drop_t,
            )

            # Exposure-bias history noise augmentation on Qwen input ONLY (never on target label!)
            if self.training and apply_hist_noise and self.cfg.hist_noise_max > 0:
                if torch.rand((), device=device).item() < self.cfg.hist_noise_prob:
                    sigma = torch.rand((), device=device).item() * self.cfg.hist_noise_max
                    t_in = t_norm + sigma * torch.randn_like(t_norm)
                else:
                    t_in = t_norm
            else:
                t_in = t_norm

            prefix_lengths.append(len(prefix))
            sequences.append(torch.cat((prefix, self.embed_latents(t_in)), dim=0))
            targets_norm.append(t_norm)

        inputs = pad_sequence(sequences, batch_first=True)
        lengths = torch.tensor([len(s) for s in sequences], device=device)
        mask = torch.arange(inputs.shape[1], device=device)[None, :] < lengths[:, None]

        hidden = self.decoder(inputs_embeds=inputs, attention_mask=mask, use_cache=False).last_hidden_state

        frames, continue_states, stop_states = [], [], []
        for i, (plen, t_norm) in enumerate(zip(prefix_lengths, targets_norm)):
            t_len = len(t_norm)
            states = hidden[i, plen - 1:plen + t_len]  # [t_len + 1, D]
            frames.append(states[:-1])
            continue_states.append(states[:-1])
            stop_states.append(states[-1])

        return {
            "condition": torch.cat(frames, dim=0),
            "continue_states": torch.cat(continue_states, dim=0),
            "stop_states": torch.stack(stop_states, dim=0),
            "targets_norm": torch.cat(targets_norm, dim=0),
            "target_frames": sum(len(t) for t in targets_norm),
        }

    def forward(
        self,
        text_ids: tuple[torch.Tensor, ...],
        prompt_z: torch.Tensor,
        prompt_lengths: torch.Tensor,
        target_z: torch.Tensor,
        target_lengths: torch.Tensor,
        target_text_lengths: torch.Tensor,
        *,
        speaker_emb: torch.Tensor | None = None,
        apply_hist_noise: bool = True,
    ) -> dict:
        bsz = len(text_ids)
        drop_text_flags = None
        if self.training and self.cfg.cfg_text_drop_prob > 0:
            drop_text_flags = (torch.rand(bsz) < self.cfg.cfg_text_drop_prob).tolist()

        ex = self.frame_conditions(
            text_ids, prompt_z, prompt_lengths, target_z, target_lengths, target_text_lengths,
            speaker_emb=speaker_emb, drop_text_flags=drop_text_flags,
            apply_hist_noise=apply_hist_noise,
        )
        cond = ex["condition"]          # [N, 896]
        x_1 = ex["targets_norm"]        # [N, 32] fp32
        n_frames = x_1.shape[0]

        # Multi-sample OT-CFM velocity loss (M parallel time samples per frame)
        m_rep = self.cfg.flow_mult if self.training else 1
        c_proj = self.flow_head.project_cond(cond)  # [N, H]
        if m_rep > 1:
            c_rep = c_proj.repeat_interleave(m_rep, dim=0)
            x_1_rep = x_1.repeat_interleave(m_rep, dim=0)
            # Stratified time sampling across the M parallel copies for lower variance
            strata = torch.arange(m_rep, device=x_1.device, dtype=torch.float32).unsqueeze(0)
            t = ((strata + torch.rand((n_frames, m_rep), device=x_1.device, dtype=torch.float32)) / float(m_rep)).reshape(-1)
        else:
            c_rep = c_proj
            x_1_rep = x_1
            t = torch.rand(x_1_rep.shape[0], device=x_1.device, dtype=torch.float32)

        x_0 = torch.randn_like(x_1_rep)
        sig = self.cfg.sigma_min
        x_t = (1.0 - (1.0 - sig) * t[:, None]) * x_0 + t[:, None] * x_1_rep
        u_t = x_1_rep - (1.0 - sig) * x_0

        v_pred = self.flow_head.forward_from_projected(x_t.to(dtype=c_rep.dtype), t, c_rep)
        flow_mse = (v_pred.float() - u_t.float()).pow(2).mean()
        flow_l1 = (v_pred.float() - u_t.float()).abs().mean().detach()

        # Stop BCE loss
        cont_logits = self.stop_head(ex["continue_states"]).squeeze(-1).float()
        stop_logits = self.stop_head(ex["stop_states"]).squeeze(-1).float()
        stop_bce = 0.5 * (F.softplus(cont_logits).mean() + F.softplus(-stop_logits).mean())

        total_loss = flow_mse + self.cfg.stop_loss_weight * stop_bce

        return {
            "loss": total_loss,
            "flow_mse": flow_mse.detach(),
            "flow_l1": flow_l1,
            "stop_bce": stop_bce.detach(),
            "continue_stop_prob": cont_logits.detach().sigmoid().mean(),
            "final_stop_prob": stop_logits.detach().sigmoid().mean(),
            "target_frames": n_frames,
        }

    @torch.inference_mode()
    def generate_latents(
        self,
        text_ids: torch.Tensor,
        prompt_z: torch.Tensor,
        *,
        target_text_length: int,
        speaker_emb: torch.Tensor | None = None,
        min_frames: int = 1,
        max_frames: int = 200,
        stop_threshold: float = 0.5,
        cfg_scale: float = 1.5,
        nfe: int = 8,
        noise_scale: float = 1.0,
        sway_coef: float = -0.5,
        solver: str = "euler",
        batch_cfg: bool = True,
        sync_timers: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, str, dict[str, float]]:
        """Autoregressively generate un-normalized 12.5 Hz 32d MimiVAE latents [T, 32]."""
        import time

        device = prompt_z.device
        dtype = self.control.weight.dtype
        spk = self._prepare_spk(speaker_emb, 1, device, dtype)
        spk_single = spk[0] if spk is not None else None
        prompt_norm = self.norm_z(prompt_z)

        prefix = self.make_prefix(
            text_ids, prompt_norm, speaker_emb=spk_single, target_text_length=target_text_length, drop_target_text=False,
        )
        use_cfg = cfg_scale != 1.0
        t_ar = 0.0
        t_flow = 0.0

        t0 = time.perf_counter()
        result = self.decoder(inputs_embeds=prefix.unsqueeze(0), use_cache=True)

        uncond_result = None
        qwen_merged = None
        qwen_attn_mask = None
        qwen_all_pos = None
        cur_hidden = None
        len_cond = len(prefix)
        len_uncond = 0

        if use_cfg:
            uncond_prefix = self.make_prefix(
                text_ids, prompt_norm, speaker_emb=spk_single, target_text_length=target_text_length, drop_target_text=True,
            )
            len_uncond = len(uncond_prefix)
            uncond_result = self.decoder(inputs_embeds=uncond_prefix.unsqueeze(0), use_cache=True)

            if batch_cfg and len_cond >= len_uncond:
                delta = len_cond - len_uncond
                merged_kv = DynamicCache()
                for layer_idx in range(len(result.past_key_values.key_cache)):
                    ck = result.past_key_values.key_cache[layer_idx]
                    cv = result.past_key_values.value_cache[layer_idx]
                    uk = uncond_result.past_key_values.key_cache[layer_idx]
                    uv = uncond_result.past_key_values.value_cache[layer_idx]
                    if delta > 0:
                        uk = F.pad(uk, (0, 0, delta, 0))
                        uv = F.pad(uv, (0, 0, delta, 0))
                    merged_kv.key_cache.append(torch.cat((ck, uk), dim=0))
                    merged_kv.value_cache.append(torch.cat((cv, uv), dim=0))
                merged_kv._seen_tokens = len_cond
                qwen_merged = merged_kv
                qwen_attn_mask = torch.ones((2, len_cond + max_frames + 1), device=device, dtype=torch.long)
                if delta > 0:
                    qwen_attn_mask[1, :delta] = 0
                qwen_all_pos = torch.arange(len_cond + max_frames + 1, device=device, dtype=torch.long)
                cur_hidden = torch.cat((result.last_hidden_state[:, -1], uncond_result.last_hidden_state[:, -1]), dim=0)
        t_ar += time.perf_counter() - t0

        frames_norm = []
        reason = "frame_cap"
        for step_idx in range(max_frames):
            t_s0 = time.perf_counter()
            if qwen_merged is not None:
                condition = cur_hidden[0:1]
                uncond_condition = cur_hidden[1:2]
            else:
                condition = result.last_hidden_state[:, -1]
                uncond_condition = uncond_result.last_hidden_state[:, -1] if use_cfg else None

            if step_idx >= min_frames:
                stop_prob = self.stop_head(condition).float().sigmoid().item()
                if stop_prob >= stop_threshold:
                    reason = "model_stop"
                    if sync_timers and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_ar += time.perf_counter() - t_s0
                    break
            if sync_timers and device.type == "cuda":
                torch.cuda.synchronize(device)
            t_ar += time.perf_counter() - t_s0

            t_f0 = time.perf_counter()
            z_next = self.flow_head.sample(
                condition,
                uncond_condition,
                cfg_scale=cfg_scale,
                nfe=nfe,
                noise_scale=noise_scale,
                sway_coef=sway_coef,
                solver=solver,
                generator=generator,
            )  # [1, 32]
            if sync_timers and device.type == "cuda":
                torch.cuda.synchronize(device)
            t_flow += time.perf_counter() - t_f0
            frames_norm.append(z_next)

            if step_idx + 1 < max_frames:
                t_a0 = time.perf_counter()
                step_emb = self.embed_latents(z_next).unsqueeze(1)  # [1, 1, 896]
                if qwen_merged is not None:
                    step_pos = len_cond + step_idx
                    cache_pos = qwen_all_pos[step_pos:step_pos + 1]
                    pos_ids = torch.stack((qwen_all_pos[step_pos], qwen_all_pos[len_uncond + step_idx])).unsqueeze(1)
                    out = self.decoder(
                        inputs_embeds=step_emb.expand(2, -1, -1),
                        attention_mask=qwen_attn_mask[:, :step_pos + 1],
                        position_ids=pos_ids,
                        past_key_values=qwen_merged,
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                    cur_hidden = out.last_hidden_state[:, -1]
                else:
                    result = self.decoder(inputs_embeds=step_emb, past_key_values=result.past_key_values, use_cache=True)
                    if use_cfg:
                        uncond_result = self.decoder(
                            inputs_embeds=step_emb, past_key_values=uncond_result.past_key_values, use_cache=True,
                        )
                if sync_timers and device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_ar += time.perf_counter() - t_a0

        if not frames_norm:
            out_z = prompt_z.new_zeros((0, self.cfg.latent_dim))
        else:
            out_z = self.denorm_z(torch.cat(frames_norm, dim=0))
        return out_z, reason, {"ar": t_ar, "flow": t_flow}

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def load_pretrained_continuous_lm(cfg: ContinuousLMConfig) -> tuple[ContinuousSpeechLM, object]:
    """Initialize ContinuousSpeechLM with CosyVoice 2's pretrained Qwen2-0.5B + SOS/TASK + speech_rms."""
    model_dir = Path(cfg.model_dir).resolve()
    token_dir = model_dir / "CosyVoice-BlankEN"
    qwen_cfg = Qwen2Config.from_pretrained(token_dir, local_files_only=True)
    qwen_cfg._attn_implementation = cfg.attn_implementation
    qwen = Qwen2Model(qwen_cfg)

    model = ContinuousSpeechLM(qwen, cfg)
    state = torch.load(model_dir / "llm.pt", map_location="cpu", mmap=True, weights_only=True)
    prefix = "llm.model.model."
    qwen_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    qwen.load_state_dict(qwen_state, strict=True)
    model.control.load_state_dict({"weight": state["llm_embedding.weight"]}, strict=True)
    speech_rms = state["speech_embedding.weight"].float().square().mean(dim=-1).sqrt().median().item()
    with torch.no_grad():
        model.speech_norm.weight.fill_(speech_rms)

    from mot_speech.tokenizer.tokenizer import get_qwen_tokenizer
    tokenizer = get_qwen_tokenizer(str(token_dir), skip_special_tokens=True)
    return model, tokenizer
