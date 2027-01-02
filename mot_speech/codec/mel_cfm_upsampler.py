"""Phase 1A-Mel: Prompt-Conditioned Chunk-Causal Flow Matching (32d @ 12.5Hz -> 80-bin Mel @ 50Hz).

Designed to pair with frozen CosyVoice2 24kHz HiFTGenerator (WavLM SIM-o ceiling = 0.6171, vocoder RTF = 0.0166).
Strict causal 4x upsampling (12.5Hz -> 50Hz) + CosyVoice2/StreamFlow Chunk-Causal DiT.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from mot_speech.codec.mimi_cfm_upsampler import DiTBlock, SinusoidalTimestepEmbed, build_chunk_causal_mask
from mot_speech.codec.mimi_vae_v2 import CausalConvTransformerBlock


@dataclass
class MelCFMConfig:
    latent_dim: int = 32
    mel_dim: int = 80
    spk_dim: int = 192
    up_ratio: int = 4
    cond_dim: int = 256
    cond_layers: int = 2
    cond_heads: int = 4
    cond_ffn: int = 768
    dit_dim: int = 384
    dit_layers: int = 6
    dit_heads: int = 6
    dit_ffn: int = 1024
    dropout: float = 0.0


class Causal4xUpsampler(nn.Module):
    """Strictly causal 4x upsampler: [B, T_z, 32] -> [B, 4*T_z, cond_dim]."""
    def __init__(self, cfg: MelCFMConfig):
        super().__init__()
        self.in_proj = nn.Linear(cfg.latent_dim, cfg.cond_dim)
        # Causal Conv1d at 12.5 Hz (k=3, left pad=2)
        self.conv_pre = nn.Conv1d(cfg.cond_dim, cfg.cond_dim, kernel_size=3)
        # Exact 4x upsample via repeat-interleave + causal Conv1d refinement at 50 Hz (zero future leak!)
        self.up_ratio = cfg.up_ratio
        self.conv_post = nn.Conv1d(cfg.cond_dim, cfg.cond_dim, kernel_size=5)
        self.blocks = nn.ModuleList([
            CausalConvTransformerBlock(cfg.cond_dim, cfg.cond_heads, cfg.cond_ffn, conv_kernel=5, dropout=cfg.dropout)
            for _ in range(cfg.cond_layers)
        ])
        self.norm = nn.LayerNorm(cfg.cond_dim, eps=1e-6)

    def forward(self, z32: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z32).transpose(1, 2)  # [B, C, T_z]
        h = F.silu(self.conv_pre(F.pad(h, (2, 0))))
        h = h.repeat_interleave(self.up_ratio, dim=-1)  # [B, C, 4*T_z]
        h = F.silu(self.conv_post(F.pad(h, (4, 0)))).transpose(1, 2)  # [B, 4*T_z, C]
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


class PromptChunkCFMMel(nn.Module):
    def __init__(self, cfg: MelCFMConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("mean_mel", torch.zeros(cfg.mel_dim))
        self.register_buffer("std_mel", torch.ones(cfg.mel_dim))

        self.cond_net = Causal4xUpsampler(cfg)
        self.in_proj = nn.Linear(cfg.mel_dim + cfg.cond_dim, cfg.dit_dim)
        self.seg_emb = nn.Embedding(2, cfg.dit_dim)

        self.t_embed = SinusoidalTimestepEmbed(256)
        self.t_mlp = nn.Sequential(nn.Linear(256, cfg.dit_dim), nn.SiLU(), nn.Linear(cfg.dit_dim, cfg.dit_dim))
        self.spk_proj = nn.Sequential(nn.Linear(cfg.spk_dim, cfg.dit_dim), nn.SiLU(), nn.Linear(cfg.dit_dim, cfg.dit_dim))

        self.blocks = nn.ModuleList([
            DiTBlock(cfg.dit_dim, cfg.dit_heads, cfg.dit_ffn, dropout=cfg.dropout)
            for _ in range(cfg.dit_layers)
        ])
        self.final_norm = nn.LayerNorm(cfg.dit_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(cfg.dit_dim, cfg.dit_dim * 2))
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)
        self.out_proj = nn.Linear(cfg.dit_dim, cfg.mel_dim)

    def set_stats_mel(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean_mel.copy_(mean.view(-1).to(self.mean_mel.device, dtype=self.mean_mel.dtype))
        self.std_mel.copy_(std.view(-1).clamp_min(1e-4).to(self.std_mel.device, dtype=self.std_mel.dtype))

    def norm_mel(self, mel: torch.Tensor) -> torch.Tensor:
        return (mel - self.mean_mel) / self.std_mel

    def denorm_mel(self, mel_norm: torch.Tensor) -> torch.Tensor:
        return mel_norm * self.std_mel + self.mean_mel

    def forward_velocity(
        self,
        x_t_norm: torch.Tensor,                      # [B, L_t_mel, 80]
        t: torch.Tensor,                             # [B]
        gen_z32: torch.Tensor,                       # [B, L_t_z, 32]
        prompt_mel_norm: torch.Tensor | None = None, # [B, L_p_mel, 80]
        prompt_z32: torch.Tensor | None = None,      # [B, L_p_z, 32]
        spk_emb: torch.Tensor | None = None,         # [B, 192]
        chunk_size: int | None = 32,                 # 32 mel frames = 8 latent frames = 0.64s
    ) -> torch.Tensor:
        B, L_t, _ = x_t_norm.shape
        device = x_t_norm.device

        if prompt_mel_norm is not None and prompt_z32 is not None and prompt_mel_norm.shape[1] > 0:
            L_p = prompt_mel_norm.shape[1]
            z_cat = torch.cat([prompt_z32, gen_z32], dim=1)
            c_cat = self.cond_net(z_cat)
            # Align exact length in case of 1-frame rounding
            c_p = c_cat[:, :L_p, :]
            c_t = c_cat[:, prompt_z32.shape[1] * self.cfg.up_ratio : prompt_z32.shape[1] * self.cfg.up_ratio + L_t, :]
            c_all = torch.cat([c_p, c_t], dim=1)
            x_all = torch.cat([prompt_mel_norm, x_t_norm], dim=1)
            h = self.in_proj(torch.cat([x_all, c_all], dim=-1))
            seg_ids = torch.cat([
                torch.zeros((B, L_p), dtype=torch.long, device=device),
                torch.ones((B, L_t), dtype=torch.long, device=device),
            ], dim=1)
            h = h + self.seg_emb(seg_ids)
        else:
            L_p = 0
            c_t = self.cond_net(gen_z32)[:, :L_t, :]
            h = self.in_proj(torch.cat([x_t_norm, c_t], dim=-1))
            h = h + self.seg_emb(torch.ones((B, L_t), dtype=torch.long, device=device))

        cond = self.t_mlp(self.t_embed(t).to(dtype=h.dtype))
        if spk_emb is not None:
            cond = cond + self.spk_proj(spk_emb.to(dtype=h.dtype))

        attn_mask = build_chunk_causal_mask(L_p, L_t, chunk_size, device)
        for blk in self.blocks:
            h = blk(h, cond, attn_mask)

        h_t = h[:, L_p:, :]
        shift, scale = self.final_adaln(cond).unsqueeze(1).chunk(2, dim=-1)
        h_t = self.final_norm(h_t) * (1.0 + scale) + shift
        return self.out_proj(h_t)

    @torch.inference_mode()
    def sample(
        self,
        gen_z32: torch.Tensor,
        prompt_mel_raw: torch.Tensor | None = None,
        prompt_z32: torch.Tensor | None = None,
        spk_emb: torch.Tensor | None = None,
        *,
        target_mel_len: int | None = None,
        nfe: int = 6,
        cfg_scale: float = 1.5,
        chunk_size: int | None = 32,
        sway_coef: float = -0.5,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Returns denormalized log-mel [B, L_t_mel, 80]."""
        B, L_z, _ = gen_z32.shape
        L_t = target_mel_len if target_mel_len is not None else L_z * self.cfg.up_ratio
        device, dtype = gen_z32.device, gen_z32.dtype
        x = torch.randn((B, L_t, self.cfg.mel_dim), device=device, dtype=dtype, generator=generator)

        u = torch.linspace(0.0, 1.0, nfe + 1, device=device, dtype=torch.float32)
        if sway_coef != 0.0:
            u = u + sway_coef * (torch.cos(math.pi * 0.5 * u) - 1.0 + u)

        p_norm = self.norm_mel(prompt_mel_raw) if prompt_mel_raw is not None else None
        use_cfg = cfg_scale != 1.0 and (p_norm is not None or spk_emb is not None)

        for i in range(nfe):
            t_cur = u[i].expand(B)
            dt = (u[i + 1] - u[i]).to(dtype=dtype)
            v_cond = self.forward_velocity(
                x, t_cur, gen_z32, p_norm, prompt_z32, spk_emb, chunk_size=chunk_size
            )
            if use_cfg:
                v_uncond = self.forward_velocity(
                    x, t_cur, gen_z32, None, None, None, chunk_size=chunk_size
                )
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                v = v_cond
            x = x + dt * v

        return self.denorm_mel(x)
