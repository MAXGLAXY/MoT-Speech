"""Phase 1: Prompt-Conditioned Chunk-Causal Flow Matching Upsampler (32d -> 512d orig_rvq32).

Architecture combines:
  - SimpleGVR-style causal condition encoder (z32 -> 512d structural conditioning)
  - In-context clean prompt_512 prefix + noisy target_512 concat
  - CosyVoice 2 / StreamFlow 4-mode Chunk-Causal Attention Mask with RoPE
  - 6L AdaLN-Zero DiT conditioned on timestep t + CAM++ 192d (with CFG dropout)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from mot_speech.codec.mimi_vae_v2 import CausalConvTransformerBlock


@dataclass
class MimiCFMConfig:
    latent_dim: int = 32
    mimi_dim: int = 512
    spk_dim: int = 192
    cond_layers: int = 2
    cond_heads: int = 8
    cond_ffn: int = 1536
    dit_dim: int = 512
    dit_layers: int = 6
    dit_heads: int = 8
    dit_ffn: int = 1536
    dropout: float = 0.0


def build_chunk_causal_mask(
    prefix_len: int,
    target_len: int,
    chunk_size: int | None,
    device: torch.device,
) -> torch.Tensor:
    """Boolean attention mask [L, L] where True = ALLOWED to attend.
    - Prefix [0:prefix_len]: bidirectional within prefix, NEVER sees target.
    - Target [prefix_len:L]: always sees all prefix; within target, sees up to end of its chunk
      (chunk_size=None means full bidirectional within target; chunk_size=1 means strictly causal).
    """
    L = prefix_len + target_len
    mask = torch.zeros((L, L), dtype=torch.bool, device=device)
    if prefix_len > 0:
        mask[:prefix_len, :prefix_len] = True
    if target_len > 0:
        if prefix_len > 0:
            mask[prefix_len:, :prefix_len] = True
        if chunk_size is None or chunk_size >= target_len:
            mask[prefix_len:, prefix_len:] = True
        else:
            idx = torch.arange(target_len, device=device)
            c_id = idx // chunk_size
            t_mask = c_id.unsqueeze(1) >= c_id.unsqueeze(0)
            mask[prefix_len:, prefix_len:] = t_mask
    return mask


def _rotary_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, L, D]
    d = q.shape[-1]
    pos = torch.arange(seq_len, device=q.device, dtype=torch.float32)
    inv = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=q.device, dtype=torch.float32) / d))
    ang = torch.outer(pos, inv)
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1).to(q.dtype)[None, None, :, :]
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1).to(q.dtype)[None, None, :, :]
    return q * cos + _rotary_half(q) * sin, k * cos + _rotary_half(k) * sin


class SinusoidalTimestepEmbed(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, d_ffn: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(dim, d_ffn),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, dim),
        )
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.adaln[-1].weight)
        nn.init.zeros_(self.adaln[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], cond: [B, D], attn_mask: [L, L] or [B, 1, L, L]
        s1, sc1, g1, s2, sc2, g2 = self.adaln(cond).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + sc1) + s1
        B, L, D = h.shape
        q, k, v = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, k, L)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + g1 * self.proj(attn_out)

        h2 = self.norm2(x) * (1.0 + sc2) + s2
        x = x + g2 * self.ffn(h2)
        return x


class PromptChunkCFM512(nn.Module):
    def __init__(self, cfg: MimiCFMConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("mean_512", torch.zeros(cfg.mimi_dim))
        self.register_buffer("std_512", torch.ones(cfg.mimi_dim))

        # SimpleGVR-style causal condition net: 32d -> 512d
        self.cond_in = nn.Linear(cfg.latent_dim, cfg.dit_dim)
        self.cond_blocks = nn.ModuleList([
            CausalConvTransformerBlock(cfg.dit_dim, cfg.cond_heads, cfg.cond_ffn, conv_kernel=5, dropout=cfg.dropout)
            for _ in range(cfg.cond_layers)
        ])
        self.cond_norm = nn.LayerNorm(cfg.dit_dim, eps=1e-6)

        # Combine [x_state (512), cond (512)] -> dit_dim (512)
        self.in_proj = nn.Linear(cfg.mimi_dim + cfg.dit_dim, cfg.dit_dim)
        self.seg_emb = nn.Embedding(2, cfg.dit_dim)  # 0=prefix, 1=target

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
        self.out_proj = nn.Linear(cfg.dit_dim, cfg.mimi_dim)

    def set_stats_512(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean_512.copy_(mean.view(-1).to(self.mean_512.device, dtype=self.mean_512.dtype))
        self.std_512.copy_(std.view(-1).clamp_min(1e-4).to(self.std_512.device, dtype=self.std_512.dtype))

    def norm_512(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean_512) / self.std_512

    def denorm_512(self, x_norm: torch.Tensor) -> torch.Tensor:
        return x_norm * self.std_512 + self.mean_512

    def encode_cond(self, z32: torch.Tensor) -> torch.Tensor:
        h = self.cond_in(z32)
        for blk in self.cond_blocks:
            h = blk(h)
        return self.cond_norm(h)

    def forward_velocity(
        self,
        x_t_norm: torch.Tensor,       # [B, L_t, 512]
        t: torch.Tensor,              # [B]
        gen_z32: torch.Tensor,        # [B, L_t, 32]
        prompt_512_norm: torch.Tensor | None = None,  # [B, L_p, 512]
        prompt_z32: torch.Tensor | None = None,       # [B, L_p, 32]
        spk_emb: torch.Tensor | None = None,          # [B, 192]
        chunk_size: int | None = 8,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L_t, _ = x_t_norm.shape
        device = x_t_norm.device

        if prompt_512_norm is not None and prompt_z32 is not None and prompt_512_norm.shape[1] > 0:
            L_p = prompt_512_norm.shape[1]
            z_cat = torch.cat([prompt_z32, gen_z32], dim=1)
            c_cat = self.encode_cond(z_cat)
            x_cat = torch.cat([prompt_512_norm, x_t_norm], dim=1)
            h = self.in_proj(torch.cat([x_cat, c_cat], dim=-1))
            seg_ids = torch.cat([
                torch.zeros((B, L_p), dtype=torch.long, device=device),
                torch.ones((B, L_t), dtype=torch.long, device=device),
            ], dim=1)
            h = h + self.seg_emb(seg_ids)
        else:
            L_p = 0
            c_gen = self.encode_cond(gen_z32)
            h = self.in_proj(torch.cat([x_t_norm, c_gen], dim=-1))
            h = h + self.seg_emb(torch.ones((B, L_t), dtype=torch.long, device=device))

        cond = self.t_mlp(self.t_embed(t).to(dtype=h.dtype))
        if spk_emb is not None:
            cond = cond + self.spk_proj(spk_emb.to(dtype=h.dtype))

        if attn_mask is None:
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
        prompt_512_raw: torch.Tensor | None = None,
        prompt_z32: torch.Tensor | None = None,
        spk_emb: torch.Tensor | None = None,
        *,
        nfe: int = 4,
        cfg_scale: float = 1.5,
        chunk_size: int | None = 8,
        sway_coef: float = -0.5,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Rectified Flow ODE sampling -> returns denormalized 512d [B, L_t, 512]."""
        B, L_t, _ = gen_z32.shape
        device, dtype = gen_z32.device, gen_z32.dtype
        x = torch.randn((B, L_t, self.cfg.mimi_dim), device=device, dtype=dtype, generator=generator)

        u = torch.linspace(0.0, 1.0, nfe + 1, device=device, dtype=torch.float32)
        if sway_coef != 0.0:
            u = u + sway_coef * (torch.cos(math.pi * 0.5 * u) - 1.0 + u)

        p_norm = self.norm_512(prompt_512_raw) if prompt_512_raw is not None else None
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

        return self.denorm_512(x)
