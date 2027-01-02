"""Prompt-Cross-Attention AdaLN FlowHead for 128d Continuous MoT-TTS.

Directly conditions flow-matching velocity prediction on reference speaker prompt_z
frames [B, L_p, D] via:
  1) h_t-queried prompt cross-attention inside project_cond() (1x per frame)
  2) x_t-queried prompt cross-attention in the middle flow block (precomputed K/V)
Both residual output projections are zero-initialized so step-0 is bit-identical
to a pretrained AdaLNFlowMLPHead checkpoint.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mot_speech.llm.continuous_lm import AdaLNFlowMLPHead


class PromptCrossAttn(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 8):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.o_proj.weight)
        nn.init.zeros_(self.o_proj.bias)

    def forward(
        self,
        q_in: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        q_in: [N, H]
        k_p, v_p: [N, L_p, H] or [1, L_p, H] broadcastable to N
        attn_mask: optional bool [N, L_p] (True = valid)
        """
        n_q = q_in.shape[0]
        l_p = k_p.shape[1]
        q = self.q_proj(self.q_norm(q_in)).view(n_q, self.num_heads, self.head_dim).unsqueeze(2)  # [N, nh, 1, hd]
        k = k_p.expand(n_q, l_p, -1).view(n_q, l_p, self.num_heads, self.head_dim).transpose(1, 2)  # [N, nh, Lp, hd]
        v = v_p.expand(n_q, l_p, -1).view(n_q, l_p, self.num_heads, self.head_dim).transpose(1, 2)

        sdpa_mask = None
        if attn_mask is not None:
            sdpa_mask = attn_mask.expand(n_q, l_p)[:, None, None, :]  # [N, 1, 1, Lp]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)  # [N, nh, 1, hd]
        out = out.squeeze(2).reshape(n_q, -1)
        return self.o_proj(out)


class TLASpeakerAlignHead(nn.Module):
    """Timestep-weighted Layer-wise Alignment (TLA-SA) head; training-only (zero inference cost)."""

    def __init__(self, hidden_dim: int, num_layers: int, target_dim: int):
        super().__init__()
        self.layer_gate = nn.Linear(hidden_dim, num_layers)
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, target_dim),
        )

    def forward(
        self,
        block_hiddens: list[torch.Tensor],
        t_emb: torch.Tensor,
        frame_batch_idx: torch.Tensor,
        bsz: int,
        speaker_target: torch.Tensor,
    ) -> torch.Tensor:
        # block_hiddens: L x [N, H], t_emb: [N, H], frame_batch_idx: [N]
        weights = F.softmax(self.layer_gate(t_emb.float()), dim=-1)  # [N, L]
        stacked = torch.stack([h.float() for h in block_hiddens], dim=1)  # [N, L, H]
        h_mix = (stacked * weights.unsqueeze(-1)).sum(dim=1)  # [N, H]

        u_pool = torch.zeros((bsz, h_mix.shape[-1]), device=h_mix.device, dtype=torch.float32)
        u_pool.index_add_(0, frame_batch_idx, h_mix)
        counts = torch.bincount(frame_batch_idx, minlength=bsz).clamp_min(1).to(dtype=torch.float32).unsqueeze(-1)
        u_pool = u_pool / counts

        pred = F.normalize(self.proj(u_pool), dim=-1)
        tgt = F.normalize(speaker_target.float(), dim=-1)
        valid = speaker_target.float().norm(dim=-1) > 1e-6
        if not valid.any():
            return pred.sum() * 0.0
        cos = (pred[valid] * tgt[valid]).sum(dim=-1)
        return (1.0 - cos).mean()


class PromptCrossAttnFlowHead(AdaLNFlowMLPHead):
    def __init__(
        self,
        cond_dim: int,
        latent_dim: int,
        hidden_dim: int = 512,
        ffn_dim: int = 1024,
        num_layers: int = 3,
        num_heads: int = 8,
        tla_target_dim: int = 0,
    ):
        super().__init__(cond_dim, latent_dim, hidden_dim, ffn_dim, num_layers)
        self.prompt_enc = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.prompt_kv = nn.Linear(hidden_dim, 2 * hidden_dim, bias=False)
        self.cond_xattn = PromptCrossAttn(hidden_dim, num_heads=num_heads)
        self.x_xattn = PromptCrossAttn(hidden_dim, num_heads=num_heads)
        self.xattn_block_idx = max(0, num_layers // 2)
        self.tla_sa = TLASpeakerAlignHead(hidden_dim, num_layers, tla_target_dim) if tla_target_dim > 0 else None

    def encode_prompt_kv(
        self,
        prompt_z_norm: torch.Tensor,
        prompt_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Precompute K_p, V_p [B, L_p, H] once per utterance/batch."""
        hp = self.prompt_enc(prompt_z_norm)
        k_p, v_p = self.prompt_kv(hp).chunk(2, dim=-1)
        return k_p, v_p, prompt_mask

    def project_cond_with_prompt(
        self,
        cond: torch.Tensor,
        prompt_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        c = self.cond_proj(cond)
        if prompt_kv is not None:
            k_p, v_p, p_mask = prompt_kv
            c = c + self.cond_xattn(c, k_p, v_p, attn_mask=p_mask)
        return c

    def forward_from_projected_with_prompt(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        c_cond: torch.Tensor,
        prompt_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        return_tla_feats: bool = False,
    ):
        t_emb = self.time_mlp(self.time_embed(t).to(dtype=x_t.dtype))
        c = c_cond + t_emb
        h = self.x_proj(x_t)
        block_hiddens = []
        for idx, blk in enumerate(self.blocks):
            h = blk(h, c)
            if idx == self.xattn_block_idx and prompt_kv is not None:
                k_p, v_p, p_mask = prompt_kv
                h = h + self.x_xattn(h, k_p, v_p, attn_mask=p_mask)
            if return_tla_feats:
                block_hiddens.append(h)
        shift, scale = self.final_adaln(c).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        v_out = self.out_proj(h)
        if return_tla_feats:
            return v_out, block_hiddens, t_emb
        return v_out

    @torch.inference_mode()
    def sample_with_prompt(
        self,
        cond: torch.Tensor,
        uncond: torch.Tensor | None = None,
        prompt_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        *,
        cfg_scale: float = 1.5,
        nfe: int = 4,
        noise_scale: float = 1.0,
        sway_coef: float = -0.5,
        solver: str = "euler",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if prompt_kv is None:
            return self.sample(
                cond, uncond, cfg_scale=cfg_scale, nfe=nfe,
                noise_scale=noise_scale, sway_coef=sway_coef, solver=solver, generator=generator,
            )
        device = cond.device
        dtype = cond.dtype
        bsz = cond.shape[0]
        use_cfg = uncond is not None and cfg_scale != 1.0

        k_p, v_p, p_mask = prompt_kv
        if use_cfg and k_p.shape[0] > 1:
            if k_p.shape[0] != bsz:
                raise ValueError(f"prompt_kv batch {k_p.shape[0]} must be 1 or match cond batch {bsz}")
            pkv_eff = (
                torch.cat([k_p, k_p], dim=0),
                torch.cat([v_p, v_p], dim=0),
                torch.cat([p_mask, p_mask], dim=0) if p_mask is not None else None,
            )
        else:
            pkv_eff = prompt_kv

        if use_cfg:
            c_both = self.project_cond_with_prompt(torch.cat([cond, uncond], dim=0), pkv_eff)
        else:
            c_one = self.project_cond_with_prompt(cond, pkv_eff)

        x = torch.randn((bsz, self.latent_dim), device=device, dtype=dtype, generator=generator) * float(noise_scale)
        ts = self._time_schedule(nfe, sway_coef, device)

        if solver == "euler":
            t_embs = self.time_mlp(self.time_embed(ts[:-1]).to(dtype=dtype))
            c_base = c_both if use_cfg else c_one
            c_all = c_base.unsqueeze(0) + t_embs.unsqueeze(1)
            blk_params = [blk.adaln(c_all).chunk(3, dim=-1) for blk in self.blocks]
            f_shift, f_scale = self.final_adaln(c_all).chunk(2, dim=-1)
            dts = (ts[1:] - ts[:-1]).to(dtype=dtype)
            k_eff, v_eff, m_eff = pkv_eff

            for i in range(nfe):
                x_in = torch.cat([x, x], dim=0) if use_cfg else x
                h = self.x_proj(x_in)
                for b_idx, blk in enumerate(self.blocks):
                    sh, sc, gt = blk_params[b_idx]
                    h = h + gt[i] * blk.ffn(blk.norm(h) * (1.0 + sc[i]) + sh[i])
                    if b_idx == self.xattn_block_idx:
                        h = h + self.x_xattn(h, k_eff, v_eff, attn_mask=m_eff)
                v_all = self.out_proj(self.final_norm(h) * (1.0 + f_scale[i]) + f_shift[i])
                v = (v_all[bsz:] + cfg_scale * (v_all[:bsz] - v_all[bsz:])) if use_cfg else v_all
                x = x + dts[i] * v
            return x

        def _vel(x_cur: torch.Tensor, t_val: torch.Tensor) -> torch.Tensor:
            if use_cfg:
                v_all = self.forward_from_projected_with_prompt(
                    torch.cat([x_cur, x_cur], dim=0), t_val.expand(2 * bsz), c_both, pkv_eff
                )
                return v_all[bsz:] + cfg_scale * (v_all[:bsz] - v_all[bsz:])
            return self.forward_from_projected_with_prompt(x_cur, t_val.expand(bsz), c_one, pkv_eff)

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
