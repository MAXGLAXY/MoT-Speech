"""12.5 Hz Mimi Split-RVQ Continuous Acoustic Latent Conditional Flow Matching (CFM).

Self-contained Stage 2 model: given Mimi CB0 semantic latent z_sem (both prompt & target),
exact prompt acoustic latent z_ac_prompt (from CB1..7), and CAM++ speaker embedding,
generates continuous target acoustic latent z_ac_target in 12.5 Hz space via OT-CFM,
then decodes (z_sem + z_ac) directly through Mimi's decoder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MimiCFMConfig:
    latent_dim: int = 512
    speaker_emb_dim: int = 192
    hidden_size: int = 512
    num_layers: int = 8
    num_heads: int = 8
    ffn_size: int = 2048
    conv_kernel: int = 5
    dropout: float = 0.0
    sigma_min: float = 1e-4
    cfg_drop_prob: float = 0.15
    prompt_ac_drop_prob: float = 0.10
    ar_cond_dim: int = 896
    ar_proj_dim: int = 256


def compute_mimi_split_latents(
    mimi_model,
    codes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode Mimi codes [B, T, 8] -> (z_sem [B, T, 512], z_ac [B, T, 512]) in float32.

    Matches mimi_model.decode(codes.transpose(1, 2)) with 0.000e+00 max error when summed.
    """
    if codes.ndim != 3 or codes.shape[-1] < 2:
        raise ValueError(f"Expected codes [B, T, K>=2], got {tuple(codes.shape)}")
    cb0 = codes[:, :, 0:1].transpose(1, 2).contiguous().long()        # [B, 1, T]
    cb_ac = codes[:, :, 1:].transpose(1, 2).contiguous().long()       # [B, K-1, T]
    q = mimi_model.quantizer
    with torch.no_grad(), torch.autocast(device_type=codes.device.type, enabled=False):
        z_sem = q.semantic_residual_vector_quantizer.decode(cb0).float()      # [B, 512, T]
        z_ac = q.acoustic_residual_vector_quantizer.decode(cb_ac).float()     # [B, 512, T]
    return z_sem.transpose(1, 2).contiguous(), z_ac.transpose(1, 2).contiguous()


def compute_mimi_semantic_latent(mimi_model, cb0: torch.Tensor) -> torch.Tensor:
    """Decode CB0 codes [B, T] -> z_sem [B, T, 512] in float32."""
    if cb0.ndim == 1:
        cb0 = cb0.unsqueeze(0)
    cb0_in = cb0.unsqueeze(1).contiguous().long()  # [B, 1, T]
    q = mimi_model.quantizer
    with torch.no_grad(), torch.autocast(device_type=cb0.device.type, enabled=False):
        z_sem = q.semantic_residual_vector_quantizer.decode(cb0_in).float()  # [B, 512, T]
    return z_sem.transpose(1, 2).contiguous()


@torch.no_grad()
def decode_mimi_from_latent(mimi_model, z_total: torch.Tensor) -> torch.Tensor:
    """Decode continuous latent z_total [B, T, 512] -> waveform [B, 1, T*1920] in float32."""
    if z_total.ndim != 3 or z_total.shape[-1] != 512:
        raise ValueError(f"Expected z_total [B, T, 512], got {tuple(z_total.shape)}")
    with torch.autocast(device_type=z_total.device.type, enabled=False):
        emb = mimi_model.upsample(z_total.transpose(1, 2).contiguous().float())
        emb = mimi_model.decoder_transformer(emb.transpose(1, 2))[0].transpose(1, 2)
        wav = mimi_model.decoder(emb)
    return wav


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] in [0, 1] -> scale by 1000 for rich frequency coverage
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = (t.float() * 1000.0)[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.to(dtype=t.dtype)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q, k: [B, H, T, D], cos, sin: [1, 1, T, D/2]
    def rot(x):
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    return rot(q), rot(k)


class ConvNeXtStem(nn.Module):
    """Masked depthwise Conv1d block for local 12.5 Hz temporal context (zero padding leak)."""

    def __init__(self, dim: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.pw2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D], valid_mask: [B, T] bool
        m = valid_mask.unsqueeze(-1).to(dtype=x.dtype)
        residual = x
        h = (x * m).transpose(1, 2)
        h = self.dwconv(h).transpose(1, 2) * m
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        return (residual + h) * m


class DiTBlock(nn.Module):
    """Bidirectional RoPE + AdaLN-Zero Transformer block with padding-safe SDPA."""

    def __init__(self, dim: int, num_heads: int, ffn_size: int, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size, dim),
            nn.Dropout(dropout),
        )
        self.adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.adaln[-1].weight)
        nn.init.zeros_(self.adaln[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        valid_f: torch.Tensor,
    ) -> torch.Tensor:
        # x: [B, T, D], cond: [B, D], attn_mask: [B, 1, 1, T] bool or None, valid_f: [B, T, 1]
        bsz, seqlen, _ = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln(cond).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.dim)
        x = x + gate1.unsqueeze(1) * self.out_proj(attn_out)

        h2 = self.norm2(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + gate2.unsqueeze(1) * self.ffn(h2)
        return x * valid_f


class MimiAcousticCFM(nn.Module):
    """OT-CFM generator for 12.5 Hz Mimi continuous acoustic latent z_ac."""

    def __init__(self, cfg: MimiCFMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_size
        ld = cfg.latent_dim

        # Per-channel normalization stats (populated before training and saved in checkpoint)
        self.register_buffer("z_sem_mean", torch.zeros(ld))
        self.register_buffer("z_sem_std", torch.ones(ld))
        self.register_buffer("z_ac_mean", torch.zeros(ld))
        self.register_buffer("z_ac_std", torch.ones(ld))

        # Input: [x_t (512), cond_sem (512), cond_ac (512), cond_h_proj (256 if ar_cond_dim>0), target_mask (1)]
        in_dim = ld * 3 + (cfg.ar_proj_dim if cfg.ar_cond_dim > 0 else 0) + 1
        if cfg.ar_cond_dim > 0:
            self.ar_norm = nn.LayerNorm(cfg.ar_cond_dim)
            self.ar_proj = nn.Linear(cfg.ar_cond_dim, cfg.ar_proj_dim)
        self.in_proj = nn.Linear(in_dim, d)
        self.stem = ConvNeXtStem(d, kernel_size=cfg.conv_kernel)

        self.time_embed = SinusoidalTimeEmbedding(d)
        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.spk_mlp = nn.Sequential(
            nn.Linear(cfg.speaker_emb_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.blocks = nn.ModuleList(
            DiTBlock(d, cfg.num_heads, cfg.ffn_size, dropout=cfg.dropout)
            for _ in range(cfg.num_layers)
        )
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)
        self.out_proj = nn.Linear(d, ld)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        head_dim = d // cfg.num_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

    def set_norm_stats(
        self,
        z_sem_mean: torch.Tensor,
        z_sem_std: torch.Tensor,
        z_ac_mean: torch.Tensor,
        z_ac_std: torch.Tensor,
    ) -> None:
        self.z_sem_mean.copy_(z_sem_mean.float())
        self.z_sem_std.copy_(z_sem_std.float().clamp_min(1e-3))
        self.z_ac_mean.copy_(z_ac_mean.float())
        self.z_ac_std.copy_(z_ac_std.float().clamp_min(1e-3))

    def norm_sem(self, z_sem: torch.Tensor) -> torch.Tensor:
        return (z_sem - self.z_sem_mean) / self.z_sem_std

    def norm_ac(self, z_ac: torch.Tensor) -> torch.Tensor:
        return (z_ac - self.z_ac_mean) / self.z_ac_std

    def denorm_ac(self, a: torch.Tensor) -> torch.Tensor:
        return a * self.z_ac_std + self.z_ac_mean

    def _rope_cos_sin(self, seqlen: int, device: torch.device, dtype: torch.dtype):
        pos = torch.arange(seqlen, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.rope_inv_freq.to(device=device))  # [T, hd/2]
        cos = freqs.cos()[None, None, :, :].to(dtype=dtype)
        sin = freqs.sin()[None, None, :, :].to(dtype=dtype)
        return cos, sin

    def forward_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond_sem: torch.Tensor,
        cond_ac: torch.Tensor,
        target_mask: torch.Tensor,
        spk_emb: torch.Tensor,
        cond_h_proj: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict OT-CFM velocity field v(x_t, t | cond) of shape [B, T, 512]."""
        bsz, seqlen, _ = x_t.shape
        if valid_mask is None:
            valid_mask = torch.ones((bsz, seqlen), device=x_t.device, dtype=torch.bool)
            attn_mask = None
        else:
            if valid_mask.all():
                attn_mask = None
            else:
                attn_mask = valid_mask[:, None, None, :]  # [B, 1, 1, T] bool

        valid_f = valid_mask.unsqueeze(-1).to(dtype=x_t.dtype)
        parts = [x_t, cond_sem, cond_ac]
        if self.cfg.ar_cond_dim > 0:
            if cond_h_proj is None:
                cond_h_proj = x_t.new_zeros((bsz, seqlen, self.cfg.ar_proj_dim))
            parts.append(cond_h_proj)
        parts.append(target_mask.unsqueeze(-1).to(dtype=x_t.dtype))
        inp = torch.cat(parts, dim=-1)
        h = self.in_proj(inp) * valid_f
        h = self.stem(h, valid_mask)

        cond = self.time_mlp(self.time_embed(t).to(dtype=x_t.dtype)) + self.spk_mlp(spk_emb.to(dtype=x_t.dtype))
        cos, sin = self._rope_cos_sin(seqlen, x_t.device, x_t.dtype)

        for blk in self.blocks:
            h = blk(h, cond, cos, sin, attn_mask, valid_f)

        shift, scale = self.final_adaln(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.out_proj(h) * valid_f

    def project_ar_cond(self, ar_cond: torch.Tensor | None, active_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor | None:
        if self.cfg.ar_cond_dim <= 0:
            return None
        if ar_cond is None:
            return torch.zeros(
                (active_mask.shape[0], active_mask.shape[1], self.cfg.ar_proj_dim),
                device=active_mask.device,
                dtype=dtype,
            )
        m = active_mask.unsqueeze(-1).to(dtype=dtype)
        return self.ar_proj(self.ar_norm(ar_cond.to(dtype=dtype))) * m

    def compute_loss(
        self,
        z_sem: torch.Tensor,
        z_ac: torch.Tensor,
        target_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        spk_emb: torch.Tensor,
        ar_cond: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute masked OT-CFM MSE velocity loss on target frames only."""
        bsz, seqlen, _ = z_ac.shape
        device = z_ac.device
        s = self.norm_sem(z_sem)
        x_1 = self.norm_ac(z_ac)

        # Prompt acoustic conditioning (zeros on target & pad frames)
        prompt_mask = (valid_mask & (~target_mask)).unsqueeze(-1).to(dtype=x_1.dtype)
        cond_sem = s * valid_mask.unsqueeze(-1).to(dtype=s.dtype)
        cond_ac = x_1 * prompt_mask
        cond_h_proj = self.project_ar_cond(ar_cond, valid_mask & target_mask, x_1.dtype)
        spk = spk_emb.clone()

        if self.training:
            # 1) Full CFG dropout (drops semantic, prompt acoustic, AR hidden, speaker)
            if self.cfg.cfg_drop_prob > 0:
                drop_all = torch.rand(bsz, device=device) < self.cfg.cfg_drop_prob
                if drop_all.any():
                    keep = (~drop_all).to(dtype=x_1.dtype)
                    cond_sem = cond_sem * keep[:, None, None]
                    cond_ac = cond_ac * keep[:, None, None]
                    if cond_h_proj is not None:
                        cond_h_proj = cond_h_proj * keep[:, None, None]
                    spk = spk * keep[:, None]
            # 2) Prompt-only dropout (forces reliance on z_sem + h_t + spk too)
            if self.cfg.prompt_ac_drop_prob > 0:
                drop_ac = torch.rand(bsz, device=device) < self.cfg.prompt_ac_drop_prob
                if drop_ac.any():
                    keep_ac = (~drop_ac).to(dtype=x_1.dtype)
                    cond_ac = cond_ac * keep_ac[:, None, None]

        # Sample flow time t in [0, 1] and Gaussian noise x_0
        # Keep x_t strictly zero on prompt & pad frames (exact train-inference parity;
        # prompt frames already supply clean acoustic conditioning via cond_ac).
        t = torch.rand(bsz, device=device, dtype=torch.float32)
        x_0 = torch.randn_like(x_1)
        sig = self.cfg.sigma_min
        t_view = t[:, None, None].to(dtype=x_1.dtype)
        t_active = (valid_mask & target_mask).unsqueeze(-1)
        x_t = torch.where(t_active, (1.0 - (1.0 - sig) * t_view) * x_0 + t_view * x_1, torch.zeros_like(x_1))
        u_t = x_1 - (1.0 - sig) * x_0

        v_pred = self.forward_velocity(
            x_t=x_t,
            t=t,
            cond_sem=cond_sem,
            cond_ac=cond_ac,
            target_mask=target_mask,
            spk_emb=spk,
            cond_h_proj=cond_h_proj,
            valid_mask=valid_mask,
        )

        # Compute MSE strictly on target frames (valid & target_mask)
        loss_mask = (valid_mask & target_mask).unsqueeze(-1).float()
        sq_err = (v_pred.float() - u_t.float()).pow(2) * loss_mask
        denom = loss_mask.sum().clamp_min(1.0) * self.cfg.latent_dim
        mse_loss = sq_err.sum() / denom
        with torch.no_grad():
            l1_err = ((v_pred.float() - u_t.float()).abs() * loss_mask).sum() / denom
        return {
            "loss": mse_loss,
            "mse": mse_loss.detach(),
            "l1": l1_err,
            "target_frames": int((valid_mask & target_mask).sum().item()),
        }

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
    def sample_z_ac(
        self,
        z_sem_prompt: torch.Tensor,
        z_ac_prompt: torch.Tensor,
        z_sem_target: torch.Tensor,
        spk_emb: torch.Tensor,
        *,
        ar_cond_target: torch.Tensor | None = None,
        nfe: int = 8,
        cfg_scale: float = 2.0,
        sway_coef: float = -1.0,
        solver: str = "euler",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample target z_ac [1, T_target, 512] via OT-CFM ODE integration."""
        device = z_sem_target.device
        dtype = next(self.parameters()).dtype
        t_p = z_sem_prompt.shape[1]
        t_g = z_sem_target.shape[1]
        t_tot = t_p + t_g

        if spk_emb.ndim == 1:
            spk_emb = spk_emb.unsqueeze(0)
        spk_emb = spk_emb.to(device=device, dtype=dtype)

        s_all = self.norm_sem(torch.cat([z_sem_prompt, z_sem_target], dim=1)).to(dtype=dtype)
        a_p = self.norm_ac(z_ac_prompt).to(dtype=dtype)
        cond_ac = torch.cat([a_p, torch.zeros((1, t_g, self.cfg.latent_dim), device=device, dtype=dtype)], dim=1)
        target_mask = torch.zeros((1, t_tot), device=device, dtype=torch.bool)
        target_mask[:, t_p:] = True

        cond_h_proj = None
        if self.cfg.ar_cond_dim > 0:
            if ar_cond_target is None:
                cond_h_proj = torch.zeros((1, t_tot, self.cfg.ar_proj_dim), device=device, dtype=dtype)
            else:
                if ar_cond_target.ndim == 2:
                    ar_cond_target = ar_cond_target.unsqueeze(0)
                ar_full = torch.cat(
                    [torch.zeros((1, t_p, self.cfg.ar_cond_dim), device=device, dtype=dtype), ar_cond_target.to(device=device, dtype=dtype)],
                    dim=1,
                )
                cond_h_proj = self.project_ar_cond(ar_full, target_mask, dtype)

        x_target = torch.randn((1, t_g, self.cfg.latent_dim), device=device, dtype=dtype, generator=generator)
        zeros_p = torch.zeros((1, t_p, self.cfg.latent_dim), device=device, dtype=dtype)
        ts = self._time_schedule(nfe, sway_coef, device)
        use_cfg = cfg_scale != 1.0

        if use_cfg:
            cond_sem_b = torch.cat([s_all, torch.zeros_like(s_all)], dim=0)
            cond_ac_b = torch.cat([cond_ac, torch.zeros_like(cond_ac)], dim=0)
            cond_h_b = torch.cat([cond_h_proj, torch.zeros_like(cond_h_proj)], dim=0) if cond_h_proj is not None else None
            tmask_b = target_mask.expand(2, -1)
            spk_b = torch.cat([spk_emb, torch.zeros_like(spk_emb)], dim=0)

        def _vel_target(x_tgt: torch.Tensor, t_val: torch.Tensor) -> torch.Tensor:
            x_full = torch.cat([zeros_p, x_tgt], dim=1)
            if use_cfg:
                v_all = self.forward_velocity(
                    x_full.expand(2, -1, -1),
                    t_val.expand(2),
                    cond_sem_b,
                    cond_ac_b,
                    tmask_b,
                    spk_b,
                    cond_h_proj=cond_h_b,
                    valid_mask=None,
                )
                v_full = v_all[1:2] + cfg_scale * (v_all[0:1] - v_all[1:2])
            else:
                v_full = self.forward_velocity(
                    x_full, t_val.expand(1), s_all, cond_ac, target_mask, spk_emb,
                    cond_h_proj=cond_h_proj, valid_mask=None,
                )
            return v_full[:, t_p:, :]

        for i in range(nfe):
            t0 = ts[i]
            dt = ts[i + 1] - ts[i]
            v0 = _vel_target(x_target, t0)
            if solver == "midpoint":
                x_mid = x_target + (0.5 * dt).to(dtype=dtype) * v0
                v_mid = _vel_target(x_mid, t0 + 0.5 * dt)
                x_target = x_target + dt.to(dtype=dtype) * v_mid
            else:
                x_target = x_target + dt.to(dtype=dtype) * v0

        z_ac_target = self.denorm_ac(x_target.float())
        return z_ac_target

    def config_dict(self) -> dict:
        return asdict(self.cfg)
