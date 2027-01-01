"""Route B Stage B1: Frozen-MoT Zero-Init 8-Layer SALN + GRL Disentangled Prosody Controller.

Core guarantees:
  1. 100% Frozen Base: Never modifies any parameter of locked 2.1b (W_text, 2.1b LoRA, W_speech,
     FlowHead, stop_head, prompt_z path), A1 adapter, or CosyVoice2 flow.pt/hift.pt.
  2. Strict alpha=0.0 Bit-Exact Equivalence: When alpha == 0.0, registers ZERO hooks so
     the computational graph & outputs are bit-exact identical to untouched 2.1b (diff == 0.0).
  3. Step-0 Exact Zero-Init: All SALN output projections (gamma, beta) are initialized to 0,
     so even at alpha = 1.0 before training, output delta is strictly 0.0.
  4. Per-Frame AR Injection: During training, modulates all target speech positions
     [sp_prefix_len - 1 : sp_prefix_len + target_len] (leaving prompt_z prefix untouched).
     During AR inference, modulates step-0 prefill last token [-1:] AND every 1-step decode
     frame (seq_len == 1), ensuring style signal stays active at EVERY AR frame.
  5. Scale-Invariant Residual SALN: Modulates h_out = h + alpha * mask * (gamma * h + beta * rms(h))
     across the empirically-verified 8 golden layers [7, 8, 10, 12, 14, 15, 16, 20],
     adapting naturally to the 6x residual norm growth from L7 (~87) to L20 (~250+).
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_GOLDEN_LAYERS = (7, 8, 10, 12, 14, 15, 16, 20)


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


@dataclass
class StageB1Config:
    golden_layers: tuple[int, ...] = DEFAULT_GOLDEN_LAYERS
    latent_dim: int = 128
    hidden_dim: int = 896
    style_dim: int = 64
    enc_dim: int = 256
    num_gst_tokens: int = 16
    num_gst_heads: int = 4
    saln_hidden: int = 256
    gamma_bound: float = 0.5
    n_speakers: int = 1200

    def to_dict(self) -> dict:
        d = asdict(self)
        d["golden_layers"] = list(self.golden_layers)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "StageB1Config":
        d2 = dict(d)
        if "golden_layers" in d2:
            d2["golden_layers"] = tuple(int(x) for x in d2["golden_layers"])
        return cls(**{k: v for k, v in d2.items() if k in cls.__dataclass_fields__})


class ProsodyStyleEncoder(nn.Module):
    """Encodes a reference 128d latent sequence [B, T, 128] into a compact 64d GST-bottleneck vector."""

    def __init__(self, cfg: StageB1Config):
        super().__init__()
        self.cfg = cfg
        self.conv = nn.Sequential(
            nn.Conv1d(cfg.latent_dim, cfg.enc_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.GroupNorm(8, cfg.enc_dim),
            nn.Conv1d(cfg.enc_dim, cfg.enc_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.GroupNorm(8, cfg.enc_dim),
            nn.Conv1d(cfg.enc_dim, cfg.enc_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.GroupNorm(8, cfg.enc_dim),
        )
        # Attentive statistics pooling (mean + std) over time -> query for GST bank
        self.attn_pool = nn.Sequential(
            nn.Linear(cfg.enc_dim, cfg.enc_dim // 2),
            nn.Tanh(),
            nn.Linear(cfg.enc_dim // 2, 1),
        )
        self.pool_proj = nn.Linear(cfg.enc_dim * 2, cfg.enc_dim)

        # Classic GST Token Bank (Wang et al., ICML 2018) modernized for 128d continuous latents
        self.gst_tokens = nn.Parameter(torch.randn(1, cfg.num_gst_tokens, cfg.enc_dim) * 0.02)
        self.gst_attn = nn.MultiheadAttention(
            embed_dim=cfg.enc_dim, num_heads=cfg.num_gst_heads, batch_first=True
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(cfg.enc_dim),
            nn.Linear(cfg.enc_dim, cfg.style_dim),
            nn.LayerNorm(cfg.style_dim),
        )

    def forward(
        self,
        z_norm: torch.Tensor,         # [B, T, 128]
        lengths: torch.Tensor,        # [B]
        *,
        crop_for_anti_shortcut: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (e_style [B, style_dim], gst_weights [B, num_gst_tokens])."""
        bsz, max_t, _ = z_norm.shape
        device = z_norm.device

        # Build valid mask; during training optionally crop 65%-100% span + mild noise to block content shortcut
        t_idx = torch.arange(max_t, device=device)[None, :]
        mask = t_idx < lengths[:, None]  # [B, T]
        x = z_norm.float()
        if crop_for_anti_shortcut and self.training:
            x = x + 0.05 * torch.randn_like(x)
            new_mask = mask.clone()
            for i in range(bsz):
                L = int(lengths[i].item())
                if L >= 12:
                    frac = 0.65 + 0.35 * torch.rand((), device=device).item()
                    sub_l = max(8, int(round(L * frac)))
                    start = int(torch.randint(0, L - sub_l + 1, (1,), device=device).item())
                    new_mask[i] = False
                    new_mask[i, start : start + sub_l] = True
            mask = new_mask

        # Conv1d expects [B, C, T]
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)  # [B, T, enc_dim]
        h = h * mask.unsqueeze(-1).to(h.dtype)

        scores = self.attn_pool(h).squeeze(-1)  # [B, T]
        scores = scores.masked_fill(~mask, -1e9)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)  # [B, T, 1]
        mean = (h * w).sum(dim=1)  # [B, enc_dim]
        var = ((h - mean.unsqueeze(1)).pow(2) * w).sum(dim=1).clamp_min(1e-6)
        std = torch.sqrt(var)
        q = self.pool_proj(torch.cat([mean, std], dim=-1)).unsqueeze(1)  # [B, 1, enc_dim]

        tokens = self.gst_tokens.expand(bsz, -1, -1)
        gst_out, gst_w = self.gst_attn(q, tokens, tokens, need_weights=True, average_attn_weights=True)
        e_style = self.out_proj(gst_out.squeeze(1))  # [B, style_dim]
        return e_style, gst_w.squeeze(1)


class DisentanglementAuxHeads(nn.Module):
    """Training-only GRL speaker adversary + multi-task prosody structure heads (discarded at inference)."""

    def __init__(self, cfg: StageB1Config):
        super().__init__()
        self.spk_adv = nn.Sequential(
            nn.Linear(cfg.style_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, cfg.n_speakers),
        )
        # Expresso 5 A1-safe classes: default, happy, confused, enunciated, emphasis
        self.expresso_head = nn.Linear(cfg.style_dim, 5)
        # Parler 3-class buckets: expressiveness (0=mono,1=mod,2=exp), speed (0=slow,1=mod,2=fast), pitch (0=low,1=mod,2=high)
        self.parler_exp_head = nn.Linear(cfg.style_dim, 3)
        self.parler_spd_head = nn.Linear(cfg.style_dim, 3)
        self.parler_pit_head = nn.Linear(cfg.style_dim, 3)

    def forward(self, e_style: torch.Tensor, grl_lambda: float) -> dict[str, torch.Tensor]:
        return {
            "spk_logits": self.spk_adv(grad_reverse(e_style, grl_lambda)),
            "expresso_logits": self.expresso_head(e_style),
            "parler_exp_logits": self.parler_exp_head(e_style),
            "parler_spd_logits": self.parler_spd_head(e_style),
            "parler_pit_logits": self.parler_pit_head(e_style),
        }


class ZeroInitSALNLayer(nn.Module):
    """Single-layer Zero-Init scale-invariant residual SALN modulation."""

    def __init__(self, style_dim: int, hidden_dim: int, saln_hidden: int, gamma_bound: float = 0.5):
        super().__init__()
        self.gamma_bound = float(gamma_bound)
        self.fc1 = nn.Linear(style_dim, saln_hidden)
        self.fc2 = nn.Linear(saln_hidden, hidden_dim * 2)
        # Strict Zero-Init on output projection -> guaranteed 0.0 delta at step 0
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def compute_params(self, e_style: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (gamma [B, 1, H], beta [B, 1, H])."""
        out = self.fc2(F.silu(self.fc1(e_style)))
        raw_g, beta = out.chunk(2, dim=-1)
        gamma = self.gamma_bound * torch.tanh(raw_g)
        return gamma.unsqueeze(1), beta.unsqueeze(1)


class ZeroInitSALNController(nn.Module):
    """Multi-layer Zero-Init SALN controller mounted on empirically-verified W_speech golden layers."""

    def __init__(self, cfg: StageB1Config):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleDict({
            str(int(l)): ZeroInitSALNLayer(cfg.style_dim, cfg.hidden_dim, cfg.saln_hidden, cfg.gamma_bound)
            for l in cfg.golden_layers
        })

    def compute_all_params(self, e_style: torch.Tensor) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        """Precomputes (gamma_l, beta_l) for all mounted layers once per utterance/batch.

        Also returns mean L2 magnitude regularization scalar over (gamma, beta).
        """
        params: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        reg = e_style.new_zeros(())
        for l_str, mod in self.layers.items():
            g, b = mod.compute_params(e_style)
            params[int(l_str)] = (g, b)
            reg = reg + g.pow(2).mean() + b.pow(2).mean()
        reg = reg / max(1, len(self.layers))
        return params, reg

    @contextlib.contextmanager
    def apply_to_lm(
        self,
        lm,
        e_style: torch.Tensor | None,
        alpha: float = 1.0,
        *,
        mode: str = "ar",
        train_pos_mask: torch.Tensor | None = None,  # [B, max_s, 1] float32/dtype
        tf_q_start: int = 0,
        tf_q_end: int = 0,
        precomputed_params: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        """Registers forward hooks on W_speech.layers[l] (post-layer residual stream).

        - If alpha == 0.0 or (e_style is None and precomputed_params is None):
          registers ZERO hooks -> mathematically & empirically bit-exact to untouched 2.1b!
        - mode == 'train': modulates only target speech positions marked by train_pos_mask [B, S, 1].
        - mode == 'ar': modulates prefill last token [-1:] (step 0) AND every 1-step AR decode frame (S == 1).
        - mode == 'tf': modulates teacher-forced target slice [tf_q_start:tf_q_end] (for L22-L23 entropy monitor).
        """
        if float(alpha) == 0.0 or (e_style is None and precomputed_params is None):
            yield
            return

        if precomputed_params is None:
            params, _ = self.compute_all_params(e_style)
        else:
            params = precomputed_params

        a_val = float(alpha)
        hooks = []
        for l_idx, (gamma, beta) in params.items():
            def _make_hook(g_t: torch.Tensor, b_t: torch.Tensor):
                def _fn(_mod, _inp, out):
                    is_tuple = isinstance(out, tuple)
                    h = out[0] if is_tuple else out  # [B, S, H]
                    # Broadcast batch size 1 -> 2 when batch_cfg=True during AR inference
                    g = g_t.to(device=h.device, dtype=h.dtype)
                    b = b_t.to(device=h.device, dtype=h.dtype)
                    if g.shape[0] == 1 and h.shape[0] > 1:
                        g = g.expand(h.shape[0], -1, -1)
                        b = b.expand(h.shape[0], -1, -1)

                    if mode == "train":
                        assert train_pos_mask is not None
                        pm = train_pos_mask.to(device=h.device, dtype=h.dtype)
                        rms = torch.sqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(h.dtype)
                        h_new = h + (a_val * pm) * (g * h + b * rms)
                    elif mode == "ar":
                        if h.shape[1] == 1:
                            rms = torch.sqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(h.dtype)
                            h_new = h + a_val * (g * h + b * rms)
                        else:
                            # Prefill: steer ONLY last token (step-0 prediction), keep prompt_z prefix untouched
                            h_last = h[:, -1:, :]
                            rms = torch.sqrt(h_last.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(h.dtype)
                            h_new = torch.cat([h[:, :-1, :], h_last + a_val * (g * h_last + b * rms)], dim=1)
                    elif mode == "tf":
                        h_mid = h[:, tf_q_start:tf_q_end, :]
                        rms = torch.sqrt(h_mid.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(h.dtype)
                        h_new = torch.cat([
                            h[:, :tf_q_start, :],
                            h_mid + a_val * (g * h_mid + b * rms),
                            h[:, tf_q_end:, :],
                        ], dim=1)
                    else:
                        raise ValueError(f"Unknown SALN mode: {mode!r}")

                    return (h_new,) + out[1:] if is_tuple else h_new
                return _fn

            hooks.append(lm.speech_decoder.layers[l_idx].register_forward_hook(_make_hook(gamma, beta)))

        try:
            yield
        finally:
            for h in hooks:
                h.remove()


class StageB1Model(nn.Module):
    """Container for all trainable Stage B1 modules (kept strictly separate from frozen 2.1b LM)."""

    def __init__(self, cfg: StageB1Config):
        super().__init__()
        self.cfg = cfg
        self.style_encoder = ProsodyStyleEncoder(cfg)
        self.saln = ZeroInitSALNController(cfg)
        self.aux_heads = DisentanglementAuxHeads(cfg)

    def param_counts(self) -> dict[str, int]:
        return {
            "style_encoder": sum(p.numel() for p in self.style_encoder.parameters()),
            "saln": sum(p.numel() for p in self.saln.parameters()),
            "aux_heads": sum(p.numel() for p in self.aux_heads.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
        }
