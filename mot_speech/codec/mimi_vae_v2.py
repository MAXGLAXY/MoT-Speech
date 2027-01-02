"""Phase 2: Encoder-Frozen Decoder-Only MimiVAEV2 (32d -> 512d Causal Upsampler + Frozen 7M-hr GAN Mimi Decoder).

Strict Invariants:
  1. Frozen v1 Encoder (from mimi-vae-32d-v1): encode(wav) is 100% bit-exact to v1 ->
     ZERO latent re-extraction, ZERO LM retraining across all existing models!
  2. Frozen Original 7M-hr GAN Mimi Decoder (from pretrained_models/mimi):
     Preserves GAN high-frequency harmonics & speaker formant sharpness (nq=32 SIM_prompt ceiling 0.7446).
  3. Trainable CausalLatentUpsampler (32d -> 512d, strictly causal Conv + RoPE Self-Attention + SwiGLU):
     Maps v1 32d continuous latents onto Mimi's 32-RVQ 512d decoder manifold.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import MimiModel

from mot_speech.codec.mimi_vae import HOP, SR, MimiVAE, MimiVAEConfig
from mot_speech.llm.continuous_lm import RMSNorm


@dataclass
class MimiVAEV2Config:
    mimi_dir: str = "../pretrained_models/mimi"
    v1_checkpoint: str = "../runs/mimi-vae/mimi-vae-32d-v1/last.pt"
    latent_dim: int = 32
    mimi_dim: int = 512
    up_hidden: int = 512
    up_layers: int = 6
    up_heads: int = 8
    up_ffn: int = 1536
    up_conv_kernel: int = 5
    up_dropout: float = 0.0


def _apply_rope_1d(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D rotary positional embeddings to q, k: [B, H, T, D]."""
    _, _, t, d = q.shape
    half = d // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(t, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    cos = freqs.cos()[None, None, :, :].to(dtype=q.dtype)
    sin = freqs.sin()[None, None, :, :].to(dtype=q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return _rot(q), _rot(k)


class CausalConvTransformerBlock(nn.Module):
    """Strictly causal block: Causal Depthwise Conv1d + Causal RoPE MHSA + SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ffn: int, conv_kernel: int = 5, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.conv_pad = conv_kernel - 1

        self.norm_conv = RMSNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, groups=d_model)
        self.pw_conv = nn.Linear(d_model, d_model)

        self.norm_attn = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm_ffn = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_model, bias=False)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape

        h = self.norm_conv(x).transpose(1, 2)
        if self.conv_pad > 0:
            h = F.pad(h, (self.conv_pad, 0))
        h = F.silu(self.dw_conv(h)).transpose(1, 2)
        x = x + self.pw_conv(h)

        h = self.norm_attn(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q, k = _apply_rope_1d(q, k)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.o_proj(attn_out)

        h = self.norm_ffn(x)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(gate) * up)
        return x


class CausalLatentUpsampler(nn.Module):
    """Strictly causal 32d -> 512d upsampler targeting Mimi's 32-RVQ decoder latent manifold."""

    def __init__(
        self,
        latent_dim: int = 32,
        mimi_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        ffn_dim: int = 1536,
        conv_kernel: int = 5,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.skip_proj = nn.Linear(latent_dim, mimi_dim)
        self.blocks = nn.ModuleList([
            CausalConvTransformerBlock(hidden_dim, num_heads, ffn_dim, conv_kernel=conv_kernel, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.out_norm = RMSNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, mimi_dim)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z)
        for blk in self.blocks:
            h = blk(h)
        return self.skip_proj(z) + self.out_proj(self.out_norm(h))


class MimiVAEV2(nn.Module):
    """Drop-in replacement for MimiVAE: Frozen v1 Encoder + Trainable Causal Upsampler + Frozen GAN Mimi Decoder."""

    def __init__(
        self,
        cfg: MimiVAEV2Config,
        v1_vae: MimiVAE | None = None,
        orig_mimi: MimiModel | None = None,
    ):
        super().__init__()
        self.cfg = cfg

        if v1_vae is None:
            ck = torch.load(cfg.v1_checkpoint, map_location="cpu", weights_only=False)
            v1_cfg_dict = dict(ck["config"])
            v1_cfg_dict["mimi_dir"] = cfg.mimi_dir
            v1_vae = MimiVAE(MimiVAEConfig(**v1_cfg_dict))
            v1_vae.load_state_dict(ck["model"])

        cfg.latent_dim = v1_vae.cfg.latent_dim
        self.encoder = v1_vae.encoder
        self.encoder_transformer = v1_vae.encoder_transformer
        self.downsample = v1_vae.downsample
        self.enc_norm = v1_vae.enc_norm
        self.to_moments = v1_vae.to_moments
        self.sem_head = v1_vae.sem_head
        self._v1_logvar_min = v1_vae.cfg.logvar_min
        self._v1_logvar_max = v1_vae.cfg.logvar_max

        mimi = (
            orig_mimi
            if orig_mimi is not None
            else MimiModel.from_pretrained(cfg.mimi_dir, local_files_only=True)
        )
        self.upsample = mimi.upsample
        self.decoder_transformer = mimi.decoder_transformer
        self.decoder = mimi.decoder

        for mod in (
            self.encoder,
            self.encoder_transformer,
            self.downsample,
            self.enc_norm,
            self.to_moments,
            self.sem_head,
            self.upsample,
            self.decoder_transformer,
            self.decoder,
        ):
            for p in mod.parameters():
                p.requires_grad_(False)
            mod.eval()

        self.from_latent = CausalLatentUpsampler(
            latent_dim=cfg.latent_dim,
            mimi_dim=cfg.mimi_dim,
            hidden_dim=cfg.up_hidden,
            num_layers=cfg.up_layers,
            num_heads=cfg.up_heads,
            ffn_dim=cfg.up_ffn,
            conv_kernel=cfg.up_conv_kernel,
            dropout=cfg.up_dropout,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        for mod in (
            self.encoder,
            self.encoder_transformer,
            self.downsample,
            self.enc_norm,
            self.to_moments,
            self.sem_head,
            self.upsample,
            self.decoder_transformer,
            self.decoder,
        ):
            mod.eval()
        return self

    @torch.no_grad()
    def encode_features(self, wav: torch.Tensor) -> torch.Tensor:
        emb = self.encoder(wav)
        emb = self.encoder_transformer(emb.transpose(1, 2))[0].transpose(1, 2)
        emb = self.downsample(emb)
        return emb.transpose(1, 2).contiguous()

    @torch.no_grad()
    def encode(
        self,
        wav: torch.Tensor,
        *,
        sample: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        h = self.encode_features(wav)
        with torch.autocast(device_type=h.device.type, enabled=False):
            moments = self.to_moments(self.enc_norm(h.float()))
            mu, logvar = moments.chunk(2, dim=-1)
            logvar = logvar.clamp(self._v1_logvar_min, self._v1_logvar_max)
            if sample:
                std = torch.exp(0.5 * logvar)
                eps = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
                z = mu + std * eps
            else:
                z = mu
        return {"h_enc": h, "mu": mu, "logvar": logvar, "z": z}

    def decode_from_512(self, emb_512: torch.Tensor) -> torch.Tensor:
        emb = self.upsample(emb_512.transpose(1, 2).contiguous())
        emb = self.decoder_transformer(emb.transpose(1, 2))[0].transpose(1, 2)
        return self.decoder(emb)

    def decode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_in = z.to(dtype=self.from_latent.in_proj.weight.dtype)
        emb_512 = self.from_latent(z_in)
        wav = self.decode_from_512(emb_512)
        return wav, emb_512

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def load_mimi_vae_v2(
    path: str,
    device: str = "cpu",
    mimi_dir: str | None = None,
    v1_checkpoint: str | None = None,
) -> MimiVAEV2:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ck["config"])
    if mimi_dir is not None:
        cfg_dict["mimi_dir"] = str(mimi_dir)
    if v1_checkpoint is not None:
        cfg_dict["v1_checkpoint"] = str(v1_checkpoint)
    model = MimiVAEV2(MimiVAEV2Config(**cfg_dict))
    model.from_latent.load_state_dict(ck["upsampler"], strict=True)
    return model.to(device).eval()
