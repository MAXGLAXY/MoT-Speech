"""Stage 1b: Prompt-Conditioned (Conservative Pooled + CAM++ AdaLN-Zero) MimiVAEV2 Upsampler.

Zero-leakage design:
  - Uses ONLY utterance-level pooled prompt statistics (orig_rvq32_512 mean+std = 1024d)
    and/or CAM++ speaker embedding (192d). NO token-level cross-attention -> mathematically
    impossible to leak prompt transcript content into target speech!
  - Strictly causal backbone (Conv1d + RoPE MHSA + SwiGLU), identical to CausalLatentUpsampler.
  - Zero-initialized AdaLN-Zero modulation (shift, scale, gate = 0 at init) so Step-0 warm-start
    from mimi-vae-32d-v2-stageA20k/best.pt or v2_last20k is 100% BIT-EXACT (diff == 0.0)!
  - Frozen v1 Encoder + Frozen Original 7M-hr GAN Mimi Decoder (zero LM retraining required).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from mot_speech.codec.mimi_vae_v2 import CausalConvTransformerBlock, MimiVAEV2, MimiVAEV2Config
from mot_speech.llm.continuous_lm import RMSNorm


@dataclass
class MimiVAEV2PromptConfig(MimiVAEV2Config):
    spk_dim: int = 192
    prompt_stat_dim: int = 1024  # 512 mean + 512 std of orig_rvq32_512
    use_prompt_stats: bool = True
    use_campp: bool = True
    cond_hidden: int = 512


class PromptAdaLNCausalUpsampler(nn.Module):
    """Strictly causal 32d -> 512d upsampler with zero-init utterance-level Prompt/Speaker AdaLN."""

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
        spk_dim: int = 192,
        prompt_stat_dim: int = 1024,
        use_prompt_stats: bool = True,
        use_campp: bool = True,
        cond_hidden: int = 512,
    ):
        super().__init__()
        self.use_prompt_stats = bool(use_prompt_stats)
        self.use_campp = bool(use_campp)
        self.spk_dim = int(spk_dim)
        self.prompt_stat_dim = int(prompt_stat_dim)

        # Base layers — EXACT same parameter names as CausalLatentUpsampler for lossless warm-start
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.skip_proj = nn.Linear(latent_dim, mimi_dim)
        self.blocks = nn.ModuleList([
            CausalConvTransformerBlock(hidden_dim, num_heads, ffn_dim, conv_kernel=conv_kernel, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.out_norm = RMSNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, mimi_dim)

        # Conditioning encoder (CAM++ + pooled orig_rvq32_512 mean/std)
        in_cond = (self.spk_dim if self.use_campp else 0) + (self.prompt_stat_dim if self.use_prompt_stats else 0)
        assert in_cond > 0, "At least one of use_campp or use_prompt_stats must be True"
        self.cond_norm = nn.LayerNorm(in_cond)
        self.cond_mlp = nn.Sequential(
            nn.Linear(in_cond, cond_hidden),
            nn.SiLU(),
            nn.Linear(cond_hidden, cond_hidden),
            nn.SiLU(),
        )
        # Per-block zero-init FiLM/AdaLN residual modulation: x = x + gate * (scale * norm(x) + shift)
        self.block_adaln = nn.ModuleList([nn.Linear(cond_hidden, 3 * hidden_dim) for _ in range(num_layers)])
        self.block_ln = nn.ModuleList([nn.LayerNorm(hidden_dim, elementwise_affine=False) for _ in range(num_layers)])
        for lin in self.block_adaln:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        # Final output zero-init modulation
        self.out_adaln = nn.Linear(cond_hidden, 3 * mimi_dim)
        nn.init.zeros_(self.out_adaln.weight)
        nn.init.zeros_(self.out_adaln.bias)

    def _build_cond(self, spk_emb: torch.Tensor | None, prompt_stats: torch.Tensor | None, b: int, device, dtype) -> torch.Tensor:
        parts = []
        if self.use_campp:
            if spk_emb is None:
                parts.append(torch.zeros((b, self.spk_dim), device=device, dtype=dtype))
            else:
                parts.append(F.normalize(spk_emb.to(device=device, dtype=dtype), dim=-1))
        if self.use_prompt_stats:
            if prompt_stats is None:
                parts.append(torch.zeros((b, self.prompt_stat_dim), device=device, dtype=dtype))
            else:
                parts.append(prompt_stats.to(device=device, dtype=dtype))
        return self.cond_mlp(self.cond_norm(torch.cat(parts, dim=-1)))

    def forward(
        self,
        z: torch.Tensor,
        spk_emb: torch.Tensor | None = None,
        prompt_stats: torch.Tensor | None = None,
        cond_active: bool = True,
    ) -> torch.Tensor:
        """z: [B, T, 32] -> emb_512: [B, T, 512]."""
        b = z.shape[0]
        h = self.in_proj(z)
        c = self._build_cond(spk_emb, prompt_stats, b, z.device, z.dtype) if cond_active else None
        for idx, blk in enumerate(self.blocks):
            h = blk(h)
            if c is not None:
                shift, scale, gate = self.block_adaln[idx](c).chunk(3, dim=-1)
                hn = self.block_ln[idx](h)
                h = h + torch.tanh(gate).unsqueeze(1) * (hn * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1))
        out = self.out_proj(self.out_norm(h)) + self.skip_proj(z)
        if c is not None:
            shift, scale, gate = self.out_adaln(c).chunk(3, dim=-1)
            out = out + torch.tanh(gate).unsqueeze(1) * (out * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1))
        return out


@torch.no_grad()
def compute_prompt_rvq32_stats(mimi_model, wav_24k: torch.Tensor, num_quantizers: int = 32) -> torch.Tensor:
    """wav_24k: [B, 1, N] -> pooled mean+std of orig_rvq32_512: [B, 1024]."""
    enc = mimi_model.encode(wav_24k, num_quantizers=num_quantizers)
    emb = mimi_model.quantizer.decode(enc.audio_codes).transpose(1, 2).float()  # [B, T, 512]
    mean = emb.mean(dim=1)
    std = emb.std(dim=1, unbiased=False)
    return torch.cat([mean, std], dim=-1)


class MimiVAEV2Prompt(MimiVAEV2):
    """MimiVAEV2 subclass replacing from_latent with PromptAdaLNCausalUpsampler."""

    def __init__(self, cfg: MimiVAEV2PromptConfig):
        super().__init__(cfg)
        self.cfg: MimiVAEV2PromptConfig = cfg
        self.from_latent = PromptAdaLNCausalUpsampler(
            latent_dim=cfg.latent_dim,
            mimi_dim=cfg.mimi_dim,
            hidden_dim=cfg.up_hidden,
            num_layers=cfg.up_layers,
            num_heads=cfg.up_heads,
            ffn_dim=cfg.up_ffn,
            conv_kernel=cfg.up_conv_kernel,
            dropout=cfg.up_dropout,
            spk_dim=cfg.spk_dim,
            prompt_stat_dim=cfg.prompt_stat_dim,
            use_prompt_stats=cfg.use_prompt_stats,
            use_campp=cfg.use_campp,
            cond_hidden=cfg.cond_hidden,
        )

    def warm_start_from_v2(self, base_v2_ckpt: str) -> tuple[list[str], list[str]]:
        ck = torch.load(base_v2_ckpt, map_location="cpu", weights_only=False)
        res = self.from_latent.load_state_dict(ck["upsampler"], strict=False)
        assert len(res.unexpected_keys) == 0, f"Unexpected keys: {res.unexpected_keys}"
        return list(res.missing_keys), list(res.unexpected_keys)

    def decode(
        self,
        z: torch.Tensor,
        spk_emb: torch.Tensor | None = None,
        prompt_stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_in = z.to(dtype=self.from_latent.in_proj.weight.dtype)
        emb_512 = self.from_latent(z_in, spk_emb=spk_emb, prompt_stats=prompt_stats)
        wav = self.decode_from_512(emb_512)
        return wav, emb_512

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def load_mimi_vae_v2_prompt(
    path: str,
    device: str = "cpu",
    mimi_dir: str | None = None,
    v1_checkpoint: str | None = None,
) -> MimiVAEV2Prompt:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ck["config"])
    if mimi_dir is not None:
        cfg_dict["mimi_dir"] = str(mimi_dir)
    if v1_checkpoint is not None:
        cfg_dict["v1_checkpoint"] = str(v1_checkpoint)
    model = MimiVAEV2Prompt(MimiVAEV2PromptConfig(**cfg_dict))
    model.from_latent.load_state_dict(ck["upsampler"], strict=True)
    return model.to(device).eval()
