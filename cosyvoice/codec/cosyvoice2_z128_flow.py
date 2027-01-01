"""P0 Route A: Strictly Causal 128d @ 12.5Hz -> CosyVoice2 512d @ 25Hz Adapter
bridging into 100% FROZEN pretrained CosyVoice2 CausalMaskedDiffWithXvec (flow.pt) + HiFT (hift.pt).

Fixes all 3 bugs of historical Phase 1A-CV2Flow (0.3219):
  1. Removes the fatal `0.25 * |h - mel|` bug (`h` is 80d latent mu, NOT log-Mel).
  2. Freezes 100% of `flow.pt` (`input_embedding`, `encoder`, `encoder_proj`, `decoder`, `spk_embed_affine_layer`)
     in `.eval()` mode so the 166.8k-hour pretrained manifold is never corrupted.
  3. Supervises `Z128ToFlow25HzAdapter` directly against exact frozen `tok_emb_gt` (25Hz, 512d)
     and `h_gt` (50Hz, 80d) extracted via `speech_tokenizer_v2.onnx`, plus optional frozen-decoder CFM loss.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

for _matcha_cand in (
    Path(__file__).resolve().parents[2] / "third_party" / "Matcha-TTS",
    Path("/home/guozhengwei/projects/cosyvoice3/third_party/Matcha-TTS"),
):
    if (_matcha_cand / "matcha").is_dir() and str(_matcha_cand) not in sys.path:
        sys.path.insert(0, str(_matcha_cand))
        break

import torch
import torch.nn as nn
import torch.nn.functional as F
from hyperpyyaml import load_hyperpyyaml

from cosyvoice.utils.mask import make_pad_mask


class CausalConvResBlock(nn.Module):
    """Strictly causal 1D Conv (optional dilation) + SwiGLU-style FFN residual block (zero future leakage)."""

    def __init__(self, dim: int, kernel_size: int = 3, dilation: int = 1, mult: int = 2):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.pad_left = dilation * (kernel_size - 1)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, dilation=dilation, groups=dim)
        self.pw1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.SiLU(),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.norm1(x).transpose(1, 2)
        h = F.pad(h, (self.pad_left, 0))
        h = F.silu(self.dwconv(h)).transpose(1, 2)
        x = x + self.pw1(h)
        x = x + self.ffn(self.norm2(x))
        return x


class Z128ToFlow25HzAdapter(nn.Module):
    """Strictly causal 2x upsampler: [B, T_12.5hz, 128] -> [B, 2*T_12.5hz, 512]."""

    def __init__(
        self,
        in_dim: int = 128,
        out_dim: int = 512,
        lat_mean: Optional[torch.Tensor] = None,
        lat_std: Optional[torch.Tensor] = None,
        pre_dilations: tuple[int, ...] = (1, 1),
        post_dilations: tuple[int, ...] = (1, 1),
        kernel_size: int = 3,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.pre_dilations = tuple(pre_dilations)
        self.post_dilations = tuple(post_dilations)
        self.kernel_size = kernel_size
        if lat_mean is None:
            lat_mean = torch.zeros(in_dim, dtype=torch.float32)
        if lat_std is None:
            lat_std = torch.ones(in_dim, dtype=torch.float32)
        self.register_buffer("lat_mean", lat_mean.detach().float().clone())
        self.register_buffer("lat_std", lat_std.detach().float().clamp_min(1e-4).clone())

        self.in_proj = nn.Linear(in_dim, out_dim)
        self.in_norm = nn.LayerNorm(out_dim, eps=1e-6)
        self.pre_blocks = nn.ModuleList([
            CausalConvResBlock(out_dim, kernel_size=kernel_size, dilation=d) for d in self.pre_dilations
        ])
        # Learned causal 2x upsample (sub-frame 0 & sub-frame 1 predicted per 12.5Hz frame)
        self.up_proj = nn.Linear(out_dim, out_dim * 2)
        self.post_blocks = nn.ModuleList([
            CausalConvResBlock(out_dim, kernel_size=kernel_size, dilation=d) for d in self.post_dilations
        ])
        self.out_norm = nn.LayerNorm(out_dim, eps=1e-6)
        self.out_proj = nn.Linear(out_dim, out_dim)

    def get_config(self) -> dict:
        return {
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "pre_dilations": list(self.pre_dilations),
            "post_dilations": list(self.post_dilations),
            "kernel_size": self.kernel_size,
        }

    def forward(self, z128: torch.Tensor) -> torch.Tensor:
        z_norm = (z128.float() - self.lat_mean) / self.lat_std
        h = self.in_norm(self.in_proj(z_norm.to(dtype=self.in_proj.weight.dtype)))
        for blk in self.pre_blocks:
            h = blk(h)
        B, T, D = h.shape
        h = self.up_proj(h).view(B, T * 2, D)
        for blk in self.post_blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h))


class CosyVoice2Z128FlowBridge(nn.Module):
    """Wraps 100% frozen CosyVoice2 `flow.pt` + trainable strictly causal `Z128ToFlow25HzAdapter`."""

    def __init__(
        self,
        flow: nn.Module,
        lat_mean: Optional[torch.Tensor] = None,
        lat_std: Optional[torch.Tensor] = None,
        freeze_all_flow: bool = True,
        pre_dilations: tuple[int, ...] = (1, 1),
        post_dilations: tuple[int, ...] = (1, 1),
        kernel_size: int = 3,
    ):
        super().__init__()
        self.adapter = Z128ToFlow25HzAdapter(
            in_dim=128,
            out_dim=512,
            lat_mean=lat_mean,
            lat_std=lat_std,
            pre_dilations=pre_dilations,
            post_dilations=post_dilations,
            kernel_size=kernel_size,
        )
        self.flow = flow
        self.freeze_all_flow = freeze_all_flow
        if freeze_all_flow:
            for p in self.flow.parameters():
                p.requires_grad_(False)
            self.flow.eval()

    def train(self, mode: bool = True) -> "CosyVoice2Z128FlowBridge":
        super().train(mode)
        if self.freeze_all_flow:
            self.flow.eval()
        return self

    @classmethod
    def from_pretrained(
        cls,
        cv2_dir: str | Path,
        device: torch.device | str = "cuda:0",
        lat_mean: Optional[torch.Tensor] = None,
        lat_std: Optional[torch.Tensor] = None,
        freeze_all_flow: bool = True,
        pre_dilations: tuple[int, ...] = (1, 1),
        post_dilations: tuple[int, ...] = (1, 1),
        kernel_size: int = 3,
    ) -> "CosyVoice2Z128FlowBridge":
        cv2_dir = Path(cv2_dir)
        with open(cv2_dir / "cosyvoice2.yaml", encoding="utf-8") as f:
            configs = load_hyperpyyaml(f, overrides={"qwen_pretrain_path": str(cv2_dir / "CosyVoice-BlankEN")})
        flow = configs["flow"]
        flow.load_state_dict(torch.load(cv2_dir / "flow.pt", map_location="cpu", weights_only=True), strict=True)
        return cls(
            flow,
            lat_mean=lat_mean,
            lat_std=lat_std,
            freeze_all_flow=freeze_all_flow,
            pre_dilations=pre_dilations,
            post_dilations=post_dilations,
            kernel_size=kernel_size,
        ).to(device)

    @staticmethod
    def _masked_mse_cos(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        denom = mask.sum().clamp_min(1.0)
        mse = ((pred - target).pow(2).mean(dim=-1, keepdim=True) * mask).sum() / denom
        cos = F.cosine_similarity(pred.float(), target.float(), dim=-1, eps=1e-6).unsqueeze(-1)
        cos_loss = ((1.0 - cos) * mask).sum() / denom
        return mse, cos_loss

    def forward_loss(
        self,
        z128: torch.Tensor,       # [B, T_z, 128]
        z_len: torch.Tensor,      # [B]
        s3_tok: torch.Tensor,     # [B, T_tok] int64
        tok_len: torch.Tensor,    # [B]
        mel: torch.Tensor,        # [B, T_mel, 80]
        mel_len: torch.Tensor,    # [B]
        spk_emb: torch.Tensor,    # [B, 192]
        *,
        streaming: bool = True,
        tok_weight: float = 1.0,
        h_weight: float = 1.0,
        cfm_weight: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        device = z128.device
        eff_tok_len = torch.minimum(z_len * 2, tok_len).clamp_min(2)
        T_25 = int(eff_tok_len.max().item())
        s3_tok = s3_tok[:, :T_25].clamp(0, 6560)
        tok_mask = (~make_pad_mask(eff_tok_len, max_len=T_25)).unsqueeze(-1).to(device=device, dtype=z128.dtype)

        with torch.no_grad():
            tok_emb_gt = self.flow.input_embedding(s3_tok) * tok_mask
            h_gt, _ = self.flow.encoder(tok_emb_gt, eff_tok_len, streaming=streaming)
            h_gt = self.flow.encoder_proj(h_gt)  # [B, 2*T_25, 80]

        tok_emb_hat = self.adapter(z128)[:, :T_25, :] * tok_mask
        h_hat, _ = self.flow.encoder(tok_emb_hat, eff_tok_len, streaming=streaming)
        h_hat = self.flow.encoder_proj(h_hat)  # [B, 2*T_25, 80]

        eff_h_len = (eff_tok_len * 2).clamp_max(h_hat.shape[1])
        h_mask = (~make_pad_mask(eff_h_len, max_len=h_hat.shape[1])).unsqueeze(-1).to(device=device, dtype=h_hat.dtype)

        tok_mse, tok_cos = self._masked_mse_cos(tok_emb_hat, tok_emb_gt, tok_mask)
        h_mse, h_cos = self._masked_mse_cos(h_hat, h_gt, h_mask)
        loss_tok = tok_mse + 0.5 * tok_cos
        loss_h = h_mse + 0.5 * h_cos

        loss_cfm = torch.zeros((), device=device, dtype=torch.float32)
        if cfm_weight > 0.0:
            T_50 = min(h_hat.shape[1], mel.shape[1])
            eff_mel_len = torch.minimum(eff_h_len, mel_len).clamp_max(T_50)
            mel_sub = mel[:, :T_50, :]
            h_sub = h_hat[:, :T_50, :]
            with torch.no_grad():
                emb = self.flow.spk_embed_affine_layer(F.normalize(spk_emb.float(), dim=1).to(h_sub.dtype))
            conds = torch.zeros_like(mel_sub)
            for i, j in enumerate(eff_mel_len.tolist()):
                if torch.rand((), device=device).item() < 0.5:
                    continue
                idx = int(torch.randint(0, max(1, int(0.4 * j)), (1,), device=device).item())
                conds[i, :idx] = mel_sub[i, :idx]
            m_mask = (~make_pad_mask(eff_mel_len, max_len=T_50)).to(device=device, dtype=h_sub.dtype)
            loss_cfm, _ = self.flow.decoder.compute_loss(
                mel_sub.transpose(1, 2).contiguous(),
                m_mask.unsqueeze(1),
                h_sub.transpose(1, 2).contiguous(),
                emb,
                cond=conds.transpose(1, 2).contiguous(),
                streaming=streaming,
            )

        total = tok_weight * loss_tok + h_weight * loss_h + cfm_weight * loss_cfm
        return {
            "loss": total,
            "loss_tok": loss_tok.detach(),
            "loss_h": loss_h.detach(),
            "loss_cfm": loss_cfm.detach(),
            "tok_cos": (1.0 - tok_cos).detach(),
            "h_cos": (1.0 - h_cos).detach(),
        }

    @torch.inference_mode()
    def inference_oracle_s3(
        self,
        gen_s3_tok: torch.Tensor,
        prompt_s3_tok: torch.Tensor,
        prompt_mel: torch.Tensor,
        spk_emb: torch.Tensor,
        *,
        n_timesteps: int = 10,
        streaming: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.flow.spk_embed_affine_layer(F.normalize(spk_emb.float(), dim=1))
        lp_tok = min(prompt_s3_tok.shape[1], prompt_mel.shape[1] // 2)
        p_tok = prompt_s3_tok[:, :lp_tok].clamp(0, 6560)
        p_mel = prompt_mel[:, : lp_tok * 2, :]
        g_tok = gen_s3_tok.clamp(0, 6560)

        tok_cat = torch.cat([p_tok, g_tok], dim=1)
        tok_len = torch.tensor([tok_cat.shape[1]], device=tok_cat.device, dtype=torch.long)
        tok_emb = self.flow.input_embedding(tok_cat)
        h, _ = self.flow.encoder(tok_emb, tok_len, streaming=streaming)
        h = self.flow.encoder_proj(h)

        mel_len1 = p_mel.shape[1]
        mel_len2 = h.shape[1] - mel_len1
        conds = torch.zeros([1, mel_len1 + mel_len2, 80], device=h.device, dtype=h.dtype)
        conds[:, :mel_len1] = p_mel.to(h.dtype)
        conds = conds.transpose(1, 2).contiguous()

        mask = torch.ones((1, 1, mel_len1 + mel_len2), device=h.device, dtype=h.dtype)
        feat, _ = self.flow.decoder(
            mu=h.transpose(1, 2).contiguous(),
            mask=mask,
            spks=emb.to(h.dtype),
            cond=conds,
            n_timesteps=n_timesteps,
            streaming=streaming,
        )
        return feat[:, :, mel_len1:].float(), h.float()

    @torch.inference_mode()
    def inference_from_z128(
        self,
        gen_z128: torch.Tensor,
        prompt_mel: torch.Tensor,
        spk_emb: torch.Tensor,
        *,
        prompt_s3_tok: Optional[torch.Tensor] = None,
        prompt_z128: Optional[torch.Tensor] = None,
        n_timesteps: int = 10,
        streaming: bool = True,
    ) -> torch.Tensor:
        emb = self.flow.spk_embed_affine_layer(F.normalize(spk_emb.float(), dim=1))
        if prompt_s3_tok is not None:
            lp_tok = min(prompt_s3_tok.shape[1], prompt_mel.shape[1] // 2)
            p_emb = self.flow.input_embedding(prompt_s3_tok[:, :lp_tok].clamp(0, 6560))
            p_mel = prompt_mel[:, : lp_tok * 2, :]
            g_emb = self.adapter(gen_z128)
            tok_emb = torch.cat([p_emb, g_emb], dim=1)
        elif prompt_z128 is not None:
            lp_z = min(prompt_z128.shape[1], prompt_mel.shape[1] // 4)
            p_z = prompt_z128[:, :lp_z, :]
            p_mel = prompt_mel[:, : lp_z * 4, :]
            tok_emb = self.adapter(torch.cat([p_z, gen_z128], dim=1))
        else:
            raise ValueError("Must provide either prompt_s3_tok or prompt_z128")

        tok_len = torch.tensor([tok_emb.shape[1]], device=tok_emb.device, dtype=torch.long)
        h, _ = self.flow.encoder(tok_emb, tok_len, streaming=streaming)
        h = self.flow.encoder_proj(h)

        mel_len1 = p_mel.shape[1]
        mel_len2 = h.shape[1] - mel_len1
        conds = torch.zeros([1, mel_len1 + mel_len2, 80], device=h.device, dtype=h.dtype)
        conds[:, :mel_len1] = p_mel.to(h.dtype)
        conds = conds.transpose(1, 2).contiguous()

        mask = torch.ones((1, 1, mel_len1 + mel_len2), device=h.device, dtype=h.dtype)
        feat, _ = self.flow.decoder(
            mu=h.transpose(1, 2).contiguous(),
            mask=mask,
            spks=emb.to(h.dtype),
            cond=conds,
            n_timesteps=n_timesteps,
            streaming=streaming,
        )
        return feat[:, :, mel_len1:].float()
