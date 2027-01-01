"""Phase 1A-CV2Flow: Causal 2x Adapter (32d @ 12.5Hz -> 512d @ 25Hz) bridging into
pretrained CosyVoice2 CausalMaskedDiffWithXvec (flow.pt) + HiFTGenerator (hift.pt).

- Freezes flow.decoder (71.3M, 160k-hour pretrained Chunk-Causal CFM) & spk_embed_affine_layer
- Trains ONLY Z32ToFlow25HzAdapter + flow.encoder + flow.encoder_proj
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from hyperpyyaml import load_hyperpyyaml

from cosyvoice.utils.mask import make_pad_mask


class Z32ToFlow25HzAdapter(nn.Module):
    """Strictly causal 2x upsampler: [B, T_12.5hz, 32] -> [B, 2*T_12.5hz, 512]."""
    def __init__(self, in_dim: int = 32, out_dim: int = 512):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, out_dim)
        self.conv1 = nn.Conv1d(out_dim, out_dim, kernel_size=3)
        self.conv2 = nn.Conv1d(out_dim, out_dim, kernel_size=5)
        self.norm = nn.LayerNorm(out_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2),
            nn.SiLU(),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, z32: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z32).transpose(1, 2)             # [B, 512, T]
        h = F.silu(self.conv1(F.pad(h, (2, 0))))          # causal at 12.5Hz
        h = h.repeat_interleave(2, dim=-1)                # [B, 512, 2*T] @ 25Hz
        h = F.silu(self.conv2(F.pad(h, (4, 0))))          # causal at 25Hz
        h = h.transpose(1, 2)
        return self.norm(h + self.mlp(h))


class CosyVoice2Z32FlowBridge(nn.Module):
    def __init__(self, flow: nn.Module, freeze_decoder: bool = True):
        super().__init__()
        self.adapter = Z32ToFlow25HzAdapter(in_dim=32, out_dim=512)
        self.flow = flow
        # Unused discrete embedding frozen
        for p in self.flow.input_embedding.parameters():
            p.requires_grad_(False)
        if freeze_decoder:
            for p in self.flow.decoder.parameters():
                p.requires_grad_(False)
            for p in self.flow.spk_embed_affine_layer.parameters():
                p.requires_grad_(False)

    @classmethod
    def from_pretrained(cls, cv2_dir: str | Path, device: torch.device | str = "cuda:0", freeze_decoder: bool = True) -> "CosyVoice2Z32FlowBridge":
        cv2_dir = Path(cv2_dir)
        with open(cv2_dir / "cosyvoice2.yaml") as f:
            configs = load_hyperpyyaml(f, overrides={"qwen_pretrain_path": str(cv2_dir / "CosyVoice-BlankEN")})
        flow = configs["flow"]
        flow.load_state_dict(torch.load(cv2_dir / "flow.pt", map_location="cpu", weights_only=True), strict=True)
        return cls(flow, freeze_decoder=freeze_decoder).to(device)

    def forward_loss(
        self,
        z32: torch.Tensor,          # [B, T_z, 32]
        z32_len: torch.Tensor,      # [B]
        mel: torch.Tensor,          # [B, T_mel, 80] (T_mel == 4 * T_z)
        mel_len: torch.Tensor,      # [B]
        spk_emb: torch.Tensor,      # [B, 192]
        streaming: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = z32.device
        tok_len = z32_len * 2
        tok_mask = (~make_pad_mask(tok_len)).float().unsqueeze(-1).to(device)
        tok_emb = self.adapter(z32) * tok_mask  # [B, 2*T_z, 512]

        h, h_lengths = self.flow.encoder(tok_emb, tok_len, streaming=streaming)
        h = self.flow.encoder_proj(h)  # [B, T_mel, 80]

        # Align exact length with mel
        T_m = min(h.shape[1], mel.shape[1])
        h = h[:, :T_m, :]
        mel = mel[:, :T_m, :]
        eff_len = mel_len.clamp_max(T_m)

        emb = F.normalize(spk_emb.float(), dim=1)
        emb = self.flow.spk_embed_affine_layer(emb)

        conds = torch.zeros_like(mel)
        for i, j in enumerate(eff_len.tolist()):
            if torch.rand((), device=device).item() < 0.5:
                continue
            idx = int(torch.randint(0, max(1, int(0.4 * j)), (1,), device=device).item())
            conds[i, :idx] = mel[i, :idx]
        conds = conds.transpose(1, 2).contiguous()

        m_mask = (~make_pad_mask(eff_len)).to(h.dtype)
        cfm_loss, _ = self.flow.decoder.compute_loss(
            mel.transpose(1, 2).contiguous(),
            m_mask.unsqueeze(1),
            h.transpose(1, 2).contiguous(),
            emb,
            cond=conds,
            streaming=streaming,
        )
        # Auxiliary L1 loss so encoder_proj(encoder(adapter(z32))) stays in Mel space
        l1_mask = m_mask.unsqueeze(-1)
        mu_l1 = ((h - mel).abs() * l1_mask).sum() / (l1_mask.sum() * 80.0 + 1e-6)
        loss = cfm_loss + 0.25 * mu_l1
        return loss, cfm_loss.detach(), mu_l1.detach()

    @torch.inference_mode()
    def inference(
        self,
        gen_z32: torch.Tensor,     # [1, T_gz, 32]
        prompt_z32: torch.Tensor,  # [1, T_pz, 32]
        prompt_mel: torch.Tensor,  # [1, T_pm, 80]
        spk_emb: torch.Tensor,     # [1, 192]
        *,
        n_timesteps: int = 6,
        streaming: bool = True,
    ) -> torch.Tensor:
        """Returns generated target mel [1, 80, T_gm]."""
        emb = self.flow.spk_embed_affine_layer(F.normalize(spk_emb.float(), dim=1))
        z_cat = torch.cat([prompt_z32, gen_z32], dim=1)
        tok_len = torch.tensor([z_cat.shape[1] * 2], device=z_cat.device, dtype=torch.long)
        tok_emb = self.adapter(z_cat)
        h, _ = self.flow.encoder(tok_emb, tok_len, streaming=streaming)
        h = self.flow.encoder_proj(h)  # [1, T_total_mel, 80]

        mel_len1 = min(prompt_mel.shape[1], prompt_z32.shape[1] * 4)
        mel_len2 = h.shape[1] - mel_len1
        conds = torch.zeros([1, mel_len1 + mel_len2, 80], device=h.device, dtype=h.dtype)
        conds[:, :mel_len1] = prompt_mel[:, :mel_len1]
        conds = conds.transpose(1, 2).contiguous()

        mask = torch.ones((1, 1, mel_len1 + mel_len2), device=h.device, dtype=h.dtype)
        feat, _ = self.flow.decoder(
            mu=h.transpose(1, 2).contiguous(),
            mask=mask,
            spks=emb,
            cond=conds,
            n_timesteps=n_timesteps,
            streaming=streaming,
        )
        return feat[:, :, mel_len1:].float()
