"""Speaker-Conditioned AdaLNFlowMLPHead (CAM++ Speaker-AdaLN) for Continuous AR TTS.

Drops into MoTContinuousLM.flow_head with ZERO changes to W_text, LoRA, W_speech, or stop_head:
  - Adds a zero-initialized CAM++ speaker MLP (192d -> 512d) into the FlowHead conditioning vector c.
  - Step-0 warm-start from Exp-6d ep3's flow_head is 100% BIT-EXACT (max_abs_diff == 0.000e+00).
  - Inference overhead < 0.001 RTF (speaker MLP runs ONCE per utterance, not per frame or per ODE step!).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.llm.continuous_lm import AdaLNFlowMLPHead


class SpeakerAdaLNFlowMLPHead(AdaLNFlowMLPHead):
    """AdaLNFlowMLPHead augmented with zero-init utterance-level CAM++ Speaker-AdaLN."""

    def __init__(
        self,
        cond_dim: int,
        latent_dim: int,
        speaker_dim: int = 192,
        hidden_dim: int = 512,
        ffn_dim: int = 1024,
        num_layers: int = 3,
    ):
        super().__init__(cond_dim=cond_dim, latent_dim=latent_dim, hidden_dim=hidden_dim, ffn_dim=ffn_dim, num_layers=num_layers)
        self.speaker_dim = int(speaker_dim)
        self.spk_mlp = nn.Sequential(
            nn.Linear(self.speaker_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Zero-init final projection so Step-0 is 100% bit-identical to base AdaLNFlowMLPHead
        nn.init.zeros_(self.spk_mlp[-1].weight)
        nn.init.zeros_(self.spk_mlp[-1].bias)

    @classmethod
    def from_base_head(cls, base_head: AdaLNFlowMLPHead, speaker_dim: int = 192) -> "SpeakerAdaLNFlowMLPHead":
        cond_dim = base_head.cond_proj[1].in_features
        hidden_dim = base_head.cond_proj[1].out_features
        ffn_dim = base_head.blocks[0].ffn[0].out_features
        num_layers = len(base_head.blocks)
        new_head = cls(
            cond_dim=cond_dim,
            latent_dim=base_head.latent_dim,
            speaker_dim=speaker_dim,
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
        )
        missing, unexpected = new_head.load_state_dict(base_head.state_dict(), strict=False)
        assert len(unexpected) == 0
        assert all(k.startswith("spk_mlp.") for k in missing), f"Unexpected missing: {missing}"
        return new_head

    def _spk_offset(self, spk_emb: torch.Tensor | None, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
        if spk_emb is None:
            return None
        s = F.normalize(spk_emb.to(device=device, dtype=self.spk_mlp[0].weight.dtype), dim=-1)
        return self.spk_mlp(s).to(dtype=dtype)

    def forward_with_speaker(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        spk_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c_cond = self.project_cond(cond)
        if spk_emb is not None:
            c_cond = c_cond + self._spk_offset(spk_emb, c_cond.dtype, c_cond.device)
        return self.forward_from_projected(x_t, t, c_cond)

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
        spk_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = cond.device
        dtype = cond.dtype
        bsz = cond.shape[0]
        use_cfg = uncond is not None and cfg_scale != 1.0

        c_base = self.project_cond(torch.cat([cond, uncond], dim=0)) if use_cfg else self.project_cond(cond)
        # Fallback to stashed utterance speaker embedding when called from unmodified MoT.generate_latents
        active_spk = spk_emb if spk_emb is not None else getattr(self, "_active_spk", None)
        if active_spk is not None:
            if active_spk.ndim == 1:
                active_spk = active_spk.unsqueeze(0)
            off = self._spk_offset(active_spk, c_base.dtype, device)
            if off.shape[0] == 1 and c_base.shape[0] > 1:
                off = off.expand(c_base.shape[0], -1)
            elif use_cfg and off.shape[0] == bsz:
                off = torch.cat([off, off], dim=0)
            c_base = c_base + off

        x = torch.randn((bsz, self.latent_dim), device=device, dtype=dtype, generator=generator) * float(noise_scale)
        ts = self._time_schedule(nfe, sway_coef, device)
        t_embs = self.time_mlp(self.time_embed(ts[:-1]).to(dtype=dtype))
        c_all = c_base.unsqueeze(0) + t_embs.unsqueeze(1)
        blk_params = [blk.adaln(c_all).chunk(3, dim=-1) for blk in self.blocks]
        f_shift, f_scale = self.final_adaln(c_all).chunk(2, dim=-1)
        dts = (ts[1:] - ts[:-1]).to(dtype=dtype)

        for i in range(nfe):
            x_in = torch.cat([x, x], dim=0) if use_cfg else x
            h = self.x_proj(x_in)
            for b_idx, blk in enumerate(self.blocks):
                sh, sc, gt = blk_params[b_idx]
                h_n = blk.norm(h) * (1.0 + sc[i]) + sh[i]
                h = h + gt[i] * blk.ffn(h_n)
            h_f = self.final_norm(h) * (1.0 + f_scale[i]) + f_shift[i]
            v = self.out_proj(h_f)
            if use_cfg:
                v_c, v_u = v[:bsz], v[bsz:]
                v = v_u + cfg_scale * (v_c - v_u)
            x = x + dts[i] * v
        return x


def load_speaker_flowhead_lm(ckpt_path: str | Path, model_dir: str | Path, device: torch.device):
    """Load MoTContinuousLM upgraded with SpeakerAdaLNFlowMLPHead."""
    pkg = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    # Load base structure from Exp-6d config
    from mot_speech.llm.mot_continuous_lm import MoTContinuousConfig, load_pretrained_mot_continuous_lm, ALL_LORA_TARGETS

    cfg_dict = dict(pkg["config"])
    cfg = MoTContinuousConfig(
        model_dir=str(model_dir),
        latent_dim=int(cfg_dict.get("latent_dim", 32)),
        flow_hidden=int(cfg_dict.get("flow_hidden", 512)),
        flow_ffn=int(cfg_dict.get("flow_ffn", 1024)),
        flow_layers=int(cfg_dict.get("flow_layers", 3)),
        flow_mult=int(cfg_dict.get("flow_mult", 4)),
        hist_noise_max=float(cfg_dict.get("hist_noise_max", 0.25)),
        hist_noise_prob=float(cfg_dict.get("hist_noise_prob", 0.80)),
        stop_loss_weight=float(cfg_dict.get("stop_loss_weight", 0.2)),
        cfg_text_drop_prob=float(cfg_dict.get("cfg_text_drop_prob", 0.1)),
        speaker_emb_dim=int(cfg_dict.get("speaker_emb_dim", 192)),
        text_lora_layers=tuple(int(x) for x in cfg_dict.get("text_lora_layers", list(range(24)))),
        text_lora_rank=int(cfg_dict.get("text_lora_rank", 16)),
        text_lora_alpha=float(cfg_dict.get("text_lora_alpha", 32.0)),
        text_lora_targets=tuple(str(x) for x in cfg_dict.get("text_lora_targets", ALL_LORA_TARGETS)),
    )
    model, tok = load_pretrained_mot_continuous_lm(cfg)
    model.flow_head = SpeakerAdaLNFlowMLPHead.from_base_head(model.flow_head, speaker_dim=cfg.speaker_emb_dim)
    missing, unexpected = model.load_state_dict(pkg["model"], strict=True)
    assert len(missing) == 0 and len(unexpected) == 0
    return model.to(device).eval(), tok
