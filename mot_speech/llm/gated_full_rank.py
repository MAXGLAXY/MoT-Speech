"""Stage 2a: CKA-Guided Modality-Gated Full-Rank Linear for L21-L23.

Motivation (empirically grounded):
  - Layers L0-L20: CKA(H_frozen, H_FT) stays 0.98-0.99 (nearly linearly isomorphic) -> keep low-rank LoRA.
  - Layers L21-L23: CKA collapses sharply (h[22]=0.4692, h[23]=0.4712, h[24]=0.2295) AND
    AEAM layer scan shows massive attention defocusing in L22 (+0.3764 ent) & L23 (+0.3193 ent)
    -> upgrade ONLY L21-L23 q/k/v/o + gate/up/down to Modality-Gated Full-Rank copies!

Strict Invariants:
  1. enabled=False -> returns self.base(x) directly -> BIT-IDENTICAL (0.000e+00 diff) to vanilla Qwen2.5!
  2. enabled=True, _token_mask=[B, T] -> Per-Segment isolation:
       mask==0 tokens run 100% through frozen self.base(x) (0.000e+00 prefix diff!)
       mask==1 tokens run through trainable full-rank self.speech_weight(x)!
  3. Zero extra FLOPs on AR speech generation steps!
  4. Lossless Step-0 warm-start from Exp-6d ep3: speech_weight = LoRALinear.merged_weight().
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.llm.mot_continuous_lm import ALL_LORA_TARGETS, ATTN_LORA_TARGETS, LoRALinear


class GatedFullRankLinear(nn.Module):
    """Drop-in replacement for LoRALinear holding frozen base + trainable full-rank speech copy."""

    def __init__(self, base: nn.Linear, init_speech_weight: torch.Tensor):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.speech_weight = nn.Parameter(init_speech_weight.detach().clone().to(dtype=base.weight.dtype))
        self.enabled: bool = True
        self._token_mask: torch.Tensor | None = None

    @classmethod
    def from_lora(cls, lora_mod: LoRALinear) -> "GatedFullRankLinear":
        return cls(lora_mod.base, lora_mod.merged_weight())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self.base(x)
        w = self.speech_weight.to(dtype=x.dtype)
        b = self.base.bias.to(dtype=x.dtype) if self.base.bias is not None else None
        if self._token_mask is None:
            return F.linear(x, w, b)
        # Per-Segment mask: 0=frozen base (strictly untouched), 1=trainable full-rank speech_weight
        m = self._token_mask.to(device=x.device, dtype=torch.bool).unsqueeze(-1)
        # Fast paths when entire batch is all-off or all-on
        if not m.any():
            return self.base(x)
        if m.all():
            return F.linear(x, w, b)
        out_base = self.base(x)
        out_speech = F.linear(x, w, b)
        return torch.where(m, out_speech.to(dtype=out_base.dtype), out_base)

    def merged_weight(self) -> torch.Tensor:
        return self.speech_weight.detach()


def upgrade_mot_to_gated_fullrank(
    model,
    fullrank_layers: tuple[int, ...] = (21, 22, 23),
    targets: tuple[str, ...] = ALL_LORA_TARGETS,
) -> dict[str, int]:
    """Replace LoRALinear on `fullrank_layers` with GatedFullRankLinear warm-started from merged weights."""
    layer_set = set(int(x) for x in fullrank_layers)
    n_replaced = 0
    new_modules = []

    for l_idx in sorted(layer_set):
        layer = model.text_decoder.layers[l_idx]
        for proj_name in targets:
            parent = layer.self_attn if proj_name in ATTN_LORA_TARGETS else layer.mlp
            mod = getattr(parent, proj_name)
            if isinstance(mod, LoRALinear):
                gfr = GatedFullRankLinear.from_lora(mod)
                setattr(parent, proj_name, gfr)
                n_replaced += 1
            elif isinstance(mod, GatedFullRankLinear):
                pass
            elif isinstance(mod, nn.Linear):
                gfr = GatedFullRankLinear(mod, mod.weight.data)
                setattr(parent, proj_name, gfr)
                n_replaced += 1
            else:
                raise TypeError(f"Unexpected module at L{l_idx}.{proj_name}: {type(mod)}")

    # Rebuild model._text_lora_modules preserving order across all layers
    for l_idx in range(len(model.text_decoder.layers)):
        layer = model.text_decoder.layers[l_idx]
        for proj_name in targets:
            parent = layer.self_attn if proj_name in ATTN_LORA_TARGETS else layer.mlp
            mod = getattr(parent, proj_name, None)
            if isinstance(mod, (LoRALinear, GatedFullRankLinear)):
                new_modules.append(mod)
    model._text_lora_modules = new_modules
    model.has_text_lora = len(new_modules) > 0
    model.fullrank_layers = tuple(sorted(layer_set))

    n_fr = sum(m.speech_weight.numel() for m in new_modules if isinstance(m, GatedFullRankLinear))
    n_lr = sum(m.lora_A.numel() + m.lora_B.numel() for m in new_modules if isinstance(m, LoRALinear))
    return {"replaced": n_replaced, "fullrank_params": n_fr, "lora_params": n_lr, "total_gated_params": n_fr + n_lr}


def load_stage2a_lm_from_ckpt(ckpt_path: str | Path, model_dir: str | Path, device: torch.device):
    """Load a Stage 2a Gated Full-Rank checkpoint cleanly (handles extra speech_weight keys)."""
    pkg = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    fr_layers = tuple(int(x) for x in pkg.get("fullrank_layers", (21, 22, 23)))
    cfg_dict = dict(pkg["config"])
    from mot_speech.llm.mot_continuous_lm import MoTContinuousConfig, load_pretrained_mot_continuous_lm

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
    upgrade_mot_to_gated_fullrank(model, fullrank_layers=fr_layers, targets=cfg.text_lora_targets)
    missing, unexpected = model.load_state_dict(pkg["model"], strict=False)
    real_missing = [k for k in missing if not k.startswith("text_decoder.") or "speech_weight" in k or "lora_" in k]
    assert len(real_missing) == 0 and len(unexpected) == 0, f"missing={real_missing[:5]} unexpected={unexpected[:5]}"
    return model.to(device).eval(), tok
