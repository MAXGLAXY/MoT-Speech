"""Phase 0b / Exp-5 / Exp-6 MoTContinuousLM (Frozen W_text + Trainable W_speech + optional Adapters/LoRA).

Supports:
  - Plain MoT: W_text 100% physically frozen (logits_max_abs_diff = 0.0)
  - Exp-5: Speech-Only Nonlinear KV Adapter (kv_adapter_layers)
  - Exp-6: Low-rank LoRA on W_text self-attn q/k/v (text_lora_layers, text_lora_rank, text_lora_alpha)
      * Base W_text weights stay frozen; only lora_A / lora_B are trainable (B zero-initialized)
      * Enables exact Pareto frontier measurement: WER vs text forgetting (PPL / ARC / HS)
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM, Qwen2Model
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from mot_speech.llm.continuous_lm import AdaLNFlowMLPHead, RMSNorm
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair


@dataclass
class MoTContinuousConfig:
    model_dir: str = "../pretrained_models/Qwen2.5-0.5B-Instruct"
    attn_implementation: str = "sdpa"
    latent_dim: int = 32
    frame_hidden: int = 256
    flow_hidden: int = 512
    flow_ffn: int = 1024
    flow_layers: int = 3
    flow_mult: int = 4
    sigma_min: float = 1e-4
    hist_noise_max: float = 0.25
    hist_noise_prob: float = 0.80
    hist_mask_prob: float = 0.0
    stop_loss_weight: float = 0.2
    cfg_text_drop_prob: float = 0.1
    speaker_emb_dim: int = 192
    speaker_dropout: float = 0.1
    speaker_noise_std: float = 0.02
    kv_adapter_layers: tuple[int, ...] = ()
    kv_adapter_hidden: int = 128
    text_lora_layers: tuple[int, ...] = ()
    text_lora_rank: int = 16
    text_lora_alpha: float = 32.0
    text_lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj")
    text_embed_lora_rank: int = 0
    text_embed_lora_alpha: float = 32.0
    flow_head_type: str = "adaln"
    flow_cos_weight: float = 0.0
    tla_target_dim: int = 0
    tla_loss_weight: float = 0.0
    freeze_lm: bool = False


class SpeechOnlyKVAdapter(nn.Module):
    """Zero-initialized nonlinear residual adapter: RMSNorm(H_text[l]) -> (delta_K, delta_V)."""

    def __init__(self, hidden_size: int, kv_dim: int, bottleneck: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, 2 * kv_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dk, dv = self.net(h_norm).chunk(2, dim=-1)
        return dk, dv


ATTN_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_LORA_TARGETS = ("gate_proj", "up_proj", "down_proj")
ALL_LORA_TARGETS = ATTN_LORA_TARGETS + MLP_LORA_TARGETS


class LoRALinear(nn.Module):
    """Zero-init Modality-Gated LoRA wrapper around a frozen nn.Linear (no external PEFT dependency).

    Supports:
      - enabled=False -> returns self.base(x) directly (bit-identical 0.0 diff to base LLM)
      - enabled=True, _token_mask=None -> full-sequence LoRA-on
      - enabled=True, _token_mask=[B, T] -> Per-Segment Modality-Gated LoRA (0=off, 1=on per token)
    """

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.enabled: bool = True
        self._token_mask: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.scaling
        if self._token_mask is not None:
            delta = delta * self._token_mask.to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
        return out + delta.to(dtype=out.dtype)

    def merged_weight(self) -> torch.Tensor:
        w = self.base.weight.float() + (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        return w.to(dtype=self.base.weight.dtype)


class LoRAEmbedding(nn.Module):
    """Zero-init Modality-Gated LoRA wrapper around a frozen nn.Embedding (OFF -> bit-identical base)."""

    def __init__(self, base: nn.Embedding, rank: int = 32, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(max(1, self.rank))
        self.lora_A = nn.Parameter(torch.empty(base.num_embeddings, self.rank, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.rank, base.embedding_dim, dtype=base.weight.dtype))
        nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
        self.enabled: bool = True
        self._token_mask: torch.Tensor | None = None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.base(input_ids)
        if not self.enabled:
            return out
        a_tok = F.embedding(input_ids, self.lora_A)
        delta = (a_tok @ self.lora_B) * self.scaling
        if self._token_mask is not None:
            delta = delta * self._token_mask.to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
        return out + delta.to(dtype=out.dtype)

    def merged_weight(self) -> torch.Tensor:
        w = self.base.weight.float() + (self.lora_A.float() @ self.lora_B.float()) * self.scaling
        return w.to(dtype=self.base.weight.dtype)


class MoTContinuousLM(nn.Module):
    """Dual-stack MoT ContinuousSpeechLM: frozen W_text + trainable W_speech (+ optional KV adapters / LoRA)."""

    def __init__(self, text_qwen: Qwen2Model, speech_qwen: Qwen2Model, cfg: MoTContinuousConfig, emb_rms: float = 0.015):
        super().__init__()
        self.cfg = cfg
        self.text_decoder = text_qwen
        self.speech_decoder = speech_qwen
        for p in self.text_decoder.parameters():
            p.requires_grad_(False)
        self.text_decoder.eval()

        # Optional Modality-Gated LoRA on selected W_text layers & targets (self_attn + mlp)
        embed_rank = int(getattr(cfg, "text_embed_lora_rank", 0))
        self.has_text_lora = (len(cfg.text_lora_layers) > 0 and len(cfg.text_lora_targets) > 0) or embed_rank > 0
        self._text_lora_modules: list[LoRALinear | LoRAEmbedding] = []
        if embed_rank > 0:
            emb_mod = self.text_decoder.embed_tokens
            if not isinstance(emb_mod, LoRAEmbedding):
                wrapped_emb = LoRAEmbedding(emb_mod, rank=embed_rank, alpha=float(getattr(cfg, "text_embed_lora_alpha", 32.0)))
                self.text_decoder.embed_tokens = wrapped_emb
                self._text_lora_modules.append(wrapped_emb)
            else:
                self._text_lora_modules.append(emb_mod)
        for t_name in cfg.text_lora_targets:
            if t_name not in ALL_LORA_TARGETS:
                raise ValueError(f"Unsupported text_lora_target={t_name!r}; allowed={ALL_LORA_TARGETS}")
        for l_idx in cfg.text_lora_layers:
            layer = self.text_decoder.layers[int(l_idx)]
            for proj_name in cfg.text_lora_targets:
                parent = layer.self_attn if proj_name in ATTN_LORA_TARGETS else layer.mlp
                base_lin = getattr(parent, proj_name)
                if not isinstance(base_lin, LoRALinear):
                    wrapped = LoRALinear(base_lin, rank=cfg.text_lora_rank, alpha=cfg.text_lora_alpha)
                    setattr(parent, proj_name, wrapped)
                    self._text_lora_modules.append(wrapped)
                else:
                    self._text_lora_modules.append(base_lin)

        hidden = speech_qwen.config.hidden_size
        self.num_kv_heads = speech_qwen.config.num_key_value_heads
        self.head_dim = hidden // speech_qwen.config.num_attention_heads
        self.kv_dim = self.num_kv_heads * self.head_dim

        self.kv_adapters = nn.ModuleDict()
        for l_idx in cfg.kv_adapter_layers:
            self.kv_adapters[str(int(l_idx))] = SpeechOnlyKVAdapter(
                hidden_size=hidden, kv_dim=self.kv_dim, bottleneck=cfg.kv_adapter_hidden,
            )

        self.start_speech = nn.Parameter(torch.randn(1, hidden) * float(emb_rms))

        self.register_buffer("z_mean", torch.zeros(cfg.latent_dim))
        self.register_buffer("z_std", torch.ones(cfg.latent_dim))

        self.frame_in = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.frame_hidden),
            nn.SiLU(),
            nn.Linear(cfg.frame_hidden, hidden),
        )
        self.speech_norm = RMSNorm(hidden)
        with torch.no_grad():
            self.speech_norm.weight.fill_(float(emb_rms))

        if cfg.speaker_emb_dim > 0:
            self.speaker_prefix_mlp = nn.Sequential(
                nn.Linear(cfg.speaker_emb_dim, min(512, hidden)),
                nn.SiLU(),
                nn.Linear(min(512, hidden), hidden),
            )
            with torch.no_grad():
                self.speaker_prefix_mlp[-1].weight.mul_(0.05)
                self.speaker_prefix_mlp[-1].bias.zero_()
        else:
            self.speaker_prefix_mlp = None

        self.stop_head = nn.Linear(hidden, 1)
        if getattr(cfg, "flow_head_type", "adaln") == "prompt_xattn":
            from mot_speech.llm.prompt_flow_head import PromptCrossAttnFlowHead
            self.flow_head = PromptCrossAttnFlowHead(
                cond_dim=hidden,
                latent_dim=cfg.latent_dim,
                hidden_dim=cfg.flow_hidden,
                ffn_dim=cfg.flow_ffn,
                num_layers=cfg.flow_layers,
                tla_target_dim=int(getattr(cfg, "tla_target_dim", 0)),
            )
        else:
            self.flow_head = AdaLNFlowMLPHead(
                cond_dim=hidden,
                latent_dim=cfg.latent_dim,
                hidden_dim=cfg.flow_hidden,
                ffn_dim=cfg.flow_ffn,
                num_layers=cfg.flow_layers,
            )

    def train(self, mode: bool = True):
        super().train(mode)
        self.text_decoder.eval()
        if getattr(self.cfg, "freeze_lm", False):
            self.speech_decoder.eval()
        return self

    def set_text_lora_enabled(self, enabled: bool) -> None:
        for m in self._text_lora_modules:
            m.enabled = bool(enabled)

    def set_text_lora_token_mask(self, token_mask: torch.Tensor | None) -> None:
        for m in self._text_lora_modules:
            m._token_mask = token_mask

    @contextmanager
    def text_lora_context(self, enabled: bool = True, token_mask: torch.Tensor | None = None):
        prev_enabled = [m.enabled for m in self._text_lora_modules]
        prev_masks = [m._token_mask for m in self._text_lora_modules]
        try:
            self.set_text_lora_enabled(enabled)
            self.set_text_lora_token_mask(token_mask)
            yield
        finally:
            for m, en, mk in zip(self._text_lora_modules, prev_enabled, prev_masks):
                m.enabled = en
                m._token_mask = mk

    def forward_text_only(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        *,
        use_text_lora: bool = False,
        token_lora_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ):
        """Run W_text directly with explicit Modality-Gated LoRA switch (default OFF -> bit-exact base LLM)."""
        with self.text_lora_context(enabled=use_text_lora, token_mask=token_lora_mask):
            return self.text_decoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
            )

    def set_latent_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.z_mean.copy_(mean.float())
        self.z_std.copy_(std.float().clamp_min(1e-3))

    def norm_z(self, z: torch.Tensor) -> torch.Tensor:
        return (z.float() - self.z_mean) / self.z_std

    def denorm_z(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm.float() * self.z_std + self.z_mean

    def embed_latents(self, z_norm: torch.Tensor) -> torch.Tensor:
        return self.speech_norm(self.frame_in(z_norm.to(dtype=self.frame_in[0].weight.dtype)))

    def _prepare_spk(self, speaker_emb: torch.Tensor | None, bsz: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if self.cfg.speaker_emb_dim <= 0:
            return None
        if speaker_emb is None:
            return torch.zeros((bsz, self.cfg.speaker_emb_dim), device=device, dtype=dtype)
        spk = speaker_emb.to(device=device, dtype=torch.float32)
        if spk.ndim == 1:
            spk = spk.unsqueeze(0)
        if spk.shape[0] == 1 and bsz > 1:
            spk = spk.expand(bsz, -1)
        spk = F.normalize(spk, dim=-1)
        if self.training:
            if self.cfg.speaker_noise_std > 0:
                spk = spk + self.cfg.speaker_noise_std * torch.randn_like(spk)
            if self.cfg.speaker_dropout > 0:
                drop = torch.rand(spk.shape[0], device=device) < self.cfg.speaker_dropout
                if drop.any():
                    spk = torch.where(drop[:, None], torch.zeros_like(spk), spk)
        return spk.to(dtype=dtype)

    def _encode_text_kv_left_padded(
        self,
        text_ids_list: tuple[torch.Tensor, ...],
        text_lora_masks: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[DynamicCache, torch.Tensor, torch.Tensor]:
        """Run W_text with left-padding; supports Per-Segment Modality-Gated LoRA via text_lora_masks."""
        device = self.start_speech.device
        bsz = len(text_ids_list)
        text_lengths = torch.tensor([int(t.numel()) for t in text_ids_list], device=device, dtype=torch.long)
        max_t = int(text_lengths.max().item())

        pad_id = int(self.text_decoder.config.bos_token_id or 151643)
        padded_ids = torch.full((bsz, max_t), pad_id, device=device, dtype=torch.long)
        text_mask = torch.zeros((bsz, max_t), device=device, dtype=torch.long)
        padded_lora_mask: torch.Tensor | None = None
        if text_lora_masks is not None:
            padded_lora_mask = torch.zeros((bsz, max_t), device=device, dtype=torch.float32)
        for i, t_ids in enumerate(text_ids_list):
            lt = int(t_ids.numel())
            if lt > 0:
                padded_ids[i, max_t - lt:] = t_ids
                text_mask[i, max_t - lt:] = 1
                if padded_lora_mask is not None and text_lora_masks[i] is not None:
                    padded_lora_mask[i, max_t - lt:] = text_lora_masks[i].to(device=device, dtype=torch.float32)
        pos_ids = (text_mask.cumsum(dim=-1) - 1).clamp_min(0)

        has_adapters = len(self.kv_adapters) > 0
        need_text_grad = (
            torch.is_grad_enabled()
            and self.training
            and self.has_text_lora
            and any(m.lora_A.requires_grad or m.lora_B.requires_grad for m in self._text_lora_modules)
        )
        ctx = self.text_lora_context(enabled=True, token_mask=padded_lora_mask) if padded_lora_mask is not None else self.text_lora_context(enabled=True, token_mask=None)
        with torch.set_grad_enabled(need_text_grad), ctx:
            out = self.text_decoder(
                input_ids=padded_ids,
                attention_mask=text_mask,
                position_ids=pos_ids,
                output_hidden_states=has_adapters,
                use_cache=True,
            )
            kv = out.past_key_values

        if has_adapters:
            with torch.no_grad():
                cos, sin = self.text_decoder.rotary_emb(kv.key_cache[0], pos_ids)
            for l_str, adapter in self.kv_adapters.items():
                l_idx = int(l_str)
                with torch.no_grad():
                    h_norm = self.text_decoder.layers[l_idx].input_layernorm(out.hidden_states[l_idx]).detach()
                ad_dtype = adapter.net[0].weight.dtype
                dk, dv = adapter(h_norm.to(dtype=ad_dtype))
                dk = dk.view(bsz, max_t, self.num_kv_heads, self.head_dim).transpose(1, 2)
                dv = dv.view(bsz, max_t, self.num_kv_heads, self.head_dim).transpose(1, 2)
                _, dk_rope = apply_rotary_pos_emb(dk, dk, cos.to(dtype=dk.dtype), sin.to(dtype=dk.dtype))
                k_base = kv.key_cache[l_idx] if need_text_grad else kv.key_cache[l_idx].detach()
                v_base = kv.value_cache[l_idx] if need_text_grad else kv.value_cache[l_idx].detach()
                kv.key_cache[l_idx] = k_base + dk_rope.to(dtype=k_base.dtype)
                kv.value_cache[l_idx] = v_base + dv.to(dtype=v_base.dtype)

        return kv, text_mask, text_lengths

    def _build_speech_prefix(self, prompt_z_norm: torch.Tensor, speaker_emb: torch.Tensor | None) -> torch.Tensor:
        dtype = self.start_speech.dtype
        parts = [self.start_speech]
        if self.speaker_prefix_mlp is not None:
            spk_in = (
                self.start_speech.new_zeros((1, self.cfg.speaker_emb_dim))
                if speaker_emb is None
                else speaker_emb.view(1, -1).to(device=self.start_speech.device, dtype=dtype)
            )
            parts.append(self.speaker_prefix_mlp(spk_in).to(dtype=dtype))
        parts.append(self.embed_latents(prompt_z_norm).to(dtype=dtype))
        return torch.cat(parts, dim=0)

    def frame_conditions(
        self,
        cond_text_ids: tuple[torch.Tensor, ...],
        uncond_text_ids: tuple[torch.Tensor, ...],
        prompt_z: torch.Tensor,
        prompt_lengths: torch.Tensor,
        target_z: torch.Tensor,
        target_lengths: torch.Tensor,
        *,
        speaker_emb: torch.Tensor | None = None,
        drop_text_flags: list[bool] | None = None,
        apply_hist_noise: bool = True,
        cond_lora_masks: tuple[torch.Tensor, ...] | None = None,
        uncond_lora_masks: tuple[torch.Tensor, ...] | None = None,
        return_attentions: bool = False,
    ) -> dict:
        device = prompt_z.device
        bsz = len(cond_text_ids)
        chosen_text = tuple(
            uncond_text_ids[i] if (drop_text_flags is not None and drop_text_flags[i]) else cond_text_ids[i]
            for i in range(bsz)
        )
        chosen_masks = None
        if cond_lora_masks is not None and uncond_lora_masks is not None:
            chosen_masks = tuple(
                uncond_lora_masks[i] if (drop_text_flags is not None and drop_text_flags[i]) else cond_lora_masks[i]
                for i in range(bsz)
            )
        text_kv, text_mask, text_lengths = self._encode_text_kv_left_padded(chosen_text, text_lora_masks=chosen_masks)
        max_t = text_mask.shape[1]

        spk_batch = self._prepare_spk(speaker_emb, bsz, device, self.start_speech.dtype)
        speech_seqs, sp_prefix_lens, targets_norm, p_norms, f_bidx = [], [], [], [], []
        for i in range(bsz):
            p_len = int(prompt_lengths[i])
            t_len = int(target_lengths[i])
            spk_i = spk_batch[i] if spk_batch is not None else None
            p_norm = self.norm_z(prompt_z[i, :p_len])
            t_norm = self.norm_z(target_z[i, :t_len])

            sp_prefix = self._build_speech_prefix(p_norm, spk_i)
            t_in = t_norm
            if self.training and apply_hist_noise:
                if self.cfg.hist_noise_max > 0 and torch.rand((), device=device).item() < self.cfg.hist_noise_prob:
                    sigma = torch.rand((), device=device).item() * self.cfg.hist_noise_max
                    t_in = t_in + sigma * torch.randn_like(t_in)
                if getattr(self.cfg, "hist_mask_prob", 0.0) > 0:
                    keep = (torch.rand(t_in.shape[0], 1, device=device) >= self.cfg.hist_mask_prob).to(t_in.dtype)
                    t_in = t_in * keep

            sp_prefix_lens.append(len(sp_prefix))
            speech_seqs.append(torch.cat((sp_prefix, self.embed_latents(t_in).to(dtype=sp_prefix.dtype)), dim=0))
            targets_norm.append(t_norm)
            p_norms.append(p_norm)
            f_bidx.append(torch.full((t_len,), i, device=device, dtype=torch.long))

        speech_inputs = pad_sequence(speech_seqs, batch_first=True)
        max_s = speech_inputs.shape[1]
        s_lens = torch.tensor([len(s) for s in speech_seqs], device=device, dtype=torch.long)
        speech_mask = torch.arange(max_s, device=device)[None, :] < s_lens[:, None]
        full_mask = torch.cat((text_mask, speech_mask.long()), dim=1)

        s_offsets = torch.arange(max_s, device=device, dtype=torch.long)[None, :]
        speech_pos_ids = text_lengths[:, None] + s_offsets
        cache_pos = torch.arange(max_t, max_t + max_s, device=device, dtype=torch.long)

        sp_dec_out = self.speech_decoder(
            inputs_embeds=speech_inputs,
            attention_mask=full_mask,
            position_ids=speech_pos_ids,
            past_key_values=text_kv,
            cache_position=cache_pos,
            output_attentions=return_attentions,
            use_cache=True,
        )
        hidden = sp_dec_out.last_hidden_state

        frames, continue_states, stop_states = [], [], []
        for i, (splen, t_norm) in enumerate(zip(sp_prefix_lens, targets_norm)):
            t_len = len(t_norm)
            states = hidden[i, splen - 1:splen + t_len]
            frames.append(states[:-1])
            continue_states.append(states[:-1])
            stop_states.append(states[-1])

        max_lp = max(p.shape[0] for p in p_norms)
        p_pad = torch.zeros(bsz, max_lp, p_norms[0].shape[-1], device=device, dtype=p_norms[0].dtype)
        p_mask = torch.zeros(bsz, max_lp, device=device, dtype=torch.bool)
        for i, pn in enumerate(p_norms):
            p_pad[i, :pn.shape[0]] = pn
            p_mask[i, :pn.shape[0]] = True
        ret = {
            "condition": torch.cat(frames, dim=0),
            "continue_states": torch.cat(continue_states, dim=0),
            "stop_states": torch.stack(stop_states, dim=0),
            "targets_norm": torch.cat(targets_norm, dim=0),
            "target_frames": sum(len(t) for t in targets_norm),
            "prompt_z_norm": p_pad,
            "prompt_mask": p_mask,
            "frame_batch_idx": torch.cat(f_bidx, dim=0),
        }
        if return_attentions:
            ret["attentions"] = sp_dec_out.attentions
            ret["max_t"] = max_t
            ret["sp_prefix_lens"] = sp_prefix_lens
        return ret

    def forward(
        self,
        cond_text_ids: tuple[torch.Tensor, ...],
        uncond_text_ids: tuple[torch.Tensor, ...],
        prompt_z: torch.Tensor,
        prompt_lengths: torch.Tensor,
        target_z: torch.Tensor,
        target_lengths: torch.Tensor,
        *,
        speaker_emb: torch.Tensor | None = None,
        apply_hist_noise: bool = True,
        cond_lora_masks: tuple[torch.Tensor, ...] | None = None,
        uncond_lora_masks: tuple[torch.Tensor, ...] | None = None,
        return_attentions: bool = False,
    ) -> dict:
        bsz = len(cond_text_ids)
        drop_text_flags = None
        if self.training and self.cfg.cfg_text_drop_prob > 0:
            drop_text_flags = (torch.rand(bsz) < self.cfg.cfg_text_drop_prob).tolist()

        if getattr(self.cfg, "freeze_lm", False):
            with torch.no_grad():
                ex = self.frame_conditions(
                    cond_text_ids, uncond_text_ids, prompt_z, prompt_lengths, target_z, target_lengths,
                    speaker_emb=speaker_emb, drop_text_flags=drop_text_flags, apply_hist_noise=apply_hist_noise,
                    cond_lora_masks=cond_lora_masks, uncond_lora_masks=uncond_lora_masks,
                    return_attentions=return_attentions,
                )
        else:
            ex = self.frame_conditions(
                cond_text_ids, uncond_text_ids, prompt_z, prompt_lengths, target_z, target_lengths,
                speaker_emb=speaker_emb, drop_text_flags=drop_text_flags, apply_hist_noise=apply_hist_noise,
                cond_lora_masks=cond_lora_masks, uncond_lora_masks=uncond_lora_masks,
                return_attentions=return_attentions,
            )
        cond = ex["condition"]
        x_1 = ex["targets_norm"]
        n_frames = x_1.shape[0]
        use_px = hasattr(self.flow_head, "encode_prompt_kv")
        if use_px:
            kp_b, vp_b, pm_b = self.flow_head.encode_prompt_kv(
                ex["prompt_z_norm"].to(dtype=cond.dtype), ex["prompt_mask"]
            )
            fidx = ex["frame_batch_idx"]
            kp_f, vp_f, pm_f = kp_b[fidx], vp_b[fidx], pm_b[fidx]
            c_proj = self.flow_head.project_cond_with_prompt(cond, (kp_f, vp_f, pm_f))
        else:
            c_proj = self.flow_head.project_cond(cond)

        m_rep = self.cfg.flow_mult if self.training else 1
        if m_rep > 1:
            c_rep = c_proj.repeat_interleave(m_rep, dim=0)
            x_1_rep = x_1.repeat_interleave(m_rep, dim=0)
            if use_px:
                pkv_rep = (
                    kp_f.repeat_interleave(m_rep, dim=0),
                    vp_f.repeat_interleave(m_rep, dim=0),
                    pm_f.repeat_interleave(m_rep, dim=0),
                )
            strata = torch.arange(m_rep, device=x_1.device, dtype=torch.float32).unsqueeze(0)
            t = ((strata + torch.rand((n_frames, m_rep), device=x_1.device, dtype=torch.float32)) / float(m_rep)).reshape(-1)
        else:
            c_rep = c_proj
            x_1_rep = x_1
            if use_px:
                pkv_rep = (kp_f, vp_f, pm_f)
            t = torch.rand(x_1_rep.shape[0], device=x_1.device, dtype=torch.float32)

        x_0 = torch.randn_like(x_1_rep)
        sig = self.cfg.sigma_min
        x_t = (1.0 - (1.0 - sig) * t[:, None]) * x_0 + t[:, None] * x_1_rep
        u_t = x_1_rep - (1.0 - sig) * x_0

        use_tla = (
            use_px
            and getattr(self.flow_head, "tla_sa", None) is not None
            and speaker_emb is not None
            and float(getattr(self.cfg, "tla_loss_weight", 0.0)) > 0
        )
        if use_px:
            if use_tla:
                v_pred, block_hiddens, t_emb = self.flow_head.forward_from_projected_with_prompt(
                    x_t.to(dtype=c_rep.dtype), t, c_rep, pkv_rep, return_tla_feats=True
                )
            else:
                v_pred = self.flow_head.forward_from_projected_with_prompt(x_t.to(dtype=c_rep.dtype), t, c_rep, pkv_rep)
        else:
            v_pred = self.flow_head.forward_from_projected(x_t.to(dtype=c_rep.dtype), t, c_rep)
        flow_mse = (v_pred.float() - u_t.float()).pow(2).mean()
        flow_l1 = (v_pred.float() - u_t.float()).abs().mean().detach()

        cont_logits = self.stop_head(ex["continue_states"]).squeeze(-1).float()
        stop_logits = self.stop_head(ex["stop_states"]).squeeze(-1).float()
        stop_bce = 0.5 * (F.softplus(cont_logits).mean() + F.softplus(-stop_logits).mean())

        total_loss = flow_mse + self.cfg.stop_loss_weight * stop_bce
        if getattr(self.cfg, "flow_cos_weight", 0.0) > 0:
            cos_loss = (1.0 - F.cosine_similarity(v_pred.float(), u_t.float(), dim=-1)).mean()
            total_loss = total_loss + self.cfg.flow_cos_weight * cos_loss
        tla_loss = total_loss.new_zeros(())
        if use_tla:
            fidx_rep = ex["frame_batch_idx"].repeat_interleave(m_rep, dim=0) if m_rep > 1 else ex["frame_batch_idx"]
            tla_loss = self.flow_head.tla_sa(block_hiddens, t_emb, fidx_rep, bsz, speaker_emb)
            total_loss = total_loss + float(self.cfg.tla_loss_weight) * tla_loss
        out_dict = {
            "loss": total_loss,
            "flow_mse": flow_mse.detach(),
            "flow_l1": flow_l1,
            "stop_bce": stop_bce.detach(),
            "tla_loss": tla_loss.detach(),
            "continue_stop_prob": cont_logits.detach().sigmoid().mean(),
            "final_stop_prob": stop_logits.detach().sigmoid().mean(),
            "target_frames": n_frames,
        }
        if return_attentions:
            out_dict["attentions"] = ex["attentions"]
            out_dict["max_t"] = ex["max_t"]
            out_dict["sp_prefix_lens"] = ex["sp_prefix_lens"]
            out_dict["drop_text_flags"] = drop_text_flags
        return out_dict

    @staticmethod
    def _ablate_inst_kv(kv: DynamicCache, text_lens: torch.Tensor, max_t: int, inst_len: int) -> None:
        if inst_len <= 0:
            return
        bsz = len(text_lens)
        for l_idx in range(len(kv.key_cache)):
            k = kv.key_cache[l_idx]
            v = kv.value_cache[l_idx]
            for i in range(bsz):
                start = max_t - int(text_lens[i].item())
                end = min(max_t, start + inst_len)
                if end > start:
                    k[i, :, start:end, :].zero_()
                    v[i, :, start:end, :].zero_()

    @staticmethod
    def _ablate_text_kv(kv: DynamicCache, mode: str, generator: torch.Generator | None = None) -> None:
        if mode == "none":
            return
        for l_idx in range(len(kv.key_cache)):
            if mode == "zero":
                kv.key_cache[l_idx].zero_()
                kv.value_cache[l_idx].zero_()
            elif mode == "random":
                k, v = kv.key_cache[l_idx], kv.value_cache[l_idx]
                k_std = k.float().std().clamp_min(1e-3).item()
                v_std = v.float().std().clamp_min(1e-3).item()
                kv.key_cache[l_idx] = torch.randn(k.shape, device=k.device, dtype=k.dtype, generator=generator) * k_std
                kv.value_cache[l_idx] = torch.randn(v.shape, device=v.device, dtype=v.dtype, generator=generator) * v_std
            else:
                raise ValueError(f"Unknown text_kv_ablation mode: {mode}")

    @torch.inference_mode()
    def generate_latents(
        self,
        cond_text_ids: torch.Tensor,
        uncond_text_ids: torch.Tensor,
        prompt_z: torch.Tensor,
        *,
        speaker_emb: torch.Tensor | None = None,
        min_frames: int = 1,
        max_frames: int = 200,
        stop_threshold: float = 0.5,
        cfg_scale: float = 1.5,
        nfe: int = 8,
        noise_scale: float = 1.0,
        sway_coef: float = -0.5,
        solver: str = "euler",
        batch_cfg: bool = True,
        sync_timers: bool = False,
        generator: torch.Generator | None = None,
        text_kv_ablation: str = "none",
        cond_lora_mask: torch.Tensor | None = None,
        uncond_lora_mask: torch.Tensor | None = None,
        inst_len: int = 0,
        ablate_inst_kv: bool = False,
    ) -> tuple[torch.Tensor, str, dict[str, float]]:
        import time

        device = prompt_z.device
        dtype = self.start_speech.dtype
        spk = self._prepare_spk(speaker_emb, 1, device, dtype)
        spk_single = spk[0] if spk is not None else None
        prompt_norm = self.norm_z(prompt_z)
        sp_prefix = self._build_speech_prefix(prompt_norm, spk_single)
        len_sp_pre = len(sp_prefix)

        use_cfg = cfg_scale != 1.0
        t_ar, t_flow = 0.0, 0.0

        t0 = time.perf_counter()
        if use_cfg and batch_cfg:
            l_masks = (cond_lora_mask, uncond_lora_mask) if (cond_lora_mask is not None and uncond_lora_mask is not None) else None
            text_kv, text_mask, text_lens = self._encode_text_kv_left_padded((cond_text_ids, uncond_text_ids), text_lora_masks=l_masks)
            self._ablate_text_kv(text_kv, text_kv_ablation, generator=generator)
            max_t = text_mask.shape[1]
            if ablate_inst_kv and inst_len > 0:
                self._ablate_inst_kv(text_kv, text_lens, max_t, inst_len)
            sp_in = sp_prefix.unsqueeze(0).expand(2, -1, -1)
            sp_mask = torch.ones((2, len_sp_pre), device=device, dtype=torch.long)
            full_mask = torch.cat((text_mask, sp_mask), dim=1)
            s_off = torch.arange(len_sp_pre, device=device, dtype=torch.long)[None, :]
            pos_ids = text_lens[:, None] + s_off
            cache_pos = torch.arange(max_t, max_t + len_sp_pre, device=device, dtype=torch.long)

            sp_out = self.speech_decoder(
                inputs_embeds=sp_in,
                attention_mask=full_mask,
                position_ids=pos_ids,
                past_key_values=text_kv,
                cache_position=cache_pos,
                use_cache=True,
            )
            merged_kv = sp_out.past_key_values
            cur_hidden = sp_out.last_hidden_state[:, -1]
            len_cond_total = max_t + len_sp_pre
            qwen_attn_mask = torch.ones((2, len_cond_total + max_frames + 1), device=device, dtype=torch.long)
            qwen_attn_mask[:, :max_t] = text_mask
            qwen_all_pos = torch.arange(max_frames + 1, device=device, dtype=torch.long)
            base_pos = text_lens + len_sp_pre
        else:
            l_masks_c = (cond_lora_mask,) if cond_lora_mask is not None else None
            text_kv, text_mask, text_lens = self._encode_text_kv_left_padded((cond_text_ids,), text_lora_masks=l_masks_c)
            self._ablate_text_kv(text_kv, text_kv_ablation, generator=generator)
            max_t = text_mask.shape[1]
            if ablate_inst_kv and inst_len > 0:
                self._ablate_inst_kv(text_kv, text_lens, max_t, inst_len)
            pos_ids = text_lens[:, None] + torch.arange(len_sp_pre, device=device, dtype=torch.long)[None, :]
            cache_pos = torch.arange(max_t, max_t + len_sp_pre, device=device, dtype=torch.long)
            sp_out = self.speech_decoder(
                inputs_embeds=sp_prefix.unsqueeze(0),
                attention_mask=torch.ones((1, max_t + len_sp_pre), device=device, dtype=torch.long),
                position_ids=pos_ids,
                past_key_values=text_kv,
                cache_position=cache_pos,
                use_cache=True,
            )
            cond_kv = sp_out.past_key_values
            cond_hidden = sp_out.last_hidden_state[:, -1]

            uncond_kv, uncond_hidden = None, None
            if use_cfg:
                l_masks_u = (uncond_lora_mask,) if uncond_lora_mask is not None else None
                ukv, umask, ulens = self._encode_text_kv_left_padded((uncond_text_ids,), text_lora_masks=l_masks_u)
                self._ablate_text_kv(ukv, text_kv_ablation, generator=generator)
                if ablate_inst_kv and inst_len > 0:
                    self._ablate_inst_kv(ukv, ulens, umask.shape[1], inst_len)
                len_uncond_t = umask.shape[1]
                upos = ulens[:, None] + torch.arange(len_sp_pre, device=device, dtype=torch.long)[None, :]
                ucpos = torch.arange(len_uncond_t, len_uncond_t + len_sp_pre, device=device, dtype=torch.long)
                uout = self.speech_decoder(
                    inputs_embeds=sp_prefix.unsqueeze(0),
                    attention_mask=torch.ones((1, len_uncond_t + len_sp_pre), device=device, dtype=torch.long),
                    position_ids=upos,
                    past_key_values=ukv,
                    cache_position=ucpos,
                    use_cache=True,
                )
                uncond_kv = uout.past_key_values
                uncond_hidden = uout.last_hidden_state[:, -1]
            merged_kv = None
        t_ar += time.perf_counter() - t0

        prompt_kv = None
        if hasattr(self.flow_head, "encode_prompt_kv"):
            p_norm_gen = self.norm_z(prompt_z).to(dtype=dtype).unsqueeze(0)
            prompt_kv = self.flow_head.encode_prompt_kv(p_norm_gen, None)
        frames_norm = []
        reason = "frame_cap"
        for step_idx in range(max_frames):
            t_s0 = time.perf_counter()
            if merged_kv is not None:
                condition = cur_hidden[0:1]
                uncond_condition = cur_hidden[1:2]
            else:
                condition = cond_hidden
                uncond_condition = uncond_hidden if use_cfg else None

            if step_idx >= min_frames:
                stop_prob = self.stop_head(condition).float().sigmoid().item()
                if stop_prob >= stop_threshold:
                    reason = "model_stop"
                    if sync_timers and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_ar += time.perf_counter() - t_s0
                    break
            if sync_timers and device.type == "cuda":
                torch.cuda.synchronize(device)
            t_ar += time.perf_counter() - t_s0

            t_f0 = time.perf_counter()
            if prompt_kv is not None:
                z_next = self.flow_head.sample_with_prompt(
                    condition, uncond_condition, prompt_kv,
                    cfg_scale=cfg_scale, nfe=nfe, noise_scale=noise_scale,
                    sway_coef=sway_coef, solver=solver, generator=generator,
                )
            else:
                z_next = self.flow_head.sample(
                    condition, uncond_condition,
                    cfg_scale=cfg_scale, nfe=nfe, noise_scale=noise_scale,
                    sway_coef=sway_coef, solver=solver, generator=generator,
                )
            if sync_timers and device.type == "cuda":
                torch.cuda.synchronize(device)
            t_flow += time.perf_counter() - t_f0
            frames_norm.append(z_next)

            if step_idx + 1 < max_frames:
                t_a0 = time.perf_counter()
                step_emb = self.embed_latents(z_next).to(dtype=dtype).unsqueeze(1)
                if merged_kv is not None:
                    cur_cache_idx = len_cond_total + step_idx
                    cache_pos = torch.tensor([cur_cache_idx], device=device, dtype=torch.long)
                    pos_ids = (base_pos + qwen_all_pos[step_idx]).unsqueeze(1)
                    out = self.speech_decoder(
                        inputs_embeds=step_emb.expand(2, -1, -1),
                        attention_mask=qwen_attn_mask[:, :cur_cache_idx + 1],
                        position_ids=pos_ids,
                        past_key_values=merged_kv,
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                    cur_hidden = out.last_hidden_state[:, -1]
                else:
                    out = self.speech_decoder(inputs_embeds=step_emb, past_key_values=cond_kv, use_cache=True)
                    cond_hidden = out.last_hidden_state[:, -1]
                    if use_cfg:
                        uout = self.speech_decoder(inputs_embeds=step_emb, past_key_values=uncond_kv, use_cache=True)
                        uncond_hidden = uout.last_hidden_state[:, -1]
                if sync_timers and device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_ar += time.perf_counter() - t_a0

        out_z = prompt_z.new_zeros((0, self.cfg.latent_dim)) if not frames_norm else self.denorm_z(torch.cat(frames_norm, dim=0))
        return out_z, reason, {"ar": t_ar, "flow": t_flow}

    def config_dict(self) -> dict:
        d = asdict(self.cfg)
        d["kv_adapter_layers"] = list(self.cfg.kv_adapter_layers)
        d["text_lora_layers"] = list(self.cfg.text_lora_layers)
        d["text_lora_targets"] = list(self.cfg.text_lora_targets)
        return d


def load_lora_into_mot_state(model: MoTContinuousLM, sd: dict) -> tuple[list[str], list[str]]:
    """Load Plain MoT or partial-LoRA MoT state_dict into a target LoRA-wrapped MoT model.

    Maps unwrapped `.self_attn.<proj>.{weight,bias}` and `.mlp.<proj>.{weight,bias}`
    to `.<proj>.base.{weight,bias}` whenever `(layer, proj)` is wrapped in `model`,
    while preserving already-wrapped `.base.*`, `.lora_A`, `.lora_B` keys intact.
    """
    target_set = set(model.cfg.text_lora_targets)
    layer_set = set(int(x) for x in model.cfg.text_lora_layers)
    has_embed_lora = int(getattr(model.cfg, "text_embed_lora_rank", 0)) > 0
    remapped = {}
    for k, v in sd.items():
        mapped = k
        if has_embed_lora and k == "text_decoder.embed_tokens.weight":
            mapped = "text_decoder.embed_tokens.base.weight"
        elif k.startswith("text_decoder.layers."):
            parts = k.split(".")
            # Unwrapped linear has exactly 6 parts: text_decoder.layers.<idx>.<block>.<proj>.<weight|bias>
            if len(parts) == 6 and parts[3] in ("self_attn", "mlp") and parts[5] in ("weight", "bias"):
                l_idx = int(parts[2])
                proj = parts[4]
                if l_idx in layer_set and proj in target_set:
                    mapped = ".".join(parts[:5] + ["base", parts[5]])
        remapped[mapped] = v
    return model.load_state_dict(remapped, strict=False)


def export_merged_text_state_dict(ckpt_sd: dict, cfg_dict: dict, merge_lora: bool = True) -> dict:
    """Return a clean Qwen2Model state_dict for W_text (merge_lora=True -> LoRA-on; False -> LoRA-off base)."""
    rank = int(cfg_dict.get("text_lora_rank", 16))
    alpha = float(cfg_dict.get("text_lora_alpha", 32.0))
    scaling = alpha / float(max(1, rank))
    emb_rank = int(cfg_dict.get("text_embed_lora_rank", 0))
    emb_alpha = float(cfg_dict.get("text_embed_lora_alpha", 32.0))
    emb_scaling = emb_alpha / float(max(1, emb_rank))

    out = {}
    prefix = "text_decoder."
    for k, v in ckpt_sd.items():
        if not k.startswith(prefix):
            continue
        sub = k[len(prefix):]
        if ".lora_A" in sub or ".lora_B" in sub:
            continue
        if ".base." in sub:
            clean = sub.replace(".base.", ".")
            stem = sub.rsplit(".base.", 1)[0]
            ka = f"{prefix}{stem}.lora_A"
            kb = f"{prefix}{stem}.lora_B"
            if merge_lora and clean.endswith(".weight") and ka in ckpt_sd and kb in ckpt_sd:
                if stem == "embed_tokens":
                    w = v.float() + (ckpt_sd[ka].float() @ ckpt_sd[kb].float()) * emb_scaling
                else:
                    w = v.float() + (ckpt_sd[kb].float() @ ckpt_sd[ka].float()) * scaling
                out[clean] = w.to(dtype=v.dtype)
            else:
                out[clean] = v
        else:
            out[sub] = v
    return out


def load_pretrained_mot_continuous_lm(cfg: MoTContinuousConfig) -> tuple[MoTContinuousLM, object]:
    model_dir = Path(cfg.model_dir).resolve()
    base_lm = Qwen2ForCausalLM.from_pretrained(model_dir, local_files_only=True, attn_implementation=cfg.attn_implementation)
    text_qwen = base_lm.model
    speech_qwen = copy.deepcopy(text_qwen)
    emb_rms = text_qwen.embed_tokens.weight.float().square().mean(dim=-1).sqrt().median().item()
    model = MoTContinuousLM(text_qwen, speech_qwen, cfg, emb_rms=emb_rms)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    return model, tokenizer


def build_empty_mot_continuous_lm(cfg: MoTContinuousConfig) -> tuple[MoTContinuousLM, object]:
    model_dir = Path(cfg.model_dir).resolve()
    q_cfg = Qwen2Config.from_pretrained(model_dir, local_files_only=True)
    q_cfg._attn_implementation = cfg.attn_implementation
    text_qwen = Qwen2Model(q_cfg)
    speech_qwen = Qwen2Model(q_cfg)
    model = MoTContinuousLM(text_qwen, speech_qwen, cfg)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    return model, tokenizer
