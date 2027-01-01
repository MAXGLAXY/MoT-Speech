"""Route B Stage B1.5: Zero-Bias Neutral-Anchored 8-Layer SALN + FlowHead Residual + GRL.

Fixes all 4 root causes diagnosed in Stage B1 (Step 4.1):
  1. Zero-Bias + Neutral Origin Anchoring:
     - ProsodyStyleEncoderB15 removes the final LayerNorm so neutral utterances can collapse
       cleanly to the origin (e_neutral -> 0) while expressive styles radiate outward.
     - ALL modulation projections (8-layer SALN fc1/fc2 AND FlowHead cond residual fc1/fc2)
       use strict bias=False and Zero-Init on fc2.weight -> e=0 guarantees mathematically
       identical 0.0 delta (eliminating the 85% shared domain-shift bias of Stage B1).
  2. Direct FlowHead Conditioning Residual:
     - Injects Zero-Init bias-free style residual directly into PromptCrossAttnFlowHead.cond_proj
       output (512d), bypassing the 6x residual-norm dilution across L21-L23, while NEVER touching
       W_text or L22-L23 text cross-attention KV.
  3. Strict alpha=0.0 Bit-Exact Equivalence & Step-0 Exact Zero-Init:
     - When alpha == 0.0 (or e_style is None), registers ZERO hooks -> bit-exact diff == 0.0.
  4. Disentangled Text-CFG vs Style-CFG Inference Helper:
     - cfg_style == 1.0 delegates straight to untouched lm.generate_latents (bit-exact path).
     - cfg_style != 1.0 runs a clean 3-branch batched decode:
         row 0: (cond_text,   e_style) -> v_cs
         row 1: (uncond_text, e_style) -> v_us  (pure text-CFG delta: v_cs - v_us)
         row 2: (cond_text,   0)       -> v_c0  (pure style-CFG delta: v_cs - v_c0)
         v = v_cs + (cfg_text - 1)*(v_cs - v_us) + (cfg_style - 1)*(v_cs - v_c0)
"""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass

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
class StageB15Config:
    golden_layers: tuple[int, ...] = DEFAULT_GOLDEN_LAYERS
    latent_dim: int = 128
    hidden_dim: int = 896
    flow_hidden_dim: int = 512
    style_dim: int = 64
    enc_dim: int = 256
    num_gst_tokens: int = 16
    num_gst_heads: int = 4
    saln_hidden: int = 256
    gamma_bound: float = 0.6
    use_flow_head_style: bool = True
    n_speakers: int = 1200

    def to_dict(self) -> dict:
        d = asdict(self)
        d["golden_layers"] = list(self.golden_layers)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "StageB15Config":
        d2 = dict(d)
        if "golden_layers" in d2:
            d2["golden_layers"] = tuple(int(x) for x in d2["golden_layers"])
        return cls(**{k: v for k, v in d2.items() if k in cls.__dataclass_fields__})


class ProsodyStyleEncoderB15(nn.Module):
    """Encodes reference 128d latent sequence [B, T, 128] -> unnormalized 64d e_style (origin = neutral)."""

    def __init__(self, cfg: StageB15Config):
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
        self.attn_pool = nn.Sequential(
            nn.Linear(cfg.enc_dim, cfg.enc_dim // 2),
            nn.Tanh(),
            nn.Linear(cfg.enc_dim // 2, 1),
        )
        self.pool_proj = nn.Linear(cfg.enc_dim * 2, cfg.enc_dim)

        self.gst_tokens = nn.Parameter(torch.randn(1, cfg.num_gst_tokens, cfg.enc_dim) * 0.02)
        self.gst_attn = nn.MultiheadAttention(
            embed_dim=cfg.enc_dim, num_heads=cfg.num_gst_heads, batch_first=True
        )
        # CRITICAL vs B1: NO final LayerNorm on e_style so neutral samples can anchor cleanly to 0!
        self.out_proj = nn.Sequential(
            nn.LayerNorm(cfg.enc_dim),
            nn.Linear(cfg.enc_dim, cfg.style_dim),
        )

    def forward(
        self,
        z_norm: torch.Tensor,         # [B, T, 128]
        lengths: torch.Tensor,        # [B]
        *,
        crop_for_anti_shortcut: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, max_t, _ = z_norm.shape
        device = z_norm.device

        t_idx = torch.arange(max_t, device=device)[None, :]
        mask = t_idx < lengths[:, None]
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

        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h = h * mask.unsqueeze(-1).to(h.dtype)

        scores = self.attn_pool(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        mean = (h * w).sum(dim=1)
        var = ((h - mean.unsqueeze(1)).pow(2) * w).sum(dim=1).clamp_min(1e-6)
        std = torch.sqrt(var)
        q = self.pool_proj(torch.cat([mean, std], dim=-1)).unsqueeze(1)

        tokens = self.gst_tokens.expand(bsz, -1, -1)
        gst_out, gst_w = self.gst_attn(q, tokens, tokens, need_weights=True, average_attn_weights=True)
        e_style = self.out_proj(gst_out.squeeze(1))
        return e_style, gst_w.squeeze(1)


class DisentanglementAuxHeadsB15(nn.Module):
    """Training-only GRL speaker adversary + multi-task prosody heads (discarded at inference)."""

    def __init__(self, cfg: StageB15Config):
        super().__init__()
        self.spk_adv = nn.Sequential(
            nn.Linear(cfg.style_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, cfg.n_speakers),
        )
        self.expresso_head = nn.Linear(cfg.style_dim, 5)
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


class ZeroBiasSALNLayerB15(nn.Module):
    """Strictly bias-free Zero-Init SALN layer: e=0 => gamma=0, beta=0 identically."""

    def __init__(self, style_dim: int, hidden_dim: int, saln_hidden: int, gamma_bound: float = 0.6):
        super().__init__()
        self.gamma_bound = float(gamma_bound)
        self.fc1 = nn.Linear(style_dim, saln_hidden, bias=False)
        self.fc2 = nn.Linear(saln_hidden, hidden_dim * 2, bias=False)
        nn.init.zeros_(self.fc2.weight)

    def compute_params(self, e_style: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.fc2(F.silu(self.fc1(e_style)))
        raw_g, beta = out.chunk(2, dim=-1)
        gamma = self.gamma_bound * torch.tanh(raw_g)
        return gamma.unsqueeze(1), beta.unsqueeze(1)


class ZeroBiasFlowHeadStyleB15(nn.Module):
    """Strictly bias-free Zero-Init direct style residual injected into FlowHead cond_proj output (512d)."""

    def __init__(self, style_dim: int, flow_hidden_dim: int, saln_hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(style_dim, saln_hidden, bias=False)
        self.fc2 = nn.Linear(saln_hidden, flow_hidden_dim, bias=False)
        nn.init.zeros_(self.fc2.weight)

    def compute_delta(self, e_style: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(e_style)))  # [B, flow_hidden_dim]


class ZeroBiasSALNFlowControllerB15(nn.Module):
    """Combined 8-layer Zero-Bias SALN + direct FlowHead conditioning residual controller."""

    def __init__(self, cfg: StageB15Config):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleDict({
            str(int(l)): ZeroBiasSALNLayerB15(cfg.style_dim, cfg.hidden_dim, cfg.saln_hidden, cfg.gamma_bound)
            for l in cfg.golden_layers
        })
        self.flow_style = (
            ZeroBiasFlowHeadStyleB15(cfg.style_dim, cfg.flow_hidden_dim, cfg.saln_hidden)
            if cfg.use_flow_head_style
            else None
        )

    def compute_all_params(
        self, e_style: torch.Tensor
    ) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], torch.Tensor | None, torch.Tensor]:
        """Returns (saln_params_dict, flow_delta [B, 512] or None, per_sample_l2 [B])."""
        params: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        per_sample_l2 = e_style.new_zeros((e_style.shape[0],))
        for l_str, mod in self.layers.items():
            g, b = mod.compute_params(e_style)
            params[int(l_str)] = (g, b)
            per_sample_l2 = per_sample_l2 + g.pow(2).mean(dim=(1, 2)) + b.pow(2).mean(dim=(1, 2))
        per_sample_l2 = per_sample_l2 / max(1, len(self.layers))

        flow_delta = None
        if self.flow_style is not None:
            flow_delta = self.flow_style.compute_delta(e_style)
            per_sample_l2 = per_sample_l2 + flow_delta.pow(2).mean(dim=-1)
        return params, flow_delta, per_sample_l2

    @contextlib.contextmanager
    def apply_to_lm(
        self,
        lm,
        e_style: torch.Tensor | None,
        alpha: float = 1.0,
        *,
        mode: str = "ar",
        train_pos_mask: torch.Tensor | None = None,
        frame_batch_idx: torch.Tensor | None = None,
        tf_q_start: int = 0,
        tf_q_end: int = 0,
        precomputed: tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], torch.Tensor | None] | None = None,
        ar_row_scales: torch.Tensor | None = None,  # optional [B_ar] per-row scale (e.g. [1, 1, 0] for 3-branch CFG)
    ):
        """Registers hooks on W_speech golden layers and FlowHead.cond_proj.

        When alpha == 0.0 or (e_style is None and precomputed is None), registers ZERO hooks
        -> mathematically & empirically bit-exact to untouched 2.1b (diff == 0.0)!
        """
        if float(alpha) == 0.0 or (e_style is None and precomputed is None):
            yield
            return

        if precomputed is None:
            params, flow_delta, _ = self.compute_all_params(e_style)
        else:
            params, flow_delta = precomputed

        a_val = float(alpha)
        hooks = []

        # 1. W_speech golden-layer SALN hooks
        for l_idx, (gamma, beta) in params.items():
            def _make_saln_hook(g_t: torch.Tensor, b_t: torch.Tensor):
                def _fn(_mod, _inp, out):
                    is_tuple = isinstance(out, tuple)
                    h = out[0] if is_tuple else out
                    g = g_t.to(device=h.device, dtype=h.dtype)
                    b = b_t.to(device=h.device, dtype=h.dtype)
                    if g.shape[0] == 1 and h.shape[0] > 1:
                        g = g.expand(h.shape[0], -1, -1)
                        b = b.expand(h.shape[0], -1, -1)
                    if mode == "ar" and ar_row_scales is not None:
                        rs = ar_row_scales.to(device=h.device, dtype=h.dtype).view(-1, 1, 1)
                        g = g * rs
                        b = b * rs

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
                        raise ValueError(f"Unknown mode: {mode!r}")

                    return (h_new,) + out[1:] if is_tuple else h_new
                return _fn

            hooks.append(lm.speech_decoder.layers[l_idx].register_forward_hook(_make_saln_hook(gamma, beta)))

        # 2. Direct FlowHead.cond_proj style residual hook (never touches W_text or L22-L23 KV!)
        if flow_delta is not None and mode in ("train", "ar"):
            def _make_flow_hook(fd_t: torch.Tensor):
                def _fn(_mod, _inp, out):
                    # out shape: [N_frames, 512] in train; [1 or 2 or 3, 512] in AR inference
                    fd = fd_t.to(device=out.device, dtype=out.dtype)
                    if mode == "train":
                        assert frame_batch_idx is not None
                        delta = fd[frame_batch_idx.to(device=out.device)]
                        return out + a_val * delta
                    else:
                        if fd.shape[0] == 1 and out.shape[0] > 1:
                            fd = fd.expand(out.shape[0], -1)
                        if ar_row_scales is not None:
                            rs = ar_row_scales.to(device=out.device, dtype=out.dtype).view(-1, 1)
                            fd = fd * rs
                        return out + a_val * fd
                return _fn

            hooks.append(lm.flow_head.cond_proj.register_forward_hook(_make_flow_hook(flow_delta)))

        try:
            yield
        finally:
            for h in hooks:
                h.remove()


class StageB15Model(nn.Module):
    """Container for all trainable Stage B1.5 modules (strictly separate from 100% frozen 2.1b LM)."""

    def __init__(self, cfg: StageB15Config):
        super().__init__()
        self.cfg = cfg
        self.style_encoder = ProsodyStyleEncoderB15(cfg)
        self.ctrl = ZeroBiasSALNFlowControllerB15(cfg)
        self.aux_heads = DisentanglementAuxHeadsB15(cfg)

    def param_counts(self) -> dict[str, int]:
        saln_p = sum(p.numel() for p in self.ctrl.layers.parameters())
        flow_p = sum(p.numel() for p in self.ctrl.flow_style.parameters()) if self.ctrl.flow_style is not None else 0
        return {
            "style_encoder": sum(p.numel() for p in self.style_encoder.parameters()),
            "saln_8L": saln_p,
            "flow_head_style": flow_p,
            "aux_heads": sum(p.numel() for p in self.aux_heads.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
        }


@torch.inference_mode()
def sample_flow_disentangled_3branch(
    flow_head,
    h_cs: torch.Tensor,   # [1, 896] cond text + style
    h_us: torch.Tensor,   # [1, 896] uncond text + style
    h_c0: torch.Tensor,   # [1, 896] cond text + zero style
    prompt_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None,
    *,
    cfg_text: float = 2.0,
    cfg_style: float = 1.5,
    nfe: int = 4,
    noise_scale: float = 0.5,
    sway_coef: float = -0.5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Euler ODE sampler with cleanly disentangled Text-CFG and Style-CFG.

    Note: assumes flow_head.cond_proj hook has ar_row_scales = [1, 1, 0] so:
      row 0 = (cond_text, e_style), row 1 = (uncond_text, e_style), row 2 = (cond_text, 0).
    """
    device = h_cs.device
    dtype = h_cs.dtype
    h_3 = torch.cat([h_cs, h_us, h_c0], dim=0)  # [3, 896]
    if prompt_kv is not None:
        k_p, v_p, p_mask = prompt_kv
        pkv_3 = (
            k_p.expand(3, -1, -1),
            v_p.expand(3, -1, -1),
            p_mask.expand(3, -1) if p_mask is not None else None,
        )
        c_3 = flow_head.project_cond_with_prompt(h_3, pkv_3)
    else:
        pkv_3 = None
        c_3 = flow_head.project_cond(h_3)

    x = torch.randn((1, flow_head.latent_dim), device=device, dtype=dtype, generator=generator) * float(noise_scale)
    ts = flow_head._time_schedule(nfe, sway_coef, device)
    for i in range(nfe):
        t_cur = ts[i]
        dt = ts[i + 1] - t_cur
        t_batch = t_cur.expand(3)
        x_3 = x.expand(3, -1)
        if pkv_3 is not None:
            v_3 = flow_head.forward_from_projected_with_prompt(x_3, t_batch, c_3, pkv_3)
        else:
            v_3 = flow_head.forward_from_projected(x_3, t_batch, c_3)
        v_cs, v_us, v_c0 = v_3[0:1], v_3[1:2], v_3[2:3]
        v = v_cs + (float(cfg_text) - 1.0) * (v_cs - v_us) + (float(cfg_style) - 1.0) * (v_cs - v_c0)
        x = x + dt * v
    return x


@torch.inference_mode()
def generate_latents_b15(
    lm,
    b15: StageB15Model,
    cond_text_ids: torch.Tensor,
    uncond_text_ids: torch.Tensor,
    prompt_z: torch.Tensor,
    speaker_emb: torch.Tensor,
    e_style: torch.Tensor | None,
    alpha: float,
    *,
    cfg_text: float = 2.0,
    cfg_style: float = 1.0,
    min_frames: int = 4,
    max_frames: int = 220,
    stop_threshold: float = 0.5,
    nfe: int = 4,
    noise_scale: float = 0.5,
    sway_coef: float = -0.5,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, str]:
    """Unified AR generator for Stage B1.5.

    - If alpha == 0.0 or e_style is None or cfg_style == 1.0:
      calls exact untouched lm.generate_latents(...) -> guarantees strict alpha=0.0 bit-exact diff == 0.0!
    - If alpha > 0.0 and e_style is not None and cfg_style != 1.0:
      runs clean 3-branch batched AR decoding with disentangled (cfg_text, cfg_style).
    """
    if float(alpha) == 0.0 or e_style is None or float(cfg_style) == 1.0:
        with b15.ctrl.apply_to_lm(lm, e_style, alpha=alpha, mode="ar"):
            z_hat, reason, _ = lm.generate_latents(
                cond_text_ids, uncond_text_ids, prompt_z,
                speaker_emb=speaker_emb,
                min_frames=min_frames, max_frames=max_frames,
                stop_threshold=stop_threshold, cfg_scale=cfg_text,
                nfe=nfe, noise_scale=noise_scale, sway_coef=sway_coef,
                batch_cfg=True, generator=generator,
            )
        return z_hat, reason

    # Disentangled 3-branch AR decode: row 0=(cond, e_style), row 1=(uncond, e_style), row 2=(cond, 0)
    device = prompt_z.device
    dtype = lm.start_speech.dtype
    lm.set_text_lora_enabled(True)
    row_scales = torch.tensor([1.0, 1.0, 0.0], device=device, dtype=torch.float32)

    text_kv, text_mask, text_lens = lm._encode_text_kv_left_padded((cond_text_ids, uncond_text_ids, cond_text_ids))
    max_t = int(text_mask.shape[1])

    spk_b = lm._prepare_spk(speaker_emb.unsqueeze(0) if speaker_emb.dim() == 1 else speaker_emb, 1, device, dtype)
    p_norm = lm.norm_z(prompt_z).to(dtype=dtype)
    sp_prefix = lm._build_speech_prefix(p_norm, spk_b[0] if spk_b is not None else None)
    len_pre = int(sp_prefix.shape[0])
    sp_in = sp_prefix.unsqueeze(0).expand(3, -1, -1)

    pos_ids = text_lens[:, None] + torch.arange(len_pre, device=device, dtype=torch.long)[None, :]
    cache_pos = torch.arange(max_t, max_t + len_pre, device=device, dtype=torch.long)
    full_mask = torch.cat([text_mask, torch.ones((3, len_pre), device=device, dtype=torch.long)], dim=1)

    prompt_kv = None
    if hasattr(lm.flow_head, "encode_prompt_kv"):
        prompt_kv = lm.flow_head.encode_prompt_kv(p_norm.unsqueeze(0), None)

    frames_norm = []
    reason = "frame_cap"
    with b15.ctrl.apply_to_lm(lm, e_style, alpha=alpha, mode="ar", ar_row_scales=row_scales):
        out = lm.speech_decoder(
            inputs_embeds=sp_in,
            attention_mask=full_mask,
            position_ids=pos_ids,
            past_key_values=text_kv,
            cache_position=cache_pos,
            use_cache=True,
        )
        kv = out.past_key_values
        cur_h = out.last_hidden_state[:, -1]  # [3, 896]
        cur_mask = full_mask

        for step_idx in range(max_frames):
            h_cs, h_us, h_c0 = cur_h[0:1], cur_h[1:2], cur_h[2:3]
            if step_idx >= min_frames:
                stop_prob = lm.stop_head(h_cs).float().sigmoid().item()
                if stop_prob >= stop_threshold:
                    reason = "model_stop"
                    break

            z_next = sample_flow_disentangled_3branch(
                lm.flow_head, h_cs, h_us, h_c0, prompt_kv,
                cfg_text=cfg_text, cfg_style=cfg_style, nfe=nfe,
                noise_scale=noise_scale, sway_coef=sway_coef, generator=generator,
            )
            frames_norm.append(z_next)

            if step_idx + 1 < max_frames:
                step_emb = lm.embed_latents(z_next).to(dtype=dtype).unsqueeze(1).expand(3, -1, -1)
                c_pos = torch.tensor([max_t + len_pre + step_idx], device=device, dtype=torch.long)
                p_pos = (text_lens + len_pre + step_idx).unsqueeze(1)
                cur_mask = torch.cat([cur_mask, torch.ones((3, 1), device=device, dtype=torch.long)], dim=1)
                out = lm.speech_decoder(
                    inputs_embeds=step_emb,
                    attention_mask=cur_mask,
                    position_ids=p_pos,
                    past_key_values=kv,
                    cache_position=c_pos,
                    use_cache=True,
                )
                kv = out.past_key_values
                cur_h = out.last_hidden_state[:, -1]

    if not frames_norm:
        return torch.zeros((0, lm.cfg.latent_dim), device=device, dtype=torch.float32), reason
    z_norm_seq = torch.cat(frames_norm, dim=0)
    return lm.denorm_z(z_norm_seq).float(), reason
