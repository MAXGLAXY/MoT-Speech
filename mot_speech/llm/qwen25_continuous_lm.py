"""Phase 0a Full-FT ContinuousSpeechLM initialized from official Qwen2.5-0.5B-Instruct.

Strictly follows v5 spec:
  - Sequence order: [Text (prompt_text + " " + target_text)] -> [START_SPEECH, CAM++_spk, prompt_z, target_z]
  - Uncond CFG: drops target_text, feeding only prompt_text (0 new text tokens)
  - speech_norm & start_speech initialized to Qwen2.5 embed_tokens median RMS
  - Reuses AdaLNFlowMLPHead & RMSNorm from continuous_lm.py
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM, Qwen2Model
from transformers.cache_utils import DynamicCache

from mot_speech.llm.continuous_lm import AdaLNFlowMLPHead, RMSNorm


@dataclass
class Qwen25ContinuousConfig:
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
    stop_loss_weight: float = 0.2
    cfg_text_drop_prob: float = 0.1
    speaker_emb_dim: int = 192
    speaker_dropout: float = 0.1
    speaker_noise_std: float = 0.02


def tokenize_text_pair(tokenizer, prompt_text: str, target_text: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cond_ids, uncond_ids) with fixed space separator and target-dropped CFG."""
    cond_str = f"{prompt_text.strip()} {target_text.strip()}".strip()
    uncond_str = prompt_text.strip()
    cond_ids = torch.tensor(tokenizer.encode(cond_str, add_special_tokens=False), dtype=torch.long, device=device)
    uncond_ids = torch.tensor(tokenizer.encode(uncond_str, add_special_tokens=False), dtype=torch.long, device=device)
    return cond_ids, uncond_ids


class Qwen25ContinuousLM(nn.Module):
    """Full-FT ContinuousSpeechLM on official Qwen2.5-0.5B-Instruct."""

    def __init__(self, qwen: Qwen2Model, cfg: Qwen25ContinuousConfig, emb_rms: float = 0.015):
        super().__init__()
        self.cfg = cfg
        self.decoder = qwen
        hidden = qwen.config.hidden_size

        # Speech-side learnable boundary vector (placed AFTER text tokens)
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
        self.flow_head = AdaLNFlowMLPHead(
            cond_dim=hidden,
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.flow_hidden,
            ffn_dim=cfg.flow_ffn,
            num_layers=cfg.flow_layers,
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

    def make_prefix(
        self,
        text_ids: torch.Tensor,
        prompt_z_norm: torch.Tensor,
        *,
        speaker_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build [Text] -> [START_SPEECH, CAM++_spk, prompt_z]."""
        text_emb = self.decoder.get_input_embeddings()(text_ids)
        parts = [text_emb, self.start_speech.to(dtype=text_emb.dtype)]
        if self.speaker_prefix_mlp is not None:
            spk_in = (
                text_emb.new_zeros((1, self.cfg.speaker_emb_dim))
                if speaker_emb is None
                else speaker_emb.view(1, -1).to(device=text_emb.device, dtype=text_emb.dtype)
            )
            parts.append(self.speaker_prefix_mlp(spk_in).to(dtype=text_emb.dtype))
        parts.append(self.embed_latents(prompt_z_norm).to(dtype=text_emb.dtype))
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
    ) -> dict:
        device = prompt_z.device
        bsz = len(cond_text_ids)
        spk_batch = self._prepare_spk(speaker_emb, bsz, device, self.start_speech.dtype)

        sequences, prefix_lengths, targets_norm = [], [], []
        for i in range(bsz):
            p_len = int(prompt_lengths[i])
            t_len = int(target_lengths[i])
            drop_t = bool(drop_text_flags[i]) if drop_text_flags is not None else False
            t_ids = uncond_text_ids[i] if drop_t else cond_text_ids[i]
            spk_i = spk_batch[i] if spk_batch is not None else None

            p_norm = self.norm_z(prompt_z[i, :p_len])
            t_norm = self.norm_z(target_z[i, :t_len])
            prefix = self.make_prefix(t_ids, p_norm, speaker_emb=spk_i)

            if self.training and apply_hist_noise and self.cfg.hist_noise_max > 0:
                if torch.rand((), device=device).item() < self.cfg.hist_noise_prob:
                    sigma = torch.rand((), device=device).item() * self.cfg.hist_noise_max
                    t_in = t_norm + sigma * torch.randn_like(t_norm)
                else:
                    t_in = t_norm
            else:
                t_in = t_norm

            prefix_lengths.append(len(prefix))
            sequences.append(torch.cat((prefix, self.embed_latents(t_in).to(dtype=prefix.dtype)), dim=0))
            targets_norm.append(t_norm)

        inputs = pad_sequence(sequences, batch_first=True)
        lengths = torch.tensor([len(s) for s in sequences], device=device)
        mask = torch.arange(inputs.shape[1], device=device)[None, :] < lengths[:, None]

        hidden = self.decoder(inputs_embeds=inputs, attention_mask=mask, use_cache=False).last_hidden_state

        frames, continue_states, stop_states = [], [], []
        for i, (plen, t_norm) in enumerate(zip(prefix_lengths, targets_norm)):
            t_len = len(t_norm)
            states = hidden[i, plen - 1:plen + t_len]
            frames.append(states[:-1])
            continue_states.append(states[:-1])
            stop_states.append(states[-1])

        return {
            "condition": torch.cat(frames, dim=0),
            "continue_states": torch.cat(continue_states, dim=0),
            "stop_states": torch.stack(stop_states, dim=0),
            "targets_norm": torch.cat(targets_norm, dim=0),
            "target_frames": sum(len(t) for t in targets_norm),
        }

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
    ) -> dict:
        bsz = len(cond_text_ids)
        drop_text_flags = None
        if self.training and self.cfg.cfg_text_drop_prob > 0:
            drop_text_flags = (torch.rand(bsz) < self.cfg.cfg_text_drop_prob).tolist()

        ex = self.frame_conditions(
            cond_text_ids, uncond_text_ids, prompt_z, prompt_lengths, target_z, target_lengths,
            speaker_emb=speaker_emb, drop_text_flags=drop_text_flags, apply_hist_noise=apply_hist_noise,
        )
        cond = ex["condition"]
        x_1 = ex["targets_norm"]
        n_frames = x_1.shape[0]

        m_rep = self.cfg.flow_mult if self.training else 1
        c_proj = self.flow_head.project_cond(cond)
        if m_rep > 1:
            c_rep = c_proj.repeat_interleave(m_rep, dim=0)
            x_1_rep = x_1.repeat_interleave(m_rep, dim=0)
            strata = torch.arange(m_rep, device=x_1.device, dtype=torch.float32).unsqueeze(0)
            t = ((strata + torch.rand((n_frames, m_rep), device=x_1.device, dtype=torch.float32)) / float(m_rep)).reshape(-1)
        else:
            c_rep = c_proj
            x_1_rep = x_1
            t = torch.rand(x_1_rep.shape[0], device=x_1.device, dtype=torch.float32)

        x_0 = torch.randn_like(x_1_rep)
        sig = self.cfg.sigma_min
        x_t = (1.0 - (1.0 - sig) * t[:, None]) * x_0 + t[:, None] * x_1_rep
        u_t = x_1_rep - (1.0 - sig) * x_0

        v_pred = self.flow_head.forward_from_projected(x_t.to(dtype=c_rep.dtype), t, c_rep)
        flow_mse = (v_pred.float() - u_t.float()).pow(2).mean()
        flow_l1 = (v_pred.float() - u_t.float()).abs().mean().detach()

        cont_logits = self.stop_head(ex["continue_states"]).squeeze(-1).float()
        stop_logits = self.stop_head(ex["stop_states"]).squeeze(-1).float()
        stop_bce = 0.5 * (F.softplus(cont_logits).mean() + F.softplus(-stop_logits).mean())

        total_loss = flow_mse + self.cfg.stop_loss_weight * stop_bce
        return {
            "loss": total_loss,
            "flow_mse": flow_mse.detach(),
            "flow_l1": flow_l1,
            "stop_bce": stop_bce.detach(),
            "continue_stop_prob": cont_logits.detach().sigmoid().mean(),
            "final_stop_prob": stop_logits.detach().sigmoid().mean(),
            "target_frames": n_frames,
        }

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
    ) -> tuple[torch.Tensor, str, dict[str, float]]:
        import time

        device = prompt_z.device
        dtype = self.start_speech.dtype
        spk = self._prepare_spk(speaker_emb, 1, device, dtype)
        spk_single = spk[0] if spk is not None else None
        prompt_norm = self.norm_z(prompt_z)

        prefix = self.make_prefix(cond_text_ids, prompt_norm, speaker_emb=spk_single)
        use_cfg = cfg_scale != 1.0
        t_ar, t_flow = 0.0, 0.0

        t0 = time.perf_counter()
        result = self.decoder(inputs_embeds=prefix.unsqueeze(0), use_cache=True)

        uncond_result = None
        qwen_merged = None
        qwen_attn_mask = None
        qwen_all_pos = None
        cur_hidden = None
        len_cond = len(prefix)
        len_uncond = 0

        if use_cfg:
            uncond_prefix = self.make_prefix(uncond_text_ids, prompt_norm, speaker_emb=spk_single)
            len_uncond = len(uncond_prefix)
            uncond_result = self.decoder(inputs_embeds=uncond_prefix.unsqueeze(0), use_cache=True)

            if batch_cfg and len_cond >= len_uncond:
                delta = len_cond - len_uncond
                merged_kv = DynamicCache()
                for layer_idx in range(len(result.past_key_values.key_cache)):
                    ck = result.past_key_values.key_cache[layer_idx]
                    cv = result.past_key_values.value_cache[layer_idx]
                    uk = uncond_result.past_key_values.key_cache[layer_idx]
                    uv = uncond_result.past_key_values.value_cache[layer_idx]
                    if delta > 0:
                        uk = F.pad(uk, (0, 0, delta, 0))
                        uv = F.pad(uv, (0, 0, delta, 0))
                    merged_kv.key_cache.append(torch.cat((ck, uk), dim=0))
                    merged_kv.value_cache.append(torch.cat((cv, uv), dim=0))
                merged_kv._seen_tokens = len_cond
                qwen_merged = merged_kv
                qwen_attn_mask = torch.ones((2, len_cond + max_frames + 1), device=device, dtype=torch.long)
                if delta > 0:
                    qwen_attn_mask[1, :delta] = 0
                qwen_all_pos = torch.arange(len_cond + max_frames + 1, device=device, dtype=torch.long)
                cur_hidden = torch.cat((result.last_hidden_state[:, -1], uncond_result.last_hidden_state[:, -1]), dim=0)
        t_ar += time.perf_counter() - t0

        frames_norm = []
        reason = "frame_cap"
        for step_idx in range(max_frames):
            t_s0 = time.perf_counter()
            if qwen_merged is not None:
                condition = cur_hidden[0:1]
                uncond_condition = cur_hidden[1:2]
            else:
                condition = result.last_hidden_state[:, -1]
                uncond_condition = uncond_result.last_hidden_state[:, -1] if use_cfg else None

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
                if qwen_merged is not None:
                    step_pos = len_cond + step_idx
                    cache_pos = qwen_all_pos[step_pos:step_pos + 1]
                    pos_ids = torch.stack((qwen_all_pos[step_pos], qwen_all_pos[len_uncond + step_idx])).unsqueeze(1)
                    out = self.decoder(
                        inputs_embeds=step_emb.expand(2, -1, -1),
                        attention_mask=qwen_attn_mask[:, :step_pos + 1],
                        position_ids=pos_ids,
                        past_key_values=qwen_merged,
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                    cur_hidden = out.last_hidden_state[:, -1]
                else:
                    result = self.decoder(inputs_embeds=step_emb, past_key_values=result.past_key_values, use_cache=True)
                    if use_cfg:
                        uncond_result = self.decoder(
                            inputs_embeds=step_emb, past_key_values=uncond_result.past_key_values, use_cache=True,
                        )
                if sync_timers and device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_ar += time.perf_counter() - t_a0

        out_z = prompt_z.new_zeros((0, self.cfg.latent_dim)) if not frames_norm else self.denorm_z(torch.cat(frames_norm, dim=0))
        return out_z, reason, {"ar": t_ar, "flow": t_flow}

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def load_pretrained_qwen25_continuous_lm(cfg: Qwen25ContinuousConfig) -> tuple[Qwen25ContinuousLM, object]:
    """Initialize Qwen25ContinuousLM from official Qwen2.5-0.5B-Instruct."""
    model_dir = Path(cfg.model_dir).resolve()
    base_lm = Qwen2ForCausalLM.from_pretrained(model_dir, local_files_only=True, attn_implementation=cfg.attn_implementation)
    qwen = base_lm.model
    emb_rms = qwen.embed_tokens.weight.float().square().mean(dim=-1).sqrt().median().item()
    model = Qwen25ContinuousLM(qwen, cfg, emb_rms=emb_rms)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    return model, tokenizer


def build_empty_qwen25_continuous_lm(cfg: Qwen25ContinuousConfig) -> tuple[Qwen25ContinuousLM, object]:
    """Instantiate architecture from config.json for checkpoint loading."""
    model_dir = Path(cfg.model_dir).resolve()
    q_cfg = Qwen2Config.from_pretrained(model_dir, local_files_only=True)
    q_cfg._attn_implementation = cfg.attn_implementation
    qwen = Qwen2Model(q_cfg)
    model = Qwen25ContinuousLM(qwen, cfg)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    return model, tokenizer
