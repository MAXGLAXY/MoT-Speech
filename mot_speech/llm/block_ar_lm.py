"""Phase 7 I1: Two-Timescale Block-AR MoT LM (6.25 Hz Speech LM + 12.5 Hz Acoustic Emission).

Preserves W_text 100% frozen (LoRA-OFF diff == 0.0) and leaves downstream A1 + Flow + HiFT untouched.
Pairs consecutive K=2 12.5 Hz frames into 6.25 Hz blocks (160 ms) with FULL-BLOCK feedback:
  concat([z_{2b}, z_{2b+1}]) in R^256 -> frame_in_blk -> speech_decoder (2x fewer AR steps!)

Supports two intra-block emission modes for controlled ablation:
  - "micro_ar" : 128d PromptCrossAttnFlowHead + sub_cond_mlp([h_t, z_{2b}]) -> causal z_{2b} then z_{2b+1}
  - "joint256" : 256d PromptCrossAttnFlowHead jointly predicts [z_{2b}, z_{2b+1}] in 1 ODE solve (2x fewer FlowHead calls)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from mot_speech.llm.mot_continuous_lm import MoTContinuousConfig, MoTContinuousLM, load_lora_into_mot_state
from mot_speech.llm.prompt_flow_head import PromptCrossAttnFlowHead
from transformers import Qwen2Config
from mot_speech.llm.qwen25_continuous_lm import RMSNorm


def pack_z_blocks(z_norm: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packs [B, T, 128] -> [B, ceil(T/2), 256], blk_lens [B], slot_valid [B, ceil(T/2), 2]."""
    lengths = lengths.to(device=z_norm.device, dtype=torch.long)
    bsz, t_max, d = z_norm.shape
    t_pad = t_max + (t_max % 2)
    if t_pad > t_max:
        z_norm = F.pad(z_norm, (0, 0, 0, 1))
    b_max = t_pad // 2
    z_blk = z_norm.view(bsz, b_max, 2 * d)
    blk_lens = (lengths + 1) // 2

    pos = torch.arange(2 * b_max, device=z_norm.device).unsqueeze(0)
    frame_valid = pos < lengths.unsqueeze(1)
    slot_valid = frame_valid.view(bsz, b_max, 2)
    # Zero out padded tail frame inside block
    z_blk = torch.where(slot_valid.repeat_interleave(d, dim=-1), z_blk, torch.zeros_like(z_blk))
    return z_blk, blk_lens, slot_valid


class BlockMoTContinuousLM(MoTContinuousLM):
    """6.25 Hz (K=2) Two-Timescale Block-AR extension of MoTContinuousLM."""

    def __init__(self, text_qwen, speech_qwen, cfg: MoTContinuousConfig, block_mode: str = "micro_ar", emb_rms: float = 0.015):
        super().__init__(text_qwen, speech_qwen, cfg, emb_rms=emb_rms)
        if block_mode not in ("micro_ar", "joint256"):
            raise ValueError(f"Unsupported block_mode={block_mode!r}")
        self.block_mode = block_mode
        hidden = speech_qwen.config.hidden_size

        # Full-block 256d -> hidden input projector (6.25 Hz)
        self.frame_in_blk = nn.Sequential(
            nn.Linear(2 * cfg.latent_dim, cfg.frame_hidden),
            nn.SiLU(),
            nn.Linear(cfg.frame_hidden, hidden),
        )
        self.speech_norm_blk = RMSNorm(hidden)
        with torch.no_grad():
            self.speech_norm_blk.weight.fill_(float(emb_rms))

        if block_mode == "micro_ar":
            self.sub_cond_mlp = nn.Sequential(
                nn.LayerNorm(hidden + cfg.latent_dim),
                nn.Linear(hidden + cfg.latent_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
            )
            nn.init.zeros_(self.sub_cond_mlp[-1].weight)
            nn.init.zeros_(self.sub_cond_mlp[-1].bias)
            self.sub_gate = nn.Parameter(torch.tensor(0.5))
        else:
            # Joint 256d FlowHead predicting both slots in 1 solve
            self.flow_head_256 = PromptCrossAttnFlowHead(
                cond_dim=hidden,
                latent_dim=2 * cfg.latent_dim,
                hidden_dim=cfg.flow_hidden,
                ffn_dim=cfg.flow_ffn,
                num_layers=cfg.flow_layers,
                tla_target_dim=0,
            )

    def init_from_125hz_ckpt(self, ckpt_path: str) -> None:
        """Warm-starts strictly from a locked 12.5 Hz MoTContinuousLM checkpoint."""
        pkg = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        raw_sd = dict(pkg["model"])
        # Load compatible base 12.5 Hz weights first
        missing, unexpected = load_lora_into_mot_state(self, raw_sd)
        # Filter expected new block-level modules from missing check
        expected_prefixes = ("frame_in_blk.", "speech_norm_blk.", "sub_cond_mlp.", "sub_gate", "flow_head_256.")
        bad_missing = [k for k in missing if not k.startswith(expected_prefixes)]
        if bad_missing or unexpected:
            raise RuntimeError(f"Unexpected state mismatch: missing={bad_missing}, unexpected={unexpected}")

        with torch.no_grad():
            # Initialize 256d block input projection from [0.5*W, 0.5*W]
            w0 = self.frame_in[0].weight.data
            self.frame_in_blk[0].weight.data.copy_(0.5 * torch.cat([w0, w0], dim=1))
            self.frame_in_blk[0].bias.data.copy_(self.frame_in[0].bias.data)
            self.frame_in_blk[2].weight.data.copy_(self.frame_in[2].weight.data)
            self.frame_in_blk[2].bias.data.copy_(self.frame_in[2].bias.data)
            self.speech_norm_blk.weight.data.copy_(self.speech_norm.weight.data)

            if self.block_mode == "joint256":
                fh128 = self.flow_head
                fh256 = self.flow_head_256
                fh256.cond_proj.load_state_dict(fh128.cond_proj.state_dict())
                fh256.time_mlp.load_state_dict(fh128.time_mlp.state_dict())
                fh256.blocks.load_state_dict(fh128.blocks.state_dict())
                fh256.final_adaln.load_state_dict(fh128.final_adaln.state_dict())
                fh256.prompt_kv.load_state_dict(fh128.prompt_kv.state_dict())
                fh256.cond_xattn.load_state_dict(fh128.cond_xattn.state_dict())
                fh256.x_xattn.load_state_dict(fh128.x_xattn.state_dict())
                # Replicate 128d input/output projections to 256d symmetrically
                fh256.x_proj.weight.data.copy_(0.5 * torch.cat([fh128.x_proj.weight.data, fh128.x_proj.weight.data], dim=1))
                fh256.x_proj.bias.data.copy_(fh128.x_proj.bias.data)
                fh256.out_proj.weight.data.copy_(torch.cat([fh128.out_proj.weight.data, fh128.out_proj.weight.data], dim=0))
                fh256.out_proj.bias.data.copy_(torch.cat([fh128.out_proj.bias.data, fh128.out_proj.bias.data], dim=0))
                fh256.prompt_enc[0].weight.data.copy_(torch.cat([fh128.prompt_enc[0].weight.data, fh128.prompt_enc[0].weight.data], dim=0))
                fh256.prompt_enc[0].bias.data.copy_(torch.cat([fh128.prompt_enc[0].bias.data, fh128.prompt_enc[0].bias.data], dim=0))
                fh256.prompt_enc[1].weight.data.copy_(0.5 * torch.cat([fh128.prompt_enc[1].weight.data, fh128.prompt_enc[1].weight.data], dim=1))
                fh256.prompt_enc[1].bias.data.copy_(fh128.prompt_enc[1].bias.data)
                fh256.prompt_enc[3].load_state_dict(fh128.prompt_enc[3].state_dict())

    def embed_blocks(self, z_blk: torch.Tensor) -> torch.Tensor:
        return self.speech_norm_blk(self.frame_in_blk(z_blk.to(dtype=self.frame_in_blk[0].weight.dtype)))

    def _build_blk_prefix(self, prompt_z_blk: torch.Tensor, speaker_emb_single: torch.Tensor | None) -> torch.Tensor:
        parts = []
        if speaker_emb_single is not None and self.speaker_prefix_mlp is not None:
            parts.append(self.speaker_prefix_mlp(speaker_emb_single.unsqueeze(0)))
        parts.append(self.start_speech)
        if prompt_z_blk.shape[0] > 0:
            parts.append(self.embed_blocks(prompt_z_blk))
        return torch.cat(parts, dim=0)

    def frame_conditions_blk(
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
        bsz = len(cond_text_ids)
        device = prompt_z.device
        chosen_text = tuple(
            uncond_text_ids[i] if (drop_text_flags is not None and drop_text_flags[i]) else cond_text_ids[i]
            for i in range(bsz)
        )
        text_kv, text_mask, text_lengths = self._encode_text_kv_left_padded(chosen_text)
        max_t = text_mask.shape[1]

        spk_batch = self._prepare_spk(speaker_emb, bsz, device, self.start_speech.dtype)
        p_norm_full = self.norm_z(prompt_z)
        t_norm_full = self.norm_z(target_z)
        p_blk_all, p_blk_lens, _ = pack_z_blocks(p_norm_full, prompt_lengths)
        t_blk_all, t_blk_lens, t_slot_valid = pack_z_blocks(t_norm_full, target_lengths)

        speech_seqs, sp_prefix_lens = [], []
        targets_blk, valid_slots, p_norms_128, p_norms_blk, f_bidx = [], [], [], [], []
        for i in range(bsz):
            lp_raw = int(prompt_lengths[i])
            lp_b = int(p_blk_lens[i])
            lt_b = int(t_blk_lens[i])
            spk_i = spk_batch[i] if spk_batch is not None else None
            sp_prefix = self._build_blk_prefix(p_blk_all[i, :lp_b], spk_i)

            t_in = t_blk_all[i, :lt_b]
            if self.training and apply_hist_noise:
                if self.cfg.hist_noise_max > 0 and torch.rand((), device=device).item() < self.cfg.hist_noise_prob:
                    sigma = torch.rand((), device=device).item() * self.cfg.hist_noise_max
                    t_in = t_in + sigma * torch.randn_like(t_in)
                if getattr(self.cfg, "hist_mask_prob", 0.0) > 0:
                    keep = (torch.rand(lt_b, 1, device=device) >= self.cfg.hist_mask_prob).to(t_in.dtype)
                    t_in = t_in * keep

            sp_prefix_lens.append(len(sp_prefix))
            speech_seqs.append(torch.cat((sp_prefix, self.embed_blocks(t_in).to(dtype=sp_prefix.dtype)), dim=0))
            targets_blk.append(t_blk_all[i, :lt_b])
            valid_slots.append(t_slot_valid[i, :lt_b])
            p_norms_128.append(p_norm_full[i, :lp_raw])
            p_norms_blk.append(p_blk_all[i, :lp_b])
            f_bidx.append(torch.full((lt_b,), i, device=device, dtype=torch.long))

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
            use_cache=True,
        )
        hidden = sp_dec_out.last_hidden_state

        frames, continue_states, stop_states = [], [], []
        for i, (splen, tb) in enumerate(zip(sp_prefix_lens, targets_blk)):
            lb = len(tb)
            states = hidden[i, splen - 1 : splen + lb]
            frames.append(states[:-1])
            continue_states.append(states[:-1])
            stop_states.append(states[-1])

        max_lp_128 = max(p.shape[0] for p in p_norms_128)
        p_pad_128 = torch.zeros(bsz, max_lp_128, self.cfg.latent_dim, device=device, dtype=p_norms_128[0].dtype)
        p_mask_128 = torch.zeros(bsz, max_lp_128, device=device, dtype=torch.bool)
        for i, pn in enumerate(p_norms_128):
            p_pad_128[i, : pn.shape[0]] = pn
            p_mask_128[i, : pn.shape[0]] = True

        max_lp_b = max(p.shape[0] for p in p_norms_blk)
        p_pad_b = torch.zeros(bsz, max_lp_b, 2 * self.cfg.latent_dim, device=device, dtype=p_norms_blk[0].dtype)
        p_mask_b = torch.zeros(bsz, max_lp_b, device=device, dtype=torch.bool)
        for i, pn in enumerate(p_norms_blk):
            p_pad_b[i, : pn.shape[0]] = pn
            p_mask_b[i, : pn.shape[0]] = True

        return {
            "condition": torch.cat(frames, dim=0),
            "continue_states": torch.cat(continue_states, dim=0),
            "stop_states": torch.stack(stop_states, dim=0),
            "targets_blk": torch.cat(targets_blk, dim=0),
            "valid_slots": torch.cat(valid_slots, dim=0),
            "target_frames": int(target_lengths.sum().item()),
            "target_blocks": sum(len(x) for x in targets_blk),
            "prompt_z_norm_128": p_pad_128,
            "prompt_mask_128": p_mask_128,
            "prompt_z_norm_blk": p_pad_b,
            "prompt_mask_blk": p_mask_b,
            "frame_batch_idx": torch.cat(f_bidx, dim=0),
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

        ex = self.frame_conditions_blk(
            cond_text_ids, uncond_text_ids, prompt_z, prompt_lengths, target_z, target_lengths,
            speaker_emb=speaker_emb, drop_text_flags=drop_text_flags, apply_hist_noise=apply_hist_noise,
        )
        cond_blk = ex["condition"]  # [B_tot, H]
        t_blk = ex["targets_blk"]   # [B_tot, 256]
        v_slots = ex["valid_slots"] # [B_tot, 2]
        fidx = ex["frame_batch_idx"]
        d = self.cfg.latent_dim
        m_rep = self.cfg.flow_mult if self.training else 1
        sig = self.cfg.sigma_min

        if self.block_mode == "micro_ar":
            # Slot 0 (all blocks) + Slot 1 (valid blocks, conditioned on [h_t, z0])
            x1_0 = t_blk[:, :d]
            x1_1_all = t_blk[:, d:]
            m1 = v_slots[:, 1]

            z0_ctx = x1_0[m1]
            if self.training:
                z0_ctx = z0_ctx + 0.05 * torch.randn_like(z0_ctx)
            h1_in = torch.cat([cond_blk[m1].float(), z0_ctx.float()], dim=-1).to(dtype=cond_blk.dtype)
            cond_1 = cond_blk[m1] + self.sub_gate.to(dtype=cond_blk.dtype) * self.sub_cond_mlp(h1_in)

            cond_cat = torch.cat([cond_blk, cond_1], dim=0)
            x1_cat = torch.cat([x1_0, x1_1_all[m1]], dim=0)
            fidx_cat = torch.cat([fidx, fidx[m1]], dim=0)

            kp_b, vp_b, pm_b = self.flow_head.encode_prompt_kv(
                ex["prompt_z_norm_128"].to(dtype=cond_cat.dtype), ex["prompt_mask_128"]
            )
            kp_f, vp_f, pm_f = kp_b[fidx_cat], vp_b[fidx_cat], pm_b[fidx_cat]
            c_proj = self.flow_head.project_cond_with_prompt(cond_cat, (kp_f, vp_f, pm_f))

            n_fr = x1_cat.shape[0]
            if m_rep > 1:
                c_rep = c_proj.repeat_interleave(m_rep, dim=0)
                x1_rep = x1_cat.repeat_interleave(m_rep, dim=0)
                pkv_rep = (kp_f.repeat_interleave(m_rep, dim=0), vp_f.repeat_interleave(m_rep, dim=0), pm_f.repeat_interleave(m_rep, dim=0))
                strata = torch.arange(m_rep, device=x1_cat.device, dtype=torch.float32).unsqueeze(0)
                t = ((strata + torch.rand((n_fr, m_rep), device=x1_cat.device, dtype=torch.float32)) / float(m_rep)).reshape(-1)
            else:
                c_rep, x1_rep, pkv_rep = c_proj, x1_cat, (kp_f, vp_f, pm_f)
                t = torch.rand(n_fr, device=x1_cat.device, dtype=torch.float32)

            x0 = torch.randn_like(x1_rep)
            xt = (1.0 - (1.0 - sig) * t[:, None]) * x0 + t[:, None] * x1_rep
            ut = x1_rep - (1.0 - sig) * x0
            vp = self.flow_head.forward_from_projected_with_prompt(xt.to(dtype=c_rep.dtype), t, c_rep, pkv_rep)
            flow_mse = (vp.float() - ut.float()).pow(2).mean()
            cos_loss = x1_rep.new_tensor(0.0, dtype=torch.float32)
            if self.cfg.flow_cos_weight > 0:
                x1_pred = xt.float() + (1.0 - t[:, None]) * vp.float()
                cos_loss = (1.0 - F.cosine_similarity(x1_pred, x1_rep.float(), dim=-1)).mean()
        else:
            # joint256
            fh = self.flow_head_256
            kp_b, vp_b, pm_b = fh.encode_prompt_kv(
                ex["prompt_z_norm_blk"].to(dtype=cond_blk.dtype), ex["prompt_mask_blk"]
            )
            kp_f, vp_f, pm_f = kp_b[fidx], vp_b[fidx], pm_b[fidx]
            c_proj = fh.project_cond_with_prompt(cond_blk, (kp_f, vp_f, pm_f))

            n_b = t_blk.shape[0]
            if m_rep > 1:
                c_rep = c_proj.repeat_interleave(m_rep, dim=0)
                x1_rep = t_blk.repeat_interleave(m_rep, dim=0)
                slot_rep = v_slots.repeat_interleave(m_rep, dim=0)
                pkv_rep = (kp_f.repeat_interleave(m_rep, dim=0), vp_f.repeat_interleave(m_rep, dim=0), pm_f.repeat_interleave(m_rep, dim=0))
                strata = torch.arange(m_rep, device=t_blk.device, dtype=torch.float32).unsqueeze(0)
                t = ((strata + torch.rand((n_b, m_rep), device=t_blk.device, dtype=torch.float32)) / float(m_rep)).reshape(-1)
            else:
                c_rep, x1_rep, slot_rep, pkv_rep = c_proj, t_blk, v_slots, (kp_f, vp_f, pm_f)
                t = torch.rand(n_b, device=t_blk.device, dtype=torch.float32)

            x0 = torch.randn_like(x1_rep)
            xt = (1.0 - (1.0 - sig) * t[:, None]) * x0 + t[:, None] * x1_rep
            ut = x1_rep - (1.0 - sig) * x0
            vp = fh.forward_from_projected_with_prompt(xt.to(dtype=c_rep.dtype), t, c_rep, pkv_rep)

            dim_mask = slot_rep.repeat_interleave(d, dim=-1).float()
            sq = (vp.float() - ut.float()).pow(2) * dim_mask
            flow_mse = sq.sum() / dim_mask.sum().clamp_min(1.0)
            cos_loss = x1_rep.new_tensor(0.0, dtype=torch.float32)
            if self.cfg.flow_cos_weight > 0:
                x1_pred = xt.float() + (1.0 - t[:, None]) * vp.float()
                c0 = 1.0 - F.cosine_similarity(x1_pred[:, :d], x1_rep[:, :d].float(), dim=-1)
                c1 = 1.0 - F.cosine_similarity(x1_pred[:, d:], x1_rep[:, d:].float(), dim=-1)
                w0 = slot_rep[:, 0].float()
                w1 = slot_rep[:, 1].float()
                cos_loss = ((c0 * w0).sum() + (c1 * w1).sum()) / (w0.sum() + w1.sum()).clamp_min(1.0)

        cont_logits = self.stop_head(ex["continue_states"]).squeeze(-1).float()
        stop_logits = self.stop_head(ex["stop_states"]).squeeze(-1).float()
        stop_bce = 0.5 * (
            F.binary_cross_entropy_with_logits(cont_logits, torch.zeros_like(cont_logits))
            + F.binary_cross_entropy_with_logits(stop_logits, torch.ones_like(stop_logits))
        )
        total_loss = flow_mse + self.cfg.flow_cos_weight * cos_loss + self.cfg.stop_loss_weight * stop_bce
        return {
            "loss": total_loss,
            "flow_mse": flow_mse.detach(),
            "stop_bce": stop_bce.detach(),
            "target_frames": ex["target_frames"],
            "target_blocks": ex["target_blocks"],
        }


def build_block_mot_from_ckpt(ckpt_path: str, model_dir: str, device: torch.device, dtype: str = "fp32"):
    """Loads a saved BlockMoTContinuousLM checkpoint for inference/evaluation."""
    from transformers import AutoTokenizer, Qwen2Model
    pkg = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = MoTContinuousConfig(**pkg["config"])
    block_mode = pkg.get("block_mode", "micro_ar")
    q_cfg = Qwen2Config.from_pretrained(model_dir, local_files_only=True)
    q_cfg._attn_implementation = "sdpa"
    text_qwen = Qwen2Model.from_pretrained(model_dir, config=q_cfg, torch_dtype=torch.float32)
    speech_qwen = Qwen2Model(q_cfg).to(dtype=torch.float32)
    model = BlockMoTContinuousLM(text_qwen, speech_qwen, cfg, block_mode=block_mode)
    missing, unexpected = load_lora_into_mot_state(model, pkg["model"])
    if missing or unexpected:
        raise RuntimeError(f"Load block ckpt mismatch: missing={missing}, unexpected={unexpected}")
    if dtype == "bf16":
        model = model.to(dtype=torch.bfloat16)
    model = model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    return model, tok
