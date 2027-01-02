"""N2.5 RTF Benchmark: Eager vs StaticCache + Pure CUDA Graph AR decode on GPU 1 (zero Python.h/Triton needed)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers.cache_utils import StaticCache

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.mimi_vae import HOP, SR
from mot_speech.codec.mimi_vae_v2 import load_mimi_vae_v2
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair

ROOT = Path.home() / "projects/cosyvoice2-speed"


class StaticCUDAGraphDecoder:
    """Wraps 1-step B=2 speech_decoder + StaticCache inside a pure torch.cuda.CUDAGraph."""

    def __init__(self, speech_decoder, max_cache_len: int = 512, device: torch.device = torch.device("cuda:0"), dtype: torch.dtype = torch.float32):
        self.speech_decoder = speech_decoder
        self.max_cache_len = max_cache_len
        self.device = device
        self.dtype = dtype
        hidden = speech_decoder.config.hidden_size
        self.static_cache = StaticCache(
            config=speech_decoder.config, max_batch_size=2, max_cache_len=max_cache_len, device=device, dtype=dtype
        )
        # Static input/output buffers for graph capture & replay
        self.buf_emb = torch.zeros((2, 1, hidden), device=device, dtype=dtype)
        self.buf_mask = torch.zeros((2, 1, 1, max_cache_len), device=device, dtype=dtype)
        self.buf_pos = torch.zeros((2, 1), device=device, dtype=torch.long)
        self.buf_cpos = torch.zeros((1,), device=device, dtype=torch.long)
        self.buf_out = torch.zeros((2, hidden), device=device, dtype=dtype)

        # Warmup on a side stream, then capture CUDA graph
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                _ = self.speech_decoder(
                    inputs_embeds=self.buf_emb,
                    attention_mask=self.buf_mask,
                    position_ids=self.buf_pos,
                    past_key_values=self.static_cache,
                    cache_position=self.buf_cpos,
                    use_cache=True,
                )
        torch.cuda.current_stream(device=device).wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.inference_mode():
            out = self.speech_decoder(
                inputs_embeds=self.buf_emb,
                attention_mask=self.buf_mask,
                position_ids=self.buf_pos,
                past_key_values=self.static_cache,
                cache_position=self.buf_cpos,
                use_cache=True,
            ).last_hidden_state[:, -1]
            self.buf_out.copy_(out)
        torch.cuda.synchronize(device)

    @torch.inference_mode()
    def step(self, step_emb: torch.Tensor, cache_idx: int, pos_2: torch.Tensor) -> torch.Tensor:
        self.buf_emb.copy_(step_emb)
        self.buf_mask[:, :, :, cache_idx] = 0.0
        self.buf_cpos.fill_(cache_idx)
        self.buf_pos[:, 0].copy_(pos_2)
        self.graph.replay()
        return self.buf_out


@torch.inference_mode()
def generate_latents_cudagraph(
    model,
    cg_dec: StaticCUDAGraphDecoder,
    cond_text_ids: torch.Tensor,
    uncond_text_ids: torch.Tensor,
    prompt_z: torch.Tensor,
    *,
    speaker_emb: torch.Tensor | None = None,
    min_frames: int = 4,
    max_frames: int = 200,
    stop_threshold: float = 0.5,
    cfg_scale: float = 1.5,
    nfe: int = 4,
    noise_scale: float = 0.5,
    sway_coef: float = -0.5,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, str, dict[str, float]]:
    device = prompt_z.device
    dtype = model.start_speech.dtype
    spk = model._prepare_spk(speaker_emb, 1, device, dtype)
    spk_single = spk[0] if spk is not None else None
    prompt_norm = model.norm_z(prompt_z)
    sp_prefix = model._build_speech_prefix(prompt_norm, spk_single)
    len_sp_pre = len(sp_prefix)

    t0 = time.perf_counter()
    cg_dec.static_cache.reset()
    text_kv, text_mask, text_lens = model._encode_text_kv_left_padded((cond_text_ids, uncond_text_ids))
    max_t = int(text_mask.shape[1])
    for l_idx in range(len(text_kv.key_cache)):
        cg_dec.static_cache.key_cache[l_idx][:, :, :max_t, :].copy_(text_kv.key_cache[l_idx])
        cg_dec.static_cache.value_cache[l_idx][:, :, :max_t, :].copy_(text_kv.value_cache[l_idx])

    max_cache_len = cg_dec.max_cache_len
    sp_in = sp_prefix.unsqueeze(0).expand(2, -1, -1)
    len_cond_total = max_t + len_sp_pre
    assert len_cond_total + max_frames + 1 <= max_cache_len, f"seq {len_cond_total + max_frames} > {max_cache_len}"

    neg_inf = torch.finfo(dtype).min
    valid_kv = torch.zeros((2, max_cache_len), device=device, dtype=torch.bool)
    valid_kv[:, :max_t] = text_mask.bool()
    valid_kv[:, max_t:len_cond_total] = True

    s_off = torch.arange(len_sp_pre, device=device, dtype=torch.long)
    prefill_pos = text_lens[:, None] + s_off[None, :]
    prefill_cpos = torch.arange(max_t, len_cond_total, device=device, dtype=torch.long)
    k_idx = torch.arange(max_cache_len, device=device, dtype=torch.long)[None, :]
    allow_prefill = valid_kv[:, None, :] & (k_idx[None, :, :] <= prefill_cpos[:, None])
    prefill_mask_4d = torch.where(allow_prefill[:, None, :, :], torch.zeros((), device=device, dtype=dtype), torch.full((), neg_inf, device=device, dtype=dtype))

    sp_out = model.speech_decoder(
        inputs_embeds=sp_in,
        attention_mask=prefill_mask_4d,
        position_ids=prefill_pos,
        past_key_values=cg_dec.static_cache,
        cache_position=prefill_cpos,
        use_cache=True,
    )
    cur_hidden = sp_out.last_hidden_state[:, -1]
    base_pos = text_lens + len_sp_pre

    # Initialize graph's static mask buffer for the decode loop
    cg_dec.buf_mask.copy_(torch.where(valid_kv[:, None, None, :], torch.zeros((), device=device, dtype=dtype), torch.full((), neg_inf, device=device, dtype=dtype)))
    t_ar = time.perf_counter() - t0
    t_flow = 0.0

    prompt_kv = model.flow_head.encode_prompt_kv(prompt_norm.to(dtype=dtype).unsqueeze(0), None) if hasattr(model.flow_head, "encode_prompt_kv") else None

    frames_norm = []
    reason = "frame_cap"
    for step_idx in range(max_frames):
        t_s0 = time.perf_counter()
        condition = cur_hidden[0:1]
        uncond_condition = cur_hidden[1:2]
        if step_idx >= min_frames:
            if model.stop_head(condition).float().sigmoid().item() >= stop_threshold:
                reason = "model_stop"
                t_ar += time.perf_counter() - t_s0
                break
        t_ar += time.perf_counter() - t_s0

        t_f0 = time.perf_counter()
        if prompt_kv is not None:
            z_next = model.flow_head.sample_with_prompt(
                condition, uncond_condition, prompt_kv,
                cfg_scale=cfg_scale, nfe=nfe, noise_scale=noise_scale, sway_coef=sway_coef, generator=generator,
            )
        else:
            z_next = model.flow_head.sample(
                condition, uncond_condition,
                cfg_scale=cfg_scale, nfe=nfe, noise_scale=noise_scale, sway_coef=sway_coef, generator=generator,
            )
        t_flow += time.perf_counter() - t_f0
        frames_norm.append(z_next)

        if step_idx + 1 < max_frames:
            t_a0 = time.perf_counter()
            step_emb = model.embed_latents(z_next).to(dtype=dtype).unsqueeze(1).expand(2, -1, -1)
            cur_hidden = cg_dec.step(step_emb, len_cond_total + step_idx, base_pos + step_idx)
            t_ar += time.perf_counter() - t_a0

    out_z = prompt_z.new_zeros((0, model.cfg.latent_dim)) if not frames_norm else model.denorm_z(torch.cat(frames_norm, dim=0))
    return out_z, reason, {"ar": t_ar, "flow": t_flow}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs/mot-v1/phase2-1b-prompt-xattn-2ep/best.pt")
    ap.add_argument("--n-pairs", type=int, default=15)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    model_dir = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
    bench = ROOT / "runs/mot-v1/benchmarks"
    vae_v1 = ROOT / "runs/mimi-vae/mimi-vae-128d-v1/last.pt"
    vae_v2 = ROOT / "runs/mimi-vae/mimi-vae-128d-v2-511h-45k/best.pt"
    mimi_dir = ROOT / "pretrained_models/mimi"

    ds = json.loads((bench / "dev200.json").read_text(encoding="utf-8"))
    utts, pairs = ds["utterances"], ds["pairs"][:args.n_pairs]
    lats = torch.load(bench / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(bench / "spk_dev200.pt", map_location="cpu", weights_only=True)

    model, tok = load_mot_lm_from_ckpt(str(args.ckpt), str(model_dir), device="cuda:0", dtype_str="fp32")
    vae = load_mimi_vae_v2(str(vae_v2), v1_checkpoint=str(vae_v1), device="cuda:0", mimi_dir=str(mimi_dir))
    cg_dec = StaticCUDAGraphDecoder(model.speech_decoder, max_cache_len=512, device=device, dtype=torch.float32)

    def run_mode(mode: str):
        for _ in range(2):
            p0 = pairs[0]
            pu, tu = utts[p0["prompt_utt_id"]], utts[p0["target_utt_id"]]
            cid, uid = tokenize_text_pair(tok, pu["text"], tu["text"], device)
            pz = lats[p0["prompt_utt_id"]].to(device=device, dtype=torch.float32)
            spk = spks[p0["prompt_utt_id"]].to(device=device, dtype=torch.float32)
            gen = torch.Generator(device=device).manual_seed(42)
            if mode == "eager":
                model.generate_latents(cid, uid, pz, speaker_emb=spk, min_frames=4, max_frames=200, cfg_scale=1.5, nfe=4, noise_scale=0.5, sway_coef=-0.5, generator=gen)
            else:
                generate_latents_cudagraph(model, cg_dec, cid, uid, pz, speaker_emb=spk, min_frames=4, max_frames=200, cfg_scale=1.5, nfe=4, noise_scale=0.5, sway_coef=-0.5, generator=gen)
        torch.cuda.synchronize(device)

        tot_ar, tot_flow, tot_dec, tot_dur = 0.0, 0.0, 0.0, 0.0
        zs = []
        for idx, p in enumerate(pairs):
            pu, tu = utts[p["prompt_utt_id"]], utts[p["target_utt_id"]]
            cid, uid = tokenize_text_pair(tok, pu["text"], tu["text"], device)
            pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
            spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
            gen = torch.Generator(device=device).manual_seed(42 + idx)

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            if mode == "eager":
                gz, _, lm_t = model.generate_latents(cid, uid, pz, speaker_emb=spk, min_frames=4, max_frames=200, cfg_scale=1.5, nfe=4, noise_scale=0.5, sway_coef=-0.5, generator=gen)
            else:
                gz, _, lm_t = generate_latents_cudagraph(model, cg_dec, cid, uid, pz, speaker_emb=spk, min_frames=4, max_frames=200, cfg_scale=1.5, nfe=4, noise_scale=0.5, sway_coef=-0.5, generator=gen)
            torch.cuda.synchronize(device)
            t_lm = time.perf_counter() - t0

            t_d0 = time.perf_counter()
            z_cat = torch.cat([pz.float(), gz.float()], dim=0).unsqueeze(0)
            wav_full, _ = vae.decode(z_cat)
            wav_out = wav_full[0, :, pz.shape[0] * HOP:]
            torch.cuda.synchronize(device)
            t_dec = time.perf_counter() - t_d0

            dur = max(1e-6, wav_out.shape[-1] / float(SR))
            raw = max(1e-9, lm_t["ar"] + lm_t["flow"])
            tot_ar += t_lm * (lm_t["ar"] / raw)
            tot_flow += t_lm * (lm_t["flow"] / raw)
            tot_dec += t_dec
            tot_dur += dur
            zs.append(gz.cpu())
        return {
            "n_pairs": len(pairs),
            "total_dur_sec": round(tot_dur, 2),
            "ar_rtf": round(tot_ar / tot_dur, 4),
            "flow_rtf": round(tot_flow / tot_dur, 4),
            "dec_rtf": round(tot_dec / tot_dur, 4),
            "total_rtf": round((tot_ar + tot_flow + tot_dec) / tot_dur, 4),
        }, zs

    res_eager, zs_eager = run_mode("eager")
    res_cg, zs_cg = run_mode("cudagraph")

    max_diff = 0.0
    len_matches = 0
    for a, b in zip(zs_eager, zs_cg):
        if a.shape == b.shape:
            len_matches += 1
            max_diff = max(max_diff, float((a - b).abs().max().item()))
    out = {
        "eager": res_eager,
        "static_cudagraph": res_cg,
        "speedup_total": round(res_eager["total_rtf"] / max(1e-6, res_cg["total_rtf"]), 2),
        "speedup_ar": round(res_eager["ar_rtf"] / max(1e-6, res_cg["ar_rtf"]), 2),
        "len_matches": f"{len_matches}/{len(pairs)}",
        "z_max_abs_diff_matched": round(max_diff, 5),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
