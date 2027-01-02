"""Step 1: Zero-training pure PyTorch Eager speed benchmark for E3-AR4-FramePar + NAR4.

Strictly controlled variables:
  - Same GPU (RTX 3090 GPU 1 via CUDA_VISIBLE_DEVICES=1)
  - Pure PyTorch Eager (NO CUDA Graph, NO torch.compile, NO vLLM, NO TensorRT)
  - Fixed 300 DAC frames = 4.00s audio (matching CosyVoice 2 4.60s baseline)
  - Compares:
      1. E2B (G=3, K=8 serial -> 24+1 Local steps/group, 216.7 steps/s)
      2. E3-AR4 + NAR4 (G=3, K=4 serial -> 12+1 Local steps/group, 116.7 steps/s)
      3. E3-AR8-FramePar (G=3, K=8 codebook-seq / 3-frame-par -> 8+1 Local steps/group, 83.3 steps/s)
      4. NEW: E3-AR4-FramePar (4L Local) + NAR4 (4+1 Local steps/group, 50.0 steps/s)
      5. NEW: E3-AR4-FramePar (2L Local) + NAR4 (4+1 Local steps/group, 50.0 steps/s, 2L shallow)
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2Model
from transformers.cache_utils import DynamicCache

from mot_speech.codec.dac_backend import DACBackend
from mot_speech.llm.dac_lm import DACSpeechLM
from mot_speech.llm.dac_nar import DACNARRefiner


def build_qwen2(model_dir: Path, attn_impl: str = "sdpa") -> Qwen2Model:
    cfg = Qwen2Config.from_pretrained(str(model_dir / "CosyVoice-BlankEN"))
    cfg._attn_implementation = attn_impl
    return Qwen2Model(cfg)


class FrameParLocalTransformer(nn.Module):
    """Codebook-Sequential, 3-Frame-Parallel LocalTransformer (only K_c steps/group instead of 3*K_c).

    At step k in 0..K_c-1:
      - Takes previous codebook's 3-frame embeddings (summed/projected into 1 token)
      - Runs L causal Transformer layers with incremental KV-cache
      - Predicts all 3 frames of codebook k in parallel via 3 linear heads [3, V]!
    """

    def __init__(self, qwen_size=896, codebooks=4, group_size=3, vocab_size=1024,
                 layers=4, hidden_size=512, attention_heads=8, ffn_size=2048):
        super().__init__()
        self.codebooks = codebooks
        self.group_size = group_size
        self.vocab_size = vocab_size
        self.num_layers = layers
        self.hidden_size = hidden_size
        self.num_heads = attention_heads
        self.head_dim = hidden_size // attention_heads
        self.max_len = codebooks + 1  # prev_frame + K_c codebook steps

        self.sem_context = nn.Linear(512, hidden_size)
        self.ac_context = nn.Linear(qwen_size - 512, hidden_size)
        self.code_emb = nn.Embedding(codebooks * vocab_size, hidden_size)
        self.frame_pos = nn.Parameter(torch.zeros(group_size, hidden_size))
        self.step_pos = nn.Embedding(codebooks, hidden_size)
        self.start = nn.Parameter(torch.zeros(hidden_size))
        self.prev_frame_pos = nn.Parameter(torch.zeros(hidden_size))
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                hidden_size, attention_heads, dim_feedforward=ffn_size,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(hidden_size)
        # Parallel 3-frame output head per codebook: hidden -> 3 * vocab_size
        self.heads = nn.ModuleList(nn.Linear(hidden_size, group_size * vocab_size) for _ in range(codebooks))
        self.register_buffer("cb_offsets", torch.arange(codebooks) * vocab_size, persistent=False)

    def _step_layers(self, x, pos, k_cache, v_cache):
        bsz = x.shape[0]
        for idx, layer in enumerate(self.layers):
            h = layer.norm1(x)
            qkv = F.linear(h, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
            k_cache[idx, :, :, pos:pos + 1, :] = k
            v_cache[idx, :, :, pos:pos + 1, :] = v
            attn = F.scaled_dot_product_attention(
                q, k_cache[idx, :, :, :pos + 1, :], v_cache[idx, :, :, :pos + 1, :], dropout_p=0.0,
            )
            attn = attn.transpose(1, 2).contiguous().view(bsz, 1, self.hidden_size)
            x = x + layer.self_attn.out_proj(attn)
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        return self.norm(x[:, 0])

    @torch.inference_mode()
    def sample_group(self, cond_in, prev_frame, *, cfg_scale=1.5, cfg_codebooks=3, k_cache, v_cache):
        bsz = cond_in.shape[0]
        use_cfg = (bsz == 2 and cfg_scale > 1.0)
        sem_ctx = self.sem_context(cond_in[..., :512]).unsqueeze(1)
        ac_ctx = self.ac_context(cond_in[..., 512:]).unsqueeze(1)

        # pos=0: prev_frame memory
        pf_tok = (self.code_emb(prev_frame + self.cb_offsets).sum(dim=-2, keepdim=True)
                  + self.prev_frame_pos.view(1, 1, -1))
        if bsz > 1:
            pf_tok = pf_tok.expand(bsz, -1, -1)
        self._step_layers(pf_tok, 0, k_cache, v_cache)

        out_codes = torch.empty((self.group_size, self.codebooks), dtype=torch.long, device=cond_in.device)
        prev_cb_codes = None
        for k in range(self.codebooks):
            if k == 0:
                tok = self.start.view(1, 1, -1).expand(bsz, 1, -1)
            else:
                # Aggregate 3 frames of previous codebook k-1 into 1 step token
                emb_3f = self.code_emb(prev_cb_codes + self.cb_offsets[k - 1]) + self.frame_pos
                tok = emb_3f.sum(dim=0, keepdim=True).unsqueeze(0).expand(bsz, -1, -1)
            ctx = sem_ctx if k == 0 else ac_ctx
            x = tok + ctx + self.step_pos.weight[k].view(1, 1, -1)
            h = self._step_layers(x, k + 1, k_cache, v_cache)
            logits_all = self.heads[k](h).view(bsz, self.group_size, self.vocab_size)
            if use_cfg and k < cfg_codebooks:
                logits = logits_all[1] + cfg_scale * (logits_all[0] - logits_all[1])
            else:
                logits = logits_all[0]
            scores, cands = logits.float().topk(25, dim=-1)  # [3, 25]
            probs = (scores / 0.8).softmax(dim=-1)
            idx = torch.multinomial(probs, 1)  # [3, 1]
            codes_k = cands.gather(-1, idx).squeeze(-1)  # [3]
            out_codes[:, k] = codes_k
            prev_cb_codes = codes_k
        return out_codes


@torch.inference_mode()
def bench_frame_par_ar_plus_nar(
    qwen: Qwen2Model, num_groups: int, device, dtype, use_cfg: bool,
    ar_codebooks: int = 4, local_layers: int = 4,
):
    hidden = qwen.config.hidden_size
    local = FrameParLocalTransformer(
        qwen_size=hidden, codebooks=ar_codebooks, group_size=3, vocab_size=1024,
        layers=local_layers, hidden_size=512, attention_heads=8, ffn_size=2048,
    ).to(device=device, dtype=dtype).eval()

    # Reuse DACSpeechLM's exact text_context + stop_head + native frame embedding path
    lm_aux = DACSpeechLM(
        qwen, codebooks=ar_codebooks, vocab_size=1024,
        local_settings={"layers": 1, "hidden_size": 64, "attention_heads": 4, "ffn_size": 128},
        text_context_size=256, text_context_heads=4, text_context_to_stop=True,
        cfg_text_drop_prob=0.1, frame_group_size=3, prev_frame_memory=True,
        subspace_decouple=True, sem_dim=512,
    ).to(device=device, dtype=dtype).eval()

    nar = None
    if ar_codebooks < 8:
        nar = DACNARRefiner(
            codebooks=8, vocab_size=1024,
            layers=8, hidden_size=512, attention_heads=8, ffn_size=2048,
            dropout=0.0, ar_codebooks=ar_codebooks, speaker_emb_dim=192, phoneme_vocab_size=61,
        ).to(device=device, dtype=dtype).eval()

    bsz = 2 if use_cfg else 1
    prefix_c, prefix_u = 100, 90
    c_pref = torch.randn((1, prefix_c, hidden), device=device, dtype=dtype)
    c_res = qwen(inputs_embeds=c_pref, use_cache=True)
    ctx_c = lm_aux.target_text_context(c_res.last_hidden_state[0], 30, 12)
    if use_cfg:
        u_pref = torch.randn((1, prefix_u, hidden), device=device, dtype=dtype)
        u_res = qwen(inputs_embeds=u_pref, use_cache=True)
        ctx_u = lm_aux.target_text_context(u_res.last_hidden_state[0], 19, 1)
        delta = prefix_c - prefix_u
        kv = DynamicCache()
        for ck, cv, uk, uv in zip(
            c_res.past_key_values.key_cache, c_res.past_key_values.value_cache,
            u_res.past_key_values.key_cache, u_res.past_key_values.value_cache,
        ):
            kv.key_cache.append(torch.cat((ck, F.pad(uk, (0, 0, delta, 0))), dim=0))
            kv.value_cache.append(torch.cat((cv, F.pad(uv, (0, 0, delta, 0))), dim=0))
        kv._seen_tokens = prefix_c
        mask = torch.ones((2, prefix_c + num_groups + 1), device=device, dtype=torch.long)
        mask[1, :delta] = 0
        all_pos = torch.arange(prefix_c + num_groups + 1, device=device, dtype=torch.long)
        cur_h = torch.cat((c_res.last_hidden_state[:, -1], u_res.last_hidden_state[:, -1]), dim=0)
    else:
        kv = c_res.past_key_values
        cur_h = c_res.last_hidden_state[:, -1]

    k_cache = torch.zeros((local_layers, bsz, 8, ar_codebooks + 1, 64), device=device, dtype=dtype)
    v_cache = torch.zeros((local_layers, bsz, 8, ar_codebooks + 1, 64), device=device, dtype=dtype)
    prev_frame = torch.randint(0, 1024, (1, ar_codebooks), device=device)

    chunks = []
    for g in range(num_groups):
        cond_c, stop_extra = lm_aux.condition_on_target_text(cur_h[0:1], ctx_c, return_stop_features=True)
        _ = lm_aux._stop_head_inputs(cond_c, stop_extra).float().sigmoid().item()
        if use_cfg:
            cond_u = lm_aux.condition_on_target_text(cur_h[1:2], ctx_u)
            cond_in = torch.cat((cond_c, cond_u), dim=0)
        else:
            cond_in = cond_c

        frame_chunk = local.sample_group(
            cond_in, prev_frame, cfg_scale=1.5 if use_cfg else 1.0,
            cfg_codebooks=min(3, ar_codebooks), k_cache=k_cache, v_cache=v_cache,
        )
        chunks.append(frame_chunk)
        prev_frame = frame_chunk[-1:].contiguous()

        if g + 1 < num_groups:
            step_emb = lm_aux.embed_frames(frame_chunk)[None]
            if use_cfg:
                pos = prefix_c + g
                out = qwen(
                    inputs_embeds=step_emb.expand(2, -1, -1),
                    attention_mask=mask[:, :pos + 1],
                    position_ids=torch.stack((all_pos[pos], all_pos[prefix_u + g])).unsqueeze(1),
                    past_key_values=kv,
                    cache_position=all_pos[pos:pos + 1],
                    use_cache=True,
                )
            else:
                out = qwen(inputs_embeds=step_emb, past_key_values=kv, use_cache=True)
            cur_h = out.last_hidden_state[:, -1]

    ar_codes = torch.cat(chunks, dim=0)
    if nar is not None:
        prompt_codes = torch.randint(0, 1024, (150, 8), device=device)
        spk = torch.randn((192,), device=device, dtype=dtype)
        phonemes = torch.randint(1, 60, (40,), device=device)
        _ = nar.complete_codes(prompt_codes, ar_codes, temperature=0.0, speaker_emb=spk, target_phonemes=phonemes)


@torch.inference_mode()
def bench_serial_ar_plus_optional_nar(
    qwen: Qwen2Model, num_groups: int, device, dtype, use_cfg: bool,
    ar_codebooks: int, local_layers: int = 4,
):
    lm = DACSpeechLM(
        qwen,
        codebooks=ar_codebooks,
        vocab_size=1024,
        local_settings={"layers": local_layers, "hidden_size": 512, "attention_heads": 8, "ffn_size": 2048},
        text_context_size=256,
        text_context_heads=4,
        text_context_to_stop=True,
        cfg_text_drop_prob=0.1,
        frame_group_size=3,
        prev_frame_memory=True,
        subspace_decouple=(ar_codebooks > 1),
        sem_dim=512,
    ).to(device=device, dtype=dtype).eval()

    nar = None
    if ar_codebooks < 8:
        nar = DACNARRefiner(
            codebooks=8, vocab_size=1024,
            layers=8, hidden_size=512, attention_heads=8, ffn_size=2048,
            dropout=0.0, ar_codebooks=ar_codebooks, speaker_emb_dim=192, phoneme_vocab_size=61,
        ).to(device=device, dtype=dtype).eval()

    ids = torch.randint(0, 1000, (30,), device=device)
    prompt_codes = torch.randint(0, 1024, (150, 8), device=device)
    frames = num_groups * 3
    ar_codes, _ = lm.generate_codes(
        ids, prompt_codes,
        min_frames=frames, max_frames=frames, stop_threshold=0.9999,
        temperature=0.8, top_k=25, top_p=1.0,
        ras_window=24, ras_threshold=4, ras_mode="legacy",
        cfg_scale=1.5 if use_cfg else 1.0, cfg_codebooks=min(3, ar_codebooks),
        target_text_length=12,
        use_local_kv_cache=True, batch_cfg=True, use_static_cache=False,
    )
    if nar is not None:
        spk = torch.randn((192,), device=device, dtype=dtype)
        phonemes = torch.randint(1, 60, (40,), device=device)
        _ = nar.complete_codes(prompt_codes, ar_codes, temperature=0.0, speaker_emb=spk, target_phonemes=phonemes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("examples/libritts/cosyvoice2/conf/cosyvoice2_dac_e2b.yaml"))
    parser.add_argument("--model-dir", type=Path,
                        default=Path("../pretrained_models/acoustic_backend"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--frames", type=int, default=300, help="Target DAC frames (300 = 4.00s at 75Hz).")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--no-cfg", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    # Strictly PyTorch Eager (NO CUDAGraph, NO compile, NO vLLM, NO TRT)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    device = torch.device(args.device)
    num_groups = args.frames // 3
    audio_sec = (num_groups * 3) / 75.0
    use_cfg = not args.no_cfg

    codec = DACBackend(args.config, device)
    dummy_codes = torch.randint(0, 1024, (num_groups * 3, 8), device=device)
    _ = codec.decode(dummy_codes)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.repeat):
        _ = codec.decode(dummy_codes)
    torch.cuda.synchronize()
    dac_sec = (time.perf_counter() - t0) / args.repeat
    print(f"Shared DAC decode ({audio_sec:.2f}s audio): {dac_sec:.4f}s (RTF_dac={dac_sec / audio_sec:.4f})\n", flush=True)

    cases = [
        ("E2B (24 steps/grp, 4L Local)", "216.7",
         lambda q: bench_serial_ar_plus_optional_nar(q, num_groups, device, dtype, use_cfg, ar_codebooks=8, local_layers=4)),
        ("E3-AR4+NAR4 (12 steps/grp, 4L Local)", "116.7",
         lambda q: bench_serial_ar_plus_optional_nar(q, num_groups, device, dtype, use_cfg, ar_codebooks=4, local_layers=4)),
        ("E3-AR8-FramePar (8 steps/grp, 4L)", "83.3",
         lambda q: bench_frame_par_ar_plus_nar(q, num_groups, device, dtype, use_cfg, ar_codebooks=8, local_layers=4)),
        ("NEW: E3-AR4-FramePar+NAR4 (4 steps, 4L)", "50.0",
         lambda q: bench_frame_par_ar_plus_nar(q, num_groups, device, dtype, use_cfg, ar_codebooks=4, local_layers=4)),
        ("NEW: E3-AR4-FramePar+NAR4 (4 steps, 2L)", "50.0",
         lambda q: bench_frame_par_ar_plus_nar(q, num_groups, device, dtype, use_cfg, ar_codebooks=4, local_layers=2)),
    ]

    results = []
    for name, steps_s, fn in cases:
        qwen = build_qwen2(args.model_dir, attn_impl="sdpa").to(device=device, dtype=dtype).eval()
        for _ in range(args.warmup):
            fn(qwen)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            fn(qwen)
        torch.cuda.synchronize()
        lm_nar_sec = (time.perf_counter() - t0) / args.repeat
        tot_sec = lm_nar_sec + dac_sec
        rtf = tot_sec / audio_sec
        results.append(dict(
            arch=name, steps_per_sec=steps_s, audio_sec=audio_sec,
            lm_nar_sec=lm_nar_sec, dac_sec=dac_sec, total_sec=tot_sec,
            rtf=rtf, vs_cv2=0.478 / rtf,
        ))
        print(f"  {name:42s} | LM+NAR={lm_nar_sec:.3f}s | DAC={dac_sec:.3f}s | RTF={rtf:.3f} | vs CV2(0.478)={0.478/rtf:.2f}x", flush=True)
        del qwen
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n=== Step 1 Pure PyTorch Eager Comparison ({args.dtype}, cfg={'1.5' if use_cfg else '1.0'}, {audio_sec:.2f}s) ===")
    print("| Architecture | Steps/s | LM+NAR(s) | DAC(s) | Pure Eager RTF ↓ | vs CV2(0.478) |")
    print("|---|---:|---:|---:|---:|---:|")
    print("| **CosyVoice 2 (baseline, Eager)** | ~27 | — | — | **0.478** | 1.00x |")
    for r in results:
        print(
            f"| {r['arch']} | {r['steps_per_sec']} | {r['lm_nar_sec']:.3f} | {r['dac_sec']:.3f} | "
            f"**{r['rtf']:.3f}** | **{r['vs_cv2']:.2f}x** |"
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
