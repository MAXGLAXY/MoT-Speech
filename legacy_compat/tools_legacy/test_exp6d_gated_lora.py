"""Unit tests + 2-step GPU 1 dry-run for Modality-Gated LoRA (global + per-segment) and Exp-6d."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from mot_speech.llm.mot_continuous_lm import (
    ALL_LORA_TARGETS,
    MoTContinuousConfig,
    load_lora_into_mot_state,
    load_pretrained_mot_continuous_lm,
)
from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
BASE_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
EXP6C_CKPT = ROOT / "runs/mot-v1/exp6c-mot-text-lora-all24-cont3ep/ep3/last.pt"
DEV_JSON = ROOT / "runs/mot-v1/benchmarks/dev200.json"
DEV_LAT = ROOT / "runs/mot-v1/benchmarks/latents_dev200.pt"
DEV_SPK = ROOT / "runs/mot-v1/benchmarks/spk_dev200.pt"


def main():
    device = torch.device("cuda:0")
    print(f"[test] Using CUDA device={torch.cuda.get_device_name(device)}", flush=True)

    # ------------------------------------------------------------------
    # Test 1: Warm-start integrity from Exp-6c ep3 -> Exp-6d (7 targets)
    # ------------------------------------------------------------------
    cfg6d = MoTContinuousConfig(
        model_dir=str(BASE_DIR),
        text_lora_layers=tuple(range(24)),
        text_lora_rank=16,
        text_lora_alpha=32.0,
        text_lora_targets=ALL_LORA_TARGETS,
    )
    m6d, tok = load_pretrained_mot_continuous_lm(cfg6d)
    pkg6c = torch.load(EXP6C_CKPT, map_location="cpu", weights_only=True)
    missing, unexpected = load_lora_into_mot_state(m6d, pkg6c["model"])
    print(f"[T1] Warm-start missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected[:10]}"
    assert len(missing) == 24 * 4 * 2, f"Expected 192 missing keys, got {len(missing)}: {missing[:10]}"
    for k in missing:
        assert any(t in k for t in ("o_proj", "gate_proj", "up_proj", "down_proj")) and (".lora_A" in k or ".lora_B" in k), k

    new_b_max = max(
        p.abs().max().item()
        for name, p in m6d.named_parameters()
        if any(f".{t}.lora_B" in name for t in ("o_proj", "gate_proj", "up_proj", "down_proj"))
    )
    assert new_b_max == 0.0, f"New lora_B not zero: {new_b_max}"
    n_lora = sum(p.numel() for n, p in m6d.named_parameters() if "lora_" in n)
    print(f"[T1 PASS] Total trainable text LoRA params = {n_lora:,} ({n_lora/1e6:.3f}M); all 96 new lora_B == 0.0", flush=True)

    # ------------------------------------------------------------------
    # Test 2: Same-Instance Modality-Gated LoRA (fp32, BEFORE any bf16 cast!)
    # ------------------------------------------------------------------
    m6d.to(device=device, dtype=torch.float32).eval()
    # Temporarily inject non-zero random lora_B on ALL 4 new targets to prove gating is truly active
    with torch.no_grad():
        for name, p in m6d.named_parameters():
            if any(f".{t}.lora_B" in name for t in ("o_proj", "gate_proj", "up_proj", "down_proj")):
                p.normal_(mean=0.0, std=0.02)

    vanilla_lm = AutoModelForCausalLM.from_pretrained(BASE_DIR, local_files_only=True, torch_dtype=torch.float32).to(device).eval()
    lm_head = vanilla_lm.lm_head

    msgs = [{"role": "user", "content": "Situation: A newborn just fell asleep beside you.\nTarget: Please close the door gently."}]
    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp_ids = tok(txt, return_tensors="pt").input_ids.to(device)
    T = inp_ids.shape[1]
    split = T // 2

    with torch.no_grad():
        out_van = vanilla_lm.model(inp_ids, use_cache=True)
        logits_van = lm_head(out_van.last_hidden_state)

        out_off = m6d.forward_text_only(inp_ids, use_text_lora=False, use_cache=True)
        logits_off = lm_head(out_off.last_hidden_state)
        diff_off = (logits_off - logits_van).abs().max().item()

        out_on = m6d.forward_text_only(inp_ids, use_text_lora=True, use_cache=True)
        logits_on = lm_head(out_on.last_hidden_state)
        diff_on = (logits_on - logits_van).abs().max().item()

        seg_mask = torch.zeros((1, T), device=device, dtype=torch.float32)
        seg_mask[:, split:] = 1.0
        out_seg = m6d.forward_text_only(inp_ids, use_text_lora=True, token_lora_mask=seg_mask, use_cache=True)
        diff_seg_prefix_h = (out_seg.last_hidden_state[:, :split] - out_van.last_hidden_state[:, :split]).abs().max().item()
        diff_seg_suffix_h = (out_seg.last_hidden_state[:, split:] - out_van.last_hidden_state[:, split:]).abs().max().item()
        diff_seg_prefix_k23 = (out_seg.past_key_values.key_cache[23][:, :, :split] - out_van.past_key_values.key_cache[23][:, :, :split]).abs().max().item()
        diff_seg_suffix_k23 = (out_seg.past_key_values.key_cache[23][:, :, split:] - out_van.past_key_values.key_cache[23][:, :, split:]).abs().max().item()

    print(
        f"[T2 PASS] Same-Instance Modality-Gated LoRA (fp32, non-zero LoRA on all 7 targets):\n"
        f"  use_text_lora=False -> logits_max_abs_diff = {diff_off:.3e} (expect 0.0)\n"
        f"  use_text_lora=True  -> logits_max_abs_diff = {diff_on:.4f} (expect >0)\n"
        f"  Per-Segment [0:{split}=OFF, {split}:{T}=ON]:\n"
        f"    prefix H diff = {diff_seg_prefix_h:.3e}, prefix K_L23 diff = {diff_seg_prefix_k23:.3e} (expect 0.0)\n"
        f"    suffix H diff = {diff_seg_suffix_h:.4f}, suffix K_L23 diff = {diff_seg_suffix_k23:.4f} (expect >0)",
        flush=True,
    )
    assert diff_off == 0.0, f"diff_off={diff_off}"
    assert diff_on > 1.0
    assert diff_seg_prefix_h == 0.0 and diff_seg_prefix_k23 == 0.0
    assert diff_seg_suffix_h > 0.1 and diff_seg_suffix_k23 > 0.1
    del vanilla_lm
    torch.cuda.empty_cache()

    # Re-zero the 4 new lora_B tensors back to exact step-0 state
    with torch.no_grad():
        for name, p in m6d.named_parameters():
            if any(f".{t}.lora_B" in name for t in ("o_proj", "gate_proj", "up_proj", "down_proj")):
                p.zero_()

    # ------------------------------------------------------------------
    # Test 3: 2-step GPU 1 training dry-run (fp32 weights + bf16 autocast)
    # ------------------------------------------------------------------
    ds = json.loads(DEV_JSON.read_text(encoding="utf-8"))
    lats = torch.load(DEV_LAT, map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(DEV_SPK, map_location="cpu", weights_only=True)

    base_snap = {n: p.detach().clone() for n, p in m6d.named_parameters() if n.startswith("text_decoder.") and not p.requires_grad}
    m6d.train()
    bb_p = [p for n, p in m6d.named_parameters() if p.requires_grad and n.startswith("speech_decoder.")]
    lo_p = [p for n, p in m6d.named_parameters() if p.requires_grad and "lora_" in n]
    hd_p = [p for n, p in m6d.named_parameters() if p.requires_grad and not n.startswith("speech_decoder.") and "lora_" not in n]
    opt = torch.optim.AdamW([
        {"params": bb_p, "lr": 8e-5},
        {"params": hd_p, "lr": 3e-4},
        {"params": lo_p, "lr": 1e-3},
    ], weight_decay=0.01, betas=(0.9, 0.95))

    conds, unconds, pzs, tzs, spk_l = [], [], [], [], []
    for idx in range(4):
        pair = ds["pairs"][idx]
        p_u = ds["utterances"][pair["prompt_utt_id"]]
        t_u = ds["utterances"][pair["target_utt_id"]]
        c_i, u_i = tokenize_text_pair(tok, p_u["text"], t_u["text"], device)
        conds.append(c_i); unconds.append(u_i)
        pzs.append(lats[pair["prompt_utt_id"]]); tzs.append(lats[pair["target_utt_id"]])
        spk_l.append(spks[pair["prompt_utt_id"]])
    p_lens = torch.tensor([len(x) for x in pzs], device=device)
    t_lens = torch.tensor([len(x) for x in tzs], device=device)
    p_pad = torch.nn.utils.rnn.pad_sequence(pzs, batch_first=True).to(device)
    t_pad = torch.nn.utils.rnn.pad_sequence(tzs, batch_first=True).to(device)
    spk_b = torch.stack(spk_l).to(device)

    # Warmup 1 step + measure 2 steps
    grad_norms = {}
    for st in range(3):
        if st == 1:
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for acc in range(4):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m6d(tuple(conds), tuple(unconds), p_pad, p_lens, t_pad, t_lens, speaker_emb=spk_b)
            out["loss"].backward()
        if st == 0:
            for t in ALL_LORA_TARGETS:
                gn_a = sum(p.grad.float().norm().item() for n, p in m6d.named_parameters() if f".{t}.lora_A" in n and p.grad is not None)
                gn_b = sum(p.grad.float().norm().item() for n, p in m6d.named_parameters() if f".{t}.lora_B" in n and p.grad is not None)
                grad_norms[t] = (round(gn_a, 4), round(gn_b, 4))
        torch.nn.utils.clip_grad_norm_(m6d.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize(device)
    sec_per_step = (time.perf_counter() - t0) / 2.0

    max_frozen_drift = 0.0
    for n, p in m6d.named_parameters():
        if n in base_snap:
            assert p.grad is None, f"Frozen param got grad: {n}"
            max_frozen_drift = max(max_frozen_drift, (p.detach() - base_snap[n]).abs().max().item())
    assert max_frozen_drift == 0.0
    peak_mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"[T3 PASS] 3-step GPU 1 dry-run OK | peak_VRAM={peak_mem_gb:.2f}GB | frozen_W_text_drift={max_frozen_drift:.1e}", flush=True)
    print(f"  LoRA grad norms (sum_A, sum_B) at step 1: {grad_norms}", flush=True)
    print(f"  Measured steady step time (grad_accum=4, bs=4): {sec_per_step:.3f}s/step", flush=True)

    # ------------------------------------------------------------------
    # Test 4: Reload fresh Step-0 Exp-6d (bf16) vs Exp-6c ep3 on 5 dev200 pairs
    # ------------------------------------------------------------------
    del m6d, opt, base_snap
    torch.cuda.empty_cache()
    m6d_fresh, _ = load_pretrained_mot_continuous_lm(cfg6d)
    load_lora_into_mot_state(m6d_fresh, pkg6c["model"])
    m6d_fresh.to(device=device, dtype=torch.bfloat16).eval()
    m6d_fresh.z_mean = m6d_fresh.z_mean.float()
    m6d_fresh.z_std = m6d_fresh.z_std.float()

    m6c, _ = load_mot_lm_from_ckpt(EXP6C_CKPT, BASE_DIR, "cuda:0", "bf16")
    max_gen_diff = 0.0
    for idx in range(5):
        pair = ds["pairs"][idx]
        p_u = ds["utterances"][pair["prompt_utt_id"]]
        t_u = ds["utterances"][pair["target_utt_id"]]
        cond_ids, uncond_ids = tokenize_text_pair(tok, p_u["text"], t_u["text"], device)
        pz = lats[pair["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        spk = spks[pair["prompt_utt_id"]].to(device=device, dtype=torch.float32)

        g1 = torch.Generator(device=device).manual_seed(42)
        z1, r1, _ = m6c.generate_latents(cond_ids, uncond_ids, pz, speaker_emb=spk, nfe=4, cfg_scale=1.5, sway_coef=-0.5, generator=g1)
        g2 = torch.Generator(device=device).manual_seed(42)
        z2, r2, _ = m6d_fresh.generate_latents(cond_ids, uncond_ids, pz, speaker_emb=spk, nfe=4, cfg_scale=1.5, sway_coef=-0.5, generator=g2)
        assert z1.shape == z2.shape and r1 == r2
        max_gen_diff = max(max_gen_diff, (z1 - z2).abs().max().item())
    print(f"[T4 PASS] Step-0 Exp-6d vs Exp-6c ep3 on 5 real dev200 pairs: max_abs_latent_diff = {max_gen_diff:.3e}", flush=True)
    assert max_gen_diff == 0.0
    print("\nALL 4 TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
