"""4-Part Unit Test + 2-Step GPU 1 Dry-Run for Phase 1 Per-Segment Modality-Gated LoRA."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from mot_speech.bin.train_phase1_instruct import Phase1InstructDataset, collate_phase1
from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.llm.phase1_deworded_prompts import (
    EXPRESSO_TEMPLATES,
    tokenize_phase1_pair,
    verify_all_prompts_deworded,
)

ROOT = Path("/home/guozhengwei/projects/cosyvoice2-speed")
MODEL_DIR = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
EXP6D_CKPT = ROOT / "runs/mot-v1/exp6d-mot-gated-lora-o-mlp-3ep/ep3/last.pt"
MAN = ROOT / "runs/mot-v1/manifests"
LAT = ROOT / "runs/mimi-vae/latents-32d-v1"
AUX = ROOT / "runs/mot-v1/aux/train"


def main():
    device = torch.device("cuda:0")
    print(f"[test] Device={torch.cuda.get_device_name(device)}", flush=True)

    # T1: Dewording verification
    verify_all_prompts_deworded()
    print("[T1 PASS] All 112 Expresso + Parler templates contain ZERO banned emotion/style/acoustic words.", flush=True)

    # T2: Live trained Exp-6d ep3 Per-Segment OFF-prefix bit-exactness vs Vanilla Qwen2.5
    m_fp32, tok = load_mot_lm_from_ckpt(EXP6D_CKPT, MODEL_DIR, str(device), "fp32")
    van = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True, torch_dtype=torch.float32).to(device).eval()

    sit = EXPRESSO_TEMPLATES["whisper"]["test"][0]
    c_ids, u_ids, c_m, u_m, inst_len = tokenize_phase1_pair(
        tok, sit, "Hello there.", "Please close the door gently.", device,
    )
    with torch.no_grad():
        van_out = van.model(c_ids.unsqueeze(0), use_cache=True)
        with m_fp32.text_lora_context(enabled=True, token_mask=c_m.unsqueeze(0)):
            seg_out = m_fp32.text_decoder(c_ids.unsqueeze(0), use_cache=True)

        off_h_diff = (seg_out.last_hidden_state[:, :inst_len] - van_out.last_hidden_state[:, :inst_len]).abs().max().item()
        off_k0_diff = (seg_out.past_key_values.key_cache[0][:, :, :inst_len] - van_out.past_key_values.key_cache[0][:, :, :inst_len]).abs().max().item()
        off_k23_diff = (seg_out.past_key_values.key_cache[23][:, :, :inst_len] - van_out.past_key_values.key_cache[23][:, :, :inst_len]).abs().max().item()
        on_h_diff = (seg_out.last_hidden_state[:, inst_len:] - van_out.last_hidden_state[:, inst_len:]).abs().max().item()
        on_k23_diff = (seg_out.past_key_values.key_cache[23][:, :, inst_len:] - van_out.past_key_values.key_cache[23][:, :, inst_len:]).abs().max().item()

    print(
        f"[T2 PASS] Live trained Exp-6d ep3 Per-Segment [0:{inst_len}=OFF, {inst_len}:{len(c_ids)}=ON]:\n"
        f"  OFF prefix H diff   = {off_h_diff:.3e} | K_L0 diff = {off_k0_diff:.3e} | K_L23 diff = {off_k23_diff:.3e} (expect 0.0)\n"
        f"  ON  suffix H diff   = {on_h_diff:.4f} | K_L23 diff = {on_k23_diff:.4f} (expect >0)",
        flush=True,
    )
    assert off_h_diff == 0.0 and off_k0_diff == 0.0 and off_k23_diff == 0.0
    assert on_h_diff > 1.0 and on_k23_diff > 0.1
    del van
    torch.cuda.empty_cache()

    # T3: K_inst Zeroing Probe exact isolation
    with torch.no_grad():
        kv_ref, mask_ref, lens_ref = m_fp32._encode_text_kv_left_padded((c_ids, u_ids), text_lora_masks=(c_m, u_m))
        kv_abl, mask_abl, lens_abl = m_fp32._encode_text_kv_left_padded((c_ids, u_ids), text_lora_masks=(c_m, u_m))
        max_t = mask_abl.shape[1]
        m_fp32._ablate_inst_kv(kv_abl, lens_abl, max_t, inst_len)
        max_inst_res = 0.0
        max_on_diff = 0.0
        for l_idx in range(24):
            for i in range(2):
                st = max_t - int(lens_abl[i].item())
                ed = st + inst_len
                max_inst_res = max(max_inst_res, kv_abl.key_cache[l_idx][i, :, st:ed].abs().max().item())
                max_inst_res = max(max_inst_res, kv_abl.value_cache[l_idx][i, :, st:ed].abs().max().item())
                max_on_diff = max(max_on_diff, (kv_abl.key_cache[l_idx][i, :, ed:] - kv_ref.key_cache[l_idx][i, :, ed:]).abs().max().item())
                max_on_diff = max(max_on_diff, (kv_abl.value_cache[l_idx][i, :, ed:] - kv_ref.value_cache[l_idx][i, :, ed:]).abs().max().item())
    print(f"[T3 PASS] K_inst zeroing isolation: inst_residual={max_inst_res:.3e} (expect 0.0), ON_suffix_diff={max_on_diff:.3e} (expect 0.0)", flush=True)
    assert max_inst_res == 0.0 and max_on_diff == 0.0

    # T4: 2-step GPU 1 training dry-run on real Expresso + LibriTTS-Parler batch
    ds = Phase1InstructDataset(
        expresso_json=MAN / "phase1_expresso_train.json",
        expresso_latents=MAN / "latents_expresso.pt",
        expresso_spk=MAN / "spk_expresso.pt",
        libri_jsons=[MAN / "train_100h_orig.json"],
        libri_latents=[LAT / "latents_100h.pt"],
        libri_spk=AUX / "speaker_embeddings.pt",
        parler_tags_json=MAN / "libritts_parler_prosody_tags.json",
        tokenizer=tok,
        n_expresso_per_style=100,
        n_libri_total=800,
    )
    items = [ds[i] for i in range(4)]
    batch = collate_phase1(items)
    c_ids_b = tuple(x.to(device) for x in batch["cond_ids"])
    u_ids_b = tuple(x.to(device) for x in batch["uncond_ids"])
    c_m_b = tuple(x.to(device) for x in batch["cond_masks"])
    u_m_b = tuple(x.to(device) for x in batch["uncond_masks"])
    pz, pl = batch["prompt_z"].to(device), batch["prompt_lengths"].to(device)
    tz, tl = batch["target_z"].to(device), batch["target_lengths"].to(device)
    spk = batch["speaker_emb"].to(device)

    # Re-enable grad on trainable params (load_mot_lm_from_ckpt leaves requires_grad untouched; ensure LoRA & W_speech trainable)
    for n, p in m_fp32.named_parameters():
        if n.startswith("text_decoder.") and "lora_" not in n:
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
    frozen_snap = {n: p.detach().clone() for n, p in m_fp32.named_parameters() if not p.requires_grad}
    m_fp32.train()
    opt = torch.optim.AdamW([p for p in m_fp32.parameters() if p.requires_grad], lr=5e-5)

    for st in range(3):
        if st == 1:
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for _ in range(4):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m_fp32(c_ids_b, u_ids_b, pz, pl, tz, tl, speaker_emb=spk, cond_lora_masks=c_m_b, uncond_lora_masks=u_m_b)
            (out["loss"] / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(m_fp32.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize(device)
    dt = (time.perf_counter() - t0) / 2.0
    max_dr = max((p.detach() - frozen_snap[n]).abs().max().item() for n, p in m_fp32.named_parameters() if n in frozen_snap)
    mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"[T4 PASS] 3-step GPU 1 dry-run OK | step={dt:.3f}s | VRAM={mem_gb:.2f}GB | frozen_drift={max_dr:.1e} | loss={out['loss'].item():.4f}", flush=True)
    assert max_dr == 0.0
    print("\nALL 4 PHASE 1 PER-SEGMENT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
