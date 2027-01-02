"""Apples-to-apples attention ent/mono (exact diag_mot_vs_fullft formula) across Full-FT 5ep, Exp-6d ep3, and 2.1b best.pt."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.cli.qwen25_continuous_tts import load_qwen25_lm_from_ckpt
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair

ROOT = Path.home() / "projects/cosyvoice2-speed"


@torch.no_grad()
def collect_attn(model, tok, dev_ds: dict, latents: dict, spks: dict, device: torch.device, is_mot: bool, n_samples: int = 24) -> dict:
    if is_mot:
        model.set_text_lora_enabled(True)
        if hasattr(model.text_decoder, "set_attn_implementation"):
            model.text_decoder.set_attn_implementation("eager")
        if hasattr(model.speech_decoder, "set_attn_implementation"):
            model.speech_decoder.set_attn_implementation("eager")
        n_layers = len(model.speech_decoder.layers)
    else:
        if hasattr(model.decoder, "set_attn_implementation"):
            model.decoder.set_attn_implementation("eager")
        n_layers = len(model.decoder.layers)

    ent_layers = np.zeros(n_layers)
    mono_layers = np.zeros(n_layers)
    cnt = 0

    for p in dev_ds["pairs"][:n_samples]:
        pu, tu = dev_ds["utterances"][p["prompt_utt_id"]], dev_ds["utterances"][p["target_utt_id"]]
        cond_ids, _ = tokenize_text_pair(tok, pu["text"], tu["text"], device)
        uncond_ids, _ = tokenize_text_pair(tok, pu["text"], "", device)
        cond_ids = cond_ids.to(device)
        pz = latents[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        tz = latents[p["target_utt_id"]].to(device=device, dtype=torch.float32)
        spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32).unsqueeze(0)

        t_txt_start = int(uncond_ids.numel())
        t_txt_end = int(cond_ids.numel())
        L_tgt_txt = t_txt_end - t_txt_start
        if L_tgt_txt < 4 or tz.shape[0] < 6:
            continue

        if is_mot:
            text_kv, text_mask, text_lens = model._encode_text_kv_left_padded((cond_ids,))
            max_t = int(text_mask.shape[1])
            sp_pre = model._build_speech_prefix(model.norm_z(pz), model._prepare_spk(spk, 1, device, torch.float32)[0])
            t_in = model.embed_latents(model.norm_z(tz))
            sp_seq = torch.cat((sp_pre, t_in), dim=0)
            max_s = len(sp_seq)
            pos_ids = text_lens[:, None] + torch.arange(max_s, device=device, dtype=torch.long)[None, :]
            cache_pos = torch.arange(max_t, max_t + max_s, device=device, dtype=torch.long)
            out = model.speech_decoder(
                inputs_embeds=sp_seq.unsqueeze(0),
                attention_mask=torch.ones((1, max_t + max_s), device=device, dtype=torch.long),
                position_ids=pos_ids,
                past_key_values=text_kv,
                cache_position=cache_pos,
                output_attentions=True,
                use_cache=True,
            )
            q_start = len(sp_pre) - 1
            q_end = len(sp_pre) + tz.shape[0] - 1
        else:
            prefix = model.make_prefix(cond_ids, model.norm_z(pz), speaker_emb=model._prepare_spk(spk, 1, device, torch.float32)[0])
            t_in = model.embed_latents(model.norm_z(tz))
            seq = torch.cat((prefix, t_in), dim=0)
            out = model.decoder(inputs_embeds=seq.unsqueeze(0), output_attentions=True, use_cache=True)
            q_start = len(prefix) - 1
            q_end = len(prefix) + tz.shape[0] - 1

        for l_idx, attn in enumerate(out.attentions):
            a_sub = attn[0, :, q_start:q_end, t_txt_start:t_txt_end]  # [H, Tf, Lt]
            a_norm = a_sub / (a_sub.sum(dim=-1, keepdim=True) + 1e-8)
            ent = -(a_norm * (a_norm + 1e-8).log()).sum(dim=-1) / math.log(max(2, L_tgt_txt))
            ent_layers[l_idx] += ent.mean().item()

            pos_idx = torch.arange(L_tgt_txt, device=device, dtype=torch.float32)
            exp_pos = (a_norm.mean(dim=0) * pos_idx[None, :]).sum(dim=-1)
            f_idx = torch.arange(exp_pos.numel(), device=device, dtype=torch.float32)
            if exp_pos.std() > 1e-6:
                corr = torch.corrcoef(torch.stack((f_idx, exp_pos)))[0, 1].item()
                mono_layers[l_idx] += corr if not math.isnan(corr) else 0.0
        cnt += 1

    return {
        f"L{l}": {"ent": round(float(ent_layers[l] / cnt), 4), "mono": round(float(mono_layers[l] / cnt), 4)}
        for l in [13, 20, 21, 22, 23]
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--n-samples", type=int, default=24)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir = str(ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct")
    bench = ROOT / "runs/mot-v1/benchmarks"
    dev_ds = json.loads((bench / "dev200.json").read_text())
    lats_32 = torch.load(bench / "latents_dev200.pt", map_location="cpu", weights_only=True)["latents"]
    lats_128 = torch.load(bench / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(bench / "spk_dev200.pt", map_location="cpu", weights_only=True)

    res = {}
    ft, tok = load_qwen25_lm_from_ckpt(str(ROOT / "runs/mot-v1/phase0a-fullft-2ep/best.pt"), model_dir, device="cuda:0")
    ft.eval()
    res["fullft_5ep"] = collect_attn(ft, tok, dev_ds, lats_32, spks, device, is_mot=False, n_samples=args.n_samples)
    del ft; torch.cuda.empty_cache()

    e6d, tok = load_mot_lm_from_ckpt(str(ROOT / "runs/mot-v1/exp6d-mot-gated-lora-o-mlp-3ep/ep3/last.pt"), model_dir, device="cuda:0")
    e6d.eval()
    res["exp6d_ep3"] = collect_attn(e6d, tok, dev_ds, lats_32, spks, device, is_mot=True, n_samples=args.n_samples)
    del e6d; torch.cuda.empty_cache()

    m21b, tok = load_mot_lm_from_ckpt(str(ROOT / "runs/mot-v1/phase2-1b-prompt-xattn-2ep/best.pt"), model_dir, device="cuda:0")
    m21b.eval()
    res["phase2_1b"] = collect_attn(m21b, tok, dev_ds, lats_128, spks, device, is_mot=True, n_samples=args.n_samples)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
