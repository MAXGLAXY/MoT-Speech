"""Measure 2.1b missing diagnostics:
  1. L13 & L20-L23 speech->text attention entropy & monotonicity (n=24 dev200)
  2. 2.1b z_tf (nfe=4, ns=1.0 & ns=0.5) on dev200
  3. Upper-bound probe: [h_t, prompt_z_mean_std] -> 128d GT mu AND c_proj_with_prompt -> 128d GT mu
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.linear_model import Ridge

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.mimi_vae import HOP, SR
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
from mot_speech.codec.mimi_vae_v2 import load_mimi_vae_v2

ROOT = Path.home() / "projects/cosyvoice2-speed"


def save_wav(path: Path, wav_1d: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(path), wav_1d.detach().cpu().float().unsqueeze(0).clamp(-1.0, 1.0), SR)


def r2_cos(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2)
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    num = np.sum(y_true * y_pred, axis=-1)
    den = np.linalg.norm(y_true, axis=-1) * np.linalg.norm(y_pred, axis=-1) + 1e-12
    cos = float(np.mean(num / den))
    return round(r2, 4), round(cos, 4)


@torch.no_grad()
def measure_attention_entropy(lm, tok, ds: dict, lats: dict, spks: dict, device: torch.device, n_samples: int = 24) -> dict:
    # Switch to eager attention to capture attention weights
    if hasattr(lm.text_decoder, "set_attn_implementation"):
        lm.text_decoder.set_attn_implementation("eager")
    if hasattr(lm.speech_decoder, "set_attn_implementation"):
        lm.speech_decoder.set_attn_implementation("eager")

    n_layers = len(lm.speech_decoder.layers)
    ent_layers = np.zeros(n_layers)
    mono_layers = np.zeros(n_layers)
    cnt = 0

    for p in ds["pairs"][:n_samples]:
        pu, tu = ds["utterances"][p["prompt_utt_id"]], ds["utterances"][p["target_utt_id"]]
        c_ids, u_ids = tokenize_text_pair(tok, pu["text"], tu["text"], device)
        pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        tz = lats[p["target_utt_id"]].to(device=device, dtype=torch.float32)
        spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)

        t_txt_start = int(u_ids.numel())
        t_txt_end = int(c_ids.numel())
        l_tgt_txt = t_txt_end - t_txt_start
        if l_tgt_txt < 4 or tz.shape[0] < 6:
            continue

        lm.set_text_lora_enabled(True)
        text_kv, text_mask, text_lens = lm._encode_text_kv_left_padded((c_ids,))
        max_t = int(text_mask.shape[1])
        spk_proj = lm._prepare_spk(spk.unsqueeze(0), 1, device, lm.start_speech.dtype)[0]
        sp_prefix = lm._build_speech_prefix(lm.norm_z(pz), spk_proj)
        sp_in = torch.cat((sp_prefix, lm.embed_latents(lm.norm_z(tz)).to(dtype=sp_prefix.dtype)), dim=0).unsqueeze(0)
        max_s = sp_in.shape[1]
        sp_pos = text_lens[:, None] + torch.arange(max_s, device=device, dtype=torch.long)[None, :]
        cache_pos = torch.arange(max_t, max_t + max_s, device=device, dtype=torch.long)

        sp_out = lm.speech_decoder(
            inputs_embeds=sp_in,
            attention_mask=torch.ones((1, max_t + max_s), device=device, dtype=torch.long),
            position_ids=sp_pos,
            past_key_values=text_kv,
            cache_position=cache_pos,
            use_cache=True,
            output_attentions=True,
        )
        q_start = len(sp_prefix) - 1
        q_end = len(sp_prefix) + tz.shape[0] - 1
        pos_idx = torch.arange(l_tgt_txt, device=device, dtype=torch.float32)

        for l_idx, a in enumerate(sp_out.attentions):
            a_sub = a[0, :, q_start:q_end, t_txt_start:t_txt_end].float()
            a_norm = a_sub / (a_sub.sum(dim=-1, keepdim=True) + 1e-8)
            ent = -(a_norm * (a_norm + 1e-8).log()).sum(dim=-1) / math.log(max(2, l_tgt_txt))
            ent_layers[l_idx] += ent.mean().item()
            exp_pos = (a_norm.mean(dim=0) * pos_idx[None, :]).sum(dim=-1)
            f_idx = torch.arange(exp_pos.numel(), device=device, dtype=torch.float32)
            if exp_pos.std() > 1e-6:
                corr = torch.corrcoef(torch.stack((f_idx, exp_pos)))[0, 1].item()
                mono_layers[l_idx] += corr if not math.isnan(corr) else 0.0
        cnt += 1

    if hasattr(lm.text_decoder, "set_attn_implementation"):
        lm.text_decoder.set_attn_implementation("sdpa")
    if hasattr(lm.speech_decoder, "set_attn_implementation"):
        lm.speech_decoder.set_attn_implementation("sdpa")

    denom = max(1, cnt)
    return {
        f"L{l}": {"ent": round(float(ent_layers[l] / denom), 4), "mono": round(float(mono_layers[l] / denom), 4)}
        for l in [13, 20, 21, 22, 23]
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--vae-v1", type=Path, required=True)
    ap.add_argument("--vae-v2", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-dev", type=int, default=200)
    ap.add_argument("--no-warm-decode", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir = ROOT / "pretrained_models/Qwen2.5-0.5B-Instruct"
    mimi_dir = ROOT / "pretrained_models/mimi"
    bench = ROOT / "runs/mot-v1/benchmarks"

    lm, tok = load_mot_lm_from_ckpt(str(args.ckpt), str(model_dir), device=str(device))
    lm.eval()
    vae = load_mimi_vae_v2(str(args.vae_v2), v1_checkpoint=str(args.vae_v1), device=str(device), mimi_dir=str(mimi_dir))
    vae.eval()

    dv_ds = json.loads((bench / "dev200.json").read_text())
    dv_lats = torch.load(bench / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    dv_spks = torch.load(bench / "spk_dev200.pt", map_location="cpu", weights_only=True)

    print("[1/3] Measuring L13 & L20-L23 attention entropy/monotonicity...", flush=True)
    attn_stats = measure_attention_entropy(lm, tok, dv_ds, dv_lats, dv_spks, device, n_samples=min(24, args.n_dev))
    print("[attn]", attn_stats, flush=True)

    tr_ds = json.loads((ROOT / "runs/mot-v1/manifests/train_100h_orig.json").read_text())
    tr_lats = torch.load(ROOT / "runs/mimi-vae/latents-128d-v1/latents_100h.pt", map_location="cpu", weights_only=True)["latents"]
    tr_spks = torch.load(ROOT / "runs/mot-v1/aux/train/speaker_embeddings.pt", map_location="cpu", weights_only=True)
    step_tr = max(1, len(tr_ds["pairs"]) // max(1, args.n_train))
    tr_pairs = tr_ds["pairs"][::step_tr][:args.n_train]
    dv_pairs = dv_ds["pairs"][:args.n_dev]

    def collect(pairs, utts, lats, spks, gen_ztf: bool):
        hp_list, cp_list, z_list = [], [], []
        with torch.no_grad():
            for i, p in enumerate(pairs):
                pu, tu = utts[p["prompt_utt_id"]], utts[p["target_utt_id"]]
                c_ids, u_ids = tokenize_text_pair(tok, pu["text"], tu["text"], device)
                pz = lats[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                tz = lats[p["target_utt_id"]].to(device=device, dtype=torch.float32)
                spk = spks[p["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                t_len = torch.tensor([tz.shape[0]], device=device, dtype=torch.long)
                p_len = torch.tensor([pz.shape[0]], device=device, dtype=torch.long)

                ex = lm.frame_conditions(
                    (c_ids,), (u_ids,), pz.unsqueeze(0), p_len, tz.unsqueeze(0), t_len,
                    speaker_emb=spk.unsqueeze(0), drop_text_flags=[False], apply_hist_noise=False,
                )
                cond = ex["condition"]
                p_pool = torch.cat([pz.mean(0), pz.std(0, unbiased=False)], dim=0).unsqueeze(0).expand(cond.shape[0], -1)
                hp_list.append(torch.cat([cond.float(), p_pool.float()], dim=-1).cpu())

                kp, vp, pm = lm.flow_head.encode_prompt_kv(ex["prompt_z_norm"].to(dtype=cond.dtype), ex["prompt_mask"])
                fidx = ex["frame_batch_idx"]
                prompt_kv = (kp[fidx], vp[fidx], pm[fidx])
                c_proj = lm.flow_head.project_cond_with_prompt(cond, prompt_kv)
                cp_list.append(c_proj.float().cpu())
                z_list.append(tz.float().cpu())

                if gen_ztf:
                    uncond = lm.frame_conditions(
                        (c_ids,), (u_ids,), pz.unsqueeze(0), p_len, tz.unsqueeze(0), t_len,
                        speaker_emb=spk.unsqueeze(0), drop_text_flags=[True], apply_hist_noise=False,
                    )["condition"]
                    p_kv_gen = lm.flow_head.encode_prompt_kv(lm.norm_z(pz).unsqueeze(0), None)
                    for ns, sub in [(1.0, "z_tf_nfe4_ns10"), (0.5, "z_tf_nfe4_ns05")]:
                        gen = torch.Generator(device=device).manual_seed(42 + i)
                        zn = lm.flow_head.sample_with_prompt(cond, uncond, p_kv_gen, cfg_scale=1.5, nfe=4, noise_scale=ns, sway_coef=-0.5, generator=gen)
                        z_den = lm.denorm_z(zn)
                        if not args.no_warm_decode and pz.shape[0] > 0:
                            wav, _ = vae.decode(torch.cat([pz.float(), z_den.float()], dim=0).unsqueeze(0))
                            wav_out = wav[0, 0, pz.shape[0] * HOP:]
                        else:
                            wav, _ = vae.decode(z_den.unsqueeze(0))
                            wav_out = wav[0, 0]
                        save_wav(args.out_dir / sub / f"{i:03d}.wav", wav_out)
        return hp_list, cp_list, z_list

    print(f"[2/3] Collecting train ({len(tr_pairs)}) & dev ({len(dv_pairs)}) + 2.1b z_tf...", flush=True)
    hp_tr, cp_tr, z_tr = collect(tr_pairs, tr_ds["utterances"], tr_lats, tr_spks, gen_ztf=False)
    hp_dv, cp_dv, z_dv = collect(dv_pairs, dv_ds["utterances"], dv_lats, dv_spks, gen_ztf=True)

    print("[3/3] Fitting upper-bound probes ([h_t, prompt_z_pool]->128d & c_proj_xattn->128d)...", flush=True)
    Y_tr, Y_dv = torch.cat(z_tr).numpy(), torch.cat(z_dv).numpy()
    res_probes = {}
    for pname, Xtr_l, Xdv_l, sub_name in [
        ("ht_plus_pz_pool", hp_tr, hp_dv, "z_ridge_ht_pz"),
        ("c_proj_xattn_512", cp_tr, cp_dv, "z_ridge_cproj"),
    ]:
        Xtr, Xdv = torch.cat(Xtr_l).numpy(), torch.cat(Xdv_l).numpy()
        reg = Ridge(alpha=1000.0).fit(Xtr, Y_tr)
        r2_v, cos_v = r2_cos(Y_dv, reg.predict(Xdv))
        res_probes[pname] = {"r2": r2_v, "cos": cos_v}
        with torch.no_grad():
            for i, xd in enumerate(Xdv_l):
                zp = torch.from_numpy(reg.predict(xd.numpy())).to(device=device, dtype=torch.float32)
                pz = dv_lats[dv_pairs[i]["prompt_utt_id"]].to(device=device, dtype=torch.float32)
                if not args.no_warm_decode and pz.shape[0] > 0:
                    wav, _ = vae.decode(torch.cat([pz.float(), zp.float()], dim=0).unsqueeze(0))
                    wav_out = wav[0, 0, pz.shape[0] * HOP:]
                else:
                    wav, _ = vae.decode(zp.unsqueeze(0))
                    wav_out = wav[0, 0]
                save_wav(args.out_dir / sub_name / f"{i:03d}.wav", wav_out)

    out = {"elapsed_sec": round(time.perf_counter() - t0, 1), "attn_stats": attn_stats, "upper_bound_probes": res_probes}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "diag_2p1b_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
