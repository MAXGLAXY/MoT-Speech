"""Zero-training P0b (Attention alignment & QK scale) + P0a (H_text 896d vs KV 128d Ridge probe) diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.cli.qwen25_continuous_tts import load_qwen25_lm_from_ckpt
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair


def ridge_fit_eval(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor, lam: float = 1.0) -> tuple[float, float]:
    """Closed-form ridge regression returning (R^2, mean_cosine_sim) on test set."""
    # Center
    xm, ym = X_tr.mean(0, keepdim=True), Y_tr.mean(0, keepdim=True)
    Xc, Yc = X_tr - xm, Y_tr - ym
    d = Xc.shape[1]
    W = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(d, device=Xc.device), Xc.T @ Yc)
    pred = (X_te - xm) @ W + ym
    ss_res = (Y_te - pred).pow(2).sum().item()
    ss_tot = (Y_te - Y_te.mean(0, keepdim=True)).pow(2).sum().item() + 1e-8
    r2 = 1.0 - ss_res / ss_tot
    cos = F.cosine_similarity(pred, Y_te, dim=-1).mean().item()
    return r2, cos


@torch.no_grad()
def run_p0b_attention_diag(ft_model, mot_model, tok, dev_ds: dict, latents: dict, spks: dict, device: torch.device, n_samples: int = 24) -> dict:
    """Compare layerwise Q_speech -> K_text attention entropy, monotonicity, and K/V/logit scales."""
    utts, pairs = dev_ds["utterances"], dev_ds["pairs"][:n_samples]
    n_layers = len(mot_model.speech_decoder.layers)

    def _collect(model, is_mot: bool):
        ent_layers = np.zeros(n_layers)
        mono_layers = np.zeros(n_layers)
        k_txt_norm = np.zeros(n_layers)
        k_sp_norm = np.zeros(n_layers)
        cnt = 0

        for pair in pairs:
            pu, tu = utts[pair["prompt_utt_id"]], utts[pair["target_utt_id"]]
            pz = latents[pair["prompt_utt_id"]].to(device=device, dtype=torch.float32)
            tz = latents[pair["target_utt_id"]].to(device=device, dtype=torch.float32)
            spk = spks[pair["prompt_utt_id"]].to(device=device, dtype=torch.float32)
            cond_ids, _ = tokenize_text_pair(tok, pu["text"], tu["text"], device)
            p_len = len(tok.encode(pu["text"].strip(), add_special_tokens=False))
            t_txt_start = p_len
            t_txt_end = len(cond_ids)
            if t_txt_end - t_txt_start < 4 or tz.shape[0] < 6:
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
                kv_cache = out.past_key_values
                q_start = len(sp_pre) - 1
                q_end = len(sp_pre) + tz.shape[0] - 1
                sp_kv_start = max_t + len(sp_pre) - 1
            else:
                prefix = model.make_prefix(cond_ids, model.norm_z(pz), speaker_emb=model._prepare_spk(spk, 1, device, torch.float32)[0])
                t_in = model.embed_latents(model.norm_z(tz))
                seq = torch.cat((prefix, t_in), dim=0)
                out = model.decoder(
                    inputs_embeds=seq.unsqueeze(0),
                    output_attentions=True,
                    use_cache=True,
                )
                kv_cache = out.past_key_values
                q_start = len(prefix) - 1
                q_end = len(prefix) + tz.shape[0] - 1
                sp_kv_start = len(prefix) - 1

            L_tgt_txt = t_txt_end - t_txt_start
            for l_idx, attn in enumerate(out.attentions):
                # attn: [1, H, Q, K]
                a_sub = attn[0, :, q_start:q_end, t_txt_start:t_txt_end]  # [H, Tf, Lt]
                # Normalize within target_text to measure focus & monotonicity
                a_norm = a_sub / (a_sub.sum(dim=-1, keepdim=True) + 1e-8)
                ent = -(a_norm * (a_norm + 1e-8).log()).sum(dim=-1) / math.log(max(2, L_tgt_txt))
                ent_layers[l_idx] += ent.mean().item()

                # Expected text position per frame (averaged over heads) -> correlation with frame index
                pos_idx = torch.arange(L_tgt_txt, device=device, dtype=torch.float32)
                exp_pos = (a_norm.mean(dim=0) * pos_idx[None, :]).sum(dim=-1)  # [Tf]
                f_idx = torch.arange(exp_pos.numel(), device=device, dtype=torch.float32)
                if exp_pos.std() > 1e-6:
                    corr = torch.corrcoef(torch.stack((f_idx, exp_pos)))[0, 1].item()
                    mono_layers[l_idx] += corr if not math.isnan(corr) else 0.0

                k_l = kv_cache.key_cache[l_idx][0]  # [H_kv, L_tot, D_h]
                k_txt_norm[l_idx] += k_l[:, t_txt_start:t_txt_end].norm(dim=-1).mean().item()
                k_sp_norm[l_idx] += k_l[:, sp_kv_start:].norm(dim=-1).mean().item()
            cnt += 1

        return {
            "n": cnt,
            "norm_entropy": [round(float(x / cnt), 4) for x in ent_layers],
            "monotonicity_corr": [round(float(x / cnt), 4) for x in mono_layers],
            "k_text_norm": [round(float(x / cnt), 3) for x in k_txt_norm],
            "k_speech_norm": [round(float(x / cnt), 3) for x in k_sp_norm],
        }

    return {"full_ft": _collect(ft_model, False), "mot": _collect(mot_model, True)}


@torch.no_grad()
def run_p0a_linear_probe(ft_model, mot_model, tok, dev_ds: dict, device: torch.device) -> dict:
    """Compare Ridge R^2 from frozen H_text(896d) vs frozen V_text/K_text(128d) to Full-FT text K_ft/V_ft."""
    utts, pairs = dev_ds["utterances"], dev_ds["pairs"][:120]
    probe_layers = [0, 3, 7, 11, 15, 19, 23]

    # Collect per-token features on text sequences
    H_orig = {l: [] for l in probe_layers}
    K_orig = {l: [] for l in probe_layers}
    V_orig = {l: [] for l in probe_layers}
    K_ft = {l: [] for l in probe_layers}
    V_ft = {l: [] for l in probe_layers}
    tok_ids_all = []

    for pair in pairs:
        pu, tu = utts[pair["prompt_utt_id"]], utts[pair["target_utt_id"]]
        cond_ids, _ = tokenize_text_pair(tok, pu["text"], tu["text"], device)
        inp = cond_ids.unsqueeze(0)

        out_orig = mot_model.text_decoder(input_ids=inp, output_hidden_states=True, use_cache=False)
        out_ft = ft_model.decoder(input_ids=inp, output_hidden_states=True, use_cache=False)
        tok_ids_all.append(cond_ids.cpu())

        for l in probe_layers:
            h0 = out_orig.hidden_states[l][0]  # input to layer l [T, 896]
            h0_norm = mot_model.text_decoder.layers[l].input_layernorm(h0)
            k0 = mot_model.text_decoder.layers[l].self_attn.k_proj(h0_norm)  # [T, 128]
            v0 = mot_model.text_decoder.layers[l].self_attn.v_proj(h0_norm)  # [T, 128]

            hf = out_ft.hidden_states[l][0]
            hf_norm = ft_model.decoder.layers[l].input_layernorm(hf)
            kf = ft_model.decoder.layers[l].self_attn.k_proj(hf_norm)
            vf = ft_model.decoder.layers[l].self_attn.v_proj(hf_norm)

            H_orig[l].append(h0.cpu())
            K_orig[l].append(k0.cpu())
            V_orig[l].append(v0.cpu())
            K_ft[l].append(kf.cpu())
            V_ft[l].append(vf.cpu())

    results = {}
    for l in probe_layers:
        H = torch.cat(H_orig[l], dim=0).to(device)
        K0 = torch.cat(K_orig[l], dim=0).to(device)
        V0 = torch.cat(V_orig[l], dim=0).to(device)
        Kf = torch.cat(K_ft[l], dim=0).to(device)
        Vf = torch.cat(V_ft[l], dim=0).to(device)

        n = H.shape[0]
        split = int(0.75 * n)
        r2_hk, cos_hk = ridge_fit_eval(H[:split], Kf[:split], H[split:], Kf[split:], lam=10.0)
        r2_kk, cos_kk = ridge_fit_eval(K0[:split], Kf[:split], K0[split:], Kf[split:], lam=10.0)
        r2_hv, cos_hv = ridge_fit_eval(H[:split], Vf[:split], H[split:], Vf[split:], lam=10.0)
        r2_vv, cos_vv = ridge_fit_eval(V0[:split], Vf[:split], V0[split:], Vf[split:], lam=10.0)

        results[f"L{l}"] = {
            "H896_to_Kft": {"r2": round(r2_hk, 4), "cos": round(cos_hk, 4)},
            "K128_to_Kft": {"r2": round(r2_kk, 4), "cos": round(cos_kk, 4)},
            "H896_to_Vft": {"r2": round(r2_hv, 4), "cos": round(cos_hv, 4)},
            "V128_to_Vft": {"r2": round(r2_vv, 4), "cos": round(cos_vv, 4)},
        }
    return results


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path("../pretrained_models/Qwen2.5-0.5B-Instruct")
    ft_ckpt = Path("../runs/mot-v1/phase0a-fullft-2ep/best.pt")
    mot_ckpt = Path("../runs/mot-v1/phase0b-mot-5ep/best.pt")

    print("[load] Loading Full-FT and MoT checkpoints in fp32 eager mode...", flush=True)
    ft_model, tok = load_qwen25_lm_from_ckpt(ft_ckpt, model_dir, str(device), "fp32")
    # Reload ft_model with eager attn
    ft_model.decoder.config._attn_implementation = "eager"
    for l in ft_model.decoder.layers:
        l.self_attn.config._attn_implementation = "eager"
    mot_model, _ = load_mot_lm_from_ckpt(mot_ckpt, model_dir, str(device), "fp32", attn_impl="eager")

    dev_ds = json.loads(Path("../runs/mot-v1/benchmarks/dev200.json").read_text(encoding="utf-8"))
    latents = torch.load("../runs/mot-v1/benchmarks/latents_dev200.pt", map_location="cpu", weights_only=True)["latents"]
    spks = torch.load("../runs/mot-v1/benchmarks/spk_dev200.pt", map_location="cpu", weights_only=True)

    p0b = run_p0b_attention_diag(ft_model, mot_model, tok, dev_ds, latents, spks, device, n_samples=24)
    p0a = run_p0a_linear_probe(ft_model, mot_model, tok, dev_ds, device)

    out = {"p0b_attention": p0b, "p0a_ridge_probe": p0a}
    out_p = Path("../runs/mot-v1/diag_p0a_p0b.json")
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== P0b Summary (mean over 24 layers & key layers) ===")
    for tag in ["full_ft", "mot"]:
        d = p0b[tag]
        print(
            f"{tag:8s}: mean_ent={np.mean(d['norm_entropy']):.4f}, mean_mono={np.mean(d['monotonicity_corr']):.4f}, "
            f"mean_K_txt={np.mean(d['k_text_norm']):.2f}, mean_K_sp={np.mean(d['k_speech_norm']):.2f}"
        )
        print("  mono L[0,3,7,11,15,19,23]:", [d["monotonicity_corr"][i] for i in [0, 3, 7, 11, 15, 19, 23]])
        print("  ent  L[0,3,7,11,15,19,23]:", [d["norm_entropy"][i] for i in [0, 3, 7, 11, 15, 19, 23]])

    print("\n=== P0a Summary (Frozen H896 vs Frozen 128d KV -> Full-FT KV) ===")
    for l, v in p0a.items():
        print(
            f"{l:4s}: H896->Kft R2={v['H896_to_Kft']['r2']:.3f} vs K128->Kft R2={v['K128_to_Kft']['r2']:.3f} | "
            f"H896->Vft R2={v['H896_to_Vft']['r2']:.3f} vs V128->Vft R2={v['V128_to_Vft']['r2']:.3f}"
        )


if __name__ == "__main__":
    main()
