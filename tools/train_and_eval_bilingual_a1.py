"""Step 5.2: Bilingual Causal Bridge Adapter A1 (100h EN + 100h ZH = 200h, Strictly 1:1 Balanced).

Design & Hard Guardrails:
  - Architecture: Exact 10.07M strictly causal Z128ToFlow25HzAdapter (pre=(1,2,1), post=(1,2,1,2), k=3).
  - Frozen: 100% of CosyVoice2 flow.pt (zero trainable params) + locked English 2.1b LM.
  - Zero Destruction: Warm-starts from locked English A1 best.pt (read-only), writes ONLY to independent
    `runs/mot-v2-bilingual/a1_bilingual_200h/`.
  - Strictly 1:1 Bilingual Steps (eff_bs=16 = 8 EN + 8 ZH per optimizer step):
      * EN micro-batch: 80% real 2.1b z_tf + 20% noisy GT mu (gt_noise_std=0.15) from train_100h_cache.pt.
      * ZH micro-batch: 80% noisy GT mu (gt_noise_std=0.15) + 20% clean GT mu from zh_a1_100h_cache.pt.
  - Dual Val Selection: monitors BOTH held-out EN val_loss_h and held-out ZH val_loss_h; picks best.pt by mean.
  - Dual-Language Evaluation:
      1. English Guardrail: dev200 (n=200, real 2.1b CG512 AR z_hat, nfe=6, streaming=True) -> WER, Hard WER,
         PLR, CAM++, RTF + writes wavlm_jobs_en.json for blind WavLM-TDNN & paired bootstrap vs locked 2.82%/0.616!
      2. Chinese Proof: dev_zh200 (n=50 stratified across all 20 unseen test_only AISHELL-3 speakers, GT mu -> A1
         -> flow.pt + hift.pt, nfe=6, streaming=True) comparing GT_24k vs Locked_EN_A1 vs New_Bilingual_A1 on
         Chinese CER (vs Ref & vs GT_ASR), CAM++, blind WavLM-TDNN, + 10-utterance side-by-side listening_pack!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from mot_speech.codec.cosyvoice2_z128_flow import CosyVoice2Z128FlowBridge
from mot_speech.codec.mel_hift import load_cosyvoice2_hift
from mot_speech.utils.speaker_utils import CampplusExtractor
from tools.run_p0_a0_0_oracle import WHISPER_DIR, WHISPER_PY
from tools.run_zh_q1q2_gate import compare_tone_contours, compute_cer, load_wav_1d, nanmean_round, transcribe_batch_faster_whisper_zh
from tools.train_and_eval_p0_a0_1 import eval_adapter_split
from tools.train_and_eval_p0_a1 import collate_batch_capped

ROOT = Path.home() / "projects/cosyvoice2-speed"
CV2_DIR = ROOT / "pretrained_models/acoustic_backend"
BENCH_DIR = ROOT / "runs/mot-v1/benchmarks"
LOCKED_EN_A1_CKPT = ROOT / "runs/mot-v1/p0_a1_100h/run_100h_25k/best.pt"
EN_TRAIN_CACHE = ROOT / "runs/mot-v1/p0_a1_100h/train_100h_cache.pt"
EN_S3_MEL_CACHE = ROOT / "runs/mot-v1/p0_a0_cv2flow/cache_eval_s3_mel.pt"
EN_ZHAT_CACHE = ROOT / "runs/mot-v1/p0_a1_100h/cache_eval_21b_zhat_cg512.pt"
ZH_DATA_DIR = ROOT / "runs/mot-v2-bilingual/data_phase1"
SR = 24000


def collate_zh_batch_capped(
    uids: list[str],
    cache: dict,
    rng: random.Random,
    device: torch.device,
    noisy_prob: float = 0.80,
    gt_noise_std: float = 0.15,
    max_z_frames: int = 150,
) -> tuple[torch.Tensor, ...]:
    lat_std = cache["lat_std"].float()
    z_list, s3_list, mel_list, spk_list = [], [], [], []
    zl, tl, ml = [], [], []
    for u in uids:
        z = cache["z_gt"][u].float()
        if gt_noise_std > 0.0 and rng.random() < noisy_prob:
            z = z + torch.randn_like(z) * (gt_noise_std * lat_std)
        s3 = cache["s3_tok"][u].long()
        mel = cache["mel_80"][u].float()
        spk = cache["spk_192"][u].float()
        if z.shape[0] > max_z_frames:
            max_start = min(z.shape[0] - max_z_frames, max(0, s3.shape[0] // 2 - max_z_frames), max(0, mel.shape[0] // 4 - max_z_frames))
            st = rng.randint(0, max(0, max_start))
            z = z[st : st + max_z_frames]
            s3 = s3[st * 2 : (st + max_z_frames) * 2]
            mel = mel[st * 4 : (st + max_z_frames) * 4]
        z_list.append(z); s3_list.append(s3); mel_list.append(mel); spk_list.append(spk)
        zl.append(z.shape[0]); tl.append(s3.shape[0]); ml.append(mel.shape[0])

    B = len(uids)
    Lz, Lt, Lm = max(zl), max(tl), max(ml)
    z_b = torch.zeros((B, Lz, 128), dtype=torch.float32)
    s3_b = torch.zeros((B, Lt), dtype=torch.long)
    mel_b = torch.zeros((B, Lm, 80), dtype=torch.float32)
    spk_b = torch.stack(spk_list, dim=0)
    for i in range(B):
        z_b[i, : zl[i]] = z_list[i]
        s3_b[i, : tl[i]] = s3_list[i]
        mel_b[i, : ml[i]] = mel_list[i]

    return (
        z_b.to(device),
        torch.tensor(zl, device=device, dtype=torch.long),
        s3_b.to(device),
        torch.tensor(tl, device=device, dtype=torch.long),
        mel_b.to(device),
        torch.tensor(ml, device=device, dtype=torch.long),
        spk_b.to(device),
    )


@torch.no_grad()
def run_dual_val(
    bridge: CosyVoice2Z128FlowBridge,
    en_val_uids: list[str],
    en_cache: dict,
    zh_val_uids: list[str],
    zh_cache: dict,
    device: torch.device,
    batch_size: int = 8,
    max_utts: int = 400,
) -> dict:
    bridge.eval()
    rng = random.Random(123)
    res = {}
    for lang, uids, cache, is_zh in [("en", en_val_uids, en_cache, False), ("zh", zh_val_uids, zh_cache, True)]:
        sub = uids[:max_utts]
        tot_tok = tot_h = tot_tcos = tot_hcos = 0.0
        nb = 0
        for i in range(0, len(sub), batch_size):
            bu = sub[i : i + batch_size]
            if not bu:
                continue
            if is_zh:
                z, zl, s3, tl, mel, ml, spk = collate_zh_batch_capped(bu, cache, rng, device, noisy_prob=0.0, gt_noise_std=0.0)
            else:
                z, zl, s3, tl, mel, ml, spk = collate_batch_capped(bu, cache, rng, device, use_ztf_prob=1.0, gt_noise_std=0.0)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = bridge.forward_loss(z, zl, s3, tl, mel, ml, spk, streaming=True, tok_weight=1.0, h_weight=1.0, cfm_weight=0.0)
            tot_tok += float(out["loss_tok"].item())
            tot_h += float(out["loss_h"].item())
            tot_tcos += float(out["tok_cos"].item())
            tot_hcos += float(out["h_cos"].item())
            nb += 1
        d = max(1, nb)
        res[f"{lang}_loss_tok"] = round(tot_tok / d, 4)
        res[f"{lang}_loss_h"] = round(tot_h / d, 4)
        res[f"{lang}_tok_cos"] = round(tot_tcos / d, 4)
        res[f"{lang}_h_cos"] = round(tot_hcos / d, 4)
    res["mean_loss_h"] = round(0.5 * (res["en_loss_h"] + res["zh_loss_h"]), 4)
    return res


@torch.inference_mode()
def render_adapter_from_gt_mu(
    bridge: CosyVoice2Z128FlowBridge,
    hift,
    z_tgt: torch.Tensor,   # [T, 128]
    z_prm: torch.Tensor,   # [Tp, 128]
    mel_prm: torch.Tensor, # [T_50, 80]
    spk_prm: torch.Tensor, # [192]
    device: torch.device,
    *,
    seed: int = 2000,
    nfe: int = 6,
) -> np.ndarray:
    torch.manual_seed(seed)
    mel_hat = bridge.inference_from_z128(
        z_tgt.float().unsqueeze(0).to(device),
        mel_prm.float().unsqueeze(0).to(device),
        spk_prm.float().unsqueeze(0).to(device),
        prompt_z128=z_prm.float().unsqueeze(0).to(device),
        n_timesteps=nfe,
        streaming=True,
    )
    wav, _ = hift.inference(speech_feat=mel_hat)
    return wav.squeeze().float().cpu().numpy()


def eval_zh_dev_comparison(
    bilingual_bridge: CosyVoice2Z128FlowBridge,
    locked_en_ckpt: Path,
    hift,
    spk_ext: CampplusExtractor,
    zh_dev_ds: dict,
    zh_dev_cache: dict,
    out_dir: Path,
    device: torch.device,
    *,
    n_eval: int = 50,
    n_listen: int = 10,
) -> dict:
    """Evaluates GT_24k vs Locked_EN_A1 vs New_Bilingual_A1 on unseen dev_zh200 pairs (all 20 unseen spks)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = zh_dev_ds["pairs"]
    # Stratified pick across all 20 speakers (e.g., 2-3 pairs per speaker -> 50 total)
    step = max(1, len(pairs) // max(1, n_eval))
    chosen = pairs[::step][:n_eval]
    utts = zh_dev_ds["utterances"]

    # Load locked EN A1 adapter weights into a temporary bridge (never modifies locked ckpt)
    en_bridge = CosyVoice2Z128FlowBridge.from_pretrained(
        CV2_DIR, device=device,
        lat_mean=zh_dev_cache["lat_mean"], lat_std=zh_dev_cache["lat_std"],
        freeze_all_flow=True, pre_dilations=(1, 2, 1), post_dilations=(1, 2, 1, 2), kernel_size=3,
    )
    en_ck = torch.load(locked_en_ckpt, map_location="cpu", weights_only=True)
    en_bridge.adapter.load_state_dict(en_ck["adapter"])
    en_bridge.eval()
    bilingual_bridge.eval()

    arms = ["zh_gt_24k", "zh_locked_en_a1", "zh_bilingual_a1"]
    wav_dirs = {a: out_dir / "wavs" / a for a in arms}
    for d in wav_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    prm_dir = out_dir / "wavs" / "prompts_24k"
    prm_dir.mkdir(parents=True, exist_ok=True)

    arm_wavs = {a: [] for a in arms}
    arm_cams = {a: [] for a in arms}
    arm_tones = {a: [] for a in arms}
    wavlm_jobs = []
    refs = []
    prm_24k_cache = {}

    for idx, p in enumerate(chosen):
        puid, tuid = p["prompt_utt_id"], p["target_utt_id"]
        pu, tu = utts[puid], utts[tuid]
        refs.append(tu["text"])

        if puid not in prm_24k_cache:
            pw24 = load_wav_1d(pu["wav_path"], SR).numpy()
            ppath = prm_dir / f"{puid}.wav"
            sf.write(str(ppath), pw24, SR)
            prm_24k_cache[puid] = str(ppath)

        gt_np = load_wav_1d(tu["wav_path"], SR).numpy()
        p_gt = wav_dirs["zh_gt_24k"] / f"p{idx:03d}_{tuid}.wav"
        sf.write(str(p_gt), gt_np, SR)

        zt = zh_dev_cache["z_gt"][tuid]
        zp = zh_dev_cache["z_gt"][puid]
        mp = zh_dev_cache["mel_80"][puid]
        sp = zh_dev_cache["spk_192"][puid]
        sp_norm = F.normalize(sp.float(), dim=-1)

        en_np = render_adapter_from_gt_mu(en_bridge, hift, zt, zp, mp, sp, device, seed=2000 + idx, nfe=6)
        p_en = wav_dirs["zh_locked_en_a1"] / f"p{idx:03d}_{tuid}.wav"
        sf.write(str(p_en), en_np, SR)

        bi_np = render_adapter_from_gt_mu(bilingual_bridge, hift, zt, zp, mp, sp, device, seed=2000 + idx, nfe=6)
        p_bi = wav_dirs["zh_bilingual_a1"] / f"p{idx:03d}_{tuid}.wav"
        sf.write(str(p_bi), bi_np, SR)

        for aname, apath, anp in [("zh_gt_24k", p_gt, gt_np), ("zh_locked_en_a1", p_en, en_np), ("zh_bilingual_a1", p_bi, bi_np)]:
            arm_wavs[aname].append(str(apath))
            g_emb = F.normalize(spk_ext.extract_waveform(torch.from_numpy(anp).float().unsqueeze(0), SR).float().reshape(-1), dim=-1)
            arm_cams[aname].append(float(torch.dot(g_emb, sp_norm).item()))
            arm_tones[aname].append(compare_tone_contours(gt_np, anp, SR))
            wavlm_jobs.append({
                "group": aname, "id": f"{aname}_p{idx:03d}", "pair_idx": idx,
                "tgt_spk": tu["speaker_id"], "gen_wav": str(apath),
                "ref_wav": prm_24k_cache[puid], "src_wav": str(p_gt),
            })

    # Curate side-by-side Chinese listening pack
    lp_dir = out_dir / "listening_pack_zh"
    lp_dir.mkdir(parents=True, exist_ok=True)
    m_lines = ["Step 5.2 Bilingual A1 Chinese Listening Pack (Unseen dev_zh200 Speakers)\n"]
    for idx in range(min(n_listen, len(chosen))):
        p = chosen[idx]
        tu = utts[p["target_utt_id"]]
        sdir = lp_dir / f"sample_p{idx:03d}_{tu['speaker_id']}"
        sdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prm_24k_cache[p["prompt_utt_id"]], sdir / "0_prompt.wav")
        shutil.copy2(arm_wavs["zh_gt_24k"][idx], sdir / "1_gt_24k.wav")
        shutil.copy2(arm_wavs["zh_locked_en_a1"][idx], sdir / "2_old_en_a1.wav")
        shutil.copy2(arm_wavs["zh_bilingual_a1"][idx], sdir / "3_new_bilingual_a1.wav")
        m_lines.append(f"[p{idx:03d} {tu['speaker_id']}] {tu['text']}")
    (lp_dir / "manifest.txt").write_text("\n".join(m_lines), encoding="utf-8")

    del en_bridge
    torch.cuda.empty_cache()

    # Batch offline Chinese ASR (single load)
    all_w, slices = [], {}
    for a in arms:
        st = len(all_w)
        all_w.extend(arm_wavs[a])
        slices[a] = (st, len(all_w))
    all_hyps = transcribe_batch_faster_whisper_zh(all_w, WHISPER_DIR, WHISPER_PY, language="zh")
    gt_hyps = all_hyps[slices["zh_gt_24k"][0] : slices["zh_gt_24k"][1]]

    zh_summary = {}
    for a in arms:
        st, ed = slices[a]
        hyps = all_hyps[st:ed]
        c_ref = compute_cer(refs, hyps)
        c_gt = compute_cer(gt_hyps, hyps)
        f0r_m = nanmean_round([t["f0_r"] for t in arm_tones[a]], 4)
        st_m = nanmean_round([t["semitone_mae"] for t in arm_tones[a]], 3)
        er_m = nanmean_round([t["energy_r"] for t in arm_tones[a]], 4)
        zh_summary[a] = {
            "n": len(chosen),
            "n_speakers": len({utts[p["target_utt_id"]]["speaker_id"] for p in chosen}),
            "cer_vs_ref_pct": c_ref["cer_pct"],
            "cer_vs_gt_asr_pct": c_gt["cer_pct"],
            "f0_r_mean": f0r_m,
            "semitone_mae_mean": st_m,
            "energy_r_mean": er_m,
            "cam_sim_mean": round(float(np.mean(arm_cams[a])), 4),
            "sample_hyps": [{"ref": refs[i], "hyp": hyps[i]} for i in range(min(5, len(refs)))],
        }
        print("  [ZH DEV %-18s] CER_vs_Ref=%5.2f%% | CER_vs_GT=%5.2f%% | F0_r=%s | ST_MAE=%s | E_r=%s | CAM++=%.4f" % (
            a, c_ref["cer_pct"], c_gt["cer_pct"], f0r_m, st_m, er_m, zh_summary[a]["cam_sim_mean"]), flush=True)

    (out_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(wavlm_jobs, indent=2), encoding="utf-8")
    return zh_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/mot-v2-bilingual/a1_bilingual_200h")
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch-size", type=int, default=8, help="Per-language micro-batch size (eff_bs = 8 EN + 8 ZH = 16)")
    ap.add_argument("--max-z-frames", type=int, default=150)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--tok-weight", type=float, default=0.5)
    ap.add_argument("--h-weight", type=float, default=2.0)
    ap.add_argument("--cfm-weight", type=float, default=0.5)
    ap.add_argument("--en-ztf-prob", type=float, default=0.80)
    ap.add_argument("--zh-noisy-prob", type=float, default=0.80)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--max-en-dev", type=int, default=200)
    ap.add_argument("--max-zh-dev", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 6
        args.batch_size = 4
        args.warmup_steps = 2
        args.val_every = 3
        args.max_en_dev = 4
        args.max_zh_dev = 4

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Step 5.2 Bilingual A1] Loading EN 100h + ZH 100h caches (smoke={args.smoke})...", flush=True)
    en_cache = torch.load(EN_TRAIN_CACHE, map_location="cpu", weights_only=True)
    zh_cache = torch.load(ZH_DATA_DIR / "zh_a1_100h_cache.pt", map_location="cpu", weights_only=True)
    assert torch.allclose(en_cache["lat_mean"].float(), zh_cache["lat_mean"].float(), atol=1e-5), "lat_mean mismatch!"
    assert torch.allclose(en_cache["lat_std"].float(), zh_cache["lat_std"].float(), atol=1e-5), "lat_std mismatch!"

    def split_spks(cache: dict, seed: int) -> tuple[list[str], list[str], int]:
        uids = list(cache["uids"])
        spks = sorted(set(cache["spk_ids"].values()))
        r = random.Random(seed)
        r.shuffle(spks)
        n_v = max(1, int(0.03 * len(spks)))
        vspks = set(spks[:n_v])
        v_u = [u for u in uids if cache["spk_ids"][u] in vspks]
        t_u = [u for u in uids if cache["spk_ids"][u] not in vspks]
        return (t_u if t_u else uids), v_u, n_v

    en_tr, en_val, en_nv = split_spks(en_cache, args.seed)
    zh_tr, zh_val, zh_nv = split_spks(zh_cache, args.seed + 1)
    print(f"[Data] EN: {en_cache.get('hours',0)}h (tr={len(en_tr)}, val={len(en_val)}/{en_nv}spks) | "
          f"ZH: {zh_cache.get('hours',0)}h (tr={len(zh_tr)}, val={len(zh_val)}/{zh_nv}spks)", flush=True)

    # Init strictly causal 10.07M adapter & warm-start from locked EN A1 best.pt
    bridge = CosyVoice2Z128FlowBridge.from_pretrained(
        CV2_DIR, device=device,
        lat_mean=en_cache["lat_mean"], lat_std=en_cache["lat_std"],
        freeze_all_flow=True, pre_dilations=(1, 2, 1), post_dilations=(1, 2, 1, 2), kernel_size=3,
    )
    en_ck = torch.load(LOCKED_EN_A1_CKPT, map_location="cpu", weights_only=True)
    bridge.adapter.load_state_dict(en_ck["adapter"])
    print(f"[Warm-Start] Loaded locked EN A1 adapter from {LOCKED_EN_A1_CKPT} (step={en_ck.get('step')})", flush=True)

    non_ad = sum(p.numel() for n, p in bridge.named_parameters() if p.requires_grad and not n.startswith("adapter."))
    n_ad = sum(p.numel() for p in bridge.adapter.parameters() if p.requires_grad)
    assert non_ad == 0, f"Expected 0 trainable flow params, got {non_ad}"

    # Strict causality gate
    bridge.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        zs = torch.randn(1, 20, 128, device=device)
        zl = torch.cat([zs, torch.randn(1, 15, 128, device=device) * 10.0], dim=1)
        pdiff = float((bridge.adapter(zs) - bridge.adapter(zl)[:, :40, :]).abs().max().item())
        bridge.adapter.double()
        pdiff64 = float((bridge.adapter(zs.double()) - bridge.adapter(zl.double())[:, :40, :]).abs().max().item())
        bridge.adapter.float()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert pdiff < 1e-5 and pdiff64 < 1e-12, f"Causality test failed! fp32={pdiff}, fp64={pdiff64}"
    print(f"[PreCheck] adapter={n_ad/1e6:.2f}M, non_adapter=0, prefix_diff(fp32)={pdiff:.3e}, prefix_diff(fp64)={pdiff64:.3e} PASSED", flush=True)

    # Step-0 dual val baseline (shows EN strong, ZH OOD before bilingual training!)
    v0 = run_dual_val(bridge, en_val, en_cache, zh_val, zh_cache, device, batch_size=args.batch_size, max_utts=(16 if args.smoke else 400))
    print(f"  [VAL step=0 (warm EN A1)] {v0}", flush=True)

    trainable = list(bridge.adapter.parameters())
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)

    def lr_lambda(st: int) -> float:
        if st < args.warmup_steps:
            return float(st + 1) / float(max(1, args.warmup_steps))
        prog = (st - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(args.seed)

    best_val = float("inf")
    best_ckpt = args.out_dir / "best.pt"
    acc = {"en_loss": 0.0, "zh_loss": 0.0, "en_hcos": 0.0, "zh_hcos": 0.0}
    log_n = 0
    log_every = 2 if args.smoke else 500
    tlog = args.out_dir / "train_log.jsonl"

    bridge.train()
    assert not bridge.flow.training

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        streaming = rng.random() < 0.70

        # Micro-batch 1: English (50% weight)
        bu_en = rng.choices(en_tr, k=min(args.batch_size, len(en_tr)))
        z, zl, s3, tl, mel, ml, spk = collate_batch_capped(
            bu_en, en_cache, rng, device, use_ztf_prob=args.en_ztf_prob, gt_noise_std=0.15, max_z_frames=args.max_z_frames
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_en = bridge.forward_loss(
                z, zl, s3, tl, mel, ml, spk, streaming=streaming,
                tok_weight=args.tok_weight, h_weight=args.h_weight, cfm_weight=args.cfm_weight,
            )
        (out_en["loss"] * 0.5).backward()

        # Micro-batch 2: Chinese (50% weight)
        bu_zh = rng.choices(zh_tr, k=min(args.batch_size, len(zh_tr)))
        z, zl, s3, tl, mel, ml, spk = collate_zh_batch_capped(
            bu_zh, zh_cache, rng, device, noisy_prob=args.zh_noisy_prob, gt_noise_std=0.15, max_z_frames=args.max_z_frames
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_zh = bridge.forward_loss(
                z, zl, s3, tl, mel, ml, spk, streaming=streaming,
                tok_weight=args.tok_weight, h_weight=args.h_weight, cfm_weight=args.cfm_weight,
            )
        (out_zh["loss"] * 0.5).backward()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        acc["en_loss"] += float(out_en["loss"].item())
        acc["zh_loss"] += float(out_zh["loss"].item())
        acc["en_hcos"] += float(out_en["h_cos"].item())
        acc["zh_hcos"] += float(out_zh["h_cos"].item())
        log_n += 1

        if step % log_every == 0 or step == args.steps:
            d = max(1, log_n)
            lr_now = sched.get_last_lr()[0]
            rec = {
                "step": step, "en_loss": round(acc["en_loss"]/d, 4), "zh_loss": round(acc["zh_loss"]/d, 4),
                "en_hcos": round(acc["en_hcos"]/d, 4), "zh_hcos": round(acc["zh_hcos"]/d, 4),
                "lr": round(lr_now, 6), "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            with tlog.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec) + "\n")
            print(f"  step={step:5d}/{args.steps} | EN loss={rec['en_loss']:.4f} h_cos={rec['en_hcos']:.4f} | "
                  f"ZH loss={rec['zh_loss']:.4f} h_cos={rec['zh_hcos']:.4f} | lr={lr_now:.2e} ({rec['elapsed_sec']:.0f}s)", flush=True)
            acc = {k: 0.0 for k in acc}
            log_n = 0

        if step % args.val_every == 0 or step == args.steps:
            vm = run_dual_val(bridge, en_val, en_cache, zh_val, zh_cache, device, batch_size=args.batch_size, max_utts=(16 if args.smoke else 400))
            print(f"  [VAL step={step}] {vm}", flush=True)
            if vm["mean_loss_h"] < best_val:
                best_val = vm["mean_loss_h"]
                torch.save({
                    "step": step, "val": vm,
                    "adapter_cfg": bridge.adapter.get_config(),
                    "adapter": bridge.adapter.state_dict(),
                }, best_ckpt)
            bridge.train()

    torch.save({
        "step": args.steps,
        "adapter_cfg": bridge.adapter.get_config(),
        "adapter": bridge.adapter.state_dict(),
    }, args.out_dir / "last.pt")
    print(f"[Step 5.2 Bilingual A1] Training done in {time.perf_counter()-t0:.1f}s (best mean_loss_h={best_val:.4f})", flush=True)

    # Free training caches before running dual-language evaluation
    del en_cache, zh_cache, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    # Load best.pt for dual-language evaluation
    ck = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    bridge.adapter.load_state_dict(ck["adapter"])
    bridge.eval()

    hift = load_cosyvoice2_hift(CV2_DIR / "hift.pt", device)
    spk_ext = CampplusExtractor(CV2_DIR / "campplus.onnx")

    # ---- Eval 1: English Guardrail (dev200, real 2.1b CG512 AR z_hat, nfe=6, streaming=True) ----
    print("\n--- [Eval 1/2] English Guardrail: dev200 (real 2.1b AR z_hat, nfe=6, streaming=True) ---", flush=True)
    eval_cache = torch.load(EN_S3_MEL_CACHE, map_location="cpu", weights_only=True)
    zhat_cache = torch.load(EN_ZHAT_CACHE, map_location="cpu", weights_only=True)
    dev_ds = json.loads((BENCH_DIR / "dev200.json").read_text(encoding="utf-8"))
    dev_pairs = dev_ds["pairs"][: args.max_en_dev]
    dev_lats = torch.load(BENCH_DIR / "latents_dev200_128d.pt", map_location="cpu", weights_only=True)["latents"]
    dev_spks = torch.load(BENCH_DIR / "spk_dev200.pt", map_location="cpu", weights_only=True)

    en_eval_dir = args.out_dir / "eval_en_dev200_nfe6"
    en_summ = eval_adapter_split(
        bridge, hift, spk_ext, dev_ds, dev_pairs,
        eval_cache["dev_s3"], eval_cache["dev_mel"], dev_lats, dev_spks, zhat_cache["dev"],
        en_eval_dir, input_mode="ar_zhat", prompt_mode="adapter", nfe=6, streaming=True, device=device,
    )
    ov = en_summ["overall"]
    print(f"  [EN dev200 n={len(dev_pairs)}] WER={ov['wer']*100:.2f}% | Hard={en_summ['hard_text']['wer']*100:.2f}% | "
          f"PLR={ov['plr_pct']:.3f}% | CAM++={ov['sim']:.4f} | RTF={ov['total_rtf']:.4f}", flush=True)

    # Write WavLM jobs for English dev200 (so blind WavLM-TDNN scores EN too!)
    en_wavlm_jobs = []
    for i, p in enumerate(dev_pairs):
        pu, tu = dev_ds["utterances"][p["prompt_utt_id"]], dev_ds["utterances"][p["target_utt_id"]]
        wp = en_eval_dir / f"{i:03d}.wav"
        assert wp.exists(), f"Missing EN eval wav: {wp}"
        if True:
            en_wavlm_jobs.append({
                "group": "en_dev200_bilingual_a1", "id": p["pair_id"], "pair_idx": i,
                "tgt_spk": str(tu["speaker_id"]), "gen_wav": str(wp),
                "ref_wav": pu["wav_path"], "src_wav": pu["wav_path"],
            })
    (en_eval_dir / "wavlm_jobs_stageB1.json").write_text(json.dumps(en_wavlm_jobs, indent=2), encoding="utf-8")

    # ---- Eval 2: Chinese Proof (unseen dev_zh200, GT mu -> Locked EN A1 vs New Bilingual A1, nfe=6) ----
    print("\n--- [Eval 2/2] Chinese Proof: dev_zh200 (Unseen AISHELL-3 speakers, GT mu -> A1, nfe=6) ---", flush=True)
    zh_dev_ds = json.loads((ZH_DATA_DIR / "dev_zh200.json").read_text(encoding="utf-8"))
    zh_dev_cache = torch.load(ZH_DATA_DIR / "dev_zh200_cache.pt", map_location="cpu", weights_only=True)
    zh_eval_dir = args.out_dir / "eval_zh_dev50_nfe6"
    zh_summ = eval_zh_dev_comparison(
        bridge, LOCKED_EN_A1_CKPT, hift, spk_ext, zh_dev_ds, zh_dev_cache,
        zh_eval_dir, device, n_eval=args.max_zh_dev, n_listen=(2 if args.smoke else 10),
    )

    report = {
        "smoke": args.smoke,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "best_step": ck["step"],
        "best_val": ck["val"],
        "step0_val": v0,
        "prefix_diff_fp32": pdiff, "prefix_diff_fp64": pdiff64,
        "en_dev200_nfe6": {"overall": ov, "hard_text": en_summ["hard_text"]},
        "zh_dev_nfe6": zh_summ,
    }
    (args.out_dir / "bilingual_a1_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Step 5.2 Bilingual A1] ALL DONE in {report['elapsed_sec']}s -> {args.out_dir / 'bilingual_a1_report.json'}", flush=True)


if __name__ == "__main__":
    main()
