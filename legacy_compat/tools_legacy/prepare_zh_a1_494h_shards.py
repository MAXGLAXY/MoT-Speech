"""Phase 6 #4 Data Prep: Build Sharded 494h ZH A1 Cache (s3_tok + mel_80 + Phase-2 LM z_tf).

Reuses:
  - data_phase2/manifest_zh_phase2_train_pairs.json (310,226 utts, 494.1h)
  - data_phase2/latents_zh_phase2_128d.pt (all z_gt 128d)
  - data_phase2/spk_zh_phase2.pt (all CAM++ 192d)
  - data_phase1/zh_a1_100h_cache.pt (already extracted s3_tok + mel_80 for 78,149 utts!)

Extracts into crash-resumable shards (val_shard.pt + shard_XXXX.pt):
  - z_tf   : batched teacher-forced latent from lm_bilingual_p2_494h_30k/best.pt (cfg=2.0, nfe=4, ns=0.5)
  - s3_tok : speech_tokenizer_v2.onnx 25Hz tokens (skipped when already in zh_a1_100h_cache.pt)
  - mel_80 : 50Hz 80-bin mel spectrogram (skipped when already in zh_a1_100h_cache.pt)

Strictly speaker-disjoint against dev_zh200 + sealed_test_zh, plus deterministic 3% train-speaker val_shard!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import random
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import torch
import torchaudio
import whisper
from torch.nn.utils.rnn import pad_sequence

from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
from mot_speech.codec.mel_hift import extract_cosyvoice2_mel
from mot_speech.llm.qwen25_continuous_lm import tokenize_text_pair
from tools.prepare_zh_phase1_cache import load_audio_24k_1d, make_fast_s3_session
from tools.run_phase4_2_llm_probes import CV2_DIR, ROOT, SR
MODEL_DIR = ROOT / 'pretrained_models/Qwen2.5-0.5B-Instruct'

P1_DIR = ROOT / "runs/mot-v2-bilingual/data_phase1"
P2_DIR = ROOT / "runs/mot-v2-bilingual/data_phase2"
DEFAULT_LM_CKPT = ROOT / "runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt"
EN_A1_CACHE = ROOT / "runs/mot-v1/p0_a1_100h/train_100h_cache.pt"


def _prep_audio_cpu(item: tuple[dict, bool]):
    u, need_s3_mel = item
    if not need_s3_mel:
        return (u, None, None)
    try:
        w24 = load_audio_24k_1d(u["wav_path"])
        if w24.numel() < int(1.0 * SR) or w24.numel() > int(15.0 * SR):
            return None
        w16 = torchaudio.functional.resample(w24.unsqueeze(0), SR, 16000)
        if w16.shape[1] > 16000 * 30:
            w16 = w16[:, : 16000 * 30]
        feat_np = whisper.log_mel_spectrogram(w16, n_mels=128).numpy()
        return (u, w24, feat_np)
    except Exception:
        return None


@torch.inference_mode()
def extract_ztf_batch(
    lm,
    tok,
    batch_items: list[dict],
    utts: dict,
    lats: dict,
    spks: dict,
    device: torch.device,
    seed: int,
    *,
    noise_scale: float = 0.5,
) -> dict[str, torch.Tensor]:
    B = len(batch_items)
    cids, uids, pzs, tzs, pls, tls, pspks = [], [], [], [], [], [], []
    tuids = []
    for it in batch_items:
        pu, tu = utts[it["prompt_utt_id"]], utts[it["target_utt_id"]]
        cid, uid = tokenize_text_pair(tok, pu["text"], tu["text"], device)
        pz = lats[it["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        tz = lats[it["target_utt_id"]].to(device=device, dtype=torch.float32)
        pspk = spks[it["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        cids.append(cid)
        uids.append(uid)
        pzs.append(pz)
        tzs.append(tz)
        pls.append(pz.shape[0])
        tls.append(tz.shape[0])
        pspks.append(pspk)
        tuids.append(it["target_utt_id"])

    pz_pad = pad_sequence(pzs, batch_first=True)
    tz_pad = pad_sequence(tzs, batch_first=True)
    pl_t = torch.tensor(pls, device=device, dtype=torch.long)
    tl_t = torch.tensor(tls, device=device, dtype=torch.long)
    spk_b = torch.stack(pspks, dim=0)

    cids_2b = tuple(cids) * 2
    uids_2b = tuple(uids) * 2
    pz_2b = pz_pad.repeat(2, 1, 1)
    tz_2b = tz_pad.repeat(2, 1, 1)
    pl_2b = pl_t.repeat(2)
    tl_2b = tl_t.repeat(2)
    spk_2b = spk_b.repeat(2, 1)
    drop_flags = [False] * B + [True] * B

    ex = lm.frame_conditions(
        cids_2b, uids_2b, pz_2b, pl_2b, tz_2b, tl_2b,
        speaker_emb=spk_2b, drop_text_flags=drop_flags, apply_hist_noise=False,
    )
    sum_T = int(sum(tls))
    cond_all = ex["condition"]
    assert cond_all.shape[0] == 2 * sum_T
    cond = cond_all[:sum_T]
    uncond = cond_all[sum_T:]
    kp_b, vp_b, pm_b = lm.flow_head.encode_prompt_kv(
        ex["prompt_z_norm"][:B].to(dtype=cond.dtype), ex["prompt_mask"][:B]
    )
    fidx = ex["frame_batch_idx"][:sum_T]
    p_kv_f = (kp_b[fidx], vp_b[fidx], pm_b[fidx])
    gen = torch.Generator(device=device).manual_seed(seed)
    zn = lm.flow_head.sample_with_prompt(
        cond, uncond, p_kv_f,
        cfg_scale=2.0, nfe=4, noise_scale=noise_scale, sway_coef=-0.5, generator=gen,
    )
    z_tf_all = lm.denorm_z(zn.float()).cpu().to(torch.float16)

    out = {}
    off = 0
    for tuid, tlen in zip(tuids, tls):
        out[tuid] = z_tf_all[off : off + tlen].contiguous()
        off += tlen
    return out


@torch.inference_mode()
def verify_batched_equiv(lm, tok, items: list[dict], utts: dict, lats: dict, spks: dict, device: torch.device) -> float:
    """Verify batched frame_conditions + sample_with_prompt matches B=1 deterministic (ns=0.0)."""
    sub = items[:4]
    batch_res = extract_ztf_batch(lm, tok, sub, utts, lats, spks, device, seed=999, noise_scale=0.0)
    max_diff = 0.0
    for it in sub:
        pu, tu = utts[it["prompt_utt_id"]], utts[it["target_utt_id"]]
        cid, uid = tokenize_text_pair(tok, pu["text"], tu["text"], device)
        pz = lats[it["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        tz = lats[it["target_utt_id"]].to(device=device, dtype=torch.float32)
        pspk = spks[it["prompt_utt_id"]].to(device=device, dtype=torch.float32)
        pl = torch.tensor([pz.shape[0]], device=device, dtype=torch.long)
        tl = torch.tensor([tz.shape[0]], device=device, dtype=torch.long)
        both = lm.frame_conditions(
            (cid, cid), (uid, uid),
            pz.unsqueeze(0).expand(2, -1, -1), pl.expand(2),
            tz.unsqueeze(0).expand(2, -1, -1), tl.expand(2),
            speaker_emb=pspk.unsqueeze(0).expand(2, -1),
            drop_text_flags=[False, True], apply_hist_noise=False,
        )["condition"]
        T = tz.shape[0]
        p_kv = lm.flow_head.encode_prompt_kv(lm.norm_z(pz).unsqueeze(0), None)
        zn = lm.flow_head.sample_with_prompt(
            both[:T], both[T:], p_kv, cfg_scale=2.0, nfe=4, noise_scale=0.0, sway_coef=-0.5,
        )
        ref = lm.denorm_z(zn.float()).cpu().float()
        br = batch_res[it["target_utt_id"]].float()
        diff = float((ref - br).abs().mean().item())
        cos = float(torch.nn.functional.cosine_similarity(ref.reshape(-1), br.reshape(-1), dim=0).item())
        assert cos > 0.999, f"Low cos {cos} on {it['target_utt_id']}"
        max_diff = max(max_diff, diff)
    return max_diff


def process_shard(
    shard_name: str,
    shard_pairs: list[dict],
    out_path: Path,
    utts: dict,
    lats: dict,
    spks: dict,
    reuse_s3: dict,
    reuse_mel: dict,
    s3_sess,
    lm,
    tok,
    device: torch.device,
    lm_batch: int,
    seed: int,
) -> dict:
    if out_path.exists():
        ck = torch.load(out_path, map_location="cpu", weights_only=True)
        print(f"  [{shard_name}] Exists ({len(ck['uids'])} utts) -> skip", flush=True)
        return {"n_utts": len(ck["uids"]), "reused": 0, "extracted": 0}

    t0 = time.perf_counter()
    in0, in1 = s3_sess.get_inputs()[0].name, s3_sess.get_inputs()[1].name
    s3_map, mel_map, ztf_map, spkid_map = {}, {}, {}, {}
    kept_pairs = []
    reused_n = 0
    extracted_n = 0

    prep_inputs = [(utts[pr["target_utt_id"]], pr["target_utt_id"] not in reuse_s3) for pr in shard_pairs]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for pr, res in zip(shard_pairs, ex.map(_prep_audio_cpu, prep_inputs, chunksize=8)):
            if res is None:
                continue
            u, w24, feat_np = res
            tuid = u["utt_id"]
            if w24 is None:
                s3_map[tuid] = reuse_s3[tuid]
                mel_map[tuid] = reuse_mel[tuid]
                reused_n += 1
            else:
                with torch.inference_mode():
                    s3_np = s3_sess.run(None, {in0: feat_np, in1: np.array([feat_np.shape[2]], dtype=np.int32)})[0].flatten()
                    mel = extract_cosyvoice2_mel(w24.unsqueeze(0).to(device))[0].transpose(0, 1).cpu().to(torch.float16)
                s3_map[tuid] = torch.from_numpy(s3_np.astype(np.int16))
                mel_map[tuid] = mel
                extracted_n += 1
            spkid_map[tuid] = u["speaker_id"]
            kept_pairs.append(pr)

    # Sort by target latent length for low padding overhead during batched LM z_tf extraction
    kept_pairs.sort(key=lambda pr: int(lats[pr["target_utt_id"]].shape[0]))
    for i in range(0, len(kept_pairs), lm_batch):
        b = kept_pairs[i : i + lm_batch]
        ztf_map.update(extract_ztf_batch(lm, tok, b, utts, lats, spks, device, seed=seed + i, noise_scale=0.5))

    uids = sorted(ztf_map.keys())
    tmp_path = out_path.with_suffix(".pt.tmp")
    torch.save({
        "uids": uids,
        "spk_ids": spkid_map,
        "z_tf": ztf_map,
        "s3_tok": s3_map,
        "mel_80": mel_map,
    }, tmp_path)
    tmp_path.rename(out_path)
    dt = time.perf_counter() - t0
    print(f"  [{shard_name}] {len(uids)} utts (reused={reused_n}, new_s3mel={extracted_n}) in {dt:.1f}s ({len(uids)/max(1e-3,dt):.1f} utt/s)", flush=True)
    return {"n_utts": len(uids), "reused": reused_n, "extracted": extracted_n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-ckpt", type=Path, default=DEFAULT_LM_CKPT)
    ap.add_argument("--out-dir", type=Path, default=P2_DIR / "zh_a1_494h_shards")
    ap.add_argument("--shard-size", type=int, default=10000)
    ap.add_argument("--lm-batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.out_dir = args.out_dir.parent / (args.out_dir.name + "_smoke")
        args.shard_size = 20
        args.lm_batch = 4

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[#4 Prep] Loading Phase-2 manifest + latents + spk + Phase-1 100h reuse s3/mel...", flush=True)
    p2_ds = json.loads((P2_DIR / "manifest_zh_phase2_train_pairs.json").read_text(encoding="utf-8"))
    dev_ds = json.loads((P1_DIR / "dev_zh200.json").read_text(encoding="utf-8"))
    seal_ds = json.loads((P2_DIR / "sealed_test_zh.json").read_text(encoding="utf-8"))

    held_spks = set(dev_ds.get("dev_speakers", [])) | set(dev_ds.get("sealed_test_speakers", []))
    for u in seal_ds.get("utterances", {}).values():
        held_spks.add(str(u["speaker_id"]).replace("a3_", ""))

    utts = p2_ds["utterances"]
    pairs = p2_ds["pairs"]
    train_spks_raw = {str(u["speaker_id"]).replace("a3_", "") for u in utts.values()}
    assert len(train_spks_raw & held_spks) == 0, "SPEAKER LEAKAGE vs held-out AISHELL-3!"

    lats = torch.load(P2_DIR / "latents_zh_phase2_128d.pt", map_location="cpu", weights_only=True)["latents"]
    spks = torch.load(P2_DIR / "spk_zh_phase2.pt", map_location="cpu", weights_only=True)

    # Deduplicate to 1 pair per unique target_utt_id & filter valid
    seen_t = set()
    uniq_pairs = []
    for pr in pairs:
        puid, tuid = pr["prompt_utt_id"], pr["target_utt_id"]
        if tuid in seen_t:
            continue
        if puid not in lats or tuid not in lats or puid not in spks or tuid not in utts:
            continue
        tz_l = int(lats[tuid].shape[0])
        if tz_l < 12 or tz_l > 250:
            continue
        seen_t.add(tuid)
        uniq_pairs.append(pr)

    # Deterministic 3% speaker-disjoint val split (from train speakers)
    all_spks = sorted({utts[pr["target_utt_id"]]["speaker_id"] for pr in uniq_pairs})
    rng = random.Random(args.seed + 1)
    rng.shuffle(all_spks)
    n_val_spk = max(1, int(0.03 * len(all_spks)))
    val_spks = set(all_spks[:n_val_spk])
    val_pairs = [pr for pr in uniq_pairs if utts[pr["target_utt_id"]]["speaker_id"] in val_spks]
    tr_pairs = [pr for pr in uniq_pairs if utts[pr["target_utt_id"]]["speaker_id"] not in val_spks]
    rng_shuf = random.Random(args.seed)
    rng_shuf.shuffle(tr_pairs)

    if args.smoke:
        val_pairs = val_pairs[:16]
        tr_pairs = tr_pairs[:40]

    print(f"[#4 Prep] Disjoint PASSED (0 heldout overlap). Unique targets={len(uniq_pairs)} | tr={len(tr_pairs)} | val={len(val_pairs)} ({n_val_spk} val spks)", flush=True)

    # Reuse s3_tok + mel_80 from 100h zh_a1_100h_cache.pt and free everything else immediately
    c100 = torch.load(P1_DIR / "zh_a1_100h_cache.pt", map_location="cpu", weights_only=True)
    reuse_s3 = c100["s3_tok"]
    reuse_mel = c100["mel_80"]
    lat_mean = c100["lat_mean"].clone()
    lat_std = c100["lat_std"].clone()
    del c100
    gc.collect()
    print(f"[#4 Prep] Reusing {len(reuse_s3)} s3_tok+mel_80 items from zh_a1_100h_cache.pt", flush=True)

    s3_sess = make_fast_s3_session(CV2_DIR / "speech_tokenizer_v2.onnx")
    lm, tok = load_mot_lm_from_ckpt(str(args.lm_ckpt), str(MODEL_DIR), str(device), "fp32")
    lm.eval()

    max_diff = verify_batched_equiv(lm, tok, tr_pairs, utts, lats, spks, device)
    print(f"[#4 Prep] Batched vs B=1 deterministic z_tf mean_abs_diff = {max_diff:.4e} (all cos > 0.999)", flush=True)
    assert max_diff < 2e-2, f"Batched z_tf diverged! mean_diff={max_diff}"

    # 1. Extract val_shard.pt
    val_stat = process_shard(
        "val_shard", val_pairs, args.out_dir / "val_shard.pt",
        utts, lats, spks, reuse_s3, reuse_mel, s3_sess, lm, tok, device, args.lm_batch, seed=100000,
    )

    # 2. Extract training shards
    n_shards = (len(tr_pairs) + args.shard_size - 1) // args.shard_size
    shard_files = []
    tot_tr = 0
    for si in range(n_shards):
        s_pairs = tr_pairs[si * args.shard_size : (si + 1) * args.shard_size]
        sname = f"shard_{si:04d}"
        spath = args.out_dir / f"{sname}.pt"
        st = process_shard(
            sname, s_pairs, spath,
            utts, lats, spks, reuse_s3, reuse_mel, s3_sess, lm, tok, device, args.lm_batch, seed=200000 + si * 100000,
        )
        shard_files.append(spath.name)
        tot_tr += st["n_utts"]

    manifest = {
        "smoke": args.smoke,
        "lm_ckpt": str(args.lm_ckpt),
        "val_shard": "val_shard.pt",
        "n_val_utts": val_stat["n_utts"],
        "n_val_spks": n_val_spk,
        "train_shards": shard_files,
        "n_train_utts": tot_tr,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    torch.save({"lat_mean": lat_mean, "lat_std": lat_std}, args.out_dir / "lat_stats.pt")
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[#4 Prep COMPLETE in {manifest['elapsed_sec']}s] val={manifest['n_val_utts']} | train={manifest['n_train_utts']} across {len(shard_files)} shards", flush=True)


if __name__ == "__main__":
    main()
