"""Build a native_trainable frame_embedding asset for Mimi (12.5Hz x 8, 2048 vocab).

Maps each Mimi codebook index via its true split-RVQ latent space:
  z(c) = out_sem(e_0) + sum_{k=1..7} out_ac(e_k) in R^512
through an isometric orthogonal lifting P: R^512 -> R^hidden (Qwen2 hidden=896),
calibrated so per-frame embeddings match CosyVoice2's pretrained speech_embedding RMS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F
from transformers import MimiModel


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--sample-dataset", type=Path, required=True, help="Encoded Mimi dev dataset to calibrate RMS.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    codec = cfg["codec"]
    assert codec["kind"] == "mimi"
    ckpt_file = (args.config.resolve().parent / codec["checkpoint"]).resolve()
    sha = file_sha256(ckpt_file)
    assert sha == codec["checkpoint_sha256"], f"SHA mismatch: {sha} vs {codec['checkpoint_sha256']}"

    mimi = MimiModel.from_pretrained(ckpt_file.parent, local_files_only=True).eval()
    k_act = int(codec["active_codebooks"])
    vocab = int(codec["codebook_size"])

    qs = mimi.quantizer.semantic_residual_vector_quantizer
    qa = mimi.quantizer.acoustic_residual_vector_quantizer
    assert vocab == mimi.config.codebook_size
    cdim = int(mimi.config.codebook_dim)  # 256
    ldim = int(mimi.config.hidden_size)   # 512

    # Hidden size of CosyVoice2 Qwen2 backbone
    model_dir = (args.config.resolve().parent / cfg["backbone"]["model_dir"]).resolve()
    llm_sd = torch.load(model_dir / "llm.pt", map_location="cpu", weights_only=True)
    se = llm_sd["speech_embedding.weight"].float()
    target_rms = float(se.square().mean(dim=-1).sqrt().median().item())
    qwen_hidden = int(se.shape[1])  # 896

    # Assemble true per-codebook tables [K, V, 256] and linear projection [896, K*256]
    tables = [qs.layers[0].codebook.embed.float().clone()]
    projs = [qs.output_proj.weight.squeeze(-1).float().clone()]  # [512, 256]
    for i in range(k_act - 1):
        tables.append(qa.layers[i].codebook.embed.float().clone())
        projs.append(qa.output_proj.weight.squeeze(-1).float().clone())
    codebook = torch.stack(tables, dim=0)  # [K, V, 256]

    # Orthogonal isometric matrix P: R^512 -> R^896 (P^T P = I_512)
    gen = torch.Generator().manual_seed(args.seed)
    rand_mat = torch.randn(qwen_hidden, ldim, generator=gen)
    q_ortho, _ = torch.linalg.qr(rand_mat, mode="reduced")  # [896, 512], orthonormal columns

    raw_blocks = [q_ortho @ p for p in projs]
    raw_weight = torch.cat(raw_blocks, dim=1)  # [896, K*256]

    # Calibrate global scalar on real encoded Mimi dev frames so median output RMS == target_rms
    man = json.loads(args.sample_dataset.read_text(encoding="utf-8"))
    base = args.sample_dataset.parent
    frame_vecs = []
    for uid in sorted(man["utterances"].keys())[:40]:
        c = torch.load(base / man["utterances"][uid]["codes_path"], map_location="cpu", weights_only=False)["codes"][:, :k_act]
        emb = torch.stack([codebook[k][c[:, k]] for k in range(k_act)], dim=1).flatten(1)
        frame_vecs.append(F.linear(emb, raw_weight))
    all_out = torch.cat(frame_vecs, dim=0)
    mean_vec = all_out.mean(dim=0)
    raw_rms = float((all_out - mean_vec).square().mean(dim=-1).sqrt().median().item())
    scale = target_rms / max(raw_rms, 1e-8)

    weight = raw_weight * scale
    bias = -mean_vec * scale
    cal_out = F.linear(
        torch.cat([torch.stack([codebook[k][torch.load(base / man["utterances"][uid]["codes_path"], map_location="cpu", weights_only=False)["codes"][:, k]] for k in range(k_act)], dim=1).flatten(1) for uid in sorted(man["utterances"].keys())[:40]], dim=0),
        weight, bias,
    )
    cal_rms = float(cal_out.square().mean(dim=-1).sqrt().median().item())
    print(f"Calibrated Mimi native embedding: shape={tuple(codebook.shape)} weight={tuple(weight.shape)} "
          f"target_rms={target_rms:.4f} -> calibrated_rms={cal_rms:.4f} (std={float(cal_out.std()):.4f})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "codebook": codebook.contiguous(),
        "weight": weight.contiguous(),
        "bias": bias.contiguous(),
        "dac_sha256": sha,
        "target_rms": target_rms,
        "calibrated_rms": cal_rms,
    }, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
