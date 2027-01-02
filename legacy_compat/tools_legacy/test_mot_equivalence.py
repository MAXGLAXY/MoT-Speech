"""Unit tests for MoTContinuousLM: joint-vs-2stage equivalence, batch equivalence, CFG equivalence, and frozen W_text."""

from __future__ import annotations

import torch

from mot_speech.llm.mot_continuous_lm import MoTContinuousConfig, load_pretrained_mot_continuous_lm
from mot_speech.llm.qwen25_continuous_lm import Qwen25ContinuousConfig, load_pretrained_qwen25_continuous_lm


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mot_cfg = MoTContinuousConfig(model_dir="../pretrained_models/Qwen2.5-0.5B-Instruct")
    mot, tok = load_pretrained_mot_continuous_lm(mot_cfg)
    mot.to(device=device, dtype=torch.float32).eval()

    # 1. Exact B=1 two-stage MoT vs single-stack joint Qwen25ContinuousLM (identical init weights)
    q_cfg = Qwen25ContinuousConfig(model_dir="../pretrained_models/Qwen2.5-0.5B-Instruct")
    q_lm, _ = load_pretrained_qwen25_continuous_lm(q_cfg)
    q_lm.to(device=device, dtype=torch.float32).eval()
    with torch.no_grad():
        q_lm.start_speech.copy_(mot.start_speech)
        q_lm.frame_in.load_state_dict(mot.frame_in.state_dict())
        q_lm.speech_norm.load_state_dict(mot.speech_norm.state_dict())
        q_lm.speaker_prefix_mlp.load_state_dict(mot.speaker_prefix_mlp.state_dict())

    texts = [
        torch.tensor(tok.encode("Hello world.", add_special_tokens=False), device=device, dtype=torch.long),
        torch.tensor(tok.encode("This is a much longer sentence to force left-padding in the text batch!", add_special_tokens=False), device=device, dtype=torch.long),
        torch.tensor(tok.encode("Short one.", add_special_tokens=False), device=device, dtype=torch.long),
    ]
    p_lens = torch.tensor([6, 12, 4], dtype=torch.long)
    t_lens = torch.tensor([10, 5, 14], dtype=torch.long)
    torch.manual_seed(0)
    pz = torch.randn(3, int(p_lens.max()), 32, device=device)
    tz = torch.randn(3, int(t_lens.max()), 32, device=device)
    spk = torch.randn(3, 192, device=device)

    with torch.no_grad():
        mot_1 = mot.frame_conditions((texts[1],), (texts[1],), pz[1:2, :p_lens[1]], p_lens[1:2], tz[1:2, :t_lens[1]], t_lens[1:2], speaker_emb=spk[1:2], apply_hist_noise=False)["condition"]
        q_1 = q_lm.frame_conditions((texts[1],), (texts[1],), pz[1:2, :p_lens[1]], p_lens[1:2], tz[1:2, :t_lens[1]], t_lens[1:2], speaker_emb=spk[1:2], apply_hist_noise=False)["condition"]
        diff_joint = (mot_1 - q_1).abs().mean().item(); max_j = (mot_1 - q_1).abs().max().item()
        print(f"[test1] B=1 2-stage MoT vs joint single-stack mean_abs_diff = {diff_joint:.3e}, max={max_j:.3e}")
        assert diff_joint <= 5e-5, f"2-stage vs joint mismatch: {diff_joint}"

        batched = mot.frame_conditions(tuple(texts), tuple(texts), pz, p_lens, tz, t_lens, speaker_emb=spk, apply_hist_noise=False)["condition"]
        singles = torch.cat([
            mot.frame_conditions((texts[i],), (texts[i],), pz[i:i+1, :p_lens[i]], p_lens[i:i+1], tz[i:i+1, :t_lens[i]], t_lens[i:i+1], speaker_emb=spk[i:i+1], apply_hist_noise=False)["condition"]
            for i in range(3)
        ], dim=0)
        mean_diff = (batched - singles).abs().mean().item()
        print(f"[test2] batched left-padded vs B=1 mean_abs_diff = {mean_diff:.3e}")
        assert mean_diff <= 5e-5, f"Batch equivalence failed: {mean_diff}"

    # 3. Inference batch_cfg=True vs batch_cfg=False
    g1 = torch.Generator(device=device).manual_seed(99)
    z1, _, _ = mot.generate_latents(
        texts[1], texts[0], pz[1, :p_lens[1]], speaker_emb=spk[1],
        max_frames=6, min_frames=6, cfg_scale=1.5, nfe=4, batch_cfg=True, generator=g1,
    )
    g2 = torch.Generator(device=device).manual_seed(99)
    z2, _, _ = mot.generate_latents(
        texts[1], texts[0], pz[1, :p_lens[1]], speaker_emb=spk[1],
        max_frames=6, min_frames=6, cfg_scale=1.5, nfe=4, batch_cfg=False, generator=g2,
    )
    diff_cfg = (z1 - z2).abs().mean().item()
    print(f"[test3] batch_cfg=True vs False mean_abs_diff = {diff_cfg:.3e}")
    assert diff_cfg <= 5e-4, f"CFG equivalence failed: {diff_cfg}"

    # 4. Gradient isolation & eval lock check
    mot.train()
    assert not mot.text_decoder.training, "text_decoder must remain in eval()!"
    out = mot(tuple(texts), tuple(texts), pz, p_lens, tz, t_lens, speaker_emb=spk)
    out["loss"].backward()
    txt_grads = [p.grad for p in mot.text_decoder.parameters() if p.grad is not None]
    sp_grads = [p.grad for p in mot.speech_decoder.parameters() if p.grad is not None]
    print(f"[test4] text_decoder grads={len(txt_grads)} (expected 0), speech_decoder grads={len(sp_grads)} (>0)")
    assert len(txt_grads) == 0 and len(sp_grads) > 0
    print("=== ALL MOT EQUIVALENCE TESTS PASSED ===")


if __name__ == "__main__":
    main()
