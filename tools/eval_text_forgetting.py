"""Evaluate text retention / catastrophic forgetting (WikiText-2 PPL, ARC-Easy, HellaSwag, ChatML & logits diff)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_causal_lm(mode: str, base_dir: Path, ckpt_path: Path | None, device: torch.device):
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True, torch_dtype=torch.float32)
    if mode == "full_ft":
        assert ckpt_path is not None
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = ckpt["model"] if "model" in ckpt else ckpt
        dec_sd = {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}
        lm.model.load_state_dict(dec_sd, strict=True)
    elif mode in ("mot", "mot_lora_off"):
        assert ckpt_path is not None
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = ckpt["model"] if "model" in ckpt else ckpt
        from mot_speech.llm.mot_continuous_lm import export_merged_text_state_dict
        txt_sd = export_merged_text_state_dict(sd, ckpt.get("config", {}), merge_lora=(mode == "mot"))
        lm.model.load_state_dict(txt_sd, strict=True)
    lm.to(device).eval()
    return lm, tok


@torch.no_grad()
def eval_wikitext2_ppl(lm, tok, lines: list[str], device: torch.device, max_len: int = 1024, stride: int = 512) -> float:
    orig_max_len = getattr(tok, "model_max_length", 131072)
    try:
        tok.model_max_length = int(1e9)
        input_ids = tok("\n\n".join(lines), return_tensors="pt").input_ids
    finally:
        tok.model_max_length = orig_max_len
    seq_len = input_ids.size(1)
    nll_sum = 0.0
    tok_cnt = 0
    prev_end = 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_len, seq_len)
        trg_len = end - prev_end
        ids = input_ids[:, begin:end].to(device)
        target_ids = ids.clone()
        target_ids[:, :-trg_len] = -100
        out = lm(ids, labels=target_ids)
        nll_sum += out.loss.float().item() * trg_len
        tok_cnt += trg_len
        prev_end = end
        if end == seq_len:
            break
    return math.exp(nll_sum / max(1, tok_cnt))


@torch.no_grad()
def score_choice_nll(lm, tok, prompt: str, choices: list[str], device: torch.device) -> int:
    p_ids = tok.encode(prompt, add_special_tokens=False)
    scores = []
    for ch in choices:
        c_ids = tok.encode(ch, add_special_tokens=False)
        full = torch.tensor([p_ids + c_ids], device=device, dtype=torch.long)
        logits = lm(full).logits[0, :-1].float()
        tgt = full[0, 1:]
        lp = F.log_softmax(logits, dim=-1)
        c_lp = lp[len(p_ids) - 1:, :].gather(1, tgt[len(p_ids) - 1:, None]).squeeze(-1)
        scores.append(c_lp.mean().item())
    return int(max(range(len(scores)), key=lambda i: scores[i]))


@torch.no_grad()
def eval_mc(lm, tok, items: list[dict], kind: str, device: torch.device) -> float:
    correct = 0
    for row in items:
        if kind == "arc":
            q_txt = row["question"]
            prompt = f"Question: {q_txt}\nAnswer:"
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            choices = [" " + t for t in texts]
            pred_idx = score_choice_nll(lm, tok, prompt, choices, device)
            if labels[pred_idx] == row["answerKey"]:
                correct += 1
        elif kind == "hellaswag":
            c_txt = row["ctx"]
            prompt = f"{c_txt} "
            choices = [e for e in row["endings"]]
            pred_idx = score_choice_nll(lm, tok, prompt, choices, device)
            if str(pred_idx) == str(row["label"]):
                correct += 1
    return correct / max(1, len(items))


@torch.no_grad()
def eval_chatml_and_logits(lm, base_lm, tok, device: torch.device) -> dict:
    prompts = [
        "Return ONLY valid JSON with keys \"emotion\" and \"pace\" for this scene: He whispered urgently while hiding behind the door.",
        "Normalize into spoken English words only: The meeting is at $12.50 on Jan. 3, 2025.",
    ]
    max_diff = 0.0
    outputs = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(txt, return_tensors="pt").to(device)
        l1 = lm(**inp).logits.float()
        l0 = base_lm(**inp).logits.float()
        max_diff = max(max_diff, (l1 - l0).abs().max().item())
        gen = lm.generate(**inp, max_new_tokens=48, do_sample=False)
        ans = tok.decode(gen[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
        outputs.append(ans)
    return {"logits_max_abs_diff": max_diff, "sample_outputs": outputs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("orig", "full_ft", "mot", "mot_lora_off"), required=True)
    ap.add_argument("--base-dir", type=Path, default=Path("../pretrained_models/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--bench-json", type=Path, default=Path("../runs/mot-v1/benchmarks/text_benchmarks.json"))
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bench = json.loads(args.bench_json.read_text(encoding="utf-8"))
    lm, tok = load_causal_lm(args.mode, args.base_dir, args.checkpoint, device)
    base_lm = lm if args.mode == "orig" else load_causal_lm("orig", args.base_dir, None, device)[0]

    ppl = eval_wikitext2_ppl(lm, tok, bench["wikitext2_test"], device)
    arc = eval_mc(lm, tok, bench["arc_easy_200"], "arc", device)
    hs = eval_mc(lm, tok, bench["hellaswag_200"], "hellaswag", device)
    chat = eval_chatml_and_logits(lm, base_lm, tok, device)

    if args.mode == "mot_lora_off" and args.checkpoint is not None:
        _ckpt_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if "block_mode" in _ckpt_meta:
            from mot_speech.llm.block_ar_lm import build_block_mot_from_ckpt
            live_mot, _ = build_block_mot_from_ckpt(str(args.checkpoint), str(args.base_dir), device, "fp32")
        else:
            from mot_speech.cli.mot_continuous_tts import load_mot_lm_from_ckpt
            live_mot, _ = load_mot_lm_from_ckpt(args.checkpoint, args.base_dir, str(device), "fp32")
        del _ckpt_meta
        live_diff = 0.0
        with torch.no_grad():
            for pr in [
                "Return ONLY valid JSON with keys \"emotion\" and \"pace\" for this scene: He whispered urgently while hiding behind the door.",
                "Normalize into spoken English words only: The meeting is at $12.50 on Jan. 3, 2025.",
            ]:
                txt = tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True)
                inp = tok(txt, return_tensors="pt").to(device)
                h_live = live_mot.forward_text_only(inp.input_ids, attention_mask=inp.attention_mask, use_text_lora=False).last_hidden_state.float()
                h_base = base_lm.model(inp.input_ids, attention_mask=inp.attention_mask).last_hidden_state.float()
                live_diff = max(live_diff, (h_live - h_base).abs().max().item())
        chat["live_instance_hidden_max_abs_diff"] = live_diff
        del live_mot

    res = {
        "mode": args.mode,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "wikitext2_ppl": round(ppl, 4),
        "arc_easy_200_acc": round(arc, 4),
        "hellaswag_200_acc": round(hs, 4),
        **chat,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
