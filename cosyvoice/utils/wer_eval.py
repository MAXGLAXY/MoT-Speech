"""WER evaluation helpers (Levenshtein S/D/I alignment + offline faster-whisper transcription)."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path


def normalize_wer_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", text.lower().replace("’", "'")))


def compute_sdi(ref_words: list[str], hyp_words: list[str]) -> tuple[int, int, int, int]:
    """Exact Levenshtein word alignment returning (substitutions, deletions, insertions, ref_len)."""
    n, m = len(ref_words), len(hyp_words)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                dele = dp[i - 1][j]
                ins = dp[i][j - 1]
                cand = [
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                    (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                ]
                dp[i][j] = min(cand, key=lambda x: x[0])
    _, s, d, ins = dp[n][m]
    return s, d, ins, n


def transcribe_batch_faster_whisper(wav_paths: list[str], whisper_dir: Path, python_bin: str) -> list[str]:
    fw_device = os.environ.get("FW_DEVICE", "cuda")
    fw_compute = os.environ.get("FW_COMPUTE_TYPE", "float16" if fw_device == "cuda" else "int8")
    env = os.environ.copy()
    if fw_device == "cuda":
        env.setdefault("CUDA_VISIBLE_DEVICES", "1")
        venv_root = Path(python_bin).absolute().parent.parent
        extra_libs = [
            str(venv_root / "lib/python3.10/site-packages/nvidia/cudnn/lib"),
            str(venv_root / "lib/python3.10/site-packages/nvidia/cublas/lib"),
        ]
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join([x for x in extra_libs if Path(x).exists()] + ([existing_ld] if existing_ld else []))
    init_kwargs = (
        f"device={fw_device!r}, compute_type={fw_compute!r}"
        if fw_device == "cuda"
        else f"device={fw_device!r}, compute_type={fw_compute!r}, cpu_threads=8"
    )
    script = (
        "import json, sys; from faster_whisper import WhisperModel; "
        "paths = json.loads(sys.stdin.read()); "
        f"m = WhisperModel({json.dumps(str(whisper_dir))}, {init_kwargs}); "
        "out = []; "
        "[out.append(' '.join(s.text.strip() for s in m.transcribe(p, language='en', beam_size=1, condition_on_previous_text=False)[0])) for p in paths]; "
        "print(json.dumps(out))"
    )
    proc = subprocess.run(
        [python_bin, "-c", script],
        input=json.dumps(wav_paths),
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])
