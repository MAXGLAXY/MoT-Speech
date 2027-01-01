"""CAM++ speaker embedding extraction utilities for Continuous MoT-TTS conditioning and evaluation."""

from pathlib import Path

import onnxruntime
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.compliance.kaldi as kaldi


class CampplusExtractor:
    """Extract L2-normalized 192D CAM++ speaker embeddings using campplus.onnx."""

    def __init__(self, onnx_path: str | Path, num_threads: int = 1):
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"CAM++ ONNX model not found: {self.onnx_path}")
        option = onnxruntime.SessionOptions()
        option.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        option.intra_op_num_threads = num_threads
        self.session = onnxruntime.InferenceSession(
            str(self.onnx_path),
            sess_options=option,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def extract_waveform(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Compute L2-normalized [192] float32 embedding from [C, T] or [T] waveform."""
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim == 2 and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.float().cpu()
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(waveform, orig_freq=sample_rate, new_freq=16000)
        if waveform.shape[-1] < 400:
            waveform = F.pad(waveform, (0, 400 - waveform.shape[-1]))
        feat = kaldi.fbank(
            waveform,
            num_mel_bins=80,
            dither=0,
            sample_frequency=16000,
        )
        feat = feat - feat.mean(dim=0, keepdim=True)
        raw = self.session.run(None, {self.input_name: feat.unsqueeze(0).numpy()})[0]
        emb = torch.from_numpy(raw).reshape(-1).float()
        return F.normalize(emb, p=2, dim=-1)

    def extract_file(self, wav_path: str | Path) -> torch.Tensor:
        waveform, sample_rate = torchaudio.load(str(wav_path))
        return self.extract_waveform(waveform, sample_rate)
