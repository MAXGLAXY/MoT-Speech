"""CosyVoice2 24kHz 80-bin Mel extractor (50 Hz, hop=480) + frozen HiFTGenerator (hift.pt)."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from librosa.filters import mel as librosa_mel_fn

from mot_speech.hifigan.f0_predictor import ConvRNNF0Predictor
from mot_speech.hifigan.generator import HiFTGenerator

_mel_basis_cache: dict[tuple, torch.Tensor] = {}
_hann_cache: dict[tuple, torch.Tensor] = {}


def extract_cosyvoice2_mel(
    y: torch.Tensor,
    n_fft: int = 1920,
    num_mels: int = 80,
    sampling_rate: int = 24000,
    hop_size: int = 480,
    win_size: int = 1920,
    fmin: int = 0,
    fmax: int = 8000,
    center: bool = False,
) -> torch.Tensor:
    """y: [B, T_wav] -> log-mel [B, 80, T_mel] (50 Hz)."""
    key = (str(y.device), y.dtype, fmax)
    if key not in _mel_basis_cache:
        mel = librosa_mel_fn(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax)
        _mel_basis_cache[key] = torch.from_numpy(mel).to(device=y.device, dtype=torch.float32)
        _hann_cache[key] = torch.hann_window(win_size).to(device=y.device, dtype=torch.float32)

    pad = int((n_fft - hop_size) / 2)
    y_f = F.pad(y.float().unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(
        y_f, n_fft, hop_length=hop_size, win_length=win_size,
        window=_hann_cache[key], center=center, pad_mode="reflect",
        normalized=False, onesided=True, return_complex=True,
    )
    spec = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
    mel_spec = torch.matmul(_mel_basis_cache[key], spec)
    return torch.log(torch.clamp(mel_spec, min=1e-5))


def load_cosyvoice2_hift(hift_ckpt: str | Path, device: torch.device | str = "cuda:0") -> HiFTGenerator:
    hift = HiFTGenerator(
        in_channels=80, base_channels=512, nb_harmonics=8, sampling_rate=24000,
        nsf_alpha=0.1, nsf_sigma=0.003, nsf_voiced_threshold=10,
        upsample_rates=[8, 5, 3], upsample_kernel_sizes=[16, 11, 7],
        istft_params={"n_fft": 16, "hop_len": 4},
        resblock_kernel_sizes=[3, 7, 11], resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        source_resblock_kernel_sizes=[7, 7, 11], source_resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        lrelu_slope=0.1, audio_limit=0.99,
        f0_predictor=ConvRNNF0Predictor(num_class=1, in_channels=80, cond_channels=512),
    )
    sd = torch.load(str(hift_ckpt), map_location="cpu", weights_only=True)
    hift.load_state_dict({k.replace("generator.", ""): v for k, v in sd.items()}, strict=True)
    for p in hift.parameters():
        p.requires_grad_(False)
    return hift.to(device).eval()
