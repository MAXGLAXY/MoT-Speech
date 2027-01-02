"""Multi-scale Mel and Multi-resolution STFT acoustic reconstruction losses (24 kHz)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torchaudio

SR = 24000


class MultiScaleMel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        cfgs = [(256, 40), (512, 80), (1024, 128), (2048, 160)]
        self.mels = torch.nn.ModuleList([
            torchaudio.transforms.MelSpectrogram(SR, n_fft=n, hop_length=n // 4, n_mels=m, power=1.0, center=True)
            for n, m in cfgs
        ])

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        for mel in self.mels:
            loss = loss + F.l1_loss(torch.log10(mel(x).clamp_min(1e-5)), torch.log10(mel(y).clamp_min(1e-5)))
        return loss / len(self.mels)


def multi_res_stft(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    loss = 0.0
    for n in (512, 1024, 2048):
        win = torch.hann_window(n, device=x.device)
        X = torch.stft(x, n, n // 4, window=win, return_complex=True).abs()
        Y = torch.stft(y, n, n // 4, window=win, return_complex=True).abs()
        sc = (Y - X).norm() / Y.norm().clamp_min(1e-7)
        mag = F.l1_loss(torch.log(X.clamp_min(1e-5)), torch.log(Y.clamp_min(1e-5)))
        loss = loss + sc + mag
    return loss / 3
