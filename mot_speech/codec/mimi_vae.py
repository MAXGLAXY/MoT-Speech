"""12.5 Hz Mimi-32d Continuous Gaussian VAE (CALM / Pocket TTS adaptation of pretrained Mimi).

Replaces Mimi's 0.52M 8-layer discrete RVQ quantizer with a compact 32-dim standard-normal
continuous VAE bottleneck regularized toward N(0, I), preserving Mimi's pretrained causal
encoder/decoder and WavLM semantic geometry for 0-LocalTransformer continuous-AR TTS.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import MimiModel


SR = 24000
HOP = 1920  # 24000 / 12.5 Hz


@dataclass
class MimiVAEConfig:
    mimi_dir: str = "../pretrained_models/mimi"
    latent_dim: int = 32
    bottleneck_hidden: int = 256
    mimi_dim: int = 512
    logvar_min: float = -6.0   # std >= 0.05 -> decoder always sees Gaussian perturbation
    logvar_max: float = 2.0
    phoneme_vocab: int = 61
    ctc_upsample: int = 2      # 12.5 Hz -> 25 Hz


class MimiVAE(nn.Module):
    """Causal 12.5 Hz 24 kHz Speech VAE initialized from pretrained Kyutai Mimi."""

    def __init__(self, cfg: MimiVAEConfig, base_mimi: MimiModel | None = None):
        super().__init__()
        self.cfg = cfg
        mimi = (
            base_mimi
            if base_mimi is not None
            else MimiModel.from_pretrained(cfg.mimi_dir, local_files_only=True)
        )
        # Keep pretrained causal encoder & decoder; drop discrete RVQ quantizer
        self.encoder = mimi.encoder
        self.encoder_transformer = mimi.encoder_transformer
        self.downsample = mimi.downsample
        self.upsample = mimi.upsample
        self.decoder_transformer = mimi.decoder_transformer
        self.decoder = mimi.decoder

        d_m, d_h, d_z = cfg.mimi_dim, cfg.bottleneck_hidden, cfg.latent_dim
        self.enc_norm = nn.LayerNorm(d_m)
        self.to_moments = nn.Sequential(
            nn.Linear(d_m, d_h),
            nn.GELU(),
            nn.Linear(d_h, 2 * d_z),
        )
        self.from_latent = nn.Sequential(
            nn.Linear(d_z, d_h),
            nn.GELU(),
            nn.Linear(d_h, d_m),
        )

        # Training-only auxiliary semantic & phonetic heads (zero inference cost)
        self.sem_head = nn.Linear(d_z, d_m)
        self.ctc_head = (
            nn.Linear(d_z, cfg.ctc_upsample * cfg.phoneme_vocab)
            if cfg.phoneme_vocab > 0
            else None
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        for mod in (
            self.encoder,
            self.encoder_transformer,
            self.downsample,
            self.upsample,
            self.decoder_transformer,
            self.decoder,
        ):
            for p in mod.parameters():
                p.requires_grad_(trainable)

    def backbone_parameters(self):
        for mod in (
            self.encoder,
            self.encoder_transformer,
            self.downsample,
            self.upsample,
            self.decoder_transformer,
            self.decoder,
        ):
            yield from mod.parameters()

    def head_parameters(self):
        mods = [self.enc_norm, self.to_moments, self.from_latent, self.sem_head]
        if self.ctc_head is not None:
            mods.append(self.ctc_head)
        for mod in mods:
            yield from mod.parameters()

    def encode_features(self, wav: torch.Tensor) -> torch.Tensor:
        """wav [B, 1, T*1920] -> causal 12.5 Hz Mimi features [B, T, 512]."""
        emb = self.encoder(wav)
        emb = self.encoder_transformer(emb.transpose(1, 2))[0].transpose(1, 2)
        emb = self.downsample(emb)
        return emb.transpose(1, 2).contiguous()

    def encode(
        self,
        wav: torch.Tensor,
        *,
        sample: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode wav [B, 1, T*1920] -> mu, logvar, z [B, T, latent_dim] in exact float32."""
        if next(self.encoder.parameters()).requires_grad:
            h = self.encode_features(wav)
        else:
            with torch.no_grad():
                h = self.encode_features(wav)
        with torch.autocast(device_type=h.device.type, enabled=False):
            moments = self.to_moments(self.enc_norm(h.float()))
            mu, logvar = moments.chunk(2, dim=-1)
            logvar = logvar.clamp(self.cfg.logvar_min, self.cfg.logvar_max)
            if sample:
                std = torch.exp(0.5 * logvar)
                eps = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
                z = mu + std * eps
            else:
                z = mu
        return {"h_enc": h, "mu": mu, "logvar": logvar, "z": z}

    def decode_from_512(self, emb_512: torch.Tensor) -> torch.Tensor:
        """Decode [B, T, 512] through Mimi causal upsample + transformer + conv decoder -> [B, 1, T*1920]."""
        emb = self.upsample(emb_512.transpose(1, 2).contiguous())
        emb = self.decoder_transformer(emb.transpose(1, 2))[0].transpose(1, 2)
        return self.decoder(emb)

    def decode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode continuous z [B, T, latent_dim] -> (wav [B, 1, T*1920], emb_512 [B, T, 512])."""
        emb_512 = self.from_latent(z)
        wav = self.decode_from_512(emb_512)
        return wav, emb_512

    def forward(
        self,
        wav: torch.Tensor,
        *,
        sample: bool = True,
        decode_wav: bool = True,
    ) -> dict[str, torch.Tensor | None]:
        enc = self.encode(wav, sample=sample)
        z = enc["z"]
        emb_512 = self.from_latent(z.to(dtype=self.from_latent[0].weight.dtype))
        wav_hat = self.decode_from_512(emb_512) if decode_wav else None
        with torch.autocast(device_type=z.device.type, enabled=False):
            sem_pred = self.sem_head(z.float())
            ctc_logits = None
            if self.ctc_head is not None:
                b, tl, _ = z.shape
                ctc_logits = self.ctc_head(z.float()).view(b, tl * self.cfg.ctc_upsample, self.cfg.phoneme_vocab)
        return {
            "h_enc": enc["h_enc"],
            "mu": enc["mu"],
            "logvar": enc["logvar"],
            "z": z,
            "emb_512": emb_512,
            "wav_hat": wav_hat,
            "sem_pred": sem_pred,
            "ctc_logits": ctc_logits,
        }

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def load_mimi_vae(path: str, device: str = "cpu", mimi_dir: str | None = None) -> MimiVAE:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("arch") == "mimi_vae_v2":
        from mot_speech.codec.mimi_vae_v2 import load_mimi_vae_v2
        return load_mimi_vae_v2(path, device=device, mimi_dir=mimi_dir)
    cfg_dict = dict(ck["config"])
    if mimi_dir is not None:
        cfg_dict["mimi_dir"] = str(mimi_dir)
    model = MimiVAE(MimiVAEConfig(**cfg_dict))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()
