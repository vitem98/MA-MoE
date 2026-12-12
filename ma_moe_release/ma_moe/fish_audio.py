"""Official U-FFIA fish audio frontend and pretrained MV2 encoder."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
from torchlibrosa.augmentation import SpecAugmentation
from torchlibrosa.stft import LogmelFilterBank, Spectrogram
from .checkpoint import load_checkpoint


def _load_official_mv2_class(source: str):
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"U-FFIA source missing: {source}; see docs/DEPENDENCIES.md")
    spec = importlib.util.spec_from_file_location("_uffia_revised_mobilenet", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load official MV2 source: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Cnn14_mobilev2


class OfficialAudioFrontend(nn.Module):
    """Waveform-to-logmel frontend matching U-FFIA's Audio_Frontend."""

    def __init__(
        self,
        sample_rate: int = 64000,
        window_size: int = 2048,
        hop_size: int = 1024,
        mel_bins: int = 128,
        fmin: float = 1.0,
        fmax: float = 128000.0,
    ):
        super().__init__()
        self.spectrogram_extractor = Spectrogram(
            n_fft=window_size,
            hop_length=hop_size,
            win_length=window_size,
            window="hann",
            center=True,
            pad_mode="reflect",
            freeze_parameters=True,
        )
        self.logmel_extractor = LogmelFilterBank(
            sr=sample_rate,
            n_fft=window_size,
            n_mels=mel_bins,
            fmin=fmin,
            fmax=fmax,
            ref=1.0,
            amin=1e-10,
            top_db=None,
            freeze_parameters=True,
        )
        self.bn0 = nn.BatchNorm2d(mel_bins)
        self.spec_augmenter = SpecAugmentation(
            time_drop_width=64,
            time_stripes_num=2,
            freq_drop_width=8,
            freq_stripes_num=2,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # torchlibrosa's frozen STFT is kept in fp32 for numerical stability.
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            x = self.spectrogram_extractor(waveform.float())
            x = self.logmel_extractor(x)
            x = nn.functional.pad(x, (0, 0, 2, 0))
            x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
            if self.training:
                x = self.spec_augmenter(x)
        return x


class OfficialFishAudioEncoder(nn.Module):
    """Official frontend + fish-domain Cnn14_mobilev2, returning 512-D tokens."""

    output_dim = 512

    def __init__(self, audio_cfg: dict):
        super().__init__()
        self.frontend = OfficialAudioFrontend(
            sample_rate=int(audio_cfg["sample_rate"]),
            window_size=int(audio_cfg["window_size"]),
            hop_size=int(audio_cfg["hop_size"]),
            mel_bins=int(audio_cfg["mel_bins"]),
            fmin=float(audio_cfg["fmin"]),
            fmax=float(audio_cfg["fmax"]),
        )
        self.backbone = _load_official_mv2_class(audio_cfg["source_path"])()
        if audio_cfg.get("pretrained", True):
            self.load_pretrained(Path(audio_cfg["pretrained_path"]))

    def load_pretrained(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"official fish audio checkpoint missing: {path}")
        ckpt = load_checkpoint(path)
        state = ckpt.get("model_state_dict", ckpt)

        frontend_state = self.frontend.state_dict()
        frontend_mapped = {
            key.removeprefix("frontend."): value
            for key, value in state.items()
            if key.startswith("frontend.")
            and key.removeprefix("frontend.") in frontend_state
            and frontend_state[key.removeprefix("frontend.")].shape == value.shape
        }
        backbone_state = self.backbone.state_dict()
        backbone_mapped = {
            key.removeprefix("backbone."): value
            for key, value in state.items()
            if key.startswith("backbone.")
            and key.removeprefix("backbone.") in backbone_state
            and backbone_state[key.removeprefix("backbone.")].shape == value.shape
        }
        if len(backbone_mapped) != len(backbone_state):
            missing = sorted(set(backbone_state) - set(backbone_mapped))
            raise RuntimeError(
                f"incomplete official MV2 checkpoint: matched "
                f"{len(backbone_mapped)}/{len(backbone_state)}, missing={missing[:5]}"
            )
        self.frontend.load_state_dict(frontend_mapped, strict=False)
        self.backbone.load_state_dict(backbone_mapped, strict=True)
        print(
            f"loaded fish audio pretrained={path} "
            f"frontend={len(frontend_mapped)}/{len(frontend_state)} "
            f"backbone={len(backbone_mapped)}/{len(backbone_state)} "
            f"epoch={ckpt.get('epoch')} metric={ckpt.get('ave_precision')}",
            flush=True,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.frontend(waveform))


__all__ = ["OfficialFishAudioEncoder"]
