"""Aligned frame/audio clips described by portable split CSV files."""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import torchvision
from PIL import Image
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Normalize, Resize

SR = 16000
TARGET_LEN = 1024


def load_actions(data_dir: str | Path) -> list[str]:
    path = Path(data_dir) / "categories.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _source_of(row: dict) -> str:
    src = row.get("source_video") or ""
    if src.endswith(".mp4"):
        src = src[:-4]
    if src:
        return src
    clip_id = row["clip_id"]
    if "_clip" in clip_id:
        return clip_id.rsplit("_clip", 1)[0]
    return clip_id


def select_frame_paths(paths: list[Path], n_frames: int, sample: str = "first") -> list[Path]:
    if not paths:
        raise FileNotFoundError("no video frames")
    if n_frames <= 0:
        raise ValueError(f"video.frames must be positive, got {n_frames}")
    if len(paths) < n_frames:
        paths = paths + [paths[-1]] * (n_frames - len(paths))
    if sample == "uniform" and len(paths) > n_frames:
        idx = np.linspace(0, len(paths) - 1, n_frames)
        return [paths[int(round(i))] for i in idx]
    return paths[:n_frames]


def load_waveform(
    row: dict,
    data_dir: Path,
    sample_rate: int = SR,
    wav_len: int | None = None,
    *,
    wav_root: str = "",
    allow_windowed_npy: bool | None = None,
) -> torch.Tensor:
    clip_id = row["clip_id"]
    audio_path = row.get("audio_path")
    if audio_path:
        wav_path = Path(audio_path).expanduser()
        if not wav_path.is_absolute():
            wav_path = data_dir / wav_path
        if not wav_path.is_file():
            raise FileNotFoundError(f"Explicit audio_path does not exist: {wav_path}")
    else:
        source = _source_of(row)
        if wav_root:
            search_roots = [Path(wav_root).expanduser()]
        else:
            search_roots = [data_dir / "audio"]
            if row.get("source_video") and "_clip" in clip_id:
                search_roots.append(data_dir.parent / "audio_4s")
        candidates = [base / name for base in search_roots
                      for name in (f"{clip_id}.wav", Path(source) / f"{clip_id}.wav")]
        wav_path = next((path for path in candidates if path.is_file()), None)
        if wav_path is None and wav_root:
            raise FileNotFoundError(f"No WAV for {clip_id} under audio.wav_root={wav_root}")
    if wav_path is not None:
        samples, sr = sf.read(str(wav_path), always_2d=False)
        if getattr(samples, "ndim", 1) > 1:
            samples = samples.mean(axis=1)
        wav = torch.from_numpy(np.asarray(samples, dtype=np.float32))
        if int(sr) != sample_rate:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), int(sr), sample_rate).squeeze(0)
        wav = wav.float()
        if wav_len is not None:
            if wav.numel() < wav_len:
                wav = F.pad(wav, (0, wav_len - wav.numel()))
            wav = wav[:wav_len]
        return wav.contiguous()

    npy = data_dir / "wave" / f"{row['clip_id']}.npy"
    if not npy.is_file():
        raise FileNotFoundError(f"No audio for {clip_id}; set audio_path or audio.wav_root")
    chunks = torch.from_numpy(np.load(npy, allow_pickle=False).astype(np.float32))
    if chunks.ndim == 2 and chunks.shape[0] > 1:
        if allow_windowed_npy is False:
            raise ValueError(
                f"{npy} contains {chunks.shape[0]} windows. Use the original WAV for the "
                "conference recipe or set audio.allow_windowed_npy=true to concatenate the windows."
            )
        if allow_windowed_npy is None:
            # Checkpoints saved before this switch retain their published NPY fallback.
            warnings.warn("Loading a windowed NPY from an older config. Concatenated windows "
                          "can differ from the source waveform.", UserWarning)
    elif chunks.ndim not in (1, 2):
        raise ValueError(f"Expected a 32 kHz waveform or a stack of windows in {npy}")
    if chunks.ndim == 1:
        chunks = chunks.view(1, -1)
    wav32 = chunks.reshape(-1)
    wav = torchaudio.functional.resample(wav32.unsqueeze(0), 32000, sample_rate).squeeze(0)
    if wav_len is not None:
        if wav.numel() < wav_len:
            wav = F.pad(wav, (0, wav_len - wav.numel()))
        wav = wav[:wav_len]
    return wav.contiguous()


def wave_to_fbank(
    wav: torch.Tensor,
    sample_rate: int = SR,
    target_length: int = TARGET_LEN,
    num_mel_bins: int = 128,
) -> torch.Tensor:
    if wav.numel() < sample_rate // 4:
        wav = F.pad(wav, (0, sample_rate // 4 - wav.numel()))
    fbank = torchaudio.compliance.kaldi.fbank(
        wav.unsqueeze(0),
        htk_compat=True,
        sample_frequency=sample_rate,
        use_energy=False,
        window_type="hanning",
        num_mel_bins=num_mel_bins,
        dither=0.0,
        frame_shift=10,
    )
    n = fbank.size(0)
    if n < target_length:
        fbank = F.pad(fbank, (0, 0, 0, target_length - n))
    else:
        fbank = fbank[:target_length]
    fbank = (fbank - fbank.mean()) / (fbank.std() + 1e-6)
    return fbank


class PaperLogMel:
    """Power Mel spectrogram used by the manuscript recipes, returned as time x Mel."""

    def __init__(self, audio: dict):
        self.target_length = int(audio["fbank_length"])
        n_fft = int(audio["window_size"])
        self.transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=int(audio["sample_rate"]),
            n_fft=n_fft,
            win_length=n_fft,
            hop_length=int(audio["hop_size"]),
            n_mels=int(audio["mel_bins"]),
            f_min=float(audio["fmin"]),
            f_max=float(audio["fmax"]),
            power=2.0,
            window_fn=torch.hann_window,
            center=True,
            pad_mode="constant",
            norm="slaney",
            mel_scale="slaney",
        )

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        logmel = self.transform(wav).clamp_min(1e-10).log().transpose(0, 1)
        logmel = logmel[: self.target_length]
        if logmel.size(0) < self.target_length:
            logmel = F.pad(logmel, (0, 0, 0, self.target_length - logmel.size(0)))
        return (logmel - logmel.mean()) / (logmel.std() + 1e-6)


class OfficialLogmel:
    """Match third_party/U-FFIA Audio_Frontend STFT/Mel, without BN/SpecAug."""

    def __init__(self, profile: dict):
        from torchlibrosa.stft import LogmelFilterBank, Spectrogram

        n_fft = int(profile["window_size"])
        self.time_frames = int(profile["time_frames"])
        self.spectrogram = Spectrogram(
            n_fft=n_fft,
            hop_length=int(profile["hop_size"]),
            win_length=n_fft,
            window="hann",
            center=True,
            pad_mode="reflect",
            freeze_parameters=True,
        )
        self.logmel = LogmelFilterBank(
            sr=int(profile["sample_rate"]),
            n_fft=n_fft,
            n_mels=int(profile["mel_bins"]),
            fmin=float(profile["fmin"]),
            fmax=float(profile["fmax"]),
            ref=1.0,
            amin=1e-10,
            top_db=None,
            freeze_parameters=True,
        )

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.spectrogram(wav.unsqueeze(0))
        x = self.logmel(x)
        x = F.pad(x, (0, 0, 2, 0))
        time = x.size(2)
        if time < self.time_frames:
            x = F.pad(x, (0, 0, self.time_frames - time, 0))
        elif time > self.time_frames:
            x = x[:, :, : self.time_frames]
        return x.squeeze(0).squeeze(0)


class ClipAVDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        profile: dict | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.actions = load_actions(self.data_dir)
        with (self.data_dir / "splits" / f"{split}.csv").open(encoding="utf-8", newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if profile is None:
            raise ValueError("An explicit audio/video profile is required")
        self.audio_profile = profile
        self.audio_cfg = dict(self.audio_profile["audio"])
        self.video_cfg = dict(self.audio_profile["video"])
        self.paper_mel = (
            PaperLogMel(self.audio_cfg) if self.audio_cfg.get("frontend") == "paper_logmel" else None
        )
        self.official_mel = (
            OfficialLogmel(self.audio_cfg)
            if self.audio_cfg.get("frontend") == "official_logmel" and self.audio_cfg.get("backbone") != "official_mv2"
            else None
        )
        size = int(self.video_cfg.get("size", 224))
        self.normalize = Compose(
            [
                Resize([size, size], interpolation=Image.BICUBIC),
                Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        clip_id = row["clip_id"]
        frame_dir = self.data_dir / "frames" / clip_id
        frame_paths = sorted(frame_dir.glob("*.jpg"))
        if not frame_paths:
            raise FileNotFoundError(frame_dir)
        frames = select_frame_paths(
            frame_paths,
            int(self.video_cfg["frames"]),
            str(self.video_cfg.get("sample", "first")),
        )
        images = []
        for fp in frames:
            img = torchvision.io.read_image(str(fp)).float() / 255.0
            if img.shape[0] == 1:
                img = img.repeat(3, 1, 1)
            images.append(img)
        image = torch.stack([self.normalize(frame) for frame in images], dim=0)

        audio = self.audio_cfg
        sr = int(audio["sample_rate"])
        wav_options = {"wav_root": audio.get("wav_root", ""),
                       "allow_windowed_npy": audio.get("allow_windowed_npy")}
        if self.paper_mel is not None:
            wav = load_waveform(row, self.data_dir, sample_rate=sr, **wav_options)
            fbank = self.paper_mel(wav)
        elif audio.get("frontend") == "official_logmel":
            wav_len = int(sr * float(audio.get("clip_seconds", 2)))
            wav = load_waveform(row, self.data_dir, sample_rate=sr, wav_len=wav_len, **wav_options)
            if self.official_mel is None:
                fbank = torch.zeros(1, 1)  # waveform is consumed directly by the model
            else:
                fbank = self.official_mel(wav)
                fbank = (fbank - fbank.mean()) / (fbank.std() + 1e-6)
        else:
            wav = load_waveform(row, self.data_dir, sample_rate=sr, **wav_options)
            fbank = wave_to_fbank(
                wav,
                sample_rate=sr,
                target_length=int(audio.get("fbank_length", TARGET_LEN)),
                num_mel_bins=int(audio.get("mel_bins", 128)),
            )
        spec = fbank.transpose(0, 1).unsqueeze(0).repeat(3, 1, 1).contiguous()
        spec_1ch = fbank.unsqueeze(0).contiguous()
        audio_input = (
            wav
            if audio.get("backbone") == "official_mv2"
            else spec_1ch
        )

        label = torch.tensor([int(row[a]) for a in self.actions], dtype=torch.float32)
        return {
            "GT": label,
            "image": image,
            "spec": spec,
            "spec_1ch": spec_1ch,
            "audio_input": audio_input,
            "clip_id": clip_id,
        }
