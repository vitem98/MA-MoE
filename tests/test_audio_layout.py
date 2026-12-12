"""Regressions for the archived Pigeon WAV and overlapping-window layout."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch

from ma_moe.data import load_waveform


class AudioLayoutTests(unittest.TestCase):
    def test_prefer_original_wav_to_overlapping_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dataset = base / "avmoe_4s"
            (dataset / "wave").mkdir(parents=True)
            clip_id = "camera_01_clip0001"
            row = {"clip_id": clip_id, "source_video": "camera_01.mp4"}
            windows = np.ones((10, 32000), dtype=np.float32)
            np.save(dataset / "wave" / f"{clip_id}.npy", windows)
            wav_dir = base / "audio_4s" / "camera_01"
            wav_dir.mkdir(parents=True)
            samples = np.linspace(-0.5, 0.5, 65536, dtype=np.float32)
            sf.write(wav_dir / f"{clip_id}.wav", samples, 16000, subtype="FLOAT")

            waveform = load_waveform(row, dataset, allow_windowed_npy=False)
            self.assertTrue(torch.equal(waveform, torch.from_numpy(samples)))
            custom_root = base / "renamed_wav_root"
            wav_dir.parent.rename(custom_root)
            waveform = load_waveform(row, dataset, wav_root=str(custom_root))
            self.assertTrue(torch.equal(waveform, torch.from_numpy(samples)))
            with self.assertRaisesRegex(ValueError, "10 windows"):
                load_waveform(row, dataset, allow_windowed_npy=False)
            with self.assertRaises(FileNotFoundError):
                load_waveform(row, dataset, wav_root=str(base / "missing"))

            explicit = load_waveform(row, dataset, allow_windowed_npy=True)
            self.assertEqual(explicit.shape, (160000,))
            with self.assertWarnsRegex(UserWarning, "older config"):
                legacy = load_waveform(row, dataset)
            self.assertTrue(torch.equal(legacy, explicit))
