"""Exercise the manuscript Mel representation on signals and portable media."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import soundfile as sf
import torch

from ma_moe.data import ClipAVDataset, PaperLogMel


class PaperFrontendTests(unittest.TestCase):
    def setUp(self):
        self.audio = {
            "frontend": "paper_logmel", "backbone": "imagenet_mobilenet_v2",
            "sample_rate": 16000, "mel_bins": 128, "window_size": 512,
            "hop_size": 160, "fmin": 0.0, "fmax": 8000.0, "fbank_length": 1024,
        }

    def test_frequency_resolution_and_tone_order(self):
        frontend = PaperLogMel(self.audio)
        self.assertEqual(frontend.transform.mel_scale.fb.shape, (512 // 2 + 1, 128))
        self.assertTrue(frontend.transform.mel_scale.fb.max(dim=0).values.gt(0).all())
        time = torch.arange(16000) / 16000
        peak_bins = []
        for hz in (440, 1760):
            signal = torch.sin(2 * torch.pi * hz * time)
            features = frontend(signal)
            self.assertEqual(features.shape, (1024, 128))
            self.assertTrue(torch.isfinite(features).all())
            peak_bins.append(features[10:90].mean(dim=0).argmax().item())
        self.assertGreater(peak_bins[1], peak_bins[0])

    def test_prepared_stereo_clip_is_resampled_for_mobilenet(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            (data / "categories.txt").write_text("action\n")
            (data / "splits").mkdir()
            frames = data / "frames" / "clip1"
            frames.mkdir(parents=True)
            Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(frames / "001.jpg")
            t = np.arange(32000) / 32000
            sf.write(data / "clip1.wav", np.column_stack([np.sin(2*np.pi*1000*t), np.zeros_like(t)]), 32000)
            with (data / "splits" / "test.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerows([["clip_id", "audio_path", "action"], ["clip1", "clip1.wav", 1]])
            ds = ClipAVDataset(data, "test", profile={
                "audio": self.audio, "video": {"frames": 10, "size": 224, "sample": "first"},
            })
            sample = ds[0]
            self.assertEqual(sample["audio_input"].shape, (1, 1024, 128))
            self.assertEqual(sample["image"].shape, (10, 3, 224, 224))
            expected_t = torch.arange(16000) / 16000
            reference = PaperLogMel(self.audio)(torch.sin(2 * torch.pi * 1000 * expected_t))
            self.assertEqual(sample["audio_input"][0, 10:90].mean(0).argmax(),
                             reference[10:90].mean(0).argmax())


if __name__ == "__main__":
    unittest.main()
