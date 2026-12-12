"""Unimodal inference accepts a physically absent audio or video input."""
from pathlib import Path
import unittest

import torch

from ma_moe.config import load_config
from ma_moe.engine import build_model


ROOT = Path(__file__).resolve().parents[1]


class MissingInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = load_config(ROOT / 'configs/pigeon.yaml',
                             ['model.n_layers=1', 'audio.pretrained=false', 'video.pretrained=false'])
        cls.model = build_model(config, ['a', 'b']).eval()
        cls.audio = torch.zeros(1, 1, 64, 128)
        cls.video = torch.zeros(1, 2, 3, 64, 64)

    @torch.no_grad()
    def test_absent_modality_matches_masked_input(self):
        for mode, audio, video in [
            ('video', None, self.video),
            ('audio', self.audio, None),
        ]:
            with self.subTest(mode=mode):
                expected = self.model(self.audio, self.video, moe_available=mode)
                actual = self.model(audio, video, moe_available=mode)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_required_inputs_raise_explicit_error(self):
        for mode, audio, video, encode_both, error in [
            ('av', None, self.video, False, 'Audio input'),
            ('av', self.audio, None, False, 'Video input'),
            ('video', self.audio, None, False, 'Video input'),
            ('audio', None, self.video, False, 'Audio input'),
            ('video', None, self.video, True, 'Audio input'),
            ('audio', self.audio, None, True, 'Video input'),
        ]:
            with self.subTest(mode=mode, encode_both=encode_both):
                with self.assertRaisesRegex(ValueError, error):
                    self.model(audio, video, moe_available=mode, encode_both=encode_both)
