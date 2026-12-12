"""Offline checks for configuration, routing, and a real train/save/evaluate cycle."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import soundfile as sf
import torch

from ma_moe.config import load_config
from ma_moe.checkpoint import load_checkpoint
from ma_moe.engine import Selection, build_model, evaluate_checkpoint, train

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class ConfigTests(unittest.TestCase):
    def test_all_recipes_and_overrides(self):
        for path in (ROOT / 'configs').rglob('*.yaml'):
            config = load_config(path)
            self.assertIn('model', config)
        config = load_config(ROOT / 'configs/pigeon.yaml', ['model.top_k=8', 'training.lr=2e-4'])
        self.assertEqual(config['model']['top_k'], 8)
        self.assertEqual(config['training']['lr'], 0.0002)

    def test_invalid_parameters_fail(self):
        for value in ['model.top_k=0', 'training.p_av=2', 'training.batch_sze=8',
                      'data.train_split=5', 'training.lr=-1']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_config(ROOT / 'configs/pigeon.yaml', [value])

    def test_numpy_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.pt'
            torch.save({'weight': torch.ones(2), 'score': np.float64(.5)}, path)
            before = list(torch.serialization.get_safe_globals())
            loaded = load_checkpoint(path)
            self.assertEqual(float(loaded['score']), .5)
            self.assertEqual(torch.serialization.get_safe_globals(), before)

    def test_inheritance_cycle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cycle.yaml'
            path.write_text('_base_: cycle.yaml\n')
            with self.assertRaisesRegex(ValueError, 'cycle'):
                load_config(path)

    def test_selection_protocols(self):
        options = load_config(ROOT / 'configs/pigeon_validation.yaml')['training']
        metrics = {mode: {'mAP': value, 'accuracy': value}
                   for mode, value in [('av', .5), ('video', .4), ('audio', .3)]}
        standard = Selection(options)
        self.assertIn('best_av', standard.update(metrics))
        metrics['audio']['mAP'] = .35
        standard.update(metrics)
        self.assertEqual(standard.bad_epochs, 1)
        legacy = Selection({**options, 'early_stopping': 'legacy_multi'})
        legacy.update(metrics)
        metrics['audio']['mAP'] = .4
        legacy.update(metrics)
        self.assertEqual(legacy.bad_epochs, 0)
        metrics['av']['mAP'] += .00005
        self.assertNotIn('best_av', legacy.update(metrics))


class ModelTests(unittest.TestCase):
    def test_modes_routes_and_topk(self):
        config = load_config(ROOT / 'configs/pigeon_validation.yaml',
                             ['audio.pretrained=false', 'video.pretrained=false', 'model.n_layers=1'])
        audio = torch.randn(2, 1, 64, 128)
        video = torch.randn(2, 2, 3, 64, 64)
        for fusion, route in [('moe', 'mode_top1_general'), ('moe', 'general_only'),
                              ('moe', 'shared'), ('concat', 'mode_top1_general'),
                              ('selfattn', 'mode_top1_general'), ('crossattn', 'mode_top1_general')]:
            with self.subTest(fusion=fusion, route=route):
                config['model'].update(fusion=fusion, moe_route=route)
                model = build_model(config, ['a', 'b']).eval()
                with torch.no_grad():
                    for mode in ('av', 'audio', 'video'):
                        output = model(audio, video, moe_available=mode, return_vis=True)
                        self.assertEqual(tuple(output['logits'].shape), (2, 2))
                        self.assertTrue(torch.isfinite(output['logits']).all())
                    if fusion == 'moe':
                        for k in (2, 4, 8, None):
                            model.top_k = k
                            output = model(audio, video, return_vis=True)
                            self.assertEqual(output['n_audio_sel'], 49 if k is None else k)
                del model

    def test_configurable_architecture(self):
        config = load_config(ROOT / 'configs/pigeon_validation.yaml', [
            'audio.pretrained=false', 'video.pretrained=false', 'model.embed_dim=64',
            'model.adapter_hidden=32', 'model.ffn_hidden=128', 'model.num_heads=4',
            'model.router_hidden=16', 'model.dropout=0.2', 'model.n_layers=1'])
        model = build_model(config, ['a', 'b']).eval()
        self.assertEqual(model.proj_a.out_features, 64)
        self.assertEqual(model.blocks[0].attn.num_heads, 4)
        self.assertEqual(model.blocks[0].moe.router[0].out_features, 16)
        with torch.no_grad():
            output = model(torch.randn(2, 1, 64, 128), torch.randn(2, 2, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (2, 2))

    def test_train_save_reload_evaluate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data'
            (data / 'splits').mkdir(parents=True)
            (data / 'audio').mkdir()
            (data / 'categories.txt').write_text('a\nb\n')
            rng = np.random.default_rng(42)
            for split in ('train', 'val', 'test'):
                with (data / 'splits' / f'{split}.csv').open('w', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(['clip_id', 'audio_path', 'a', 'b'])
                    for i in range(2):
                        clip = f'{split}_{i}'
                        frames = data / 'frames' / clip
                        frames.mkdir(parents=True)
                        Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(frames / '0001.jpg')
                        sf.write(data / 'audio' / f'{clip}.wav', rng.normal(0, .03, 8000), 16000)
                        writer.writerow([clip, f'audio/{clip}.wav', int(i == 0), int(i == 1)])
            config = load_config(ROOT / 'configs/pigeon_validation.yaml', [
                'audio.pretrained=false', 'video.pretrained=false', 'device=cpu',
                'training.epochs=1', 'training.batch_size=2', 'training.eval_batch_size=2',
                'training.num_workers=0', 'training.amp=false', 'training.p_av=1',
                'training.p_video=0', 'video.frames=1', 'video.size=64', 'model.n_layers=1'])
            config['data']['root'] = str(data)
            config['output_dir'] = str(root / 'run')
            with redirect_stdout(io.StringIO()):
                train(config)
            result = json.loads((root / 'run/results.json').read_text())
            self.assertEqual(result['status'], 'complete')
            self.assertFalse(result['test_used_for_selection'])
            output = root / 'evaluation.json'
            args = SimpleNamespace(checkpoint=str(root / 'run/best_av.pt'), config=None,
                                   data_root=str(data), source_path=None, split='test',
                                   device='cpu', output=str(output))
            with redirect_stdout(io.StringIO()):
                evaluate_checkpoint(args)
            evaluated = json.loads(output.read_text())
            for mode in ('av', 'audio', 'video'):
                self.assertAlmostEqual(evaluated['metrics'][mode]['mAP'], result['test'][mode]['mAP'])
            with self.assertRaises(FileExistsError):
                train(config)
            # Pigeon has train/test only. Fixed-budget training must run without
            # a validation manifest and must reserve test metrics until the end.
            (data / 'splits/val.csv').unlink()
            config['data']['val_split'] = ''
            config['training']['selection_policy'] = 'final_epoch'
            config['output_dir'] = str(root / 'final')
            with redirect_stdout(io.StringIO()):
                train(config)
            final = json.loads((root / 'final/results.json').read_text())
            self.assertEqual(final['selected_checkpoint'], 'last.pt')
            self.assertFalse(final['test_used_for_selection'])
            self.assertNotIn('validation', final['history'][0])
            self.assertNotIn('test', final['history'][0])
            self.assertFalse((root / 'final/best_av.pt').exists())


if __name__ == '__main__':
    unittest.main()
