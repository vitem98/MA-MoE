"""Conference full and ablation runs used different checkpoint selection rules."""
from pathlib import Path
import tempfile

import yaml
import unittest

from ma_moe.config import load_config
from ma_moe.engine import Selection


CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


def scores(av, video, audio):
    return {mode: {'accuracy': value} for mode, value in zip(('av', 'video', 'audio'), (av, video, audio))}


class Table3Tests(unittest.TestCase):
    def test_primary_fish_and_expert_ablation(self):
        full = load_config(CONFIGS / 'archive/avffia.yaml')
        ablation = load_config(CONFIGS / 'archive/ablations/avffia_shared_ffn.yaml')
        self.assertEqual(full['model']['av_pool'], 'all')
        self.assertEqual(ablation['model']['av_pool'], 'video')
        self.assertEqual(ablation['training']['batch_size'], 8)
        self.assertEqual(ablation['training']['accumulation_steps'], 4)
        self.assertEqual(ablation['training']['epochs'], 30)
        for config, early_counter, expected_tags in (
            (full, 0, {'best_audio', 'best_over_uffia'}),
            (ablation, 1, {'best_audio', 'best_joint', 'best_over_uffia'}),
        ):
            with self.subTest(recipe=config['experiment']):
                selection = Selection(config['training'])
                selection.update(scores(.94, .89, .81))
                tags = selection.update(scores(.93, .89, .84))
                self.assertEqual(set(tags), expected_tags)
                self.assertEqual(selection.bad_epochs, early_counter)
                tags = selection.update(scores(.93, .89, .84))
                self.assertEqual('best_over_uffia' in tags, config is ablation)
                self.assertEqual(selection.bad_epochs, early_counter + 1)


    def test_manuscript_profiles_and_one_component_ablations(self):
        for dataset in ("pigeon", "avffia", "kinetics_sound"):
            main = load_config(CONFIGS / f"{dataset}.yaml")
            audio, video, model, training = (main[key] for key in ("audio", "video", "model", "training"))
            self.assertEqual((audio["frontend"], audio["sample_rate"], audio["window_size"], audio["mel_bins"]),
                             ("paper_logmel", 16000, 512, 128))
            self.assertEqual((video["frames"], video["size"], video["backbone"]), (10, 224, "fastvit_t8"))
            self.assertEqual((model["architecture"], model["n_layers"], model["top_k"], model["av_pool"]),
                             ("paper", 2, 4, "all"))
            self.assertEqual((training["batch_size"], training["lr"], training["p_av"], training["p_video"]),
                             (32, .0001, .5, .25))
            self.assertEqual((training["class_weighting"], training["loss"]), ("none", "bce"))
            self.assertFalse(training["allow_test_selection"])
            self.assertEqual(training["selection_policy"], "final_epoch" if dataset == "pigeon" else "best_validation")
            for recipe in (CONFIGS / "ablations").glob(f"{dataset}_*.yaml"):
                variant = load_config(recipe)
                self.assertEqual(main["training"], variant["training"], recipe.name)
                self.assertEqual(main["audio"], variant["audio"], recipe.name)
                self.assertEqual(main["data"], variant["data"], recipe.name)
                changes = {k for k in model if model[k] != variant["model"][k]}
                self.assertLessEqual(len(changes), 1, recipe.name)

    def test_previous_resolved_yaml_uses_archive(self):
        old = load_config(CONFIGS / "archive/pigeon.yaml")
        old["model"].pop("architecture")
        old["training"].pop("selection_policy")
        old["training"].pop("class_weighting")
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text(yaml.safe_dump(old))
            restored = load_config(config)
        self.assertEqual(restored["model"]["architecture"], "archive")
        self.assertEqual(restored["training"]["selection_policy"], "best_validation")
        self.assertEqual(restored["training"]["class_weighting"], "positive_ratio")
        self.assertEqual(restored["training"]["p_av"], .7)
