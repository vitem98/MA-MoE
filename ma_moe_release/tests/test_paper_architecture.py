"""Direct numerical checks of the manuscript fusion equations."""
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from ma_moe.model import MATMoE, MoEBlock, PaperMoEBlock


class PaperArchitectureTests(unittest.TestCase):
    def test_equations_four_through_nine(self):
        torch.manual_seed(21)
        block = PaperMoEBlock(8, 2, 12, 5, "mode_top1_general", 0.0, 7).eval()
        x = torch.randn(2, 5, 8)
        types = torch.zeros(2, 5, dtype=torch.long)
        corr = torch.rand(2, 5)
        context, _ = block.attn(x, x, x, need_weights=False)
        hidden = block.norm(x + context)
        self.assertEqual(block.moe.router[0].in_features, 8)
        for expert in block.moe.experts:
            self.assertEqual(sum(isinstance(m, nn.Linear) for m in expert.modules()), 3)
        prob = block.moe.router(hidden).softmax(-1)
        index = prob.argmax(-1)
        assigned = F.one_hot(index, 3).float()
        all_general = torch.stack([expert(hidden) for expert in block.moe.experts[3:]], dim=-2)
        general = (all_general * (prob * assigned).unsqueeze(-1)).sum(-2)
        expected_balance = 3 * (prob.mean((0, 1)) * assigned.mean((0, 1))).sum()
        for mode, (has_v, has_a) in enumerate(((0., 1.), (1., 0.), (1., 1.))):
            output, gate = block(x, types, corr, torch.tensor(has_v), torch.tensor(has_a))
            torch.testing.assert_close(output, block.moe.experts[mode](hidden) + general)
            torch.testing.assert_close(gate[..., 3:], prob * assigned)
            torch.testing.assert_close(block.moe.router_aux["balance_loss"], expected_balance)
            torch.testing.assert_close(block.moe.router_aux["counts"], assigned.sum((0, 1)))
        # The learned general routing depends only on the contextualized token.
        output2, gate2 = block(x, types + 2, 1 - corr, torch.tensor(1.), torch.tensor(1.))
        torch.testing.assert_close(output2, output)
        torch.testing.assert_close(gate2, gate)

    def test_topk_global_pool_and_gradient(self):
        torch.manual_seed(2)
        model = MATMoE(3, top_k=2, embed_dim=8, ffn_hidden=12, num_heads=2,
                       n_layers=2, dropout=0, audio_cfg={"pretrained": False},
                       video_cfg={"backbone": "resnet18", "pretrained": False}).eval()
        self.assertEqual(model.architecture, "paper")
        audio = torch.randn(2, 5, 8, requires_grad=True)
        video = torch.randn(2, 3, 8)
        with patch.object(model, "_audio_tokens", side_effect=lambda t: t), \
                patch.object(model, "_video_tokens", side_effect=lambda t: t):
            out = model(audio, video, return_vis=True)
            expected_idx = F.cosine_similarity(audio, video.mean(1, keepdim=True), dim=-1).topk(2).indices
            torch.testing.assert_close(out["topk_idx"], expected_idx)
            self.assertEqual(out["fused"].shape[1], 5)
            torch.testing.assert_close(out["pooled"], out["fused"].mean(1))
            penalties = [layer.moe.router_aux["balance_loss"] for layer in model.blocks]
            torch.testing.assert_close(out["router_balance_loss"], torch.stack(penalties).mean())
            out["logits"].sum().backward()
            selected = torch.zeros_like(audio[:, :, 0], dtype=torch.bool).scatter_(1, expected_idx, True)
            self.assertTrue(torch.all(audio.grad.abs().sum(-1)[selected] > 0))
            self.assertEqual(int(torch.count_nonzero(audio.grad[~selected])), 0)
            model.top_k = None
            all_tokens = model(audio, video, return_vis=True)
            self.assertIsNone(all_tokens["corr_scores"])
            self.assertIsNone(all_tokens["topk_idx"])
            self.assertEqual(all_tokens["n_audio_sel"], 5)

    def test_alternative_fusion_preserves_paper_token_selection(self):
        audio = torch.randn(1, 5, 8)
        video = torch.randn(1, 3, 8)
        for fusion in ("concat", "selfattn", "crossattn"):
            model = MATMoE(3, fusion=fusion, embed_dim=8, ffn_hidden=12, num_heads=2,
                           n_layers=1, dropout=0, audio_cfg={"pretrained": False},
                           video_cfg={"backbone": "resnet18", "pretrained": False}).eval()
            with self.subTest(fusion=fusion), patch.object(model, "_audio_tokens", side_effect=lambda t: t), \
                    patch.object(model, "_video_tokens", side_effect=lambda t: t):
                out = model(audio, video, return_vis=True)
                self.assertEqual(out["n_audio_sel"], 4)
                expected = F.cosine_similarity(audio, video.mean(1, keepdim=True), dim=-1).topk(4).indices
                torch.testing.assert_close(out["topk_idx"], expected)

    def test_archive_layout_is_explicit(self):
        model = MATMoE(3, architecture="archive", embed_dim=8, ffn_hidden=12,
                       num_heads=2, n_layers=1, audio_cfg={"pretrained": False},
                       video_cfg={"backbone": "resnet18", "pretrained": False})
        self.assertIsInstance(model.blocks[0], MoEBlock)
        self.assertEqual(model.blocks[0].moe.router[0].in_features, 18)
        self.assertEqual(model.av_pool, "video")
        self.assertIn("audibility", model.state_dict())


if __name__ == "__main__":
    unittest.main()
