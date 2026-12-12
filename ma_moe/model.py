"""MA-MoE for paired audio-video, audio-only and video-only classification."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


class ResidualAdapter(nn.Module):
    def __init__(self, dim: int = 512, hidden: int = 256):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.ln(x))


class TokenMoE(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float, router_hidden: int):
        super().__init__()
        # The first three experts handle audio, video and paired inputs, respectively.
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, dim),
            )
            for _ in range(6)
        )
        self.router = nn.Sequential(nn.Linear(dim, router_hidden), nn.GELU(), nn.Linear(router_hidden, 3))

    def forward(self, x: torch.Tensor, mode_expert: int):
        base = self.experts[mode_expert](x)

        general_prob = self.router(x).softmax(dim=-1)
        general_idx = general_prob.argmax(dim=-1)
        assignment = nn.functional.one_hot(general_idx, 3).to(general_prob.dtype)
        importance = general_prob.mean(dim=(0, 1))
        load = assignment.mean(dim=(0, 1))
        balance_loss = 3.0 * (importance * load).sum()
        counts = assignment.sum(dim=(0, 1))
        selected_prob = general_prob.gather(-1, general_idx.unsqueeze(-1)).squeeze(-1)
        flat_x = x.reshape(-1, x.size(-1))
        flat_idx = general_idx.reshape(-1)
        flat_prob = selected_prob.reshape(-1, 1)
        flat_out = torch.zeros_like(flat_x)
        for local_idx, expert_idx in enumerate((3, 4, 5)):
            positions = (flat_idx == local_idx).nonzero(as_tuple=False).squeeze(-1)
            if positions.numel() > 0:
                values = self.experts[expert_idx](flat_x.index_select(0, positions))
                values = values * flat_prob.index_select(0, positions)
                flat_out = flat_out.index_add(0, positions, values)
        general_out = flat_out.view_as(x)

        mode_gate = x.new_zeros(*x.shape[:2], 3)
        mode_gate[..., mode_expert] = 1
        sparse_general = general_prob * assignment
        gate = torch.cat([mode_gate, sparse_general], dim=-1)
        return base + general_out, gate, balance_loss, counts


class FusionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, 8, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.moe = TokenMoE(dim, hidden=632, dropout=0.1, router_hidden=128)

    def forward(self, tokens: torch.Tensor, mode_expert: int, need_attn: bool):
        context, attention = self.attn(tokens, tokens, tokens, need_weights=need_attn)
        fused, gate, balance_loss, counts = self.moe(self.norm(tokens + context), mode_expert)
        return fused, gate, balance_loss, counts, attention


class MATMoE(nn.Module):
    """Final MA-MoE classifier. The pretrained flag controls ImageNet encoder initialization."""

    def __init__(self, num_classes: int, *, pretrained: bool = True):
        super().__init__()
        self.num_classes = num_classes
        dim = 512
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.audio_net = mobilenet_v2(weights=weights)
        rgb_conv = self.audio_net.features[0][0]
        mono_conv = nn.Conv2d(
            1, rgb_conv.out_channels, kernel_size=rgb_conv.kernel_size, stride=rgb_conv.stride,
            padding=rgb_conv.padding, bias=False,
        )
        with torch.no_grad():
            mono_conv.weight.copy_(rgb_conv.weight.mean(1, keepdim=True))
        self.audio_net.features[0][0] = mono_conv
        self.audio_net.classifier = nn.Identity()
        self.visual_net = timm.create_model("fastvit_t8.apple_dist_in1k", pretrained=pretrained, num_classes=0)

        self.proj_a = nn.Linear(1280, dim)
        self.proj_v = nn.Linear(self.visual_net.num_features, dim)
        self.adapter_a = ResidualAdapter(dim)
        self.adapter_v = ResidualAdapter(dim)
        self.pos_a = nn.Parameter(torch.empty(1, 49, dim))
        self.pos_v = nn.Parameter(torch.empty(1, 10, dim))
        nn.init.trunc_normal_(self.pos_a, std=0.02)
        nn.init.trunc_normal_(self.pos_v, std=0.02)
        self.blocks = nn.ModuleList(FusionBlock(dim) for _ in range(2))
        self.head = nn.Linear(dim, num_classes)

    @staticmethod
    def _add_pos(tokens: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if pos.size(1) != tokens.size(1):
            pos = F.interpolate(
                pos.transpose(1, 2), size=tokens.size(1), mode="linear", align_corners=False
            ).transpose(1, 2)
        return tokens + pos.to(dtype=tokens.dtype)

    def _audio_tokens(self, spec: torch.Tensor) -> torch.Tensor:
        if spec.ndim == 3:
            spec = spec.unsqueeze(1)
        if spec.size(1) == 3:
            spec = spec[:, :1]
        spec = F.interpolate(spec, size=(224, 224), mode="bilinear", align_corners=False)
        tokens = self.audio_net.features(spec).flatten(2).transpose(1, 2)
        return self._add_pos(self.adapter_a(self.proj_a(tokens)), self.pos_a)

    def _video_tokens(self, images: torch.Tensor) -> torch.Tensor:
        batch, frames = images.shape[:2]
        tokens = self.visual_net(images.flatten(0, 1)).reshape(batch, frames, -1)
        return self._add_pos(self.adapter_v(self.proj_v(tokens)), self.pos_v)

    def forward(
        self,
        spec_1ch: torch.Tensor | None,
        images: torch.Tensor | None,
        moe_available: str = "av",
        encode_both: bool = False,
        return_aux: bool = False,
        return_vis: bool = False,
        return_attn: bool = False,
    ):
        modes = {"audio": 0, "video": 1, "av": 2}
        if moe_available not in modes:
            raise ValueError(f"Unknown modality: {moe_available}")
        need_audio = encode_both or moe_available != "video"
        need_video = encode_both or moe_available != "audio"
        if need_audio and spec_1ch is None:
            raise ValueError(f"Audio input is required for mode={moe_available}")
        if need_video and images is None:
            raise ValueError(f"Video input is required for mode={moe_available}")
        audio = self._audio_tokens(spec_1ch) if need_audio else None
        video = self._video_tokens(images) if need_video else None

        scores = indices = None
        if moe_available == "av":
            scores = F.cosine_similarity(audio, video.mean(dim=1, keepdim=True), dim=-1)
            indices = scores.topk(4, dim=1).indices
            selected = audio.gather(1, indices.unsqueeze(-1).expand(-1, -1, audio.size(-1)))
            tokens = torch.cat((video, selected), dim=1)
            n_audio = selected.size(1)
        elif moe_available == "video":
            tokens = video
            n_audio = 0
        else:
            tokens = audio
            n_audio = audio.size(1)

        gates, losses, counts, attention = [], [], [], []
        for block in self.blocks:
            tokens, gate, loss, count, attn = block(tokens, modes[moe_available], return_attn)
            if return_aux or return_vis:
                losses.append(loss)
                counts.append(count)
            if return_vis:
                gates.append(gate)
                if return_attn:
                    attention.append(attn)

        pooled = tokens.mean(dim=1)
        logits = self.head(pooled)
        if not return_aux and not return_vis:
            return logits
        result = {
            "logits": logits,
            "pooled": pooled,
            "router_balance_loss": torch.stack(losses).mean(),
            "router_counts": torch.stack(counts),
        }
        if return_vis:
            token_type = tokens.new_zeros(tokens.shape[:2], dtype=torch.long)
            if n_audio:
                token_type[:, -n_audio:] = 1
            result.update(
                corr_scores=scores, topk_idx=indices, a_tok=audio, v_tok=video, fused=tokens,
                attn=torch.stack(attention) if attention else None, gates=torch.stack(gates),
                token_type=token_type, n_video=0 if video is None else video.size(1), n_audio_sel=n_audio,
            )
        return result
