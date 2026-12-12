"""Modality-Adaptive Mixture-of-Experts for Robust Audio-Visual Recognition with Missing Modalities.

MATMoE implements the manuscript equations by default. The explicit archive
architecture preserves the modules and parameter names of historical checkpoints.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, ResNet18_Weights, mobilenet_v2, resnet18

FASTVIT_T8 = "fastvit_t8.apple_dist_in1k"

# Historical parameter retained for checkpoint loading. The forward path does not use it.
AUDIO_PRIOR = {
    "Grooming": 0.85,
    "Feeding": 0.45,
    "Walking": 0.44,
    "Feeding_young": 0.18,
    "Drinking": 0.05,
    "Spread_wings": 0.08,
    "Incubation": 0.74,
    "Jumping": 0.03,
    "Kiss": 0.20,
    "Grit": 0.05,
    "Sleeping": 0.54,
    "无行为": 0.55,
    "None": 0.29,
    "Weak": 0.31,
    "Medium": 0.30,
    "Strong": 0.83,
}

VIDEO_EXPERTS = (0, 1)
AUDIO_EXPERTS = (2,)
CROSS_EXPERTS = (3, 4)
VIDEO_EXPERTS_4 = (0,)
AUDIO_EXPERTS_4 = (1,)
CROSS_EXPERTS_4 = (2,)


def build_visual_net(video_cfg: dict | None = None) -> tuple[nn.Module, int, str]:
    """Build the configured visual backbone and return its feature size and name."""
    name = str((video_cfg or {}).get("backbone") or "resnet18").lower()
    if name in {"resnet18", "r18"}:
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if (video_cfg or {}).get("pretrained", True) else None)
        net.fc = nn.Identity()
        return net, 512, "resnet18"
    if name in {"fastvit_t8", "fastvit"}:
        import timm

        net = timm.create_model(FASTVIT_T8, pretrained=(video_cfg or {}).get("pretrained", True), num_classes=0)
        return net, int(net.num_features), "fastvit_t8"
    raise ValueError(f"unknown video backbone: {name}")


def visual_spatial_maps(net: nn.Module, x: torch.Tensor, backend: str) -> torch.Tensor:
    """Feature maps before global pool, shape B×C×H×W."""
    if backend == "resnet18":
        x = net.conv1(x)
        x = net.bn1(x)
        x = net.relu(x)
        x = net.maxpool(x)
        x = net.layer1(x)
        x = net.layer2(x)
        x = net.layer3(x)
        x = net.layer4(x)
        return x
    feat = None
    if hasattr(net, "forward_features"):
        feat = net.forward_features(x)
        if feat.dim() == 4:
            return feat
    shape = tuple(feat.shape) if feat is not None else ()
    raise RuntimeError(f"STA needs 4D maps from {backend}, got {shape}")


def _sta_heads(dim: int) -> int:
    for nhead in (8, 6, 4, 2, 1):
        if dim % nhead == 0:
            return nhead
    return 1


class SpatioTemporalAttention(nn.Module):
    """One divided space-time attention layer (TimeSformer-style)."""

    def __init__(self, dim: int, nhead: int = 8, dropout: float = 0.1, max_t: int = 16, max_hw: int = 64):
        super().__init__()
        self.norm_t = nn.LayerNorm(dim)
        self.attn_t = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm_s = nn.LayerNorm(dim)
        self.attn_s = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)
        self.pos_t = nn.Parameter(torch.zeros(1, max_t, 1, dim))
        self.pos_s = nn.Parameter(torch.zeros(1, 1, max_hw, dim))
        # Residual branches start at 0 so pretrained FastViT/ResNet maps are unchanged at step 0.
        self._zero_residual(self.attn_t)
        self._zero_residual(self.attn_s)
        last_linear = self.mlp[3]
        nn.init.zeros_(last_linear.weight)
        if last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)

    @staticmethod
    def _zero_residual(attn: nn.MultiheadAttention) -> None:
        nn.init.zeros_(attn.out_proj.weight)
        if attn.out_proj.bias is not None:
            nn.init.zeros_(attn.out_proj.bias)

    def _pos_t(self, t: int) -> torch.Tensor:
        if t <= self.pos_t.size(1):
            return self.pos_t[:, :t]
        x = F.interpolate(self.pos_t.squeeze(2).transpose(1, 2), size=t, mode="linear", align_corners=False)
        return x.transpose(1, 2).unsqueeze(2)

    def _pos_s(self, hw: int) -> torch.Tensor:
        if hw <= self.pos_s.size(2):
            return self.pos_s[:, :, :hw]
        x = F.interpolate(self.pos_s.transpose(2, 3), size=hw, mode="linear", align_corners=False)
        return x.transpose(2, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        hw = h * w
        tok = x.permute(0, 1, 3, 4, 2).reshape(b, t, hw, c)
        tok = tok + self._pos_t(t) + self._pos_s(hw)

        xt = tok.permute(0, 2, 1, 3).reshape(b * hw, t, c)
        nt = self.norm_t(xt)
        ht, _ = self.attn_t(nt, nt, nt, need_weights=False)
        xt = xt + self.drop(ht)
        tok = xt.reshape(b, hw, t, c).permute(0, 2, 1, 3)

        xs = tok.reshape(b * t, hw, c)
        ns = self.norm_s(xs)
        hs, _ = self.attn_s(ns, ns, ns, need_weights=False)
        xs = xs + self.drop(hs)
        xs = xs + self.mlp(self.norm_mlp(xs))
        return xs.reshape(b, t, h, w, c).permute(0, 1, 4, 2, 3)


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


class ExpertFFN(nn.Module):
    def __init__(self, dim: int = 512, hidden: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PaperExpertFFN(nn.Sequential):
    """Three linear layers per expert (§2.3). Both hidden widths use ffn_hidden.

    The manuscript specifies the depth and token dimension and leaves the
    intermediate widths and nonlinearities open. We use GELU in both hidden layers.
    """

    def __init__(self, dim, hidden, dropout):
        super().__init__(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )


class TransformerBlock(nn.Module):
    """Self-attention + shared FFN. Used by fusion=selfattn."""

    def __init__(self, dim: int = 512, nhead: int = 8, hidden: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = ExpertFFN(dim, hidden, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(h)
        return x + self.drop(self.ffn(self.norm2(x)))


class CrossAttnBlock(nn.Module):
    """Video queries audio."""

    def __init__(self, dim: int = 512, nhead: int = 8, hidden: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = ExpertFFN(dim, hidden, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        h, _ = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv), need_weights=False)
        q = q + self.drop(h)
        return q + self.drop(self.ffn(self.norm2(q)))


MOE_ROUTES = ("soft", "mode_top1_general", "general_only", "shared")
FUSION_TYPES = ("moe", "concat", "selfattn", "crossattn")


class TokenMoE(nn.Module):
    def __init__(self, dim: int = 512, hidden: int = 1024, n_ffn: int = 5, route: str = "mode_top1_general", dropout: float = 0.1, router_hidden: int = 128, architecture: str = "archive"):
        super().__init__()
        if route not in MOE_ROUTES:
            raise ValueError(f"unknown moe route: {route}")
        self.route = route
        self.router_aux = None
        self.type_emb = nn.Embedding(3, 7) if architecture == "archive" else None
        router_dim = dim + 10 if self.type_emb is not None else dim
        expert = ExpertFFN if architecture == "archive" else PaperExpertFFN
        if route == "mode_top1_general":
            # E0 audio, E1 video, E2 AV, E3–E5 general. No identity expert.
            self.experts = nn.ModuleList([expert(dim, hidden, dropout) for _ in range(6)])
            self.n_experts = 6
            self.router = nn.Sequential(
                nn.Linear(router_dim, router_hidden),
                nn.GELU(),
                nn.Linear(router_hidden, 3),
            )
        elif route == "general_only":
            self.experts = nn.ModuleList([expert(dim, hidden, dropout) for _ in range(3)])
            self.n_experts = 3
            self.router = nn.Sequential(
                nn.Linear(router_dim, router_hidden),
                nn.GELU(),
                nn.Linear(router_hidden, 3),
            )
        elif route == "shared":
            self.experts = nn.ModuleList([expert(dim, hidden, dropout)])
            self.n_experts = 1
            self.router = None
        else:
            self.experts = nn.ModuleList([expert(dim, hidden, dropout) for _ in range(n_ffn)])
            self.n_experts = n_ffn + 1
            self.router = nn.Sequential(
                nn.Linear(router_dim, router_hidden),
                nn.GELU(),
                nn.Linear(router_hidden, self.n_experts),
            )

    def _router_extra(self, x, token_type, corr, has_v, has_a):
        b, n, _ = x.shape
        flags = torch.stack(
            [has_v.to(x.dtype).expand(b), has_a.to(x.dtype).expand(b)], dim=-1
        )
        flags = flags.unsqueeze(1).expand(b, n, 2)
        extra = torch.cat([self.type_emb(token_type), corr.unsqueeze(-1), flags], dim=-1)
        return torch.cat([x, extra], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        token_type: torch.Tensor,
        corr: torch.Tensor,
        has_v: torch.Tensor,
        has_a: torch.Tensor,
        expert_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.route == "shared":
            self.router_aux = None
            out = self.experts[0](x)
            gate = x.new_zeros(*x.shape[:2], 1)
            gate[..., 0] = 1
            return out, gate
        feat = x if self.type_emb is None else self._router_extra(x, token_type, corr, has_v, has_a)
        if self.route == "mode_top1_general":
            return self._forward_mode_top1_general(x, feat, has_v, has_a)
        if self.route == "general_only":
            return self._forward_top1_experts(x, feat, n_experts=3)
        self.router_aux = None
        logits = self.router(feat)
        if expert_mask is not None:
            fill = torch.finfo(logits.dtype).min
            logits = logits.masked_fill(expert_mask.view(1, 1, -1), fill)
        gate = logits.softmax(dim=-1)
        stacked = torch.stack([e(x) for e in self.experts] + [x], dim=-1)
        out = (stacked * gate.unsqueeze(2)).sum(dim=-1)
        return out, gate

    def _forward_mode_top1_general(self, x, feat, has_v, has_a):
        """Hard-select Audio/Video/AV by batch mode, plus per-token Top-1 general expert."""
        if bool(has_v.item()) and bool(has_a.item()):
            mode_expert = 2
        elif bool(has_a.item()):
            mode_expert = 0
        else:
            mode_expert = 1
        base = self.experts[mode_expert](x)

        general_prob = self.router(feat).softmax(dim=-1)
        general_idx = general_prob.argmax(dim=-1)
        assignment = nn.functional.one_hot(general_idx, 3).to(general_prob.dtype)
        importance = general_prob.mean(dim=(0, 1))
        load = assignment.mean(dim=(0, 1))
        self.router_aux = {
            "balance_loss": 3.0 * (importance * load).sum(),
            "counts": assignment.sum(dim=(0, 1)),
        }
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
        return base + general_out, gate

    def _forward_top1_experts(self, x, feat, n_experts: int):
        """Sparse Top-1 among n_experts; no hard mode expert."""
        general_prob = self.router(feat).softmax(dim=-1)
        general_idx = general_prob.argmax(dim=-1)
        assignment = nn.functional.one_hot(general_idx, n_experts).to(general_prob.dtype)
        importance = general_prob.mean(dim=(0, 1))
        load = assignment.mean(dim=(0, 1))
        self.router_aux = {
            "balance_loss": float(n_experts) * (importance * load).sum(),
            "counts": assignment.sum(dim=(0, 1)),
        }
        selected_prob = general_prob.gather(-1, general_idx.unsqueeze(-1)).squeeze(-1)
        flat_x = x.reshape(-1, x.size(-1))
        flat_idx = general_idx.reshape(-1)
        flat_prob = selected_prob.reshape(-1, 1)
        flat_out = torch.zeros_like(flat_x)
        for expert_idx in range(n_experts):
            positions = (flat_idx == expert_idx).nonzero(as_tuple=False).squeeze(-1)
            if positions.numel() > 0:
                values = self.experts[expert_idx](flat_x.index_select(0, positions))
                values = values * flat_prob.index_select(0, positions)
                flat_out = flat_out.index_add(0, positions, values)
        return flat_out.view_as(x), general_prob * assignment


class MoEBlock(nn.Module):
    def __init__(
        self, dim: int = 512, nhead: int = 8, hidden: int = 1024, n_ffn: int = 5, route: str = "mode_top1_general",
        dropout: float = 0.1, router_hidden: int = 128
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.moe = TokenMoE(dim, hidden, n_ffn, route=route, dropout=dropout, router_hidden=router_hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, token_type, corr, has_v, has_a, expert_mask=None, need_attn=False):
        h = self.norm1(x)
        h, attn = self.attn(h, h, h, need_weights=need_attn, average_attn_weights=True)
        x = x + self.drop(h)
        h, gate = self.moe(self.norm2(x), token_type, corr, has_v, has_a, expert_mask)
        x = x + self.drop(h)
        if need_attn:
            return x, gate, attn
        return x, gate


class PaperMoEBlock(nn.Module):
    """Equations 4–8: H = LN(X + MHA(X)), then sum the active expert outputs."""

    def __init__(self, dim, nhead, hidden, n_ffn, route, dropout, router_hidden):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.moe = TokenMoE(dim, hidden, n_ffn, route=route, dropout=dropout,
                            router_hidden=router_hidden, architecture="paper")

    def forward(self, x, token_type, corr, has_v, has_a, expert_mask=None, need_attn=False):
        context, attention = self.attn(x, x, x, need_weights=need_attn, average_attn_weights=True)
        hidden = self.norm(x + context)
        output, gate = self.moe(hidden, token_type, corr, has_v, has_a, expert_mask)
        if need_attn:
            return output, gate, attention
        return output, gate


def expert_groups(n_experts: int) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return FFN groups for the alternative soft router, whose last slot is identity."""
    if n_experts == 6:
        return VIDEO_EXPERTS, AUDIO_EXPERTS, CROSS_EXPERTS
    if n_experts == 4:
        return VIDEO_EXPERTS_4, AUDIO_EXPERTS_4, CROSS_EXPERTS_4
    raise ValueError(f"unsupported n_experts={n_experts}, expected 4 or 6")


def expert_mask_for(available: str, n_experts: int, device: torch.device) -> torch.Tensor:
    video, audio, cross = expert_groups(n_experts)
    mask = torch.zeros(n_experts, dtype=torch.bool, device=device)
    if available == "video":
        for i in audio + cross:
            mask[i] = True
    elif available == "audio":
        for i in video + cross:
            mask[i] = True
    return mask


def sample_moe_mode(p_av: float = 0.5, p_video: float = 0.25) -> str:
    r = torch.rand(()).item()
    if r < p_av:
        return "av"
    if r < p_av + p_video:
        return "video"
    return "audio"


class MATMoE(nn.Module):
    """MA-MoE with modality-specific encoders and residual adapters.

    The main AV branch selects audio tokens, then applies self-attention and
    parallel modality and general experts. Section 2.4 pools over the full
    sequence. Historical checkpoints specify their pooling through av_pool.
    """

    def __init__(
        self,
        num_classes: int,
        class_names: list[str] | None = None,
        top_k: int | None = 4,
        n_bot: int = 0,
        n_ffn: int = 5,
        n_layers: int = 2,
        audio_cfg: dict | None = None,
        separate_audio_head: bool = False,
        audio_pool: str = "all",
        av_pool: str | None = None,
        moe_route: str = "mode_top1_general",
        fusion: str = "moe",
        temporal_pos_embed: bool = True,
        video_sta: bool = False,
        video_pos_tokens: int = 10,
        video_cfg: dict | None = None,
        embed_dim: int = 512,
        adapter_hidden: int = 256,
        ffn_hidden: int | None = None,
        num_heads: int = 8,
        dropout: float = 0.1,
        router_hidden: int = 128,
        architecture: str = "paper",
    ):
        super().__init__()
        if architecture not in {"paper", "archive"}:
            raise ValueError(f"Unknown architecture: {architecture}")
        self.architecture = architecture
        # §2.3 gives the expert depth. 632 is a release choice for fitting
        # the reported parameter budget; the archived two-linear FFNs use 1024.
        if ffn_hidden is None:
            ffn_hidden = 632 if architecture == "paper" else 1024
        if av_pool is None:
            av_pool = "all" if architecture == "paper" else "video"
        if architecture == "paper" and (av_pool != "all" or audio_pool != "all"):
            raise ValueError("The paper architecture uses global pooling (av_pool=all, audio_pool=all)")
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.top_k = top_k
        self.n_bot = n_bot
        self.n_ffn = n_ffn
        self.moe_route = moe_route
        if fusion not in FUSION_TYPES:
            raise ValueError(f"unknown fusion: {fusion}")
        self.fusion = fusion
        self.temporal_pos_embed = temporal_pos_embed
        self.video_sta = video_sta
        self.class_names = list(class_names) if class_names else [str(i) for i in range(num_classes)]
        self.audio_cfg = dict(audio_cfg or {})
        self.video_cfg = dict(video_cfg or {"backbone": "fastvit_t8"})
        self.audio_backend = self.audio_cfg.get("backbone", "imagenet_mobilenet_v2")

        if self.audio_backend == "official_mv2":
            from .fish_audio import OfficialFishAudioEncoder

            self.audio_net = OfficialFishAudioEncoder(self.audio_cfg)
            audio_dim = self.audio_net.output_dim
        elif self.audio_backend == "imagenet_mobilenet_v2":
            self.audio_net = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if self.audio_cfg.get("pretrained", True) else None)
            old = self.audio_net.features[0][0]
            self.audio_net.features[0][0] = nn.Conv2d(
                1, old.out_channels, kernel_size=old.kernel_size,
                stride=old.stride, padding=old.padding, bias=False,
            )
            with torch.no_grad():
                self.audio_net.features[0][0].weight.copy_(old.weight.mean(1, keepdim=True))
            self.audio_net.classifier = nn.Identity()
            audio_dim = 1280
        else:
            raise ValueError(f"unknown audio backbone: {self.audio_backend}")
        self.visual_net, visual_dim, self.visual_backend = build_visual_net(self.video_cfg)
        self.sta = (
            SpatioTemporalAttention(visual_dim, nhead=_sta_heads(visual_dim), dropout=dropout)
            if video_sta
            else None
        )

        self.proj_a = nn.Linear(audio_dim, embed_dim)
        self.proj_v = nn.Linear(visual_dim, embed_dim)
        self.adapter_a = ResidualAdapter(embed_dim, adapter_hidden)
        self.adapter_v = ResidualAdapter(embed_dim, adapter_hidden)
        audio_pos_tokens = 4 if self.audio_backend == "official_mv2" else 49
        if temporal_pos_embed:
            self.pos_a = nn.Parameter(torch.empty(1, audio_pos_tokens, embed_dim))
            self.pos_v = nn.Parameter(torch.empty(1, video_pos_tokens, embed_dim))
            nn.init.trunc_normal_(self.pos_a, std=0.02)
            nn.init.trunc_normal_(self.pos_v, std=0.02)
        else:
            self.register_parameter("pos_a", None)
            self.register_parameter("pos_v", None)
        self.bot = nn.Parameter(torch.randn(1, n_bot, embed_dim) * 0.02) if n_bot > 0 else None
        self.separate_audio_head = separate_audio_head
        self.audio_pool = audio_pool
        if av_pool not in {"all", "video"}:
            raise ValueError(f"unknown av_pool: {av_pool}")
        self.av_pool = av_pool
        if fusion == "moe":
            block = PaperMoEBlock if architecture == "paper" else MoEBlock
            self.blocks = nn.ModuleList(
                [block(embed_dim, num_heads, ffn_hidden, n_ffn, route=moe_route, dropout=dropout, router_hidden=router_hidden) for _ in range(n_layers)]
            )
            self.fuse_blocks = None
            self.head = nn.Linear(embed_dim, num_classes)
        elif fusion == "concat":
            self.blocks = nn.ModuleList()
            self.fuse_blocks = None
            self.head = nn.Linear(2 * embed_dim, num_classes)
        elif fusion == "selfattn":
            self.blocks = nn.ModuleList()
            self.fuse_blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads, ffn_hidden, dropout) for _ in range(n_layers)])
            self.head = nn.Linear(embed_dim, num_classes)
        else:
            self.blocks = nn.ModuleList()
            self.fuse_blocks = nn.ModuleList([CrossAttnBlock(embed_dim, num_heads, ffn_hidden, dropout) for _ in range(n_layers)])
            self.head = nn.Linear(embed_dim, num_classes)
        self.head_audio = nn.Linear(embed_dim, num_classes) if separate_audio_head else None

        if architecture == "archive":
            prior = torch.tensor(
                [AUDIO_PRIOR.get(name, 0.3) for name in self.class_names], dtype=torch.float32
            ).clamp(0.05, 0.95)
            self.audibility = nn.Parameter(torch.log(prior))
        else:
            self.register_parameter("audibility", None)

    def _prep_spec(self, spec: torch.Tensor) -> torch.Tensor:
        if spec.dim() == 3:
            spec = spec.unsqueeze(1)
        if spec.size(1) == 3:
            spec = spec[:, :1]
        return F.interpolate(spec, size=(224, 224), mode="bilinear", align_corners=False)

    def _audio_tokens(self, audio_input: torch.Tensor) -> torch.Tensor:
        if self.audio_backend == "official_mv2":
            tok = self.audio_net(audio_input)
        else:
            feat = self.audio_net.features(self._prep_spec(audio_input))
            tok = feat.flatten(2).transpose(1, 2)
        return self._add_pos(self.adapter_a(self.proj_a(tok)), self.pos_a)

    def _video_tokens(self, images: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = images.shape
        flat = images.reshape(b * t, c, h, w)
        if self.sta is not None:
            maps = visual_spatial_maps(self.visual_net, flat, self.visual_backend)
            maps = maps.reshape(b, t, *maps.shape[1:])
            feat = self.sta(maps).mean(dim=(3, 4))
        else:
            feat = self.visual_net(flat).reshape(b, t, -1)
        tok = self.adapter_v(self.proj_v(feat))
        return self._add_pos(tok, self.pos_v)

    @staticmethod
    def _add_pos(tokens: torch.Tensor, pos: torch.Tensor | None) -> torch.Tensor:
        if pos is None:
            return tokens
        if pos.size(1) != tokens.size(1):
            pos = F.interpolate(
                pos.transpose(1, 2), size=tokens.size(1), mode="linear", align_corners=False
            ).transpose(1, 2)
        return tokens + pos.to(dtype=tokens.dtype)

    def audibility_weights(self) -> torch.Tensor:
        if self.audibility is None:
            raise ValueError("Audibility priors are only available for archive checkpoints")
        return self.audibility.softmax(dim=0) * float(self.num_classes)

    def _select_audio(self, video, audio):
        """Use the mean visual prototype to select audio tokens (Eqs. 2 and 3)."""
        if self.architecture == "paper":
            if self.top_k is None:
                return audio, None, None, None
            scores = F.cosine_similarity(audio, video.mean(dim=1, keepdim=True), dim=-1)
        else:
            prototype = F.normalize(video.mean(dim=1), dim=-1)
            scores = F.cosine_similarity(F.normalize(audio, dim=-1), prototype.unsqueeze(1), dim=-1)
        k = audio.size(1) if self.top_k is None else min(self.top_k, audio.size(1))
        indices = scores.topk(k, dim=-1).indices
        selected = audio.gather(1, indices.unsqueeze(-1).expand(-1, -1, audio.size(-1)))
        return selected, scores.gather(1, indices), scores, indices

    def _pack(self, v_tok, a_tok, corr_a=None):
        ref = v_tok if v_tok is not None else a_tok
        b = ref.size(0)
        toks, types, corrs = [], [], []
        if v_tok is not None:
            n_v = v_tok.size(1)
            toks.append(v_tok)
            types.append(v_tok.new_zeros(b, n_v, dtype=torch.long))
            corrs.append(v_tok.new_ones(b, n_v))
        if a_tok is not None:
            n_a = a_tok.size(1)
            toks.append(a_tok)
            types.append(a_tok.new_ones(b, n_a, dtype=torch.long))
            corrs.append(corr_a if corr_a is not None else a_tok.new_ones(b, n_a))
        if self.bot is not None:
            bot = self.bot.expand(b, -1, -1)
            toks.append(bot)
            types.append(bot.new_full((b, self.n_bot), 2, dtype=torch.long))
            corrs.append(bot.new_full((b, self.n_bot), 0.5))
        return torch.cat(toks, dim=1), torch.cat(types, dim=1), torch.cat(corrs, dim=1)

    def _run_moe(self, tokens, token_type, corr, has_v, has_a, available: str, need_attn: bool = False):
        mask = expert_mask_for(available, self.n_ffn + 1, tokens.device) if self.moe_route == "soft" else None
        gates = []
        balance_losses = []
        router_counts = []
        attns = []
        x = tokens
        for blk in self.blocks:
            if need_attn:
                x, gate, attn = blk(x, token_type, corr, has_v, has_a, mask, need_attn=True)
                attns.append(attn)
            else:
                x, gate = blk(x, token_type, corr, has_v, has_a, mask)
            gates.append(gate)
            if blk.moe.router_aux is not None:
                balance_losses.append(blk.moe.router_aux["balance_loss"])
                router_counts.append(blk.moe.router_aux["counts"])
        stacked_gates = torch.stack(gates, dim=0) if gates else None
        aux = {
            "balance_loss": (
                torch.stack(balance_losses).mean() if balance_losses else x.new_zeros(())
            ),
            "router_counts": (
                torch.stack(router_counts) if router_counts else x.new_zeros((0, 3))
            ),
            "attn": torch.stack(attns, dim=0) if attns else None,
            "gates": stacked_gates,
        }
        gate_mean = (
            stacked_gates.mean(dim=0) if stacked_gates is not None else x.new_zeros(())
        )
        return x, gate_mean, aux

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
        if moe_available not in {"av", "audio", "video"}:
            raise ValueError(f"Unknown modality: {moe_available}")
        need_a = encode_both or moe_available in {"av", "audio"}
        need_v = encode_both or moe_available in {"av", "video"}
        if need_a and spec_1ch is None:
            raise ValueError(f"Audio input is required for mode={moe_available}, encode_both={encode_both}")
        if need_v and images is None:
            raise ValueError(f"Video input is required for mode={moe_available}, encode_both={encode_both}")
        a_tok = self._audio_tokens(spec_1ch) if need_a else None
        v_tok = self._video_tokens(images) if need_v else None
        device = v_tok.device if v_tok is not None else a_tok.device
        has_v = torch.tensor(float(moe_available in {"av", "video"}), device=device)
        has_a = torch.tensor(float(moe_available in {"av", "audio"}), device=device)

        n_video_tok = 0 if v_tok is None else v_tok.size(1)
        empty_aux = {
            "balance_loss": (v_tok if v_tok is not None else a_tok).new_zeros(()),
            "router_counts": (v_tok if v_tok is not None else a_tok).new_zeros((0, 3)),
            "attn": None,
            "gates": None,
        }
        scores = idx = corr_a = None
        a_sel = a_tok
        if moe_available == "av" and (self.fusion == "moe" or self.architecture == "paper"):
            a_sel, corr_a, scores, idx = self._select_audio(v_tok, a_tok)
        x = None
        token_type = None
        if self.fusion != "moe":
            logits, pooled = self._forward_fusion(a_sel, v_tok, moe_available)
            moe_aux = empty_aux
            n_audio_tok = 0 if a_sel is None else a_sel.size(1)
        else:
            if moe_available == "av":
                tokens, token_type, corr = self._pack(v_tok, a_sel, corr_a)
                x, _, moe_aux = self._run_moe(
                    tokens, token_type, corr, has_v, has_a, "av", need_attn=return_attn
                )
                n_audio_tok = a_sel.size(1)
            elif moe_available == "video":
                tokens, token_type, corr = self._pack(v_tok, None)
                x, _, moe_aux = self._run_moe(
                    tokens, token_type, corr, has_v, has_a, "video", need_attn=return_attn
                )
                n_audio_tok = 0
            else:
                tokens, token_type, corr = self._pack(None, a_tok)
                x, _, moe_aux = self._run_moe(
                    tokens, token_type, corr, has_v, has_a, "audio", need_attn=return_attn
                )
                n_audio_tok = a_tok.size(1)

            if moe_available == "av" and self.av_pool == "video" and n_video_tok > 0:
                pooled = x[:, :n_video_tok].mean(dim=1)
            elif self.audio_pool == "audio" and moe_available == "audio" and n_audio_tok > 0:
                pooled = x[:, :n_audio_tok].mean(dim=1)
            else:
                pooled = x.mean(dim=1)
            head = self.head_audio if (self.head_audio is not None and moe_available == "audio") else self.head
            logits = head(pooled)
        if not return_aux and not return_vis:
            return logits
        out = {
            "logits": logits,
            "pooled": pooled,
            "router_balance_loss": moe_aux["balance_loss"],
            "router_counts": moe_aux["router_counts"],
        }
        if return_vis:
            out.update(
                {
                    "corr_scores": scores,
                    "topk_idx": idx,
                    "a_tok": a_tok,
                    "v_tok": v_tok,
                    "fused": x,
                    "attn": moe_aux.get("attn"),
                    "gates": moe_aux.get("gates"),
                    "token_type": token_type,
                    "n_video": n_video_tok,
                    "n_audio_sel": n_audio_tok,
                }
            )
        return out

    def _forward_fusion(self, a_tok, v_tok, available: str):
        """Pool or contextualize input tokens with the requested alternative fusion."""
        if self.fusion == "concat":
            dim = self.embed_dim
            if available == "av":
                pooled = torch.cat([v_tok.mean(1), a_tok.mean(1)], dim=-1)
            elif available == "video":
                pooled = torch.cat([v_tok.mean(1), v_tok.new_zeros(v_tok.size(0), dim)], dim=-1)
            else:
                pooled = torch.cat([a_tok.new_zeros(a_tok.size(0), dim), a_tok.mean(1)], dim=-1)
            return self.head(pooled), pooled

        if self.fusion == "selfattn":
            if available == "av":
                x = torch.cat([v_tok, a_tok], dim=1)
            elif available == "video":
                x = v_tok
            else:
                x = a_tok
            for blk in self.fuse_blocks:
                x = blk(x)
            pooled = x.mean(1)
            return self.head(pooled), pooled

        # crossattn: video Q, audio KV
        if available == "av":
            x = v_tok
            for blk in self.fuse_blocks:
                x = blk(x, a_tok)
            pooled = x.mean(1)
            return self.head(pooled), pooled
        tok = v_tok if available == "video" else a_tok
        pooled = tok.mean(1)
        return self.head(pooled), pooled


# Name used in training scripts / checkpoints.
UFFIAUnifiedV2 = MATMoE

__all__ = [
    "MATMoE",
    "UFFIAUnifiedV2",
    "ResidualAdapter",
    "ExpertFFN",
    "TokenMoE",
    "MoEBlock",
    "build_visual_net",
    "expert_groups",
    "expert_mask_for",
    "sample_moe_mode",
    "SpatioTemporalAttention",
    "FUSION_TYPES",
    "MOE_ROUTES",
    "TransformerBlock",
    "CrossAttnBlock",
]
