from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class RegimeConfig:
    burst_max_frames: int = 8
    execution_max_frames: int = 20


def duration_to_regime(duration_frames: int, cfg: RegimeConfig = RegimeConfig()) -> str:
    if duration_frames <= 0:
        raise ValueError("duration_frames must be positive")
    if duration_frames <= cfg.burst_max_frames:
        return "burst"
    if duration_frames <= cfg.execution_max_frames:
        return "execution"
    return "context"


class DistractorAwareCrossAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        attention_dim: Optional[int] = None,
        mask_hidden_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.channels = channels
        self.attention_dim = int(attention_dim or channels)

        self.mask_head = nn.Sequential(
            nn.Conv3d(channels, mask_hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(mask_hidden_dim, mask_hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(mask_hidden_dim, 1, kernel_size=1),
        )

        self.q_proj = nn.Linear(channels, self.attention_dim)
        self.k_proj = nn.Linear(channels, self.attention_dim)
        self.v_proj = nn.Linear(channels, self.attention_dim)
        self.out_proj = nn.Linear(self.attention_dim, channels)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(channels)

    def forward(
        self,
        x: torch.Tensor,
        distractor_target: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if x.ndim != 5:
            raise ValueError("x must have shape [B,T,C,H,W]")

        b, t, c, h, w = x.shape
        x_3d = x.permute(0, 2, 1, 3, 4).contiguous()

        distractor_logits = self.mask_head(x_3d)
        distractor_prob = torch.sigmoid(distractor_logits)
        support = (1.0 - distractor_prob).clamp(min=1e-4, max=1.0)

        tokens = x.permute(0, 1, 3, 4, 2).reshape(b, t * h * w, c)
        tokens_norm = self.norm(tokens)

        q = self.q_proj(tokens_norm)
        k = self.k_proj(tokens_norm)
        v = self.v_proj(tokens_norm)

        key_support = support.permute(0, 2, 3, 4, 1).reshape(b, t * h * w, 1)
        additive_bias = torch.log(key_support).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(self.attention_dim)
        attn = F.softmax(attn + additive_bias, dim=-1)
        attn = self.dropout(attn)

        out = self.out_proj(torch.matmul(attn, v)) + tokens
        refined = out.reshape(b, t, h, w, c).permute(0, 1, 4, 2, 3).contiguous()

        aux: Dict[str, torch.Tensor] = {
            "distractor_logits": distractor_logits,
            "distractor_prob": distractor_prob,
            "support": support,
        }

        if distractor_target is not None:
            target = distractor_target.float()
            if target.ndim == 4:
                target = target.unsqueeze(1)
            if target.shape[-3:] != distractor_logits.shape[-3:]:
                target = F.interpolate(
                    target,
                    size=distractor_logits.shape[-3:],
                    mode="trilinear",
                    align_corners=False,
                )
            aux["daca_loss"] = F.binary_cross_entropy_with_logits(distractor_logits, target)

        return refined, aux


class SameTemporalConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.depthwise = nn.Conv3d(
            channels,
            channels,
            kernel_size=(self.kernel_size, 1, 1),
            padding=(0, 0, 0),
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv3d(channels, channels, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = (self.kernel_size - 1) // 2
        right = self.kernel_size - 1 - left
        x = F.pad(x, (0, 0, 0, 0, left, right))
        return self.act(self.pointwise(self.depthwise(x)))


class PerTokenTemporalMoE(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_sizes: Sequence[int] = (2, 16, 32),
        top_k: int = 2,
        router_hidden_dim: int = 64,
        load_balance_weight: float = 0.01,
    ):
        super().__init__()
        if top_k < 1 or top_k > len(kernel_sizes):
            raise ValueError("top_k must be between 1 and number of experts")

        self.channels = channels
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.top_k = int(top_k)
        self.load_balance_weight = float(load_balance_weight)

        self.experts = nn.ModuleList(
            [SameTemporalConv(channels, k) for k in self.kernel_sizes]
        )
        self.router = nn.Sequential(
            nn.Linear(2, router_hidden_dim),
            nn.GELU(),
            nn.Linear(router_hidden_dim, len(self.kernel_sizes)),
        )

    def motion_descriptor(self, x: torch.Tensor) -> torch.Tensor:
        temporal_var = x.var(dim=1, unbiased=False).mean(dim=1)
        temporal_diff = (x[:, 1:] - x[:, :-1]).pow(2).mean(dim=(1, 2))
        return torch.stack([temporal_var, temporal_diff], dim=-1)

    def sparse_routing(self, logits: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(logits, dim=-1)
        if self.top_k == weights.shape[-1]:
            return weights
        top_values, top_indices = torch.topk(weights, self.top_k, dim=-1)
        sparse = torch.zeros_like(weights)
        sparse.scatter_(-1, top_indices, top_values)
        return sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def load_balance_loss(self, dense_probs: torch.Tensor, sparse_weights: torch.Tensor) -> torch.Tensor:
        num_experts = dense_probs.shape[-1]
        importance = dense_probs.mean(dim=(0, 1, 2))
        load = (sparse_weights > 0).float().mean(dim=(0, 1, 2))
        return num_experts * torch.sum(importance * load)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if x.ndim != 5:
            raise ValueError("x must have shape [B,T,C,H,W]")

        descriptor = self.motion_descriptor(x)
        router_logits = self.router(descriptor)
        dense_probs = F.softmax(router_logits, dim=-1)
        sparse_weights = self.sparse_routing(router_logits)

        x_3d = x.permute(0, 2, 1, 3, 4).contiguous()
        expert_outputs = [
            expert(x_3d).permute(0, 2, 1, 3, 4).contiguous()
            for expert in self.experts
        ]

        stacked = torch.stack(expert_outputs, dim=-1)
        weights = sparse_weights[:, None, None, :, :, :]
        fused = torch.sum(stacked * weights, dim=-1)

        aux = {
            "router_logits": router_logits,
            "routing_probs": dense_probs,
            "routing_weights": sparse_weights,
            "load_balance_loss": self.load_balance_weight * self.load_balance_loss(dense_probs, sparse_weights),
        }
        return fused, aux


class BallPositionAwareHead(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_dim: int = 128,
        alpha: float = 0.2,
        sigma: float = 40.0,
    ):
        super().__init__()
        self.channels = channels
        self.alpha = float(alpha)
        self.sigma = float(sigma)
        self.heatmap_head = nn.Sequential(
            nn.Conv3d(channels, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, 1, kernel_size=1),
        )

    @staticmethod
    def soft_argmax_2d(heatmap_logits: torch.Tensor) -> torch.Tensor:
        b, _, t, h, w = heatmap_logits.shape
        prob = F.softmax(heatmap_logits.view(b, t, h * w), dim=-1).view(b, t, h, w)

        ys = torch.linspace(0, h - 1, h, device=heatmap_logits.device, dtype=heatmap_logits.dtype)
        xs = torch.linspace(0, w - 1, w, device=heatmap_logits.device, dtype=heatmap_logits.dtype)
        y_grid, x_grid = torch.meshgrid(ys, xs, indexing="ij")

        x_coord = torch.sum(prob * x_grid[None, None, :, :], dim=(-1, -2))
        y_coord = torch.sum(prob * y_grid[None, None, :, :], dim=(-1, -2))
        return torch.stack([x_coord, y_coord], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        target_xy: Optional[torch.Tensor] = None,
        visibility: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if x.ndim != 5:
            raise ValueError("x must have shape [B,T,C,H,W]")

        y = x.permute(0, 2, 1, 3, 4).contiguous()
        heatmap_logits = self.heatmap_head(y)
        pred_xy = self.soft_argmax_2d(heatmap_logits)

        aux: Dict[str, torch.Tensor] = {
            "ball_heatmap_logits": heatmap_logits,
            "ball_xy": pred_xy,
        }

        if target_xy is not None:
            if visibility is None:
                visibility = torch.ones(target_xy.shape[:-1], device=target_xy.device)
            reg = F.smooth_l1_loss(pred_xy, target_xy.float(), reduction="none").sum(dim=-1)
            aux["bpa_loss"] = (reg * visibility.float()).sum() / visibility.float().sum().clamp_min(1.0)

        return aux

    def modulate_spatial_logits(self, logits: torch.Tensor, ball_xy: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 5:
            raise ValueError("logits must be 5D")

        b, t, c, h, w = logits.shape
        ys = torch.arange(h, device=logits.device, dtype=logits.dtype)
        xs = torch.arange(w, device=logits.device, dtype=logits.dtype)
        y_grid, x_grid = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([x_grid, y_grid], dim=-1)

        dist2 = (grid[None, None, :, :, :] - ball_xy[:, :, None, None, :].to(logits.dtype)).pow(2).sum(dim=-1)
        gate = 1.0 + self.alpha * torch.exp(-dist2 / (2.0 * self.sigma ** 2))
        return logits * gate[:, :, None, :, :]


class BSSTACore(nn.Module):
    def __init__(
        self,
        channels: int,
        daca_attention_dim: Optional[int] = None,
        pt_moe_kernel_sizes=(2, 16, 32),
        pt_moe_top_k: int = 2,
        bpa_alpha: float = 0.2,
        bpa_sigma: float = 40.0,
    ):
        super().__init__()
        self.daca = DistractorAwareCrossAttention(
            channels=channels,
            attention_dim=daca_attention_dim,
        )
        self.pt_moe = PerTokenTemporalMoE(
            channels=channels,
            kernel_sizes=pt_moe_kernel_sizes,
            top_k=pt_moe_top_k,
        )
        self.bpa = BallPositionAwareHead(
            channels=channels,
            alpha=bpa_alpha,
            sigma=bpa_sigma,
        )

    def forward(
        self,
        features: torch.Tensor,
        distractor_target: Optional[torch.Tensor] = None,
        ball_target_xy: Optional[torch.Tensor] = None,
        ball_visibility: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        features, daca_aux = self.daca(features, distractor_target=distractor_target)
        features, moe_aux = self.pt_moe(features)
        bpa_aux = self.bpa(
            features,
            target_xy=ball_target_xy,
            visibility=ball_visibility,
        )

        aux: Dict[str, torch.Tensor] = {}
        aux.update(daca_aux)
        aux.update(moe_aux)
        aux.update(bpa_aux)
        return features, aux

    def modulate_logits(self, logits: torch.Tensor, aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.bpa.modulate_spatial_logits(logits, aux["ball_xy"])


class FeatureLevelBSSTADetector(nn.Module):
    def __init__(self, channels: int = 32, num_classes: int = 15):
        super().__init__()
        self.core = BSSTACore(
            channels=channels,
            daca_attention_dim=channels,
            pt_moe_kernel_sizes=(2, 4, 8),
            pt_moe_top_k=2,
            bpa_sigma=3.0,
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.cls_head = nn.Linear(channels, num_classes)
        self.box_head = nn.Linear(channels, 4)

    def forward(
        self,
        features: torch.Tensor,
        ball_xy: Optional[torch.Tensor] = None,
        ball_visibility: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        features, aux = self.core(
            features,
            ball_target_xy=ball_xy,
            ball_visibility=ball_visibility,
        )
        x = features.permute(0, 2, 1, 3, 4).contiguous()
        pooled = self.pool(x).flatten(1)
        return {
            "logits": self.cls_head(pooled),
            "boxes": torch.sigmoid(self.box_head(pooled)),
            "aux": aux,
        }
