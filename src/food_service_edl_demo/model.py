from __future__ import annotations

import math

import torch
from torch import nn


class EDLMLP(nn.Module):
    def __init__(
        self,
        cat_cards: list[int],
        num_dim: int,
        text_dim: int,
        text_proj_dim: int = 128,
        hidden_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embeds = nn.ModuleList()
        emb_dims = []
        for card in cat_cards:
            emb_dim = min(32, max(4, math.ceil(card ** 0.25 * 2)))
            self.embeds.append(nn.Embedding(card + 1, emb_dim))
            emb_dims.append(emb_dim)

        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, text_proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        input_dim = sum(emb_dims) + num_dim + text_proj_dim
        layers = []
        prev = input_dim
        for hd in hidden_dims:
            layers.extend([nn.Linear(prev, hd), nn.ReLU(), nn.Dropout(dropout)])
            prev = hd
        self.backbone = nn.Sequential(*layers)
        self.out = nn.Linear(prev, 2)
        self.softplus = nn.Softplus()

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor, x_txt: torch.Tensor) -> torch.Tensor:
        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeds)]
        txt = self.text_proj(x_txt)
        fused = torch.cat(emb_list + [x_num, txt], dim=1)
        hidden = self.backbone(fused)
        evidence = self.softplus(self.out(hidden))
        return evidence + 1.0


def edl_loss(alpha: torch.Tensor, target: torch.Tensor, epoch: int, anneal_step: int = 10) -> torch.Tensor:
    num_classes = alpha.shape[1]
    s = torch.sum(alpha, dim=1, keepdim=True)
    p = alpha / s
    err = torch.sum((target - p) ** 2, dim=1)
    var = torch.sum(alpha * (s - alpha) / (s * s * (s + 1)), dim=1)

    alpha_tilde = (alpha - 1) * (1 - target) + 1
    beta = torch.ones((1, num_classes), device=alpha.device)
    sum_alpha = torch.sum(alpha_tilde, dim=1, keepdim=True)
    ln_b = torch.lgamma(sum_alpha) - torch.sum(torch.lgamma(alpha_tilde), dim=1, keepdim=True)
    ln_b_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(torch.sum(beta, dim=1, keepdim=True))
    dg0 = torch.digamma(sum_alpha)
    dg1 = torch.digamma(alpha_tilde)
    kl = torch.sum((alpha_tilde - beta) * (dg1 - dg0), dim=1, keepdim=True) + ln_b + ln_b_uni

    anneal = min(1.0, epoch / anneal_step)
    return (err + var + anneal * kl.squeeze(1)).mean()
