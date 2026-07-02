"""
Class-aware point prompt encoder for Semantic SAM2.

Vanilla SAM2's prompt encoder embeds a point with only a positive/negative
flag — class assignment is left for the decoder to infer from spatial
context. With per-class mask tokens (as in Semantic SAM2) this is
ill-posed: a single positive point is ambiguous across the per-class
mask tokens, which is why points-only prompting empirically fails to
improve over automatic inference.

This module replaces the generic pos/neg additive bias with a per-(class,
polarity) bias. Each point now carries a class id alongside its
coordinates and pos/neg flag, and looks up a class-specific embedding
that is added on top of the positional encoding.

The module is intentionally narrow: it only owns the class-polarity
embedding lookup. Positional encoding and padding handling are still
performed by the caller using SAM2's existing ``pe_layer`` and
``not_a_point_embed`` so we don't duplicate or fork those weights.
"""

from typing import Tuple

import torch
import torch.nn as nn


class ClassAwarePointEncoder(nn.Module):
    """Per-(class, polarity) additive bias for point prompts.

    Stores ``2 * num_classes`` learned embedding vectors. For a point
    with class id ``c`` and polarity ``p`` (1=positive, 0=negative) the
    bias slot is ``c * 2 + p``. Padding points are handled by the caller.

    Args:
        num_classes: number of segmentation classes.
        embed_dim:   prompt encoder embedding dimensionality (e.g. 256).
    """

    def __init__(self, num_classes: int, embed_dim: int):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.class_polarity_embed = nn.Embedding(2 * num_classes, embed_dim)
        nn.init.zeros_(self.class_polarity_embed.weight)

    @torch.no_grad()
    def warm_start_from_sam2(
        self,
        pos_weight: torch.Tensor,
        neg_weight: torch.Tensor,
        noise_std: float = 0.01,
    ) -> None:
        """Initialise per-class slots from SAM2's generic pos/neg embeddings.

        Each class's negative slot is set to ``neg_weight + small noise``
        and its positive slot to ``pos_weight + small noise``. The new
        encoder therefore starts close to vanilla SAM2's class-agnostic
        behaviour, but with enough per-class jitter that gradients can
        pull the class slots apart during retraining.

        Args:
            pos_weight: ``(1, embed_dim)`` — ``point_embeddings[1].weight``.
            neg_weight: ``(1, embed_dim)`` — ``point_embeddings[0].weight``.
            noise_std:  std-dev of Gaussian noise added per slot to break
                        symmetry across classes.
        """
        device = self.class_polarity_embed.weight.device
        pos = pos_weight.detach().reshape(-1).to(device)
        neg = neg_weight.detach().reshape(-1).to(device)
        for c in range(self.num_classes):
            neg_idx = c * 2 + 0
            pos_idx = c * 2 + 1
            self.class_polarity_embed.weight[neg_idx] = (
                neg + torch.randn_like(neg) * noise_std
            )
            self.class_polarity_embed.weight[pos_idx] = (
                pos + torch.randn_like(pos) * noise_std
            )

    def forward(
        self,
        labels: torch.Tensor,
        class_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Look up per-(class, polarity) bias vectors.

        Args:
            labels:    ``(B, N)`` int — 1=positive, 0=negative, -1=padding.
            class_ids: ``(B, N)`` int — class index per point. Values
                       outside ``[0, num_classes)`` are treated as padding.

        Returns:
            bias:       ``(B, N, embed_dim)`` additive bias per point.
                        Padded entries return a zero vector — the caller
                        is expected to overwrite them with
                        ``not_a_point_embed`` afterwards.
            valid_mask: ``(B, N)`` bool — True for real points, False for
                        padding. Use this to gate which entries should
                        receive the (PE + bias) signal vs. ``not_a_point``.
        """
        valid_mask = (
            (labels != -1)
            & (class_ids >= 0)
            & (class_ids < self.num_classes)
        )
        polarity = (labels == 1).long()
        idx = class_ids.clamp(min=0, max=self.num_classes - 1) * 2 + polarity
        idx = torch.where(valid_mask, idx, torch.zeros_like(idx))
        bias = self.class_polarity_embed(idx)
        bias = torch.where(valid_mask.unsqueeze(-1), bias, torch.zeros_like(bias))
        return bias, valid_mask
