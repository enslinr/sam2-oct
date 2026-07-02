"""
Multi-channel mask encoder for rough mask prompts in Semantic SAM2.

Encodes per-class rough brush masks into a dense embedding that replaces
the default ``no_mask_embed`` when rough mask prompts are provided.
"""

import torch
import torch.nn as nn
from sam2.modeling.sam2_utils import LayerNorm2d


class MultiChannelMaskEncoder(nn.Module):
    """Encode multi-class rough mask prompts into dense embeddings.

    ::

        Input:  (B, num_classes, 256, 256)   — rough brush masks, one channel per class
        Output: (B, embed_dim,   64,  64)    — dense embedding matching image embedding size

    Weights are initialised small so the encoder output is near-zero at the
    start of training, preventing disruption of the pre-trained automatic
    segmentation path.
    """

    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 256,
        intermediate_channels: tuple = (16, 32),
    ):
        super().__init__()
        ch1, ch2 = intermediate_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(num_classes, ch1, kernel_size=3, stride=2, padding=1),
            LayerNorm2d(ch1),
            nn.GELU(),
            nn.Conv2d(ch1, ch2, kernel_size=3, stride=2, padding=1),
            LayerNorm2d(ch2),
            nn.GELU(),
            nn.Conv2d(ch2, embed_dim, kernel_size=1),
        )
        self._init_weights()

    def _init_weights(self):
        """Kaiming init scaled down so early outputs are near zero."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
                m.weight.data *= 0.01
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, num_classes, 256, 256) rough mask prompts in [0, 1].
        Returns:
            (B, embed_dim, 64, 64) dense embedding.
        """
        return self.encoder(x)
