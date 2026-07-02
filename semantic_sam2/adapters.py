import math
from typing import Iterable, Sequence

import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Wrap a frozen Linear projection with trainable low-rank adapters.

    The wrapped projection keeps a frozen copy of the original weights/bias,
    while two rank-r matrices (B: in->r, A: r->out) provide the trainable
    residual with scale alpha / r.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank must be a positive integer.")

        # Preserve dtype/device by allocating the frozen copy and copying weights.
        self.linear = nn.Linear(
            base_linear.in_features,
            base_linear.out_features,
            bias=base_linear.bias is not None,
        )
        self.linear.weight.data.copy_(base_linear.weight.detach())
        if base_linear.bias is not None:
            assert self.linear.bias is not None
            self.linear.bias.data.copy_(base_linear.bias.detach())
            self.linear.bias.requires_grad = False
        self.linear.weight.requires_grad = False
        self.linear.to(base_linear.weight.device, dtype=base_linear.weight.dtype)

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)

        self.lora_down = nn.Parameter(
            torch.empty(
                r,
                base_linear.in_features,
                device=base_linear.weight.device,
                dtype=base_linear.weight.dtype,
            )
        )
        self.lora_up = nn.Parameter(
            torch.empty(
                base_linear.out_features,
                r,
                device=base_linear.weight.device,
                dtype=base_linear.weight.dtype,
            )
        )

        self.lora_dropout = nn.Dropout(dropout) if dropout and dropout > 0.0 else nn.Identity()

        # Initialization: down uses Kaiming, up starts at zero for residual = 0.
        nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base projection (frozen weights) plus scaled low-rank residual.
        residual = F.linear(self.lora_dropout(x), self.lora_down)
        residual = F.linear(residual, self.lora_up)
        return self.linear(x) + self.scaling * residual


def _should_wrap(name: str, substrings: Sequence[str]) -> bool:
    return any(substr in name for substr in substrings)


def inject_lora(
    module: nn.Module,
    name_substrings: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "fc1",
        "fc2",
        "lin1",
        "lin2",
    ),
    *,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> list[str]:
    """
    Recursively replace matching Linear layers with LoRALinear adapters.

    Args:
        module: Root module to process.
        name_substrings: Linear module names containing any of these substrings
            will be wrapped with LoRA.
        r: Rank of the low-rank adapters.
        alpha: Scaling factor (effective scale = alpha / r).
        dropout: Optional dropout applied before the LoRA down projection.

    Returns:
        List of fully-qualified module names that were replaced.
    """

    replaced: list[str] = []

    for child_name, child in list(module.named_children()):
        prefix = child_name
        full_names: Iterable[str]

        if isinstance(child, LoRALinear):
            continue

        if isinstance(child, nn.Linear) and _should_wrap(child_name, name_substrings):
            wrapped = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
            setattr(module, child_name, wrapped)
            replaced.append(child_name)
            continue

        full_names = inject_lora(
            child,
            name_substrings=name_substrings,
            r=r,
            alpha=alpha,
            dropout=dropout,
        )
        for name in full_names:
            replaced.append(f"{prefix}.{name}")

    return replaced
