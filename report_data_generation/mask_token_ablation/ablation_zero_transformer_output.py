#!/usr/bin/env python3
"""
Ablation Study 2 — Zero Transformer Output (MLP Input).

Intervention point: AFTER the transformer, BEFORE the hypernetwork MLPs.

For each class i, a forward hook on ``decoder.transformer`` zeros out
``hs[:, s+1+i, :]`` — the transformer's output representation for token i.
This is the vector that feeds into ``output_hypernetworks_mlps[i]``.

Because the hypernetwork MLPs have bias terms, zeroing the MLP input does
NOT zero the MLP output: each MLP still emits ``W3·ReLU(W2·ReLU(b1)+b2)+b3``
— a fixed, input-independent vector that still generates a spatial mask via
dot-product with the upscaled image embedding.

What this tests:
    Whether the transformer's output for each token carries unique,
    input-dependent class information beyond what the MLP biases alone
    can provide.

Default behaviour (no arguments):
    Run on the NR206 baseline checkpoint in *auto* mode. Edit
    ``DEFAULT_DATASET`` / ``DEFAULT_MODE`` below — or pass ``--dataset`` /
    ``--modes`` — to switch.

Outputs go to ``ablation_zero_transformer_output_<DATASET>_<MODE>/``.
"""
from pathlib import Path

import argparse
from contextlib import contextmanager
from typing import List, Optional

from _ablation_runner import add_shared_arguments, run_ablation

# ---------------------------------------------------------------------------
# Easy-switch defaults (edit and re-run, or pass CLI flags)
# ---------------------------------------------------------------------------

DEFAULT_DATASET = "NR206"      # "MGU" or "NR206"
DEFAULT_MODE = "auto"          # "auto" or "prompted" (comma-separate to run both)

SCRIPT_DIR = Path(__file__).resolve().parent
ABLATION_NAME = "zero_transformer_output"
INTERVENTION_DESCRIPTION = (
    "Install a forward hook on model.sam_mask_decoder.transformer that "
    "zeros hs[:, s+1+i, :] for each i in the group (s=1 if pred_obj_scores "
    "else 0). This wipes the transformer's per-token output before it "
    "reaches the hypernetwork MLPs but leaves MLP biases intact."
)


# ---------------------------------------------------------------------------
# Intervention
# ---------------------------------------------------------------------------

class _ZeroTransformerOutputHook:
    """Forward hook on ``decoder.transformer`` that zeros
    ``hs[:, s+1+token_idx, :]`` in the output tuple ``(hs, src)``."""

    def __init__(self, token_indices: List[int], s: int = 0) -> None:
        self.token_indices = token_indices
        self.s = s
        self.call_count = 0

    def __call__(self, module, input, output):
        hs, src = output
        hs = hs.clone()
        for idx in self.token_indices:
            pos = self.s + 1 + idx
            hs[:, pos, :] = 0.0
        self.call_count += 1
        return hs, src


@contextmanager
def zero_transformer_output_intervention(
    model, token_indices: Optional[List[int]],
):
    if token_indices is None:
        yield
        return
    decoder = model.sam_mask_decoder
    s = 1 if getattr(decoder, "pred_obj_scores", False) else 0
    hook = _ZeroTransformerOutputHook(token_indices=token_indices, s=s)
    handle = decoder.transformer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ablation: zero transformer output (MLP input).",
    )
    add_shared_arguments(p, default_dataset=DEFAULT_DATASET, default_mode=DEFAULT_MODE)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_ablation(
        args=args,
        ablation_name=ABLATION_NAME,
        intervention_description=INTERVENTION_DESCRIPTION,
        intervention_factory=zero_transformer_output_intervention,
        script_dir=SCRIPT_DIR,
    )


if __name__ == "__main__":
    main()
