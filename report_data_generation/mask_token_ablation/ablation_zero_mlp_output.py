#!/usr/bin/env python3
"""
Ablation Study 3 — Zero Hypernetwork MLP Output.

Intervention point: AFTER the hypernetwork MLPs (the decoder's mask logits).

For each class i, a forward hook on the ``SemanticMaskDecoder`` zeros out
``masks[:, i, :, :]`` in the decoder's output — the spatial logit map
produced by hypernetwork MLP i.  This completely removes class i's
contribution to the final argmax prediction; pixels that would have been
assigned to class i are instead assigned to the next-highest-scoring class.

This is the strongest intervention: it bypasses MLP biases entirely by
zeroing the output rather than the input.

What this tests:
    Whether each class channel carries an independent, non-redundant
    prediction.  If class i's logit map is zeroed and ONLY class i's
    IoU degrades while others remain stable, the per-class predictions
    are decoupled — each hypernetwork MLP has specialised for its
    assigned class.

Default behaviour (no arguments):
    Run on the NR206 baseline checkpoint in *auto* mode. Edit
    ``DEFAULT_DATASET`` / ``DEFAULT_MODE`` below — or pass ``--dataset`` /
    ``--modes`` — to switch.

Outputs go to ``ablation_zero_mlp_output_<DATASET>_<MODE>/``.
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
ABLATION_NAME = "zero_mlp_output"
INTERVENTION_DESCRIPTION = (
    "Install a forward hook on model.sam_mask_decoder that zeros "
    "masks[:, i, :, :] for each i in the group, i.e. the per-class spatial "
    "logit map produced by hypernetwork MLP i. This eliminates class i's "
    "contribution to the final argmax entirely."
)


# ---------------------------------------------------------------------------
# Intervention
# ---------------------------------------------------------------------------

class _ZeroMlpOutputHook:
    """Forward hook on ``SemanticMaskDecoder`` that zeros the mask logits
    for one or more classes in the decoder's output tuple
    ``(masks, iou_pred, sam_tokens_out, object_score_logits)``."""

    def __init__(self, class_indices: List[int]) -> None:
        self.class_indices = class_indices
        self.call_count = 0

    def __call__(self, module, input, output):
        masks, iou_pred, sam_tokens_out, object_score_logits = output
        masks = masks.clone()
        for idx in self.class_indices:
            masks[:, idx, :, :] = 0.0
        self.call_count += 1
        return masks, iou_pred, sam_tokens_out, object_score_logits


@contextmanager
def zero_mlp_output_intervention(
    model, token_indices: Optional[List[int]],
):
    if token_indices is None:
        yield
        return
    decoder = model.sam_mask_decoder
    hook = _ZeroMlpOutputHook(class_indices=token_indices)
    handle = decoder.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ablation: zero hypernetwork MLP output (decoder mask logits).",
    )
    add_shared_arguments(p, default_dataset=DEFAULT_DATASET, default_mode=DEFAULT_MODE)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_ablation(
        args=args,
        ablation_name=ABLATION_NAME,
        intervention_description=INTERVENTION_DESCRIPTION,
        intervention_factory=zero_mlp_output_intervention,
        script_dir=SCRIPT_DIR,
    )


if __name__ == "__main__":
    main()
