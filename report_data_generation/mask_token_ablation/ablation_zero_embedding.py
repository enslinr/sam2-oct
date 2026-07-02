#!/usr/bin/env python3
"""
Ablation Study 1 — Zero Mask Token Embeddings.

Intervention point: BEFORE the transformer.

For each class i, zeros out ``mask_tokens.weight.data[i]`` — the learned
embedding that serves as the initial query for class i entering the two-way
transformer.  The zeroed embedding still participates in all transformer
attention layers, so the transformer can potentially recover information
via cross-attention with image features.

What this tests:
    Whether the initial embedding carries unique class identity that the
    transformer cannot reconstruct from the image alone.

Default behaviour (no arguments):
    Run on the MGU promptable checkpoint in *prompted* mode (auto +
    correction prompts). Edit ``DEFAULT_DATASET`` / ``DEFAULT_MODE``
    below — or pass ``--dataset`` / ``--modes`` — to switch.

Outputs go to ``ablation_zero_embedding_<DATASET>_<MODE>/`` with:
    * ``run_description.txt`` — full configuration of the run.
    * ``summary.txt`` — human-readable results table + delta matrix.
    * ``individual_token_ablation.csv`` — baseline + per-token rows.
    * ``all_token_ablation.csv`` — baseline + all-tokens-zeroed row.
    * ``figures/sample_NNN.png`` — Input/GT/Baseline/per-ablation overlays.
"""
from pathlib import Path

import argparse
from contextlib import contextmanager
from typing import List, Optional

from _ablation_runner import add_shared_arguments, run_ablation

# ---------------------------------------------------------------------------
# Easy-switch defaults (edit and re-run, or pass CLI flags)
# ---------------------------------------------------------------------------

DEFAULT_DATASET = "MGU"        # "MGU" or "NR206"
DEFAULT_MODE = "prompted"      # "auto" or "prompted" (comma-separate to run both)

SCRIPT_DIR = Path(__file__).resolve().parent
ABLATION_NAME = "zero_embedding"
INTERVENTION_DESCRIPTION = (
    "Zero model.sam_mask_decoder.mask_tokens.weight.data[i] for each i in "
    "the group, before any forward pass. The zeroed embedding still enters "
    "the transformer and can be reshaped by attention, so this isolates "
    "whether the initial class-identity prior is recoverable from image "
    "features alone."
)


# ---------------------------------------------------------------------------
# Intervention
# ---------------------------------------------------------------------------

@contextmanager
def zero_embedding_intervention(model, token_indices: Optional[List[int]]):
    """Zero the requested mask-token rows for the duration of the with-block."""
    if token_indices is None:
        yield
        return
    decoder = model.sam_mask_decoder
    saved = decoder.mask_tokens.weight.data.clone()
    try:
        for idx in token_indices:
            decoder.mask_tokens.weight.data[idx].zero_()
        yield
    finally:
        decoder.mask_tokens.weight.data.copy_(saved)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ablation: zero mask-token embeddings (before transformer).",
    )
    add_shared_arguments(p, default_dataset=DEFAULT_DATASET, default_mode=DEFAULT_MODE)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_ablation(
        args=args,
        ablation_name=ABLATION_NAME,
        intervention_description=INTERVENTION_DESCRIPTION,
        intervention_factory=zero_embedding_intervention,
        script_dir=SCRIPT_DIR,
    )


if __name__ == "__main__":
    main()
