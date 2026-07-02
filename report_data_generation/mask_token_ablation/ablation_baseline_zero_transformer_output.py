#!/usr/bin/env python3
"""
Ablation — Zero Transformer Output (MLP Input) on Baseline SAM2.

Intervention point: AFTER the transformer, BEFORE the hypernetwork MLPs.

For each mask token i, a forward hook on ``decoder.transformer`` zeros out
``hs[:, s+1+i, :]`` — the transformer's output representation for token i.
This is the vector that feeds into ``output_hypernetworks_mlps[i]``.

Because the hypernetwork MLPs have bias terms, zeroing the MLP input does NOT
zero the MLP output.  The MLP produces ``W3·ReLU(W2·ReLU(b1)+b2)+b3`` — a
fixed, input-independent vector that still generates a spatial mask via
dot-product with the upscaled image embedding.

What this tests:
    Whether the transformer's output representation for each token carries
    unique, input-dependent class information beyond what the MLP biases
    alone can provide.

Baseline SAM2 has 4 mask tokens (shape [4, 256]):
  - Token 0: single-mask output token
  - Tokens 1-3: multimask output tokens (the 3 ambiguity masks)

Each mask token produces one spatial mask.  This script captures all 4 raw
mask outputs (before the multimask selection) and displays them in a grid:
  - Rows: baseline, zero token 0, zero token 1, ..., zero token 3
  - Columns: mask output 0, mask output 1, mask output 2, mask output 3

Since there is no ground truth, the baseline masks are treated as pseudo-GT
and IoU is computed between each ablated mask and the corresponding baseline
mask.

Usage:
    python ablation_baseline_zero_transformer_output.py
    python ablation_baseline_zero_transformer_output.py --token-groups '[[0],[1],[2],[3],[0,1,2,3]]'
"""
from pathlib import Path
import argparse
import json
import logging
from typing import List

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from PIL import Image

from setup_imports import root_dir
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

SCRIPT_DIR = Path(__file__).resolve().parent
IMAGES_DIR = root_dir / "notebooks" / "images"


# ---------------------------------------------------------------------------
# Hook to capture all 4 raw masks from predict_masks
# ---------------------------------------------------------------------------

class _CaptureAllMasks:
    """Wraps ``decoder.predict_masks`` to capture the full [B,4,H,W] masks
    and [B,4] iou_pred before ``forward()`` slices them."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.all_masks = None   # [B, 4, H, W]  (low-res logits)
        self.all_iou = None     # [B, 4]
        self._orig_fn = decoder.predict_masks

        def hooked(*args, **kwargs):
            out = self._orig_fn(*args, **kwargs)
            masks, iou_pred, mask_tokens_out, obj_score = out
            self.all_masks = masks.detach()
            self.all_iou = iou_pred.detach()
            return out

        decoder.predict_masks = hooked

    def restore(self):
        self.decoder.predict_masks = self._orig_fn


# ---------------------------------------------------------------------------
# Forward hook: zero a single token in the transformer output
# ---------------------------------------------------------------------------

class _ZeroTransformerOutputHook:
    """Forward hook on ``decoder.transformer`` that zeros
    ``hs[:, s+1+token_idx, :]`` in the output tuple ``(hs, src)``.

    Parameters
    ----------
    token_indices : list of int
        Which mask tokens to zero (0-indexed among the K mask tokens).
    s : int
        Offset for special tokens before mask tokens in hs.
        0 when ``pred_obj_scores=False``, 1 when True.
    """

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


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def show_mask(mask, ax, color=None, borders=True):
    if color is None:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask_u8 = mask.astype(np.uint8)
    mask_image = mask_u8.reshape(h, w, 1) * np.array(color).reshape(1, 1, -1)
    if borders:
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = [cv2.approxPolyDP(c, epsilon=0.01, closed=True) for c in contours]
        mask_image = cv2.drawContours(mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2)
    ax.imshow(mask_image)


def show_points(coords, labels, ax, marker_size=200):
    pos = coords[labels == 1]
    neg = coords[labels == 0]
    ax.scatter(pos[:, 0], pos[:, 1], color="green", marker="*",
               s=marker_size, edgecolor="white", linewidth=1.25)
    ax.scatter(neg[:, 0], neg[:, 1], color="red", marker="*",
               s=marker_size, edgecolor="white", linewidth=1.25)


def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor="green",
                                facecolor=(0, 0, 0, 0), lw=2))


def _draw_prompts(ax, prompt_kwargs):
    pc = prompt_kwargs.get("point_coords")
    pl = prompt_kwargs.get("point_labels")
    if pc is not None and pl is not None:
        show_points(pc, pl, ax)
    box = prompt_kwargs.get("box")
    if box is not None:
        show_box(box, ax)


# ---------------------------------------------------------------------------
# Metrics (baseline masks as pseudo-GT)
# ---------------------------------------------------------------------------

def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """IoU between two binary masks."""
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection / union)


def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice coefficient between two binary masks."""
    intersection = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()
    if total == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(2 * intersection / total)


# ---------------------------------------------------------------------------
# Prompt definitions — mirrors the notebook examples
# ---------------------------------------------------------------------------

def get_prompts():
    truck = IMAGES_DIR / "truck.jpg"

    prompts = [
        (truck, "truck_no_prompt", dict(
            point_coords=None,
            point_labels=None,
            multimask_output=True,
        )),
        (truck, "truck_single_point", dict(
            point_coords=np.array([[500, 375]]),
            point_labels=np.array([1]),
            multimask_output=True,
        )),
        (truck, "truck_two_points", dict(
            point_coords=np.array([[500, 375], [1125, 625]]),
            point_labels=np.array([1, 1]),
            multimask_output=False,
        )),
        (truck, "truck_fg_bg_point", dict(
            point_coords=np.array([[500, 375], [1125, 625]]),
            point_labels=np.array([1, 0]),
            multimask_output=False,
        )),
        (truck, "truck_box_wheel", dict(
            point_coords=None,
            point_labels=None,
            box=np.array([425, 600, 700, 875]),
            multimask_output=False,
        )),
        (truck, "truck_box_bg_tire", dict(
            point_coords=np.array([[575, 750]]),
            point_labels=np.array([0]),
            box=np.array([425, 600, 700, 875]),
            multimask_output=False,
        )),
    ]
    return prompts


# ---------------------------------------------------------------------------
# Core: run one prompt, capture all 4 raw masks
# ---------------------------------------------------------------------------

def run_and_capture(predictor, capture_hook, image, prompt_kwargs):
    """Run predict, return all 4 binary masks at original resolution + iou scores.

    Returns
    -------
    all_masks_bin : np.ndarray, shape [4, H, W], dtype bool
        Thresholded (> 0) binary masks at original image resolution.
    all_iou : np.ndarray, shape [4]
        Model's IoU predictions for each of the 4 tokens.
    """
    predictor.set_image(image)
    # Run prediction (the hook captures raw masks internally)
    predictor.predict(**prompt_kwargs)

    # capture_hook.all_masks: [1, 4, Hlow, Wlow] low-res logits
    raw = capture_hook.all_masks  # [1, 4, H_low, W_low]
    iou = capture_hook.all_iou[0].cpu().numpy()  # [4]

    # Upscale to original image size
    orig_h, orig_w = image.shape[:2]
    upscaled = torch.nn.functional.interpolate(
        raw.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False,
    )  # [1, 4, H, W]

    masks_bin = (upscaled[0] > 0.0).cpu().numpy()  # [4, H, W]
    return masks_bin, iou


# ---------------------------------------------------------------------------
# Ablation runner
# ---------------------------------------------------------------------------

def run_ablation_for_prompt(predictor, capture_hook, image, prompt_kwargs, token_groups):
    """Returns list of (label, masks_4xHxW, iou_4) for baseline + each group."""
    decoder = predictor.model.sam_mask_decoder
    num_tokens = decoder.mask_tokens.weight.shape[0]
    s = 1 if getattr(decoder, "pred_obj_scores", False) else 0

    results = []

    # Baseline (no hook)
    masks, iou = run_and_capture(predictor, capture_hook, image, prompt_kwargs)
    results.append(("baseline", masks, iou))

    for group in token_groups:
        group_key = tuple(sorted(group))
        label = "zero hs[" + ",".join(str(t) for t in group_key) + "]"

        for idx in group:
            assert 0 <= idx < num_tokens, f"Token index {idx} out of range [0, {num_tokens})"

        # Register forward hook to zero transformer output for these tokens
        hook = _ZeroTransformerOutputHook(token_indices=group, s=s)
        hook_handle = decoder.transformer.register_forward_hook(hook)

        try:
            masks, iou = run_and_capture(predictor, capture_hook, image, prompt_kwargs)
        finally:
            hook_handle.remove()

        results.append((label, masks, iou))
        logging.debug("Hook fired %d times for tokens %s", hook.call_count, group)

    return results


# ---------------------------------------------------------------------------
# Grid plot
# ---------------------------------------------------------------------------

def plot_grid(image, prompt_kwargs, results, num_tokens, title, save_path):
    """Grid: rows = ablation variant, cols = mask token outputs.

    Each cell shows the mask overlaid on the image, with IoU vs baseline.
    """
    baseline_masks = results[0][1]  # [4, H, W] — pseudo-GT
    n_rows = len(results)
    n_cols = num_tokens

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.5 * n_cols, 4 * n_rows),
                             squeeze=False)

    for row, (label, masks, iou_pred) in enumerate(results):
        for col in range(n_cols):
            ax = axes[row, col]
            ax.imshow(image)
            show_mask(masks[col], ax)
            _draw_prompts(ax, prompt_kwargs)

            # Compute IoU vs baseline
            if row == 0:
                metric_str = f"score={iou_pred[col]:.3f}"
            else:
                iou_val = compute_iou(masks[col], baseline_masks[col])
                dice_val = compute_dice(masks[col], baseline_masks[col])
                metric_str = f"IoU={iou_val:.3f}  Dice={dice_val:.3f}"

            ax.set_title(f"{label}\nmask {col} | {metric_str}", fontsize=8)
            ax.axis("off")

    # Column headers
    for col in range(n_cols):
        axes[0, col].set_title(
            f"baseline\nmask {col} (token {col}) | score={results[0][2][col]:.3f}",
            fontsize=8,
        )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved %s", save_path)


# ---------------------------------------------------------------------------
# Summary table (printed to console)
# ---------------------------------------------------------------------------

def print_summary(results, num_tokens):
    baseline_masks = results[0][1]
    hdr = f"  {'Variant':<22}"
    for t in range(num_tokens):
        hdr += f" {'M'+str(t)+' IoU':<10}"
    hdr += f" {'Mean IoU':<10}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for label, masks, iou_pred in results:
        line = f"  {label:<22}"
        ious = []
        for t in range(num_tokens):
            if label == "baseline":
                v = iou_pred[t]
                line += f" {v:<10.4f}"
            else:
                v = compute_iou(masks[t], baseline_masks[t])
                ious.append(v)
                line += f" {v:<10.4f}"
        if ious:
            line += f" {np.mean(ious):<10.4f}"
        else:
            line += f" {'(score)':<10}"
        print(line)


# ---------------------------------------------------------------------------
# CLI & main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Ablation: zero transformer output (MLP input) on baseline SAM2.")
    p.add_argument("--checkpoint", type=str,
                   default="checkpoints/sam2.1_hiera_large.pt",
                   help="Path to baseline SAM2 checkpoint (relative to project root).")
    p.add_argument("--config-file", type=str,
                   default="configs/sam2.1/sam2.1_hiera_l.yaml")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--token-groups", type=str, default=None,
                   help='JSON list of lists, e.g. \'[[0],[1],[2],[3],[0,1,2,3]]\'. '
                        'Default: each of the 4 tokens individually.')
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    # Parse token groups
    if args.token_groups is not None:
        if isinstance(args.token_groups, str):
            token_groups: List[List[int]] = json.loads(args.token_groups)
        else:
            token_groups: List[List[int]] = args.token_groups
    else:
        token_groups = [[0], [1], [2], [3], [0, 1, 2, 3]]

    logging.info("Token groups to zero: %s", token_groups)

    # Resolve checkpoint path
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = root_dir / ckpt
    logging.info("Checkpoint: %s", ckpt)

    # Device setup
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            logging.warning("CUDA unavailable; falling back to CPU.")
            device = torch.device("cpu")

    # Build model
    sam2_model = build_sam2(args.config_file, str(ckpt), device=device)
    predictor = SAM2ImagePredictor(sam2_model)

    decoder = sam2_model.sam_mask_decoder
    num_tokens = decoder.mask_tokens.weight.shape[0]
    token_dim = decoder.mask_tokens.weight.shape[1]
    s = 1 if getattr(decoder, "pred_obj_scores", False) else 0
    logging.info("Baseline SAM2 mask_tokens: %d tokens x %d dim (s=%d)", num_tokens, token_dim, s)

    # Install capture hook
    capture_hook = _CaptureAllMasks(decoder)

    out_dir = SCRIPT_DIR / "ablation_baseline_zero_transformer_output"

    prompts = get_prompts()
    for img_path, prompt_name, prompt_kwargs in prompts:
        logging.info("Running prompt: %s", prompt_name)
        image = np.array(Image.open(img_path).convert("RGB"))

        with torch.no_grad():
            results = run_ablation_for_prompt(
                predictor, capture_hook, image, prompt_kwargs, token_groups,
            )

        # Print summary
        print(f"\n{'='*70}")
        print(f"  Prompt: {prompt_name}")
        print(f"  Ablation: zero transformer output (MLP input)")
        print(f"  (baseline row shows model scores; other rows show IoU vs baseline)")
        print(f"{'='*70}")
        print_summary(results, num_tokens)

        # Save grid figure
        title = f"Baseline SAM2 — {prompt_name} [Zero Transformer Output]"
        plot_grid(image, prompt_kwargs, results, num_tokens, title,
                  out_dir / f"{prompt_name}_grid.png")

    capture_hook.restore()
    logging.info("Done. Results in %s/", out_dir)


if __name__ == "__main__":
    main()
