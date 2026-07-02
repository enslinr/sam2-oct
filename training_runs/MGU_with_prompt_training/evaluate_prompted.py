#!/usr/bin/env python3
"""
Evaluation script for Semantic SAM2 with prompted training visualisation.

Runs three evaluation modes on a val or test split:
  1. **Automatic** — no prompts, baseline inference.
  2. **Simulated interactive** — automatic prediction first, then generate
     correction prompts from errors, re-run with prompts.
  3. **Oracle prompted** — prompts generated directly from GT (upper-bound).

For every sample (or a configurable subset) the script saves a multi-panel
figure showing the input image, GT mask, auto prediction, generated prompts
(points + rough masks), prompted prediction, and an improvement map.

Usage:
    python evaluate_prompted.py \
        --images  /path/to/datasets/OCT/2_processed_data/Glaucoma (Disease)/test/img_unchanged /
        --masks   /path/to/datasets/OCT/2_processed_data/Glaucoma (Disease)/test/mask_unchanged /
        --checkpoint /path/to/sam2-oct/checkpoints/trained_checkpoints/MGU_prompt_training_last.pt /
        --output-dir results/eval_vis
"""
from pathlib import Path

import argparse
import logging
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from setup_imports import root_dir  # noqa: F401 — sets up sys.path
from semantic_sam2.build_semantic_sam2 import build_semantic_sam2

# Reuse components from the training script
from train_sam2_with_prompt_training import (
    PairedImageMaskDataset,
    encode_image,
    decode_with_prompts,
    resolve_normalization,
    set_seed,
    SegmentationMetrics,
    IMAGE_EXTENSIONS,
)
from prompt_generator import PromptGenerator
from multi_channel_mask_encoder import MultiChannelMaskEncoder
from class_aware_point_encoder import ClassAwarePointEncoder

logger = logging.getLogger(__name__)

# ── Colour palette (matches training visualiser) ──────────────────────
CLASS_COLORS_HEX = [
    "#000000",  # 0  Background
    "#FF0000",  # 1  NFL
    "#C6E0B4",  # 2  GCL
    "#0F5AF1",  # 3  IPL
    "#FFFF00",  # 4  INL
    "#548235",  # 5  OPL
    "#49E838",  # 6  ONL
    "#00B0F0",  # 7  IS
    "#C65911",  # 8  OS
    "#FF00FF",  # 9  RPE
    "#2F75B5",  # 10 Choroid
    "#F4B084",  # 11 Optic disc
    "#FFC000",  # 12 Fluid
]


def hex_to_rgb(hex_str: str) -> Tuple[float, float, float]:
    return mcolors.to_rgb(hex_str)


def class_index_to_rgb(
    idx_mask: np.ndarray, palette: List[str]
) -> np.ndarray:
    """Convert (H, W) class-index mask to (H, W, 3) float32 RGB image."""
    H, W = idx_mask.shape
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    pal = [np.array(hex_to_rgb(c), dtype=np.float32) for c in palette]
    L = len(pal)
    for i in np.unique(idx_mask):
        rgb[idx_mask == i] = pal[int(i) % L]
    return rgb


# ── Visualisation helpers ─────────────────────────────────────────────


def overlay_mask(
    image: np.ndarray,
    mask_rgb: np.ndarray,
    alpha: float = 0.45,
    ignore_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Blend an RGB mask onto an image. Ignored pixels remain image-only."""
    out = image.copy()
    blend = (1 - alpha) * image + alpha * mask_rgb
    if ignore_mask is not None:
        blend[ignore_mask] = image[ignore_mask]
    return blend.clip(0, 1)


def draw_points(
    ax,
    coords: np.ndarray,
    labels: np.ndarray,
    marker_size: int = 40,
):
    """Draw point prompts on a matplotlib axis.

    Positive = green circle, Negative = red x, Padding = skipped.
    """
    if len(coords) == 0:
        return
    for i in range(len(coords)):
        lbl = int(labels[i])
        if lbl == -1:  # padding
            continue
        x, y = float(coords[i, 0]), float(coords[i, 1])
        if lbl == 1:
            ax.scatter(x, y, c="lime", marker="o", s=marker_size,
                       edgecolors="black", linewidths=0.8, zorder=5)
        else:
            ax.scatter(x, y, c="red", marker="x", s=marker_size,
                       linewidths=1.5, zorder=5)


def draw_rough_masks(
    ax,
    rough_masks: np.ndarray,
    palette: List[str],
    alpha: float = 0.5,
):
    """Overlay rough brush masks on a matplotlib axis using per-class colours.

    rough_masks: (num_classes, H, W) float in [0, 1].
    """
    C, H, W = rough_masks.shape
    overlay = np.zeros((H, W, 4), dtype=np.float32)  # RGBA
    for c in range(C):
        if rough_masks[c].max() < 0.01:
            continue
        color = np.array(hex_to_rgb(palette[c % len(palette)]), dtype=np.float32)
        mask = rough_masks[c] > 0.5
        overlay[mask, :3] = color
        overlay[mask, 3] = alpha
    ax.imshow(overlay, interpolation="nearest")


def improvement_map(
    gt: np.ndarray,
    auto_pred: np.ndarray,
    prompted_pred: np.ndarray,
    ignore_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Create a colour-coded improvement map.

    Green = fixed (was wrong, now correct),
    Red   = broken (was correct, now wrong),
    Grey  = unchanged correct,
    Dark  = unchanged wrong.
    """
    H, W = gt.shape
    rgb = np.full((H, W, 3), 0.15, dtype=np.float32)  # dark grey default

    auto_correct = auto_pred == gt
    prompted_correct = prompted_pred == gt

    fixed = ~auto_correct & prompted_correct
    broken = auto_correct & ~prompted_correct
    still_correct = auto_correct & prompted_correct

    rgb[still_correct] = [0.6, 0.6, 0.6]
    rgb[fixed] = [0.2, 0.85, 0.2]
    rgb[broken] = [0.9, 0.15, 0.15]

    if ignore_mask is not None:
        rgb[ignore_mask] = [0.3, 0.3, 0.3]
    return rgb


# ── Per-sample evaluation & visualisation ─────────────────────────────


@torch.no_grad()
def evaluate_and_visualise(
    model: torch.nn.Module,
    dataset: PairedImageMaskDataset,
    device: torch.device,
    prompt_generator: PromptGenerator,
    output_dir: Path,
    num_classes: int,
    ignore_index: Optional[int] = None,
    multi_channel_mask_encoder: Optional[MultiChannelMaskEncoder] = None,
    class_aware_point_encoder: Optional[ClassAwarePointEncoder] = None,
    max_samples: int = 0,
    roughness: str = "medium",
    oracle_mode: bool = False,
    palette: Optional[List[str]] = None,
    batch_size: int = 1,
) -> Dict[str, Dict[str, float]]:
    """Run evaluation with visualisation on every sample.

    Returns dict with keys 'auto', 'prompted', 'oracle' (if enabled)
    mapping to metric dicts.
    """
    model.eval()
    if multi_channel_mask_encoder is not None:
        multi_channel_mask_encoder.eval()
    if class_aware_point_encoder is not None:
        class_aware_point_encoder.eval()

    if palette is None:
        palette = CLASS_COLORS_HEX

    viz_dir = output_dir / "figures"
    viz_dir.mkdir(parents=True, exist_ok=True)

    has_rough = multi_channel_mask_encoder is not None

    auto_tracker = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index)
    points_tracker = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index)
    rough_tracker = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index) if has_rough else None
    both_tracker = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index) if has_rough else None
    oracle_tracker = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index) if oracle_mode else None

    n_samples = len(dataset)
    if max_samples > 0:
        n_samples = min(n_samples, max_samples)

    indices = list(range(n_samples))

    per_sample_records = []

    def _per_class_iou(pred, gt, n_cls, ign):
        ious = {}
        for c in range(n_cls):
            gt_c = gt == c
            pred_c = pred == c
            if ign is not None:
                valid = gt != ign
                gt_c = gt_c & valid
                pred_c = pred_c & valid
            inter = (gt_c & pred_c).sum()
            union = (gt_c | pred_c).sum()
            ious[c] = float(inter) / max(float(union), 1)
        return ious

    for idx in indices:
        sample = dataset[idx]
        images = sample["image"].unsqueeze(0).to(device)
        targets = sample["mask"].unsqueeze(0).to(device)
        image_path = sample.get("image_path", f"sample_{idx}")
        unnorm_image = sample["unNorm_image"]  # (3, H, W) in [0, 1]

        # Image for display
        disp_img = unnorm_image.permute(1, 2, 0).cpu().numpy().clip(0, 1)

        gt_np = targets[0].cpu().numpy()
        ignore_mask = (gt_np == ignore_index) if ignore_index is not None else None

        # ── Step 1: Automatic inference ───────────────────────────
        backbone_features, high_res_features = encode_image(model, images)
        auto_logits = decode_with_prompts(model, backbone_features, high_res_features)
        auto_preds = auto_logits.argmax(dim=1)  # (1, H, W)
        auto_tracker.update(auto_logits, targets)
        auto_pred_np = auto_preds[0].cpu().numpy()

        # ── Step 2: Generate correction prompts (points + rough) ──
        pc, pl, pcls = prompt_generator.generate_point_prompts(
            targets, auto_preds, ignore_index=ignore_index, deterministic=True,
        )
        point_inputs = {
            "point_coords": pc,
            "point_labels": pl,
            "point_class_ids": pcls,
        }

        dense_override = None
        rough_masks_np = None
        if has_rough:
            rough_masks = prompt_generator.generate_rough_mask_prompts(
                targets, auto_preds, roughness, ignore_index=ignore_index,
                deterministic=True,
            )
            rough_masks_np = rough_masks[0].cpu().numpy()  # (C, H, W)
            rough_masks_resized = F.interpolate(
                rough_masks, size=(256, 256), mode="bilinear", align_corners=False
            )
            dense_override = multi_channel_mask_encoder(rough_masks_resized)

        # ── Step 3a: Points-only prompted inference ───────────────
        points_logits = decode_with_prompts(
            model, backbone_features, high_res_features,
            point_inputs, None,
            class_aware_point_encoder=class_aware_point_encoder,
        )
        points_preds = points_logits.argmax(dim=1)
        points_tracker.update(points_logits, targets)
        points_pred_np = points_preds[0].cpu().numpy()

        # ── Step 3b: Rough-mask-only prompted inference ───────────
        rough_pred_np = None
        if has_rough:
            rough_logits = decode_with_prompts(
                model, backbone_features, high_res_features,
                None, dense_override,
            )
            rough_preds = rough_logits.argmax(dim=1)
            rough_tracker.update(rough_logits, targets)
            rough_pred_np = rough_preds[0].cpu().numpy()

        # ── Step 3c: Points + rough-mask combined inference ───────
        both_pred_np = None
        if has_rough:
            both_logits = decode_with_prompts(
                model, backbone_features, high_res_features,
                point_inputs, dense_override,
                class_aware_point_encoder=class_aware_point_encoder,
            )
            both_preds = both_logits.argmax(dim=1)
            both_tracker.update(both_logits, targets)
            both_pred_np = both_preds[0].cpu().numpy()

        # ── Step 4 (optional): Oracle prompted inference ──────────
        oracle_pred_np = None
        if oracle_mode:
            # Generate prompts from GT directly (as if the prediction was empty)
            zeros_pred = torch.zeros_like(targets)
            opc, opl, opcls = prompt_generator.generate_point_prompts(
                targets, zeros_pred, ignore_index=ignore_index, deterministic=True,
            )
            oracle_point_inputs = {
                "point_coords": opc,
                "point_labels": opl,
                "point_class_ids": opcls,
            }

            oracle_dense = None
            if has_rough:
                oracle_rough = prompt_generator.generate_rough_mask_prompts(
                    targets, zeros_pred, roughness, ignore_index=ignore_index,
                    deterministic=True,
                )
                oracle_rough_resized = F.interpolate(
                    oracle_rough, size=(256, 256), mode="bilinear", align_corners=False
                )
                oracle_dense = multi_channel_mask_encoder(oracle_rough_resized)

            oracle_logits = decode_with_prompts(
                model, backbone_features, high_res_features,
                oracle_point_inputs, oracle_dense,
                class_aware_point_encoder=class_aware_point_encoder,
            )
            oracle_preds = oracle_logits.argmax(dim=1)
            oracle_tracker.update(oracle_logits, targets)
            oracle_pred_np = oracle_preds[0].cpu().numpy()

        # ── Compute per-sample IoU ────────────────────────────────
        auto_miou = np.mean(list(_per_class_iou(auto_pred_np, gt_np, num_classes, ignore_index).values()))
        points_miou = np.mean(list(_per_class_iou(points_pred_np, gt_np, num_classes, ignore_index).values()))
        rough_miou = np.mean(list(_per_class_iou(rough_pred_np, gt_np, num_classes, ignore_index).values())) if rough_pred_np is not None else None
        both_miou = np.mean(list(_per_class_iou(both_pred_np, gt_np, num_classes, ignore_index).values())) if both_pred_np is not None else None

        record = {
            "idx": idx,
            "name": Path(image_path).stem,
            "auto_miou": auto_miou,
            "points_miou": points_miou,
            "rough_miou": rough_miou,
            "both_miou": both_miou,
            "improvement": (both_miou if both_miou is not None else points_miou) - auto_miou,
        }
        per_sample_records.append(record)

        # ── Build visualisation figure ────────────────────────────
        # Panels: Input, GT, Auto, Prompts, Points, [Rough, Both,] [Oracle]
        panel_titles = ["Input", "Ground Truth", f"Auto (mIoU {auto_miou:.3f})", "Prompts",
                        f"Points (mIoU {points_miou:.3f}, {points_miou - auto_miou:+.3f})"]
        if has_rough:
            panel_titles.append(f"Rough (mIoU {rough_miou:.3f}, {rough_miou - auto_miou:+.3f})")
            panel_titles.append(f"Both (mIoU {both_miou:.3f}, {both_miou - auto_miou:+.3f})")
        if oracle_mode:
            oracle_miou = np.mean(list(_per_class_iou(oracle_pred_np, gt_np, num_classes, ignore_index).values()))
            panel_titles.append(f"Oracle (mIoU {oracle_miou:.3f})")

        n_cols = len(panel_titles)
        fig, axes = plt.subplots(1, n_cols, figsize=(4.2 * n_cols, 4.2))
        for ax in axes:
            ax.axis("off")

        sample_name = Path(image_path).stem

        # Panel 0: Input image
        axes[0].imshow(disp_img)
        axes[0].set_title(panel_titles[0], fontsize=10)

        # Panel 1: GT mask overlay
        gt_rgb = class_index_to_rgb(gt_np, palette)
        axes[1].imshow(overlay_mask(disp_img, gt_rgb, alpha=0.5, ignore_mask=ignore_mask))
        axes[1].set_title(panel_titles[1], fontsize=10)

        # Panel 2: Auto prediction overlay
        auto_rgb = class_index_to_rgb(auto_pred_np, palette)
        axes[2].imshow(overlay_mask(disp_img, auto_rgb, alpha=0.5, ignore_mask=ignore_mask))
        axes[2].set_title(panel_titles[2], fontsize=10)

        # Panel 3: Prompts visualisation (points + rough masks on image)
        axes[3].imshow(disp_img)
        if rough_masks_np is not None:
            draw_rough_masks(axes[3], rough_masks_np, palette, alpha=0.45)
        pc_np = pc[0].cpu().numpy()
        pl_np = pl[0].cpu().numpy()
        draw_points(axes[3], pc_np, pl_np, marker_size=35)
        axes[3].set_title(panel_titles[3], fontsize=10)

        # Panel 4: Points-only prediction
        points_rgb = class_index_to_rgb(points_pred_np, palette)
        axes[4].imshow(overlay_mask(disp_img, points_rgb, alpha=0.5, ignore_mask=ignore_mask))
        axes[4].set_title(panel_titles[4], fontsize=10)

        col = 5
        if has_rough:
            rough_rgb = class_index_to_rgb(rough_pred_np, palette)
            axes[col].imshow(overlay_mask(disp_img, rough_rgb, alpha=0.5, ignore_mask=ignore_mask))
            axes[col].set_title(panel_titles[col], fontsize=10)
            col += 1
            both_rgb = class_index_to_rgb(both_pred_np, palette)
            axes[col].imshow(overlay_mask(disp_img, both_rgb, alpha=0.5, ignore_mask=ignore_mask))
            axes[col].set_title(panel_titles[col], fontsize=10)
            col += 1

        if oracle_mode:
            oracle_rgb = class_index_to_rgb(oracle_pred_np, palette)
            axes[col].imshow(overlay_mask(disp_img, oracle_rgb, alpha=0.5, ignore_mask=ignore_mask))
            axes[col].set_title(panel_titles[col], fontsize=10)

        fig.suptitle(f"{sample_name}", fontsize=11, y=1.01)
        fig.tight_layout()
        fig.savefig(viz_dir / f"{sample_name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        if (idx + 1) % 10 == 0 or idx == n_samples - 1:
            msg = "Processed %d/%d | auto: %.3f | points: %.3f"
            vals = [idx + 1, n_samples, auto_miou, points_miou]
            if has_rough:
                msg += " | rough: %.3f | both: %.3f"
                vals += [rough_miou, both_miou]
            logger.info(msg, *vals)

    # ── Save improvement map gallery ──────────────────────────────
    n_gallery = min(n_samples, 25)
    if n_gallery > 0:
        fig_imp, axes_imp = plt.subplots(5, 5, figsize=(20, 20))
        axes_imp = axes_imp.flatten()
        sorted_records = sorted(per_sample_records, key=lambda r: r["improvement"], reverse=True)
        for i in range(n_gallery):
            ax = axes_imp[i]
            rec = sorted_records[i]
            # Re-load for gallery
            s = dataset[rec["idx"]]
            gt_g = s["mask"].numpy()
            img_g = s["unNorm_image"].permute(1, 2, 0).numpy().clip(0, 1)
            ign_g = (gt_g == ignore_index) if ignore_index is not None else None

            with torch.no_grad():
                imgs = s["image"].unsqueeze(0).to(device)
                tgts = s["mask"].unsqueeze(0).to(device)
                bf, hrf = encode_image(model, imgs)
                a_log = decode_with_prompts(model, bf, hrf)
                a_pred = a_log.argmax(dim=1)[0].cpu().numpy()

                pc2, pl2, pcls2 = prompt_generator.generate_point_prompts(
                    tgts, a_log.argmax(dim=1), ignore_index=ignore_index, deterministic=True,
                )
                pi2 = {
                    "point_coords": pc2,
                    "point_labels": pl2,
                    "point_class_ids": pcls2,
                }
                do2 = None
                if multi_channel_mask_encoder is not None:
                    rm2 = prompt_generator.generate_rough_mask_prompts(
                        tgts, a_log.argmax(dim=1), roughness, ignore_index=ignore_index,
                        deterministic=True,
                    )
                    rm2r = F.interpolate(rm2, size=(256, 256), mode="bilinear", align_corners=False)
                    do2 = multi_channel_mask_encoder(rm2r)
                p_log = decode_with_prompts(
                    model, bf, hrf, pi2, do2,
                    class_aware_point_encoder=class_aware_point_encoder,
                )
                p_pred = p_log.argmax(dim=1)[0].cpu().numpy()

            imp = improvement_map(gt_g, a_pred, p_pred, ign_g)
            ax.imshow(imp)
            ax.set_title(f"{rec['name']}\n{rec['improvement']:+.3f}", fontsize=8)
            ax.axis("off")
        for i in range(n_gallery, len(axes_imp)):
            axes_imp[i].axis("off")
        fig_imp.suptitle("Top improvements (green=fixed, red=broken)", fontsize=13)
        fig_imp.tight_layout()
        fig_imp.savefig(output_dir / "improvement_gallery.png", dpi=150, bbox_inches="tight")
        plt.close(fig_imp)

    # ── Aggregate metrics ─────────────────────────────────────────
    results = {
        "auto": auto_tracker.compute(),
        "points": points_tracker.compute(),
    }
    if rough_tracker is not None:
        results["rough_mask"] = rough_tracker.compute()
    if both_tracker is not None:
        results["both"] = both_tracker.compute()
    if oracle_tracker is not None:
        results["oracle"] = oracle_tracker.compute()
    return results, per_sample_records


# ── Summary report ────────────────────────────────────────────────────


def print_summary(
    results: Dict[str, Dict[str, float]],
    per_sample: list,
    num_classes: int,
) -> str:
    """Print and return a formatted summary table."""
    lines = []
    lines.append("=" * 72)
    lines.append("EVALUATION SUMMARY")
    lines.append("=" * 72)

    for mode in ("auto", "points", "rough_mask", "both", "oracle"):
        if mode not in results:
            continue
        m = results[mode]
        lines.append(f"\n  {mode.upper()} MODE:")
        lines.append(f"    mIoU:       {m.get('mean_iou', 0):.4f}")
        lines.append(f"    Pixel Acc:  {m.get('pixel_acc', 0):.4f}")

        # Per-class IoU
        per_cls = {k: v for k, v in m.items() if k.startswith("class_") and k.endswith("_iou")}
        if per_cls:
            lines.append("    Per-class IoU:")
            for k in sorted(per_cls.keys()):
                lines.append(f"      {k}: {per_cls[k]:.4f}")

    if "auto" in results:
        auto_miou = results["auto"].get("mean_iou", 0)
        lines.append("\n  IMPROVEMENT over auto:")
        for mode in ("points", "rough_mask", "both", "oracle"):
            if mode in results:
                delta = results[mode].get("mean_iou", 0) - auto_miou
                lines.append(f"    {mode:<12s} {delta:+.4f} mIoU")

    if per_sample:
        improvements = [r["improvement"] for r in per_sample]
        lines.append(f"\n  Per-sample improvement stats (N={len(per_sample)}):")
        lines.append(f"    mean:   {np.mean(improvements):+.4f}")
        lines.append(f"    median: {np.median(improvements):+.4f}")
        lines.append(f"    min:    {np.min(improvements):+.4f}")
        lines.append(f"    max:    {np.max(improvements):+.4f}")
        n_improved = sum(1 for x in improvements if x > 0.001)
        n_degraded = sum(1 for x in improvements if x < -0.001)
        lines.append(f"    improved: {n_improved}/{len(per_sample)}")
        lines.append(f"    degraded: {n_degraded}/{len(per_sample)}")

    lines.append("=" * 72)
    report = "\n".join(lines)
    print(report)
    return report


# ── CLI ───────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate Semantic SAM2 with prompted training visualisation."
    )
    # Data
    p.add_argument("--images", type=Path,
                    default=Path("/path/to/datasets/OCT/2_processed_data/Glaucoma (Disease)/test/img_unchanged"),
                    help="Directory with evaluation images.")
    p.add_argument("--masks", type=Path,
                    default=Path("/path/to/datasets/OCT/2_processed_data/Glaucoma (Disease)/test/mask_unchanged"),
                    help="Directory with evaluation masks.")

    # Model
    p.add_argument("--checkpoint", type=Path,
                    default=Path("/path/to/sam2-oct/checkpoints/trained_checkpoints/MGU_prompt_training_last_v2.pt"),
                    help="Path to trained checkpoint (.pt).")
    p.add_argument("--config-file", type=str,
                    default="configs/sam2.1/sam2.1_hiera_b+.yaml",
                    help="Hydra config for the backbone.")
    p.add_argument("--num-classes", type=int, default=11,
                    help="Number of semantic classes (including background).")
    p.add_argument("--ignore-index", type=int, default=-1,
                    help="Ignore index in masks.")
    p.add_argument("--device", type=str, default="cuda")

    # Prompted components
    p.add_argument("--max-pos-points", type=int, default=3,
                    help="Max positive correction points per class.")
    p.add_argument("--max-neg-points", type=int, default=1,
                    help="Max negative correction points per class.")
    p.add_argument("--point-jitter", type=int, default=3,
                    help="Random jitter in pixels for sampled points.")
    p.add_argument("--roughness", type=str, default="medium",
                    choices=["light", "medium", "heavy"],
                    help="Brush roughness for rough mask prompts.")

    # Evaluation
    p.add_argument("--oracle", default=False, action="store_true",
                    help="Also run oracle prompted evaluation (upper-bound).")
    p.add_argument("--max-samples", type=int, default=0,
                    help="Max samples to evaluate (0 = all).")
    p.add_argument("--seed", type=int, default=42)

    # Image preprocessing (must match training)
    p.add_argument("--img-normalization", type=str, default="imagenet",
                    choices=["none", "imagenet", "healthy"])
    p.add_argument("--pad-only", default=False, action="store_true")
    p.add_argument("--center-pad", default=False, action="store_true")
    p.add_argument("--aspect-pad", default=False, action="store_true")
    p.add_argument("--hist-equalize", default=False, action="store_true")

    # Output
    p.add_argument("--output-dir", type=Path, default=Path("training_runs/MGU_with_prompt_training/results/eval_vis"),
                    help="Directory for output figures and reports.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    set_seed(args.seed)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA unavailable, falling back to CPU.")
        device = torch.device("cpu")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Normalization ─────────────────────────────────────────────
    apply_norm, norm_mean, norm_std = resolve_normalization(args.img_normalization)

    # ── Build model ───────────────────────────────────────────────
    hydra_overrides = [
        "++model._target_=semantic_sam2.semantic_sam2_components.SAM2Semantic",
        f"++model.num_classes={args.num_classes}",
        "++model.num_maskmem=0",
        "++model.use_mask_input_as_output_without_sam=false",
        "++model.multimask_output_in_sam=false",
        "++model.pred_obj_scores=false",
        "++model.pred_obj_scores_mlp=false",
        "++model.fixed_no_obj_ptr=false",
    ]

    logger.info("Building model from config '%s'", args.config_file)
    model = build_semantic_sam2(
        config_file=args.config_file,
        ckpt_path=None,  # load weights manually below
        device=str(device),
        mode="eval",
        hydra_overrides_extra=hydra_overrides,
        apply_postprocessing=False,
        use_load_checkpoint_staged_safe=False,
    )
    model.num_maskmem = 0
    model.use_mask_input_as_output_without_sam = False

    # ── Load checkpoint ───────────────────────────────────────────
    logger.info("Loading checkpoint from %s", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    # ── MultiChannelMaskEncoder (if saved in checkpoint) ──────────
    multi_channel_mask_encoder = None
    if "mask_encoder_state" in ckpt:
        logger.info("Found mask_encoder_state in checkpoint — loading MultiChannelMaskEncoder")
        multi_channel_mask_encoder = MultiChannelMaskEncoder(
            num_classes=args.num_classes,
            embed_dim=model.sam_prompt_embed_dim,
        ).to(device)
        multi_channel_mask_encoder.load_state_dict(ckpt["mask_encoder_state"])
        multi_channel_mask_encoder.eval()
    else:
        logger.info(
            "No mask_encoder_state in checkpoint — rough mask prompts disabled, "
            "using point prompts only."
        )

    # ── ClassAwarePointEncoder (if saved in checkpoint) ───────────
    class_aware_point_encoder = None
    if "class_aware_point_encoder_state" in ckpt:
        logger.info(
            "Found class_aware_point_encoder_state in checkpoint — "
            "loading ClassAwarePointEncoder for class-aware point prompts."
        )
        class_aware_point_encoder = ClassAwarePointEncoder(
            num_classes=args.num_classes,
            embed_dim=model.sam_prompt_embed_dim,
        ).to(device)
        class_aware_point_encoder.load_state_dict(ckpt["class_aware_point_encoder_state"])
        class_aware_point_encoder.eval()
    else:
        logger.info(
            "No class_aware_point_encoder_state in checkpoint — points "
            "will use vanilla SAM2 class-agnostic encoding."
        )

    # ── PromptGenerator ───────────────────────────────────────────
    prompt_generator = PromptGenerator(
        num_classes=args.num_classes,
        max_positive_per_class=args.max_pos_points,
        max_negative_per_class=args.max_neg_points,
        jitter_pixels=args.point_jitter,
    )

    # ── Dataset ───────────────────────────────────────────────────
    logger.info("Loading dataset: images=%s, masks=%s", args.images, args.masks)
    dataset = PairedImageMaskDataset(
        image_dir=args.images,
        mask_dir=args.masks,
        image_size=model.image_size,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        augment=False,
        norm_mean=norm_mean,
        norm_std=norm_std,
        apply_norm=apply_norm,
        pad_only=args.pad_only,
        pad_center=args.center_pad,
        aspect_pad=args.aspect_pad,
        hist_equalize=args.hist_equalize,
    )
    logger.info("Dataset size: %d samples", len(dataset))

    # ── Run evaluation ────────────────────────────────────────────
    results, per_sample = evaluate_and_visualise(
        model=model,
        dataset=dataset,
        device=device,
        prompt_generator=prompt_generator,
        output_dir=args.output_dir,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        multi_channel_mask_encoder=multi_channel_mask_encoder,
        class_aware_point_encoder=class_aware_point_encoder,
        max_samples=args.max_samples,
        roughness=args.roughness,
        oracle_mode=args.oracle,
    )

    # ── Print summary ─────────────────────────────────────────────
    report = print_summary(results, per_sample, args.num_classes)

    # Save report
    report_path = args.output_dir / "report.txt"
    report_path.write_text(report, encoding="utf-8")
    logger.info("Report saved to %s", report_path)

    # Save per-sample CSV
    csv_path = args.output_dir / "per_sample.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("idx,name,auto_miou,points_miou,rough_miou,both_miou,improvement\n")
        for r in per_sample:
            rough_val = f"{r['rough_miou']:.6f}" if r['rough_miou'] is not None else ""
            both_val = f"{r['both_miou']:.6f}" if r['both_miou'] is not None else ""
            f.write(f"{r['idx']},{r['name']},{r['auto_miou']:.6f},"
                    f"{r['points_miou']:.6f},{rough_val},{both_val},{r['improvement']:.6f}\n")
    logger.info("Per-sample CSV saved to %s", csv_path)
    logger.info("Figures saved to %s", args.output_dir / "figures")


if __name__ == "__main__":
    main()