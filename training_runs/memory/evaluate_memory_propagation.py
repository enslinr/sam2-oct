#!/usr/bin/env python3
"""
Evaluation script for SAM2 memory propagation experiments on volumetric OCT data.

Single-run mode:
    python evaluate_memory_propagation.py \\
        --dataset OCTA500 --split test \\
        --pred-dir results_memory_base_OCTA500_test_middle_ncond1_ntot7/predictions

Multi-run comparison mode:
    python evaluate_memory_propagation.py \\
        --dataset OCTA500 --split test \\
        --compare-dirs \\
            results_memory_base_OCTA500_test_middle_ncond1_ntot1 \\
            results_memory_base_OCTA500_test_middle_ncond1_ntot7 \\
            results_memory_base_OCTA500_test_middle_ncond0_ntot7 \\
            results_memory_base_OCTA500_test_middle_ncond0_ntot1
"""
from pathlib import Path
import argparse
import csv
import json
import logging
import re
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
from scipy import ndimage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RUN_ON_WITS_CLUSTER = False

if RUN_ON_WITS_CLUSTER:
    VOLUME_ROOT = Path("/path/to/datasets/OCT/2_processed_data/volume_dirs")
else:
    VOLUME_ROOT = Path("/path/to/datasets/OCT/2_processed_data/volume_dirs")

DATASET_CONFIGS = {
    "OCTA500": {"num_classes": 6, "ignore_index": 255},
    "DME": {"num_classes": 9, "ignore_index": 255},
}

# ---------------------------------------------------------------------------
# Per-slice metrics
# ---------------------------------------------------------------------------

def compute_single_image_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int,
    ignore_index: Optional[int] = None,
) -> Dict[str, float]:
    """Compute IoU and Dice per class for a single image."""
    if ignore_index is not None:
        valid = target != ignore_index
    else:
        valid = np.ones_like(target, dtype=bool)

    result: Dict[str, float] = {}
    iou_excl_bg = []
    dice_excl_bg = []

    for c in range(num_classes):
        pred_c = (pred == c) & valid
        target_c = (target == c) & valid
        intersection = np.logical_and(pred_c, target_c).sum()
        pred_sum = pred_c.sum()
        target_sum = target_c.sum()
        union = pred_sum + target_sum - intersection

        if union == 0 and pred_sum == 0 and target_sum == 0:
            iou = 1.0
        elif union > 0:
            iou = float(intersection) / float(union)
        else:
            iou = 0.0

        denom = pred_sum + target_sum
        dice = 1.0 if denom == 0 else float(2.0 * intersection) / float(denom)

        result[f"class_{c}_iou"] = iou
        result[f"class_{c}_dice"] = dice
        if c != 0:
            iou_excl_bg.append(iou)
            dice_excl_bg.append(dice)

    result["mean_iou_excl_bg"] = float(np.mean(iou_excl_bg)) if iou_excl_bg else 0.0
    result["mean_dice_excl_bg"] = float(np.mean(dice_excl_bg)) if dice_excl_bg else 0.0
    return result


# ---------------------------------------------------------------------------
# Volumetric consistency metrics
# ---------------------------------------------------------------------------

def compute_inter_slice_dice(
    masks: List[np.ndarray],
    num_classes: int,
) -> Dict[str, List[float]]:
    """Compute Dice between adjacent slices for each class."""
    result = defaultdict(list)
    for i in range(len(masks) - 1):
        m1, m2 = masks[i], masks[i + 1]
        for c in range(num_classes):
            c1 = (m1 == c)
            c2 = (m2 == c)
            intersection = np.logical_and(c1, c2).sum()
            denom = c1.sum() + c2.sum()
            dice = 1.0 if denom == 0 else float(2.0 * intersection) / float(denom)
            result[f"class_{c}_inter_dice"].append(dice)
    return dict(result)


def compute_fragmentation(
    mask: np.ndarray,
    num_classes: int,
) -> Dict[str, int]:
    """Count connected components per class in a single slice."""
    result = {}
    for c in range(1, num_classes):
        binary = (mask == c).astype(np.uint8)
        if binary.sum() == 0:
            result[f"class_{c}_fragments"] = 0
        else:
            labeled, num_features = ndimage.label(binary)
            result[f"class_{c}_fragments"] = num_features
    return result


def compute_boundary_smoothness(
    masks: List[np.ndarray],
    num_classes: int,
) -> Dict[str, float]:
    """Compute boundary jitter across slices (lower = smoother)."""
    result = {}
    for c in range(1, num_classes):
        boundaries_per_slice = []
        for mask in masks:
            binary = (mask == c)
            if not binary.any():
                boundaries_per_slice.append(None)
                continue
            top_boundary = np.full(mask.shape[1], np.nan)
            for x in range(mask.shape[1]):
                col = binary[:, x]
                rows = np.where(col)[0]
                if len(rows) > 0:
                    top_boundary[x] = rows[0]
            boundaries_per_slice.append(top_boundary)

        valid_boundaries = [b for b in boundaries_per_slice if b is not None]
        if len(valid_boundaries) < 2:
            result[f"class_{c}_boundary_jitter"] = 0.0
            continue

        stacked = np.stack(valid_boundaries, axis=0)
        diffs = np.diff(stacked, axis=0)
        jitter_per_col = np.nanstd(diffs, axis=0)
        result[f"class_{c}_boundary_jitter"] = float(np.nanmean(jitter_per_col))

    return result


# ---------------------------------------------------------------------------
# Volume evaluation
# ---------------------------------------------------------------------------

def evaluate_volume(
    pred_dir: Path,
    gt_mask_dir: Path,
    num_classes: int,
    cond_frame_indices: List[int],
    ignore_index: int = 255,
) -> Optional[Dict]:
    """Evaluate predictions for a single volume."""
    pred_files = sorted(pred_dir.glob("*.png"))
    if not pred_files:
        return None

    pred_masks = []
    gt_masks = []
    frame_indices = []

    for pf in pred_files:
        frame_idx = int(pf.stem)
        gt_path = gt_mask_dir / pf.name
        if not gt_path.exists():
            continue

        pred_mask = np.array(Image.open(pf)).astype(np.uint8)
        gt_mask = np.array(Image.open(gt_path)).astype(np.uint8)
        if pred_mask.ndim == 3:
            pred_mask = pred_mask[:, :, 0]
        if gt_mask.ndim == 3:
            gt_mask = gt_mask[:, :, 0]

        if pred_mask.shape != gt_mask.shape:
            pred_mask = np.array(
                Image.fromarray(pred_mask).resize(
                    (gt_mask.shape[1], gt_mask.shape[0]), Image.NEAREST
                )
            )

        pred_masks.append(pred_mask)
        gt_masks.append(gt_mask)
        frame_indices.append(frame_idx)

    if not pred_masks:
        return None

    per_slice = []
    for pred, gt, fidx in zip(pred_masks, gt_masks, frame_indices):
        metrics = compute_single_image_metrics(pred, gt, num_classes, ignore_index)
        min_dist = min(abs(fidx - cf) for cf in cond_frame_indices)
        metrics["frame_idx"] = fidx
        metrics["dist_to_cond"] = min_dist
        metrics["is_cond_frame"] = fidx in cond_frame_indices
        per_slice.append(metrics)

    pred_inter_dice = compute_inter_slice_dice(pred_masks, num_classes)
    gt_inter_dice = compute_inter_slice_dice(gt_masks, num_classes)
    pred_boundary = compute_boundary_smoothness(pred_masks, num_classes)
    gt_boundary = compute_boundary_smoothness(gt_masks, num_classes)

    frag_counts = [compute_fragmentation(pred, num_classes) for pred in pred_masks]

    decay = defaultdict(list)
    for ps in per_slice:
        decay[ps["dist_to_cond"]].append(ps)

    return {
        "per_slice": per_slice,
        "volumetric": {
            "pred_inter_slice_dice": {
                k: float(np.mean(v)) for k, v in pred_inter_dice.items()
            },
            "gt_inter_slice_dice": {
                k: float(np.mean(v)) for k, v in gt_inter_dice.items()
            },
            "pred_boundary_smoothness": pred_boundary,
            "gt_boundary_smoothness": gt_boundary,
            "mean_fragmentation": {
                k: float(np.mean([fc[k] for fc in frag_counts if k in fc]))
                for k in frag_counts[0] if frag_counts
            } if frag_counts else {},
        },
        "decay": {
            str(d): {
                "mean_iou": float(np.mean([s["mean_iou_excl_bg"] for s in slices])),
                "mean_dice": float(np.mean([s["mean_dice_excl_bg"] for s in slices])),
                "num_slices": len(slices),
            }
            for d, slices in sorted(decay.items())
        },
    }


# ---------------------------------------------------------------------------
# Evaluate a full run directory
# ---------------------------------------------------------------------------

def evaluate_run(
    run_dir: Path,
    dataset: str,
    split: str,
    num_classes: int,
    ignore_index: int,
) -> Dict:
    """Evaluate all volumes in a run directory. Returns aggregated results."""
    pred_dir = run_dir / "predictions"
    gt_mask_base = VOLUME_ROOT / dataset / split / "volume_masks"

    # Load run metadata
    run_meta = None
    meta_path = run_dir / "run_metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            run_meta = json.load(f)

    # Derive label from directory name
    label = run_dir.name
    # Try to extract ncond/ntot for a readable label
    m = re.search(r"ncond(\d+)_ntot(\d+)", label)
    if m:
        ncond, ntot = int(m.group(1)), int(m.group(2))
        npred = ntot - ncond if ncond > 0 else ntot
        if ncond == 0:
            label = f"ncond=0 ntot={ntot} (sliding)"
        else:
            label = f"ncond={ncond} ntot={ntot} ({ncond}GT+{npred}pred)"

    volume_ids = sorted([d.name for d in pred_dir.iterdir() if d.is_dir()])

    all_per_slice = []
    all_volumetric = {}
    all_decay = defaultdict(lambda: {"ious": [], "dices": []})

    for vol_id in volume_ids:
        vol_pred_dir = pred_dir / vol_id
        vol_gt_dir = gt_mask_base / vol_id
        if not vol_gt_dir.exists():
            continue

        cond_indices = [0]
        if run_meta and "volumes" in run_meta:
            vol_meta = run_meta["volumes"].get(vol_id, {})
            cond_indices = vol_meta.get("cond_frames", [0])

        result = evaluate_volume(
            pred_dir=vol_pred_dir,
            gt_mask_dir=vol_gt_dir,
            num_classes=num_classes,
            cond_frame_indices=cond_indices,
            ignore_index=ignore_index,
        )
        if result is None:
            continue

        for ps in result["per_slice"]:
            ps["volume_id"] = vol_id
            all_per_slice.append(ps)

        all_volumetric[vol_id] = result["volumetric"]

        for dist_str, decay_data in result["decay"].items():
            dist = int(dist_str)
            all_decay[dist]["ious"].append(decay_data["mean_iou"])
            all_decay[dist]["dices"].append(decay_data["mean_dice"])

    # Aggregate
    if not all_per_slice:
        return {"label": label, "per_slice": [], "error": "No predictions found"}

    mean_iou = float(np.mean([s["mean_iou_excl_bg"] for s in all_per_slice]))
    mean_dice = float(np.mean([s["mean_dice_excl_bg"] for s in all_per_slice]))

    class_ious = defaultdict(list)
    class_dices = defaultdict(list)
    for s in all_per_slice:
        for c in range(num_classes):
            class_ious[c].append(s[f"class_{c}_iou"])
            class_dices[c].append(s[f"class_{c}_dice"])

    # Mean inter-slice Dice (excl bg)
    inter_dice_vals = []
    for v in all_volumetric.values():
        for k, val in v.get("pred_inter_slice_dice", {}).items():
            if not k.startswith("class_0"):
                inter_dice_vals.append(val)
    mean_inter_dice = float(np.mean(inter_dice_vals)) if inter_dice_vals else 0.0

    # Mean fragmentation (excl bg)
    frag_vals = []
    for v in all_volumetric.values():
        for k, val in v.get("mean_fragmentation", {}).items():
            frag_vals.append(val)
    mean_frag = float(np.mean(frag_vals)) if frag_vals else 0.0

    # Mean boundary jitter (excl bg)
    jitter_vals = []
    for v in all_volumetric.values():
        for k, val in v.get("pred_boundary_smoothness", {}).items():
            jitter_vals.append(val)
    mean_jitter = float(np.mean(jitter_vals)) if jitter_vals else 0.0

    # Decay curve (binned to reduce noise)
    decay_curve = {}
    for dist in sorted(all_decay.keys()):
        d = all_decay[dist]
        decay_curve[dist] = {
            "mean_iou": float(np.mean(d["ious"])),
            "mean_dice": float(np.mean(d["dices"])),
            "std_iou": float(np.std(d["ious"])),
            "std_dice": float(np.std(d["dices"])),
            "n": len(d["ious"]),
        }

    return {
        "label": label,
        "run_dir": str(run_dir),
        "num_volumes": len(all_volumetric),
        "num_slices": len(all_per_slice),
        "mean_iou": mean_iou,
        "mean_dice": mean_dice,
        "class_iou": {c: float(np.mean(v)) for c, v in class_ious.items()},
        "class_dice": {c: float(np.mean(v)) for c, v in class_dices.items()},
        "mean_inter_slice_dice": mean_inter_dice,
        "mean_fragmentation": mean_frag,
        "mean_boundary_jitter": mean_jitter,
        "decay_curve": decay_curve,
        "per_slice": all_per_slice,
        "volumetric": all_volumetric,
    }


# ---------------------------------------------------------------------------
# Comparison outputs
# ---------------------------------------------------------------------------

def generate_comparison_table_csv(runs: List[Dict], num_classes: int, output_dir: Path):
    """Write summary comparison table as CSV."""
    path = output_dir / "comparison_summary.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["Config", "mIoU", "mDice", "Inter-slice Dice", "Fragmentation", "Boundary Jitter", "Volumes", "Slices"]
        writer.writerow(header)
        for r in runs:
            writer.writerow([
                r["label"],
                f"{r['mean_iou']:.4f}",
                f"{r['mean_dice']:.4f}",
                f"{r['mean_inter_slice_dice']:.4f}",
                f"{r['mean_fragmentation']:.2f}",
                f"{r['mean_boundary_jitter']:.2f}",
                r["num_volumes"],
                r["num_slices"],
            ])
    logger.info(f"Summary CSV: {path}")

    # Per-class table
    path_cls = output_dir / "comparison_per_class.csv"
    with open(path_cls, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["Config"] + [f"Class {c} IoU" for c in range(num_classes)] + [f"Class {c} Dice" for c in range(num_classes)]
        writer.writerow(header)
        for r in runs:
            row = [r["label"]]
            row += [f"{r['class_iou'].get(c, 0):.4f}" for c in range(num_classes)]
            row += [f"{r['class_dice'].get(c, 0):.4f}" for c in range(num_classes)]
            writer.writerow(row)
    logger.info(f"Per-class CSV: {path_cls}")


def generate_latex_tables(runs: List[Dict], num_classes: int, output_dir: Path):
    """Generate LaTeX tables for the report."""
    # --- Summary table ---
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Comparison of SAM2 memory configurations on volumetric OCT segmentation.}")
    lines.append(r"\label{tab:memory-comparison}")
    lines.append(r"\begin{tabular}{lcccccc}")
    lines.append(r"\toprule")
    lines.append(r"Configuration & mIoU$\uparrow$ & mDice$\uparrow$ & Inter-slice Dice$\uparrow$ & Fragmentation$\downarrow$ & Boundary Jitter$\downarrow$ \\")
    lines.append(r"\midrule")
    for r in runs:
        lines.append(
            f"{r['label']} & {r['mean_iou']:.4f} & {r['mean_dice']:.4f} & "
            f"{r['mean_inter_slice_dice']:.4f} & {r['mean_fragmentation']:.2f} & "
            f"{r['mean_boundary_jitter']:.2f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    path = output_dir / "table_summary.tex"
    path.write_text("\n".join(lines))
    logger.info(f"LaTeX summary table: {path}")

    # --- Per-class IoU table ---
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Per-class IoU comparison across memory configurations.}")
    lines.append(r"\label{tab:per-class-iou}")
    col_spec = "l" + "c" * num_classes
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")
    header = "Configuration & " + " & ".join([f"Class {c}" for c in range(num_classes)]) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")
    for r in runs:
        vals = " & ".join([f"{r['class_iou'].get(c, 0):.4f}" for c in range(num_classes)])
        lines.append(f"{r['label']} & {vals} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    path = output_dir / "table_per_class_iou.tex"
    path.write_text("\n".join(lines))
    logger.info(f"LaTeX per-class table: {path}")


def generate_plots(runs: List[Dict], num_classes: int, output_dir: Path):
    """Generate matplotlib comparison plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping plots")
        return

    colors = plt.cm.tab10.colors
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    # --- 1. Decay curve: mIoU vs distance from conditioning frame ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, (metric_key, metric_name) in enumerate([("mean_iou", "mIoU"), ("mean_dice", "mDice")]):
        ax = axes[i]
        for j, r in enumerate(runs):
            dc = r["decay_curve"]
            dists = sorted(dc.keys())
            vals = [dc[d][metric_key] for d in dists]
            # Bin to reduce noise: group into bins of 10
            bin_size = max(1, len(dists) // 40)
            if bin_size > 1:
                binned_dists, binned_vals = [], []
                for k in range(0, len(dists), bin_size):
                    chunk_d = dists[k:k + bin_size]
                    chunk_v = vals[k:k + bin_size]
                    binned_dists.append(np.mean(chunk_d))
                    binned_vals.append(np.mean(chunk_v))
                dists, vals = binned_dists, binned_vals
            ax.plot(dists, vals, label=r["label"], color=colors[j % len(colors)], linewidth=1.5)
        ax.set_xlabel("Distance from conditioning frame (slices)")
        ax.set_ylabel(metric_name)
        ax.set_title(f"{metric_name} vs. Distance from Conditioning Frame")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(plot_dir / "decay_curves.png", dpi=150, bbox_inches="tight")
    fig.savefig(plot_dir / "decay_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Decay curve plot: {plot_dir / 'decay_curves.png'}")

    # --- 2. Overall metrics bar chart ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = [r["label"] for r in runs]
    x = np.arange(len(runs))
    width = 0.6

    for i, (key, name) in enumerate([("mean_iou", "mIoU (excl. bg)"), ("mean_dice", "mDice (excl. bg)")]):
        ax = axes[i]
        vals = [r[key] for r in runs]
        bars = ax.bar(x, vals, width, color=[colors[j % len(colors)] for j in range(len(runs))])
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(plot_dir / "overall_metrics.png", dpi=150, bbox_inches="tight")
    fig.savefig(plot_dir / "overall_metrics.pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Overall metrics plot: {plot_dir / 'overall_metrics.png'}")

    # --- 3. Per-class IoU grouped bar chart ---
    fig, ax = plt.subplots(figsize=(max(10, num_classes * 2), 5))
    x = np.arange(num_classes)
    n_runs = len(runs)
    bar_width = 0.8 / n_runs
    for j, r in enumerate(runs):
        offsets = x + (j - n_runs / 2 + 0.5) * bar_width
        vals = [r["class_iou"].get(c, 0) for c in range(num_classes)]
        ax.bar(offsets, vals, bar_width, label=r["label"], color=colors[j % len(colors)])
    ax.set_xlabel("Class")
    ax.set_ylabel("IoU")
    ax.set_title("Per-Class IoU Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Class {c}" for c in range(num_classes)])
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(plot_dir / "per_class_iou.png", dpi=150, bbox_inches="tight")
    fig.savefig(plot_dir / "per_class_iou.pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Per-class IoU plot: {plot_dir / 'per_class_iou.png'}")

    # --- 4. Volumetric consistency comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics_vol = [
        ("mean_inter_slice_dice", "Inter-slice Dice (higher=smoother)"),
        ("mean_fragmentation", "Mean Fragmentation (lower=better)"),
        ("mean_boundary_jitter", "Boundary Jitter (lower=smoother)"),
    ]
    for i, (key, title) in enumerate(metrics_vol):
        ax = axes[i]
        vals = [r[key] for r in runs]
        bars = ax.bar(x[:len(runs)], vals, width,
                      color=[colors[j % len(colors)] for j in range(len(runs))])
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x[:len(runs)])
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax.grid(True, axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    fig.savefig(plot_dir / "volumetric_consistency.png", dpi=150, bbox_inches="tight")
    fig.savefig(plot_dir / "volumetric_consistency.pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Volumetric consistency plot: {plot_dir / 'volumetric_consistency.png'}")

    # --- 5. Decay heatmap: distance vs metric per config ---
    max_dist = max(max(r["decay_curve"].keys()) for r in runs if r["decay_curve"])
    bin_edges = list(range(0, min(max_dist + 1, 201), 10))
    if not bin_edges or bin_edges[-1] < max_dist:
        bin_edges.append(max_dist + 1)

    fig, ax = plt.subplots(figsize=(12, 5))
    for j, r in enumerate(runs):
        dc = r["decay_curve"]
        binned = []
        for k in range(len(bin_edges) - 1):
            lo, hi = bin_edges[k], bin_edges[k + 1]
            vals_in_bin = [dc[d]["mean_iou"] for d in dc if lo <= d < hi]
            binned.append(np.mean(vals_in_bin) if vals_in_bin else np.nan)
        centers = [(bin_edges[k] + bin_edges[k + 1]) / 2 for k in range(len(bin_edges) - 1)]
        ax.plot(centers, binned, label=r["label"], color=colors[j % len(colors)],
                linewidth=2, marker="o", markersize=3)
    ax.set_xlabel("Distance from conditioning frame (slices, binned)")
    ax.set_ylabel("mIoU (excl. bg)")
    ax.set_title("mIoU Decay (10-slice bins)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(plot_dir / "decay_binned.png", dpi=150, bbox_inches="tight")
    fig.savefig(plot_dir / "decay_binned.pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Binned decay plot: {plot_dir / 'decay_binned.png'}")


# ---------------------------------------------------------------------------
# Single-run mode (backward compatible)
# ---------------------------------------------------------------------------

def run_single_eval(args):
    """Original single-run evaluation mode."""
    cfg = DATASET_CONFIGS[args.dataset]
    num_classes = cfg["num_classes"]
    ignore_index = cfg["ignore_index"]

    pred_dir = Path(args.pred_dir)
    run_dir = pred_dir.parent

    result = evaluate_run(run_dir, args.dataset, args.split, num_classes, ignore_index)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = run_dir / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Print summary
    logger.info(f"\n{'='*60}")
    logger.info(f"RESULTS: {args.dataset} / {args.split} — {result['label']}")
    logger.info(f"{'='*60}")
    logger.info(f"Overall mIoU (excl bg): {result['mean_iou']:.4f}")
    logger.info(f"Overall mDice (excl bg): {result['mean_dice']:.4f}")
    logger.info(f"Inter-slice Dice: {result['mean_inter_slice_dice']:.4f}")
    logger.info(f"Mean fragmentation: {result['mean_fragmentation']:.2f}")
    logger.info(f"Mean boundary jitter: {result['mean_boundary_jitter']:.2f}")
    logger.info(f"Volumes: {result['num_volumes']}, Slices: {result['num_slices']}")

    logger.info(f"\nPer-class IoU:")
    for c in range(num_classes):
        logger.info(f"  Class {c}: IoU={result['class_iou'][c]:.4f}, Dice={result['class_dice'][c]:.4f}")

    logger.info(f"\nDecay (first 10 distances):")
    dc = result["decay_curve"]
    for dist in sorted(dc.keys())[:10]:
        d = dc[dist]
        logger.info(f"  dist={dist:3d}: IoU={d['mean_iou']:.4f}, Dice={d['mean_dice']:.4f} (n={d['n']})")

    # Save outputs
    per_slice = result["per_slice"]
    if per_slice:
        csv_path = output_dir / "per_slice_metrics.csv"
        fieldnames = sorted(per_slice[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_slice)

    with open(output_dir / "decay_curve.json", "w") as f:
        json.dump(result["decay_curve"], f, indent=2)

    with open(output_dir / "volumetric_metrics.json", "w") as f:
        json.dump(result["volumetric"], f, indent=2)

    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "label": result["label"],
        "num_volumes": result["num_volumes"],
        "num_slices": result["num_slices"],
        "mean_iou": result["mean_iou"],
        "mean_dice": result["mean_dice"],
        "mean_inter_slice_dice": result["mean_inter_slice_dice"],
        "mean_fragmentation": result["mean_fragmentation"],
        "mean_boundary_jitter": result["mean_boundary_jitter"],
        "class_iou": {str(k): v for k, v in result["class_iou"].items()},
        "class_dice": {str(k): v for k, v in result["class_dice"].items()},
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\nAll results saved to {output_dir}")


# ---------------------------------------------------------------------------
# Multi-run comparison mode
# ---------------------------------------------------------------------------

def run_comparison(args):
    """Compare multiple runs and generate tables + plots."""
    cfg = DATASET_CONFIGS[args.dataset]
    num_classes = cfg["num_classes"]
    ignore_index = cfg["ignore_index"]

    compare_dirs = [Path(d) for d in args.compare_dirs]

    # Validate directories
    for d in compare_dirs:
        if not (d / "predictions").exists():
            logger.error(f"No predictions/ directory in {d}")
            return

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = compare_dirs[0].parent / f"comparison_{args.dataset}_{args.split}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate each run
    runs = []
    for d in compare_dirs:
        logger.info(f"Evaluating {d.name}...")
        result = evaluate_run(d, args.dataset, args.split, num_classes, ignore_index)
        if "error" in result:
            logger.warning(f"  Skipping {d.name}: {result['error']}")
            continue
        runs.append(result)
        logger.info(f"  {result['label']}: mIoU={result['mean_iou']:.4f}, mDice={result['mean_dice']:.4f}")

    if len(runs) < 2:
        logger.error("Need at least 2 valid runs to compare")
        return

    # Print comparison table
    logger.info(f"\n{'='*80}")
    logger.info(f"COMPARISON: {args.dataset} / {args.split} ({len(runs)} runs)")
    logger.info(f"{'='*80}")
    header = f"{'Config':<40} {'mIoU':>8} {'mDice':>8} {'ISD':>8} {'Frag':>8} {'Jitter':>8}"
    logger.info(header)
    logger.info("-" * 80)
    for r in runs:
        logger.info(
            f"{r['label']:<40} {r['mean_iou']:>8.4f} {r['mean_dice']:>8.4f} "
            f"{r['mean_inter_slice_dice']:>8.4f} {r['mean_fragmentation']:>8.2f} "
            f"{r['mean_boundary_jitter']:>8.2f}"
        )

    # Generate outputs
    generate_comparison_table_csv(runs, num_classes, output_dir)
    generate_latex_tables(runs, num_classes, output_dir)
    generate_plots(runs, num_classes, output_dir)

    # Save full comparison JSON
    comparison_data = []
    for r in runs:
        entry = {k: v for k, v in r.items() if k not in ("per_slice", "volumetric")}
        # Convert decay_curve keys to strings for JSON
        entry["decay_curve"] = {str(k): v for k, v in r["decay_curve"].items()}
        entry["class_iou"] = {str(k): v for k, v in r["class_iou"].items()}
        entry["class_dice"] = {str(k): v for k, v in r["class_dice"].items()}
        comparison_data.append(entry)
    with open(output_dir / "comparison_data.json", "w") as f:
        json.dump(comparison_data, f, indent=2)

    logger.info(f"\nAll comparison outputs saved to {output_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate and compare SAM2 memory propagation experiments"
    )
    parser.add_argument("--dataset", type=str, required=True, choices=["OCTA500", "DME"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output-dir", type=str, default=None)

    # Single-run mode
    parser.add_argument("--pred-dir", type=str, default=None,
                        help="Predictions directory for single-run evaluation")
    parser.add_argument("--run-metadata", type=str, default=None,
                        help="Path to run_metadata.json (auto-detected if omitted)")

    # Multi-run comparison mode
    parser.add_argument("--compare-dirs", nargs="+", default=None,
                        help="Multiple result directories to compare")

    args = parser.parse_args()

    if args.compare_dirs:
        run_comparison(args)
    elif args.pred_dir:
        run_single_eval(args)
    else:
        parser.error("Provide either --pred-dir (single run) or --compare-dirs (comparison)")


if __name__ == "__main__":
    main()