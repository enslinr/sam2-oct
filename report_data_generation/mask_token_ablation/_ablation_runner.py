#!/usr/bin/env python3
"""
Shared evaluation runner for the three mask-token ablation studies.

Provides:
    * A dataset registry (``DATASET_REGISTRY``) covering the MGU and NR206
      checkpoints, paths, and class counts used throughout the report.
    * Auto vs. prompted forward pass helpers that wrap ``encode_image`` /
      ``decode_with_prompts`` from the prompted-MGU training script.
    * A reusable evaluation loop that accepts an *intervention* context
      manager so the three ablation studies (zero embedding, zero
      transformer output, zero MLP output) can share everything except
      the surgical edit each performs on the decoder.
    * Per-sample visualisation, CSV, and human-readable-text writers, plus
      a run-description writer that captures the configuration behind
      each output folder.
"""
from pathlib import Path

import contextlib
import csv
import datetime as _dt
import logging
import sys
from typing import (
    Any, Callable, ContextManager, Dict, Iterable, List, Optional, Tuple,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from setup_imports import root_dir

# ``evaluate_sam2.py`` lives under training_runs/final_runs/; the prompted-MGU
# helpers live under training_runs/MGU_with_prompt_training/. Make both
# importable without requiring a pre-set PYTHONPATH.
MGU_DIR = root_dir / "training_runs" / "MGU_with_prompt_training"
FINAL_RUNS_DIR = root_dir / "training_runs" / "final_runs"
for _extra in (MGU_DIR, FINAL_RUNS_DIR):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from semantic_sam2.build_semantic_sam2 import build_semantic_sam2

from train_sam2_with_prompt_training import (  # type: ignore
    PairedImageMaskDataset,
    encode_image,
    decode_with_prompts,
    resolve_normalization,
    set_seed,
)
from prompt_generator import PromptGenerator  # type: ignore
from multi_channel_mask_encoder import MultiChannelMaskEncoder  # type: ignore
from class_aware_point_encoder import ClassAwarePointEncoder  # type: ignore

from evaluate_sam2 import (  # type: ignore
    compute_single_image_metrics,
    inverse_transform_logits,
    _aggregate_per_image,
    _strip_prefix,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset registry — flip --dataset (or DEFAULT_DATASET in a caller) to switch.
# ---------------------------------------------------------------------------

DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    "MGU": {
        "test_images": Path(
            "/path/to/datasets/OCT/2_processed_data/Glaucoma (Disease)/test/img_unchanged"
        ),
        "test_masks": Path(
            "/path/to/datasets/OCT/2_processed_data/Glaucoma (Disease)/test/mask_unchanged"
        ),
        "checkpoint": Path(
            "/path/to/sam2-oct/checkpoints/trained_checkpoints/MGU_prompt_training_last.pt"
        ),
        "num_classes": 11,
        "img_normalization": "imagenet",
        "description": "Promptable Glaucoma (MGU) checkpoint with 11 classes.",
    },
    "NR206": {
        "test_images": Path(
            "/path/to/datasets/OCT/2_processed_data/NR206/test/img_unchanged"
        ),
        "test_masks": Path(
            "/path/to/datasets/OCT/2_processed_data/NR206/test/mask_unchanged"
        ),
        "checkpoint": Path(
            "/path/to/sam2-oct/checkpoints/trained_checkpoints/final_runs_NR206_last.pt"
        ),
        "num_classes": 9,
        "img_normalization": "imagenet",
        "description": "Baseline NR206 checkpoint (9 classes); no prompt heads.",
    },
}


# Colour palette for mask overlays (matches evaluate_prompted.py)
CLASS_COLORS_HEX = [
    "#000000", "#FF0000", "#C6E0B4", "#0F5AF1", "#FFFF00",
    "#548235", "#49E838", "#00B0F0", "#C65911", "#FF00FF",
    "#2F75B5", "#F4B084", "#FFC000",
]


# ---------------------------------------------------------------------------
# Forward pass — auto vs prompted
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_inference_for_batch(
    model: torch.nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    *,
    mode: str,
    prompt_generator: PromptGenerator,
    mask_encoder: Optional[MultiChannelMaskEncoder],
    point_encoder: Optional[ClassAwarePointEncoder],
    ignore_index: Optional[int],
    roughness: str,
) -> torch.Tensor:
    """Return logits at model image_size, optionally with correction prompts."""
    backbone_features, high_res_features = encode_image(model, images)
    auto_logits = decode_with_prompts(model, backbone_features, high_res_features)
    if mode == "auto":
        return auto_logits

    auto_preds = auto_logits.argmax(dim=1)
    pc, pl, pcls = prompt_generator.generate_point_prompts(
        targets, auto_preds, ignore_index=ignore_index, deterministic=True,
    )
    point_inputs = {
        "point_coords": pc,
        "point_labels": pl,
        "point_class_ids": pcls,
    }
    dense_override = None
    if mask_encoder is not None:
        rough_masks = prompt_generator.generate_rough_mask_prompts(
            targets, auto_preds, roughness, ignore_index=ignore_index, deterministic=True,
        )
        rough_masks_resized = F.interpolate(
            rough_masks, size=(256, 256), mode="bilinear", align_corners=False,
        )
        dense_override = mask_encoder(rough_masks_resized)

    return decode_with_prompts(
        model, backbone_features, high_res_features,
        point_inputs, dense_override,
        class_aware_point_encoder=point_encoder,
    )


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_dataloader(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    ignore_index: Optional[int],
    *,
    mode: str,
    prompt_generator: PromptGenerator,
    mask_encoder: Optional[MultiChannelMaskEncoder],
    point_encoder: Optional[ClassAwarePointEncoder],
    roughness: str,
    intervention_cm: ContextManager,
    viz_indices: Optional[set] = None,
    progress_desc: str = "Eval",
) -> Tuple[Dict[str, float], List[Dict[str, Any]], Dict[int, np.ndarray]]:
    """Evaluate the dataloader once with ``intervention_cm`` active.

    Returns (aggregate metrics, per-image records, predictions for
    ``viz_indices`` at original mask resolution).
    """
    model.eval()
    if mask_encoder is not None:
        mask_encoder.eval()
    if point_encoder is not None:
        point_encoder.eval()
    if viz_indices is None:
        viz_indices = set()

    dataset = dataloader.dataset
    per_image_records: List[Dict[str, Any]] = []
    viz_preds: Dict[int, np.ndarray] = {}

    sample_offset = 0
    with intervention_cm:
        for batch in tqdm(dataloader, desc=progress_desc, dynamic_ncols=True):
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["mask"].to(device, non_blocking=True)

            logits = run_inference_for_batch(
                model, images, targets,
                mode=mode, prompt_generator=prompt_generator,
                mask_encoder=mask_encoder, point_encoder=point_encoder,
                ignore_index=ignore_index, roughness=roughness,
            )

            for i in range(images.size(0)):
                dataset_idx = sample_offset + i
                image_name = _strip_prefix(Path(batch["image_path"][i]).stem)
                mask_path = batch["mask_path"][i]
                orig_mask_np = np.array(Image.open(mask_path), dtype=np.int64)
                if orig_mask_np.ndim == 3:
                    orig_mask_np = orig_mask_np[..., 0]
                orig_h, orig_w = orig_mask_np.shape

                sample_logits = inverse_transform_logits(
                    logits[i], dataset, orig_h, orig_w,
                )
                pred_np = sample_logits.argmax(dim=0).cpu().numpy()

                gt_mask = orig_mask_np.copy()
                if num_classes is not None:
                    gt_mask[gt_mask >= num_classes] = (
                        ignore_index if ignore_index is not None else (num_classes - 1)
                    )
                if ignore_index is not None:
                    gt_mask[gt_mask < 0] = ignore_index

                img_metrics = compute_single_image_metrics(
                    pred_np, gt_mask, num_classes, ignore_index,
                )
                img_metrics["image_name"] = image_name
                per_image_records.append(img_metrics)

                if dataset_idx in viz_indices:
                    viz_preds[dataset_idx] = pred_np.astype(np.int16)

            sample_offset += images.size(0)

    agg = _aggregate_per_image(per_image_records)
    return agg, per_image_records, viz_preds


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def class_index_to_rgb(
    idx_mask: np.ndarray, palette: List[str] = CLASS_COLORS_HEX,
) -> np.ndarray:
    H, W = idx_mask.shape
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    pal = [np.array(mcolors.to_rgb(c), dtype=np.float32) for c in palette]
    L = len(pal)
    for value in np.unique(idx_mask):
        v = int(value)
        if v < 0:
            continue
        rgb[idx_mask == value] = pal[v % L]
    return rgb


def overlay_mask(
    image: np.ndarray, mask_rgb: np.ndarray, alpha: float = 0.5,
    ignore_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    blend = (1 - alpha) * image + alpha * mask_rgb
    if ignore_mask is not None:
        blend[ignore_mask] = image[ignore_mask]
    return blend.clip(0, 1)


def save_per_sample_figure(
    *,
    sample_name: str,
    disp_img: np.ndarray,
    gt_np: np.ndarray,
    predictions_by_label: List[Tuple[str, np.ndarray]],
    ignore_mask: Optional[np.ndarray],
    output_path: Path,
    fig_title_prefix: str = "",
) -> None:
    """One figure per sample: Input, GT, then one panel per labelled prediction."""
    panel_titles = ["Input", "Ground Truth"] + [label for label, _ in predictions_by_label]
    panels = len(panel_titles)
    cols = min(5, panels)
    rows = int(np.ceil(panels / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows))
    axes = np.atleast_2d(axes).flatten()
    for ax in axes:
        ax.axis("off")

    axes[0].imshow(disp_img)
    axes[0].set_title(panel_titles[0], fontsize=10)

    gt_rgb = class_index_to_rgb(gt_np)
    axes[1].imshow(overlay_mask(disp_img, gt_rgb, alpha=0.5, ignore_mask=ignore_mask))
    axes[1].set_title(panel_titles[1], fontsize=10)

    for i, (label, pred) in enumerate(predictions_by_label, start=2):
        pred_rgb = class_index_to_rgb(pred)
        axes[i].imshow(overlay_mask(disp_img, pred_rgb, alpha=0.5, ignore_mask=ignore_mask))
        axes[i].set_title(label, fontsize=10)

    title = f"{fig_title_prefix} {sample_name}".strip()
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def collect_viz_metadata(
    dataset: PairedImageMaskDataset,
    indices: Iterable[int],
    ignore_index: Optional[int],
) -> Dict[int, Dict[str, Any]]:
    """Load original-resolution image + GT for each viz sample index."""
    out: Dict[int, Dict[str, Any]] = {}
    for idx in indices:
        image_path, mask_path = dataset.pairs[idx]
        orig_img = np.array(
            Image.open(image_path).convert("RGB"), dtype=np.float32,
        ) / 255.0
        orig_mask = np.array(Image.open(mask_path), dtype=np.int64)
        if orig_mask.ndim == 3:
            orig_mask = orig_mask[..., 0]
        ignore_mask = (
            (orig_mask == ignore_index) if ignore_index is not None else None
        )
        out[idx] = {
            "name": _strip_prefix(image_path.stem),
            "disp_img": orig_img,
            "gt": orig_mask,
            "ignore_mask": ignore_mask,
        }
    return out


# ---------------------------------------------------------------------------
# CSV + txt writers
# ---------------------------------------------------------------------------

def _group_label(key: Optional[Tuple[int, ...]]) -> str:
    if key is None:
        return "baseline"
    return ",".join(str(t) for t in key)


def build_rows(
    results: Dict[Optional[Tuple[int, ...]], Dict[str, float]],
    baseline: Dict[str, float],
    num_classes: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    sorted_keys = sorted(results.keys(), key=lambda k: (k is not None, k or ()))
    for key in sorted_keys:
        agg = results[key]
        row: Dict[str, Any] = {"removed_tokens": _group_label(key)}
        for c in range(num_classes):
            iou_m = agg.get(f"class_{c}_iou_mean", 0.0)
            dice_m = agg.get(f"class_{c}_dice_mean", 0.0)
            row[f"class_{c}_iou"] = iou_m
            row[f"class_{c}_dice"] = dice_m
            row[f"delta_class_{c}_iou"] = (
                baseline.get(f"class_{c}_iou_mean", 0.0) - iou_m
            )
        row["mean_iou_excl_bg"] = agg.get("mean_iou_excl_bg_mean", 0.0)
        row["mean_dice_excl_bg"] = agg.get("mean_dice_excl_bg_mean", 0.0)
        row["delta_mean_iou_excl_bg"] = (
            baseline.get("mean_iou_excl_bg_mean", 0.0) - row["mean_iou_excl_bg"]
        )
        row["delta_mean_dice_excl_bg"] = (
            baseline.get("mean_dice_excl_bg_mean", 0.0) - row["mean_dice_excl_bg"]
        )
        rows.append(row)
    return rows


def save_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames: List[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved %s", path)


def format_logit_diagnostic(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    ignore_index: Optional[int],
    *,
    mode: str,
    prompt_generator: PromptGenerator,
    mask_encoder: Optional[MultiChannelMaskEncoder],
    point_encoder: Optional[ClassAwarePointEncoder],
    roughness: str,
    n_pixels_per_class: int = 3,
    seed: int = 0,
    image_name: Optional[str] = None,
) -> str:
    """Inspect K-class logits at sampled GT==c pixels for each class c.

    Runs one forward pass on the first batch (no intervention) and, for the
    first image, prints the full per-class logit vector at a handful of
    pixels per GT class. Used with ``--debug-logits`` to verify the
    'zeroing a class's logit map still keeps it the argmax winner because
    the runner-up classes are negative' hypothesis behind the zero MLP
    output ablation.
    """
    model.eval()
    if mask_encoder is not None:
        mask_encoder.eval()
    if point_encoder is not None:
        point_encoder.eval()

    batch = next(iter(dataloader))
    images = batch["image"].to(device, non_blocking=True)
    targets = batch["mask"].to(device, non_blocking=True)
    with torch.no_grad():
        logits = run_inference_for_batch(
            model, images, targets,
            mode=mode, prompt_generator=prompt_generator,
            mask_encoder=mask_encoder, point_encoder=point_encoder,
            ignore_index=ignore_index, roughness=roughness,
        )

    b = 0
    L = logits[b].cpu().numpy()           # (K, H, W)
    gt = targets[b].cpu().numpy()         # (H, W)
    K = L.shape[0]
    name = image_name or Path(batch["image_path"][b]).stem

    lines: List[str] = []
    lines.append("=" * 84)
    lines.append(f" LOGIT DIAGNOSTIC   mode={mode}   image={name}")
    lines.append("=" * 84)
    lines.append(
        "For each class c, sample pixels where GT==c and print all K logits."
    )
    lines.append(
        "Hypothesis: GT class is positive, every other class is negative, so "
        "setting the GT-class logit to 0 still leaves it the argmax winner "
        "(since 0 > every negative)."
    )
    lines.append("")

    rng = np.random.default_rng(seed)
    for c in range(K):
        valid = (gt == c)
        if ignore_index is not None:
            valid &= (gt != ignore_index)
        ys, xs = np.where(valid)
        if len(ys) == 0:
            lines.append(f"[class {c}] no pixels with GT == {c} in this image.")
            continue
        n = min(n_pixels_per_class, len(ys))
        choice = rng.choice(len(ys), size=n, replace=False)
        lines.append(f"[class {c}]  GT pixel count = {len(ys):>7d}  (sampling {n})")
        for k in choice:
            y, x = int(ys[k]), int(xs[k])
            row = L[:, y, x]
            argmax_c = int(row.argmax())
            ranks = "  ".join(f"c{cc}={row[cc]:+7.2f}" for cc in range(K))
            mark = "OK " if argmax_c == c else f"MISS(argmax=c{argmax_c}) "
            lines.append(f"  ({y:>4d},{x:>4d})  {mark} {ranks}")
        # Per-class summary across all pixels of class c in this image
        winner_at_c = L[c, ys, xs]
        runner_logits = np.delete(L[:, ys, xs], c, axis=0)  # (K-1, N)
        runner_max = runner_logits.max(axis=0) if runner_logits.size else np.array([0.0])
        lines.append(
            f"  summary over {len(ys)} GT pixels: "
            f"class-{c} logit min/mean/max = "
            f"{winner_at_c.min():+.2f}/{winner_at_c.mean():+.2f}/{winner_at_c.max():+.2f}  |  "
            f"runner-up (best non-{c}) max = {runner_max.max():+.2f}, "
            f"mean = {runner_max.mean():+.2f}"
        )
        lines.append("")
    lines.append("=" * 84)
    return "\n".join(lines)


def format_summary_text(
    ablation_name: str,
    dataset_name: str,
    mode: str,
    results: Dict[Optional[Tuple[int, ...]], Dict[str, float]],
    baseline: Dict[str, float],
    num_classes: int,
) -> str:
    """Human-readable summary of every ablation result, plus delta matrix."""
    lines: List[str] = []
    lines.append("=" * 84)
    lines.append(
        f" ABLATION: {ablation_name}    DATASET: {dataset_name}    MODE: {mode}"
    )
    lines.append("=" * 84)
    lines.append("")

    for key, agg in sorted(results.items(), key=lambda kv: (kv[0] is not None, kv[0] or ())):
        label = _group_label(key)
        miou = agg.get("mean_iou_excl_bg_mean", 0.0)
        mdice = agg.get("mean_dice_excl_bg_mean", 0.0)
        lines.append(f"[{label}]  mIoU={miou:.4f}  mDice={mdice:.4f}")
        per_class = "  ".join(
            f"C{c}={agg.get(f'class_{c}_iou_mean', 0.0):.3f}"
            for c in range(num_classes)
        )
        lines.append(f"  Per-class IoU: {per_class}")
        lines.append("")

    lines.append("-" * 84)
    lines.append(" DEGRADATION MATRIX (delta vs baseline; positive = IoU drop)")
    lines.append("-" * 84)
    header = (
        f"{'Removed':<14}"
        + "".join(f"{'C' + str(c):>8}" for c in range(num_classes))
        + f"{'mIoU':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for key, agg in sorted(results.items(), key=lambda kv: (kv[0] is not None, kv[0] or ())):
        if key is None:
            continue
        label = _group_label(key)
        deltas = "".join(
            f"{(baseline.get(f'class_{c}_iou_mean', 0.0) - agg.get(f'class_{c}_iou_mean', 0.0)):+8.3f}"
            for c in range(num_classes)
        )
        d_mean = (
            baseline.get("mean_iou_excl_bg_mean", 0.0)
            - agg.get("mean_iou_excl_bg_mean", 0.0)
        )
        lines.append(f"{label:<14}{deltas}{d_mean:+10.3f}")
    lines.append("=" * 84)
    return "\n".join(lines)


def write_run_description(
    *,
    output_dir: Path,
    ablation_name: str,
    intervention_description: str,
    dataset_name: str,
    mode: str,
    args: Any,
    dataset_cfg: Dict[str, Any],
    has_mask_encoder: bool,
    has_point_encoder: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"Ablation:  {ablation_name}",
        f"Dataset:   {dataset_name}",
        f"Mode:      {mode}",
        f"Timestamp: {_dt.datetime.now().isoformat(timespec='seconds')}",
        "",
        "Intervention:",
        f"  {intervention_description}",
        "",
        "Dataset configuration:",
        f"  test_images:        {dataset_cfg['test_images']}",
        f"  test_masks:         {dataset_cfg['test_masks']}",
        f"  checkpoint:         {dataset_cfg['checkpoint']}",
        f"  num_classes:        {dataset_cfg['num_classes']}",
        f"  img_normalization:  {dataset_cfg['img_normalization']}",
        f"  description:        {dataset_cfg['description']}",
        "",
        "Prompted-mode components loaded from checkpoint:",
        f"  MultiChannelMaskEncoder:  {has_mask_encoder}",
        f"  ClassAwarePointEncoder:   {has_point_encoder}",
        "",
        "CLI args:",
    ]
    for k, v in sorted(vars(args).items()):
        lines.append(f"  --{k.replace('_', '-')}: {v}")
    (output_dir / "run_description.txt").write_text(
        "\n".join(lines), encoding="utf-8",
    )
    logger.info("Wrote %s", output_dir / "run_description.txt")


# ---------------------------------------------------------------------------
# Shared CLI definition
# ---------------------------------------------------------------------------

def add_shared_arguments(p, *, default_dataset: str, default_mode: str) -> None:
    p.add_argument(
        "--dataset", type=str, default=default_dataset,
        choices=sorted(DATASET_REGISTRY.keys()),
        help="Toggle dataset registry entry (default keeps top-of-file constant).",
    )
    p.add_argument(
        "--modes", type=str, default=default_mode,
        help="Comma-separated subset of {auto, prompted}. Each mode gets its "
             "own output folder.",
    )
    p.add_argument(
        "--config-file", type=str,
        default="configs/sam2.1/sam2.1_hiera_b+.yaml",
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--ignore-index", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    # Prompted-mode parameters
    p.add_argument("--max-pos-points", type=int, default=3)
    p.add_argument("--max-neg-points", type=int, default=1)
    p.add_argument("--point-jitter", type=int, default=3)
    p.add_argument(
        "--roughness", type=str, default="medium",
        choices=["light", "medium", "heavy"],
    )
    # Visualisation
    p.add_argument(
        "--num-vis-samples", type=int, default=4,
        help="Number of test-set samples to render comparison figures for.",
    )
    p.add_argument(
        "--output-dir", type=Path, default=None,
        help="Base directory for output folders. Defaults to the script's directory.",
    )
    # Debugging
    p.add_argument(
        "--debug-logits", default=False, action="store_true",
        help="Before running the ablation, print the K-class logit vector at "
             "a few GT pixels per class on the first batch. Useful for "
             "verifying that non-winner classes have negative logits "
             "(see the zero-MLP-output ablation rationale).",
    )
    p.add_argument(
        "--debug-pixels-per-class", type=int, default=3,
        help="How many GT pixels per class to sample when --debug-logits is set.",
    )


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------

def run_ablation(
    *,
    args: Any,
    ablation_name: str,
    intervention_description: str,
    intervention_factory: Callable[
        [torch.nn.Module, Optional[List[int]]], ContextManager
    ],
    script_dir: Path,
) -> None:
    """Build model + dataset once, then run baseline + every token-group
    ablation across the requested modes, writing CSV / txt / figures per
    ``mode`` into ``ablation_{name}_{dataset}_{mode}/``."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
    )
    set_seed(args.seed)

    if args.dataset not in DATASET_REGISTRY:
        raise SystemExit(
            f"Unknown dataset '{args.dataset}'. Choices: {sorted(DATASET_REGISTRY)}",
        )
    dataset_cfg = DATASET_REGISTRY[args.dataset]
    num_classes: int = dataset_cfg["num_classes"]

    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ("auto", "prompted"):
            raise SystemExit(f"Unknown mode '{m}'. Allowed: auto, prompted.")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA unavailable; falling back to CPU.")
            device = torch.device("cpu")
    logger.info(
        "Device=%s | Dataset=%s | Modes=%s | num_classes=%d",
        device, args.dataset, modes, num_classes,
    )

    apply_norm, norm_mean, norm_std = resolve_normalization(
        dataset_cfg["img_normalization"],
    )

    # ── Build model ────────────────────────────────────────────────
    hydra_overrides = [
        "++model._target_=semantic_sam2.semantic_sam2_components.SAM2Semantic",
        f"++model.num_classes={num_classes}",
        "++model.num_maskmem=0",
        "++model.use_mask_input_as_output_without_sam=false",
        "++model.multimask_output_in_sam=false",
        "++model.pred_obj_scores=false",
        "++model.pred_obj_scores_mlp=false",
        "++model.fixed_no_obj_ptr=false",
    ]
    model = build_semantic_sam2(
        config_file=args.config_file,
        ckpt_path=None,
        device=str(device),
        mode="eval",
        hydra_overrides_extra=hydra_overrides,
        apply_postprocessing=False,
        use_load_checkpoint_staged_safe=False,
    )
    model.num_maskmem = 0
    model.use_mask_input_as_output_without_sam = False

    logger.info("Loading checkpoint %s", dataset_cfg["checkpoint"])
    ckpt = torch.load(
        dataset_cfg["checkpoint"], map_location=device, weights_only=False,
    )
    state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    # ── Optional prompt heads ──────────────────────────────────────
    mask_encoder: Optional[MultiChannelMaskEncoder] = None
    if "mask_encoder_state" in ckpt:
        logger.info("Loading MultiChannelMaskEncoder from checkpoint")
        mask_encoder = MultiChannelMaskEncoder(
            num_classes=num_classes, embed_dim=model.sam_prompt_embed_dim,
        ).to(device)
        mask_encoder.load_state_dict(ckpt["mask_encoder_state"])
        mask_encoder.eval()

    point_encoder: Optional[ClassAwarePointEncoder] = None
    if "class_aware_point_encoder_state" in ckpt:
        logger.info("Loading ClassAwarePointEncoder from checkpoint")
        point_encoder = ClassAwarePointEncoder(
            num_classes=num_classes, embed_dim=model.sam_prompt_embed_dim,
        ).to(device)
        point_encoder.load_state_dict(ckpt["class_aware_point_encoder_state"])
        point_encoder.eval()

    prompt_generator = PromptGenerator(
        num_classes=num_classes,
        max_positive_per_class=args.max_pos_points,
        max_negative_per_class=args.max_neg_points,
        jitter_pixels=args.point_jitter,
    )

    # ── Dataset / loader ───────────────────────────────────────────
    dataset = PairedImageMaskDataset(
        image_dir=dataset_cfg["test_images"],
        mask_dir=dataset_cfg["test_masks"],
        image_size=model.image_size,
        num_classes=num_classes,
        ignore_index=args.ignore_index,
        augment=False,
        norm_mean=norm_mean,
        norm_std=norm_std,
        apply_norm=apply_norm,
    )
    logger.info("Test dataset: %d samples", len(dataset))
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        drop_last=False,
    )

    # ── Visualisation samples ──────────────────────────────────────
    n_viz = max(0, min(args.num_vis_samples, len(dataset)))
    viz_indices = set(range(n_viz))
    viz_meta = collect_viz_metadata(dataset, viz_indices, args.ignore_index)

    # ── Ablation groups ────────────────────────────────────────────
    individual_groups: List[List[int]] = [[i] for i in range(num_classes)]
    all_group: List[int] = list(range(num_classes))
    individual_keys = {tuple(g) for g in individual_groups}
    all_key = tuple(sorted(all_group))
    ordered_groups: List[Optional[List[int]]] = (
        [None] + individual_groups + [all_group]
    )

    base_output = Path(args.output_dir) if args.output_dir else script_dir

    for mode in modes:
        run_dir = base_output / f"ablation_{ablation_name}_{args.dataset}_{mode}"
        run_dir.mkdir(parents=True, exist_ok=True)
        figures_dir = run_dir / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        write_run_description(
            output_dir=run_dir,
            ablation_name=ablation_name,
            intervention_description=intervention_description,
            dataset_name=args.dataset,
            mode=mode,
            args=args,
            dataset_cfg=dataset_cfg,
            has_mask_encoder=mask_encoder is not None,
            has_point_encoder=point_encoder is not None,
        )

        if getattr(args, "debug_logits", False):
            diag = format_logit_diagnostic(
                model=model,
                dataloader=loader,
                device=device,
                num_classes=num_classes,
                ignore_index=args.ignore_index,
                mode=mode,
                prompt_generator=prompt_generator,
                mask_encoder=mask_encoder,
                point_encoder=point_encoder,
                roughness=args.roughness,
                n_pixels_per_class=getattr(args, "debug_pixels_per_class", 3),
                seed=args.seed,
            )
            print(diag)
            (run_dir / "logit_diagnostic.txt").write_text(diag, encoding="utf-8")
            logger.info("Wrote %s", run_dir / "logit_diagnostic.txt")

        results: Dict[Optional[Tuple[int, ...]], Dict[str, float]] = {}
        viz_preds_by_group: Dict[
            Optional[Tuple[int, ...]], Dict[int, np.ndarray]
        ] = {}

        for group in ordered_groups:
            key = None if group is None else tuple(sorted(group))
            label = _group_label(key)
            desc = f"[{ablation_name}|{args.dataset}|{mode}] {label}"
            logger.info("Running %s", desc)
            agg, _, viz_preds = evaluate_dataloader(
                model=model,
                dataloader=loader,
                device=device,
                num_classes=num_classes,
                ignore_index=args.ignore_index,
                mode=mode,
                prompt_generator=prompt_generator,
                mask_encoder=mask_encoder,
                point_encoder=point_encoder,
                roughness=args.roughness,
                intervention_cm=intervention_factory(model, group),
                viz_indices=viz_indices,
                progress_desc=desc,
            )
            results[key] = agg
            viz_preds_by_group[key] = viz_preds

        baseline = results[None]

        individual_results: Dict[Optional[Tuple[int, ...]], Dict[str, float]] = {
            None: baseline,
        }
        all_results: Dict[Optional[Tuple[int, ...]], Dict[str, float]] = {
            None: baseline,
        }
        for key, agg in results.items():
            if key is None:
                continue
            if key in individual_keys:
                individual_results[key] = agg
            if key == all_key:
                all_results[key] = agg

        save_csv(
            build_rows(individual_results, baseline, num_classes),
            run_dir / "individual_token_ablation.csv",
        )
        save_csv(
            build_rows(all_results, baseline, num_classes),
            run_dir / "all_token_ablation.csv",
        )

        summary_text = format_summary_text(
            ablation_name, args.dataset, mode,
            results, baseline, num_classes,
        )
        (run_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
        print(summary_text)
        logger.info("Wrote %s", run_dir / "summary.txt")

        # Figures
        for viz_idx in sorted(viz_indices):
            meta = viz_meta[viz_idx]
            predictions: List[Tuple[str, np.ndarray]] = []
            for group in ordered_groups:
                key = None if group is None else tuple(sorted(group))
                pred = viz_preds_by_group[key].get(viz_idx)
                if pred is None:
                    continue
                predictions.append((_group_label(key), pred))
            save_per_sample_figure(
                sample_name=meta["name"],
                disp_img=meta["disp_img"],
                gt_np=meta["gt"],
                predictions_by_label=predictions,
                ignore_mask=meta["ignore_mask"],
                output_path=figures_dir / f"sample_{viz_idx:03d}.png",
                fig_title_prefix=f"[{ablation_name} | {args.dataset} | {mode}]",
            )

        logger.info("Run outputs saved to %s", run_dir)
