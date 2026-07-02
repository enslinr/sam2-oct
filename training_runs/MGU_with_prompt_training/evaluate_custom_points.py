#!/usr/bin/env python3
"""
Run Semantic SAM2 on a single image using user-defined point prompts.

Workflow:
  1. Load one image (and optionally its GT mask for comparison).
  2. Load user-specified point prompts — each point has:
       - (x, y) coordinates in the *original* image pixel space
       - class id (the segmentation label the point applies to)
       - sign: +1 (positive — point IS this class) or
                -1 (negative — point is NOT this class)
  3. Run automatic inference (no prompts) and prompted inference
     (points-only).
  4. Save a side-by-side figure with input / GT / auto / points / prompted.

Note on class-aware points:
    If the checkpoint includes a ``class_aware_point_encoder_state`` (i.e.
    the model was retrained with the ClassAwarePointEncoder), per-point
    class ids are passed through to a per-(class, polarity) bias lookup
    on top of SAM2's positional encoding — points become genuinely class-
    aware. Otherwise the prompt encoder falls back to vanilla SAM2's
    class-agnostic pos/neg embedding and the per-point class id is used
    only as visualisation metadata (the model infers class from spatial
    location alone).

Points may be specified via a JSON file (--points-file) and/or inline on
the command line (--point "x,y,class,sign", repeatable).

Example points JSON:
    [
      {"x": 512, "y": 380, "class": 1, "sign": 1},
      {"x": 600, "y": 400, "class": 2, "sign": 1},
      {"x": 700, "y": 200, "class": 3, "sign": -1}
    ]

Usage:
    python evaluate_custom_points.py \
        --image path/to/image.png \
        --points-file path/to/points.json \
        --checkpoint /path/to/sam2-oct/checkpoints/trained_checkpoints/MGU_prompt_training_last.pt /
        --output-dir results/custom_points_eval
"""
from pathlib import Path

import argparse
import json
import logging
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from setup_imports import root_dir  # noqa: F401 — sets up sys.path
from semantic_sam2.build_semantic_sam2 import build_semantic_sam2

from train_sam2_with_prompt_training import (
    encode_image,
    decode_with_prompts,
    resolve_normalization,
)
from evaluate_prompted import (
    CLASS_COLORS_HEX,
    class_index_to_rgb,
    overlay_mask,
    hex_to_rgb,
)
from evaluate_custom_rough_mask import (
    preprocess_image,
    preprocess_mask,
)
from class_aware_point_encoder import ClassAwarePointEncoder

logger = logging.getLogger(__name__)


# ── Point loading ─────────────────────────────────────────────────────


def load_points(
    points_file: Optional[Path],
    inline: Optional[List[str]],
) -> List[dict]:
    """Load point prompts from a JSON file and/or inline CLI strings.

    Each entry returned is a dict with keys: x, y, class (int), sign (+1/-1).
    The JSON file may be a top-level list of points or an object of the form
    ``{"points": [...]}``.
    """
    points: List[dict] = []

    if points_file is not None and str(points_file) != "" and points_file.exists():
        with open(points_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("points", [])
        for p in data:
            points.append({
                "x": float(p["x"]),
                "y": float(p["y"]),
                "class": int(p["class"]),
                "sign": int(p["sign"]),
            })
    elif points_file is not None and str(points_file) != "":
        logger.info("Points file %s not found — only inline points (if any) will be used.", points_file)

    if inline:
        for s in inline:
            parts = [t.strip() for t in s.split(",")]
            if len(parts) != 4:
                raise ValueError(
                    f"Inline point '{s}' must have format 'x,y,class,sign'."
                )
            points.append({
                "x": float(parts[0]),
                "y": float(parts[1]),
                "class": int(parts[2]),
                "sign": int(parts[3]),
            })

    return points


# ── Coordinate transforms ─────────────────────────────────────────────


def transform_point_xy(
    x: float,
    y: float,
    orig_h: int,
    orig_w: int,
    target: int,
    aspect_pad: bool,
    pad_only: bool,
) -> Tuple[float, float]:
    """Map (x, y) from original image space to model-input space.

    Mirrors the image preprocessing in :func:`preprocess_image`:
      - aspect_pad: scale-to-fit-longest then center-pad.
      - pad_only:   center-pad without scaling.
      - default:    plain resize to (target, target).
    """
    if aspect_pad:
        scale = target / max(orig_h, orig_w)
        new_h = int(round(orig_h * scale))
        new_w = int(round(orig_w * scale))
        top = (target - new_h) // 2
        left = (target - new_w) // 2
        return x * scale + left, y * scale + top
    if pad_only:
        top = (target - orig_h) // 2
        left = (target - orig_w) // 2
        return x + left, y + top
    return x * target / orig_w, y * target / orig_h


def points_to_tensors(
    points: List[dict],
    orig_h: int,
    orig_w: int,
    target: int,
    aspect_pad: bool,
    pad_only: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    """Build SAM2 point inputs and matching display arrays.

    Returns:
        coords_tensor:    (1, N, 2) float32 in model-input pixel space.
        labels_tensor:    (1, N) int32 — 1 positive, 0 negative, -1 padding.
        class_ids_tensor: (1, N) int32 — class index per point; -1 padding.
                          Used by :class:`ClassAwarePointEncoder` (when the
                          checkpoint provides one) to look up per-(class,
                          polarity) bias vectors.
        disp_xy:    (M, 2) float32 in model-input space (real points only).
        disp_class: (M,) int — class id per point (for colour).
        disp_sign:  (M,) int — +1 / -1 per point (for marker shape).
    """
    if len(points) == 0:
        coords_tensor = torch.zeros(1, 1, 2, dtype=torch.float32, device=device)
        labels_tensor = -torch.ones(1, 1, dtype=torch.int32, device=device)
        class_ids_tensor = -torch.ones(1, 1, dtype=torch.int32, device=device)
        empty_xy = np.zeros((0, 2), dtype=np.float32)
        empty_int = np.zeros((0,), dtype=np.int64)
        return coords_tensor, labels_tensor, class_ids_tensor, empty_xy, empty_int, empty_int

    xs: List[float] = []
    ys: List[float] = []
    labels: List[int] = []
    classes: List[int] = []
    signs: List[int] = []
    for p in points:
        nx, ny = transform_point_xy(
            p["x"], p["y"], orig_h, orig_w, target, aspect_pad, pad_only
        )
        xs.append(nx)
        ys.append(ny)
        labels.append(1 if p["sign"] > 0 else 0)
        classes.append(p["class"])
        signs.append(1 if p["sign"] > 0 else -1)

    coords_np = np.stack(
        [np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)], axis=1
    )
    coords_tensor = torch.from_numpy(coords_np[None]).to(device)
    labels_tensor = torch.tensor([labels], dtype=torch.int32, device=device)
    class_ids_tensor = torch.tensor([classes], dtype=torch.int32, device=device)

    disp_xy = coords_np
    disp_class = np.array(classes, dtype=np.int64)
    disp_sign = np.array(signs, dtype=np.int64)
    return coords_tensor, labels_tensor, class_ids_tensor, disp_xy, disp_class, disp_sign


def draw_classed_points(
    ax,
    coords: np.ndarray,
    classes: np.ndarray,
    signs: np.ndarray,
    palette: List[str],
    marker_size: int = 60,
) -> None:
    """Draw points coloured by class; marker shape encodes positive/negative.

    Positive points → filled circle. Negative points → filled X.
    """
    for i in range(len(coords)):
        x, y = float(coords[i, 0]), float(coords[i, 1])
        cls = int(classes[i])
        col = hex_to_rgb(palette[cls % len(palette)])
        marker = "o" if signs[i] > 0 else "X"
        ax.scatter(
            x, y, c=[col], marker=marker, s=marker_size,
            edgecolors="black", linewidths=1.0, zorder=5,
        )


def points_legend(
    ax,
    classes: np.ndarray,
    palette: List[str],
) -> None:
    """Add a tiny legend showing each unique class used by the points."""
    if len(classes) == 0:
        return
    unique = sorted(set(int(c) for c in classes))
    handles = []
    for c in unique:
        col = hex_to_rgb(palette[c % len(palette)])
        handles.append(
            plt.Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=col, markeredgecolor="black",
                       markersize=8, label=f"class {c}")
        )
    handles.append(plt.Line2D([0], [0], marker="o", color="w",
                              markerfacecolor="white", markeredgecolor="black",
                              markersize=8, label="● = positive"))
    handles.append(plt.Line2D([0], [0], marker="X", color="w",
                              markerfacecolor="white", markeredgecolor="black",
                              markersize=8, label="✕ = negative"))
    ax.legend(handles=handles, loc="upper right", fontsize=6,
              framealpha=0.7, handlelength=1.0, borderpad=0.3)


# ── Argparse ──────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Semantic SAM2 on one image with user-defined point prompts."
    )
    p.add_argument("--image", type=Path,
                   default=Path("/path/to/datasets/OCT/2_processed_data/Glaucoma (Disease)/test/img_unchanged/1_L_01.png"),
                   help="Path to the input image.")
    p.add_argument("--points-file", type=Path,
                   default=Path("/path/to/sam2-oct/training_runs/MGU_with_prompt_training/prompts/1_L_01.json"),
                   help="JSON file with point prompts (list of {x, y, class, sign}). "
                        "Pass '' to skip and use only --point inline entries.")
    p.add_argument("--point", action="append", default=None,
                   help="Inline point as 'x,y,class,sign'. Repeatable. "
                        "Combined with --points-file if both are given.")
    p.add_argument("--gt-mask", type=Path,
                   default=Path("/path/to/datasets/OCT/2_processed_data/Glaucoma (Disease)/test/mask_unchanged/1_L_01.png"),
                   help="Optional GT mask for comparison (label PNG). Pass '' to skip.")

    p.add_argument("--checkpoint", type=Path,
                   default=Path("/path/to/sam2-oct/checkpoints/trained_checkpoints/MGU_prompt_training_last_v2.pt"))
    p.add_argument("--config-file", type=str,
                   default="configs/sam2.1/sam2.1_hiera_b+.yaml")
    p.add_argument("--num-classes", type=int, default=11)
    p.add_argument("--ignore-index", type=int, default=-1)
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--img-normalization", type=str, default="imagenet",
                   choices=["none", "imagenet", "healthy"])
    p.add_argument("--pad-only", action="store_true", default=False)
    p.add_argument("--center-pad", action="store_true", default=False)
    p.add_argument("--aspect-pad", action="store_true", default=False)
    p.add_argument("--hist-equalize", action="store_true", default=False)

    p.add_argument("--output-dir", type=Path,
                   default=Path("training_runs/MGU_with_prompt_training/results/custom_eval"))
    return p.parse_args()


def _per_class_iou(pred: np.ndarray, gt: np.ndarray, n_cls: int, ign: Optional[int]) -> dict:
    ious = {}
    for c in range(n_cls):
        gt_c = gt == c
        pred_c = pred == c
        if ign is not None:
            valid = gt != ign
            gt_c &= valid
            pred_c &= valid
        inter = (gt_c & pred_c).sum()
        union = (gt_c | pred_c).sum()
        ious[c] = float(inter) / max(float(union), 1)
    return ious


# ── Main ──────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA unavailable, falling back to CPU.")
        device = torch.device("cpu")

    args.output_dir.mkdir(parents=True, exist_ok=True)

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

    logger.info("Loading checkpoint from %s", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    # ── ClassAwarePointEncoder (if saved in checkpoint) ───────────
    class_aware_point_encoder = None
    if "class_aware_point_encoder_state" in ckpt:
        logger.info(
            "Found class_aware_point_encoder_state in checkpoint — "
            "loading ClassAwarePointEncoder; per-point class ids will be used."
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
            "will use vanilla SAM2 class-agnostic encoding (per-point class "
            "ids treated as visualisation metadata only)."
        )

    # ── Original image dims (needed for point coordinate transform) ─
    with Image.open(args.image) as im:
        orig_w, orig_h = im.size

    # ── Preprocess image ──────────────────────────────────────────
    image_tensor, unnorm = preprocess_image(
        args.image,
        model.image_size,
        args.hist_equalize,
        args.aspect_pad,
        args.pad_only,
        args.center_pad,
        apply_norm,
        norm_mean,
        norm_std,
    )
    image_tensor = image_tensor.unsqueeze(0).to(device)

    # ── Load point prompts ────────────────────────────────────────
    points = load_points(args.points_file, args.point)
    n_pos = sum(1 for p in points if p["sign"] > 0)
    n_neg = len(points) - n_pos
    logger.info("Loaded %d point prompts (%d positive, %d negative)",
                len(points), n_pos, n_neg)

    coords_t, labels_t, class_ids_t, disp_xy, disp_class, disp_sign = points_to_tensors(
        points,
        orig_h=orig_h,
        orig_w=orig_w,
        target=model.image_size,
        aspect_pad=args.aspect_pad,
        pad_only=args.pad_only,
        device=device,
    )
    point_inputs = (
        {
            "point_coords": coords_t,
            "point_labels": labels_t,
            "point_class_ids": class_ids_t,
        }
        if len(points) > 0 else None
    )

    # ── GT mask (optional) ────────────────────────────────────────
    gt_label = None
    gt_path = args.gt_mask
    if gt_path is not None and str(gt_path) != "" and gt_path.exists():
        gt_label = preprocess_mask(
            gt_path,
            model.image_size,
            args.aspect_pad,
            args.pad_only,
            args.center_pad,
            False,
            CLASS_COLORS_HEX,
        )
    elif gt_path is not None and str(gt_path) != "":
        logger.info("GT mask %s not found — skipping GT comparison.", gt_path)

    # ── Inference ─────────────────────────────────────────────────
    with torch.no_grad():
        backbone_features, high_res_features = encode_image(model, image_tensor)

        auto_logits = decode_with_prompts(model, backbone_features, high_res_features)
        auto_pred = auto_logits.argmax(dim=1)[0].cpu().numpy()

        prompted_logits = decode_with_prompts(
            model, backbone_features, high_res_features,
            point_inputs=point_inputs, dense_embeddings_override=None,
            class_aware_point_encoder=class_aware_point_encoder,
        )
        prompted_pred = prompted_logits.argmax(dim=1)[0].cpu().numpy()

    # ── Metrics (if GT provided) ──────────────────────────────────
    auto_miou = prompted_miou = None
    if gt_label is not None:
        auto_ious = _per_class_iou(auto_pred, gt_label, args.num_classes, args.ignore_index)
        prompted_ious = _per_class_iou(prompted_pred, gt_label, args.num_classes, args.ignore_index)
        auto_miou = float(np.mean(list(auto_ious.values())))
        prompted_miou = float(np.mean(list(prompted_ious.values())))
        logger.info("Auto mIoU: %.4f | Prompted mIoU: %.4f | Δ %+.4f",
                    auto_miou, prompted_miou, prompted_miou - auto_miou)

    # ── Visualise ─────────────────────────────────────────────────
    disp_img = unnorm.permute(1, 2, 0).cpu().numpy().clip(0, 1)
    palette = CLASS_COLORS_HEX

    panels = ["Input"]
    if gt_label is not None:
        panels.append("Ground Truth")
    panels.append("Auto" + (f" (mIoU {auto_miou:.3f})" if auto_miou is not None else ""))
    panels.append(f"Point Prompts ({len(points)})")
    prompted_title = "Prompted"
    if prompted_miou is not None:
        prompted_title += f" (mIoU {prompted_miou:.3f}, {prompted_miou - auto_miou:+.3f})"
    panels.append(prompted_title)

    n_cols = len(panels)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.2 * n_cols, 4.2))
    for ax in axes:
        ax.axis("off")

    col = 0
    axes[col].imshow(disp_img)
    axes[col].set_title(panels[col], fontsize=10)
    col += 1

    if gt_label is not None:
        ignore_mask = (gt_label == args.ignore_index) if args.ignore_index is not None else None
        gt_rgb = class_index_to_rgb(gt_label, palette)
        axes[col].imshow(overlay_mask(disp_img, gt_rgb, alpha=0.5, ignore_mask=ignore_mask))
        axes[col].set_title(panels[col], fontsize=10)
        col += 1

    auto_rgb = class_index_to_rgb(auto_pred, palette)
    axes[col].imshow(overlay_mask(disp_img, auto_rgb, alpha=0.5))
    axes[col].set_title(panels[col], fontsize=10)
    col += 1

    axes[col].imshow(disp_img)
    draw_classed_points(axes[col], disp_xy, disp_class, disp_sign, palette,
                        marker_size=60)
    points_legend(axes[col], disp_class, palette)
    axes[col].set_title(panels[col], fontsize=10)
    col += 1

    prompted_rgb = class_index_to_rgb(prompted_pred, palette)
    axes[col].imshow(overlay_mask(disp_img, prompted_rgb, alpha=0.5))
    axes[col].set_title(panels[col], fontsize=10)

    sample_name = args.image.stem
    fig.suptitle(sample_name, fontsize=11, y=1.01)
    fig.tight_layout()
    out_path = args.output_dir / f"{sample_name}_custom_points.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Save prompted prediction as a label PNG for downstream use.
    pred_path = args.output_dir / f"{sample_name}_points_prompted_pred.png"
    Image.fromarray(prompted_pred.astype(np.uint8)).save(pred_path)

    logger.info("Figure saved to %s", out_path)
    logger.info("Prompted prediction saved to %s", pred_path)


if __name__ == "__main__":
    main()
