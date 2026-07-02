#!/usr/bin/env python3
"""
Run Semantic SAM2 on a single image using a hand-drawn rough mask as the prompt.

Workflow:
  1. Load one image (and optionally its GT mask for comparison).
  2. Load a user-drawn rough mask — either a label PNG (pixel = class index)
     or a CVAT-style colour PNG (matched against the class palette).
  3. Run automatic inference (no prompts) and prompted inference
     (rough-mask-only; points optional).
  4. Save a side-by-side figure with input / GT / auto / rough prompt / prompted.

Usage (rough mask only):
    python evaluate_custom_rough_mask.py \
        --image path/to/image.png \
        --rough-mask path/to/rough.png \
        --checkpoint /path/to/sam2-oct/checkpoints/trained_checkpoints/MGU_prompt_training_last.pt /
        --output-dir results/custom_eval

Pass --from-color if the rough mask is a colour PNG exported from CVAT that
uses the class palette. Pass --gt-mask to include GT + mIoU in the figure.
"""
from pathlib import Path

import argparse
import logging
from typing import List, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps

from setup_imports import root_dir  # noqa: F401 — sets up sys.path
from semantic_sam2.build_semantic_sam2 import build_semantic_sam2

from train_sam2_with_prompt_training import (
    encode_image,
    decode_with_prompts,
    resolve_normalization,
)
from multi_channel_mask_encoder import MultiChannelMaskEncoder
from evaluate_prompted import (
    CLASS_COLORS_HEX,
    class_index_to_rgb,
    overlay_mask,
    draw_rough_masks,
    draw_points,
)

logger = logging.getLogger(__name__)

# Palette for user-drawn prompt PNGs.
# Exact black (#000000) is reserved for "no prompt" — pixels that don't
# contribute to any class channel. Background (class 0) is remapped to a
# distinct gray so a faint gray fill (e.g. RGB 18,18,19) maps to class 0
# via nearest-palette match rather than being swallowed by "no prompt".
PROMPT_PALETTE: List[str] = ["#808080"] + CLASS_COLORS_HEX[1:]


# ── Preprocessing ─────────────────────────────────────────────────────


def _aspect_pad(arr: np.ndarray, target: int, is_mask: bool) -> np.ndarray:
    h, w = arr.shape[:2]
    scale = target / max(h, w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    pil = Image.fromarray(arr)
    resample = Image.NEAREST if is_mask else Image.BILINEAR
    resized = np.array(pil.resize((new_w, new_h), resample=resample))
    if resized.ndim == 2:
        out = np.zeros((target, target), dtype=resized.dtype)
    else:
        out = np.zeros((target, target, resized.shape[2]), dtype=resized.dtype)
    top = (target - new_h) // 2
    left = (target - new_w) // 2
    out[top:top + new_h, left:left + new_w] = resized
    return out


def _center_pad(arr: np.ndarray, target: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if h > target or w > target:
        raise ValueError(f"Pad-only mode requires dims <= {target}, got ({h}, {w}).")
    top, left = (target - h) // 2, (target - w) // 2
    if arr.ndim == 2:
        out = np.zeros((target, target), dtype=arr.dtype)
    else:
        out = np.zeros((target, target, arr.shape[2]), dtype=arr.dtype)
    out[top:top + h, left:left + w] = arr
    return out


def _resize(arr: np.ndarray, target: int, is_mask: bool) -> np.ndarray:
    pil = Image.fromarray(arr)
    resample = Image.NEAREST if is_mask else Image.BILINEAR
    return np.array(pil.resize((target, target), resample=resample))


def preprocess_image(
    image_path: Path,
    image_size: int,
    hist_equalize: bool,
    aspect_pad: bool,
    pad_only: bool,
    center_pad: bool,
    apply_norm: bool,
    norm_mean: Tuple[float, float, float],
    norm_std: Tuple[float, float, float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    image = Image.open(image_path).convert("RGB")
    if hist_equalize:
        image = ImageOps.equalize(image)
    image_np = np.array(image)

    if aspect_pad:
        image_np = _aspect_pad(image_np, image_size, is_mask=False)
    elif pad_only:
        if center_pad:
            image_np = _center_pad(image_np, image_size)
        else:
            image_np = _center_pad(image_np, image_size) if center_pad else _center_pad(image_np, image_size)
    else:
        image_np = _resize(image_np, image_size, is_mask=False)

    unnorm = TF.to_tensor(Image.fromarray(image_np))
    if apply_norm:
        tensor = TF.normalize(unnorm, norm_mean, norm_std)
    else:
        tensor = unnorm
    return tensor, unnorm


def preprocess_mask(
    mask_path: Path,
    image_size: int,
    aspect_pad: bool,
    pad_only: bool,
    center_pad: bool,
    from_color: bool,
    palette: List[str],
) -> np.ndarray:
    """Return an (H, W) int64 label array sized to image_size×image_size.

    Pixel value -1 means "no prompt" (only produced by --from-color decoding).
    """
    mask_img = Image.open(mask_path)
    if from_color:
        rgb = np.array(mask_img.convert("RGB"), dtype=np.uint8)
        label = _rgb_to_label(rgb, palette)
    else:
        arr = np.array(mask_img)
        if arr.ndim == 3:
            arr = arr[..., 0]
        label = arr.astype(np.int64)

    # Shift so -1 ("no prompt") survives uint8 resizing, then shift back.
    shifted = (label + 1).astype(np.uint8)
    if aspect_pad:
        shifted = _aspect_pad(shifted, image_size, is_mask=True)
    elif pad_only:
        shifted = _center_pad(shifted, image_size)
    else:
        shifted = _resize(shifted, image_size, is_mask=True)
    return shifted.astype(np.int64) - 1


GRAY_SATURATION_TOL = 15  # max(RGB) - min(RGB) below this counts as gray


def _rgb_to_label(rgb: np.ndarray, palette: List[str]) -> np.ndarray:
    """Map RGB pixels to class indices.

    Classification order (first match wins):
      1. Exact black (0, 0, 0) → -1 ("no prompt").
      2. Near-gray (max(RGB) - min(RGB) <= GRAY_SATURATION_TOL) → class 0
         (background). This catches any gray brightness — faint (18,18,19),
         mid (128,128,128), or light (220,220,220) — since nearest-palette
         match alone sends light grays toward the pale-green class colour.
      3. Otherwise, nearest palette entry by L2 in RGB, excluding slot 0
         (the gray background slot) so chromatic pixels can't be pulled
         toward gray.
    """
    H, W, _ = rgb.shape
    palette_rgb = np.array(
        [tuple(int(c * 255) for c in mcolors.to_rgb(h)) for h in palette],
        dtype=np.int32,
    )
    flat = rgb.reshape(-1, 3).astype(np.int32)

    # Nearest non-background palette entry (slot 0 is reserved for gray).
    chromatic = palette_rgb[1:]
    diff = flat[:, None, :] - chromatic[None, :, :]
    d2 = (diff ** 2).sum(axis=2)
    label = (d2.argmin(axis=1) + 1).astype(np.int64)

    saturation = flat.max(axis=1) - flat.min(axis=1)
    is_gray = saturation <= GRAY_SATURATION_TOL
    label[is_gray] = 0

    exact_black = (flat == 0).all(axis=1)
    label[exact_black] = -1
    return label.reshape(H, W)


# ── Rough mask tensor ─────────────────────────────────────────────────


def label_to_rough_channels(
    label: np.ndarray,
    num_classes: int,
    skip_background: bool,
) -> torch.Tensor:
    """Convert (H, W) label array to (1, num_classes, H, W) float32 binary channels."""
    H, W = label.shape
    channels = np.zeros((num_classes, H, W), dtype=np.float32)
    for c in range(num_classes):
        if skip_background and c == 0:
            continue
        channels[c] = (label == c).astype(np.float32)
    return torch.from_numpy(channels).unsqueeze(0)


# ── Main ──────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Semantic SAM2 on one image with a user-drawn rough mask."
    )
    p.add_argument("--image", type=Path,
                   default=Path("/path/to/datasets/OCT/2_processed_data/Glaucoma (Disease)/test/img_unchanged/1_L_01.png"),
                   help="Path to the input image.")
    p.add_argument("--rough-mask", type=Path,
                   default=Path("/path/to/sam2-oct/training_runs/MGU_with_prompt_training/prompts/1_L_01.png"),
                   help="User-drawn rough mask (label PNG, or colour PNG with --from-color).")
    p.add_argument("--gt-mask", type=Path,
                   default=Path("/path/to/datasets/OCT/2_processed_data/Glaucoma (Disease)/test/mask_unchanged/1_L_01.png"),
                   help="Optional GT mask for comparison (label PNG). Pass '' to skip.")
    p.add_argument("--from-color", action="store_true", default=True,
                   help="Rough mask is a colour PNG; near-black = no prompt, "
                        "gray = background, red = class 1, etc.")
    p.add_argument("--from-label", dest="from_color", action="store_false",
                   help="Rough mask is a raw label PNG (pixel value = class index).")
    p.add_argument("--skip-background", action="store_true", default=False,
                   help="Force channel 0 (background) empty, even if the user painted gray.")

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

    if "mask_encoder_state" not in ckpt:
        raise SystemExit(
            "Checkpoint is missing 'mask_encoder_state' — this script requires a "
            "model trained with --enable-prompted-training."
        )
    encoder = MultiChannelMaskEncoder(
        num_classes=args.num_classes,
        embed_dim=model.sam_prompt_embed_dim,
    ).to(device)
    encoder.load_state_dict(ckpt["mask_encoder_state"])
    encoder.eval()

    # ── Preprocess inputs ─────────────────────────────────────────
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

    rough_label = preprocess_mask(
        args.rough_mask,
        model.image_size,
        args.aspect_pad,
        args.pad_only,
        args.center_pad,
        args.from_color,
        PROMPT_PALETTE,
    )
    rough_tensor = label_to_rough_channels(
        rough_label, args.num_classes, args.skip_background
    ).to(device)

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

        rough_256 = F.interpolate(
            rough_tensor, size=(256, 256), mode="bilinear", align_corners=False
        )
        dense_override = encoder(rough_256)
        prompted_logits = decode_with_prompts(
            model, backbone_features, high_res_features,
            point_inputs=None, dense_embeddings_override=dense_override,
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
        panels.append(f"Ground Truth")
    panels.append(f"Auto" + (f" (mIoU {auto_miou:.3f})" if auto_miou is not None else ""))
    panels.append("Rough Prompt")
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
    draw_rough_masks(axes[col], rough_tensor[0].cpu().numpy(), palette, alpha=0.45)
    axes[col].set_title(panels[col], fontsize=10)
    col += 1

    prompted_rgb = class_index_to_rgb(prompted_pred, palette)
    axes[col].imshow(overlay_mask(disp_img, prompted_rgb, alpha=0.5))
    axes[col].set_title(panels[col], fontsize=10)

    sample_name = args.image.stem
    fig.suptitle(sample_name, fontsize=11, y=1.01)
    fig.tight_layout()
    out_path = args.output_dir / f"{sample_name}_custom.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Save prompted prediction as a label PNG for downstream use.
    pred_path = args.output_dir / f"{sample_name}_prompted_pred.png"
    Image.fromarray(prompted_pred.astype(np.uint8)).save(pred_path)

    logger.info("Figure saved to %s", out_path)
    logger.info("Prompted prediction saved to %s", pred_path)


if __name__ == "__main__":
    main()
