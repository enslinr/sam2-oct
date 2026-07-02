#!/usr/bin/env python3
"""

NOT CHECKED OR USED YET



Category A: Zero-shot base SAM2 inference with memory on volumetric OCT data.

Uses the pre-trained SAM2 video predictor (with trained memory encoder/attention
from SA-V video data) to propagate segmentation across ordered B-scans.

For K-class semantic segmentation, each non-background class is treated as a
separate tracked object. One annotated slice provides the conditioning masks,
and the model propagates predictions forward and backward using its memory bank.

Prerequisites:
    Run prepare_volume_directories.py first to create per-volume directories.

Usage:
    python inference_base_sam2_memory.py --dataset OCTA500 --split test
    python inference_base_sam2_memory.py --dataset DME --split test --cond-position middle
    python inference_base_sam2_memory.py --dataset OCTA500 --split test --cond-position first --num-cond-frames 3
"""
from pathlib import Path
import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from setup_imports import root_dir
from sam2.build_sam import build_sam2_video_predictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RUN_ON_WITS_CLUSTER = False

if RUN_ON_WITS_CLUSTER:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")
    VOLUME_ROOT = Path("/path/to/datasets/OCT/2_processed_data/volume_dirs")
    CHECKPOINT_PATH = "/path/to/sam2-oct/checkpoints/sam2.1_hiera_base_plus.pt"
else:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")
    VOLUME_ROOT = Path("/path/to/datasets/OCT/2_processed_data/volume_dirs")
    CHECKPOINT_PATH = str(root_dir / "checkpoints" / "sam2.1_hiera_base_plus.pt")

MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"

DATASET_CONFIGS = {
    "OCTA500": {"num_classes": 6, "ignore_index": 255},
    "DME": {"num_classes": 9, "ignore_index": 255},
}

# Distinct colors for up to 10 classes (index 0 = background = black)
CLASS_COLORS = np.array([
    [0,   0,   0],    # 0: background
    [255, 0,   0],    # 1: red
    [0,   255, 0],    # 2: green
    [0,   0,   255],  # 3: blue
    [255, 255, 0],    # 4: yellow
    [255, 0,   255],  # 5: magenta
    [0,   255, 255],  # 6: cyan
    [255, 128, 0],    # 7: orange
    [128, 0,   255],  # 8: purple
    [0,   128, 128],  # 9: teal
], dtype=np.uint8)


def load_mask(mask_path: Path) -> np.ndarray:
    """Load a mask PNG as a numpy array of class indices."""
    mask = np.array(Image.open(mask_path))
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(np.uint8)


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a class-index mask [H,W] to an RGB image [H,W,3]."""
    rgb = CLASS_COLORS[np.clip(mask, 0, len(CLASS_COLORS) - 1)]
    return rgb


def compute_metrics(pred: np.ndarray, gt: np.ndarray, num_classes: int, ignore_index: int = 255) -> dict:
    """Compute per-class IoU and Dice between pred and gt masks."""
    valid = gt != ignore_index
    pred_v = pred[valid]
    gt_v = gt[valid]
    per_class = {}
    ious, dices = [], []
    for c in range(num_classes):
        p = pred_v == c
        g = gt_v == c
        intersection = (p & g).sum()
        union = (p | g).sum()
        iou = float(intersection / union) if union > 0 else float("nan")
        dice = float(2 * intersection / (p.sum() + g.sum())) if (p.sum() + g.sum()) > 0 else float("nan")
        per_class[c] = {"iou": iou, "dice": dice}
        if not np.isnan(iou):
            ious.append(iou)
            dices.append(dice)
    return {
        "per_class": per_class,
        "mean_iou": float(np.mean(ious)) if ious else float("nan"),
        "mean_dice": float(np.mean(dices)) if dices else float("nan"),
    }


def select_conditioning_frames(
    num_frames: int,
    position: str = "middle",
    num_cond_frames: int = 1,
) -> list:
    """
    Select which frames to use as conditioning frames (with GT annotations).

    Args:
        num_frames: Total number of frames in the volume.
        position: "first", "middle", "last", or "evenly_spaced".
        num_cond_frames: Number of conditioning frames.

    Returns:
        List of frame indices to use as conditioning frames.
    """
    if num_cond_frames >= num_frames:
        return list(range(num_frames))

    if num_cond_frames == 1:
        if position == "first":
            return [0]
        elif position == "last":
            return [num_frames - 1]
        elif position == "middle":
            return [num_frames // 2]
        elif position == "evenly_spaced":
            return [num_frames // 2]
        else:
            raise ValueError(f"Unknown position: {position}")
    else:
        # Evenly space the conditioning frames
        if num_cond_frames == 2:
            return [0, num_frames - 1]
        indices = np.linspace(0, num_frames - 1, num_cond_frames, dtype=int).tolist()
        return indices


def compose_semantic_mask(
    video_res_masks: torch.Tensor,
    obj_ids: list,
    height: int,
    width: int,
) -> np.ndarray:
    """
    Compose per-object binary mask logits into a single semantic segmentation map.

    Args:
        video_res_masks: [num_objects, 1, H, W] mask logits.
        obj_ids: List of object IDs (= class indices, 1-indexed).
        height: Output height.
        width: Output width.

    Returns:
        Semantic mask [H, W] with class indices.
    """
    # video_res_masks shape: [num_objects, 1, H, W]
    logits = video_res_masks.squeeze(1)  # [num_objects, H, W]

    # Create full logit tensor including background
    max_class = max(obj_ids) + 1
    full_logits = torch.full(
        (max_class, logits.shape[-2], logits.shape[-1]),
        fill_value=-1e6,
        device=logits.device,
    )
    # Background gets a small positive logit where no other class is confident
    full_logits[0] = 0.0

    for idx, obj_id in enumerate(obj_ids):
        full_logits[obj_id] = logits[idx]

    # Argmax to get semantic labels
    semantic = full_logits.argmax(dim=0).cpu().numpy().astype(np.uint8)

    # Resize if needed
    if semantic.shape[0] != height or semantic.shape[1] != width:
        semantic = np.array(
            Image.fromarray(semantic).resize((width, height), Image.NEAREST)
        )

    return semantic


def run_volume(
    predictor,
    volume_dir: Path,
    mask_dir: Path,
    num_classes: int,
    cond_frame_indices: list,
    ignore_index: int = 255,
    device: str = "cuda",
    keep_cond_in_memory: bool = True,
) -> dict:
    """
    Run memory-based propagation on a single volume.

    Args:
        predictor: SAM2VideoPredictor instance.
        volume_dir: Directory of sequentially numbered images.
        mask_dir: Directory of corresponding GT masks.
        num_classes: Number of semantic classes.
        cond_frame_indices: Frame indices to condition on (with GT masks).
        ignore_index: Mask value to ignore.
        device: Compute device.
        keep_cond_in_memory: If True (default), conditioning frames stay permanently
            in memory. If False, they are moved to non-conditioning memory so they
            participate in the sliding window and eventually fall out.

    Returns:
        Dict mapping frame_idx -> predicted semantic mask (np.ndarray).
    """
    # Initialize state - loads all frames as "video"
    # offload_video_to_cpu: keep frames on CPU, move to GPU one-at-a-time (saves ~4.7 GB VRAM)
    # async_loading_frames: load frames lazily in background thread
    inference_state = predictor.init_state(
        video_path=str(volume_dir),
        offload_video_to_cpu=True,
        async_loading_frames=True,
    )
    num_frames = inference_state["num_frames"]

    # Add GT masks for conditioning frames
    for cond_idx in cond_frame_indices:
        if cond_idx >= num_frames:
            logger.warning(f"Conditioning frame {cond_idx} >= {num_frames}, skipping")
            continue

        # Load GT mask
        mask_path = mask_dir / f"{cond_idx:05d}.png"
        if not mask_path.exists():
            logger.warning(f"Mask not found: {mask_path}")
            continue

        gt_mask = load_mask(mask_path)

        # Add each class as a separate tracked object (skip classes absent from GT)
        for class_id in range(1, num_classes):
            binary_mask = (gt_mask == class_id)
            if not binary_mask.any():
                continue
            predictor.add_new_mask(
                inference_state=inference_state,
                frame_idx=cond_idx,
                obj_id=class_id,
                mask=binary_mask,
            )

    predictions = {}
    video_height = inference_state["video_height"]
    video_width = inference_state["video_width"]

    min_cond = min(cond_frame_indices)
    max_cond = max(cond_frame_indices)

    if not keep_cond_in_memory:
        # Move conditioning frames to non-conditioning (sliding window) in the TEMP
        # dict so that when propagate_in_video_preflight consolidates, the seed
        # frame ends up in non_cond_frame_outputs (and eventually falls out of memory).
        for obj_dict in inference_state["temp_output_dict_per_obj"].values():
            for fidx in list(obj_dict["cond_frame_outputs"].keys()):
                obj_dict["non_cond_frame_outputs"][fidx] = obj_dict["cond_frame_outputs"].pop(fidx)

        # Add GT masks directly as predictions for seed frames (since we skip
        # them in propagation to avoid overwriting GT with model output)
        for cond_idx in cond_frame_indices:
            mask_path = mask_dir / f"{cond_idx:05d}.png"
            if mask_path.exists():
                predictions[cond_idx] = load_mask(mask_path)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        # Forward: seed frame → last frame
        fwd_start = min_cond if keep_cond_in_memory else min_cond + 1
        if fwd_start < num_frames:
            for frame_idx, obj_ids, video_res_masks in predictor.propagate_in_video(
                inference_state, start_frame_idx=fwd_start
            ):
                semantic = compose_semantic_mask(video_res_masks, obj_ids, video_height, video_width)
                predictions[frame_idx] = semantic

        # Backward: seed frame → first frame
        bwd_start = max_cond if keep_cond_in_memory else min_cond - 1
        if bwd_start >= 0 and (keep_cond_in_memory and min_cond > 0 or not keep_cond_in_memory):
            for frame_idx, obj_ids, video_res_masks in predictor.propagate_in_video(
                inference_state, start_frame_idx=bwd_start, reverse=True
            ):
                if frame_idx not in predictions:
                    semantic = compose_semantic_mask(video_res_masks, obj_ids, video_height, video_width)
                    predictions[frame_idx] = semantic

    # Reset state for next volume
    predictor.reset_state(inference_state)

    return predictions


def main():
    parser = argparse.ArgumentParser(
        description="Category A: Zero-shot base SAM2 with memory on OCT volumes"
    )
    parser.add_argument("--dataset", type=str, default="OCTA500", choices=["OCTA500", "DME"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument(
        "--cond-position", type=str, default="middle",
        choices=["first", "middle", "last", "evenly_spaced"],
    )
    parser.add_argument("--num-cond-frames", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model-config", type=str, default=MODEL_CONFIG)
    parser.add_argument("--checkpoint", type=str, default=CHECKPOINT_PATH)
    parser.add_argument("--max-volumes", type=int, default=5, help="Limit volumes for debugging")
    parser.add_argument("--compile", action="store_true", help="torch.compile the image encoder (~2x speedup after warmup)")
    parser.add_argument(
        "--num-mem-frames", type=int, default=1,
        help="Total memory slots (num_maskmem). ncond slots for GT conditioning frames, "
             "remaining (num-mem-frames - ncond) for self-generated predictions. "
             "Set equal to --num-cond-frames for conditioning-only memory (no predictions).",
    )
    args = parser.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    num_classes = cfg["num_classes"]
    ignore_index = cfg["ignore_index"]

    # Paths
    vol_base = VOLUME_ROOT / args.dataset / args.split
    vol_dir = vol_base / "volumes"
    mask_dir_base = vol_base / "volume_masks"

    if not vol_dir.exists():
        logger.error(f"Volume directory not found: {vol_dir}")
        logger.error("Run prepare_volume_directories.py first!")
        sys.exit(1)

    # Output directory
    if args.output_dir is None:
        output_dir = Path(__file__).resolve().parent / (
            f"results_memory_base_{args.dataset}_{args.split}"
            f"_{args.cond_position}_ncond{args.num_cond_frames}_ntot{args.num_mem_frames}"
        )
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(exist_ok=True)
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(exist_ok=True)

    # Build predictor
    logger.info(f"Building SAM2 video predictor from {args.checkpoint}")
    predictor = build_sam2_video_predictor(
        config_file=args.model_config,
        ckpt_path=args.checkpoint,
        device=args.device,
    )
    if args.num_mem_frames < args.num_cond_frames:
        logger.error("--num-mem-frames must be >= --num-cond-frames")
        sys.exit(1)

    if args.num_cond_frames == 0:
        # No permanent conditioning slots — all memory for predictions.
        # Non-cond loop gives num_maskmem-1 slots, so +1 to get the desired count.
        keep_cond_in_memory = False
        seed_count = 1  # still need 1 GT frame to seed propagation
        predictor.num_maskmem = args.num_mem_frames + 1
        # Extend temporal position encoding if it's too small
        old_enc = predictor.maskmem_tpos_enc
        if predictor.num_maskmem > old_enc.shape[0]:
            new_enc = torch.zeros(
                predictor.num_maskmem, *old_enc.shape[1:],
                device=old_enc.device, dtype=old_enc.dtype,
            )
            new_enc[:old_enc.shape[0]] = old_enc.data
            predictor.maskmem_tpos_enc = torch.nn.Parameter(new_enc)
            logger.info(f"Extended maskmem_tpos_enc from {old_enc.shape[0]} to {predictor.num_maskmem}")
        logger.info(
            f"Model loaded. num_maskmem={predictor.num_maskmem} "
            f"(0 permanent cond + {args.num_mem_frames} predicted, seed frame in sliding window)"
        )
    else:
        keep_cond_in_memory = True
        seed_count = args.num_cond_frames
        predictor.num_maskmem = args.num_mem_frames
        n_pred_slots = args.num_mem_frames - args.num_cond_frames
        logger.info(
            f"Model loaded. num_maskmem={predictor.num_maskmem} "
            f"({args.num_cond_frames} permanent cond + {n_pred_slots} predicted)"
        )

    # Enable TF32 for faster float32 matmuls on Ampere+ GPUs
    torch.set_float32_matmul_precision("high")

    if args.compile:
        try:
            import triton  # noqa: F401
            logger.info("Compiling image encoder with torch.compile...")
            predictor.image_encoder = torch.compile(
                predictor.image_encoder, mode="max-autotune"
            )
        except ImportError:
            logger.warning(
                "Triton not available (required for torch.compile on this platform). "
                "Skipping compilation — falling back to eager mode."
            )

    # Get list of volumes
    volume_ids = sorted([d.name for d in vol_dir.iterdir() if d.is_dir()])
    if args.max_volumes:
        volume_ids = volume_ids[:args.max_volumes]
    logger.info(f"Found {len(volume_ids)} volumes in {vol_dir}")

    # Process each volume
    all_results = {}
    for vol_id in tqdm(volume_ids, desc="Volumes"):
        vol_path = vol_dir / vol_id
        mask_path = mask_dir_base / vol_id

        # Count frames
        frame_files = sorted(vol_path.glob("*.png"))
        num_frames = len(frame_files)
        if num_frames == 0:
            logger.warning(f"No frames in {vol_path}, skipping")
            continue

        # Select conditioning frames (seed_count ensures at least 1 for seeding)
        cond_indices = select_conditioning_frames(
            num_frames=num_frames,
            position=args.cond_position,
            num_cond_frames=seed_count,
        )
        logger.info(f"Volume {vol_id}: {num_frames} frames, conditioning on {cond_indices}")

        # Run propagation
        t0 = time.perf_counter()
        try:
            predictions = run_volume(
                predictor=predictor,
                volume_dir=vol_path,
                mask_dir=mask_path,
                num_classes=num_classes,
                cond_frame_indices=cond_indices,
                ignore_index=ignore_index,
                device=args.device,
                keep_cond_in_memory=keep_cond_in_memory,
            )
        except Exception as e:
            logger.error(f"Error on volume {vol_id}: {e}")
            continue
        elapsed = time.perf_counter() - t0
        logger.info(f"Volume {vol_id}: {elapsed:.1f}s ({elapsed/num_frames:.2f}s/frame)")

        # Save predictions, visualizations, and per-frame metrics
        vol_pred_dir = pred_dir / vol_id
        vol_pred_dir.mkdir(exist_ok=True)
        vol_vis_dir = vis_dir / vol_id
        vol_vis_dir.mkdir(exist_ok=True)

        frame_metrics = {}
        for frame_idx, pred_mask in sorted(predictions.items()):
            # Raw prediction (class indices)
            Image.fromarray(pred_mask).save(vol_pred_dir / f"{frame_idx:05d}.png")

            # Colored visualization: pred (left) | GT (right) side-by-side
            pred_rgb = colorize_mask(pred_mask)
            gt_path = mask_path / f"{frame_idx:05d}.png"
            if gt_path.exists():
                gt_mask = load_mask(gt_path)
                gt_rgb = colorize_mask(gt_mask)
                combined = np.concatenate([pred_rgb, gt_rgb], axis=1)
                Image.fromarray(combined).save(vol_vis_dir / f"{frame_idx:05d}.png")
                # Compute metrics against GT
                m = compute_metrics(pred_mask, gt_mask, num_classes, ignore_index)
                frame_metrics[frame_idx] = m
            else:
                Image.fromarray(pred_rgb).save(vol_vis_dir / f"{frame_idx:05d}.png")

        # Aggregate volume-level metrics
        valid_ious = [m["mean_iou"] for m in frame_metrics.values() if not np.isnan(m["mean_iou"])]
        valid_dices = [m["mean_dice"] for m in frame_metrics.values() if not np.isnan(m["mean_dice"])]
        vol_summary = {
            "mean_iou": float(np.mean(valid_ious)) if valid_ious else float("nan"),
            "mean_dice": float(np.mean(valid_dices)) if valid_dices else float("nan"),
            "num_frames_evaluated": len(frame_metrics),
            "per_frame": {str(k): v for k, v in frame_metrics.items()},
        }
        with open(metrics_dir / f"{vol_id}.json", "w") as f:
            json.dump(vol_summary, f, indent=2)

        logger.info(
            f"Volume {vol_id}: mIoU={vol_summary['mean_iou']:.4f}, "
            f"mDice={vol_summary['mean_dice']:.4f} ({len(frame_metrics)} frames evaluated)"
        )

        # Store metadata
        all_results[vol_id] = {
            "num_frames": num_frames,
            "cond_frames": cond_indices,
            "num_predictions": len(predictions),
            "mean_iou": vol_summary["mean_iou"],
            "mean_dice": vol_summary["mean_dice"],
        }

    # Save run metadata
    meta = {
        "dataset": args.dataset,
        "split": args.split,
        "model_config": args.model_config,
        "checkpoint": args.checkpoint,
        "cond_position": args.cond_position,
        "num_cond_frames": args.num_cond_frames,
        "num_classes": num_classes,
        "num_volumes": len(all_results),
        "volumes": all_results,
    }
    with open(output_dir / "run_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"Done. Results saved to {output_dir}")
    logger.info(f"Processed {len(all_results)} volumes")


if __name__ == "__main__":
    main()
