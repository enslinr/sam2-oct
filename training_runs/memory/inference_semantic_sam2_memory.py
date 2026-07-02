#!/usr/bin/env python3
"""

NOT CHECKED OR USED YET

Category B-inference: Semantic SAM2 with memory enabled.

Uses the trained semantic SAM2 checkpoint with memory re-enabled at inference.
Since the semantic decoder outputs K-class logits (not per-object binary masks),
this script implements a custom propagation loop that:
  1. Runs the semantic decoder on each slice
  2. Reduces K-class logits to 1-channel via max-logit for memory encoding
  3. Feeds the memory-conditioned features to subsequent slices

Memory weights are loaded from the base SAM2 pre-trained checkpoint (since
the semantic training disabled memory with num_maskmem=0).

Prerequisites:
    Run prepare_volume_directories.py first to create per-volume directories.

Usage:
    python inference_semantic_sam2_memory.py --dataset DME --split test
    python inference_semantic_sam2_memory.py --dataset OCTA500 --split test --cond-position middle
"""
from pathlib import Path
import argparse
import json
import logging
import sys
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import torchvision.transforms.functional as TF

from setup_imports import root_dir
from semantic_sam2.build_semantic_sam2 import build_semantic_sam2

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RUN_ON_WITS_CLUSTER = False

if RUN_ON_WITS_CLUSTER:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")
    VOLUME_ROOT = Path("/path/to/datasets/OCT/2_processed_data/volume_dirs")
    BASE_CHECKPOINT = "/path/to/sam2-oct/checkpoints/sam2.1_hiera_base_plus.pt"
else:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")
    VOLUME_ROOT = Path("/path/to/datasets/OCT/2_processed_data/volume_dirs")
    BASE_CHECKPOINT = str(root_dir / "checkpoints" / "sam2.1_hiera_base_plus.pt")

MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DATASET_CONFIGS = {
    "OCTA500": {
        "num_classes": 6,
        "ignore_index": 255,
        "checkpoint": None,  # Set via CLI
    },
    "DME": {
        "num_classes": 9,
        "ignore_index": 255,
        "checkpoint": str(root_dir / "checkpoints" / "trained_checkpoints" / "final_runs_DME_last.pt"),
    },
}


def select_conditioning_frames(num_frames, position="middle", num_cond_frames=1):
    """Select conditioning frame indices."""
    if num_cond_frames >= num_frames:
        return list(range(num_frames))
    if num_cond_frames == 1:
        if position == "first":
            return [0]
        elif position == "last":
            return [num_frames - 1]
        elif position == "middle":
            return [num_frames // 2]
        else:
            return [num_frames // 2]
    return np.linspace(0, num_frames - 1, num_cond_frames, dtype=int).tolist()


def load_and_preprocess_image(
    path: Path,
    image_size: int = 1024,
    device: str = "cuda",
    mean: tuple = IMAGENET_MEAN,
    std: tuple = IMAGENET_STD,
) -> torch.Tensor:
    """Load an image and preprocess it for SAM2."""
    img = Image.open(path).convert("RGB")
    img_tensor = TF.to_tensor(img)  # [3, H, W] in [0, 1]
    img_tensor = TF.resize(img_tensor, [image_size, image_size])
    img_tensor = TF.normalize(img_tensor, mean=list(mean), std=list(std))
    return img_tensor.unsqueeze(0).to(device)  # [1, 3, H, W]


def load_mask(mask_path: Path) -> np.ndarray:
    """Load a mask PNG as a numpy array."""
    mask = np.array(Image.open(mask_path))
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(np.uint8)


def merge_memory_weights(
    model: torch.nn.Module,
    base_checkpoint_path: str,
) -> None:
    """
    Load memory encoder and memory attention weights from the base SAM2
    pre-trained checkpoint into the semantic model.

    The semantic model was trained with num_maskmem=0, so memory_encoder and
    memory_attention weights are just random init. The base checkpoint has
    these trained on video data.
    """
    logger.info(f"Loading base checkpoint for memory weights: {base_checkpoint_path}")
    base_sd = torch.load(base_checkpoint_path, map_location="cpu", weights_only=True)
    if "model" in base_sd:
        base_sd = base_sd["model"]

    model_sd = model.state_dict()
    merged_count = 0

    for key, value in base_sd.items():
        if key.startswith("memory_encoder.") or key.startswith("memory_attention."):
            if key in model_sd:
                if value.shape == model_sd[key].shape:
                    model_sd[key] = value
                    merged_count += 1
                else:
                    logger.warning(
                        f"Shape mismatch for {key}: "
                        f"base={value.shape}, model={model_sd[key].shape}"
                    )
        # Also load maskmem_tpos_enc and no_mem_embed
        if key in ("maskmem_tpos_enc", "no_mem_embed", "no_mem_pos_enc"):
            if key in model_sd and value.shape == model_sd[key].shape:
                model_sd[key] = value
                merged_count += 1

    model.load_state_dict(model_sd)
    logger.info(f"Merged {merged_count} memory-related weight tensors from base checkpoint")


@torch.inference_mode()
def propagate_semantic_with_memory(
    model: torch.nn.Module,
    volume_dir: Path,
    mask_dir: Path,
    cond_frame_indices: List[int],
    num_classes: int,
    ignore_index: int = 255,
    device: str = "cuda",
    image_size: int = 1024,
) -> Dict[int, np.ndarray]:
    """
    Custom propagation loop for semantic SAM2 with memory.

    For each slice in order:
      1. Extract image features
      2. Condition on memory from previous slices (via _prepare_memory_conditioned_features)
      3. Run semantic decoder to get K-class logits
      4. Reduce to 1-channel max-logit and encode into memory
      5. Store in output_dict for subsequent frames

    On conditioning frames, we inject the GT mask as a dense prompt.
    """
    model.eval()

    # Ensure memory is enabled
    original_num_maskmem = model.num_maskmem
    if model.num_maskmem == 0:
        model.num_maskmem = 7
        logger.info(f"Enabled memory: num_maskmem set to {model.num_maskmem}")

    # Load frame list
    frame_files = sorted(volume_dir.glob("*.png"))
    num_frames = len(frame_files)
    if num_frames == 0:
        return {}

    # Load GT masks for conditioning frames
    gt_masks = {}
    for cidx in cond_frame_indices:
        mask_path = mask_dir / f"{cidx:05d}.png"
        if mask_path.exists():
            gt_masks[cidx] = load_mask(mask_path)

    # Output dict mimics video predictor's state
    output_dict = {
        "cond_frame_outputs": {},
        "non_cond_frame_outputs": {},
    }

    predictions = {}

    for frame_idx in range(num_frames):
        # Load and preprocess image
        img_path = frame_files[frame_idx]
        image = load_and_preprocess_image(img_path, image_size, device)

        # Get backbone features
        backbone_out = model.forward_image(image)
        _, vision_feats, _, feat_sizes = model._prepare_backbone_features(backbone_out)
        B = image.size(0)

        is_init_cond_frame = frame_idx in cond_frame_indices

        # Prepare high-res features
        if len(vision_feats) > 1:
            high_res_features = [
                feat.permute(1, 2, 0).reshape(B, feat.size(2), *size)
                for feat, size in zip(vision_feats[:-1], feat_sizes[:-1])
            ]
        else:
            high_res_features = None

        # Condition on memory
        if model.num_maskmem > 0 and not is_init_cond_frame:
            pix_feat_with_mem = model._prepare_memory_conditioned_features(
                frame_idx=frame_idx,
                is_init_cond_frame=False,
                current_vision_feats=[vision_feats[-1]],
                current_vision_pos_embeds=[model.sam_prompt_encoder.get_dense_pe().flatten(2).permute(2, 0, 1)],
                feat_sizes=[feat_sizes[-1]],
                output_dict=output_dict,
                num_frames=num_frames,
            )
        else:
            # First frame or conditioning frame: add no_mem_embed
            pix_feat_with_mem = vision_feats[-1] + model.no_mem_embed
            pix_feat_with_mem = pix_feat_with_mem.permute(1, 2, 0).reshape(
                B, vision_feats[-1].size(2), *feat_sizes[-1]
            )

        # Prepare mask input for conditioning frames
        mask_inputs = None
        if is_init_cond_frame and frame_idx in gt_masks:
            gt = gt_masks[frame_idx]
            gt_tensor = torch.from_numpy(gt).long().unsqueeze(0).to(device)
            mask_inputs = model._prepare_semantic_mask_input(
                gt_tensor, ignore_index=ignore_index
            )

        # Run semantic decoder
        sam_outputs = model._forward_sam_heads(
            backbone_features=pix_feat_with_mem,
            point_inputs=None,
            mask_inputs=mask_inputs,
            high_res_features=high_res_features,
            multimask_output=False,
        )
        _, high_res_multimasks, ious, _, high_res_masks, obj_ptr, object_score_logits = sam_outputs
        # high_res_multimasks: [B, K, H, W] for semantic model

        # Get semantic prediction
        pred = high_res_multimasks.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        # Resize to original resolution if needed
        orig_img = Image.open(img_path)
        orig_w, orig_h = orig_img.size
        if pred.shape[0] != orig_h or pred.shape[1] != orig_w:
            pred = np.array(
                Image.fromarray(pred).resize((orig_w, orig_h), Image.NEAREST)
            )
        predictions[frame_idx] = pred

        # Encode prediction into memory
        if model.num_maskmem > 0:
            # Reduce K-class logits to 1-channel for memory encoder
            # Strategy: max-logit across classes (confidence signal)
            max_logit = high_res_multimasks.max(dim=1, keepdim=True)[0]  # [B, 1, H, W]

            # Apply sigmoid scaling as the memory encoder expects
            sigmoid_scale = getattr(model, "sigmoid_scale_for_mem_enc", 1.0)
            sigmoid_bias = getattr(model, "sigmoid_bias_for_mem_enc", 0.0)
            mask_for_mem = max_logit * sigmoid_scale + sigmoid_bias

            maskmem_out = model.memory_encoder(
                pix_feat=vision_feats[-1].permute(1, 2, 0).reshape(
                    B, vision_feats[-1].size(2), *feat_sizes[-1]
                ),
                masks=mask_for_mem.to(torch.float32),
                skip_mask_sigmoid=False,
            )
            maskmem_features = maskmem_out["vision_features"]
            maskmem_pos_enc = maskmem_out["vision_pos_enc"]

            # Determine storage key
            storage_key = "cond_frame_outputs" if is_init_cond_frame else "non_cond_frame_outputs"

            # Low-res masks for memory lookup (pred_masks used for frame selection)
            low_res_masks = F.interpolate(
                max_logit,
                size=(feat_sizes[-1][0], feat_sizes[-1][1]),
                mode="bilinear",
                align_corners=False,
            )

            output_dict[storage_key][frame_idx] = {
                "maskmem_features": maskmem_features,
                "maskmem_pos_enc": maskmem_pos_enc,
                "pred_masks": low_res_masks,
                "obj_ptr": obj_ptr,
            }

    # Restore original setting
    model.num_maskmem = original_num_maskmem
    return predictions


def main():
    parser = argparse.ArgumentParser(
        description="Category B: Semantic SAM2 inference with memory enabled"
    )
    parser.add_argument("--dataset", type=str, required=True, choices=["OCTA500", "DME"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--semantic-checkpoint", type=str, default=None, help="Trained semantic checkpoint")
    parser.add_argument("--base-checkpoint", type=str, default=BASE_CHECKPOINT, help="Base SAM2 checkpoint for memory weights")
    parser.add_argument("--cond-position", type=str, default="middle", choices=["first", "middle", "last", "evenly_spaced"])
    parser.add_argument("--num-cond-frames", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model-config", type=str, default=MODEL_CONFIG)
    parser.add_argument("--max-volumes", type=int, default=None)
    parser.add_argument("--no-merge-memory", action="store_true", help="Skip merging base memory weights")
    args = parser.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    num_classes = cfg["num_classes"]
    ignore_index = cfg["ignore_index"]

    # Resolve checkpoint
    semantic_ckpt = args.semantic_checkpoint or cfg.get("checkpoint")
    if semantic_ckpt is None:
        logger.error(f"No semantic checkpoint specified for {args.dataset}. Use --semantic-checkpoint.")
        sys.exit(1)

    # Paths
    vol_base = VOLUME_ROOT / args.dataset / args.split
    vol_dir = vol_base / "volumes"
    mask_dir_base = vol_base / "volume_masks"

    if not vol_dir.exists():
        logger.error(f"Volume directory not found: {vol_dir}. Run prepare_volume_directories.py first!")
        sys.exit(1)

    # Output directory
    if args.output_dir is None:
        output_dir = Path(__file__).resolve().parent / (
            f"results_memory_semantic_{args.dataset}_{args.split}"
            f"_{args.cond_position}_ncond{args.num_cond_frames}"
        )
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)

    # Build semantic model
    logger.info(f"Building semantic SAM2 from config={args.model_config}")
    model = build_semantic_sam2(
        config_file=args.model_config,
        ckpt_path=semantic_ckpt,
        device=args.device,
        mode="eval",
        hydra_overrides_extra=[
            f"++model.num_classes={num_classes}",
            "++model.num_maskmem=7",  # Enable memory
            "++model.use_mask_input_as_output_without_sam=false",
            "++model.multimask_output_in_sam=false",
        ],
        apply_postprocessing=False,
        use_load_checkpoint_staged_safe=False,
    )

    logger.info(f"Model loaded. num_maskmem={model.num_maskmem}, num_classes={model.num_classes}")

    # Merge memory weights from base checkpoint
    if not args.no_merge_memory:
        merge_memory_weights(model, args.base_checkpoint)

    model.eval()

    # Get volume list
    volume_ids = sorted([d.name for d in vol_dir.iterdir() if d.is_dir()])
    if args.max_volumes:
        volume_ids = volume_ids[:args.max_volumes]
    logger.info(f"Found {len(volume_ids)} volumes in {vol_dir}")

    # Process each volume
    all_results = {}
    for vol_id in tqdm(volume_ids, desc="Volumes"):
        vol_path = vol_dir / vol_id
        mask_path = mask_dir_base / vol_id

        frame_files = sorted(vol_path.glob("*.png"))
        num_frames = len(frame_files)
        if num_frames == 0:
            continue

        cond_indices = select_conditioning_frames(
            num_frames, args.cond_position, args.num_cond_frames
        )
        logger.info(f"Volume {vol_id}: {num_frames} frames, conditioning on {cond_indices}")

        try:
            predictions = propagate_semantic_with_memory(
                model=model,
                volume_dir=vol_path,
                mask_dir=mask_path,
                cond_frame_indices=cond_indices,
                num_classes=num_classes,
                ignore_index=ignore_index,
                device=args.device,
                image_size=model.image_size,
            )
        except Exception as e:
            logger.error(f"Error on volume {vol_id}: {e}", exc_info=True)
            continue

        # Save predictions
        vol_pred_dir = pred_dir / vol_id
        vol_pred_dir.mkdir(exist_ok=True)
        for frame_idx, pred_mask in predictions.items():
            Image.fromarray(pred_mask).save(vol_pred_dir / f"{frame_idx:05d}.png")

        all_results[vol_id] = {
            "num_frames": num_frames,
            "cond_frames": cond_indices,
            "num_predictions": len(predictions),
        }

    # Save metadata
    meta = {
        "dataset": args.dataset,
        "split": args.split,
        "model_config": args.model_config,
        "semantic_checkpoint": semantic_ckpt,
        "base_checkpoint": args.base_checkpoint,
        "cond_position": args.cond_position,
        "num_cond_frames": args.num_cond_frames,
        "num_classes": num_classes,
        "memory_merged": not args.no_merge_memory,
        "num_volumes": len(all_results),
        "volumes": all_results,
    }
    with open(output_dir / "run_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"Done. Results saved to {output_dir}")
    logger.info(f"Processed {len(all_results)} volumes")


if __name__ == "__main__":
    main()
