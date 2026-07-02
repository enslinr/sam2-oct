#!/usr/bin/env python3
"""

NOT CHECKED OR USED YET

Training script for Semantic SAM2 with memory propagation on volumetric OCT data.

Extends the standard per-image training to process consecutive slices sequentially,
using SAM2's memory mechanism to condition each slice on predictions from prior slices.

Key differences from train_sam2_DME.py:
  - Uses VolumetricSequenceDataset (seq_len consecutive slices per sample)
  - Memory is ENABLED (num_maskmem > 0)
  - Sequential forward pass: slice 0 gets GT mask prompt, slices 1..N use memory
  - Scheduled teacher forcing: gradually shift from GT to predicted memory
  - Higher LR for memory components (memory_encoder, memory_attention)

Prerequisites:
    Run prepare_volume_directories.py --splits train val test first.

Usage:
    python train_sam2_memory.py --dataset OCTA500 --num-classes 6
    python train_sam2_memory.py --dataset DME --num-classes 9 --checkpoint path/to/ckpt.pt
"""
from pathlib import Path

RUN_ON_WITS_CLUSTER = True
PROJECT_NAME = "2026_sam2_memory"
RUN_NAME = "memory_OCTA500_run1"
USE_WANDB = True

if RUN_ON_WITS_CLUSTER:
    SAVE_PATH = Path("/path/to/sam2-oct/training_runs/NR206/final_runs/memory/results_run1")
    VOLUME_ROOT = Path("/path/to/datasets/OCT/2_processed_data/volume_dirs")
    BASE_CHECKPOINT = "/path/to/sam2-oct/checkpoints/sam2.1_hiera_base_plus.pt"
else:
    SAVE_PATH = Path("/path/to/sam2-oct/training_runs/NR206/memory_test_run")
    VOLUME_ROOT = Path("/path/to/datasets/OCT/2_processed_data/volume_dirs")
    BASE_CHECKPOINT = None  # Will be resolved from root_dir

import argparse
import logging
import random
from collections import defaultdict
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.cuda import amp
from torch.utils.data import DataLoader
from tqdm import tqdm

from setup_imports import root_dir
from semantic_sam2.build_semantic_sam2 import build_semantic_sam2
from semantic_sam2.training_utils import FocalLossCEAligned
from semantic_sam2.wandb_wrapper import create_wandb_wrapper

from volumetric_dataset import VolumetricSequenceDataset

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

if BASE_CHECKPOINT is None:
    BASE_CHECKPOINT = str(root_dir / "checkpoints" / "sam2.1_hiera_base_plus.pt")


# ---------------------------------------------------------------------------
# Memory-aware forward pass
# ---------------------------------------------------------------------------

def forward_sequence_with_memory(
    model: nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    device: torch.device,
    teacher_forcing_ratio: float = 0.5,
    ignore_index: int = 255,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Process a sequence of slices with memory propagation.

    Args:
        model: SAM2Semantic model with num_maskmem > 0.
        images: [B, seq_len, 3, H, W] batch of image sequences.
        masks: [B, seq_len, H, W] batch of GT mask sequences.
        device: Compute device.
        teacher_forcing_ratio: Probability of using GT mask (instead of prediction) for memory.
        ignore_index: Mask value to ignore in loss computation.

    Returns:
        all_logits: [B * seq_len, K, H, W] concatenated logits for all slices.
        all_targets: [B * seq_len, H, W] concatenated GT masks.
    """
    B, seq_len = images.shape[:2]

    # Memory output dict (per batch element, but we process B=1 typically)
    output_dicts = [
        {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        for _ in range(B)
    ]

    all_logits = []
    all_targets = []

    for t in range(seq_len):
        image_t = images[:, t]  # [B, 3, H, W]
        mask_t = masks[:, t]    # [B, H, W]

        # Process each batch element separately for memory state management
        batch_logits = []
        for b in range(B):
            img_b = image_t[b:b+1]  # [1, 3, H, W]
            msk_b = mask_t[b:b+1]   # [1, H, W]

            # Get backbone features
            backbone_out = model.forward_image(img_b)
            _, vision_feats, _, feat_sizes = model._prepare_backbone_features(backbone_out)

            # High-res features
            if len(vision_feats) > 1:
                high_res_features = [
                    feat.permute(1, 2, 0).reshape(1, feat.size(2), *size)
                    for feat, size in zip(vision_feats[:-1], feat_sizes[:-1])
                ]
            else:
                high_res_features = None

            is_init_cond_frame = (t == 0)

            # Condition on memory (or add no_mem_embed for first frame)
            if not is_init_cond_frame and model.num_maskmem > 0:
                # Get position embedding for memory attention
                pe = model.sam_prompt_encoder.get_dense_pe().flatten(2).permute(2, 0, 1)
                pix_feat = model._prepare_memory_conditioned_features(
                    frame_idx=t,
                    is_init_cond_frame=False,
                    current_vision_feats=[vision_feats[-1]],
                    current_vision_pos_embeds=[pe],
                    feat_sizes=[feat_sizes[-1]],
                    output_dict=output_dicts[b],
                    num_frames=seq_len,
                )
            else:
                pix_feat = vision_feats[-1] + model.no_mem_embed
                pix_feat = pix_feat.permute(1, 2, 0).reshape(
                    1, vision_feats[-1].size(2), *feat_sizes[-1]
                )

            # Prepare mask input for conditioning frame (first slice gets GT prompt)
            mask_inputs = None
            if is_init_cond_frame:
                mask_inputs = model._prepare_semantic_mask_input(
                    msk_b.long(), ignore_index=ignore_index
                )

            # Run semantic decoder
            sam_outputs = model._forward_sam_heads(
                backbone_features=pix_feat,
                point_inputs=None,
                mask_inputs=mask_inputs,
                high_res_features=high_res_features,
                multimask_output=False,
            )
            _, high_res_multimasks, _, _, _, obj_ptr, object_score_logits = sam_outputs
            # high_res_multimasks: [1, K, H, W]

            batch_logits.append(high_res_multimasks)

            # Encode into memory
            if model.num_maskmem > 0:
                # Decide whether to use GT or prediction for memory (teacher forcing)
                use_gt = is_init_cond_frame or (random.random() < teacher_forcing_ratio)

                if use_gt:
                    # Convert GT label to one-hot-like logits for max-logit extraction
                    gt_long = msk_b.long().clamp(0, model.num_classes - 1)
                    gt_onehot = F.one_hot(gt_long, model.num_classes).float()
                    gt_onehot = gt_onehot.permute(0, 3, 1, 2)  # [1, K, H, W]
                    # Convert to logit scale
                    gt_logits = gt_onehot * 20.0 - 10.0  # high confidence
                    max_logit = gt_logits.max(dim=1, keepdim=True)[0]
                else:
                    max_logit = high_res_multimasks.max(dim=1, keepdim=True)[0]

                # Memory encoder expects the pixel features and a 1-channel mask
                pix_feat_for_mem = vision_feats[-1].permute(1, 2, 0).reshape(
                    1, vision_feats[-1].size(2), *feat_sizes[-1]
                )

                maskmem_out = model.memory_encoder(
                    pix_feat=pix_feat_for_mem,
                    masks=max_logit,
                    skip_mask_sigmoid=False,
                )
                maskmem_features = maskmem_out["vision_features"]
                maskmem_pos_enc = maskmem_out["vision_pos_enc"]

                storage_key = "cond_frame_outputs" if is_init_cond_frame else "non_cond_frame_outputs"

                low_res_masks = F.interpolate(
                    max_logit,
                    size=(feat_sizes[-1][0], feat_sizes[-1][1]),
                    mode="bilinear",
                    align_corners=False,
                )

                output_dicts[b][storage_key][t] = {
                    "maskmem_features": maskmem_features,
                    "maskmem_pos_enc": maskmem_pos_enc,
                    "pred_masks": low_res_masks,
                    "obj_ptr": obj_ptr,
                }

        # Collect batch logits
        logits_t = torch.cat(batch_logits, dim=0)  # [B, K, H, W]
        all_logits.append(logits_t)
        all_targets.append(mask_t)

    # Concatenate across time
    all_logits = torch.cat(all_logits, dim=0)    # [B*seq_len, K, H, W]
    all_targets = torch.cat(all_targets, dim=0)  # [B*seq_len, H, W]

    return all_logits, all_targets


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch_memory(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional[amp.GradScaler],
    grad_clip: float,
    num_classes: int,
    ignore_index: int,
    teacher_forcing_ratio: float = 0.5,
    dice_criterion: Optional[nn.Module] = None,
    focal_loss_weight: float = 1.0,
    soft_dice_loss_weight: float = 1.0,
) -> Dict[str, float]:
    """Train one epoch with memory-enabled sequential processing."""
    model.train()
    running_loss = 0.0
    running_iou_sum = 0.0
    num_samples = 0

    for batch in tqdm(dataloader, desc="Train (memory)"):
        images = batch["images"].to(device, non_blocking=True)  # [B, seq, 3, H, W]
        masks = batch["masks"].to(device, non_blocking=True)    # [B, seq, H, W]

        optimizer.zero_grad(set_to_none=True)

        use_amp = scaler is not None and scaler.is_enabled()
        if use_amp:
            with amp.autocast():
                logits, targets = forward_sequence_with_memory(
                    model, images, masks, device,
                    teacher_forcing_ratio=teacher_forcing_ratio,
                    ignore_index=ignore_index,
                )
                focal_loss = criterion(logits, targets)
                loss = focal_loss_weight * focal_loss
                if dice_criterion is not None:
                    dice_loss = dice_criterion(logits, targets)
                    loss = loss + soft_dice_loss_weight * dice_loss
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, targets = forward_sequence_with_memory(
                model, images, masks, device,
                teacher_forcing_ratio=teacher_forcing_ratio,
                ignore_index=ignore_index,
            )
            focal_loss = criterion(logits, targets)
            loss = focal_loss_weight * focal_loss
            if dice_criterion is not None:
                dice_loss = dice_criterion(logits, targets)
                loss = loss + soft_dice_loss_weight * dice_loss
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        bs = images.size(0) * images.size(1)  # B * seq_len
        running_loss += loss.detach().item() * bs
        num_samples += bs

        # Quick IoU estimate
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            valid = targets != ignore_index
            correct = ((preds == targets) & valid).sum().item()
            total = valid.sum().item()
            if total > 0:
                running_iou_sum += correct / total * bs

    avg_loss = running_loss / max(num_samples, 1)
    avg_acc = running_iou_sum / max(num_samples, 1)

    return {
        "loss": avg_loss,
        "pixel_accuracy": avg_acc,
        "num_samples": num_samples,
    }


@torch.no_grad()
def evaluate_memory(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
) -> Dict[str, float]:
    """Evaluate on validation set."""
    model.eval()
    running_loss = 0.0
    running_iou_sum = 0.0
    num_samples = 0

    for batch in tqdm(dataloader, desc="Val (memory)"):
        images = batch["images"].to(device, non_blocking=True)
        masks = batch["masks"].to(device, non_blocking=True)

        logits, targets = forward_sequence_with_memory(
            model, images, masks, device,
            teacher_forcing_ratio=0.0,  # No teacher forcing at eval
            ignore_index=ignore_index,
        )
        loss = criterion(logits, targets)

        bs = images.size(0) * images.size(1)
        running_loss += loss.item() * bs
        num_samples += bs

        preds = logits.argmax(dim=1)
        valid = targets != ignore_index
        correct = ((preds == targets) & valid).sum().item()
        total = valid.sum().item()
        if total > 0:
            running_iou_sum += correct / total * bs

    avg_loss = running_loss / max(num_samples, 1)
    avg_acc = running_iou_sum / max(num_samples, 1)

    return {
        "val_loss": avg_loss,
        "val_pixel_accuracy": avg_acc,
        "val_num_samples": num_samples,
    }


# ---------------------------------------------------------------------------
# Parameter group utilities
# ---------------------------------------------------------------------------

def freeze_image_encoder(model):
    """Freeze image encoder parameters."""
    frozen = 0
    base_model = model.module if hasattr(model, 'module') else model
    for name, param in base_model.named_parameters():
        if name.startswith('image_encoder.'):
            if param.requires_grad:
                param.requires_grad = False
                frozen += param.numel()
    return frozen


def build_optimizer_with_memory_lr(
    model: nn.Module,
    base_lr: float,
    memory_lr_multiplier: float = 5.0,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """
    Build optimizer with higher LR for memory components.

    Groups:
        1. memory_encoder + memory_attention: base_lr * memory_lr_multiplier
        2. Everything else (decoder, etc.): base_lr
    """
    memory_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "memory_encoder" in name or "memory_attention" in name or "maskmem_tpos_enc" in name:
            memory_params.append(param)
        else:
            other_params.append(param)

    param_groups = [
        {"params": other_params, "lr": base_lr, "name": "base"},
        {"params": memory_params, "lr": base_lr * memory_lr_multiplier, "name": "memory"},
    ]

    logger.info(
        f"Optimizer groups: base={len(other_params)} params (lr={base_lr}), "
        f"memory={len(memory_params)} params (lr={base_lr * memory_lr_multiplier})"
    )

    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train Semantic SAM2 with memory on volumetric OCT data")
    # Dataset
    parser.add_argument("--dataset", type=str, default="OCTA500", choices=["OCTA500", "DME"])
    parser.add_argument("--num-classes", type=int, default=6)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--seq-len", type=int, default=3, help="Sequence length for memory training")
    # Model
    parser.add_argument("--config-file", type=str, default="sam2.1/sam2.1_hiera_b+.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Initial checkpoint (semantic or base)")
    parser.add_argument("--use-safe-checkpoint", action="store_true", help="Use staged safe loader for arch mismatches")
    parser.add_argument("--num-maskmem", type=int, default=7, help="Number of memory frames")
    parser.add_argument("--base-checkpoint", type=str, default=BASE_CHECKPOINT, help="Base SAM2 for memory weight init")
    parser.add_argument("--merge-memory-weights", action="store_true", help="Merge memory weights from base checkpoint")
    # Training
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (keep low due to seq_len)")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--memory-lr-multiplier", type=float, default=5.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--focal-loss-weight", type=float, default=1.0)
    parser.add_argument("--soft-dice-loss-weight", type=float, default=1.0)
    parser.add_argument("--teacher-forcing-start", type=float, default=1.0, help="Initial teacher forcing ratio")
    parser.add_argument("--teacher-forcing-end", type=float, default=0.0, help="Final teacher forcing ratio")
    parser.add_argument("--teacher-forcing-warmup", type=int, default=50, help="Epochs over which to anneal TF")
    # Freezing
    parser.add_argument("--freeze-image-encoder", action="store_true", default=True)
    parser.add_argument("--freeze-decoder-epochs", type=int, default=20, help="Freeze decoder for first N epochs (memory warmup)")
    # Infrastructure
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--use-amp", action="store_true", default=True)

    args = parser.parse_args()

    # Resolve device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")

    # Resolve paths
    vol_root = VOLUME_ROOT
    save_path = SAVE_PATH
    save_path.mkdir(parents=True, exist_ok=True)

    # Build model with memory enabled
    hydra_overrides = [
        "++model._target_=semantic_sam2.semantic_sam2_components.SAM2Semantic",
        f"++model.num_classes={args.num_classes}",
        f"++model.num_maskmem={args.num_maskmem}",
        "++model.use_mask_input_as_output_without_sam=false",
        "++model.multimask_output_in_sam=false",
        "++model.pred_obj_scores=false",
        "++model.pred_obj_scores_mlp=false",
        "++model.fixed_no_obj_ptr=false",
    ]

    logger.info(f"Building Semantic SAM2 with num_maskmem={args.num_maskmem}")
    model = build_semantic_sam2(
        config_file=args.config_file,
        ckpt_path=args.checkpoint,
        device=str(device),
        mode="train",
        hydra_overrides_extra=hydra_overrides,
        apply_postprocessing=False,
        use_load_checkpoint_staged_safe=args.use_safe_checkpoint,
    )
    logger.info(f"Model built. num_maskmem={model.num_maskmem}")

    # Optionally merge memory weights from base checkpoint
    if args.merge_memory_weights and args.base_checkpoint:
        from inference_semantic_sam2_memory import merge_memory_weights
        merge_memory_weights(model, args.base_checkpoint)

    # Freeze image encoder
    if args.freeze_image_encoder:
        frozen = freeze_image_encoder(model)
        logger.info(f"Froze {frozen} image encoder parameters")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Parameters: {trainable_params:,} trainable / {total_params:,} total")

    # Build dataloaders
    train_dataset = VolumetricSequenceDataset(
        volume_dir=vol_root / args.dataset / "train" / "volumes",
        mask_dir=vol_root / args.dataset / "train" / "volume_masks",
        image_size=model.image_size,
        seq_len=args.seq_len,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        augment=True,
    )
    val_dataset = VolumetricSequenceDataset(
        volume_dir=vol_root / args.dataset / "val" / "volumes",
        mask_dir=vol_root / args.dataset / "val" / "volume_masks",
        image_size=model.image_size,
        seq_len=args.seq_len,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        augment=False,
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_memory, drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory, drop_last=False,
    )

    # Build optimizer with differential LR
    optimizer = build_optimizer_with_memory_lr(
        model, args.lr, args.memory_lr_multiplier, args.weight_decay
    )

    # Loss
    criterion = FocalLossCEAligned(
        gamma=args.focal_gamma,
        ignore_index=args.ignore_index,
    )

    # AMP
    scaler = amp.GradScaler(enabled=args.use_amp and device.type == "cuda")

    # WandB
    wandb_wrapper = None
    if USE_WANDB:
        wandb_wrapper = create_wandb_wrapper(
            project=PROJECT_NAME,
            name=RUN_NAME,
            config=vars(args),
        )

    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # Training loop
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        # Scheduled teacher forcing
        if epoch <= args.teacher_forcing_warmup:
            tf_ratio = args.teacher_forcing_start - (
                (args.teacher_forcing_start - args.teacher_forcing_end)
                * (epoch - 1) / max(1, args.teacher_forcing_warmup - 1)
            )
        else:
            tf_ratio = args.teacher_forcing_end

        # Decoder freeze for memory warmup
        if epoch <= args.freeze_decoder_epochs:
            for name, param in model.named_parameters():
                if "sam_mask_decoder" in name or "sam_prompt_encoder" in name:
                    param.requires_grad = False
        elif epoch == args.freeze_decoder_epochs + 1:
            for name, param in model.named_parameters():
                if "sam_mask_decoder" in name or "sam_prompt_encoder" in name:
                    param.requires_grad = True
            logger.info("Unfroze decoder and prompt encoder")

        logger.info(f"\nEpoch {epoch}/{args.epochs} | TF ratio: {tf_ratio:.3f}")

        # Train
        train_metrics = train_one_epoch_memory(
            model, train_loader, optimizer, criterion, device, scaler,
            args.grad_clip, args.num_classes, args.ignore_index,
            teacher_forcing_ratio=tf_ratio,
            focal_loss_weight=args.focal_loss_weight,
            soft_dice_loss_weight=args.soft_dice_loss_weight,
        )
        logger.info(f"  Train: loss={train_metrics['loss']:.4f}, acc={train_metrics['pixel_accuracy']:.4f}")

        # Validate
        val_metrics = evaluate_memory(
            model, val_loader, criterion, device, args.num_classes, args.ignore_index
        )
        logger.info(f"  Val: loss={val_metrics['val_loss']:.4f}, acc={val_metrics['val_pixel_accuracy']:.4f}")

        scheduler.step()

        # Log to WandB
        if wandb_wrapper is not None:
            wandb_wrapper.log({
                "epoch": epoch,
                "teacher_forcing_ratio": tf_ratio,
                **{f"train/{k}": v for k, v in train_metrics.items()},
                **{f"val/{k}": v for k, v in val_metrics.items()},
                "lr": optimizer.param_groups[0]["lr"],
                "memory_lr": optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else 0,
            })

        # Save checkpoints
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val_loss": best_val_loss},
                save_path / "best_memory.pt",
            )
            logger.info(f"  Saved best checkpoint (val_loss={best_val_loss:.4f})")

        if epoch % args.save_every == 0:
            torch.save(
                {"model": model.state_dict(), "epoch": epoch},
                save_path / f"memory_epoch_{epoch}.pt",
            )

    # Save final checkpoint
    torch.save(
        {"model": model.state_dict(), "epoch": args.epochs},
        save_path / "last_memory.pt",
    )
    logger.info(f"Training complete. Checkpoints saved to {save_path}")


if __name__ == "__main__":
    main()
