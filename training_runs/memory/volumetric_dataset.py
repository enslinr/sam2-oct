#!/usr/bin/env python3
"""
Volumetric sequence dataset for memory-enabled SAM2 training.

Groups OCT images by volume (using per-volume directories from
prepare_volume_directories.py) and returns sequences of consecutive slices
for training with temporal memory propagation.
"""
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

import albumentations as A
import cv2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class VolumetricSequenceDataset(Dataset):
    """
    Dataset that returns sequences of consecutive slices from OCT volumes.

    Each __getitem__ returns a dict with:
        images: Tensor [seq_len, 3, H, W]
        masks: Tensor [seq_len, H, W] (int64 class labels)
        volume_id: str
        frame_indices: List[int]

    Args:
        volume_dir: Root directory containing per-volume subdirectories of images.
        mask_dir: Root directory containing per-volume subdirectories of masks.
        image_size: Target image size for the model.
        seq_len: Number of consecutive slices per sample.
        num_classes: Number of semantic classes.
        ignore_index: Mask value to ignore.
        augment: Whether to apply data augmentation.
        norm_mean: Normalization mean.
        norm_std: Normalization std.
        min_volume_length: Skip volumes shorter than this.
    """

    def __init__(
        self,
        volume_dir: Path,
        mask_dir: Path,
        image_size: int = 1024,
        seq_len: int = 3,
        num_classes: int = 6,
        ignore_index: int = 255,
        augment: bool = True,
        norm_mean: Tuple = IMAGENET_MEAN,
        norm_std: Tuple = IMAGENET_STD,
        min_volume_length: int = 3,
        rotate_angle: int = 5,
        bc_strength: float = 0.2,
        noise_std: float = 0.02,
    ) -> None:
        self.volume_dir = Path(volume_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.augment = augment
        self.norm_mean = norm_mean
        self.norm_std = norm_std

        # Discover volumes
        self.volumes = []  # List of (volume_id, [(img_path, mask_path), ...])
        for vol_subdir in sorted(self.volume_dir.iterdir()):
            if not vol_subdir.is_dir():
                continue
            vol_id = vol_subdir.name
            mask_subdir = self.mask_dir / vol_id
            if not mask_subdir.exists():
                continue

            # Get sorted frame files
            img_files = sorted(
                [f for f in vol_subdir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
            )
            if len(img_files) < min_volume_length:
                continue

            pairs = []
            for img_f in img_files:
                mask_f = mask_subdir / img_f.name
                if mask_f.exists():
                    pairs.append((img_f, mask_f))

            if len(pairs) >= min_volume_length:
                self.volumes.append((vol_id, pairs))

        if not self.volumes:
            raise ValueError(
                f"No valid volumes found in {volume_dir} "
                f"(need at least {min_volume_length} slices per volume)."
            )

        # Build index: each entry is (volume_idx, start_frame_idx)
        # so we can sample all possible starting positions
        self.index = []
        for vol_idx, (vol_id, pairs) in enumerate(self.volumes):
            max_start = len(pairs) - seq_len
            for start in range(max(1, max_start + 1)):
                self.index.append((vol_idx, start))

        # Augmentation pipeline (applied consistently to all frames in sequence)
        self.augmentations = self._build_augmentations(
            rotate_angle, bc_strength, noise_std
        ) if augment else None

        resampling = getattr(Image, "Resampling", None)
        if resampling is not None:
            self._image_resample = resampling.BILINEAR
            self._mask_resample = resampling.NEAREST
        else:
            self._image_resample = Image.BILINEAR
            self._mask_resample = Image.NEAREST

        logger.info(
            f"VolumetricSequenceDataset: {len(self.volumes)} volumes, "
            f"{len(self.index)} samples (seq_len={seq_len})"
        )

    def _build_augmentations(self, rotate_angle, bc_strength, noise_std):
        """Build augmentation pipeline for consistent sequence augmentation."""
        transforms = [
            A.HorizontalFlip(p=0.5),
        ]
        if rotate_angle > 0:
            transforms.append(
                A.Rotate(
                    limit=[-rotate_angle, rotate_angle],
                    interpolation=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_CONSTANT,
                    rotate_method="ellipse",
                    crop_border=False,
                    mask_interpolation=cv2.INTER_NEAREST,
                    fill=0,
                    fill_mask=0,
                    p=0.5,
                )
            )
        if noise_std > 0:
            transforms.append(
                A.GaussNoise(
                    std_range=[0.0, noise_std],
                    mean_range=[0, 0],
                    per_channel=False,
                    p=0.3,
                )
            )
        if bc_strength > 0:
            lower = max(0.0, 1.0 - bc_strength)
            upper = 1.0 + bc_strength
            transforms.append(
                A.ColorJitter(
                    brightness=[lower, upper],
                    contrast=[lower, upper],
                    saturation=[lower, upper],
                    hue=[-bc_strength, bc_strength],
                    p=0.5,
                )
            )
        return A.ReplayCompose(transforms)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict:
        vol_idx, start = self.index[idx]
        vol_id, pairs = self.volumes[vol_idx]

        # Clamp end to volume length
        end = min(start + self.seq_len, len(pairs))
        actual_len = end - start

        images = []
        masks = []
        frame_indices = []

        # Get augmentation replay for consistency
        replay_data = None

        for i in range(start, end):
            img_path, mask_path = pairs[i]

            # Load image and mask
            img = Image.open(img_path).convert("RGB")
            mask = Image.open(mask_path)
            img_np = np.array(img)
            mask_np = np.array(mask).astype(np.int64)
            if mask_np.ndim == 3:
                mask_np = mask_np[:, :, 0]

            # Apply augmentation (using replay for consistency across sequence)
            if self.augmentations is not None:
                if replay_data is None:
                    # First frame: generate the augmentation
                    result = self.augmentations(image=img_np, mask=mask_np)
                    replay_data = result["replay"]
                else:
                    # Subsequent frames: replay the same augmentation
                    result = A.ReplayCompose.replay(
                        replay_data, image=img_np, mask=mask_np
                    )
                img_np = result["image"]
                mask_np = result["mask"]

            # Convert to PIL for resize
            img_pil = Image.fromarray(img_np)
            mask_pil = Image.fromarray(mask_np.astype(np.uint8))

            # Resize
            img_pil = img_pil.resize(
                (self.image_size, self.image_size), self._image_resample
            )
            mask_pil = mask_pil.resize(
                (self.image_size, self.image_size), self._mask_resample
            )

            # Convert to tensor
            img_tensor = TF.to_tensor(img_pil)  # [3, H, W]
            if self.norm_mean and self.norm_std:
                img_tensor = TF.normalize(
                    img_tensor, mean=list(self.norm_mean), std=list(self.norm_std)
                )

            mask_tensor = torch.from_numpy(np.array(mask_pil)).long()

            images.append(img_tensor)
            masks.append(mask_tensor)
            frame_indices.append(i)

        # Pad if actual_len < seq_len (for volumes shorter than seq_len)
        while len(images) < self.seq_len:
            images.append(images[-1].clone())
            masks.append(masks[-1].clone())
            frame_indices.append(frame_indices[-1])

        return {
            "images": torch.stack(images, dim=0),      # [seq_len, 3, H, W]
            "masks": torch.stack(masks, dim=0),         # [seq_len, H, W]
            "volume_id": vol_id,
            "frame_indices": frame_indices,
        }


def build_volumetric_dataloaders(
    volume_root: Path,
    dataset_name: str,
    image_size: int = 1024,
    seq_len: int = 3,
    num_classes: int = 6,
    ignore_index: int = 255,
    batch_size: int = 1,
    num_workers: int = 4,
    norm_mean: Tuple = IMAGENET_MEAN,
    norm_std: Tuple = IMAGENET_STD,
) -> Tuple:
    """
    Build train and val dataloaders for volumetric sequence training.

    Args:
        volume_root: Root containing dataset_name/{split}/volumes/ and volume_masks/ dirs.
        dataset_name: "OCTA500" or "DME".
        ...

    Returns:
        (train_loader, val_loader)
    """
    train_vol_dir = volume_root / dataset_name / "train" / "volumes"
    train_mask_dir = volume_root / dataset_name / "train" / "volume_masks"
    val_vol_dir = volume_root / dataset_name / "val" / "volumes"
    val_mask_dir = volume_root / dataset_name / "val" / "volume_masks"

    train_dataset = VolumetricSequenceDataset(
        volume_dir=train_vol_dir,
        mask_dir=train_mask_dir,
        image_size=image_size,
        seq_len=seq_len,
        num_classes=num_classes,
        ignore_index=ignore_index,
        augment=True,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )

    val_dataset = VolumetricSequenceDataset(
        volume_dir=val_vol_dir,
        mask_dir=val_mask_dir,
        image_size=image_size,
        seq_len=seq_len,
        num_classes=num_classes,
        ignore_index=ignore_index,
        augment=False,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )

    pin_memory = torch.cuda.is_available()
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader
