#!/usr/bin/env python3
"""
Combined evaluation script for Semantic SAM2 with superset token mapping.

Evaluates a trained checkpoint on the test sets of all 8 OCT datasets using
the superset class-to-token mapping from the combined training script.

Metrics are computed in original image space (inverse-transformed logits).
Reports: average IoU, Dice, HD95 (excluding background), per-dataset, per-class.

Usage:
    python evaluate_combined_test.py --checkpoint path/to/checkpoint.pt
    python evaluate_combined_test.py --checkpoint path/to/checkpoint.pt --pad-only --center-pad
"""
from pathlib import Path

RUN_ON_WITS_CLUSTER = False

if RUN_ON_WITS_CLUSTER:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")
else:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")


# =============================================================================
# SUPERSET MAPPING CONFIGURATION (from combined training script)
# =============================================================================
K_SUPERSET = 13

SOURCE2IDX = {
    "NR206": 0, "Glaucoma": 1, "HCMS": 2, "DME": 3,
    "HEG": 4, "OCTA500": 5, "A2A_SDOCT_Control": 6, "A2A_SDOCT_AMD": 7,
}

# Superset class names for display
SUPERSET_CLASS_NAMES = {
    0: "Background", 1: "NFL", 2: "GCL", 3: "IPL", 4: "INL",
    5: "OPL", 6: "ONL", 7: "IS", 8: "OS", 9: "RPE",
    10: "Choroid", 11: "Optic Disc", 12: "Fluid",
}

MAP_NR206 = {0: [0, 10], 1: [1], 2: [2, 3], 3: [4], 4: [5], 5: [6], 6: [7], 7: [8], 8: [9]}
MAP_GLAUCOMA = {0: [0], 1: [1], 2: [2], 3: [3], 4: [4], 5: [5], 6: [6], 7: [7, 8], 8: [9], 9: [10], 10: [11]}
MAP_HCMS = {0: [0, 10], 1: [1], 2: [2, 3], 3: [4], 4: [5], 5: [6], 6: [7], 7: [8], 8: [9]}
MAP_DME = {0: [0, 10], 1: [1], 2: [2, 3], 3: [4], 4: [5], 5: [6], 6: [7, 8], 7: [9], 8: [12]}
MAP_HEG = {0: [0, 10], 1: [1], 2: [2, 3], 3: [4], 4: [5], 5: [6, 7], 6: [8], 7: [9]}
MAP_OCTA500 = {0: [0, 10], 1: [1, 2, 3], 2: [4, 5], 3: [6], 4: [7, 8], 5: [9]}
MAP_A2A_SDOCT = {0: [0, 10], 1: [1, 2, 3, 4, 5, 6, 7, 8], 2: [9]}

DATASET_MAPS = {
    "NR206": MAP_NR206, "Glaucoma": MAP_GLAUCOMA, "HCMS": MAP_HCMS,
    "DME": MAP_DME, "HEG": MAP_HEG, "OCTA500": MAP_OCTA500,
    "A2A_SDOCT_Control": MAP_A2A_SDOCT, "A2A_SDOCT_AMD": MAP_A2A_SDOCT,
}

# Dataset-local class names for per-class reporting
DATASET_CLASS_NAMES = {
    "NR206": {0: "BG", 1: "RNFL", 2: "GCL+IPL", 3: "INL", 4: "OPL", 5: "ONL", 6: "IS", 7: "OS", 8: "RPE"},
    "Glaucoma": {0: "BG", 1: "RNFL", 2: "GCL", 3: "IPL", 4: "INL", 5: "OPL", 6: "ONL", 7: "IS+OS", 8: "RPE"},
    "HCMS": {0: "BG", 1: "RNFL", 2: "GCL+IPL", 3: "INL", 4: "OPL", 5: "ONL", 6: "IS", 7: "OS", 8: "RPE"},
    "DME": {0: "BG", 1: "RNFL", 2: "GCL+IPL", 3: "INL", 4: "OPL", 5: "ONL", 6: "IS", 7: "OS+RPE"},
    "HEG": {0: "BG", 1: "RNFL", 2: "GCL+IPL", 3: "INL", 4: "OPL", 5: "ONL+IS", 6: "OS", 7: "RPE"},
    "OCTA500": {0: "BG", 1: "RNFL+GCL+IPL", 2: "INL+OPL", 3: "ONL+IS", 4: "OS", 5: "RPE"},
    "A2A_SDOCT_Control": {0: "BG", 1: "InnerRetina", 2: "RPE"},
    "A2A_SDOCT_AMD": {0: "BG", 1: "InnerRetina", 2: "RPE"},
}

DATASET_INCLUSION = {
    "NR206": "val_only", "Glaucoma": "train", "HCMS": "train", "DME": "train",
    "HEG": "val_only", "OCTA500": "train", "A2A_SDOCT_Control": "train", "A2A_SDOCT_AMD": "val_only",
}

DATASET_CONFIGS = {
    "NR206": {
        "num_classes": 9,
        "train_images": DATASETS_PATH / "NR206/train/img_unchanged",
        "train_masks": DATASETS_PATH / "NR206/train/mask_unchanged",
        "val_images": DATASETS_PATH / "NR206/val/img_unchanged",
        "val_masks": DATASETS_PATH / "NR206/val/mask_unchanged",
        "test_images": DATASETS_PATH / "NR206/test/img_unchanged",
        "test_masks": DATASETS_PATH / "NR206/test/mask_unchanged",
        "class_mapping": MAP_NR206,
        "subsample_per_volume": False,
    },
    "Glaucoma": {
        "num_classes": 11,
        "train_images": DATASETS_PATH / "Glaucoma (Disease)/train/img_unchanged",
        "train_masks": DATASETS_PATH / "Glaucoma (Disease)/train/mask_unchanged",
        "val_images": DATASETS_PATH / "Glaucoma (Disease)/val/img_unchanged",
        "val_masks": DATASETS_PATH / "Glaucoma (Disease)/val/mask_unchanged",
        "test_images": DATASETS_PATH / "Glaucoma (Disease)/test/img_unchanged",
        "test_masks": DATASETS_PATH / "Glaucoma (Disease)/test/mask_unchanged",
        "class_mapping": MAP_GLAUCOMA,
        "subsample_per_volume": False,
    },
    "HCMS": {
        "num_classes": 9,
        "train_images": DATASETS_PATH / "HCMS/train/img_unchanged",
        "train_masks": DATASETS_PATH / "HCMS/train/mask_unchanged",
        "val_images": DATASETS_PATH / "HCMS/val/img_unchanged",
        "val_masks": DATASETS_PATH / "HCMS/val/mask_unchanged",
        "test_images": DATASETS_PATH / "HCMS/test/img_unchanged",
        "test_masks": DATASETS_PATH / "HCMS/test/mask_unchanged",
        "class_mapping": MAP_HCMS,
        "subsample_per_volume": False,
    },
    "DME": {
        "num_classes": 9,
        "train_images": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/train/img_unchanged",
        "train_masks": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/train/mask_unchanged",
        "val_images": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/val/img_unchanged",
        "val_masks": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/val/mask_unchanged",
        "test_images": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/test/img_unchanged",
        "test_masks": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/test/mask_unchanged",
        "class_mapping": MAP_DME,
        "subsample_per_volume": False,
    },
    "HEG": {
        "num_classes": 8,
        "train_images": DATASETS_PATH / "HEG/Observer1/train/img_unchanged",
        "train_masks": DATASETS_PATH / "HEG/Observer1/train/mask_unchanged",
        "val_images": DATASETS_PATH / "HEG/Observer1/val/img_unchanged",
        "val_masks": DATASETS_PATH / "HEG/Observer1/val/mask_unchanged",
        "test_images": DATASETS_PATH / "HEG/Observer1/test/img_unchanged",
        "test_masks": DATASETS_PATH / "HEG/Observer1/test/mask_unchanged",
        "class_mapping": MAP_HEG,
        "subsample_per_volume": False,
    },
    "OCTA500": {
        "num_classes": 6,
        "train_images": DATASETS_PATH / "OCTA500/train/img_unchanged",
        "train_masks": DATASETS_PATH / "OCTA500/train/mask_unchanged",
        "val_images": DATASETS_PATH / "OCTA500/val/img_unchanged",
        "val_masks": DATASETS_PATH / "OCTA500/val/mask_unchanged",
        "test_images": DATASETS_PATH / "OCTA500/test/img_unchanged",
        "test_masks": DATASETS_PATH / "OCTA500/test/mask_unchanged",
        "class_mapping": MAP_OCTA500,
        "subsample_per_volume": True,
        "volume_id_pattern": r"^(\d+)_(\d+)$",
        "subsample_fraction": 0.025,
        "subsample_method": "evenly_spaced",
    },
    "A2A_SDOCT_Control": {
        "num_classes": 3,
        "train_images": DATASETS_PATH / "A2A_SDOCT/Control/train/img_unchanged",
        "train_masks": DATASETS_PATH / "A2A_SDOCT/Control/train/mask_unchanged",
        "val_images": DATASETS_PATH / "A2A_SDOCT/Control/val/img_unchanged",
        "val_masks": DATASETS_PATH / "A2A_SDOCT/Control/val/mask_unchanged",
        "test_images": DATASETS_PATH / "A2A_SDOCT/Control/test/img_unchanged",
        "test_masks": DATASETS_PATH / "A2A_SDOCT/Control/test/mask_unchanged",
        "class_mapping": MAP_A2A_SDOCT,
        "subsample_per_volume": True,
        "volume_id_pattern": r"^()(\d+)$",
        "subsample_fraction": 0.5,
        "subsample_method": "evenly_spaced",
    },
    "A2A_SDOCT_AMD": {
        "num_classes": 3,
        "train_images": DATASETS_PATH / "A2A_SDOCT/AMD/train/img_unchanged",
        "train_masks": DATASETS_PATH / "A2A_SDOCT/AMD/train/mask_unchanged",
        "val_images": DATASETS_PATH / "A2A_SDOCT/AMD/val/img_unchanged",
        "val_masks": DATASETS_PATH / "A2A_SDOCT/AMD/val/mask_unchanged",
        "test_images": DATASETS_PATH / "A2A_SDOCT/AMD/test/img_unchanged",
        "test_masks": DATASETS_PATH / "A2A_SDOCT/AMD/test/mask_unchanged",
        "class_mapping": MAP_A2A_SDOCT,
        "subsample_per_volume": True,
        "volume_id_pattern": r"^()(\d+)$",
        "subsample_fraction": 0.25,
        "subsample_method": "evenly_spaced",
    },
}


# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import csv
import json
import logging
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from tqdm import tqdm
import torchvision.transforms.functional as TF
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_erosion

from setup_imports import root_dir
from semantic_sam2.build_semantic_sam2 import build_semantic_sam2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
FILE_LIST_NAME = "file_list.json"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HEALTHY_MEAN = (0.238, 0.238, 0.238)
HEALTHY_STD = (0.168, 0.168, 0.168)

NORMALIZATION_PRESETS = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "healthy": (HEALTHY_MEAN, HEALTHY_STD),
}


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def resolve_normalization(name: Optional[str]):
    if name is None:
        return False, IMAGENET_MEAN, IMAGENET_STD
    key = name.strip().lower()
    if key in ("", "none", "null"):
        return False, IMAGENET_MEAN, IMAGENET_STD
    if key in NORMALIZATION_PRESETS:
        mean, std = NORMALIZATION_PRESETS[key]
        return True, mean, std
    raise ValueError(f"Unknown normalization preset '{name}'.")


def normalize_filename_stem(stem: str) -> str:
    for prefix in ("Image_", "Mask_", "image_", "mask_"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def get_image_files_fast(directory: Path) -> List[Path]:
    file_list_path = directory / FILE_LIST_NAME
    if file_list_path.exists():
        with open(file_list_path, "r") as f:
            data = json.load(f)
        # Support both list format and dict with 'files' key
        if isinstance(data, dict):
            filenames = data.get("files", [])
        else:
            filenames = data
        return [directory / fn for fn in filenames if (directory / fn).exists()]
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def apply_patient_aware_subsampling(
    pairs: List[Tuple[Path, Path]],
    volume_id_pattern: str,
    subsample_fraction: float,
    subsample_method: str = "evenly_spaced",
) -> List[Tuple[Path, Path]]:
    pattern = re.compile(volume_id_pattern)
    volumes = defaultdict(list)
    for pair in pairs:
        stem = normalize_filename_stem(pair[0].stem)
        match = pattern.match(stem)
        if match:
            vol_id = match.group(1) if match.group(1) else "all"
            volumes[vol_id].append(pair)
        else:
            volumes["_unmatched"].append(pair)

    result = []
    for vol_id, vol_pairs in sorted(volumes.items()):
        n_keep = max(1, int(len(vol_pairs) * subsample_fraction))
        if subsample_method == "evenly_spaced":
            indices = np.linspace(0, len(vol_pairs) - 1, n_keep, dtype=int)
            result.extend(vol_pairs[i] for i in indices)
        elif subsample_method == "random":
            chosen = np.random.choice(len(vol_pairs), n_keep, replace=False)
            result.extend(vol_pairs[i] for i in sorted(chosen))
        else:
            result.extend(vol_pairs[:n_keep])
    return result


# =============================================================================
# MAPPING TENSOR BUILDERS
# =============================================================================

def build_mapping_tensor(mapping_dict: Dict[int, List[int]], K: int, Nmax: int = None, device: str = "cpu") -> torch.Tensor:
    if Nmax is None:
        Nmax = max(mapping_dict.keys()) + 1
    M = torch.zeros(Nmax, K, dtype=torch.float32, device=device)
    for local_class, superset_ids in mapping_dict.items():
        M[local_class, torch.tensor(superset_ids, device=device)] = 1.0
    return M


def build_all_mapping_tensors(dataset_configs: Dict, K: int, device: str = "cpu") -> torch.Tensor:
    Nmax = max(config["num_classes"] for config in dataset_configs.values())
    mapping_tensors = []
    for source_name in SOURCE2IDX.keys():
        if source_name in dataset_configs:
            mapping_dict = dataset_configs[source_name]["class_mapping"]
            M = build_mapping_tensor(mapping_dict, K, Nmax, device)
        else:
            M = torch.eye(min(Nmax, K), dtype=torch.float32, device=device)
            if Nmax > K:
                M = F.pad(M, (0, 0, 0, Nmax - K))
        mapping_tensors.append(M)
    return torch.stack(mapping_tensors, dim=0)


# =============================================================================
# DATASET
# =============================================================================

class PairedImageMaskDataset(Dataset):
    """Dataset that pairs images and masks in separate directories."""

    def __init__(
        self,
        image_dir: Path,
        mask_dir: Path,
        image_size: int,
        num_classes: Optional[int] = None,
        ignore_index: Optional[int] = None,
        pad_only: bool = False,
        pad_center: bool = False,
        norm_mean: Tuple = IMAGENET_MEAN,
        norm_std: Tuple = IMAGENET_STD,
        apply_norm: bool = True,
        dataset_name: str = "default",
        subsample_per_volume: bool = False,
        volume_id_pattern: Optional[str] = None,
        subsample_fraction: float = 1.0,
        subsample_method: str = "evenly_spaced",
    ) -> None:
        self.dataset_name = dataset_name
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        mask_lookup = {}
        mask_candidates = get_image_files_fast(self.mask_dir)
        if not mask_candidates:
            raise ValueError(f"No mask files found under {self.mask_dir}")
        for mask_path in mask_candidates:
            normalized_stem = normalize_filename_stem(mask_path.stem)
            if normalized_stem not in mask_lookup:
                mask_lookup[normalized_stem] = mask_path

        image_candidates = get_image_files_fast(self.image_dir)
        if not image_candidates:
            raise ValueError(f"No image files found under {self.image_dir}")

        self.pairs = []
        for image_path in sorted(image_candidates):
            normalized_stem = normalize_filename_stem(image_path.stem)
            mask_path = mask_lookup.get(normalized_stem)
            if mask_path is not None:
                self.pairs.append((image_path, mask_path))

        if subsample_per_volume and volume_id_pattern and subsample_fraction < 1.0:
            self.pairs = apply_patient_aware_subsampling(
                self.pairs,
                volume_id_pattern=volume_id_pattern,
                subsample_fraction=subsample_fraction,
                subsample_method=subsample_method,
            )

        if not self.pairs:
            raise ValueError("No image/mask pairs found.")

        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.apply_norm = apply_norm
        self.image_size = image_size
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.pad_only = pad_only
        self.pad_center = pad_center

        resampling = getattr(Image, 'Resampling', None)
        if resampling is not None:
            self._image_resample = resampling.BILINEAR
            self._mask_resample = resampling.NEAREST
        else:
            self._image_resample = Image.BILINEAR
            self._mask_resample = Image.NEAREST

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        image_path, mask_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        image_np = np.array(image)
        mask_np = np.array(mask, dtype=np.uint8)

        if self.pad_only:
            padded_image_np, mask_array = self._pad_sample_numpy(image_np, mask_np)
            image = Image.fromarray(padded_image_np)
        else:
            image = Image.fromarray(image_np)
            mask = Image.fromarray(mask_np)
            mask = mask.resize((self.image_size, self.image_size), resample=self._mask_resample)
            mask_array = np.array(mask, dtype=np.int64)
            if mask_array.ndim == 3:
                mask_array = mask_array[..., 0]
            image = image.resize((self.image_size, self.image_size), resample=self._image_resample)

        mask_tensor = torch.tensor(mask_array, dtype=torch.long)
        if self.num_classes is not None:
            invalid = mask_tensor >= self.num_classes
            if invalid.any():
                if self.ignore_index is not None:
                    mask_tensor[invalid] = self.ignore_index
                else:
                    mask_tensor[invalid] = self.num_classes - 1
        if self.ignore_index is not None:
            negative = mask_tensor < 0
            if negative.any():
                mask_tensor[negative] = self.ignore_index

        image_tensor = TF.to_tensor(image)
        if self.apply_norm:
            image_tensor = TF.normalize(image_tensor, self.norm_mean, self.norm_std)

        source_idx = SOURCE2IDX.get(self.dataset_name, 0)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "dataset_name": self.dataset_name,
            "source_idx": source_idx,
        }

    def _pad_sample_numpy(self, image_np, mask_np):
        h, w = image_np.shape[:2]
        target = self.image_size
        pad_top = (target - h) // 2 if self.pad_center else 0
        pad_left = (target - w) // 2 if self.pad_center else 0
        padded_image = np.zeros((target, target, image_np.shape[2]), dtype=image_np.dtype)
        padded_image[pad_top:pad_top + h, pad_left:pad_left + w] = image_np
        if mask_np.ndim == 3:
            mask_np = mask_np[..., 0]
        mask_np = mask_np.astype(np.int64, copy=False)
        pad_fill = self.ignore_index if self.ignore_index is not None else 0
        padded_mask = np.full((target, target), pad_fill, dtype=np.int64)
        mask_h, mask_w = mask_np.shape
        mask_top = (target - mask_h) // 2 if self.pad_center else 0
        mask_left = (target - mask_w) // 2 if self.pad_center else 0
        padded_mask[mask_top:mask_top + mask_h, mask_left:mask_left + mask_w] = mask_np
        return padded_image, padded_mask


class NamedConcatDataset(ConcatDataset):
    def __init__(self, datasets, dataset_name: str):
        super().__init__(datasets)
        self.dataset_name = dataset_name


# =============================================================================
# MODEL HELPERS
# =============================================================================

def forward_semantic_logits(model, images):
    backbone_out = model.forward_image(images)
    _, vision_feats, _, feat_sizes = model._prepare_backbone_features(backbone_out)
    batch_size = images.size(0)
    if len(vision_feats) > 1:
        vision_feats[-1] = vision_feats[-1] + model.no_mem_embed
        high_res_features = [
            feat.permute(1, 2, 0).reshape(batch_size, feat.size(2), *size)
            for feat, size in zip(vision_feats[:-1], feat_sizes[:-1])
        ]
    else:
        high_res_features = None
    fused_features = vision_feats[-1].permute(1, 2, 0).reshape(
        batch_size, vision_feats[-1].size(2), *feat_sizes[-1]
    )
    sam_outputs = model._forward_sam_heads(
        backbone_features=fused_features,
        point_inputs=None,
        mask_inputs=None,
        high_res_features=high_res_features,
        multimask_output=False,
    )
    _, high_res_multimasks, _, _, _, _, _ = sam_outputs
    return high_res_multimasks


def inverse_transform_logits(logits, dataset_ref, orig_h, orig_w):
    target = dataset_ref.image_size
    if dataset_ref.pad_only:
        pad_top = (target - orig_h) // 2 if dataset_ref.pad_center else 0
        pad_left = (target - orig_w) // 2 if dataset_ref.pad_center else 0
        return logits[:, pad_top:pad_top + orig_h, pad_left:pad_left + orig_w]
    return F.interpolate(
        logits.unsqueeze(0), size=(orig_h, orig_w),
        mode="bilinear", align_corners=False,
    ).squeeze(0)


# =============================================================================
# METRIC COMPUTATION
# =============================================================================

def compute_hd95_for_class(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred_sum = pred_mask.sum()
    gt_sum = gt_mask.sum()
    if pred_sum == 0 and gt_sum == 0:
        return 0.0
    if pred_sum == 0 or gt_sum == 0:
        return float('inf')

    pred_dist = distance_transform_edt(~pred_mask)
    gt_dist = distance_transform_edt(~gt_mask)

    pred_boundary = pred_mask & ~binary_erosion(pred_mask)
    gt_boundary = gt_mask & ~binary_erosion(gt_mask)

    if pred_boundary.sum() == 0:
        pred_boundary = pred_mask
    if gt_boundary.sum() == 0:
        gt_boundary = gt_mask

    gt_to_pred_distances = pred_dist[gt_boundary]
    pred_to_gt_distances = gt_dist[pred_boundary]

    all_distances = np.concatenate([gt_to_pred_distances, pred_to_gt_distances])
    return float(np.percentile(all_distances, 95))


def compute_original_space_metrics_single(
    logits_i: torch.Tensor,
    mask_path: str,
    dataset_ref: "PairedImageMaskDataset",
    mapping_row: torch.Tensor,
    num_classes_local: int,
    ignore_index: Optional[int],
    eps: float = 1e-6,
    exclude_background: bool = True,
) -> Dict[str, Any]:
    """
    Compute IoU, Dice, and HD95 for a single sample in original image space.
    """
    orig_mask_np = np.array(Image.open(mask_path), dtype=np.int64)
    if orig_mask_np.ndim == 3:
        orig_mask_np = orig_mask_np[..., 0]
    orig_h, orig_w = orig_mask_np.shape

    orig_logits = inverse_transform_logits(logits_i, dataset_ref, orig_h, orig_w)

    K = orig_logits.shape[0]
    Nmax = mapping_row.shape[0]

    # Hard prediction in superset space, project to local
    pred_sup = orig_logits.argmax(dim=0)
    pred_sup_1h = F.one_hot(pred_sup, num_classes=K).float()
    mapping_t = mapping_row.t()
    pred_local = torch.matmul(pred_sup_1h.to(mapping_t.device), mapping_t)
    pred_local = (pred_local > 0).float().permute(2, 0, 1)  # [Nmax, H, W]

    # GT one-hot
    orig_mask = torch.tensor(orig_mask_np, dtype=torch.long)
    if num_classes_local is not None:
        invalid = orig_mask >= num_classes_local
        if invalid.any():
            if ignore_index is not None:
                orig_mask[invalid] = ignore_index
            else:
                orig_mask[invalid] = num_classes_local - 1
    if ignore_index is not None:
        negative = orig_mask < 0
        if negative.any():
            orig_mask[negative] = ignore_index

    valid = torch.ones_like(orig_mask, dtype=torch.bool)
    if ignore_index is not None:
        valid = orig_mask != ignore_index
    valid_f = valid.float().unsqueeze(0)

    gt_clamped = orig_mask.clamp(0, Nmax - 1)
    gt_1h = F.one_hot(gt_clamped, num_classes=Nmax).float().permute(2, 0, 1)
    gt_1h = gt_1h * valid_f
    pred_local = pred_local * valid_f

    present = gt_1h.sum(dim=(1, 2)) > 0

    # Per-class IoU, Dice, HD95
    inter = (pred_local * gt_1h).sum(dim=(1, 2))
    pred_sum = pred_local.sum(dim=(1, 2))
    gt_sum = gt_1h.sum(dim=(1, 2))
    union = pred_sum + gt_sum - inter

    iou = inter / (union + eps)
    dice = (2 * inter) / (pred_sum + gt_sum + eps)

    # Compute HD95 per class
    pred_local_np = pred_local.cpu().numpy()
    gt_1h_np = gt_1h.cpu().numpy()

    per_class = {}
    hd95_values = []
    start_class = 1 if exclude_background else 0

    for n in range(Nmax):
        if present[n].item():
            class_iou = iou[n].item()
            class_dice = dice[n].item()

            pred_bin = pred_local_np[n] > 0.5
            gt_bin = gt_1h_np[n] > 0.5
            class_hd95 = compute_hd95_for_class(pred_bin, gt_bin)

            per_class[n] = {
                'iou': class_iou,
                'dice': class_dice,
                'hd95': class_hd95,
                'present': True,
            }

            if n >= start_class and not np.isinf(class_hd95):
                hd95_values.append(class_hd95)

    # Mean metrics excluding background
    if exclude_background:
        mask = present.clone()
        mask[0] = False
    else:
        mask = present

    if mask.any():
        mean_iou = (iou * mask.float()).sum() / mask.float().sum()
        mean_dice = (dice * mask.float()).sum() / mask.float().sum()
    else:
        mean_iou = iou[present].mean() if present.any() else torch.tensor(0.0)
        mean_dice = dice[present].mean() if present.any() else torch.tensor(0.0)

    mean_hd95 = float(np.mean(hd95_values)) if hd95_values else float('inf')

    return {
        'dice_score': mean_dice.item(),
        'iou_score': mean_iou.item(),
        'hd95_score': mean_hd95,
        'per_class': per_class,
    }


# =============================================================================
# DATASET HELPER
# =============================================================================

def _get_any_subdataset(dataset):
    if isinstance(dataset, PairedImageMaskDataset):
        return dataset
    if hasattr(dataset, "datasets"):
        for sub in dataset.datasets:
            found = _get_any_subdataset(sub)
            if found is not None:
                return found
    return None


# =============================================================================
# MAIN EVALUATION
# =============================================================================

@torch.no_grad()
def evaluate_all(
    model,
    test_datasets: Dict[str, Dataset],
    device: torch.device,
    mapping_stack: torch.Tensor,
    ignore_index: Optional[int],
    batch_size: int = 2,
    num_workers: int = 2,
) -> Dict[str, Any]:
    """
    Evaluate model on all test datasets.

    Returns dict with global, per-dataset, and per-class metrics.
    """
    model.eval()

    # Per-dataset accumulators
    all_results = {}
    global_iou_sum, global_dice_sum, global_hd95_sum = 0.0, 0.0, 0.0
    global_hd95_count = 0
    global_count = 0

    for ds_name, dataset in test_datasets.items():
        logging.info(f"Evaluating '{ds_name}' ({len(dataset)} samples)...")

        dataset_ref = _get_any_subdataset(dataset)
        num_classes_local = DATASET_CONFIGS[ds_name]["num_classes"]

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
            drop_last=False,
        )

        ds_iou_sum, ds_dice_sum, ds_hd95_sum = 0.0, 0.0, 0.0
        ds_hd95_count = 0
        ds_count = 0
        per_class_accum = defaultdict(lambda: {'iou_sum': 0.0, 'dice_sum': 0.0, 'hd95_sum': 0.0, 'hd95_count': 0, 'count': 0})

        for batch in tqdm(loader, desc=f"  {ds_name}", dynamic_ncols=True):
            images = batch["image"].to(device, non_blocking=True)
            logits = forward_semantic_logits(model, images)
            batch_size_actual = images.size(0)

            for i in range(batch_size_actual):
                source_idx_val = SOURCE2IDX.get(ds_name, 0)
                mapping_row = mapping_stack[source_idx_val].cpu()

                sample_metrics = compute_original_space_metrics_single(
                    logits_i=logits[i].cpu(),
                    mask_path=batch["mask_path"][i],
                    dataset_ref=dataset_ref,
                    mapping_row=mapping_row,
                    num_classes_local=num_classes_local,
                    ignore_index=ignore_index,
                )

                ds_iou_sum += sample_metrics['iou_score']
                ds_dice_sum += sample_metrics['dice_score']
                if not np.isinf(sample_metrics['hd95_score']):
                    ds_hd95_sum += sample_metrics['hd95_score']
                    ds_hd95_count += 1
                ds_count += 1

                for class_idx, class_data in sample_metrics['per_class'].items():
                    per_class_accum[class_idx]['iou_sum'] += class_data['iou']
                    per_class_accum[class_idx]['dice_sum'] += class_data['dice']
                    per_class_accum[class_idx]['count'] += 1
                    if not np.isinf(class_data['hd95']):
                        per_class_accum[class_idx]['hd95_sum'] += class_data['hd95']
                        per_class_accum[class_idx]['hd95_count'] += 1

        # Finalize per-dataset
        ds_iou = ds_iou_sum / max(ds_count, 1)
        ds_dice = ds_dice_sum / max(ds_count, 1)
        ds_hd95 = ds_hd95_sum / max(ds_hd95_count, 1) if ds_hd95_count > 0 else float('inf')

        per_class_final = {}
        for class_idx, accum in sorted(per_class_accum.items()):
            cnt = max(accum['count'], 1)
            hd95_cnt = max(accum['hd95_count'], 1) if accum['hd95_count'] > 0 else 0
            per_class_final[class_idx] = {
                'iou': accum['iou_sum'] / cnt,
                'dice': accum['dice_sum'] / cnt,
                'hd95': accum['hd95_sum'] / hd95_cnt if hd95_cnt > 0 else float('inf'),
                'count': accum['count'],
            }

        all_results[ds_name] = {
            'iou': ds_iou,
            'dice': ds_dice,
            'hd95': ds_hd95,
            'count': ds_count,
            'per_class': per_class_final,
        }

        global_iou_sum += ds_iou_sum
        global_dice_sum += ds_dice_sum
        global_hd95_sum += ds_hd95_sum
        global_hd95_count += ds_hd95_count
        global_count += ds_count

        logging.info(f"  {ds_name}: IoU={ds_iou:.4f}  Dice={ds_dice:.4f}  HD95={ds_hd95:.2f}  ({ds_count} samples)")

    # Global averages (micro: weighted by sample count)
    global_iou = global_iou_sum / max(global_count, 1)
    global_dice = global_dice_sum / max(global_count, 1)
    global_hd95 = global_hd95_sum / max(global_hd95_count, 1) if global_hd95_count > 0 else float('inf')

    # Macro averages (equal weight per dataset)
    ds_ious = [d['iou'] for d in all_results.values()]
    ds_dices = [d['dice'] for d in all_results.values()]
    ds_hd95s = [d['hd95'] for d in all_results.values() if not np.isinf(d['hd95'])]
    macro_iou = float(np.mean(ds_ious)) if ds_ious else 0.0
    macro_dice = float(np.mean(ds_dices)) if ds_dices else 0.0
    macro_hd95 = float(np.mean(ds_hd95s)) if ds_hd95s else float('inf')

    return {
        'global_micro': {'iou': global_iou, 'dice': global_dice, 'hd95': global_hd95, 'count': global_count},
        'global_macro': {'iou': macro_iou, 'dice': macro_dice, 'hd95': macro_hd95, 'count': len(all_results)},
        'per_dataset': all_results,
    }


# =============================================================================
# PRINTING & SAVING
# =============================================================================

def print_results(results: Dict[str, Any]):
    micro = results['global_micro']
    macro = results['global_macro']
    print("\n" + "=" * 80)
    print("  COMBINED TEST EVALUATION RESULTS (excluding background)")
    print("=" * 80)
    print(f"  Macro Average (equal weight per dataset):")
    print(f"    IoU: {macro['iou']:.4f}  |  Dice: {macro['dice']:.4f}  |  HD95: {macro['hd95']:.2f}  |  Datasets={macro['count']}")
    print(f"  Micro Average (weighted by sample count):")
    print(f"    IoU: {micro['iou']:.4f}  |  Dice: {micro['dice']:.4f}  |  HD95: {micro['hd95']:.2f}  |  N={micro['count']}")
    print("-" * 80)

    # Per-dataset
    print("\n  PER-DATASET METRICS:")
    print(f"  {'Dataset':<25s}  {'IoU':>8s}  {'Dice':>8s}  {'HD95':>8s}  {'N':>6s}")
    print("  " + "-" * 60)
    for ds_name, ds_data in results['per_dataset'].items():
        hd95_str = f"{ds_data['hd95']:.2f}" if not np.isinf(ds_data['hd95']) else "inf"
        print(f"  {ds_name:<25s}  {ds_data['iou']:8.4f}  {ds_data['dice']:8.4f}  {hd95_str:>8s}  {ds_data['count']:6d}")

    # Per-class per dataset
    print("\n" + "=" * 80)
    print("  PER-CLASS METRICS (per dataset):")
    print("=" * 80)
    for ds_name, ds_data in results['per_dataset'].items():
        class_names = DATASET_CLASS_NAMES.get(ds_name, {})
        print(f"\n  {ds_name} ({ds_data['count']} samples):")
        print(f"    {'Class':<5s} {'Name':<15s}  {'IoU':>8s}  {'Dice':>8s}  {'HD95':>8s}  {'N':>5s}")
        print("    " + "-" * 55)
        for class_idx, class_data in sorted(ds_data['per_class'].items()):
            name = class_names.get(class_idx, f"c{class_idx}")
            hd95_str = f"{class_data['hd95']:.2f}" if not np.isinf(class_data['hd95']) else "inf"
            print(f"    {class_idx:<5d} {name:<15s}  {class_data['iou']:8.4f}  {class_data['dice']:8.4f}  {hd95_str:>8s}  {class_data['count']:5d}")
    print("=" * 80)


def save_results_csv(results: Dict[str, Any], output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Per-dataset summary
    summary_path = output_dir / "per_dataset_summary.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "iou", "dice", "hd95", "n_samples"])
        for ds_name, ds_data in results['per_dataset'].items():
            writer.writerow([ds_name, f"{ds_data['iou']:.6f}", f"{ds_data['dice']:.6f}",
                             f"{ds_data['hd95']:.4f}" if not np.isinf(ds_data['hd95']) else "inf",
                             ds_data['count']])
        macro = results['global_macro']
        micro = results['global_micro']
        writer.writerow(["MACRO_AVG", f"{macro['iou']:.6f}", f"{macro['dice']:.6f}",
                         f"{macro['hd95']:.4f}" if not np.isinf(macro['hd95']) else "inf",
                         macro['count']])
        writer.writerow(["MICRO_AVG", f"{micro['iou']:.6f}", f"{micro['dice']:.6f}",
                         f"{micro['hd95']:.4f}" if not np.isinf(micro['hd95']) else "inf",
                         micro['count']])
    logging.info(f"Per-dataset summary saved to {summary_path}")

    # Per-class details
    perclass_path = output_dir / "per_class_details.csv"
    with open(perclass_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "class_idx", "class_name", "iou", "dice", "hd95", "n_samples"])
        for ds_name, ds_data in results['per_dataset'].items():
            class_names = DATASET_CLASS_NAMES.get(ds_name, {})
            for class_idx, class_data in sorted(ds_data['per_class'].items()):
                name = class_names.get(class_idx, f"c{class_idx}")
                hd95_val = f"{class_data['hd95']:.4f}" if not np.isinf(class_data['hd95']) else "inf"
                writer.writerow([ds_name, class_idx, name,
                                 f"{class_data['iou']:.6f}", f"{class_data['dice']:.6f}",
                                 hd95_val, class_data['count']])
    logging.info(f"Per-class details saved to {perclass_path}")


# =============================================================================
# TEST DATASET BUILDER
# =============================================================================

def build_test_datasets(
    image_size: int,
    ignore_index: int,
    apply_norm: bool,
    norm_mean: Tuple,
    norm_std: Tuple,
    pad_only: bool,
    pad_center: bool,
) -> Dict[str, Dataset]:
    """Build test datasets for all included datasets following DATASET_INCLUSION logic."""
    test_datasets = {}

    for dataset_name, inclusion_mode in DATASET_INCLUSION.items():
        if inclusion_mode == "exclude":
            logging.info(f"Skipping '{dataset_name}' (excluded)")
            continue

        config = DATASET_CONFIGS[dataset_name]
        num_classes = config["num_classes"]
        subsample_per_volume = config.get("subsample_per_volume", False)
        volume_id_pattern = config.get("volume_id_pattern", None)
        subsample_fraction = config.get("subsample_fraction", 1.0)
        subsample_method = config.get("subsample_method", "evenly_spaced")

        ds_kwargs = dict(
            image_size=image_size,
            num_classes=num_classes,
            ignore_index=ignore_index,
            pad_only=pad_only,
            pad_center=pad_center,
            norm_mean=norm_mean,
            norm_std=norm_std,
            apply_norm=apply_norm,
            dataset_name=dataset_name,
            subsample_per_volume=subsample_per_volume,
            volume_id_pattern=volume_id_pattern,
            subsample_fraction=subsample_fraction,
            subsample_method=subsample_method,
        )

        # Always evaluate on test split only, regardless of inclusion_mode
        test_images = config.get("test_images")
        test_masks = config.get("test_masks")
        if test_images is None or test_masks is None or not test_images.exists() or not test_masks.exists():
            logging.warning(f"Skipping '{dataset_name}' (test paths missing)")
            continue

        ds = PairedImageMaskDataset(image_dir=test_images, mask_dir=test_masks, **ds_kwargs)
        test_datasets[dataset_name] = ds
        logging.info(f"  '{dataset_name}': {len(ds)} samples (test split)")

    return test_datasets


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate combined Semantic SAM2 model on all test datasets.")
    parser.add_argument("--checkpoint", type=str, default=r"/path/to/sam2-oct/checkpoints/trained_checkpoints/combined/my_mapping/my_mapping_AMD_excluded_from_training_last.pt",
                        help="Path to the trained checkpoint .pt file.")
    parser.add_argument("--config-file", type=str, default="configs/sam2.1/sam2.1_hiera_b+.yaml",
                        help="Hydra config for the backbone.")
    parser.add_argument("--num-superset-classes", type=int, default=K_SUPERSET,
                        help="Number of superset tokens (K).")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device.")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size.")
    parser.add_argument("--num-workers", type=int, default=4, help="Data loader workers.")
    parser.add_argument("--ignore-index", type=int, default=255, help="Ignore index.")
    parser.add_argument("--img-normalization", type=str, choices=["none", "imagenet", "healthy"],
                        default="imagenet", help="Normalization preset.")
    parser.add_argument("--pad-only", default=False, action="store_true",
                        help="Zero-pad instead of resize.")
    parser.add_argument("--center-pad", default=False, action="store_true",
                        help="Center content when padding.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory to save CSV results (default: next to checkpoint).")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    K = args.num_superset_classes

    # Resolve normalization
    apply_norm, norm_mean, norm_std = resolve_normalization(args.img_normalization)

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            logging.warning("CUDA unavailable; falling back to CPU.")
            device = torch.device("cpu")
    logging.info("Device: %s", device)

    # Build model
    hydra_overrides = [
        "++model._target_=semantic_sam2.semantic_sam2_components.SAM2Semantic",
        f"++model.num_classes={K}",
        "++model.num_maskmem=0",
        "++model.use_mask_input_as_output_without_sam=false",
        "++model.multimask_output_in_sam=false",
        "++model.pred_obj_scores=false",
        "++model.pred_obj_scores_mlp=false",
        "++model.fixed_no_obj_ptr=false",
    ]

    # Build model architecture without loading checkpoint (we load manually)
    logging.info("Building model architecture from '%s'", args.config_file)
    model = build_semantic_sam2(
        config_file=args.config_file,
        ckpt_path=None,
        device=str(device),
        mode="eval",
        hydra_overrides_extra=hydra_overrides,
        apply_postprocessing=False,
    )
    model.num_maskmem = 0
    model.use_mask_input_as_output_without_sam = False

    # Load trained checkpoint (saved as {'model_state': ..., 'epoch': ..., ...})
    logging.info("Loading trained checkpoint from '%s'", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location=str(device))
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state_dict = ckpt["model_state"]
        logging.info("Checkpoint epoch: %s, best_metric: %s",
                      ckpt.get("epoch"), ckpt.get("best_metric"))
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt

    # Strip '_orig_mod.' prefix from torch.compile() wrapped models
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace("_orig_mod.", "") if k.startswith("_orig_mod.") else k
        cleaned_state_dict[new_key] = v

    result = model.load_state_dict(cleaned_state_dict, strict=False)
    if result.missing_keys:
        logging.warning("Missing keys: %d - %s", len(result.missing_keys), result.missing_keys[:5])
    if result.unexpected_keys:
        logging.warning("Unexpected keys: %d - %s", len(result.unexpected_keys), result.unexpected_keys[:5])
    logging.info("Checkpoint loaded successfully (%d keys)", len(cleaned_state_dict))

    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    logging.info("Model parameters: %d", total_params)

    # Build mapping tensors
    mapping_stack = build_all_mapping_tensors(DATASET_CONFIGS, K, device=str(device))
    logging.info("Mapping tensor shape: %s", mapping_stack.shape)

    # Build test datasets
    logging.info("Building test datasets...")
    test_datasets = build_test_datasets(
        image_size=model.image_size,
        ignore_index=args.ignore_index,
        apply_norm=apply_norm,
        norm_mean=norm_mean,
        norm_std=norm_std,
        pad_only=args.pad_only,
        pad_center=args.center_pad,
    )

    if not test_datasets:
        logging.error("No test datasets found!")
        return

    total_samples = sum(len(ds) for ds in test_datasets.values())
    logging.info("Total test samples: %d across %d datasets", total_samples, len(test_datasets))

    # Run evaluation
    results = evaluate_all(
        model=model,
        test_datasets=test_datasets,
        device=device,
        mapping_stack=mapping_stack,
        ignore_index=args.ignore_index,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Print results
    print_results(results)

    # Save CSVs
    if args.output_dir is not None:
        output_dir = args.output_dir
    else:
        output_dir = Path(args.checkpoint).parent / "my_mapping_eval_results_AMD_exluded_from_training"
    save_results_csv(results, output_dir)

    logging.info("Evaluation complete.")


if __name__ == "__main__":
    main()
