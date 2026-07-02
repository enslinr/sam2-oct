#!/usr/bin/env python3
"""
Training script for Semantic SAM2 on paired image/mask segmentation datasets.

This script uses a SINGLE SHARED encoder and decoder with class-to-token mapping
to handle multiple datasets with different numbers of classes. Classes from each
dataset are mapped to a superset of tokens (K tokens total).
"""
from pathlib import Path

RUN_ON_WITS_CLUSTER = False
PROJECT_NAME = "2026_SAM2_Combined_uniOCTseg_mapping" #WandB project name
# PROJECT_NAME = "2026_SAM2_Combined_my_mapping" #WandB project name
# PROJECT_NAME = "test" #WandB project name
RUN_NAME = "superset_11_run1" # WandB run name
USE_WANDB = False
TEST_MODE = True  # When True, only use 5 samples per dataset for quick testing
TEST_MODE_SAMPLES = 5  # Number of samples per dataset in test mode

RUN_DESCRIPTION =   "Includes datasets in training and all in eval." \
                    "Uses subject level subsampling for OCTA500 with inclusion rate of 0.025." \
                    "Uses evenly spaced subsampling for A2A_SDOCT_Control (every 2nd, 50%) and A2A_SDOCT_AMD (every 4th, 25%)." \
                    "Uses weighted sampling for dataset to ensure equal contribution from each."


# --- Your cluster layout ---
if RUN_ON_WITS_CLUSTER:
    SAVE_PATH = Path(f"/path/to/sam2-oct/training_runs/Combined/2026_SAM2_uniOCTseg_mapping/{RUN_NAME}/results")    # scripts, small raw_data, checkpoints, logs
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")     # large processed/converted data and embeddings
else:
    SAVE_PATH = Path("/path/to/sam2-oct/training_runs/Combined/test_run_1")
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data") 


# =============================================================================
# CLASS-TO-TOKEN MAPPING CONFIGURATION
# =============================================================================
# The superset has K=13 tokens. Each dataset maps its local classes to these
# superset IDs. When classes overlap (e.g., same anatomical structure), they
# map to the same superset ID(s).
# =============================================================================

# Total number of superset tokens (shared decoder output channels)
K_SUPERSET = 11
# K_SUPERSET = 13

# Map source names to indices for batching
SOURCE2IDX = {
    "NR206": 0,
    "Glaucoma": 1,
    "HCMS": 2,
    "DME": 3,
    "HEG": 4,
    "OCTA500": 5,
    "A2A_SDOCT_Control": 6,
    "A2A_SDOCT_AMD": 7
}

# Superset:
# 0: None/ background
# 1: NFL
# 2: GCL
# 3: IPL
# 4: INL
# 5: OPL
# 6: ONL
# 7: IS (ISE,ISM,ELM+IS)
# 8: OS
# 9: RPE

# 10: Choroid
# 11: Optic disc
# 12: Fluid

# uniOCTseg Mapping
# Mapping from dataset-local class IDs to superset token IDs
MAP_NR206 = {
    0: [0],  # Background -> 0
    1: [1],      # RNFL -> 1
    2: [2, 3],   # GCL+IPL -> 2,3
    3: [4],      # INL -> 4
    4: [5],      # OPL -> 5
    5: [6],      # ONL -> 6
    6: [7],      # IS -> 7
    7: [8],      # OS -> 8
    8: [9],      # RPE -> 9
}

MAP_GLAUCOMA = {
    0: [0],      # Background -> 0
    1: [1],      # RNFL -> 1
    2: [2],      # GCL -> 2
    3: [3],      # IPL -> 3
    4: [4],      # INL -> 4
    5: [5],      # OPL -> 5
    6: [6],      # ONL -> 6
    7: [7, 8],   # IS+OS -> 7,8
    8: [9],      # RPE -> 9
}

MAP_HCMS = {
    0: [0],  # Background -> 0
    1: [1],      # RNFL -> 1
    2: [2,3],   # GCL+IPL -> 2,3
    3: [4],      # INL -> 4
    4: [5],      # OPL -> 5
    5: [6],   # ONL -> 6
    6: [7],      # IS -> 7
    7: [8],      # OS -> 8
    8: [9],     # RPE -> 9
}

MAP_DME = {
    0: [0],  # Background -> 0
    1: [1],      # RNFL -> 1
    2: [2, 3],   # GCL+IPL -> 2,3
    3: [4],      # INL -> 4
    4: [5],      # OPL -> 5
    5: [6],      # ONL -> 6
    6: [7],   # IS -> 7
    7: [8,9],      # OS,RPE -> 8,9

}

MAP_HEG = {
    0: [0],  # Background -> 0
    1: [1],      # RNFL -> 1
    2: [2, 3],   # GCL+IPL -> 2,3
    3: [4],      # INL -> 4
    4: [5],      # OPL -> 5
    5: [6,7],    # ONL+IS -> 6,7
    6: [8],      # OS -> 8
    7: [9],      # RPE -> 9
}

MAP_OCTA500 = {
    0: [0],     # Background -> 0
    1: [1, 2, 3],   # RNFL+GCL+IPL -> 1,2,3
    2: [4, 5],      # INL+OPL -> 4,5
    3: [6,7],         # ONL,IS -> 6,7
    4: [8],      # OS -> 8
    5: [9],         # RPE -> 9
}

MAP_A2A_SDOCT = {
    0: [0],           # Background -> 0
    1: [1, 2, 3, 4, 5, 6, 7, 8],   # Inner Retina (RNFL→ONL) -> 1,2,3,4,5,6,7,8
    2: [9],      # RPE -> 9
}


# # my Mapping
# # Mapping from dataset-local class IDs to superset token IDs
# MAP_NR206 = {
#     0: [0,10],  # Background -> 0
#     1: [1],      # RNFL -> 1
#     2: [2, 3],   # GCL+IPL -> 2,3
#     3: [4],      # INL -> 4
#     4: [5],      # OPL -> 5
#     5: [6],      # ONL -> 6
#     6: [7],      # IS -> 7
#     7: [8],      # OS -> 8
#     8: [9],      # RPE -> 9
# }

# MAP_GLAUCOMA = {
#     0: [0],      # Background -> 0
#     1: [1],      # RNFL -> 1
#     2: [2],      # GCL -> 2
#     3: [3],      # IPL -> 3
#     4: [4],      # INL -> 4
#     5: [5],      # OPL -> 5
#     6: [6],      # ONL -> 6
#     7: [7, 8],   # IS+OS -> 7,8
#     8: [9],      # RPE -> 9
#     9: [10],     # Choroid -> 10
#     10: [11],    # Optic disc -> 11
# }

# MAP_HCMS = {
#     0: [0,10],  # Background -> 0
#     1: [1],      # RNFL -> 1
#     2: [2,3],   # GCL+IPL -> 2,3
#     3: [4],      # INL -> 4
#     4: [5],      # OPL -> 5
#     5: [6],   # ONL -> 6
#     6: [7],      # IS -> 7
#     7: [8],      # OS -> 8
#     8: [9],     # RPE -> 9
# }

# MAP_DME = {
#     0: [0,10],  # Background -> 0
#     1: [1],      # RNFL -> 1
#     2: [2, 3],   # GCL+IPL -> 2,3
#     3: [4],      # INL -> 4
#     4: [5],      # OPL -> 5
#     5: [6],      # ONL -> 6
#     6: [7,8],   # IS,OS -> 7,8
#     7: [9],      # RPE -> 9

# }

# MAP_HEG = {
#     0: [0,10],  # Background -> 0
#     1: [1],      # RNFL -> 1
#     2: [2, 3],   # GCL+IPL -> 2,3
#     3: [4],      # INL -> 4
#     4: [5],      # OPL -> 5
#     5: [6,7],    # ONL+IS -> 6,7
#     6: [8],      # OS -> 8
#     7: [9],      # RPE -> 9
# }

# MAP_OCTA500 = {
#     0: [0,10],     # Background -> 0
#     1: [1, 2, 3],   # RNFL+GCL+IPL -> 1,2,3
#     2: [4, 5],      # INL+OPL -> 4,5
#     3: [6],         # ONL -> 6
#     4: [7,8],      # OS -> 8
#     5: [9],         # RPE -> 9
# }

# MAP_A2A_SDOCT = {
#     0: [0,10],           # Background -> 0
#     1: [1, 2, 3, 4, 5, 6, 7, 8],   # Inner Retina (RNFL→ONL) -> 1,2,3,4,5,6,7,8
#     2: [9],      # RPE -> 9
# }

# Dictionary of all mappings
DATASET_MAPS = {
    "NR206": MAP_NR206,
    "Glaucoma": MAP_GLAUCOMA,
    "HCMS": MAP_HCMS,
    "DME": MAP_DME,
    "HEG": MAP_HEG,
    "OCTA500": MAP_OCTA500,
    "A2A_SDOCT_Control": MAP_A2A_SDOCT,
    "A2A_SDOCT_AMD": MAP_A2A_SDOCT,
}


# =============================================================================
# FIXED VISUALIZATION IMAGES
# =============================================================================
# Selected by select_viz_images.py with seed=42.
# These image filenames (stems) are used by visualize_predictions_with_mapping
# to ensure the same images are visualized across training runs.
# =============================================================================
VIZ_IMAGES = {
    "NR206": ["NORMAL129", "NORMAL155", "NORMAL180"],
    "Glaucoma": ["10_L_06", "2_L_00", "6_R_01"],
    "HCMS": ["Image_ms08_spectralis_macula_v1_s1_R_000", "Image_ms15_spectralis_macula_v1_s1_R_000", "Image_ms19_spectralis_macula_v1_s1_R_000"],
    "DME": ["Image_Subject_4_006", "Image_Subject_4_021", "Image_Subject_4_031"],
    "HEG": ["Image_Subject4_000", "Image_Subject4_003", "Image_Subject4_006"],
    "OCTA500": ["Image_10009_001", "Image_10081_395", "Image_10396_054"],
    "A2A_SDOCT_Control": ["Image_00000", "Image_00201", "Image_00402"],
    "A2A_SDOCT_AMD": ["Image_00000", "Image_00452", "Image_00904"],
}


# =============================================================================
# DATASET INCLUSION CONFIGURATION
# =============================================================================
# Controls which datasets are included in training and/or validation.
# 
# Options for each dataset:
#   "train"    - Use train subset for training, val subset for validation
#   "val_only" - Use both train+val subsets combined for validation only (no training)
#   "exclude"  - Skip this dataset entirely
# =============================================================================

DATASET_INCLUSION = {
    "NR206": "val_only",           # Train on train split, validate on val split
    "Glaucoma": "train",        # Train on train split, validate on val split
    "HCMS": "train",            # Train on train split, validate on val split
    "DME": "train",             # Train on train split, validate on val split
    "HEG": "val_only",             # Train on train split, validate on val split
    "OCTA500": "train",         # Train on train split, validate on val split
    "A2A_SDOCT_Control": "train",  # Train on train split, validate on val split
    "A2A_SDOCT_AMD": "val_only",      # Train on train split, validate on val split
}


# =============================================================================
# DATASET CONFIGURATION
# =============================================================================
DATASET_CONFIGS = {
    "NR206": {
        "num_classes": 9,
        # "num_classes": 9,
        "train_images": DATASETS_PATH / "NR206/train/img_unchanged",
        "train_masks": DATASETS_PATH / "NR206/train/mask_unchanged",
        "val_images": DATASETS_PATH / "NR206/val/img_unchanged",
        "val_masks": DATASETS_PATH / "NR206/val/mask_unchanged",
        "test_images": DATASETS_PATH / "NR206/test/img_unchanged",
        "test_masks": DATASETS_PATH / "NR206/test/mask_unchanged",
        "use_split": None,
        "class_mapping": MAP_NR206,
    },
    "Glaucoma": {
        "num_classes": 9,
        # "num_classes": 11,
        "train_images": DATASETS_PATH / "Glaucoma (Disease)/train/img_unchanged",
        "train_masks": DATASETS_PATH / "Glaucoma (Disease)/train/mask_unchanged",
        "val_images": DATASETS_PATH / "Glaucoma (Disease)/val/img_unchanged",
        "val_masks": DATASETS_PATH / "Glaucoma (Disease)/val/mask_unchanged",
        "test_images": DATASETS_PATH / "Glaucoma (Disease)/test/img_unchanged",
        "test_masks": DATASETS_PATH / "Glaucoma (Disease)/test/mask_unchanged",
        "use_split": None,
        "class_mapping": MAP_GLAUCOMA,
    },
    "HCMS": {
        "num_classes": 9,
        # "num_classes": 9,
        "train_images": DATASETS_PATH / "HCMS/train/img_unchanged",
        "train_masks": DATASETS_PATH / "HCMS/train/mask_unchanged",
        "val_images": DATASETS_PATH / "HCMS/val/img_unchanged",
        "val_masks": DATASETS_PATH / "HCMS/val/mask_unchanged",
        "test_images": DATASETS_PATH / "HCMS/test/img_unchanged",
        "test_masks": DATASETS_PATH / "HCMS/test/mask_unchanged",
        "use_split": None,
        "class_mapping": MAP_HCMS,
    },
    "DME": {
        "num_classes": 8,
        # "num_classes": 9,
        "train_images": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/train/img_unchanged",
        "train_masks": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/train/mask_unchanged",
        "val_images": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/val/img_unchanged",
        "val_masks": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/val/mask_unchanged",
        "test_images": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/test/img_unchanged",
        "test_masks": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/test/mask_unchanged",
        "use_split": None,
        "class_mapping": MAP_DME,
    },
    "HEG": {
        "num_classes": 8,
        # "num_classes": 8,
        "train_images": DATASETS_PATH / "HEG/Observer1/train/img_unchanged",
        "train_masks": DATASETS_PATH / "HEG/Observer1/train/mask_unchanged",
        "val_images": DATASETS_PATH / "HEG/Observer1/val/img_unchanged",
        "val_masks": DATASETS_PATH / "HEG/Observer1/val/mask_unchanged",
        "test_images": DATASETS_PATH / "HEG/Observer1/test/img_unchanged",
        "test_masks": DATASETS_PATH / "HEG/Observer1/test/mask_unchanged",
        "use_split": None,
        "class_mapping": MAP_HEG,
    },
    "OCTA500": {
        "num_classes": 6,
        # "num_classes": 6,
        "train_images": DATASETS_PATH / "OCTA500/train/img_unchanged",
        "train_masks": DATASETS_PATH / "OCTA500/train/mask_unchanged",
        "val_images": DATASETS_PATH / "OCTA500/val/img_unchanged",
        "val_masks": DATASETS_PATH / "OCTA500/val/mask_unchanged",
        "test_images": DATASETS_PATH / "OCTA500/test/img_unchanged",
        "test_masks": DATASETS_PATH / "OCTA500/test/mask_unchanged",
        "use_split": None,
        "class_mapping": MAP_OCTA500,
        # Patient-aware subsampling: filename pattern Image_SUBJECT_SLICE.png
        "subsample_per_volume": True,
        "volume_id_pattern": r"^(\d+)_(\d+)$",  # Captures subject ID and slice number from normalized stem
        "subsample_fraction": 0.025,  # 2.5% of slices per patient (~10 out of 400)
        "subsample_method": "evenly_spaced",  # Options: "evenly_spaced", "random", "first_n"
    },
    "A2A_SDOCT_Control": {
        "num_classes": 3,
        # "num_classes": 3,
        "train_images": DATASETS_PATH / "A2A_SDOCT/Control/train/img_unchanged",
        "train_masks": DATASETS_PATH / "A2A_SDOCT/Control/train/mask_unchanged",
        "val_images": DATASETS_PATH / "A2A_SDOCT/Control/val/img_unchanged",
        "val_masks": DATASETS_PATH / "A2A_SDOCT/Control/val/mask_unchanged",
        "test_images": DATASETS_PATH / "A2A_SDOCT/Control/test/img_unchanged",
        "test_masks": DATASETS_PATH / "A2A_SDOCT/Control/test/mask_unchanged",
        "use_split": None,
        "class_mapping": MAP_A2A_SDOCT,
        # Subsampling: keep every 2nd image (50%) — filenames are Image_00000, Image_00001, ...
        "subsample_per_volume": True,
        "volume_id_pattern": r"^()(\d+)$",  # All images in one group, sorted by number
        "subsample_fraction": 0.5,
        "subsample_method": "evenly_spaced",
    },
    "A2A_SDOCT_AMD": {
        "num_classes": 3,
        # "num_classes": 3,
        "train_images": DATASETS_PATH / "A2A_SDOCT/AMD/train/img_unchanged",
        "train_masks": DATASETS_PATH / "A2A_SDOCT/AMD/train/mask_unchanged",
        "val_images": DATASETS_PATH / "A2A_SDOCT/AMD/val/img_unchanged",
        "val_masks": DATASETS_PATH / "A2A_SDOCT/AMD/val/mask_unchanged",
        "test_images": DATASETS_PATH / "A2A_SDOCT/AMD/test/img_unchanged",
        "test_masks": DATASETS_PATH / "A2A_SDOCT/AMD/test/mask_unchanged",
        "use_split": None,
        "class_mapping": MAP_A2A_SDOCT,
        # Subsampling: keep every 4th image (25%) — filenames are Image_00000, Image_00001, ...
        "subsample_per_volume": True,
        "volume_id_pattern": r"^()(\d+)$",  # All images in one group, sorted by number
        "subsample_fraction": 0.25,
        "subsample_method": "evenly_spaced",
    },
}


import argparse
import logging
import random
import inspect
import json
import re
import hashlib
import pickle
import os
from collections import defaultdict
from typing import Dict, Optional, Sequence, Tuple, List, Callable, Any

# File list constants for fast file discovery
FILE_LIST_NAME = "file_list.json"

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.cuda import amp
from torch.utils.data import DataLoader, Dataset, ConcatDataset, WeightedRandomSampler, Subset
from tqdm import tqdm
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import distance_transform_edt

import albumentations as A

from setup_imports import root_dir
from semantic_sam2.build_semantic_sam2 import build_semantic_sam2
from semantic_sam2.training_utils import FocalLossCEAligned
from semantic_sam2.wandb_wrapper import create_wandb_wrapper
from semantic_sam2.visualization_utils import (
    create_training_visualizer,
    visualize_from_probabilities,
)

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_datasets_by_mode(
    dataset_configs: Dict[str, Dict],
    inclusion_config: Dict[str, str],
) -> Tuple[List[str], List[str], List[str]]:
    """
    Categorize datasets based on inclusion mode.
    
    Args:
        dataset_configs: Dictionary of dataset configurations
        inclusion_config: Dictionary mapping dataset names to inclusion modes:
            - "train": Use train subset for training, val subset for validation
            - "val_only": Use both train+val subsets combined for validation only
            - "exclude": Skip this dataset entirely
            
    Returns:
        Tuple of (train_dataset_names, val_only_dataset_names, excluded_dataset_names)
    """
    train_datasets = []
    val_only_datasets = []
    excluded = []
    
    for ds_name in dataset_configs.keys():
        mode = inclusion_config.get(ds_name, "train")  # Default to train
        if mode == "train":
            train_datasets.append(ds_name)
        elif mode == "val_only":
            val_only_datasets.append(ds_name)
        elif mode == "exclude":
            excluded.append(ds_name)
        else:
            raise ValueError(f"Unknown inclusion mode '{mode}' for dataset '{ds_name}'. "
                           f"Valid modes are: 'train', 'val_only', 'exclude'")
    
    return train_datasets, val_only_datasets, excluded


class NamedConcatDataset(ConcatDataset):
    """
    ConcatDataset that preserves dataset_name attribute.
    
    This wrapper is used for val-only datasets where train+val splits are combined
    into a single validation dataset. It ensures the dataset_name is preserved
    for proper metric tracking and visualization.
    """
    def __init__(self, datasets: List[Dataset], dataset_name: str):
        super().__init__(datasets)
        self.dataset_name = dataset_name


def load_file_list(directory: Path) -> Optional[List[str]]:
    """
    Load a pre-generated file list from a directory.
    
    This function loads file lists created by generate_file_lists.py
    to speed up file discovery on cluster file systems.
    
    Args:
        directory: Path to directory containing file_list.json
        
    Returns:
        List of filenames if file_list.json exists, None otherwise
    """
    file_list_path = directory / FILE_LIST_NAME
    
    if not file_list_path.exists():
        return None
    
    try:
        with open(file_list_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get("files", [])
    except Exception:
        return None


def get_image_files_fast(directory: Path) -> List[Path]:
    """
    Get list of image files from a directory, preferring pre-generated file list.
    
    This function first checks for a file_list.json created by generate_file_lists.py.
    If found, it uses that list for fast file discovery. Otherwise, it falls back
    to os.scandir() for backwards compatibility.
    
    Args:
        directory: Path to img_unchanged or mask_unchanged directory
        
    Returns:
        List of Path objects for image files in the directory
    """
    # Try to load pre-generated file list first
    file_list = load_file_list(directory)
    
    if file_list is not None:
        logging.info(f"Using pre-generated file list for {directory} ({len(file_list)} files)")
        return [directory / filename for filename in file_list]
    
    # Fall back to scanning (for backwards compatibility)
    logging.info(f"No file list found, scanning directory: {directory}")
    return [
        Path(entry.path) for entry in os.scandir(directory)
        if entry.is_file() and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS
    ]

# Common prefixes to strip when matching image/mask filenames
FILENAME_PREFIXES_TO_STRIP = ("Image_", "Mask_", "image_", "mask_", "IMG_", "MSK_")

def normalize_filename_stem(stem: str) -> str:
    """
    Normalize a filename stem by stripping common image/mask prefixes.
    
    This allows matching files like:
    - Image_Subject2_000 <-> Mask_Subject2_000  -> Subject2_000
    - Image_hc01_spectralis_macula_v1_s1_R_000 <-> Mask_hc01_spectralis_macula_v1_s1_R_000
    
    Args:
        stem: The filename stem (without extension)
        
    Returns:
        Normalized stem with common prefixes removed
    """
    for prefix in FILENAME_PREFIXES_TO_STRIP:
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem

def apply_patient_aware_subsampling(
    pairs: List[Tuple[Path, Path]],
    volume_id_pattern: str,
    subsample_fraction: float,
    subsample_method: str = "evenly_spaced",
) -> List[Tuple[Path, Path]]:
    """
    Apply patient/volume-aware subsampling to reduce redundant data.
    
    Groups images by patient/volume ID extracted from filenames, then selects
    a subset of slices from each patient based on the specified method.
    
    Args:
        pairs: List of (image_path, mask_path) tuples
        volume_id_pattern: Regex pattern to extract (volume_id, slice_number) from normalized stem
        subsample_fraction: Fraction of slices to keep per patient (e.g., 0.025 = 2.5%)
        subsample_method: "evenly_spaced", "random", or "first_n"
        
    Returns:
        Subsampled list of pairs
    """
    if not pairs:
        return pairs
    
    pattern = re.compile(volume_id_pattern)
    
    # Group pairs by volume/patient ID
    volume_groups: Dict[str, List[Tuple[Path, Path, int]]] = defaultdict(list)
    ungrouped_pairs: List[Tuple[Path, Path]] = []
    
    for img_path, mask_path in pairs:
        normalized_stem = normalize_filename_stem(img_path.stem)
        match = pattern.match(normalized_stem)
        if match:
            volume_id = match.group(1)
            slice_num = int(match.group(2)) if match.lastindex >= 2 else 0
            volume_groups[volume_id].append((img_path, mask_path, slice_num))
        else:
            # Keep pairs that don't match the pattern
            ungrouped_pairs.append((img_path, mask_path))
    
    if not volume_groups:
        logging.warning("No files matched the volume ID pattern, returning all pairs")
        return pairs
    
    logging.info(f"Found {len(volume_groups)} unique patients/volumes")
    
    # Subsample from each volume
    subsampled_pairs: List[Tuple[Path, Path]] = []
    
    for volume_id, volume_pairs in sorted(volume_groups.items()):
        # Sort by slice number
        volume_pairs.sort(key=lambda x: x[2])
        total_slices = len(volume_pairs)
        num_to_select = max(1, int(total_slices * subsample_fraction))
        
        if subsample_method == "evenly_spaced":
            # Select evenly spaced slices
            if num_to_select >= total_slices:
                selected_indices = list(range(total_slices))
            else:
                step = total_slices / num_to_select
                selected_indices = [int(i * step) for i in range(num_to_select)]
        elif subsample_method == "random":
            selected_indices = sorted(random.sample(range(total_slices), min(num_to_select, total_slices)))
        elif subsample_method == "first_n":
            selected_indices = list(range(min(num_to_select, total_slices)))
        else:
            raise ValueError(f"Unknown subsample_method: {subsample_method}")
        
        for idx in selected_indices:
            img_path, mask_path, _ = volume_pairs[idx]
            subsampled_pairs.append((img_path, mask_path))
    
    # Add back ungrouped pairs
    subsampled_pairs.extend(ungrouped_pairs)
    
    original_count = len(pairs)
    subsampled_count = len(subsampled_pairs)
    logging.info(
        f"Patient-aware subsampling: {original_count} -> {subsampled_count} images "
        f"({100*subsampled_count/original_count:.1f}% retained, {len(volume_groups)} patients)"
    )
    
    return subsampled_pairs


def create_weighted_sampler(
    datasets: List[Dataset],
    target_samples_per_epoch: Optional[int] = None,
    balance_strategy: str = "equal_datasets",
) -> WeightedRandomSampler:
    """
    Create a WeightedRandomSampler to balance sampling across datasets.
    
    Args:
        datasets: List of datasets (each should have a `dataset_name` attribute)
        target_samples_per_epoch: Total samples per epoch. If None, uses sum of all dataset sizes.
        balance_strategy: 
            - "equal_datasets": Each dataset has equal probability of being sampled
            - "sqrt_balance": Weight inversely proportional to sqrt of dataset size
            
    Returns:
        WeightedRandomSampler instance
    """
    # Calculate weights for each sample
    weights = []
    dataset_sizes = [len(ds) for ds in datasets]
    total_samples = sum(dataset_sizes)
    
    if target_samples_per_epoch is None:
        # Default: sample as many as the smallest dataset * num_datasets for balance
        # Or use total but with balanced weights
        target_samples_per_epoch = total_samples
    
    logging.info(f"Creating weighted sampler with strategy: {balance_strategy}")
    logging.info(f"Dataset sizes: {dict(zip([getattr(ds, 'dataset_name', f'ds_{i}') for i, ds in enumerate(datasets)], dataset_sizes))}")
    
    if balance_strategy == "equal_datasets":
        # Each dataset gets equal weight regardless of size
        # Within a dataset, each sample has weight = 1/dataset_size
        # Total weight per dataset = 1.0
        num_datasets = len(datasets)
        for ds in datasets:
            ds_size = len(ds)
            sample_weight = 1.0 / (ds_size * num_datasets)
            weights.extend([sample_weight] * ds_size)
    elif balance_strategy == "sqrt_balance":
        # Weight inversely proportional to sqrt of dataset size
        # This partially compensates for size imbalance without fully equalizing
        sqrt_sizes = [np.sqrt(s) for s in dataset_sizes]
        total_sqrt = sum(sqrt_sizes)
        for ds, sqrt_s in zip(datasets, sqrt_sizes):
            ds_size = len(ds)
            dataset_weight = sqrt_s / total_sqrt
            sample_weight = dataset_weight / ds_size
            weights.extend([sample_weight] * ds_size)
    else:
        raise ValueError(f"Unknown balance_strategy: {balance_strategy}")
    
    # Normalize weights to sum to 1
    weights = np.array(weights)
    weights = weights / weights.sum()
    
    # Log effective samples per dataset
    cumsum = 0
    for ds in datasets:
        ds_size = len(ds)
        ds_weight = weights[cumsum:cumsum + ds_size].sum()
        expected_samples = ds_weight * target_samples_per_epoch
        ds_name = getattr(ds, 'dataset_name', 'unknown')
        logging.info(f"  {ds_name}: {ds_size} samples, weight={ds_weight:.4f}, expected/epoch={expected_samples:.0f}")
        cumsum += ds_size
    
    sampler = WeightedRandomSampler(
        weights=weights.tolist(),
        num_samples=target_samples_per_epoch,
        replacement=True,  # Required when target_samples > some dataset sizes
    )
    
    return sampler

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

HEALTHY_MEAN = (0.238, 0.238, 0.238)
HEALTHY_STD = (0.168, 0.168, 0.168)


NORMALIZATION_PRESETS: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "healthy": (HEALTHY_MEAN, HEALTHY_STD),
}


def build_mapping_tensor(mapping_dict: Dict[int, List[int]], K: int, Nmax: int = None, device: str = "cpu") -> torch.Tensor:
    """
    Build a mapping tensor from dataset-local classes to superset token IDs.
    
    Args:
        mapping_dict: Dict mapping local class IDs to lists of superset IDs
        K: Number of superset tokens (output channels)
        Nmax: Maximum number of local classes (if None, inferred from mapping_dict)
        device: Torch device
        
    Returns:
        Tensor of shape [Nmax, K] where M[local_id, superset_id] = 1.0 if mapped
    """
    if Nmax is None:
        Nmax = max(mapping_dict.keys()) + 1
    M = torch.zeros(Nmax, K, dtype=torch.float32, device=device)
    for local_class, superset_ids in mapping_dict.items():
        M[local_class, torch.tensor(superset_ids, device=device)] = 1.0
    return M  # [Nmax, K]


def build_all_mapping_tensors(dataset_configs: Dict, K: int, device: str = "cpu") -> torch.Tensor:
    """
    Build stacked mapping tensors for all datasets.
    
    Args:
        dataset_configs: Dict of dataset configurations with 'class_mapping' keys
        K: Number of superset tokens
        device: Torch device
        
    Returns:
        Tensor of shape [num_sources, Nmax, K]
    """
    # Find maximum number of classes across all datasets
    Nmax = max(config["num_classes"] for config in dataset_configs.values())
    
    mapping_tensors = []
    for source_name in SOURCE2IDX.keys():
        if source_name in dataset_configs:
            mapping_dict = dataset_configs[source_name]["class_mapping"]
            M = build_mapping_tensor(mapping_dict, K, Nmax, device)
        else:
            # Identity mapping for unknown sources
            M = torch.eye(min(Nmax, K), dtype=torch.float32, device=device)
            if Nmax > K:
                M = F.pad(M, (0, 0, 0, Nmax - K))
        mapping_tensors.append(M)
    
    return torch.stack(mapping_tensors, dim=0)  # [S, Nmax, K]


def resolve_normalization(name: Optional[str]) -> Tuple[bool, Tuple[float, float, float], Tuple[float, float, float]]:
    """
    Map a normalization preset name to mean/std tuples and whether normalization should be applied.
    """
    if name is None:
        return False, IMAGENET_MEAN, IMAGENET_STD
    if isinstance(name, str):
        key = name.strip().lower()
        if key in ("", "none", "null"):
            return False, IMAGENET_MEAN, IMAGENET_STD
        if key in NORMALIZATION_PRESETS:
            mean, std = NORMALIZATION_PRESETS[key]
            return True, mean, std
    raise ValueError(f"Unknown normalization preset '{name}'.")


def freeze_image_encoder_parameters(model):
    base_model = model.module if hasattr(model, 'module') else model
    frozen = 0
    for name, param in base_model.named_parameters():
        if name.startswith('image_encoder.'):
            if param.requires_grad:
                frozen += param.numel()
            param.requires_grad = False
    return frozen


def iter_with_progress(loader, desc):
    try:
        total = len(loader)
    except TypeError:
        total = None
    return tqdm(loader, desc=desc, total=total, dynamic_ncols=True)


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and Torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class PairedImageMaskDataset(Dataset):
    """Dataset that pairs images and masks located in separate directories."""

    def __init__(
        self,
        image_dir: Path,
        mask_dir: Path,
        image_size: int,
        num_classes: Optional[int] = None,
        ignore_index: Optional[int] = None,
        augment: bool = False,
        pad_only: bool = False,
        pad_center: bool = False,
        norm_mean: Tuple = IMAGENET_MEAN,
        norm_std: Tuple = IMAGENET_STD,
        apply_norm: bool = True,
        rotate_angle: int = 5,
        bc_strength: float = 0.2,
        noise_std: float = 0.0,
        blur_p: float = 0.0,
        blur_k: int = 3,
        elastic_p: float = 0.0,
        grid_p: float = 0.0,
        gamma_min: float = 0.9,
        gamma_max: float = 1.1,
        use_clahe: bool = False,
        hist_equalize: bool = False,
        fraction_data_to_include: float = 1.0,
        use_split: Optional[str] = None,
        dataset_name: str = "default",
        # Patient-aware subsampling parameters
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

    
        # Build mask lookup - use fast file discovery
        logging.info(f"Loading masks from: {self.mask_dir}")
        mask_lookup = {}
        mask_candidates = get_image_files_fast(self.mask_dir)
        if not mask_candidates:
            raise ValueError(f"No mask files found under {self.mask_dir}")
        for mask_path in mask_candidates:
            # Normalize stem by stripping common prefixes (e.g., "Mask_" -> "")
            normalized_stem = normalize_filename_stem(mask_path.stem)
            if normalized_stem in mask_lookup:
                logging.warning(
                    "Duplicate mask stem '%s' (normalized from '%s') found; keeping first instance.", 
                    normalized_stem, mask_path.stem
                )
                continue
            mask_lookup[normalized_stem] = mask_path

        # Load images - use fast file discovery
        logging.info(f"Loading images from: {self.image_dir}")
        if use_split == None:
            image_candidates = get_image_files_fast(self.image_dir)
        else:
            with open(use_split, "r") as file:
                content = file.readlines()
            # Optional: strip newline characters (\n) from each line
            lines = [line.strip() for line in content]
            lines = [line[8:] for line in lines] # Remove "Disease_"
            image_candidates = get_image_files_fast(self.image_dir)

        if not image_candidates:
            raise ValueError(f"No image files found under {self.image_dir}")

        self.pairs = []
        for image_path in sorted(image_candidates):
            # Normalize stem by stripping common prefixes (e.g., "Image_" -> "")
            normalized_stem = normalize_filename_stem(image_path.stem)
            mask_path = mask_lookup.get(normalized_stem)
            if mask_path is None:
                logging.warning(
                    "Skipping '%s' (normalized: '%s') because no matching mask was found.", 
                    image_path.name, normalized_stem
                )
                continue
            self.pairs.append((image_path, mask_path))

        # Save viz image pairs before any subsampling/truncation so they can be
        # re-added if they get removed by subsampling, fraction, or test mode.
        self._viz_pairs = self._find_viz_pairs()

        # Apply patient-aware subsampling if configured
        if subsample_per_volume and volume_id_pattern and subsample_fraction < 1.0:
            self.pairs = apply_patient_aware_subsampling(
                self.pairs,
                volume_id_pattern=volume_id_pattern,
                subsample_fraction=subsample_fraction,
                subsample_method=subsample_method,
            )

        # Apply fraction_data_to_include (after subsampling)
        if fraction_data_to_include < 1.0:
            pairs_in_dataset = len(self.pairs)
            slice_index = int(fraction_data_to_include * pairs_in_dataset)
            self.pairs = self.pairs[:slice_index]

        if not self.pairs:
            raise ValueError(
                "No image/mask pairs found. Ensure filenames match between directories."
            )

        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.apply_norm = apply_norm
        self.image_size = image_size
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.augment = augment
        self.rotate_angle = max(0, int(rotate_angle))
        self.bc_strength = max(0.0, float(bc_strength))
        self.noise_std = max(0.0, float(noise_std))
        self.blur_p = float(max(0.0, min(1.0, blur_p)))
        blur_kernel = int(blur_k)
        if blur_kernel % 2 == 0:
            blur_kernel += 1
        if blur_kernel < 3:
            blur_kernel = 3
        self.blur_kernel = blur_kernel
        self.elastic_p = float(max(0.0, min(1.0, elastic_p)))
        self.grid_p = float(max(0.0, min(1.0, grid_p)))
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        if self.gamma_min <= 0 or self.gamma_max <= 0 or self.gamma_min > self.gamma_max:
            raise ValueError("gamma_min and gamma_max must be positive with gamma_min <= gamma_max.")
        self.use_clahe = bool(use_clahe)
        self.hist_equalize = bool(hist_equalize)
        self.pad_only = pad_only
        if self.pad_only and self.ignore_index is None:
            raise ValueError("pad_only=True requires a valid ignore_index to mask padded pixels.")
        self.pad_center = pad_center
        if self.pad_center and not self.pad_only:
            raise ValueError("pad_center=True requires pad_only=True.")
        self.augmentations = self._build_augmentations() if augment else None
        self.use_cropping = False
        self.crop_frequency = 0.0
        self.crop_target_classes: list[int] = []
        self.crop_background_class = 0
        self.crop_min_margin = 123
        self.crop_min_crop = 256
        self.crop_extra_margin = 150
        self.crop_extra_down = 50
        self.crop_max_attempts = 50
        resampling = getattr(Image, 'Resampling', None)
        if resampling is not None:
            self._image_resample = resampling.BILINEAR
            self._mask_resample = resampling.NEAREST
        else:
            self._image_resample = Image.BILINEAR
            self._mask_resample = Image.NEAREST

    def __len__(self) -> int:
        return len(self.pairs)
    
    def get_original_size(self) -> Tuple:
        image_path, mask_path = self.pairs[0]
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)
        HW = image_np.shape[0:2]
        return HW

    def _find_viz_pairs(self) -> Dict[str, Tuple[Path, Path]]:
        """Find pairs matching VIZ_IMAGES stems so they can be preserved through truncation."""
        target_stems = VIZ_IMAGES.get(self.dataset_name, [])
        if not target_stems:
            return {}
        target_set = set(target_stems)
        return {
            img_path.stem: (img_path, mask_path)
            for img_path, mask_path in self.pairs
            if img_path.stem in target_set
        }

    def _load_sample_no_aug(self, image_path: Path, mask_path: Path) -> Dict[str, torch.Tensor]:
        """Load and preprocess an image/mask pair without augmentation (for visualization)."""
        image = Image.open(image_path).convert("RGB")
        if self.hist_equalize:
            image = ImageOps.equalize(image)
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

        image_tensor_unNorm = TF.to_tensor(image)
        if self.apply_norm:
            image_tensor = TF.normalize(image_tensor_unNorm, self.norm_mean, self.norm_std)
        else:
            image_tensor = image_tensor_unNorm

        source_idx = SOURCE2IDX.get(self.dataset_name, 0)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "unNorm_image": image_tensor_unNorm,
            "dataset_name": self.dataset_name,
            "source_idx": source_idx,
        }

    def _build_augmentations(self):
        transforms = [A.HorizontalFlip(p=0.8)]

        if self.rotate_angle > 0:
            transforms.append(
                A.Rotate(
                    limit=[-self.rotate_angle, self.rotate_angle],
                    interpolation=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_CONSTANT,
                    rotate_method="ellipse",
                    crop_border=False,
                    mask_interpolation=cv2.INTER_NEAREST,
                    fill=0,
                    fill_mask=0,
                    p=0.8,
                )
            )

        if self.blur_p > 0.0:
            transforms.append(
                A.GaussianBlur(
                    blur_limit=self.blur_kernel,
                    sigma_limit=[0.5, 3],
                    p=self.blur_p,
                )
            )

        if self.elastic_p > 0.0:
            transforms.append(
                A.ElasticTransform(
                    alpha=1.0,
                    sigma=50.0,
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=self.elastic_p,
                )
            )

        if self.grid_p > 0.0:
            transforms.append(
                A.GridDistortion(
                    num_steps=5,
                    distort_limit=0.3,
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=self.grid_p,
                )
            )

        if self.noise_std > 0.0:
            transforms.append(
                A.GaussNoise(
                    std_range=[0.0, self.noise_std],
                    mean_range=[0,0],
                    per_channel=False,
                    p=0.5,
                )
            )

        if self.use_clahe:
            transforms.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5))

        if self.bc_strength > 0.0:
            lower = max(0.0, 1.0 - self.bc_strength)
            upper = 1.0 + self.bc_strength
            transforms.append(
                A.ColorJitter(
                    brightness=[lower, upper],
                    contrast=[lower, upper],
                    saturation=[lower, upper],
                    hue=[-self.bc_strength, self.bc_strength],
                    p=0.8,
                )
            )

        gamma_min_int = max(1, int(round(self.gamma_min * 100)))
        gamma_max_int = max(gamma_min_int, int(round(self.gamma_max * 100)))
        transforms.append(
            A.RandomGamma(
                gamma_limit=(gamma_min_int, gamma_max_int),
                p=0.5,
            )
        )

        try:
            return A.Compose(transforms)
        except Exception as exc:  # pragma: no cover - defensive
            logging.warning(
                "Failed to initialize Albumentations pipeline (%s); using simple flip augmentations instead.",
                exc,
            )
            return None

    def configure_cropping(
        self,
        enabled: bool,
        crop_frequency: float,
        target_classes: Optional[Sequence[int]] = None,
        background_class: int = 0,
        min_margin: int = 123,
        min_crop: int = 256,
        extra_margin: int = 150,
        extra_down: int = 50,
        max_attempts: int = 50,
    ) -> None:
        self.use_cropping = enabled and crop_frequency > 0.0
        self.crop_frequency = float(np.clip(crop_frequency, 0.0, 1.0))
        self.crop_background_class = background_class
        self.crop_min_margin = min_margin
        self.crop_min_crop = min_crop
        self.crop_extra_margin = extra_margin
        self.crop_extra_down = extra_down
        self.crop_max_attempts = max(1, max_attempts)
        if target_classes:
            self.crop_target_classes = [
                int(cls) for cls in target_classes if int(cls) != background_class
            ]
        elif self.num_classes is not None and self.num_classes > 2:
            middle_class = self.num_classes // 2
            if middle_class == background_class and middle_class + 1 < self.num_classes:
                middle_class += 1
            self.crop_target_classes = [middle_class]
        else:
            self.crop_target_classes = []
        if self.use_cropping and not self.crop_target_classes:
            logging.warning(
                "Cropping enabled but no valid target classes found; disabling cropping."
            )
            self.use_cropping = False

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        image_path, mask_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB")
        if self.hist_equalize:
            image = ImageOps.equalize(image)
        mask = Image.open(mask_path)

        image_np = np.array(image)
        mask_np = np.array(mask, dtype=np.uint8)

        if self.augmentations is not None:
            augmented = self.augmentations(image=image_np, mask=mask_np)
            image_np = augmented["image"]
            mask_np = augmented["mask"]
            if mask_np.dtype != np.uint8:
                mask_np = mask_np.astype(np.uint8, copy=False)

        if self.use_cropping and random.random() < self.crop_frequency:
            cropped = self._maybe_apply_crop(image_np, mask_np)
            if cropped is not None:
                image_np, mask_np = cropped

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

        image_tensor_unNorm = TF.to_tensor(image)
        if self.apply_norm:
            image_tensor = TF.normalize(image_tensor_unNorm, self.norm_mean, self.norm_std)
        else:
            image_tensor = image_tensor_unNorm

        # Get source index for this dataset
        source_idx = SOURCE2IDX.get(self.dataset_name, 0)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "unNorm_image": image_tensor_unNorm,
            "dataset_name": self.dataset_name,
            "source_idx": source_idx,
        }

    def _pad_sample_numpy(
        self,
        image_np: np.ndarray,
        mask_np: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Zero-pad image and mask (ignore index) to the configured image_size."""
        h, w = image_np.shape[:2]
        target = self.image_size
        if h > target or w > target:
            raise ValueError(
                f"Pad-only mode requires image dimensions <= image_size ({target}); "
                f"received image size ({h}, {w})."
            )

        pad_top = (target - h) // 2 if self.pad_center else 0
        pad_left = (target - w) // 2 if self.pad_center else 0
        pad_bottom = pad_top + h
        pad_right = pad_left + w
        padded_image = np.zeros((target, target, image_np.shape[2]), dtype=image_np.dtype)
        padded_image[pad_top:pad_bottom, pad_left:pad_right] = image_np

        if mask_np.ndim == 3:
            mask_np = mask_np[..., 0]
        mask_np = mask_np.astype(np.int64, copy=False)
        pad_fill = self.ignore_index if self.ignore_index is not None else 0
        padded_mask = np.full((target, target), pad_fill, dtype=np.int64)
        mask_h, mask_w = mask_np.shape
        mask_top = (target - mask_h) // 2 if self.pad_center else 0
        mask_left = (target - mask_w) // 2 if self.pad_center else 0
        mask_bottom = mask_top + mask_h
        mask_right = mask_left + mask_w
        padded_mask[mask_top:mask_bottom, mask_left:mask_right] = mask_np
        return padded_image, padded_mask

    def _maybe_apply_crop(
        self, image_np: np.ndarray, mask_np: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self.crop_target_classes:
            return None

        candidate_classes = self.crop_target_classes.copy()
        random.shuffle(candidate_classes)
        for target_class in candidate_classes:
            try:
                bounds = self._sample_padded_crop(mask_np, target_class)
            except (RuntimeError, ValueError):
                continue
            if bounds is None:
                continue
            top, bottom, left, right = bounds
            cropped_img = image_np[top:bottom, left:right]
            cropped_mask = mask_np[top:bottom, left:right]
            if cropped_img.size == 0 or cropped_mask.size == 0:
                continue
            return cropped_img, cropped_mask
        return None

    def _sample_padded_crop(
        self, mask: np.ndarray, target_class: int
    ) -> Optional[Tuple[int, int, int, int]]:
        h, w = mask.shape[:2]
        coords = np.argwhere(mask == target_class)
        if coords.size == 0:
            raise ValueError(f"No pixels found for target class {target_class}.")

        min_margin = self.crop_min_margin
        valid = [
            (y, x)
            for y, x in coords
            if (min_margin <= y < h - min_margin) and (min_margin <= x < w - min_margin)
        ]
        if not valid:
            raise ValueError(
                f"No candidate pixels satisfy the margin constraint for class {target_class}."
            )

        background_class = self.crop_background_class
        for _ in range(self.crop_max_attempts):
            center_y, center_x = random.choice(valid)

            up = center_y
            while up >= 0 and mask[up, center_x] != background_class:
                up -= 1

            down = center_y
            while down < h and mask[down, center_x] != background_class:
                down += 1

            if up < 0 or down >= h:
                continue

            band_height = down - up - 1
            crop_size = max(band_height + self.crop_extra_margin + self.crop_extra_down, self.crop_min_crop)
            crop_size = min(crop_size, min(h, w))
            if crop_size < self.crop_min_crop:
                continue

            band_top = up + 1
            band_bottom = down - 1
            top_low = max(band_bottom + 1 - crop_size, 0)
            top_high = min(band_top, h - crop_size)
            if top_low > top_high:
                continue

            top = int(np.clip(center_y - crop_size // 2 + self.crop_extra_down, top_low, top_high))
            bottom = top + crop_size
            if bottom > h:
                shift = bottom - h
                top -= shift
                bottom -= shift
            top = max(top, 0)
            bottom = min(bottom, h)

            horizontal_size = crop_size
            left = int(np.clip(center_x - horizontal_size // 2, 0, w - horizontal_size))
            right = left + horizontal_size
            if right > w:
                shift = right - w
                left -= shift
                right -= shift
            left = max(left, 0)
            right = min(right, w)

            if bottom - top <= 0 or right - left <= 0:
                continue

            return top, bottom, left, right

        raise RuntimeError("Failed to sample a valid crop after multiple attempts.")


class SegmentationMetrics:
    """Utility to accumulate segmentation metrics across batches."""

    def __init__(self, num_classes: int, ignore_index: Optional[int] = None) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        self.total_correct = 0.0
        self.total_pixels = 0.0
        self.intersections = np.zeros(self.num_classes, dtype=np.float64)
        self.unions = np.zeros(self.num_classes, dtype=np.float64)
        self.pred_pixels = np.zeros(self.num_classes, dtype=np.float64)
        self.target_pixels = np.zeros(self.num_classes, dtype=np.float64)

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        logits = logits.detach()
        preds = logits.argmax(dim=1).cpu()
        targets = targets.detach().cpu()
        if self.ignore_index is not None:
            valid = targets != self.ignore_index
        else:
            valid = torch.ones_like(targets, dtype=torch.bool)
        valid_pixels = valid.sum().item()
        if valid_pixels == 0:
            return
        self.total_pixels += valid_pixels
        self.total_correct += ((preds == targets) & valid).sum().item()
        for class_idx in range(self.num_classes):
            pred_c = (preds == class_idx) & valid
            target_c = (targets == class_idx) & valid
            intersection = torch.logical_and(pred_c, target_c).sum().item()
            pred_sum = pred_c.sum().item()
            target_sum = target_c.sum().item()
            union = pred_sum + target_sum - intersection
            self.intersections[class_idx] += intersection
            self.unions[class_idx] += union
            self.pred_pixels[class_idx] += pred_sum
            self.target_pixels[class_idx] += target_sum

    def compute(self) -> Dict[str, float]:
        pixel_acc = (
            self.total_correct / self.total_pixels if self.total_pixels > 0 else 0.0
        )
        per_class_iou = {}
        per_class_dice = {}
        iou_values = []
        dice_values = []
        iou_values_excl_bg = []
        dice_values_excl_bg = []
        for class_idx in range(self.num_classes):
            intersection = self.intersections[class_idx]
            union = self.unions[class_idx]
            pred_sum = self.pred_pixels[class_idx]
            target_sum = self.target_pixels[class_idx]

            if union == 0 and pred_sum == 0 and target_sum == 0:
                iou = 1.0
            elif union > 0:
                iou = intersection / union
            else:
                iou = 0.0

            denom = pred_sum + target_sum
            if denom == 0:
                dice = 1.0
            else:
                dice = (2.0 * intersection) / denom

            per_class_iou[f"class_{class_idx}_iou"] = float(iou)
            per_class_dice[f"class_{class_idx}_dice"] = float(dice)
            iou_values.append(iou)
            dice_values.append(dice)
            if class_idx != 0:
                iou_values_excl_bg.append(iou)
                dice_values_excl_bg.append(dice)

        mean_iou = float(np.mean(iou_values)) if iou_values else 0.0
        mean_dice = float(np.mean(dice_values)) if dice_values else 0.0
        mean_iou_excl_bg = float(np.mean(iou_values_excl_bg)) if iou_values_excl_bg else mean_iou
        mean_dice_excl_bg = float(np.mean(dice_values_excl_bg)) if dice_values_excl_bg else mean_dice

        metrics = {
            "pixel_acc": float(pixel_acc),
            "iou_score": mean_iou,
            "iou_score_exclB": mean_iou_excl_bg,
            "dice_score": mean_dice,
            "dice_score_exclB": mean_dice_excl_bg,
            "mean_iou": mean_iou,
            "mean_dice": mean_dice,
        }
        metrics.update(per_class_iou)
        metrics.update(per_class_dice)
        return metrics


class GradientMonitor:
    """Track gradient norms for selected parameter groups each training step."""

    def __init__(self, model: torch.nn.Module) -> None:
        base_model = model.module if hasattr(model, "module") else model
        param_dict = dict(base_model.named_parameters())

        self.groups: Dict[str, list[torch.nn.Parameter]] = {}

        mask_names = [
            "sam_mask_decoder.mask_tokens.weight",
            "sam_mask_decoder.iou_token.weight",
        ]
        if getattr(base_model.sam_mask_decoder, "pred_obj_scores", False):
            mask_names.append("sam_mask_decoder.obj_score_token.weight")
        mask_params = [param_dict[name] for name in mask_names if name in param_dict]
        if mask_params:
            self.groups["mask_tokens"] = mask_params

        backbone_params = [
            param
            for name, param in param_dict.items()
            if name.startswith("image_encoder.") and param.requires_grad
        ]
        if backbone_params:
            self.groups["image_encoder"] = backbone_params

        decoder_params = [
            param
            for name, param in param_dict.items()
            if name.startswith("sam_mask_decoder.") and param.requires_grad
        ]
        if decoder_params:
            self.groups.setdefault("sam_mask_decoder", decoder_params)

        self._step_stats: Dict[str, list[tuple[float, float]]] = defaultdict(list)

    def start_epoch(self) -> None:
        self._step_stats = defaultdict(list)

    def record_step(self) -> None:
        if not self.groups:
            return
        for group_name, params in self.groups.items():
            norms = [
                param.grad.detach().norm()
                for param in params
                if param.grad is not None
            ]
            if not norms:
                continue
            stacked = torch.stack(norms)
            mean_val = stacked.mean().item()
            max_val = stacked.max().item()
            self._step_stats[group_name].append((mean_val, max_val))

    def end_epoch(self) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for group_name, stats in self._step_stats.items():
            if not stats:
                continue
            stats_arr = np.array(stats, dtype=np.float64)
            mean_series = stats_arr[:, 0]
            max_series = stats_arr[:, 1]
            metrics[f"grad_norm/{group_name}_mean"] = float(mean_series.mean())
            metrics[f"grad_norm/{group_name}_max"] = float(max_series.max())
            metrics[f"grad_norm/{group_name}_last"] = float(mean_series[-1])
        self._step_stats = defaultdict(list)
        return metrics


def inverse_transform_logits(
    logits: torch.Tensor,
    dataset: "PairedImageMaskDataset",
    orig_h: int,
    orig_w: int,
) -> torch.Tensor:
    """Map per-class logits from model (transformed) space back to original image space.

    Args:
        logits: (C, H, W) tensor in transformed space.
        dataset: The dataset instance (used to read transform settings).
        orig_h, orig_w: Original image dimensions before any transform.

    Returns:
        (C, orig_h, orig_w) tensor of logits at original resolution.
    """
    target = dataset.image_size

    if dataset.pad_only:
        pad_top = (target - orig_h) // 2 if dataset.pad_center else 0
        pad_left = (target - orig_w) // 2 if dataset.pad_center else 0
        return logits[:, pad_top:pad_top + orig_h, pad_left:pad_left + orig_w]

    # Stretch: resize back to original dimensions
    return F.interpolate(
        logits.unsqueeze(0), size=(orig_h, orig_w),
        mode="bilinear", align_corners=False,
    ).squeeze(0)


def forward_semantic_logits(model: torch.nn.Module, images: torch.Tensor, dataset_ids: Optional[List[str]] = None) -> torch.Tensor:
    """Run the Semantic SAM2 model and return per-class logits."""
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
        decoder_ids=dataset_ids,
    )
    _, high_res_multimasks, _, _, _, _, _ = sam_outputs
    return high_res_multimasks


def compute_union_ce_loss(
    logits: torch.Tensor,
    gt_mask: torch.Tensor,
    mapping_stack: torch.Tensor,
    source_indices: torch.Tensor,
    ignore_index: int = -1,
    probs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute union cross-entropy loss with class-to-token mapping.

    Args:
        logits: Model output [B, K, H, W] where K is superset size
        gt_mask: Ground truth masks with dataset-local class IDs [B, H, W]
        mapping_stack: Mapping tensors [S, Nmax, K]
        source_indices: Source index for each sample [B]
        ignore_index: Index to ignore in loss computation
        probs: Pre-computed softmax probabilities [B, K, H, W]. If None, computed from logits.

    Returns:
        Scalar loss tensor
    """
    device = logits.device
    B, K, H, W = logits.shape

    # Get per-sample mapping matrices
    M_b = mapping_stack[source_indices]  # [B, Nmax, K]
    Nmax = M_b.shape[1]

    # Create valid mask (ignore padding and ignore_index)
    valid_mask = (gt_mask >= 0) & (gt_mask < Nmax)
    if ignore_index is not None and ignore_index >= 0:
        valid_mask = valid_mask & (gt_mask != ignore_index)

    # Clamp gt_mask for indexing (invalid values will be masked out anyway)
    gt_clamped = gt_mask.clamp(0, Nmax - 1)

    # Convert GT to one-hot in dataset-local space
    onehot = F.one_hot(gt_clamped, num_classes=Nmax)  # [B, H, W, Nmax]
    onehot = onehot.to(dtype=logits.dtype, device=device)

    # Map to superset space: target[b,h,w,k] = sum over n of onehot[b,h,w,n] * M_b[b,n,k]
    target = torch.einsum('bhwn,bnk->bhwk', onehot, M_b)  # [B, H, W, K]
    target = target.permute(0, 3, 1, 2).contiguous()  # [B, K, H, W]

    # Compute softmax probabilities (reuse if provided)
    if probs is None:
        probs = torch.softmax(logits, dim=1)  # [B, K, H, W]

    # Union CE: probability of predicting ANY of the valid superset classes
    allowed_prob = (probs * target).sum(dim=1).clamp_min(1e-7)  # [B, H, W]

    # Apply valid mask and compute loss
    loss_per_pixel = -allowed_prob.log()  # [B, H, W]
    loss_per_pixel = loss_per_pixel * valid_mask.float()

    # Average over valid pixels
    num_valid = valid_mask.sum().clamp_min(1)
    loss = loss_per_pixel.sum() / num_valid

    return loss


def compute_merged_ce_loss(
    logits: torch.Tensor,
    gt_mask: torch.Tensor,
    mapping_stack: torch.Tensor,
    source_indices: torch.Tensor,
    ignore_index: int = -1,
) -> torch.Tensor:
    """
    Compute merged cross-entropy loss by collapsing superset logits to dataset-local classes.
    
    Args:
        logits: Model output [B, K, H, W] where K is superset size
        gt_mask: Ground truth masks with dataset-local class IDs [B, H, W]
        mapping_stack: Mapping tensors [S, Nmax, K]
        source_indices: Source index for each sample [B]
        ignore_index: Index to ignore in loss computation
        
    Returns:
        Scalar loss tensor
    """
    device = logits.device
    B, K, H, W = logits.shape
    
    # Get per-sample mapping matrices
    M_b = mapping_stack[source_indices]  # [B, Nmax, K]
    Nmax = M_b.shape[1]
    
    # Collapse superset logits into dataset-local logits via log-sum-exp
    # For each local class n, merge the logits of all superset classes k where M_b[n,k] > 0
    M_bool = (M_b > 0)  # [B, Nmax, K]
    
    # Mask out non-members by setting them to -inf before logsumexp
    # logits: [B, K, H, W] -> expand to [B, 1, K, H, W]
    # M_bool: [B, Nmax, K] -> expand to [B, Nmax, K, 1, 1]
    logits_exp = logits.unsqueeze(1)  # [B, 1, K, H, W]
    M_bool_exp = M_bool.unsqueeze(-1).unsqueeze(-1)  # [B, Nmax, K, 1, 1]
    
    masked_logits = logits_exp.masked_fill(~M_bool_exp, float('-inf'))  # [B, Nmax, K, H, W]
    merged_logits = torch.logsumexp(masked_logits, dim=2)  # [B, Nmax, H, W]
    
    # Rows with no members (padding classes) should be excluded from softmax
    invalid_rows = ~M_bool.any(dim=2)  # [B, Nmax]
    if invalid_rows.any():
        merged_logits = merged_logits.masked_fill(
            invalid_rows.unsqueeze(-1).unsqueeze(-1), float('-inf')
        )

    # Remap gt pixels that point to unmapped/padding classes or out-of-range values
    # to ignore_index, otherwise F.cross_entropy produces inf: -log(softmax(-inf)) = -log(0)
    gt_mask_safe = gt_mask.clone()
    needs_remap = (gt_mask_safe < 0) | (gt_mask_safe >= Nmax)
    if ignore_index is not None:
        needs_remap = needs_remap & (gt_mask_safe != ignore_index)
    # Also remap targets pointing to padding classes (no superset mapping)
    if invalid_rows.any():
        gt_clamped_idx = gt_mask_safe.clamp(0, Nmax - 1)
        target_is_padding = invalid_rows.gather(
            1, gt_clamped_idx.reshape(B, -1)
        ).reshape(B, H, W)
        needs_remap = needs_remap | target_is_padding
    if needs_remap.any():
        gt_mask_safe[needs_remap] = ignore_index

    # Standard cross-entropy over dataset-local classes
    loss = F.cross_entropy(merged_logits, gt_mask_safe, ignore_index=ignore_index)

    # Guard: if all pixels were ignored, cross_entropy returns NaN (0/0)
    if torch.isnan(loss) or torch.isinf(loss):
        return logits.new_tensor(0.0)

    return loss


def compute_dice_loss(
    logits: torch.Tensor,
    gt_mask: torch.Tensor,
    mapping_stack: torch.Tensor,
    source_indices: torch.Tensor,
    ignore_index: int = -1,
    eps: float = 1e-6,
    probs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute soft Dice loss in dataset-local space via union projection.
    
    Args:
        logits: Model output [B, K, H, W] where K is superset size
        gt_mask: Ground truth masks with dataset-local class IDs [B, H, W]
        mapping_stack: Mapping tensors [S, Nmax, K]
        source_indices: Source index for each sample [B]
        ignore_index: Index to ignore in loss computation
        eps: Small epsilon for numerical stability
        
    Returns:
        Scalar loss tensor
    """
    device = logits.device
    B, K, H, W = logits.shape
    
    # Get per-sample mapping matrices
    M_b = mapping_stack[source_indices]  # [B, Nmax, K]
    Nmax = M_b.shape[1]
    
    # Create valid mask to exclude padding/ignore_index pixels
    valid_mask = (gt_mask >= 0) & (gt_mask < Nmax)
    if ignore_index is not None and ignore_index >= 0:
        valid_mask = valid_mask & (gt_mask != ignore_index)
    valid_mask_float = valid_mask.float().unsqueeze(1)  # [B, 1, H, W]
    
    # Compute softmax probabilities in superset space (reuse if provided)
    if probs is None:
        probs = torch.softmax(logits, dim=1)  # [B, K, H, W]

    # Project probabilities to dataset-local space
    # p_union[b,n,h,w] = sum over k of probs[b,k,h,w] * M_b[b,n,k]
    p_union = torch.einsum('bkij,bnk->bnij', probs, M_b)  # [B, Nmax, H, W]

    # Apply valid mask to exclude ignored pixels from probability calculation
    p_union = p_union * valid_mask_float  # [B, Nmax, H, W]

    # Create GT one-hot in dataset-local space
    gt_clamped = gt_mask.clamp(0, Nmax - 1)
    gt_onehot = F.one_hot(gt_clamped, num_classes=Nmax)  # [B, H, W, Nmax]
    gt_onehot = gt_onehot.permute(0, 3, 1, 2).float()  # [B, Nmax, H, W]

    # Apply valid mask to exclude ignored pixels from GT
    gt_onehot = gt_onehot * valid_mask_float  # [B, Nmax, H, W]

    # Mask for present classes (only compute Dice for classes that appear in valid GT pixels)
    present = gt_onehot.sum(dim=(2, 3)) > 0  # [B, Nmax]

    # Compute Dice per class
    numer = 2 * (p_union * gt_onehot).sum(dim=(2, 3))  # [B, Nmax]
    denom = (p_union + gt_onehot).sum(dim=(2, 3)) + eps  # [B, Nmax]
    dice = numer / denom  # [B, Nmax]
    
    # Average over present classes per sample, then over batch
    dice_masked = (dice * present.float()).sum(dim=1) / present.float().sum(dim=1).clamp_min(1.0)
    loss_dice = 1.0 - dice_masked.mean()
    
    return loss_dice


def compute_iou_loss(
    logits: torch.Tensor,
    gt_mask: torch.Tensor,
    mapping_stack: torch.Tensor,
    source_indices: torch.Tensor,
    ignore_index: Optional[int] = -1,
    eps: float = 1e-6,
    probs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute soft IoU (Jaccard) loss in dataset-local space via union projection.

    Mirrors compute_dice_loss but uses IoU formula:
        IoU = intersection / (pred + gt - intersection + eps)

    Args:
        logits: Model output [B, K, H, W] where K is superset size
        gt_mask: Ground truth masks with dataset-local class IDs [B, H, W]
        mapping_stack: Mapping tensors [S, Nmax, K]
        source_indices: Source index for each sample [B]
        ignore_index: Index to ignore in loss computation
        eps: Small epsilon for numerical stability

    Returns:
        Scalar loss tensor
    """
    device = logits.device
    B, K, H, W = logits.shape

    # Get per-sample mapping matrices
    M_b = mapping_stack[source_indices]  # [B, Nmax, K]
    Nmax = M_b.shape[1]

    # Create valid mask to exclude padding/ignore_index pixels
    valid_mask = (gt_mask >= 0) & (gt_mask < Nmax)
    if ignore_index is not None and ignore_index >= 0:
        valid_mask = valid_mask & (gt_mask != ignore_index)
    valid_mask_float = valid_mask.float().unsqueeze(1)  # [B, 1, H, W]

    # Compute softmax probabilities in superset space (reuse if provided)
    if probs is None:
        probs = torch.softmax(logits, dim=1)  # [B, K, H, W]

    # Project probabilities to dataset-local space
    p_union = torch.einsum('bkij,bnk->bnij', probs, M_b)  # [B, Nmax, H, W]

    # Apply valid mask
    p_union = p_union * valid_mask_float  # [B, Nmax, H, W]

    # Create GT one-hot in dataset-local space
    gt_clamped = gt_mask.clamp(0, Nmax - 1)
    gt_onehot = F.one_hot(gt_clamped, num_classes=Nmax)  # [B, H, W, Nmax]
    gt_onehot = gt_onehot.permute(0, 3, 1, 2).float()  # [B, Nmax, H, W]

    # Apply valid mask
    gt_onehot = gt_onehot * valid_mask_float  # [B, Nmax, H, W]

    # Mask for present classes
    present = gt_onehot.sum(dim=(2, 3)) > 0  # [B, Nmax]

    # Compute IoU per class
    intersection = (p_union * gt_onehot).sum(dim=(2, 3))  # [B, Nmax]
    union = p_union.sum(dim=(2, 3)) + gt_onehot.sum(dim=(2, 3)) - intersection + eps  # [B, Nmax]
    iou = intersection / union  # [B, Nmax]

    # Average over present classes per sample, then over batch
    iou_masked = (iou * present.float()).sum(dim=1) / present.float().sum(dim=1).clamp_min(1.0)
    loss_iou = 1.0 - iou_masked.mean()

    return loss_iou


def compute_hd95_for_class(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """
    Compute the 95th percentile Hausdorff Distance (HD95) between prediction and ground truth
    for a single binary class mask.
    
    Uses distance transforms for efficient computation.
    
    Args:
        pred_mask: Binary prediction mask [H, W]
        gt_mask: Binary ground truth mask [H, W]
        
    Returns:
        HD95 distance in pixels. Returns inf if either mask is empty.
    """
    # Handle edge cases
    pred_sum = pred_mask.sum()
    gt_sum = gt_mask.sum()
    
    if pred_sum == 0 and gt_sum == 0:
        return 0.0  # Both empty - perfect match
    if pred_sum == 0 or gt_sum == 0:
        return float('inf')  # One empty - undefined distance
    
    # Get boundary pixels using morphological gradient
    # For pred: distance from GT boundary to pred boundary
    # For gt: distance from pred boundary to gt boundary
    
    # Compute distance transform of the complement (distance to foreground)
    pred_dist = distance_transform_edt(~pred_mask)
    gt_dist = distance_transform_edt(~gt_mask)
    
    # Get boundary pixels (edges of the masks)
    # Use simple edge detection: foreground pixels adjacent to background
    from scipy.ndimage import binary_erosion
    pred_boundary = pred_mask & ~binary_erosion(pred_mask)
    gt_boundary = gt_mask & ~binary_erosion(gt_mask)
    
    # If no boundary pixels (solid masks), use all foreground pixels
    if pred_boundary.sum() == 0:
        pred_boundary = pred_mask
    if gt_boundary.sum() == 0:
        gt_boundary = gt_mask
    
    # Compute directed Hausdorff distances
    # Distance from GT boundary points to nearest pred point
    gt_to_pred_distances = pred_dist[gt_boundary]
    # Distance from pred boundary points to nearest GT point
    pred_to_gt_distances = gt_dist[pred_boundary]
    
    # Combine all distances and take 95th percentile
    all_distances = np.concatenate([gt_to_pred_distances, pred_to_gt_distances])
    hd95 = np.percentile(all_distances, 95)
    
    return float(hd95)


def compute_metrics_with_mapping(
    logits: torch.Tensor,
    gt_mask: torch.Tensor,
    mapping_stack: torch.Tensor,
    source_indices: torch.Tensor,
    ignore_index: int = -1,
    eps: float = 1e-6,
    exclude_background: bool = True,
) -> Dict[str, float]:
    """
    Compute IoU, Dice, and HD95 metrics in dataset-local space via superset->local projection.
    Padding pixels (where gt_mask == ignore_index) are excluded from metric calculations.
    
    Args:
        logits: Model output [B, K, H, W] where K is superset size
        gt_mask: Ground truth masks with dataset-local class IDs [B, H, W]
        mapping_stack: Mapping tensors [S, Nmax, K]
        source_indices: Source index for each sample [B]
        ignore_index: Index to ignore in metrics computation (e.g., padding)
        eps: Small epsilon for numerical stability
        exclude_background: If True, exclude class 0 (background) from dice/iou/hd95 averages
        
    Returns:
        Dict with dice_score, iou_score, and hd95_score
    """
    device = logits.device
    B, K, H, W = logits.shape
    
    # Get per-sample mapping matrices
    M_b = mapping_stack[source_indices]  # [B, Nmax, K]
    Nmax = M_b.shape[1]
    
    # Create valid mask to exclude padding/ignore_index pixels
    valid_mask = torch.ones_like(gt_mask, dtype=torch.bool)
    if ignore_index is not None:
        valid_mask = gt_mask != ignore_index
    valid_mask_float = valid_mask.float().unsqueeze(1)  # [B, 1, H, W]
    
    # Hard predictions: argmax in superset space, then project to local
    pred_sup = logits.argmax(dim=1)  # [B, H, W]
    pred_sup_1h = F.one_hot(pred_sup, num_classes=K).permute(0, 3, 1, 2).float()  # [B, K, H, W]
    
    # Project to dataset-local space
    pred_local = torch.einsum('bkij,bnk->bnij', pred_sup_1h, M_b)  # [B, Nmax, H, W]
    pred_local = (pred_local > 0).float()
    
    # Apply valid mask to predictions (zero out padding regions)
    pred_local = pred_local * valid_mask_float  # [B, Nmax, H, W]
    
    # Create GT one-hot (clamp to valid range for indexing)
    gt_clamped = gt_mask.clamp(0, Nmax - 1)
    gt_onehot = F.one_hot(gt_clamped, num_classes=Nmax).permute(0, 3, 1, 2).float()  # [B, Nmax, H, W]
    
    # Apply valid mask to GT (zero out padding regions)
    gt_onehot = gt_onehot * valid_mask_float  # [B, Nmax, H, W]
    
    # Mask for present classes (only count valid pixels)
    present = gt_onehot.sum(dim=(2, 3)) > 0  # [B, Nmax]
    
    # Exclude background (class 0) from averaging if requested
    if exclude_background:
        # Create mask that excludes class 0: [B, Nmax] where index 0 is False
        non_background_mask = torch.ones(Nmax, dtype=torch.bool, device=device)
        non_background_mask[0] = False
        present_excl_bg = present & non_background_mask.unsqueeze(0)  # [B, Nmax]
    else:
        present_excl_bg = present
    
    # Compute Dice (only over valid pixels)
    inter = (pred_local * gt_onehot).sum(dim=(2, 3))
    denom = (pred_local + gt_onehot).sum(dim=(2, 3)) + eps
    dice = (2 * inter) / denom  # [B, Nmax]
    dice_masked = (dice * present_excl_bg.float()).sum(dim=1) / present_excl_bg.float().sum(dim=1).clamp_min(1.0)
    
    # Compute IoU (only over valid pixels)
    union = (pred_local + gt_onehot - pred_local * gt_onehot).sum(dim=(2, 3)) + eps
    iou = inter / union  # [B, Nmax]
    iou_masked = (iou * present_excl_bg.float()).sum(dim=1) / present_excl_bg.float().sum(dim=1).clamp_min(1.0)
    
    # Compute HD95 (per sample, per class, then average)
    # Note: HD95 is computed on CPU numpy arrays for each sample
    hd95_values = []
    pred_local_np = pred_local.cpu().numpy()
    gt_onehot_np = gt_onehot.cpu().numpy()
    present_excl_bg_np = present_excl_bg.cpu().numpy()
    
    for b in range(B):
        sample_hd95_list = []
        for n in range(Nmax):
            if present_excl_bg_np[b, n]:  # Only compute for present non-bg classes
                pred_bin = pred_local_np[b, n] > 0.5
                gt_bin = gt_onehot_np[b, n] > 0.5
                hd95_val = compute_hd95_for_class(pred_bin, gt_bin)
                if not np.isinf(hd95_val):  # Skip infinite values (empty masks)
                    sample_hd95_list.append(hd95_val)
        if sample_hd95_list:
            hd95_values.append(np.mean(sample_hd95_list))
    
    mean_hd95 = float(np.mean(hd95_values)) if hd95_values else float('inf')
    
    return {
        'dice_score': dice_masked.mean().item(),
        'iou_score': iou_masked.mean().item(),
        'hd95_score': mean_hd95,
    }


def compute_per_class_metrics_with_mapping(
    logits: torch.Tensor,
    gt_mask: torch.Tensor,
    mapping_stack: torch.Tensor,
    source_indices: torch.Tensor,
    ignore_index: int = -1,
    eps: float = 1e-6,
) -> Dict[int, Dict[str, float]]:
    """
    Compute per-class IoU and Dice metrics in dataset-local space.
    Returns metrics for ALL classes including class 0 (background).
    
    Args:
        logits: Model output [B, K, H, W] where K is superset size
        gt_mask: Ground truth masks with dataset-local class IDs [B, H, W]
        mapping_stack: Mapping tensors [S, Nmax, K]
        source_indices: Source index for each sample [B]
        ignore_index: Index to ignore in metrics computation (e.g., padding)
        eps: Small epsilon for numerical stability
        
    Returns:
        Dict mapping class_idx to {'iou': float, 'dice': float, 'present': bool}
    """
    device = logits.device
    B, K, H, W = logits.shape
    
    # Get per-sample mapping matrices
    M_b = mapping_stack[source_indices]  # [B, Nmax, K]
    Nmax = M_b.shape[1]
    
    # Create valid mask to exclude padding/ignore_index pixels
    valid_mask = torch.ones_like(gt_mask, dtype=torch.bool)
    if ignore_index is not None:
        valid_mask = gt_mask != ignore_index
    valid_mask_float = valid_mask.float().unsqueeze(1)  # [B, 1, H, W]
    
    # Hard predictions: argmax in superset space, then project to local
    pred_sup = logits.argmax(dim=1)  # [B, H, W]
    pred_sup_1h = F.one_hot(pred_sup, num_classes=K).permute(0, 3, 1, 2).float()  # [B, K, H, W]
    
    # Project to dataset-local space
    pred_local = torch.einsum('bkij,bnk->bnij', pred_sup_1h, M_b)  # [B, Nmax, H, W]
    pred_local = (pred_local > 0).float()
    
    # Apply valid mask to predictions (zero out padding regions)
    pred_local = pred_local * valid_mask_float  # [B, Nmax, H, W]
    
    # Create GT one-hot (clamp to valid range for indexing)
    gt_clamped = gt_mask.clamp(0, Nmax - 1)
    gt_onehot = F.one_hot(gt_clamped, num_classes=Nmax).permute(0, 3, 1, 2).float()  # [B, Nmax, H, W]
    
    # Apply valid mask to GT (zero out padding regions)
    gt_onehot = gt_onehot * valid_mask_float  # [B, Nmax, H, W]
    
    # Compute per-class metrics
    inter = (pred_local * gt_onehot).sum(dim=(0, 2, 3))  # [Nmax]
    pred_sum = pred_local.sum(dim=(0, 2, 3))  # [Nmax]
    gt_sum = gt_onehot.sum(dim=(0, 2, 3))  # [Nmax]
    union = pred_sum + gt_sum - inter  # [Nmax]
    
    # Present mask: class has pixels in GT
    present = gt_sum > 0  # [Nmax]
    
    per_class_metrics = {}
    for class_idx in range(Nmax):
        is_present = present[class_idx].item()
        if is_present:
            iou_val = (inter[class_idx] / (union[class_idx] + eps)).item()
            dice_val = (2 * inter[class_idx] / (pred_sum[class_idx] + gt_sum[class_idx] + eps)).item()
        else:
            # Class not present in this batch - return NaN to indicate no data
            iou_val = float('nan')
            dice_val = float('nan')
        
        per_class_metrics[class_idx] = {
            'iou': iou_val,
            'dice': dice_val,
            'present': is_present,
        }
    
    return per_class_metrics


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[amp.GradScaler],
    grad_clip: float,
    mapping_stack: torch.Tensor,
    ignore_index: Optional[int],
    ce_mix_alpha: float = 0.5,
    focal_loss_weight: float = 1.0,
    soft_dice_loss_weight: float = 1.0,
    soft_iou_loss_weight: float = 0.0,
    grad_monitor: Optional[GradientMonitor] = None,
    progress_desc: str = "Train",
    grad_accum_steps: int = 1,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """
    Train for one epoch using class-to-token mapping.

    Args:
        grad_accum_steps: Number of gradient accumulation steps. Effective batch size
                         is batch_size * grad_accum_steps. Default=1 (no accumulation).
        scheduler: Step-based LR scheduler. Stepped after each optimizer step (not each batch).

    Returns:
        Tuple of (global_metrics, per_source_metrics)
    """
    model.train()
    running_loss = torch.tensor(0.0, device=device)
    running_ce_union = torch.tensor(0.0, device=device)
    running_ce_merged = torch.tensor(0.0, device=device)
    running_dice = torch.tensor(0.0, device=device)
    running_iou = torch.tensor(0.0, device=device)
    num_samples = 0
    use_amp = scaler is not None and scaler.is_enabled()

    if grad_monitor is not None:
        grad_monitor.start_epoch()

    # Zero gradients at start
    optimizer.zero_grad(set_to_none=True)
    
    for batch_idx, batch in enumerate(iter_with_progress(dataloader, progress_desc)):
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)
        source_indices = torch.tensor(
            [SOURCE2IDX.get(name, 0) for name in batch["dataset_name"]],
            dtype=torch.long, device=device
        )
        
        # Determine if this is an accumulation step or optimizer step
        is_accumulating = (batch_idx + 1) % grad_accum_steps != 0

        if use_amp:
            with amp.autocast():
                logits = forward_semantic_logits(model, images, dataset_ids=None)

                # Check for NaN/Inf in model output
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    logging.warning("NaN/Inf in model logits at batch %d — skipping", batch_idx)
                    optimizer.zero_grad(set_to_none=True)
                    continue

                probs = torch.softmax(logits, dim=1)

                # Compute losses with mapping (shared probs avoids redundant softmax)
                # Only compute each loss if its weight is non-zero to avoid 0 * inf/NaN = NaN
                loss_ce_union = compute_union_ce_loss(
                    logits, targets, mapping_stack, source_indices, ignore_index, probs=probs
                ) if ce_mix_alpha > 0 else logits.new_tensor(0.0)
                loss_ce_merged = compute_merged_ce_loss(
                    logits, targets, mapping_stack, source_indices, ignore_index
                ) if ce_mix_alpha < 1 else logits.new_tensor(0.0)
                loss_dice = compute_dice_loss(
                    logits, targets, mapping_stack, source_indices, ignore_index, probs=probs
                ) if soft_dice_loss_weight > 0 else logits.new_tensor(0.0)
                loss_iou = compute_iou_loss(
                    logits, targets, mapping_stack, source_indices, ignore_index, probs=probs
                ) if soft_iou_loss_weight > 0 else logits.new_tensor(0.0)

                # Combined loss - scale by accumulation steps for correct averaging
                loss_ce = ce_mix_alpha * loss_ce_union + (1 - ce_mix_alpha) * loss_ce_merged
                total_loss = (focal_loss_weight * loss_ce
                              + soft_dice_loss_weight * loss_dice
                              + soft_iou_loss_weight * loss_iou) / grad_accum_steps

            # NaN guard: skip backward if loss is NaN to prevent poisoning the model
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                logging.warning(
                    "NaN/Inf loss at batch %d: ce_union=%.4f ce_merged=%.4f dice=%.4f iou=%.4f total=%.4f — skipping",
                    batch_idx, loss_ce_union.item(), loss_ce_merged.item(),
                    loss_dice.item(), loss_iou.item(), total_loss.item(),
                )
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(total_loss).backward()

            # Only step optimizer after accumulating enough gradients
            if not is_accumulating:
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
        else:
            logits = forward_semantic_logits(model, images, dataset_ids=None)

            # Check for NaN/Inf in model output
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                logging.warning("NaN/Inf in model logits at batch %d — skipping", batch_idx)
                optimizer.zero_grad(set_to_none=True)
                continue

            probs = torch.softmax(logits, dim=1)

            # Compute losses with mapping (shared probs avoids redundant softmax)
            # Only compute each loss if its weight is non-zero to avoid 0 * inf/NaN = NaN
            loss_ce_union = compute_union_ce_loss(
                logits, targets, mapping_stack, source_indices, ignore_index, probs=probs
            ) if ce_mix_alpha > 0 else logits.new_tensor(0.0)
            loss_ce_merged = compute_merged_ce_loss(
                logits, targets, mapping_stack, source_indices, ignore_index
            ) if ce_mix_alpha < 1 else logits.new_tensor(0.0)
            loss_dice = compute_dice_loss(
                logits, targets, mapping_stack, source_indices, ignore_index, probs=probs
            ) if soft_dice_loss_weight > 0 else logits.new_tensor(0.0)
            loss_iou = compute_iou_loss(
                logits, targets, mapping_stack, source_indices, ignore_index, probs=probs
            ) if soft_iou_loss_weight > 0 else logits.new_tensor(0.0)

            # Combined loss - scale by accumulation steps for correct averaging
            loss_ce = ce_mix_alpha * loss_ce_union + (1 - ce_mix_alpha) * loss_ce_merged
            total_loss = (focal_loss_weight * loss_ce
                          + soft_dice_loss_weight * loss_dice
                          + soft_iou_loss_weight * loss_iou) / grad_accum_steps

            # NaN guard: skip backward if loss is NaN to prevent poisoning the model
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                logging.warning(
                    "NaN/Inf loss at batch %d: ce_union=%.4f ce_merged=%.4f dice=%.4f iou=%.4f total=%.4f — skipping",
                    batch_idx, loss_ce_union.item(), loss_ce_merged.item(),
                    loss_dice.item(), loss_iou.item(), total_loss.item(),
                )
                optimizer.zero_grad(set_to_none=True)
                continue

            total_loss.backward()

            # Only step optimizer after accumulating enough gradients
            if not is_accumulating:
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

        if grad_monitor is not None and not is_accumulating:
            grad_monitor.record_step()

        batch_size = images.size(0)
        # Accumulate losses on GPU to avoid per-batch CPU sync
        running_loss += (total_loss.detach() * grad_accum_steps * batch_size)
        running_ce_union += (loss_ce_union.detach() * batch_size)
        running_ce_merged += (loss_ce_merged.detach() * batch_size)
        running_dice += (loss_dice.detach() * batch_size)
        running_iou += (loss_iou.detach() * batch_size)
        num_samples += batch_size
    
    # Handle any remaining accumulated gradients at the end of epoch
    # (if num_batches is not divisible by grad_accum_steps)
    remaining_batches = len(dataloader) % grad_accum_steps
    if remaining_batches != 0 and use_amp:
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()
    elif remaining_batches != 0:
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()

    # Single GPU->CPU sync at epoch end
    denom = max(num_samples, 1)
    avg_loss = (running_loss / denom).item()
    avg_ce_union = (running_ce_union / denom).item()
    avg_ce_merged = (running_ce_merged / denom).item()
    avg_dice = (running_dice / denom).item()
    avg_iou_loss = (running_iou / denom).item()

    global_metrics = {
        "loss": avg_loss,
        "avg_loss": avg_loss,
        "ce_union": avg_ce_union,
        "ce_merged": avg_ce_merged,
        "dice_loss": avg_dice,
        "iou_loss": avg_iou_loss,
    }

    if grad_monitor is not None:
        global_metrics.update(grad_monitor.end_epoch())

    return global_metrics, {}


@torch.no_grad()
def _get_any_subdataset(dataset) -> Optional["PairedImageMaskDataset"]:
    """Walk through ConcatDataset / NamedConcatDataset wrappers to find a PairedImageMaskDataset."""
    if isinstance(dataset, PairedImageMaskDataset):
        return dataset
    if hasattr(dataset, "datasets"):
        for sub in dataset.datasets:
            found = _get_any_subdataset(sub)
            if found is not None:
                return found
    return None


def _compute_original_space_metrics_single(
    logits_i: torch.Tensor,
    mask_path: str,
    dataset_ref: "PairedImageMaskDataset",
    mapping_row: torch.Tensor,
    num_classes_local: int,
    ignore_index: Optional[int],
    eps: float = 1e-6,
    exclude_background: bool = True,
) -> Dict[str, float]:
    """
    Compute IoU and Dice for a single sample in original image space.

    Args:
        logits_i: [K, H_model, W_model] superset logits for one sample.
        mask_path: Path to the original mask file on disk.
        dataset_ref: A PairedImageMaskDataset to read pad_only / image_size settings.
        mapping_row: [Nmax, K] mapping tensor for this sample's source.
        num_classes_local: Number of dataset-local classes.
        ignore_index: Ignore index for padding.
        eps: Numerical stability.
        exclude_background: If True, skip class 0 in the mean.

    Returns:
        Dict with 'dice_score' and 'iou_score'.
    """
    # Load original mask
    orig_mask_np = np.array(Image.open(mask_path), dtype=np.int64)
    if orig_mask_np.ndim == 3:
        orig_mask_np = orig_mask_np[..., 0]
    orig_h, orig_w = orig_mask_np.shape

    # Inverse-transform logits to original resolution
    orig_logits = inverse_transform_logits(logits_i, dataset_ref, orig_h, orig_w)  # [K, orig_h, orig_w]

    K = orig_logits.shape[0]
    Nmax = mapping_row.shape[0]

    # Hard prediction in superset space, project to local
    pred_sup = orig_logits.argmax(dim=0)  # [orig_h, orig_w]
    pred_sup_1h = F.one_hot(pred_sup, num_classes=K).float()  # [orig_h, orig_w, K]
    # Project: [orig_h, orig_w, K] @ [K, Nmax] -> [orig_h, orig_w, Nmax]
    mapping_t = mapping_row.t()  # [K, Nmax]
    pred_local = torch.matmul(pred_sup_1h.to(mapping_t.device), mapping_t)  # [orig_h, orig_w, Nmax]
    pred_local = (pred_local > 0).float().permute(2, 0, 1)  # [Nmax, orig_h, orig_w]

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

    # Valid mask
    valid = torch.ones_like(orig_mask, dtype=torch.bool)
    if ignore_index is not None:
        valid = orig_mask != ignore_index
    valid_f = valid.float().unsqueeze(0)  # [1, H, W]

    gt_clamped = orig_mask.clamp(0, Nmax - 1)
    gt_1h = F.one_hot(gt_clamped, num_classes=Nmax).float().permute(2, 0, 1)  # [Nmax, H, W]
    gt_1h = gt_1h * valid_f
    pred_local = pred_local * valid_f

    present = gt_1h.sum(dim=(1, 2)) > 0  # [Nmax]

    # Per-class IoU & Dice
    inter = (pred_local * gt_1h).sum(dim=(1, 2))  # [Nmax]
    pred_sum = pred_local.sum(dim=(1, 2))
    gt_sum = gt_1h.sum(dim=(1, 2))
    union = pred_sum + gt_sum - inter

    iou = inter / (union + eps)
    dice = (2 * inter) / (pred_sum + gt_sum + eps)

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

    # Per-class dict for accumulation
    per_class = {}
    for n in range(Nmax):
        if present[n].item():
            per_class[n] = {'iou': iou[n].item(), 'dice': dice[n].item(), 'present': True}

    return {
        'dice_score': mean_dice.item(),
        'iou_score': mean_iou.item(),
        'per_class': per_class,
    }


def _compute_model_space_metrics_batch(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mapping_stack: torch.Tensor,
    source_indices: torch.Tensor,
    dataset_names: list,
    ignore_index: Optional[int],
    eps: float = 1e-6,
    exclude_background: bool = True,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[int, Dict[str, float]]]]:
    """
    Compute hard-prediction Dice/IoU in model space (no resize, no disk I/O).

    Works on the full batch at once, staying on GPU.

    Returns:
        source_results: {ds_name: {'dice_sum': float, 'iou_sum': float, 'count': int}}
        per_class_results: {ds_name: {class_idx: {'iou_sum': float, 'dice_sum': float, 'count': int}}}
    """
    B, K, H, W = logits.shape
    M_b = mapping_stack[source_indices]  # [B, Nmax, K]
    Nmax = M_b.shape[1]

    # Hard predictions in superset space -> one-hot -> project to local
    pred_sup = logits.argmax(dim=1)  # [B, H, W]
    pred_sup_1h = F.one_hot(pred_sup, num_classes=K).float()  # [B, H, W, K]
    # [B, H, W, K] x [B, Nmax, K] -> [B, Nmax, H, W]
    pred_local = torch.einsum('bhwk,bnk->bnhw', pred_sup_1h, M_b)
    pred_local = (pred_local > 0).float()  # [B, Nmax, H, W]

    # GT one-hot in local space
    valid_mask = (targets >= 0) & (targets < Nmax)
    if ignore_index is not None:
        valid_mask = valid_mask & (targets != ignore_index)
    valid_f = valid_mask.float().unsqueeze(1)  # [B, 1, H, W]

    gt_clamped = targets.clamp(0, Nmax - 1)
    gt_1h = F.one_hot(gt_clamped, num_classes=Nmax).float().permute(0, 3, 1, 2)  # [B, Nmax, H, W]
    gt_1h = gt_1h * valid_f
    pred_local = pred_local * valid_f

    # Per-sample, per-class IoU & Dice
    inter = (pred_local * gt_1h).sum(dim=(2, 3))  # [B, Nmax]
    pred_sum = pred_local.sum(dim=(2, 3))
    gt_sum = gt_1h.sum(dim=(2, 3))
    union = pred_sum + gt_sum - inter

    iou = inter / (union + eps)  # [B, Nmax]
    dice = (2 * inter) / (pred_sum + gt_sum + eps)  # [B, Nmax]

    present = gt_1h.sum(dim=(2, 3)) > 0  # [B, Nmax]

    # Accumulate per-source
    source_results: Dict[str, Dict[str, float]] = {}
    per_class_results: Dict[str, Dict[int, Dict[str, float]]] = {}

    for i in range(B):
        ds_name = dataset_names[i]
        mask = present[i].clone()
        if exclude_background:
            mask[0] = False

        if mask.any():
            mean_iou = (iou[i] * mask.float()).sum() / mask.float().sum()
            mean_dice = (dice[i] * mask.float()).sum() / mask.float().sum()
        elif present[i].any():
            mean_iou = iou[i][present[i]].mean()
            mean_dice = dice[i][present[i]].mean()
        else:
            mean_iou = torch.tensor(0.0)
            mean_dice = torch.tensor(0.0)

        if ds_name not in source_results:
            source_results[ds_name] = {'dice_sum': 0.0, 'iou_sum': 0.0, 'count': 0}
        source_results[ds_name]['dice_sum'] += mean_dice.item()
        source_results[ds_name]['iou_sum'] += mean_iou.item()
        source_results[ds_name]['count'] += 1

        if ds_name not in per_class_results:
            per_class_results[ds_name] = {}
        for c in range(Nmax):
            if present[i, c]:
                if c not in per_class_results[ds_name]:
                    per_class_results[ds_name][c] = {'iou_sum': 0.0, 'dice_sum': 0.0, 'count': 0}
                per_class_results[ds_name][c]['iou_sum'] += iou[i, c].item()
                per_class_results[ds_name][c]['dice_sum'] += dice[i, c].item()
                per_class_results[ds_name][c]['count'] += 1

    return source_results, per_class_results


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    mapping_stack: torch.Tensor,
    ignore_index: Optional[int],
    ce_mix_alpha: float = 0.5,
    focal_loss_weight: float = 1.0,
    soft_dice_loss_weight: float = 1.0,
    soft_iou_loss_weight: float = 0.0,
    progress_desc: str = "Val",
    dataset_configs: Optional[Dict] = None,
    full_metrics: bool = False,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], Dict[str, Dict[int, Dict[str, float]]]]:
    """
    Evaluate model using class-to-token mapping.

    Loss is computed in transformed (model) space.

    When full_metrics=True, segmentation metrics (IoU, Dice) are computed in
    original image space (per-sample resize + disk read). This is slow but
    gives resolution-invariant numbers.

    When full_metrics=False (default), metrics are computed in model space
    using hard predictions on GPU — much faster, suitable for intermediate
    epoch monitoring.

    Returns:
        Tuple of (global_metrics, per_source_metrics, per_class_metrics_by_dataset)
        - per_class_metrics_by_dataset: Dict[dataset_name, Dict[class_idx, {'iou': float, 'dice': float}]]
    """
    model.eval()
    running_loss = 0.0
    num_samples = 0

    # Only needed for full (original-space) metrics
    dataset_ref = _get_any_subdataset(dataloader.dataset) if full_metrics else None

    # Build a lookup: dataset_name -> num_classes_local
    ds_num_classes = {}
    if dataset_configs is not None:
        for name, cfg in dataset_configs.items():
            ds_num_classes[name] = cfg["num_classes"]

    # Per-source metric accumulators
    source_metrics = defaultdict(lambda: {'dice_sum': 0.0, 'iou_sum': 0.0, 'count': 0})

    # Per-class metric accumulators per dataset
    per_class_accumulators = defaultdict(lambda: defaultdict(lambda: {'iou_sum': 0.0, 'dice_sum': 0.0, 'count': 0}))

    with torch.no_grad():
        for batch in iter_with_progress(dataloader, progress_desc):
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["mask"].to(device, non_blocking=True)
            dataset_names = batch["dataset_name"]
            source_indices = torch.tensor(
                [SOURCE2IDX.get(name, 0) for name in dataset_names],
                dtype=torch.long, device=device
            )

            logits = forward_semantic_logits(model, images, dataset_ids=None)
            probs = torch.softmax(logits, dim=1)

            # --- Loss in transformed (model) space ---
            loss_ce_union = compute_union_ce_loss(
                logits, targets, mapping_stack, source_indices, ignore_index, probs=probs
            )
            loss_ce_merged = compute_merged_ce_loss(
                logits, targets, mapping_stack, source_indices, ignore_index
            )
            loss_dice = compute_dice_loss(
                logits, targets, mapping_stack, source_indices, ignore_index, probs=probs
            )
            loss_iou = compute_iou_loss(
                logits, targets, mapping_stack, source_indices, ignore_index, probs=probs
            )

            loss_ce = ce_mix_alpha * loss_ce_union + (1 - ce_mix_alpha) * loss_ce_merged
            total_loss = (focal_loss_weight * loss_ce
                          + soft_dice_loss_weight * loss_dice
                          + soft_iou_loss_weight * loss_iou)

            batch_size = images.size(0)
            running_loss += total_loss.item() * batch_size
            num_samples += batch_size

            if full_metrics:
                # --- Metrics in original image space (per-sample, slow) ---
                for i in range(batch_size):
                    ds_name = dataset_names[i]
                    source_idx_val = SOURCE2IDX.get(ds_name, 0)
                    mapping_row = mapping_stack[source_idx_val].cpu()  # [Nmax, K]
                    num_classes_local = ds_num_classes.get(ds_name, mapping_row.shape[0])

                    sample_metrics = _compute_original_space_metrics_single(
                        logits_i=logits[i].cpu(),
                        mask_path=batch["mask_path"][i],
                        dataset_ref=dataset_ref,
                        mapping_row=mapping_row,
                        num_classes_local=num_classes_local,
                        ignore_index=ignore_index,
                    )

                    source_metrics[ds_name]['dice_sum'] += sample_metrics['dice_score']
                    source_metrics[ds_name]['iou_sum'] += sample_metrics['iou_score']
                    source_metrics[ds_name]['count'] += 1

                    for class_idx, class_data in sample_metrics['per_class'].items():
                        per_class_accumulators[ds_name][class_idx]['iou_sum'] += class_data['iou']
                        per_class_accumulators[ds_name][class_idx]['dice_sum'] += class_data['dice']
                        per_class_accumulators[ds_name][class_idx]['count'] += 1
            else:
                # --- Fast model-space metrics (batched, GPU, no disk I/O) ---
                batch_src, batch_pc = _compute_model_space_metrics_batch(
                    logits, targets, mapping_stack, source_indices,
                    dataset_names, ignore_index,
                )
                for ds_name, data in batch_src.items():
                    source_metrics[ds_name]['dice_sum'] += data['dice_sum']
                    source_metrics[ds_name]['iou_sum'] += data['iou_sum']
                    source_metrics[ds_name]['count'] += data['count']
                for ds_name, class_data in batch_pc.items():
                    for class_idx, accum in class_data.items():
                        per_class_accumulators[ds_name][class_idx]['iou_sum'] += accum['iou_sum']
                        per_class_accumulators[ds_name][class_idx]['dice_sum'] += accum['dice_sum']
                        per_class_accumulators[ds_name][class_idx]['count'] += accum['count']

    avg_loss = running_loss / max(num_samples, 1)

    # Aggregate per-source into global
    total_dice = 0.0
    total_iou = 0.0
    total_count = 0
    per_source = {}
    for ds_name, data in source_metrics.items():
        count = max(data['count'], 1)
        per_source[ds_name] = {
            'dice_score': data['dice_sum'] / count,
            'iou_score': data['iou_sum'] / count,
        }
        total_dice += data['dice_sum']
        total_iou += data['iou_sum']
        total_count += data['count']

    avg_dice = total_dice / max(total_count, 1)
    avg_iou = total_iou / max(total_count, 1)

    global_metrics = {
        "loss": avg_loss,
        "avg_loss": avg_loss,
        "dice_score": avg_dice,
        "iou_score": avg_iou,
        "mean_iou": avg_iou,
        "mean_dice": avg_dice,
    }

    for ds_name, ds_m in per_source.items():
        global_metrics[f"{ds_name}/dice_score"] = ds_m['dice_score']
        global_metrics[f"{ds_name}/iou_score"] = ds_m['iou_score']

    # Finalize per-class metrics by dataset
    per_class_by_dataset = {}
    for ds_name, class_data in per_class_accumulators.items():
        per_class_by_dataset[ds_name] = {}
        for class_idx, accum in class_data.items():
            count = max(accum['count'], 1)
            per_class_by_dataset[ds_name][class_idx] = {
                'iou': accum['iou_sum'] / count,
                'dice': accum['dice_sum'] / count,
            }

    model.train()
    return global_metrics, per_source, per_class_by_dataset


def flatten_metrics(prefix: str, metrics: Dict[str, float]) -> Dict[str, float]:
    """Prefix metric keys to make them W&B friendly."""
    flat = {}
    for key, value in metrics.items():
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        flat[f"{prefix}/{key}"] = numeric
    return flat


def index_mask_to_rgb(
    mask: torch.Tensor, 
    palette: List[Tuple[float, float, float]], 
    ignore_index: Optional[int] = None,
    ignore_color: Tuple[float, float, float] = (0.5, 0.5, 0.5)
) -> np.ndarray:
    """Convert an index mask to RGB image using a color palette.
    
    Args:
        mask: 2D tensor of class indices [H, W]
        palette: List of (R, G, B) tuples, values in [0, 1]
        ignore_index: Optional index value to color with ignore_color (e.g., padding)
        ignore_color: RGB color for ignored pixels, default gray (0.5, 0.5, 0.5)
        
    Returns:
        RGB image as numpy array [H, W, 3]
    """
    H, W = mask.shape
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    mask_np = mask.numpy() if isinstance(mask, torch.Tensor) else mask
    
    for class_idx, color in enumerate(palette):
        mask_class = (mask_np == class_idx)
        for c in range(3):
            rgb[..., c] += mask_class * color[c]
    
    # Color ignored/padding pixels with ignore_color (gray)
    if ignore_index is not None:
        ignore_mask = (mask_np == ignore_index)
        for c in range(3):
            rgb[..., c] = np.where(ignore_mask, ignore_color[c], rgb[..., c])
    
    return np.clip(rgb, 0, 1)


def generate_color_palette(num_colors: int) -> List[Tuple[float, float, float]]:
    """Generate a color palette with distinct colors.
    
    Args:
        num_colors: Number of colors to generate
        
    Returns:
        List of (R, G, B) tuples, values in [0, 1]
    """
    # Use a predefined set of distinct colors, extending as needed
    base_colors = [
        (0.0, 0.0, 0.0),       # 0: Black (background)
        (0.9, 0.1, 0.1),       # 1: Red
        (0.1, 0.9, 0.1),       # 2: Green
        (0.1, 0.1, 0.9),       # 3: Blue
        (0.9, 0.9, 0.1),       # 4: Yellow
        (0.9, 0.1, 0.9),       # 5: Magenta
        (0.1, 0.9, 0.9),       # 6: Cyan
        (0.9, 0.5, 0.1),       # 7: Orange
        (0.5, 0.1, 0.9),       # 8: Purple
        (0.1, 0.5, 0.9),       # 9: Light Blue
        (0.5, 0.9, 0.1),       # 10: Lime
        (0.9, 0.1, 0.5),       # 11: Pink
        (0.5, 0.5, 0.5),       # 12: Gray
    ]
    
    palette = []
    for i in range(num_colors):
        if i < len(base_colors):
            palette.append(base_colors[i])
        else:
            # Generate additional colors using HSV
            hue = (i * 0.618033988749895) % 1.0  # Golden ratio for good distribution
            import colorsys
            r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
            palette.append((r, g, b))
    
    return palette


@torch.no_grad()
def visualize_predictions_with_mapping(
    model: torch.nn.Module,
    datasets: Dataset | List[Dataset],
    device: torch.device,
    mapping_stack: torch.Tensor,
    visualizer,
    wandb_wrapper,
    epoch: int,
    output_dir: Path,
    num_samples: int = 3,
    ignore_index: Optional[int] = None,
) -> None:
    """
    Render 4-panel visualization with class-to-token mapping:
    (1) Superset prediction (K-class)
    (2) Merged prediction (dataset-local classes)
    (3) Ground Truth mask
    (4) IoU bar chart for GT-present labels
    """
    if num_samples <= 0:
        return

    # Normalize to list of datasets
    if isinstance(datasets, Dataset) and not isinstance(datasets, list):
        dataset_list = [datasets]
    else:
        dataset_list = list(datasets)
    
    # Filter out empty datasets
    dataset_list = [ds for ds in dataset_list if len(ds) > 0]
    if not dataset_list:
        return

    viz_dir = output_dir / f"visualizations_epoch_{epoch:04d}"
    viz_dir.mkdir(parents=True, exist_ok=True)

    model_was_training = model.training
    model.eval()
    
    # Get number of superset classes from mapping_stack
    K = mapping_stack.shape[2]
    Nmax = mapping_stack.shape[1]
    
    # Generate color palettes
    superset_palette = generate_color_palette(K)
    
    eps = 1e-6

    def _collect_viz_pairs(ds):
        """Collect _viz_pairs saved before truncation from a dataset or its sub-datasets."""
        if hasattr(ds, '_viz_pairs') and ds._viz_pairs:
            return ds, ds._viz_pairs
        if hasattr(ds, 'datasets'):
            # NamedConcatDataset: find first sub-dataset with _viz_pairs
            for sub_ds in ds.datasets:
                if hasattr(sub_ds, '_viz_pairs') and sub_ds._viz_pairs:
                    return sub_ds, sub_ds._viz_pairs
        return ds, {}

    def _resolve_viz_samples(ds, ds_name, num_fallback):
        """Resolve VIZ_IMAGES stems to sample dicts, using saved _viz_pairs for robustness."""
        loader_ds, viz_pairs = _collect_viz_pairs(ds)
        target_stems = VIZ_IMAGES.get(ds_name, [])

        if not target_stems:
            # No configured viz images — fall back to first N from the dataset
            return [ds[i] for i in range(min(num_fallback, len(ds)))]

        samples = []
        for stem in target_stems:
            if stem in viz_pairs:
                img_path, mask_path = viz_pairs[stem]
                samples.append(loader_ds._load_sample_no_aug(img_path, mask_path))
            else:
                logging.warning(f"VIZ_IMAGES stem '{stem}' not found in saved viz pairs for '{ds_name}', skipping")

        if not samples:
            logging.warning(f"No VIZ_IMAGES stems matched for '{ds_name}', falling back to first {num_fallback}")
            return [ds[i] for i in range(min(num_fallback, len(ds)))]
        return samples

    try:
        global_sample_idx = 0
        for dataset in dataset_list:
            dataset_name = getattr(dataset, 'dataset_name', None)

            viz_samples = _resolve_viz_samples(dataset, dataset_name, num_samples)
            for sample in viz_samples:
                image = sample["image"].unsqueeze(0).to(device, non_blocking=True)
                sample_dataset_name = sample.get("dataset_name", dataset_name)
                source_idx_val = SOURCE2IDX.get(sample_dataset_name, 0)
                source_idx = torch.tensor([source_idx_val], dtype=torch.long, device=device)
                
                logits = forward_semantic_logits(model, image, dataset_ids=None)
                
                # Get mapping for this source
                M_b = mapping_stack[source_idx]  # [1, Nmax, K]
                
                # Compute predictions
                probs_superset = torch.softmax(logits, dim=1)  # [1, K, H, W]
                
                # Project superset probabilities to dataset-local space
                p_union = torch.einsum('bkij,bnk->bnij', probs_superset, M_b)  # [1, Nmax, H, W]
                
                # Get argmax predictions
                superset_pred = logits[0].argmax(dim=0).cpu()  # [H, W], 0..K-1
                union_pred = p_union[0].argmax(dim=0).cpu()  # [H, W], 0..Nmax-1
                gt_local = sample["mask"].cpu().long()  # [H, W], 0..Nmax-1
                
                # Build union palette: each local class gets the color of its FIRST superset class
                M = M_b[0].cpu()  # [Nmax, K]
                union_palette = []
                union_label_texts = []
                for n in range(Nmax):
                    superset_ids = torch.where(M[n] > 0)[0]
                    if len(superset_ids) == 0:
                        base_id = 0
                        union_label_texts.append(f"{n}")
                    else:
                        base_id = int(superset_ids.min().item())
                        txt = "&".join(str(int(s)) for s in superset_ids.tolist())
                        union_label_texts.append(txt)
                    union_palette.append(superset_palette[base_id % len(superset_palette)])
                
                # Find GT-present labels (exclude background optionally)
                gt_present = torch.unique(gt_local)
                if ignore_index is not None:
                    gt_present = gt_present[gt_present != ignore_index]
                # Optionally exclude background (class 0)
                # gt_present = gt_present[gt_present != 0]
                gt_present = gt_present.tolist()
                
                # Compute IoU per GT-present label in union/local space
                # Create valid mask to exclude padding/ignore_index pixels
                valid_mask_viz = torch.ones_like(gt_local, dtype=torch.bool)
                if ignore_index is not None:
                    valid_mask_viz = (gt_local != ignore_index)
                
                iou_per_label = []
                iou_per_label_excl_bg = []  # Exclude class 0 for mIoU calculation
                for lab in gt_present:
                    pred_bin = (union_pred == lab) & valid_mask_viz
                    targ_bin = (gt_local == lab) & valid_mask_viz
                    inter = (pred_bin & targ_bin).sum().item()
                    uni = pred_bin.sum().item() + targ_bin.sum().item() - inter
                    iou = (inter / uni) if uni > 0 else (1.0 if inter == 0 else 0.0)
                    iou_per_label.append(iou)
                    # Exclude class 0 (background) from mIoU
                    if lab != 0:
                        iou_per_label_excl_bg.append(iou)
                # mIoU excludes class 0 (background)
                mIoU = float(np.mean(iou_per_label_excl_bg)) if len(iou_per_label_excl_bg) else 0.0
                
                # --- Create the 2x2 figure ---
                fig, axes = plt.subplots(2, 2, figsize=(14, 12))
                ax1, ax2 = axes[0, 0], axes[0, 1]
                ax3, ax4 = axes[1, 0], axes[1, 1]
                
                # (1) Superset argmax prediction (show padding in gray)
                superset_rgb = index_mask_to_rgb(superset_pred, superset_palette, ignore_index=ignore_index)
                # Overlay gray on padding regions from GT mask
                if ignore_index is not None:
                    padding_mask = (gt_local.numpy() == ignore_index)
                    for c in range(3):
                        superset_rgb[..., c] = np.where(padding_mask, 0.5, superset_rgb[..., c])
                ax1.imshow(superset_rgb)
                ax1.set_title(f"(1) Superset Prediction (K={K})", fontsize=12)
                ax1.axis('off')
                
                # (2) Merged/union argmax prediction (show padding in gray)
                union_rgb = index_mask_to_rgb(union_pred, union_palette, ignore_index=ignore_index)
                # Overlay gray on padding regions from GT mask
                if ignore_index is not None:
                    for c in range(3):
                        union_rgb[..., c] = np.where(padding_mask, 0.5, union_rgb[..., c])
                ax2.imshow(union_rgb)
                ax2.set_title("(2) Merged Prediction (local classes)", fontsize=12)
                ax2.axis('off')
                
                # (3) Ground Truth mask with same union palette (show padding in gray)
                gt_rgb = index_mask_to_rgb(gt_local, union_palette, ignore_index=ignore_index)
                ax3.imshow(gt_rgb)
                ax3.set_title("(3) Ground Truth (local classes)", fontsize=12)
                ax3.axis('off')
                
                # (4) IoU bar chart for GT-present labels
                if len(gt_present):
                    labels_txt = [union_label_texts[int(l)] if int(l) < len(union_label_texts) else str(l) 
                                  for l in gt_present]
                    colors = [union_palette[int(l) % len(union_palette)] for l in gt_present]
                    
                    bars = ax4.bar(labels_txt, iou_per_label, edgecolor='black')
                    for bar, c in zip(bars, colors):
                        bar.set_color(c)
                    
                    ax4.set_ylim(0.0, 1.0)
                    ax4.set_ylabel("IoU")
                    ax4.set_xlabel("Class (superset mapping)")
                    ax4.set_title(f"(4) IoU per GT-present class. mIoU={mIoU:.3f}", fontsize=12)
                    
                    # Add value labels on bars
                    for bar in ax4.patches:
                        h = bar.get_height()
                        ax4.text(bar.get_x() + bar.get_width()/2.0, h + 0.02, f"{h:.3f}",
                                ha='center', va='bottom', fontsize=9)
                else:
                    ax4.text(0.5, 0.5, "No GT labels present", ha='center', va='center', fontsize=12)
                    ax4.axis('off')
                
                # Figure title
                source_name = Path(sample.get("image_path", f"val_{global_sample_idx}")).stem
                if sample_dataset_name:
                    fig.suptitle(f"{sample_dataset_name} — {source_name} — Epoch {epoch}", 
                                fontsize=14, fontweight='bold')
                    prefixed_source_name = f"{sample_dataset_name}_{source_name}"
                else:
                    fig.suptitle(f"{source_name} — Epoch {epoch}", fontsize=14, fontweight='bold')
                    prefixed_source_name = source_name
                
                fig.tight_layout()
                
                # Log to wandb if available
                if wandb_wrapper is not None and wandb_wrapper.enabled:
                    iou_scores_dict = {f"class_{int(l)}": iou for l, iou in zip(gt_present, iou_per_label)}
                    iou_scores_dict["mIoU"] = mIoU
                    wandb_wrapper.log_figure_with_metrics(
                        prefix="val",
                        source_idx=global_sample_idx,
                        source_name=prefixed_source_name,
                        epoch=epoch,
                        fig=fig,
                        iou_scores=iou_scores_dict,
                        close_figure=False,
                    )
                
                # Save figure
                out_path = viz_dir / f"{prefixed_source_name}_epoch{epoch:04d}_4panel.png"
                fig.savefig(out_path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                
                global_sample_idx += 1
    finally:
        if model_was_training:
            model.train()


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    path: Path,
    scaler: Optional[amp.GradScaler] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    best_metric: Optional[float] = None,
) -> None:
    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    if scaler is not None and scaler.is_enabled():
        state["scaler_state"] = scaler.state_dict()
    if scheduler is not None:
        state["scheduler_state"] = scheduler.state_dict()
    if best_metric is not None:
        state["best_metric"] = best_metric
    torch.save(state, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Semantic SAM2 with shared encoder/decoder and class-to-token mapping.")

    # Model loading
    parser.add_argument("--config-file", type=str, default="configs/sam2.1/sam2.1_hiera_b+.yaml", help="Hydra config name for the backbone.")
    parser.add_argument("--checkpoint", type=str, default=root_dir/"checkpoints/sam2.1_hiera_base_plus.pt", help="Optional checkpoint path to initialize the model.")
    parser.add_argument("--num-superset-classes", type=int, default=K_SUPERSET, help="Number of superset token classes (K).")

    parser.add_argument("--use-safe-checkpoint", default=True, action="store_true", help="Use staged checkpoint loading.")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device to use.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size per step.")
    parser.add_argument("--lr", type=float, default=0.0072, help="Learning rate for decoder and non-encoder parameters.")
    parser.add_argument("--lr-image-encoder", type=float, default=2e-7, help="Learning rate for image encoder parameters (if trainable).")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--num-workers", type=int, default=8, help="Data loader worker threads.")
    parser.add_argument("--amp", default=True, action="store_true", help="Enable mixed-precision training.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable mixed-precision training.")
    parser.add_argument("--freeze-image-encoder", default=False, action="store_true", help="Freeze image encoder parameters.")
    parser.add_argument("--grad-clip", type=float, default=2.0, help="Gradient norm clip value.")
    parser.add_argument("--lr-scheduler", choices=["none", "cosine"], default="cosine", help="Learning rate schedule.")
    parser.add_argument("--ignore-index", type=int, default=255, help="Ignore index value used in the masks.")
    
    # Loss weights
    parser.add_argument("--ce-mix-alpha", type=float, default=0.5, help="Weight for union CE vs merged CE (0=all merged, 1=all union).")
    parser.add_argument("--focal-loss-weight", type=float, default=0.18, help="Weight multiplier for CE loss before adding to total loss.")
    parser.add_argument("--soft-dice-loss-weight", type=float, default=1.54, help="Weight multiplier for soft dice loss before adding to total loss.")
    parser.add_argument("--soft-iou-loss-weight", type=float, default=1.43, help="Weight multiplier for soft IoU loss before adding to total loss.")

    # Image augmentation 
    parser.add_argument("--augment", default=True, action="store_true", help="Enable augmentations.")
    parser.add_argument("--aug-rot-angle", type=int, default=60, help="Maximum rotation angle.")
    parser.add_argument("--img-normalization", type=str, choices=["none", "imagenet", "healthy"], default="imagenet", help="Normalization preset.")
    parser.add_argument("--bc-strength", type=float, default=0.20, help="Brightness/contrast jitter strength.")
    parser.add_argument("--noise-std", type=float, default=0.003, help="Gaussian noise std.")
    parser.add_argument("--blur-p", type=float, default=0.39, help="Probability of Gaussian blur.")
    parser.add_argument("--blur-k", type=int, default=5, help="Blur kernel size.")
    parser.add_argument("--elastic-p", type=float, default=0.015, help="Probability of elastic deformation.")
    parser.add_argument("--grid-p", type=float, default=0.29, help="Probability of grid distortion.")
    parser.add_argument("--gamma-min", type=float, default=0.95, help="Lower bound for random gamma.")
    parser.add_argument("--gamma-max", type=float, default=1.1, help="Upper bound for random gamma.")
    parser.add_argument("--use-clahe", type=int, choices=[0, 1], default=1, help="Apply CLAHE.")
    parser.add_argument("--hist-equalize", default=False, action="store_true", help="Apply histogram equalization.")
    parser.add_argument("--pad-only", default=False, action="store_true", help="Zero-pad instead of resize.")
    parser.add_argument("--center-pad", default=False, action="store_true", help="Center content when padding.")

    # LR schedule
    parser.add_argument("--warmup-steps", type=int, default=1000, help="Number of optimizer steps to linearly warm up the learning rate from ~0 to the target LR.")
    parser.add_argument("--eta-min-factor", type=float, default=0.001, help="Minimum LR as a fraction of each param group's initial LR (e.g. 0.001 means decay to 0.1%% of initial LR).")

    # Training params
    parser.add_argument("--seed", type=int, default=123, help="Random seed.")
    parser.add_argument("--deterministic", default=False, action="store_true", help="Enable deterministic training (disables cuDNN benchmark).")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps for larger effective batch size.")
    parser.add_argument("--val-every", type=int, default=2, help="Run validation every N epochs (always runs on first and last epoch).")
    parser.add_argument("--viz-every", type=int, default=2, help="Visualize predictions every N epochs (0 to disable).")
    parser.add_argument("--compile-model", default=True, action="store_true", help="Use torch.compile() for faster training (PyTorch 2.0+).")
    parser.add_argument("--no-compile-model", dest="compile_model", action="store_false", help="Disable torch.compile().")
    parser.add_argument("--fraction-data-to-include", type=float, default=1.0, help="Fraction of training data to include.")
    parser.add_argument("--test-mode", default=TEST_MODE, action="store_true", help="Enable test mode: only use 5 samples per dataset for quick testing.")
    parser.add_argument("--test-mode-samples", type=int, default=TEST_MODE_SAMPLES, help="Number of samples per dataset in test mode.")

    parser.add_argument("--output-dir", type=Path, default=Path(SAVE_PATH), help="Directory to store checkpoints.")
    parser.add_argument("--wandb-project", type=str, default=PROJECT_NAME, help="W&B project name.")
    parser.add_argument("--wandb-run-name", type=str, default=RUN_NAME, help="W&B run name.")
    parser.add_argument("--disable-wandb", default=not(USE_WANDB), action="store_true", help="Disable W&B logging.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Allow --checkpoint none/None/"" to mean "no checkpoint"
    if args.checkpoint is not None and str(args.checkpoint).strip().lower() in ("none", ""):
        args.checkpoint = None
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    set_seed(args.seed, deterministic=args.deterministic)
    
    if args.center_pad and not args.pad_only:
        raise SystemExit("--center-pad requires --pad-only to be set.")

    try:
        apply_norm, norm_mean, norm_std = resolve_normalization(args.img_normalization)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if args.gamma_min <= 0 or args.gamma_max <= 0:
        raise SystemExit("--gamma-min and --gamma-max must be positive.")
    if args.gamma_min > args.gamma_max:
        raise SystemExit("--gamma-min must be <= --gamma-max.")
    use_clahe = bool(args.use_clahe)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            logging.error("CUDA requested but not available. Exiting.")
            raise SystemExit("CUDA device requested but CUDA is not available. Please use --device cpu or --device auto.")
    logging.info("Using device: %s", device)

    # Enable CUDA optimizations for faster training (only if not using deterministic mode)
    if device.type == "cuda" and not args.deterministic:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logging.info("Enabled cuDNN benchmark and TF32 for faster training")

    # Build mapping tensors for class-to-token mapping
    K = args.num_superset_classes
    logging.info(f"Using shared decoder with K={K} superset tokens")
    logging.info(f"Source to index mapping: {SOURCE2IDX}")
    
    mapping_stack = build_all_mapping_tensors(DATASET_CONFIGS, K, device=str(device))
    logging.info(f"Built mapping stack with shape: {mapping_stack.shape}")

    hydra_overrides = [
        "++model._target_=semantic_sam2.semantic_sam2_components.SAM2Semantic",
        f"++model.num_classes={K}",  # Use superset size as num_classes
        "++model.num_maskmem=0",
        "++model.use_mask_input_as_output_without_sam=false",
        "++model.multimask_output_in_sam=false",
        "++model.pred_obj_scores=false",
        "++model.pred_obj_scores_mlp=false",
        "++model.fixed_no_obj_ptr=false",
    ]

    logging.info("Building Semantic SAM2 model from config '%s'", args.config_file)
    model = build_semantic_sam2(
        config_file=args.config_file,
        ckpt_path=args.checkpoint,
        device=str(device),
        mode="train",
        hydra_overrides_extra=hydra_overrides,
        apply_postprocessing=False,
        use_load_checkpoint_staged_safe=args.use_safe_checkpoint,
        # Single shared decoder - no decoder_names or decoder_class_counts
    )
    model.num_maskmem = 0
    model.use_mask_input_as_output_without_sam = False

    frozen_image_params = 0
    if args.freeze_image_encoder:
        logging.info('Freezing image encoder parameters')
        frozen_image_params = freeze_image_encoder_parameters(model)
        if frozen_image_params == 0:
            logging.warning("No parameters matched the 'image_encoder.' prefix.")
        else:
            logging.info('Froze %d parameters within the image encoder', frozen_image_params)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info('Model parameters: %d trainable out of %d total', trainable_params, total_params)

    # Apply torch.compile() for faster training (PyTorch 2.0+)
    if args.compile_model and hasattr(torch, 'compile'):
        logging.info("Applying torch.compile() for faster training...")
        try:
            model = torch.compile(model, mode="reduce-overhead")
            logging.info("torch.compile() applied successfully")
        except Exception as e:
            logging.warning(f"torch.compile() failed: {e}. Continuing without compilation.")

    # Create datasets based on inclusion mode
    train_datasets = []
    val_datasets = []
    
    # Get dataset categorization based on DATASET_INCLUSION config
    train_ds_names, val_only_ds_names, excluded_ds_names = get_datasets_by_mode(
        DATASET_CONFIGS, DATASET_INCLUSION
    )
    
    logging.info("=" * 60)
    logging.info("DATASET INCLUSION CONFIGURATION:")
    logging.info(f"  Training datasets: {train_ds_names}")
    logging.info(f"  Validation-only datasets: {val_only_ds_names}")
    logging.info(f"  Excluded datasets: {excluded_ds_names}")
    logging.info("=" * 60)
    
    # Determine fraction to use (test mode overrides fraction_data_to_include)
    if args.test_mode:
        logging.info(f"TEST MODE ENABLED: Using only {args.test_mode_samples} samples per dataset")
    
    # Process datasets in "train" mode
    # For these: train split -> training, val split -> validation
    for dataset_name in train_ds_names:
        config = DATASET_CONFIGS[dataset_name]
        num_classes = config["num_classes"]
        use_split = config.get("use_split", None)
        
        logging.info(f"Creating TRAIN mode dataset '{dataset_name}' with {num_classes} local classes")
        
        # Get patient-aware subsampling parameters from config
        subsample_per_volume = config.get("subsample_per_volume", False)
        volume_id_pattern = config.get("volume_id_pattern", None)
        subsample_fraction = config.get("subsample_fraction", 1.0)
        subsample_method = config.get("subsample_method", "evenly_spaced")
        
        # Create training dataset from train split
        train_ds = PairedImageMaskDataset(
            image_dir=config["train_images"],
            mask_dir=config["train_masks"],
            image_size=model.image_size,
            num_classes=num_classes,
            ignore_index=args.ignore_index,
            augment=args.augment,
            norm_mean=norm_mean,
            norm_std=norm_std,
            apply_norm=apply_norm,
            rotate_angle=args.aug_rot_angle,
            bc_strength=args.bc_strength,
            noise_std=args.noise_std,
            blur_p=args.blur_p,
            blur_k=args.blur_k,
            elastic_p=args.elastic_p,
            grid_p=args.grid_p,
            gamma_min=args.gamma_min,
            gamma_max=args.gamma_max,
            use_clahe=use_clahe,
            hist_equalize=args.hist_equalize,
            pad_only=args.pad_only,
            pad_center=args.center_pad,
            fraction_data_to_include=args.fraction_data_to_include,
            use_split=use_split,
            dataset_name=dataset_name,
            # Patient-aware subsampling parameters
            subsample_per_volume=subsample_per_volume,
            volume_id_pattern=volume_id_pattern,
            subsample_fraction=subsample_fraction,
            subsample_method=subsample_method,
        )
        train_ds.configure_cropping(enabled=False, crop_frequency=0.0)
        
        # Apply test mode sample limit
        if args.test_mode and len(train_ds.pairs) > args.test_mode_samples:
            train_ds.pairs = train_ds.pairs[:args.test_mode_samples]
        
        train_datasets.append(train_ds)
        logging.info(f"  Train split '{dataset_name}': {len(train_ds)} samples -> TRAINING")
        
        # Create validation dataset from val split
        val_ds = PairedImageMaskDataset(
            image_dir=config["val_images"],
            mask_dir=config["val_masks"],
            image_size=model.image_size,
            num_classes=num_classes,
            ignore_index=args.ignore_index,
            augment=False,
            norm_mean=norm_mean,
            norm_std=norm_std,
            apply_norm=apply_norm,
            pad_only=args.pad_only,
            pad_center=args.center_pad,
            dataset_name=dataset_name,
            # Apply same subsampling to validation for consistency
            subsample_per_volume=subsample_per_volume,
            volume_id_pattern=volume_id_pattern,
            subsample_fraction=subsample_fraction,
            subsample_method=subsample_method,
        )
        val_ds.configure_cropping(enabled=False, crop_frequency=0.0)
        
        # Apply test mode sample limit
        if args.test_mode and len(val_ds.pairs) > args.test_mode_samples:
            val_ds.pairs = val_ds.pairs[:args.test_mode_samples]
        
        val_datasets.append(val_ds)
        logging.info(f"  Val split '{dataset_name}': {len(val_ds)} samples -> VALIDATION")
    
    # Process datasets in "val_only" mode
    # For these: combine train+val splits -> validation only (no training)
    for dataset_name in val_only_ds_names:
        config = DATASET_CONFIGS[dataset_name]
        num_classes = config["num_classes"]
        
        logging.info(f"Creating VAL_ONLY mode dataset '{dataset_name}' with {num_classes} local classes")
        
        # Get patient-aware subsampling parameters from config
        subsample_per_volume = config.get("subsample_per_volume", False)
        volume_id_pattern = config.get("volume_id_pattern", None)
        subsample_fraction = config.get("subsample_fraction", 1.0)
        subsample_method = config.get("subsample_method", "evenly_spaced")
        
        # Create dataset from train split (for validation)
        val_ds_train_split = PairedImageMaskDataset(
            image_dir=config["train_images"],
            mask_dir=config["train_masks"],
            image_size=model.image_size,
            num_classes=num_classes,
            ignore_index=args.ignore_index,
            augment=False,  # No augmentation for validation
            norm_mean=norm_mean,
            norm_std=norm_std,
            apply_norm=apply_norm,
            pad_only=args.pad_only,
            pad_center=args.center_pad,
            dataset_name=dataset_name,
            subsample_per_volume=subsample_per_volume,
            volume_id_pattern=volume_id_pattern,
            subsample_fraction=subsample_fraction,
            subsample_method=subsample_method,
        )
        val_ds_train_split.configure_cropping(enabled=False, crop_frequency=0.0)
        
        # Apply test mode sample limit
        if args.test_mode and len(val_ds_train_split.pairs) > args.test_mode_samples:
            val_ds_train_split.pairs = val_ds_train_split.pairs[:args.test_mode_samples]
        
        # Create dataset from val split (for validation)
        val_ds_val_split = PairedImageMaskDataset(
            image_dir=config["val_images"],
            mask_dir=config["val_masks"],
            image_size=model.image_size,
            num_classes=num_classes,
            ignore_index=args.ignore_index,
            augment=False,  # No augmentation for validation
            norm_mean=norm_mean,
            norm_std=norm_std,
            apply_norm=apply_norm,
            pad_only=args.pad_only,
            pad_center=args.center_pad,
            dataset_name=dataset_name,
            subsample_per_volume=subsample_per_volume,
            volume_id_pattern=volume_id_pattern,
            subsample_fraction=subsample_fraction,
            subsample_method=subsample_method,
        )
        val_ds_val_split.configure_cropping(enabled=False, crop_frequency=0.0)
        
        # Apply test mode sample limit
        if args.test_mode and len(val_ds_val_split.pairs) > args.test_mode_samples:
            val_ds_val_split.pairs = val_ds_val_split.pairs[:args.test_mode_samples]
        
        # Combine train+val splits into single validation dataset
        combined_val_ds = NamedConcatDataset(
            [val_ds_train_split, val_ds_val_split],
            dataset_name=dataset_name
        )
        val_datasets.append(combined_val_ds)
        logging.info(f"  Combined '{dataset_name}': {len(val_ds_train_split)} (train) + {len(val_ds_val_split)} (val) = {len(combined_val_ds)} samples -> VALIDATION ONLY")
    
    # Combine datasets
    if len(train_datasets) == 1:
        train_dataset = train_datasets[0]
    else:
        train_dataset = ConcatDataset(train_datasets)
    
    if len(val_datasets) == 1:
        val_dataset = val_datasets[0]
    else:
        val_dataset = ConcatDataset(val_datasets)
    
    logging.info(f"Total training samples: {len(train_dataset)}")
    logging.info(f"Total validation samples: {len(val_dataset)}")

    # Create weighted sampler for balanced training across datasets
    use_weighted_sampling = len(train_datasets) > 1 and not args.test_mode
    train_sampler = None
    if use_weighted_sampling:
        train_sampler = create_weighted_sampler(
            datasets=train_datasets,
            target_samples_per_epoch=len(train_dataset),  # Sample same total per epoch
            balance_strategy="equal_datasets",  # Equal probability per dataset
        )

    pin_memory = device.type == "cuda"
    # Optimized DataLoader settings for faster training
    use_persistent_workers = args.num_workers > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),  # Only shuffle if not using sampler
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=use_persistent_workers,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=use_persistent_workers,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    # Unwrap compiled / DDP model to get original parameter names
    base_model = model
    if hasattr(base_model, "_orig_mod"):  # torch.compile wrapper
        base_model = base_model._orig_mod
    if hasattr(base_model, "module"):  # DDP / DataParallel wrapper
        base_model = base_model.module
    encoder_params = []
    non_encoder_params = []
    for name, param in base_model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("image_encoder."):
            encoder_params.append(param)
        else:
            non_encoder_params.append(param)

    if not encoder_params and not non_encoder_params:
        raise RuntimeError("No trainable parameters found for optimizer initialization.")

    optimizer_param_groups = []
    if non_encoder_params:
        optimizer_param_groups.append({"params": non_encoder_params, "lr": args.lr})
    if encoder_params:
        optimizer_param_groups.append({"params": encoder_params, "lr": args.lr_image_encoder})

    optimizer = torch.optim.AdamW(optimizer_param_groups, weight_decay=args.weight_decay)

    def _count_params(param_list: list[torch.nn.Parameter]) -> int:
        return sum(p.numel() for p in param_list)

    logging.info(
        "Optimizer groups: decoder/non-encoder=%d params @ lr=%.2e, encoder=%d params @ lr=%.2e",
        _count_params(non_encoder_params),
        args.lr,
        _count_params(encoder_params),
        args.lr_image_encoder if encoder_params else 0.0,
    )

    grad_monitor = GradientMonitor(model)

    # Estimate total optimizer steps for step-based scheduling
    steps_per_epoch = max(1, len(train_loader) // args.grad_accum_steps)
    total_training_steps = steps_per_epoch * args.epochs
    logging.info(
        "Step-based LR schedule: %d steps/epoch, %d total steps, %d warmup steps",
        steps_per_epoch, total_training_steps, args.warmup_steps,
    )

    scheduler = None
    if args.lr_scheduler == "cosine":
        import math
        cosine_T = max(1, total_training_steps - args.warmup_steps)
        eta_min_factor = args.eta_min_factor

        def cosine_lr_lambda(step_idx):
            """Per-group cosine decay from 1.0 down to eta_min_factor (step-based)."""
            progress = min(step_idx / cosine_T, 1.0)
            return eta_min_factor + (1.0 - eta_min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        cosine_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_lr_lambda)
        if args.warmup_steps > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-8 / max(args.lr, 1e-12), total_iters=args.warmup_steps
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[args.warmup_steps]
            )
        else:
            scheduler = cosine_scheduler

    amp_enabled = args.amp and device.type == "cuda"
    scaler = amp.GradScaler(enabled=amp_enabled)

    wandb_wrapper = create_wandb_wrapper(enabled=not args.disable_wandb)
    if wandb_wrapper.enabled:
        wandb_config = {
            "run_description": RUN_DESCRIPTION,
            "config_file": args.config_file,
            "checkpoint": args.checkpoint,
            "num_superset_classes": K,
            "lr": args.lr,
            "lr_image_encoder": args.lr_image_encoder,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "weight_decay": args.weight_decay,
            "augment": args.augment,
            "pad_only": args.pad_only,
            "center_pad": args.center_pad,
            "freeze_image_encoder": args.freeze_image_encoder,
            "ce_mix_alpha": args.ce_mix_alpha,
            "focal_loss_weight": args.focal_loss_weight,
            "soft_dice_loss_weight": args.soft_dice_loss_weight,
            "soft_iou_loss_weight": args.soft_iou_loss_weight,
            "warmup_steps": args.warmup_steps,
            "eta_min_factor": args.eta_min_factor,
            "source_mapping": {name: idx for name, idx in SOURCE2IDX.items()},
            "dataset_configs": {name: cfg["num_classes"] for name, cfg in DATASET_CONFIGS.items()},
            "dataset_inclusion": DATASET_INCLUSION,
            "train_datasets": train_ds_names,
            "val_only_datasets": val_only_ds_names,
            "excluded_datasets": excluded_ds_names,
        }
        # Dynamically add dataset paths for all configured datasets
        for ds_name, ds_cfg in DATASET_CONFIGS.items():
            wandb_config[f"{ds_name}_train_images"] = str(ds_cfg["train_images"])
            wandb_config[f"{ds_name}_train_masks"] = str(ds_cfg["train_masks"])
            wandb_config[f"{ds_name}_val_images"] = str(ds_cfg["val_images"])
            wandb_config[f"{ds_name}_val_masks"] = str(ds_cfg["val_masks"])
        wandb_kwargs = {}
        if args.wandb_run_name:
            wandb_kwargs["name"] = args.wandb_run_name
        wandb_wrapper.init(project=args.wandb_project, config=wandb_config, **wandb_kwargs)

    # Use superset size for visualizer
    visualizer = create_training_visualizer(device=str(device), include_background_as_class=True)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    best_metric = float("-inf")
    best_epoch = 0

    try:
        for epoch in range(1, args.epochs + 1):
            logging.info("Epoch %d/%d", epoch, args.epochs)
            
            train_metrics, train_per_source = train_one_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
                grad_clip=args.grad_clip,
                mapping_stack=mapping_stack,
                ignore_index=args.ignore_index,
                ce_mix_alpha=args.ce_mix_alpha,
                focal_loss_weight=args.focal_loss_weight,
                soft_dice_loss_weight=args.soft_dice_loss_weight,
                soft_iou_loss_weight=args.soft_iou_loss_weight,
                grad_monitor=grad_monitor,
                progress_desc=f"Train {epoch}/{args.epochs}",
                grad_accum_steps=args.grad_accum_steps,
                scheduler=scheduler,
            )
            
            logging.info(
                "Train | loss: %.4f | ce_union: %.4f | ce_merged: %.4f | dice_loss: %.4f | iou_loss: %.4f",
                train_metrics.get("loss", 0.0),
                train_metrics.get("ce_union", 0.0),
                train_metrics.get("ce_merged", 0.0),
                train_metrics.get("dice_loss", 0.0),
                train_metrics.get("iou_loss", 0.0),
            )
            for ds_name, ds_metrics in train_per_source.items():
                logging.info(
                    "  Train %s | dice: %.4f | iou: %.4f",
                    ds_name, ds_metrics['dice_score'], ds_metrics['iou_score']
                )

            # Determine whether to run validation this epoch
            should_validate = (epoch % args.val_every == 0) or (epoch == 1) or (epoch == args.epochs)

            log_payload = flatten_metrics("train", train_metrics)
            log_payload["epoch"] = float(epoch)
            log_payload["lr"] = float(optimizer.param_groups[0]["lr"])

            if should_validate:
                use_full_metrics = (epoch == args.epochs)  # original-space only on last epoch
                val_metrics, val_per_source, val_per_class_by_dataset = evaluate(
                    model=model,
                    dataloader=val_loader,
                    device=device,
                    mapping_stack=mapping_stack,
                    ignore_index=args.ignore_index,
                    ce_mix_alpha=args.ce_mix_alpha,
                    focal_loss_weight=args.focal_loss_weight,
                    soft_dice_loss_weight=args.soft_dice_loss_weight,
                    soft_iou_loss_weight=args.soft_iou_loss_weight,
                    progress_desc=f"Val {epoch}/{args.epochs}" + (" [full]" if use_full_metrics else ""),
                    dataset_configs=DATASET_CONFIGS,
                    full_metrics=use_full_metrics,
                )

                logging.info(
                    "Val | loss: %.4f | dice: %.4f | iou: %.4f",
                    val_metrics.get("loss", 0.0),
                    val_metrics.get("dice_score", 0.0),
                    val_metrics.get("iou_score", 0.0),
                )
                for ds_name, ds_metrics in val_per_source.items():
                    logging.info(
                        "  Val %s | dice: %.4f | iou: %.4f",
                        ds_name, ds_metrics['dice_score'], ds_metrics['iou_score']
                    )

                log_payload.update(flatten_metrics("val", val_metrics))

                # Log val_per_class metrics for each dataset (including class 0)
                for ds_name, class_metrics in val_per_class_by_dataset.items():
                    for class_idx, metrics in class_metrics.items():
                        log_payload[f"val_per_class/{ds_name}/class_{class_idx}_iou"] = metrics['iou']
                        log_payload[f"val_per_class/{ds_name}/class_{class_idx}_dice"] = metrics['dice']

                # Conditional visualization based on --viz-every argument
                should_visualize = args.viz_every > 0 and (epoch % args.viz_every == 0 or epoch == 1 or epoch == args.epochs)
                if should_visualize:
                    visualize_predictions_with_mapping(
                        model=model,
                        datasets=val_datasets,
                        device=device,
                        mapping_stack=mapping_stack,
                        visualizer=visualizer,
                        wandb_wrapper=wandb_wrapper,
                        epoch=epoch,
                        output_dir=output_dir,
                        ignore_index=args.ignore_index,
                    )

                current_metric = val_metrics.get("mean_iou", 0.0)
                is_best = current_metric > best_metric
                if is_best:
                    best_metric = current_metric
                    best_epoch = epoch
            else:
                logging.info("Skipping validation (--val-every=%d, epoch=%d)", args.val_every, epoch)
                is_best = False

            if wandb_wrapper.enabled:
                wandb_wrapper.log(log_payload, step=epoch)

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                path=output_dir / "last.pt",
                scaler=scaler,
                scheduler=scheduler,
                best_metric=best_metric,
            )
            if is_best:
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    path=output_dir / "best.pt",
                    scaler=scaler,
                    scheduler=scheduler,
                    best_metric=best_metric,
                )
    except KeyboardInterrupt:
        logging.info("Training interrupted by user.")
        # If interrupted, finish wandb here and exit early
        if wandb_wrapper.enabled:
            wandb_wrapper.finish()
        logging.info(
            "Best validation mIoU: %.4f at epoch %d", best_metric if best_metric > float("-inf") else 0.0, best_epoch
        )
        logging.info("Checkpoints saved to %s", output_dir.resolve())
        return  # Exit early on keyboard interrupt

    logging.info(
        "Best validation mIoU: %.4f at epoch %d", best_metric if best_metric > float("-inf") else 0.0, best_epoch
    )
    logging.info("Checkpoints saved to %s", output_dir.resolve())

    # =========================================================================
    # FINAL TEST EVALUATION
    # =========================================================================
    # Run a single evaluation on test data after all epochs have finished.
    # Uses DATASET_INCLUSION to determine which test sets to include:
    #   - "train" datasets: use only the test split
    #   - "val_only" datasets: use train + val + test splits combined
    #   - "exclude" datasets: skip entirely
    # =========================================================================
    logging.info("=" * 60)
    logging.info("RUNNING FINAL TEST EVALUATION")
    logging.info("=" * 60)
    
    # Build test datasets based on DATASET_INCLUSION
    test_datasets = []
    test_dataset_names = []
    
    for dataset_name, inclusion_mode in DATASET_INCLUSION.items():
        if inclusion_mode == "exclude":
            logging.info(f"Skipping '{dataset_name}' for test evaluation (excluded)")
            continue
        
        config = DATASET_CONFIGS[dataset_name]
        num_classes = config["num_classes"]
        
        # Get patient-aware subsampling parameters from config
        subsample_per_volume = config.get("subsample_per_volume", False)
        volume_id_pattern = config.get("volume_id_pattern", None)
        subsample_fraction = config.get("subsample_fraction", 1.0)
        subsample_method = config.get("subsample_method", "evenly_spaced")
        
        if inclusion_mode == "train":
            # For "train" mode: use only the test split
            test_images_path = config.get("test_images")
            test_masks_path = config.get("test_masks")
            
            if test_images_path is None or test_masks_path is None:
                logging.warning(f"Skipping '{dataset_name}' for test evaluation (no test paths configured)")
                continue
            
            if not test_images_path.exists() or not test_masks_path.exists():
                logging.warning(f"Skipping '{dataset_name}' for test evaluation (test paths do not exist)")
                continue
            
            logging.info(f"Creating test dataset for '{dataset_name}' from test split")
            test_ds = PairedImageMaskDataset(
                image_dir=test_images_path,
                mask_dir=test_masks_path,
                image_size=model.image_size,
                num_classes=num_classes,
                ignore_index=args.ignore_index,
                augment=False,
                norm_mean=norm_mean,
                norm_std=norm_std,
                apply_norm=apply_norm,
                pad_only=args.pad_only,
                pad_center=args.center_pad,
                dataset_name=dataset_name,
                subsample_per_volume=subsample_per_volume,
                volume_id_pattern=volume_id_pattern,
                subsample_fraction=subsample_fraction,
                subsample_method=subsample_method,
            )
            test_ds.configure_cropping(enabled=False, crop_frequency=0.0)
            
            # Apply test mode sample limit
            if args.test_mode and len(test_ds.pairs) > args.test_mode_samples:
                test_ds.pairs = test_ds.pairs[:args.test_mode_samples]
            
            test_datasets.append(test_ds)
            test_dataset_names.append(dataset_name)
            logging.info(f"  Test '{dataset_name}': {len(test_ds)} samples (from test split)")
            
        elif inclusion_mode == "val_only":
            # For "val_only" mode: use train + val + test splits combined
            logging.info(f"Creating test dataset for '{dataset_name}' from combined train+val+test splits")
            
            split_datasets = []
            total_samples = 0
            
            # Train split
            try:
                test_ds_train = PairedImageMaskDataset(
                    image_dir=config["train_images"],
                    mask_dir=config["train_masks"],
                    image_size=model.image_size,
                    num_classes=num_classes,
                    ignore_index=args.ignore_index,
                    augment=False,
                    norm_mean=norm_mean,
                    norm_std=norm_std,
                    apply_norm=apply_norm,
                    pad_only=args.pad_only,
                    pad_center=args.center_pad,
                    dataset_name=dataset_name,
                    subsample_per_volume=subsample_per_volume,
                    volume_id_pattern=volume_id_pattern,
                    subsample_fraction=subsample_fraction,
                    subsample_method=subsample_method,
                )
                test_ds_train.configure_cropping(enabled=False, crop_frequency=0.0)
                if args.test_mode and len(test_ds_train.pairs) > args.test_mode_samples:
                    test_ds_train.pairs = test_ds_train.pairs[:args.test_mode_samples]
                split_datasets.append(test_ds_train)
                total_samples += len(test_ds_train)
                logging.info(f"    Train split: {len(test_ds_train)} samples")
            except (FileNotFoundError, ValueError) as e:
                logging.warning(f"    Could not load train split for '{dataset_name}': {e}")
            
            # Val split
            try:
                test_ds_val = PairedImageMaskDataset(
                    image_dir=config["val_images"],
                    mask_dir=config["val_masks"],
                    image_size=model.image_size,
                    num_classes=num_classes,
                    ignore_index=args.ignore_index,
                    augment=False,
                    norm_mean=norm_mean,
                    norm_std=norm_std,
                    apply_norm=apply_norm,
                    pad_only=args.pad_only,
                    pad_center=args.center_pad,
                    dataset_name=dataset_name,
                    subsample_per_volume=subsample_per_volume,
                    volume_id_pattern=volume_id_pattern,
                    subsample_fraction=subsample_fraction,
                    subsample_method=subsample_method,
                )
                test_ds_val.configure_cropping(enabled=False, crop_frequency=0.0)
                if args.test_mode and len(test_ds_val.pairs) > args.test_mode_samples:
                    test_ds_val.pairs = test_ds_val.pairs[:args.test_mode_samples]
                split_datasets.append(test_ds_val)
                total_samples += len(test_ds_val)
                logging.info(f"    Val split: {len(test_ds_val)} samples")
            except (FileNotFoundError, ValueError) as e:
                logging.warning(f"    Could not load val split for '{dataset_name}': {e}")
            
            # Test split (if exists)
            test_images_path = config.get("test_images")
            test_masks_path = config.get("test_masks")
            if test_images_path and test_masks_path and test_images_path.exists() and test_masks_path.exists():
                try:
                    test_ds_test = PairedImageMaskDataset(
                        image_dir=test_images_path,
                        mask_dir=test_masks_path,
                        image_size=model.image_size,
                        num_classes=num_classes,
                        ignore_index=args.ignore_index,
                        augment=False,
                        norm_mean=norm_mean,
                        norm_std=norm_std,
                        apply_norm=apply_norm,
                        pad_only=args.pad_only,
                        pad_center=args.center_pad,
                        dataset_name=dataset_name,
                        subsample_per_volume=subsample_per_volume,
                        volume_id_pattern=volume_id_pattern,
                        subsample_fraction=subsample_fraction,
                        subsample_method=subsample_method,
                    )
                    test_ds_test.configure_cropping(enabled=False, crop_frequency=0.0)
                    if args.test_mode and len(test_ds_test.pairs) > args.test_mode_samples:
                        test_ds_test.pairs = test_ds_test.pairs[:args.test_mode_samples]
                    split_datasets.append(test_ds_test)
                    total_samples += len(test_ds_test)
                    logging.info(f"    Test split: {len(test_ds_test)} samples")
                except (FileNotFoundError, ValueError) as e:
                    logging.warning(f"    Could not load test split for '{dataset_name}': {e}")
            
            if split_datasets:
                combined_test_ds = NamedConcatDataset(split_datasets, dataset_name=dataset_name)
                test_datasets.append(combined_test_ds)
                test_dataset_names.append(dataset_name)
                logging.info(f"  Test '{dataset_name}': {total_samples} samples total (from train+val+test splits)")
            else:
                logging.warning(f"Skipping '{dataset_name}' for test evaluation (no valid splits found)")
    
    if test_datasets:
        # Combine all test datasets
        if len(test_datasets) == 1:
            test_dataset = test_datasets[0]
        else:
            test_dataset = ConcatDataset(test_datasets)
        
        logging.info(f"Total test samples: {len(test_dataset)}")
        
        # Create test dataloader
        test_loader = DataLoader(
            test_dataset,
            batch_size=max(1, args.batch_size // 2),
            shuffle=False,
            num_workers=max(1, args.num_workers // 2),
            pin_memory=pin_memory,
            drop_last=False,
        )
        
        # Run final test evaluation
        test_metrics, test_per_source, test_per_class_by_dataset = evaluate(
            model=model,
            dataloader=test_loader,
            device=device,
            mapping_stack=mapping_stack,
            ignore_index=args.ignore_index,
            ce_mix_alpha=args.ce_mix_alpha,
            focal_loss_weight=args.focal_loss_weight,
            soft_dice_loss_weight=args.soft_dice_loss_weight,
            soft_iou_loss_weight=args.soft_iou_loss_weight,
            progress_desc="Final Test Evaluation [full]",
            dataset_configs=DATASET_CONFIGS,
            full_metrics=True,
        )
        
        # Log test results
        logging.info("=" * 60)
        logging.info("FINAL TEST RESULTS")
        logging.info("=" * 60)
        logging.info(
            "Test | loss: %.4f | dice: %.4f | iou: %.4f",
            test_metrics.get("loss", 0.0),
            test_metrics.get("dice_score", 0.0),
            test_metrics.get("iou_score", 0.0),
        )
        for ds_name, ds_metrics in test_per_source.items():
            logging.info(
                "  Test %s | dice: %.4f | iou: %.4f",
                ds_name, ds_metrics['dice_score'], ds_metrics['iou_score']
            )
        
        # Log to wandb if enabled
        if wandb_wrapper.enabled:
            test_log_payload = flatten_metrics("test", test_metrics)
            # Add per-dataset test metrics
            for ds_name, ds_metrics in test_per_source.items():
                test_log_payload[f"test/{ds_name}/dice_score"] = ds_metrics['dice_score']
                test_log_payload[f"test/{ds_name}/iou_score"] = ds_metrics['iou_score']
            # Add test_per_class metrics for each dataset (including class 0)
            for ds_name, class_metrics in test_per_class_by_dataset.items():
                for class_idx, metrics in class_metrics.items():
                    test_log_payload[f"test_per_class/{ds_name}/class_{class_idx}_iou"] = metrics['iou']
                    test_log_payload[f"test_per_class/{ds_name}/class_{class_idx}_dice"] = metrics['dice']
            # Log as final step (epoch + 1)
            wandb_wrapper.log(test_log_payload, step=args.epochs + 1)
        
        logging.info("=" * 60)
        logging.info("Test evaluation complete.")
    else:
        logging.info("No datasets available for test evaluation (all excluded or no valid paths).")

    # Finish wandb run after all logging is complete (including test evaluation)
    if wandb_wrapper.enabled:
        wandb_wrapper.finish()


if __name__ == "__main__":
    main()
