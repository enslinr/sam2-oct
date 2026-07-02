#!/usr/bin/env python3
"""
Helper script to select 3 fixed visualization images from each validation dataset.

Run this script once to discover available images, then copy the printed
VIZ_IMAGES dictionary into combined_dataset_superset.py.

Usage:
    python training_runs/Combined/select_viz_images.py
"""
from pathlib import Path
import os
import random

# Match the dataset path from the training script
RUN_ON_WITS_CLUSTER = False

if RUN_ON_WITS_CLUSTER:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")
else:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Dataset val image directories (must match DATASET_CONFIGS in the training script)
VAL_IMAGE_DIRS = {
    "NR206": DATASETS_PATH / "NR206/val/img_unchanged",
    "Glaucoma": DATASETS_PATH / "Glaucoma (Disease)/val/img_unchanged",
    "HCMS": DATASETS_PATH / "HCMS/val/img_unchanged",
    "DME": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/val/img_unchanged",
    "HEG": DATASETS_PATH / "HEG/Observer1/val/img_unchanged",
    "OCTA500": DATASETS_PATH / "OCTA500/val/img_unchanged",
    "A2A_SDOCT_Control": DATASETS_PATH / "A2A_SDOCT/Control/val/img_unchanged",
    "A2A_SDOCT_AMD": DATASETS_PATH / "A2A_SDOCT/AMD/val/img_unchanged",
}

NUM_SAMPLES = 3
SEED = 42  # Fixed seed for reproducible selection


def get_image_files(directory: Path):
    """Get sorted list of image filenames in a directory."""
    if not directory.exists():
        return []
    files = sorted(
        entry.name
        for entry in os.scandir(directory)
        if entry.is_file() and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS
    )
    return files


def main():
    rng = random.Random(SEED)
    
    print("# =============================================================================")
    print("# FIXED VISUALIZATION IMAGES")
    print("# =============================================================================")
    print("# Selected by select_viz_images.py with seed=42.")
    print("# These image filenames (stems) are used by visualize_predictions_with_mapping")
    print("# to ensure the same images are visualized across training runs.")
    print("# =============================================================================")
    print("VIZ_IMAGES = {")
    
    for ds_name, val_dir in VAL_IMAGE_DIRS.items():
        files = get_image_files(val_dir)
        if not files:
            print(f'    # "{ds_name}": directory not found or empty: {val_dir}')
            continue
        
        # Pick NUM_SAMPLES evenly spaced from sorted list for good coverage
        if len(files) <= NUM_SAMPLES:
            selected = files
        else:
            # Evenly spaced selection for diversity
            step = len(files) / NUM_SAMPLES
            indices = [int(i * step) for i in range(NUM_SAMPLES)]
            selected = [files[i] for i in indices]
        
        # Get stems (without extension)
        stems = [Path(f).stem for f in selected]
        stems_str = ", ".join(f'"{s}"' for s in stems)
        print(f'    "{ds_name}": [{stems_str}],')
    
    print("}")
    print()
    print(f"# Total datasets checked: {len(VAL_IMAGE_DIRS)}")


if __name__ == "__main__":
    main()