#!/usr/bin/env python3
"""
Save example images and GT masks from each dataset for use in a research report.

Creates side-by-side visualizations with:
- Original grayscale OCT image
- Colorized GT mask using the same palette as combined_dataset_superset.py
- Legend showing class labels with corresponding colors

Color mapping follows the superset class convention:
Each local class gets the color of its FIRST (minimum) mapped superset class.
This ensures anatomically equivalent classes have the same color across datasets.
"""
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# =============================================================================
# PATH CONFIGURATION
# =============================================================================
RUN_ON_WITS_CLUSTER = False

if RUN_ON_WITS_CLUSTER:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")
    OUTPUT_PATH = Path("/path/to/sam2-oct/training_runs/Combined/dataset_examples")
else:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")
    OUTPUT_PATH = Path("/path/to/sam2-oct/training_runs/Combined/dataset_examples")

# =============================================================================
# SUPERSET COLOR PALETTE (K=13 superset classes)
# =============================================================================
# This is the master palette - each superset class has a fixed color.
# Local classes get their color based on which superset class(es) they map to.
SUPERSET_PALETTE = [
    (0.0, 0.0, 0.0),       # 0: Black (Background)
    (0.9, 0.1, 0.1),       # 1: Red (RNFL)
    (0.1, 0.9, 0.1),       # 2: Green (GCL)
    (0.1, 0.1, 0.9),       # 3: Blue (IPL)
    (0.9, 0.9, 0.1),       # 4: Yellow (INL)
    (0.9, 0.1, 0.9),       # 5: Magenta (OPL)
    (0.1, 0.9, 0.9),       # 6: Cyan (ONL)
    (0.9, 0.5, 0.1),       # 7: Orange (IS)
    (0.5, 0.1, 0.9),       # 8: Purple (OS)
    (0.1, 0.5, 0.9),       # 9: Light Blue (RPE)
    (0.5, 0.9, 0.1),       # 10: Lime (Choroid)
    (0.9, 0.1, 0.5),       # 11: Pink (Optic disc)
    (0.5, 0.5, 0.5),       # 12: Gray (Fluid)
]

# =============================================================================
# CLASS-TO-SUPERSET MAPPINGS (same as combined_dataset_superset.py)
# =============================================================================
# Each local class maps to one or more superset classes.
# The color for a local class is determined by its FIRST (minimum) superset class.

MAP_NR206 = {
    0: [0, 10],  # Background (incl. Choroid) -> 0,10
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
    9: [10],     # Choroid -> 10
    10: [11],    # Optic disc -> 11
}

MAP_HCMS = {
    0: [0,10],  # Background (incl. Choroid) -> 0,10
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
    0: [0, 10],  # Background (incl. Choroid) -> 0,10
    1: [1],      # RNFL -> 1
    2: [2, 3],   # GCL+IPL -> 2,3
    3: [4],      # INL -> 4
    4: [5],      # OPL -> 5
    5: [6],      # ONL -> 6
    6: [7, 8],   # IS+OS -> 7,8
    7: [9],      # RPE -> 9
    8: [12],     # Fluid -> 12
}

MAP_HEG = {
    0: [0, 10],  # Background (incl. Choroid) -> 0,10
    1: [1],      # RNFL -> 1
    2: [2, 3],   # GCL+IPL -> 2,3
    3: [4],      # INL -> 4
    4: [5],      # OPL -> 5
    5: [6,7],    # ONL+IS -> 6,7
    6: [8],      # OS -> 8
    7: [9],      # RPE -> 9
}

MAP_OCTA500 = {
    0: [0, 10],     # Background (incl. Choroid) -> 0,10
    1: [1, 2, 3],   # RNFL+GCL+IPL -> 1,2,3
    2: [4, 5],      # INL+OPL -> 4,5
    3: [6],         # ONL -> 6
    4: [7, 8],      # IS+OS -> 7,8
    5: [9],         # RPE -> 9
}

MAP_A2A_SDOCT = {
    0: [0, 10],           # Background (incl. Choroid) -> 0,10
    1: [1, 2, 3, 4, 5, 6, 7, 8],   # Inner Retina (RNFL→ONL) -> 1,2,3,4,5,6,7,8
    2: [9],      # Outer Retina (RPE) -> 9
}

# =============================================================================
# DATASET CONFIGURATIONS
# =============================================================================
DATASET_CONFIGS = {
    "NR206": {
        "num_classes": 9,
        "train_images": DATASETS_PATH / "NR206/train/img_unchanged",
        "train_masks": DATASETS_PATH / "NR206/train/mask_unchanged",
        "class_mapping": MAP_NR206,
        "class_names": [
            "Background+Choroid",    # 0
            "RNFL",          # 1
            "GCL+IPL",       # 2
            "INL",           # 3
            "OPL",           # 4
            "ONL",           # 5
            "IS",            # 6
            "OS",            # 7
            "RPE",           # 8
        ],
    },
    "Glaucoma": {
        "num_classes": 11,
        "train_images": DATASETS_PATH / "Glaucoma (Disease)/train/img_unchanged",
        "train_masks": DATASETS_PATH / "Glaucoma (Disease)/train/mask_unchanged",
        "class_mapping": MAP_GLAUCOMA,
        "class_names": [
            "Background",    # 0
            "RNFL",          # 1
            "GCL",           # 2
            "IPL",           # 3
            "INL",           # 4
            "OPL",           # 5
            "ONL",           # 6
            "IS+OS",         # 7
            "RPE",           # 8
            "Choroid",            # 9
            "Optic disc",       # 10
        ],
    },
    "HCMS": {
        "num_classes": 9,
        "train_images": DATASETS_PATH / "HCMS/train/img_unchanged",
        "train_masks": DATASETS_PATH / "HCMS/train/mask_unchanged",
        "class_mapping": MAP_HCMS,
        "class_names": [
            "Background+Choroid",    # 0
            "RNFL",          # 1
            "GCL+IPL",       # 2
            "INL",           # 3
            "OPL",           # 4
            "ONL",        # 5
            "IS",        # 6
            "OS",            # 7
            "RPE",           # 8
        ],
    },
    "DME": {
        "num_classes": 9,
        "train_images": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/train/img_unchanged",
        "train_masks": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/train/mask_unchanged",
        "class_mapping": MAP_DME,
        "class_names": [
            "Background+Choroid",    # 0
            "RNFL",          # 1
            "GCL+IPL",       # 2
            "INL",           # 3
            "OPL",           # 4
            "ONL",           # 5
            "IS+OS",         # 6
            "RPE",           # 7
            "Fluid",         # 8
        ],
    },
    "HEG": {
        "num_classes": 8,
        "train_images": DATASETS_PATH / "HEG/Observer1/train/img_unchanged",
        "train_masks": DATASETS_PATH / "HEG/Observer1/train/mask_unchanged",
        "class_mapping": MAP_HEG,
        "class_names": [
            "Background+Choroid",    # 0
            "RNFL",          # 1
            "GCL+IPL",       # 2
            "INL",           # 3
            "OPL",           # 4
            "ONL+IS",           # 5
            "OS",         # 6
            "RPE",           # 7
        ],
    },
    "OCTA500": {
        "num_classes": 6,
        "train_images": DATASETS_PATH / "OCTA500/train/img_unchanged",
        "train_masks": DATASETS_PATH / "OCTA500/train/mask_unchanged",
        "class_mapping": MAP_OCTA500,
        "class_names": [
            "Background+Choroid",        # 0
            "RNFL+GCL+IPL",      # 1
            "INL+OPL",           # 2
            "ONL",               # 3
            "IS+OS",             # 4
            "RPE",               # 5
        ],
    },
    "A2A_SDOCT": {
        "num_classes": 3,
        "train_images": DATASETS_PATH / "A2A_SDOCT/Control/train/img_unchanged",
        "train_masks": DATASETS_PATH / "A2A_SDOCT/Control/train/mask_unchanged",
        "class_mapping": MAP_A2A_SDOCT,
        "class_names": [
            "Background+Choroid",        # 0
            "Inner Retina",      # 1
            "RPE",      # 2
        ],
    },
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Common prefixes to strip when matching image/mask filenames
FILENAME_PREFIXES_TO_STRIP = ("Image_", "Mask_", "image_", "mask_", "IMG_", "MSK_")


def normalize_filename_stem(stem: str) -> str:
    """Normalize a filename stem by stripping common image/mask prefixes."""
    for prefix in FILENAME_PREFIXES_TO_STRIP:
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def get_image_files(directory: Path) -> List[Path]:
    """Get list of image files from a directory."""
    return [
        Path(entry.path) for entry in os.scandir(directory)
        if entry.is_file() and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS
    ]


def build_dataset_palette(
    class_mapping: Dict[int, List[int]],
    num_classes: int,
) -> List[Tuple[float, float, float]]:
    """
    Build a color palette for a dataset based on its superset class mapping.
    
    Each local class gets the color of its FIRST (minimum) mapped superset class.
    This ensures anatomically equivalent classes have consistent colors across datasets.
    
    Args:
        class_mapping: Dict mapping local class IDs to lists of superset IDs
        num_classes: Number of local classes in this dataset
        
    Returns:
        List of (R, G, B) tuples, one per local class
    """
    palette = []
    for local_class in range(num_classes):
        if local_class in class_mapping:
            superset_ids = class_mapping[local_class]
            # Use the FIRST (minimum) superset class for color
            base_superset_id = min(superset_ids)
        else:
            # Fallback to class 0 if not in mapping
            base_superset_id = 0
        
        # Get color from superset palette
        color = SUPERSET_PALETTE[base_superset_id % len(SUPERSET_PALETTE)]
        palette.append(color)
    
    return palette


def index_mask_to_rgb(
    mask: np.ndarray, 
    palette: List[Tuple[float, float, float]], 
) -> np.ndarray:
    """Convert an index mask to RGB image using a color palette.
    
    Args:
        mask: 2D array of class indices [H, W]
        palette: List of (R, G, B) tuples, values in [0, 1]
        
    Returns:
        RGB image as numpy array [H, W, 3]
    """
    H, W = mask.shape
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    
    for class_idx, color in enumerate(palette):
        mask_class = (mask == class_idx)
        for c in range(3):
            rgb[..., c] += mask_class * color[c]
    
    return np.clip(rgb, 0, 1)


def create_legend_handles(
    class_names: List[str],
    palette: List[Tuple[float, float, float]],
    class_mapping: Dict[int, List[int]],
    present_classes: Optional[set] = None,
) -> List[mpatches.Patch]:
    """Create legend handles for matplotlib with superset class info.
    
    Args:
        class_names: List of class names
        palette: Color palette (built from superset mapping)
        class_mapping: Dict mapping local class IDs to superset IDs
        present_classes: Optional set of class indices that are present in the mask
        
    Returns:
        List of matplotlib Patch objects for the legend
    """
    handles = []
    for idx, name in enumerate(class_names):
        if present_classes is not None and idx not in present_classes:
            continue  # Skip classes not present in the mask
        
        color = palette[idx] if idx < len(palette) else (0.5, 0.5, 0.5)
        
        # Get superset IDs for this class
        if idx in class_mapping:
            superset_ids = class_mapping[idx]
            superset_str = ",".join(str(s) for s in superset_ids)
            label = f"{idx}: {name} (→{superset_str})"
        else:
            label = f"{idx}: {name}"
        
        patch = mpatches.Patch(color=color, label=label)
        handles.append(patch)
    return handles


def save_dataset_example(
    dataset_name: str,
    config: Dict,
    output_dir: Path,
) -> bool:
    """Save an example image and GT mask from a dataset.
    
    Args:
        dataset_name: Name of the dataset
        config: Dataset configuration dict
        output_dir: Directory to save output
        
    Returns:
        True if successful, False otherwise
    """
    image_dir = config["train_images"]
    mask_dir = config["train_masks"]
    class_names = config["class_names"]
    num_classes = config["num_classes"]
    class_mapping = config["class_mapping"]
    
    # Check directories exist
    if not image_dir.exists():
        print(f"Warning: Image directory not found for {dataset_name}: {image_dir}")
        return False
    if not mask_dir.exists():
        print(f"Warning: Mask directory not found for {dataset_name}: {mask_dir}")
        return False
    
    # Get image files
    image_files = get_image_files(image_dir)
    if not image_files:
        print(f"Warning: No image files found for {dataset_name}")
        return False
    
    # Build mask lookup
    mask_files = get_image_files(mask_dir)
    mask_lookup = {}
    for mask_path in mask_files:
        normalized_stem = normalize_filename_stem(mask_path.stem)
        mask_lookup[normalized_stem] = mask_path
    
    # Find first valid image-mask pair
    image_path = None
    mask_path = None
    for img_file in sorted(image_files):
        normalized_stem = normalize_filename_stem(img_file.stem)
        if normalized_stem in mask_lookup:
            image_path = img_file
            mask_path = mask_lookup[normalized_stem]
            break
    
    if image_path is None or mask_path is None:
        print(f"Warning: No matching image-mask pair found for {dataset_name}")
        return False
    
    # Load image and mask
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path)
    
    image_np = np.array(image)
    mask_np = np.array(mask, dtype=np.uint8)
    
    # Handle 3-channel masks
    if mask_np.ndim == 3:
        mask_np = mask_np[..., 0]
    
    # Build dataset-specific palette based on superset mapping
    palette = build_dataset_palette(class_mapping, num_classes)
    
    # Convert mask to RGB using the superset-based palette
    mask_rgb = index_mask_to_rgb(mask_np, palette)
    
    # Find present classes in mask
    present_classes = set(np.unique(mask_np))
    
    # Create figure with side-by-side images and legend
    fig = plt.figure(figsize=(14, 6))
    
    # Create grid spec for layout: 2 image panels on top, legend below
    gs = fig.add_gridspec(2, 2, height_ratios=[4, 1], hspace=0.3, wspace=0.05)
    
    # Original image
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(image_np)
    ax1.set_title(f"Original Image", fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    # GT Mask
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(mask_rgb)
    ax2.set_title(f"Ground Truth Mask", fontsize=12, fontweight='bold')
    ax2.axis('off')
    
    # Legend (spanning both columns)
    ax_legend = fig.add_subplot(gs[1, :])
    ax_legend.axis('off')
    
    # Create legend handles for present classes only (with superset info)
    handles = create_legend_handles(class_names, palette, class_mapping, present_classes)
    
    # Add legend
    legend = ax_legend.legend(
        handles=handles,
        loc='center',
        ncol=min(len(handles), 5),  # Max 5 columns
        fontsize=9,
        frameon=True,
        fancybox=True,
        shadow=True,
        title=f"Class Legend ({dataset_name}) - Local:Name (→Superset)",
        title_fontsize=10,
    )
    
    # Main title
    fig.suptitle(f"{dataset_name} Dataset Example", fontsize=14, fontweight='bold', y=0.98)
    
    # Save figure
    output_path = output_dir / f"{dataset_name}_example.png"
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    
    print(f"Saved: {output_path}")

    # --- Save progressive overlay images (mask covering right portion) ---
    image_float = image_np.astype(np.float32) / 255.0
    overlay_alpha = 0.5  # blend strength in the covered region
    W = image_np.shape[1]
    coverages = [0.25, 0.50, 0.75]

    for coverage in coverages:
        cover_start = int(W * (1 - coverage))

        composite = image_np.copy()
        region_img = image_float[:, cover_start:, :]
        region_mask = mask_rgb[:, cover_start:, :]
        blended = (1 - overlay_alpha) * region_img + overlay_alpha * region_mask
        composite[:, cover_start:, :] = (np.clip(blended, 0, 1) * 255).astype(np.uint8)

        overlay_img = Image.fromarray(composite)
        overlay_path = output_dir / f"{dataset_name}_overlay_{int(coverage * 100)}pct.png"
        overlay_img.save(overlay_path)
        print(f"Saved: {overlay_path}")

    return True


def main():
    """Main function to save examples from all datasets."""
    print("=" * 60)
    print("Saving Dataset Examples for Research Report")
    print("Using superset-based color mapping for consistency")
    print("=" * 60)
    
    # Print superset color legend
    print("\nSuperset Color Reference:")
    superset_names = [
        "Background", "RNFL", "GCL", "IPL", "INL", "OPL", 
        "ONL", "IS", "OS", "RPE", "Choroid", "Optic disc", "Fluid"
    ]
    for i, (name, color) in enumerate(zip(superset_names, SUPERSET_PALETTE)):
        r, g, b = [int(c * 255) for c in color]
        print(f"  {i:2d}: {name:12s} RGB({r:3d},{g:3d},{b:3d})")
    print()
    
    # Create output directory
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUTPUT_PATH}")
    print()
    
    # Process each dataset
    successful = 0
    failed = 0
    
    for dataset_name, config in DATASET_CONFIGS.items():
        print(f"Processing {dataset_name}...")
        if save_dataset_example(dataset_name, config, OUTPUT_PATH):
            successful += 1
        else:
            failed += 1
        print()
    
    # Summary
    print("=" * 60)
    print(f"Complete! Successful: {successful}, Failed: {failed}")
    print(f"Output saved to: {OUTPUT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
