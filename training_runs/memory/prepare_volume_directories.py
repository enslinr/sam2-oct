#!/usr/bin/env python3
"""
Prepare per-volume directories from flat OCT image/mask folders.

For each dataset (OCTA500, DME), this script:
  1. Parses filenames to extract (subject_id, slice_id).
  2. Groups and sorts slices per volume.
  3. Creates per-volume directories with sequentially numbered PNG symlinks
     (compatible with SAM2's load_video_frames after the PNG extension patch).
  4. Creates matching mask directories.
  5. Saves a JSON manifest for downstream scripts.

Usage:
    python prepare_volume_directories.py --dataset OCTA500
    python prepare_volume_directories.py --dataset DME
    python prepare_volume_directories.py --dataset all
"""
from pathlib import Path
import argparse
import json
import os
import re
import shutil
from collections import defaultdict

# ---------------------------------------------------------------------------
# Dataset paths and config
# ---------------------------------------------------------------------------

RUN_ON_WITS_CLUSTER = False

if RUN_ON_WITS_CLUSTER:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")
    OUTPUT_ROOT = Path("/path/to/datasets/OCT/2_processed_data/volume_dirs")
else:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")
    OUTPUT_ROOT = Path("/path/to/datasets/OCT/2_processed_data/volume_dirs")

DATASET_CONFIGS = {
    "OCTA500": {
        "test_images": DATASETS_PATH / "OCTA500/test/img_unchanged",
        "test_masks": DATASETS_PATH / "OCTA500/test/mask_unchanged",
        "train_images": DATASETS_PATH / "OCTA500/train/img_unchanged",
        "train_masks": DATASETS_PATH / "OCTA500/train/mask_unchanged",
        "val_images": DATASETS_PATH / "OCTA500/val/img_unchanged",
        "val_masks": DATASETS_PATH / "OCTA500/val/mask_unchanged",
        # Regex applied to the stem after stripping "Image_" prefix
        "volume_id_pattern": r"^(\d+)_(\d+)$",
        "num_classes": 6,
        "ignore_index": 255,
    },
    "DME": {
        "test_images": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/test/img_unchanged",
        "test_masks": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/test/mask_unchanged",
        "train_images": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/train/img_unchanged",
        "train_masks": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/train/mask_unchanged",
        "val_images": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/val/img_unchanged",
        "val_masks": DATASETS_PATH / "Duke SD-OCT (DME)/manual1/val/mask_unchanged",
        # Regex applied to the stem after stripping "Image_" prefix
        "volume_id_pattern": r"^Subject_(\d+)_(\d+)$",
        "num_classes": 9,
        "ignore_index": 255,
    },
}


def strip_image_prefix(stem: str) -> str:
    """Remove the 'Image_' or 'Mask_' prefix from a filename stem."""
    for prefix in ("Image_", "Mask_", "image_", "mask_"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def group_by_volume(image_dir: Path, pattern: str):
    """
    Group image files by volume using a regex pattern.

    Returns:
        dict: {subject_id: [(slice_id_int, filename), ...]} sorted by slice_id.
    """
    volumes = defaultdict(list)
    regex = re.compile(pattern)

    for f in sorted(image_dir.iterdir()):
        if f.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            continue
        stem = strip_image_prefix(f.stem)
        m = regex.match(stem)
        if m is None:
            continue
        subject_id = m.group(1)
        slice_id = int(m.group(2))
        volumes[subject_id].append((slice_id, f.name))

    # Sort slices within each volume by slice_id
    for subj in volumes:
        volumes[subj].sort(key=lambda x: x[0])

    return dict(volumes)


def find_matching_mask(img_name: str, mask_dir: Path) -> Path:
    """
    Find the mask file corresponding to an image file.
    Tries: same name, Image_->Mask_ substitution, case variants.
    """
    stem = Path(img_name).stem
    suffix = Path(img_name).suffix

    # Direct match
    candidates = [
        mask_dir / img_name,
        mask_dir / img_name.replace("Image_", "Mask_"),
        mask_dir / img_name.replace("image_", "mask_"),
        mask_dir / f"{stem}.png",
        mask_dir / f"{stem.replace('Image_', 'Mask_')}.png",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"No mask found for '{img_name}' in {mask_dir}. Tried: {[str(c) for c in candidates]}"
    )


def create_volume_dirs(
    dataset_name: str,
    split: str,
    image_dir: Path,
    mask_dir: Path,
    pattern: str,
    output_root: Path,
    use_symlinks: bool = False,
):
    """
    Create per-volume directories with sequential numbering.

    Structure:
        output_root/dataset_name/split/volumes/{subject_id}/00000.png, 00001.png, ...
        output_root/dataset_name/split/volume_masks/{subject_id}/00000.png, 00001.png, ...
    """
    if not image_dir.exists():
        print(f"  [SKIP] Image dir does not exist: {image_dir}")
        return {}

    volumes = group_by_volume(image_dir, pattern)
    if not volumes:
        print(f"  [SKIP] No volumes found in {image_dir}")
        return {}

    vol_out = output_root / dataset_name / split / "volumes"
    mask_out = output_root / dataset_name / split / "volume_masks"

    manifest = {}

    for subject_id, slices in sorted(volumes.items()):
        subj_vol_dir = vol_out / subject_id
        subj_mask_dir = mask_out / subject_id
        subj_vol_dir.mkdir(parents=True, exist_ok=True)
        subj_mask_dir.mkdir(parents=True, exist_ok=True)

        entries = []
        for frame_idx, (slice_id, img_name) in enumerate(slices):
            seq_name = f"{frame_idx:05d}.png"

            # Image
            src_img = image_dir / img_name
            dst_img = subj_vol_dir / seq_name
            if not dst_img.exists():
                if use_symlinks:
                    os.symlink(src_img, dst_img)
                else:
                    shutil.copy2(src_img, dst_img)

            # Mask
            src_mask = find_matching_mask(img_name, mask_dir)
            dst_mask = subj_mask_dir / seq_name
            if not dst_mask.exists():
                if use_symlinks:
                    os.symlink(src_mask, dst_mask)
                else:
                    shutil.copy2(src_mask, dst_mask)

            entries.append({
                "frame_idx": frame_idx,
                "slice_id": slice_id,
                "original_image": str(src_img),
                "original_mask": str(src_mask),
                "volume_image": str(dst_img),
                "volume_mask": str(dst_mask),
            })

        manifest[subject_id] = entries
        print(f"  Volume {subject_id}: {len(slices)} slices")

    return manifest


def process_dataset(dataset_name: str, splits=("test", "val", "train")):
    """Process all splits for a dataset."""
    cfg = DATASET_CONFIGS[dataset_name]
    pattern = cfg["volume_id_pattern"]
    full_manifest = {}

    for split in splits:
        img_key = f"{split}_images"
        mask_key = f"{split}_masks"
        if img_key not in cfg or mask_key not in cfg:
            continue

        print(f"\n--- {dataset_name} / {split} ---")
        manifest = create_volume_dirs(
            dataset_name=dataset_name,
            split=split,
            image_dir=cfg[img_key],
            mask_dir=cfg[mask_key],
            pattern=pattern,
            output_root=OUTPUT_ROOT,
            use_symlinks=False,  # Windows doesn't support symlinks without admin
        )
        full_manifest[split] = manifest

        # Summary
        total_slices = sum(len(v) for v in manifest.values())
        print(f"  => {len(manifest)} volumes, {total_slices} total slices")

    # Save manifest
    manifest_path = OUTPUT_ROOT / dataset_name / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(full_manifest, f, indent=2)
    print(f"\nManifest saved to {manifest_path}")

    # Save dataset config
    config_path = OUTPUT_ROOT / dataset_name / "config.json"
    with open(config_path, "w") as f:
        json.dump({
            "num_classes": cfg["num_classes"],
            "ignore_index": cfg.get("ignore_index", 255),
            "volume_id_pattern": pattern,
        }, f, indent=2)
    print(f"Config saved to {config_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare per-volume directories for SAM2 memory experiments")
    parser.add_argument(
        "--dataset", type=str, default="all",
        choices=["OCTA500", "DME", "all"],
        help="Which dataset to prepare (default: all)",
    )
    parser.add_argument(
        "--splits", type=str, nargs="+", default=["test"],
        help="Which splits to prepare (default: test)",
    )
    args = parser.parse_args()

    datasets = list(DATASET_CONFIGS.keys()) if args.dataset == "all" else [args.dataset]

    for ds in datasets:
        print(f"\n{'='*60}")
        print(f"Processing: {ds}")
        print(f"{'='*60}")
        process_dataset(ds, splits=args.splits)


if __name__ == "__main__":
    main()
