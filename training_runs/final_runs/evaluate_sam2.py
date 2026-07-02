#!/usr/bin/env python3
"""
Evaluation script for Semantic SAM2 on paired image/mask segmentation datasets.

Loads a trained checkpoint and evaluates it on the test set of one of three datasets:
  - DME (Duke SD-OCT)
  - NR206
  - Glaucoma

Background (class 0) is excluded from mean IoU and mean Dice metrics.
Optionally compares against two other models (via prediction mask directories)
using the Wilcoxon signed-rank test.

Usage examples:
    python evaluate_sam2.py --dataset DME
    python evaluate_sam2.py --dataset DME --pred-masks-a /path/to/modelA/preds --name-a "ModelA" /
                                          --pred-masks-b /path/to/modelB/preds --name-b "ModelB"
"""
from pathlib import Path

RUN_ON_WITS_CLUSTER = False

# --- Your cluster layout ---
if RUN_ON_WITS_CLUSTER:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")
else:
    DATASETS_PATH = Path("/path/to/datasets/OCT/2_processed_data")


import argparse
import csv
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
import torchvision.transforms.functional as TF

from setup_imports import root_dir
from semantic_sam2.build_semantic_sam2 import build_semantic_sam2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

HEALTHY_MEAN = (0.238, 0.238, 0.238)
HEALTHY_STD = (0.168, 0.168, 0.168)

NORMALIZATION_PRESETS: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "healthy": (HEALTHY_MEAN, HEALTHY_STD),
}

# Dataset configurations: (test_images_subpath, test_masks_subpath, num_classes)
DATASET_CONFIGS = {
    "DME": {
        "test_images": "Duke SD-OCT (DME)/manual1/test/img_unchanged",
        "test_masks": "Duke SD-OCT (DME)/manual1/test/mask_unchanged",
        "num_classes": 9,
        "checkpoint_path": r"/path/to/sam2-oct/checkpoints/trained_checkpoints/final_runs_DME_last.pt"
        # "checkpoint_path": r"/path/to/sam2-oct/checkpoints/trained_checkpoints/final_runs_DME_best.pt"
    },
    "NR206": {
        "test_images": "NR206/test/img_unchanged",
        "test_masks": "NR206/test/mask_unchanged",
        "num_classes": 9,
        "checkpoint_path": r"/path/to/sam2-oct/checkpoints/trained_checkpoints/final_runs_NR206_last.pt"
        # "checkpoint_path": r"/path/to/sam2-oct/checkpoints/trained_checkpoints/final_runs_NR206_best.pt"
    },
    "Glaucoma": {
        "test_images": "Glaucoma (Disease)/test/img_unchanged",
        "test_masks": "Glaucoma (Disease)/test/mask_unchanged",
        "num_classes": 11,
        "checkpoint_path": r"/path/to/sam2-oct/checkpoints/trained_checkpoints/final_runs_Glaucoma_last.pt"
        # "checkpoint_path": r"/path/to/sam2-oct/checkpoints/trained_checkpoints/final_runs_Glaucoma_best.pt"
    },
}

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_normalization(name: Optional[str]) -> Tuple[bool, Tuple[float, float, float], Tuple[float, float, float]]:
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


def _strip_prefix(stem: str) -> str:
    """Remove common image/mask prefixes for matching."""
    for prefix in ("Image_", "Mask_", "image_", "mask_"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


# ---------------------------------------------------------------------------
# Per-image metric computation
# ---------------------------------------------------------------------------

def compute_single_image_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int,
    ignore_index: Optional[int] = None,
) -> Dict[str, float]:
    """Compute IoU and Dice per class for a single image. Returns a flat dict."""
    if ignore_index is not None:
        valid = target != ignore_index
    else:
        valid = np.ones_like(target, dtype=bool)

    result: Dict[str, float] = {}
    iou_excl_bg = []
    dice_excl_bg = []

    for c in range(num_classes):
        pred_c = (pred == c) & valid
        target_c = (target == c) & valid
        intersection = np.logical_and(pred_c, target_c).sum()
        pred_sum = pred_c.sum()
        target_sum = target_c.sum()
        union = pred_sum + target_sum - intersection

        if union == 0 and pred_sum == 0 and target_sum == 0:
            iou = 1.0
        elif union > 0:
            iou = float(intersection) / float(union)
        else:
            iou = 0.0

        denom = pred_sum + target_sum
        dice = 1.0 if denom == 0 else float(2.0 * intersection) / float(denom)

        result[f"class_{c}_iou"] = iou
        result[f"class_{c}_dice"] = dice
        if c != 0:
            iou_excl_bg.append(iou)
            dice_excl_bg.append(dice)

    result["mean_iou_excl_bg"] = float(np.mean(iou_excl_bg)) if iou_excl_bg else 0.0
    result["mean_dice_excl_bg"] = float(np.mean(dice_excl_bg)) if dice_excl_bg else 0.0
    return result


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PairedImageMaskDataset(torch.utils.data.Dataset):
    """Dataset that pairs images and masks located in separate directories."""

    def __init__(
        self,
        image_dir: Path,
        mask_dir: Path,
        image_size: int,
        num_classes: Optional[int] = None,
        ignore_index: Optional[int] = None,
        norm_mean: Tuple = IMAGENET_MEAN,
        norm_std: Tuple = IMAGENET_STD,
        apply_norm: bool = True,
        aspect_pad: bool = False,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        mask_lookup = {}
        mask_candidates = [
            p for p in self.mask_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not mask_candidates:
            raise ValueError(f"No mask files found under {self.mask_dir}")
        for mask_path in mask_candidates:
            stem = _strip_prefix(mask_path.stem)
            if stem in mask_lookup:
                continue
            mask_lookup[stem] = mask_path

        image_candidates = [
            p for p in self.image_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not image_candidates:
            raise ValueError(f"No image files found under {self.image_dir}")

        self.pairs = []
        for image_path in sorted(image_candidates):
            key = _strip_prefix(image_path.stem)
            mask_path = mask_lookup.get(key)
            if mask_path is None:
                logging.warning("Skipping '%s' because no matching mask was found.", image_path.name)
                continue
            self.pairs.append((image_path, mask_path))

        if not self.pairs:
            raise ValueError("No image/mask pairs found.")

        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.apply_norm = apply_norm
        self.image_size = image_size
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.aspect_pad = aspect_pad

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

        if self.aspect_pad:
            image_np, mask_array = self._aspect_pad_sample(image_np, mask_np)
            image = Image.fromarray(image_np)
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

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
        }

    def _aspect_pad_sample(
        self, image_np: np.ndarray, mask_np: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        import cv2
        h, w = image_np.shape[:2]
        target = self.image_size
        scale = target / max(h, w)
        new_h = int(round(h * scale))
        new_w = int(round(w * scale))
        image_resized = cv2.resize(image_np, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if mask_np.ndim == 3:
            mask_np = mask_np[..., 0]
        mask_resized = cv2.resize(mask_np, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        pad_fill = self.ignore_index if self.ignore_index is not None else 0
        padded_image = np.zeros((target, target, image_resized.shape[2]), dtype=image_resized.dtype)
        padded_mask = np.full((target, target), pad_fill, dtype=np.int64)
        pad_top = (target - new_h) // 2
        pad_left = (target - new_w) // 2
        padded_image[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = image_resized
        padded_mask[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = mask_resized.astype(np.int64)
        return padded_image, padded_mask


# ---------------------------------------------------------------------------
# Model inference helpers
# ---------------------------------------------------------------------------

def inverse_transform_logits(
    logits: torch.Tensor,
    dataset: PairedImageMaskDataset,
    orig_h: int,
    orig_w: int,
) -> torch.Tensor:
    target = dataset.image_size
    if dataset.aspect_pad:
        scale = target / max(orig_h, orig_w)
        new_h = int(round(orig_h * scale))
        new_w = int(round(orig_w * scale))
        pad_top = (target - new_h) // 2
        pad_left = (target - new_w) // 2
        content = logits[:, pad_top:pad_top + new_h, pad_left:pad_left + new_w]
        return F.interpolate(
            content.unsqueeze(0), size=(orig_h, orig_w),
            mode="bilinear", align_corners=False,
        ).squeeze(0)
    return F.interpolate(
        logits.unsqueeze(0), size=(orig_h, orig_w),
        mode="bilinear", align_corners=False,
    ).squeeze(0)


def forward_semantic_logits(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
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


# ---------------------------------------------------------------------------
# Evaluation: SAM2 model
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    ignore_index: Optional[int],
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Evaluate model, returning (aggregate_metrics, per_image_records)."""
    model.eval()
    dataset: PairedImageMaskDataset = dataloader.dataset
    per_image_records: List[Dict[str, Any]] = []

    for batch in tqdm(dataloader, desc="Evaluating SAM2", dynamic_ncols=True):
        images = batch["image"].to(device, non_blocking=True)
        logits = forward_semantic_logits(model, images)
        batch_size = images.size(0)

        for i in range(batch_size):
            image_name = _strip_prefix(Path(batch["image_path"][i]).stem)
            mask_path = batch["mask_path"][i]
            orig_mask_np = np.array(Image.open(mask_path), dtype=np.int64)
            if orig_mask_np.ndim == 3:
                orig_mask_np = orig_mask_np[..., 0]
            orig_h, orig_w = orig_mask_np.shape

            sample_logits = inverse_transform_logits(logits[i], dataset, orig_h, orig_w)
            pred_np = sample_logits.argmax(dim=0).cpu().numpy()

            gt_mask = orig_mask_np.copy()
            if num_classes is not None:
                gt_mask[gt_mask >= num_classes] = ignore_index if ignore_index is not None else (num_classes - 1)
            if ignore_index is not None:
                gt_mask[gt_mask < 0] = ignore_index

            img_metrics = compute_single_image_metrics(pred_np, gt_mask, num_classes, ignore_index)
            img_metrics["image_name"] = image_name
            per_image_records.append(img_metrics)

    agg = _aggregate_per_image(per_image_records)
    return agg, per_image_records


# ---------------------------------------------------------------------------
# Evaluation: external model prediction masks
# ---------------------------------------------------------------------------

def evaluate_prediction_masks(
    pred_mask_dir: Path,
    gt_mask_dir: Path,
    num_classes: int,
    ignore_index: Optional[int],
    model_name: str = "Model",
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Evaluate prediction masks from an external model against GT masks."""
    pred_mask_dir = Path(pred_mask_dir)
    gt_mask_dir = Path(gt_mask_dir)

    # Build GT lookup
    gt_lookup = {}
    for p in gt_mask_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            gt_lookup[_strip_prefix(p.stem)] = p

    # Build pred lookup
    pred_lookup = {}
    for p in pred_mask_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            pred_lookup[_strip_prefix(p.stem)] = p

    # Match by stem
    common_keys = sorted(set(gt_lookup.keys()) & set(pred_lookup.keys()))
    if not common_keys:
        raise ValueError(
            f"No matching image stems between pred dir ({pred_mask_dir}) "
            f"and GT dir ({gt_mask_dir})."
        )
    logging.info("%s: found %d matching pred/GT pairs", model_name, len(common_keys))

    per_image_records: List[Dict[str, Any]] = []
    for key in tqdm(common_keys, desc=f"Evaluating {model_name}", dynamic_ncols=True):
        pred_np = np.array(Image.open(pred_lookup[key]), dtype=np.int64)
        gt_np = np.array(Image.open(gt_lookup[key]), dtype=np.int64)
        if pred_np.ndim == 3:
            pred_np = pred_np[..., 0]
        if gt_np.ndim == 3:
            gt_np = gt_np[..., 0]

        # Resize pred to GT size if they differ
        if pred_np.shape != gt_np.shape:
            import cv2
            pred_np = cv2.resize(
                pred_np.astype(np.uint8), (gt_np.shape[1], gt_np.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int64)

        if num_classes is not None:
            gt_np[gt_np >= num_classes] = ignore_index if ignore_index is not None else (num_classes - 1)
        if ignore_index is not None:
            gt_np[gt_np < 0] = ignore_index

        img_metrics = compute_single_image_metrics(pred_np, gt_np, num_classes, ignore_index)
        img_metrics["image_name"] = key
        per_image_records.append(img_metrics)

    agg = _aggregate_per_image(per_image_records)
    return agg, per_image_records


# ---------------------------------------------------------------------------
# Aggregation helper
# ---------------------------------------------------------------------------

def _aggregate_per_image(
    records: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Compute mean and std of per-image metrics."""
    if not records:
        return {}
    metric_keys = [k for k in records[0] if k != "image_name"]
    agg: Dict[str, float] = {}
    for key in metric_keys:
        vals = [r[key] for r in records]
        agg[f"{key}_mean"] = float(np.mean(vals))
        agg[f"{key}_std"] = float(np.std(vals))
    return agg


# ---------------------------------------------------------------------------
# Load per-image metrics from CSV
# ---------------------------------------------------------------------------

def load_per_image_csv(
    csv_path: Path, model_name: str = "Model",
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Load per-image metrics from a CSV file produced by this or another eval script."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    records: List[Dict[str, Any]] = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rec: Dict[str, Any] = {"image_name": row["image_name"]}
            for key, val in row.items():
                if key == "image_name":
                    continue
                try:
                    rec[key] = float(val)
                except (ValueError, TypeError):
                    rec[key] = val
            records.append(rec)

    if not records:
        raise ValueError(f"No rows found in {csv_path}")

    logging.info("%s: loaded %d per-image records from %s", model_name, len(records), csv_path)
    agg = _aggregate_per_image(records)
    return agg, records


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def save_per_image_csv(
    records: List[Dict[str, Any]], path: Path, num_classes: int,
) -> None:
    fieldnames = ["image_name"]
    for c in range(num_classes):
        fieldnames.extend([f"class_{c}_iou", f"class_{c}_dice"])
    fieldnames.extend(["mean_iou_excl_bg", "mean_dice_excl_bg"])

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, "") for k in fieldnames})
    logging.info("Per-image metrics saved to %s", path)


def save_average_csv(
    agg_dict: Dict[str, Dict[str, float]], path: Path,
) -> None:
    """Save average metrics for all models into a single CSV.

    agg_dict: {model_name: {metric_name: value, ...}, ...}
    """
    all_metric_keys: list[str] = []
    for metrics in agg_dict.values():
        for k in metrics:
            if k not in all_metric_keys:
                all_metric_keys.append(k)

    fieldnames = ["model"] + all_metric_keys
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model_name, metrics in agg_dict.items():
            row = {"model": model_name}
            row.update(metrics)
            writer.writerow(row)
    logging.info("Average metrics saved to %s", path)


# ---------------------------------------------------------------------------
# Wilcoxon signed-rank test
# ---------------------------------------------------------------------------

def run_wilcoxon_tests(
    sam2_records: List[Dict[str, Any]],
    other_records: List[Dict[str, Any]],
    other_name: str,
    num_classes: int,
) -> Dict[str, Any]:
    """Run Wilcoxon signed-rank test between SAM2 and another model.

    Matches images by name and tests mean_iou_excl_bg and mean_dice_excl_bg,
    as well as per-class IoU and Dice.
    """
    from scipy.stats import wilcoxon

    sam2_by_name = {r["image_name"]: r for r in sam2_records}
    other_by_name = {r["image_name"]: r for r in other_records}
    common = sorted(set(sam2_by_name.keys()) & set(other_by_name.keys()))

    if len(common) < 2:
        logging.warning(
            "Only %d common images between SAM2 and %s; skipping Wilcoxon test.",
            len(common), other_name,
        )
        return {}

    metrics_to_test = ["mean_iou_excl_bg", "mean_dice_excl_bg"]
    for c in range(1, num_classes):  # skip background
        metrics_to_test.extend([f"class_{c}_iou", f"class_{c}_dice"])

    results: Dict[str, Any] = {"n_common_images": len(common)}
    for metric_key in metrics_to_test:
        sam2_vals = np.array([sam2_by_name[n][metric_key] for n in common])
        other_vals = np.array([other_by_name[n][metric_key] for n in common])
        diff = sam2_vals - other_vals

        # Skip if all differences are zero
        if np.all(diff == 0):
            results[metric_key] = {
                "sam2_mean": float(np.mean(sam2_vals)),
                f"{other_name}_mean": float(np.mean(other_vals)),
                "statistic": None,
                "p_value": 1.0,
                "note": "all differences are zero",
            }
            continue

        try:
            stat, p_val = wilcoxon(sam2_vals, other_vals, alternative="two-sided")
        except ValueError as exc:
            results[metric_key] = {"error": str(exc)}
            continue

        results[metric_key] = {
            "sam2_mean": float(np.mean(sam2_vals)),
            f"{other_name}_mean": float(np.mean(other_vals)),
            "diff_mean": float(np.mean(diff)),
            "statistic": float(stat),
            "p_value": float(p_val),
            "significant_0.05": p_val < 0.05,
        }
    return results


def print_wilcoxon_results(
    results: Dict[str, Any], sam2_name: str, other_name: str,
) -> None:
    n = results.get("n_common_images", "?")
    print(f"\n{'=' * 70}")
    print(f"  Wilcoxon signed-rank test: {sam2_name} vs {other_name} (n={n})")
    print(f"{'=' * 70}")
    for key, val in results.items():
        if key == "n_common_images":
            continue
        if not isinstance(val, dict):
            continue
        if "error" in val:
            print(f"  {key}: ERROR - {val['error']}")
            continue
        p = val.get("p_value", None)
        sig = val.get("significant_0.05", False)
        sam2_m = val.get("sam2_mean", 0)
        other_m = val.get(f"{other_name}_mean", 0)
        diff_m = val.get("diff_mean", 0)
        sig_marker = " *" if sig else ""
        print(f"  {key}:")
        print(f"    {sam2_name}={sam2_m:.4f}  {other_name}={other_m:.4f}  diff={diff_m:+.4f}  p={p:.4g}{sig_marker}")
    print(f"{'=' * 70}")


def save_wilcoxon_csv(
    all_results: Dict[str, Dict[str, Any]],
    path: Path,
) -> None:
    """Save Wilcoxon test results to CSV.

    all_results: {comparison_name: wilcoxon_results_dict, ...}
    """
    rows = []
    for comparison, results in all_results.items():
        n = results.get("n_common_images", "")
        for metric_key, val in results.items():
            if metric_key == "n_common_images" or not isinstance(val, dict):
                continue
            row = {"comparison": comparison, "metric": metric_key, "n_images": n}
            row.update({k: v for k, v in val.items()})
            rows.append(row)

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    logging.info("Wilcoxon results saved to %s", path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained Semantic SAM2 checkpoint on a test set.")

    parser.add_argument("--dataset", type=str, default="Glaucoma", choices=list(DATASET_CONFIGS.keys()),
                        help="Which dataset to evaluate on: DME, NR206, or Glaucoma.")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to the trained checkpoint (default: derived from --dataset config).")
    parser.add_argument("--config-file", type=str, default="configs/sam2.1/sam2.1_hiera_b+.yaml",
                        help="Hydra config name for the backbone.")

    parser.add_argument("--test-images", type=Path, default=None,
                        help="Override test image directory (default: derived from --dataset).")
    parser.add_argument("--test-masks", type=Path, default=None,
                        help="Override test mask directory (default: derived from --dataset).")
    parser.add_argument("--num-classes", type=int, default=None,
                        help="Override number of classes (default: derived from --dataset).")

    parser.add_argument("--device", type=str, default="cuda", help="Torch device.")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size for evaluation.")
    parser.add_argument("--num-workers", type=int, default=2, help="Data loader workers.")
    parser.add_argument("--ignore-index", type=int, default=-1, help="Ignore index in masks.")
    parser.add_argument("--img-normalization", type=str, choices=["none", "imagenet", "healthy"],
                        default="imagenet", help="Normalization preset.")
    parser.add_argument("--aspect-pad", default=False, action="store_true",
                        help="Resize longest side to image_size maintaining aspect ratio, then zero-pad.")

    # Comparison model EMV-net (CSV file or prediction mask directory)
    parser.add_argument("--compare-a", type=Path, default=None,
                        help="Per-image CSV file or prediction mask directory for comparison model A.")
    parser.add_argument("--name-a", type=str, default="ModelA",
                        help="Name for comparison model A.")

    # Comparison model LightReSeg (CSV file or prediction mask directory)
    parser.add_argument("--compare-b", type=Path, default=None,
                        help="Per-image CSV file or prediction mask directory for comparison model B.")
    parser.add_argument("--name-b", type=str, default="ModelB",
                        help="Name for comparison model B.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    # Resolve dataset config
    ds_cfg = DATASET_CONFIGS[args.dataset]
    test_images = args.test_images or (DATASETS_PATH / ds_cfg["test_images"])
    test_masks = args.test_masks or (DATASETS_PATH / ds_cfg["test_masks"])
    num_classes = args.num_classes or ds_cfg["num_classes"]
    checkpoint = args.checkpoint or ds_cfg["checkpoint_path"]

    logging.info("Dataset: %s", args.dataset)
    logging.info("Checkpoint: %s", checkpoint)
    logging.info("Test images: %s", test_images)
    logging.info("Test masks: %s", test_masks)
    logging.info("Num classes: %d", num_classes)

    try:
        apply_norm, norm_mean, norm_std = resolve_normalization(args.img_normalization)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            logging.warning("CUDA requested but unavailable; falling back to CPU.")
            device = torch.device("cpu")
    logging.info("Using device: %s", device)

    # ---- Build and evaluate SAM2 ----
    hydra_overrides = [
        "++model._target_=semantic_sam2.semantic_sam2_components.SAM2Semantic",
        f"++model.num_classes={num_classes}",
        "++model.num_maskmem=0",
        "++model.use_mask_input_as_output_without_sam=false",
        "++model.multimask_output_in_sam=false",
        "++model.pred_obj_scores=false",
        "++model.pred_obj_scores_mlp=false",
        "++model.fixed_no_obj_ptr=false",
    ]

    logging.info("Building model from config '%s'", args.config_file)
    model = build_semantic_sam2(
        config_file=args.config_file,
        ckpt_path=checkpoint,
        device=str(device),
        mode="eval",
        hydra_overrides_extra=hydra_overrides,
        apply_postprocessing=False,
        use_load_checkpoint_staged_safe=True,
    )
    model.num_maskmem = 0
    model.use_mask_input_as_output_without_sam = False
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    logging.info("Model parameters: %d total", total_params)

    test_dataset = PairedImageMaskDataset(
        image_dir=test_images,
        mask_dir=test_masks,
        image_size=model.image_size,
        num_classes=num_classes,
        ignore_index=args.ignore_index,
        norm_mean=norm_mean,
        norm_std=norm_std,
        apply_norm=apply_norm,
        aspect_pad=args.aspect_pad,
    )
    logging.info("Test dataset: %d samples", len(test_dataset))

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    sam2_agg, sam2_records = evaluate(
        model=model,
        dataloader=test_loader,
        device=device,
        num_classes=num_classes,
        ignore_index=args.ignore_index,
    )

    # Print SAM2 results
    print("\n" + "=" * 60)
    print(f"  SAM2 Results: {args.dataset}")
    print("=" * 60)
    print(f"  Mean IoU (excl. bg):     {sam2_agg['mean_iou_excl_bg_mean']:.4f} +/- {sam2_agg['mean_iou_excl_bg_std']:.4f}")
    print(f"  Mean Dice (excl. bg):    {sam2_agg['mean_dice_excl_bg_mean']:.4f} +/- {sam2_agg['mean_dice_excl_bg_std']:.4f}")
    print("-" * 60)
    print("  Per-class (mean over images):")
    for c in range(num_classes):
        label = "bg" if c == 0 else f"c{c}"
        iou_m = sam2_agg.get(f"class_{c}_iou_mean", 0)
        dice_m = sam2_agg.get(f"class_{c}_dice_mean", 0)
        print(f"    Class {c} ({label}): IoU={iou_m:.4f}  Dice={dice_m:.4f}")
    print("=" * 60)

    # Save SAM2 per-image CSV
    output_prefix = SCRIPT_DIR / f"results_{args.dataset}"
    save_per_image_csv(sam2_records, output_prefix / "SAM2_per_image.csv", num_classes)

    # ---- Evaluate comparison models ----
    all_agg = {"SAM2": sam2_agg}
    all_per_image = {"SAM2": sam2_records}
    wilcoxon_results = {}

    for compare_path, model_name in [(args.compare_a, args.name_a), (args.compare_b, args.name_b)]:
        if compare_path is None:
            continue
        compare_path = Path(compare_path)
        # Auto-detect: CSV file vs prediction mask directory
        if compare_path.is_file() and compare_path.suffix.lower() == ".csv":
            logging.info("Loading %s per-image metrics from CSV: %s", model_name, compare_path)
            other_agg, other_records = load_per_image_csv(compare_path, model_name)
        elif compare_path.is_dir():
            logging.info("Evaluating %s from prediction masks: %s", model_name, compare_path)
            other_agg, other_records = evaluate_prediction_masks(
                pred_mask_dir=compare_path,
                gt_mask_dir=test_masks,
                num_classes=num_classes,
                ignore_index=args.ignore_index,
                model_name=model_name,
            )
        else:
            logging.error("--compare path '%s' is neither a .csv file nor a directory; skipping.", compare_path)
            continue
        all_agg[model_name] = other_agg
        all_per_image[model_name] = other_records
        save_per_image_csv(other_records, output_prefix / f"{model_name}_per_image.csv", num_classes)

        # Wilcoxon test
        w_results = run_wilcoxon_tests(sam2_records, other_records, model_name, num_classes)
        comparison_key = f"SAM2_vs_{model_name}"
        wilcoxon_results[comparison_key] = w_results
        print_wilcoxon_results(w_results, "SAM2", model_name)

    # Save average metrics CSV (all models)
    save_average_csv(all_agg, output_prefix / "average_metrics.csv")

    # Save Wilcoxon results CSV
    if wilcoxon_results:
        save_wilcoxon_csv(wilcoxon_results, output_prefix / "wilcoxon_results.csv")

    logging.info("All results saved to %s/", output_prefix)


if __name__ == "__main__":
    main()
