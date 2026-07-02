"""
Prompt generation for interactive training of Semantic SAM2.

Generates point prompts and rough mask prompts online from GT masks and the
model's own detached predictions, simulating realistic user corrections.
"""

import random
from collections import defaultdict
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch


def sample_points_from_mask(binary_mask: np.ndarray, n: int) -> np.ndarray:
    """Sample up to *n* (x, y) points from nonzero pixels of a 2D binary mask.

    Returns:
        (K, 2) int64 array of (x, y) coordinates where K <= n.
        Empty (0, 2) array when the mask has no nonzero pixels.
    """
    ys, xs = np.nonzero(binary_mask)
    if len(ys) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if len(ys) <= n:
        return np.stack([xs, ys], axis=1).astype(np.int64)
    indices = np.random.choice(len(ys), size=n, replace=False)
    return np.stack([xs[indices], ys[indices]], axis=1).astype(np.int64)


def top_k_component_centers(
    binary_mask: np.ndarray, k: int, min_area: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """Return up to *k* interior points from the largest connected components.

    For each of the top-k components (by area), the interior point is the
    distance-transform peak — the pixel furthest from the component boundary,
    guaranteeing it sits inside the component.

    Args:
        binary_mask: (H, W) uint8 or bool, nonzero = foreground.
        k:           maximum number of components to return.
        min_area:    components smaller than this are discarded.

    Returns:
        coords: (K, 2) int64 array of (x, y) coordinates, K <= k.
        areas:  (K,)   int64 array of component areas, same order.
    """
    bin_u8 = (binary_mask > 0).astype(np.uint8)
    if bin_u8.sum() < min_area:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
    if num_labels <= 1:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    # Skip background (label 0), rank remaining by area descending.
    comp_ids = np.arange(1, num_labels)
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(-areas)
    comp_ids = comp_ids[order]
    areas = areas[order]

    keep = areas >= min_area
    comp_ids = comp_ids[keep][:k]
    areas = areas[keep][:k]
    if len(comp_ids) == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    coords = np.zeros((len(comp_ids), 2), dtype=np.int64)
    for i, cid in enumerate(comp_ids):
        comp = (labels == cid).astype(np.uint8)
        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 3)
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        coords[i] = (x, y)
    return coords, areas.astype(np.int64)


class PromptGenerator:
    """Generate correction prompts from GT masks and model predictions."""

    def __init__(
        self,
        num_classes: int,
        max_positive_per_class: int = 3,
        max_negative_per_class: int = 1,
        jitter_pixels: int = 3,
        min_region_area: int = 10,
        # Rough mask parameters
        brush_widths: Optional[Dict[str, Tuple[int, int]]] = None,
        overshoot_fraction: float = 0.25,
        gap_probability: float = 0.3,
        gap_rate: float = 0.08,
        max_components: int = 3,
    ):
        self.num_classes = num_classes
        self.max_positive_per_class = max_positive_per_class
        self.max_negative_per_class = max_negative_per_class
        self.jitter_pixels = jitter_pixels
        self.min_region_area = min_region_area

        self.brush_widths = brush_widths or {
            "light": (3, 8),
            "medium": (8, 20),
            "heavy": (20, 40),
        }
        self.overshoot_fraction = overshoot_fraction
        self.gap_probability = gap_probability
        self.gap_rate = gap_rate
        self.max_components = max_components

    # ------------------------------------------------------------------
    # Point prompt generation
    # ------------------------------------------------------------------

    def generate_point_prompts(
        self,
        gt_masks: torch.Tensor,
        pred_masks: torch.Tensor,
        ignore_index: Optional[int] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate correction point prompts per class per image.

        Args:
            gt_masks:   (B, H, W) int64 class-index ground truth.
            pred_masks:  (B, H, W) int64 class-index predictions (detached).
            ignore_index: pixels with this value are excluded.

        Returns:
            point_coords:    (B, N, 2) float32 in (x, y) pixel coordinates.
            point_labels:    (B, N) int32 — 1 positive, 0 negative, -1 padding.
            point_class_ids: (B, N) int32 — class index this point applies
                             to (the FN/FP class it was sampled from);
                             -1 for padding entries.
        """
        B, H, W = gt_masks.shape
        device = gt_masks.device

        gt_np = gt_masks.cpu().numpy()
        pred_np = pred_masks.cpu().numpy()

        batch_coords = []
        batch_labels = []
        batch_classes = []

        for b in range(B):
            valid = np.ones((H, W), dtype=bool)
            if ignore_index is not None:
                valid = gt_np[b] != ignore_index

            all_coords = []
            all_labels = []
            all_classes = []

            for c in range(self.num_classes):
                gt_c = (gt_np[b] == c) & valid
                pred_c = (pred_np[b] == c) & valid

                fn = gt_c & ~pred_c  # false negative — missed pixels
                tp = gt_c & pred_c   # true positive — reinforcement
                fp = ~gt_c & pred_c  # false positive — wrong prediction

                # --- positive points ---
                if deterministic:
                    # Top-K largest FN components, point at distance-transform peak.
                    pos_pts, _ = top_k_component_centers(
                        fn, k=self.max_positive_per_class, min_area=self.min_region_area
                    )
                    if len(pos_pts) == 0:
                        # Fall back to TP interior so the class still gets a positive cue.
                        pos_pts, _ = top_k_component_centers(
                            tp, k=self.max_positive_per_class, min_area=self.min_region_area
                        )
                else:
                    num_pos = random.randint(1, self.max_positive_per_class)
                    if fn.sum() >= self.min_region_area:
                        pos_pts = sample_points_from_mask(fn.astype(np.uint8), num_pos)
                    elif tp.sum() >= self.min_region_area:
                        pos_pts = sample_points_from_mask(tp.astype(np.uint8), num_pos)
                    else:
                        pos_pts = np.zeros((0, 2), dtype=np.int64)

                # --- negative points ---
                if deterministic:
                    neg_pts, _ = top_k_component_centers(
                        fp, k=self.max_negative_per_class, min_area=self.min_region_area
                    )
                else:
                    if fp.sum() >= self.min_region_area:
                        neg_pts = sample_points_from_mask(
                            fp.astype(np.uint8), self.max_negative_per_class
                        )
                    else:
                        neg_pts = np.zeros((0, 2), dtype=np.int64)

                # Add jitter (skipped in deterministic mode) and collect.
                if len(pos_pts) > 0:
                    if not deterministic and self.jitter_pixels > 0:
                        jitter = np.random.randint(
                            -self.jitter_pixels, self.jitter_pixels + 1, size=pos_pts.shape
                        )
                        pos_pts = np.clip(pos_pts + jitter, 0, [W - 1, H - 1])
                    all_coords.append(pos_pts)
                    all_labels.append(np.ones(len(pos_pts), dtype=np.int32))
                    all_classes.append(np.full(len(pos_pts), c, dtype=np.int32))

                if len(neg_pts) > 0:
                    if not deterministic and self.jitter_pixels > 0:
                        jitter = np.random.randint(
                            -self.jitter_pixels, self.jitter_pixels + 1, size=neg_pts.shape
                        )
                        neg_pts = np.clip(neg_pts + jitter, 0, [W - 1, H - 1])
                    all_coords.append(neg_pts)
                    all_labels.append(np.zeros(len(neg_pts), dtype=np.int32))
                    all_classes.append(np.full(len(neg_pts), c, dtype=np.int32))

            if all_coords:
                all_coords = np.concatenate(all_coords, axis=0)
                all_labels = np.concatenate(all_labels, axis=0)
                all_classes = np.concatenate(all_classes, axis=0)
            else:
                all_coords = np.zeros((0, 2), dtype=np.int64)
                all_labels = np.zeros((0,), dtype=np.int32)
                all_classes = np.zeros((0,), dtype=np.int32)

            batch_coords.append(all_coords)
            batch_labels.append(all_labels)
            batch_classes.append(all_classes)

        # Pad to uniform length across the batch
        max_pts = max(len(c) for c in batch_coords)
        if max_pts == 0:
            max_pts = 1  # ensure at least one (padding) point

        coords_tensor = torch.zeros(B, max_pts, 2, dtype=torch.float32, device=device)
        labels_tensor = -torch.ones(B, max_pts, dtype=torch.int32, device=device)
        classes_tensor = -torch.ones(B, max_pts, dtype=torch.int32, device=device)

        for b in range(B):
            n = len(batch_coords[b])
            if n > 0:
                coords_tensor[b, :n] = torch.from_numpy(
                    batch_coords[b].astype(np.float32)
                ).to(device)
                labels_tensor[b, :n] = torch.from_numpy(batch_labels[b]).to(device)
                classes_tensor[b, :n] = torch.from_numpy(batch_classes[b]).to(device)

        return coords_tensor, labels_tensor, classes_tensor

    # ------------------------------------------------------------------
    # Rough mask prompt generation
    # ------------------------------------------------------------------

    def generate_rough_mask_prompts(
        self,
        gt_masks: torch.Tensor,
        pred_masks: torch.Tensor,
        roughness: str = "medium",
        ignore_index: Optional[int] = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Generate rough brush-stroke mask prompts over false-negative regions.

        Simulates a user who sees the model's mistakes and roughly brushes
        over the error regions to correct them.

        Args:
            gt_masks:   (B, H, W) int64 class-index ground truth.
            pred_masks:  (B, H, W) int64 class-index predictions (detached).
            roughness:   one of 'light', 'medium', 'heavy'.
            ignore_index: pixels with this value are excluded.

        Returns:
            rough_masks: (B, num_classes, H, W) float32 in [0, 1].
        """
        B, H, W = gt_masks.shape
        device = gt_masks.device

        gt_np = gt_masks.cpu().numpy()
        pred_np = pred_masks.cpu().numpy()

        brush_min, brush_max = self.brush_widths[roughness]
        result = np.zeros((B, self.num_classes, H, W), dtype=np.float32)

        for b in range(B):
            valid = np.ones((H, W), dtype=bool)
            if ignore_index is not None:
                valid = gt_np[b] != ignore_index

            for c in range(self.num_classes):
                gt_c = ((gt_np[b] == c) & valid).astype(np.uint8)
                pred_c = ((pred_np[b] == c) & valid).astype(np.uint8)

                fn = gt_c & (~pred_c.astype(bool)).astype(np.uint8)
                if fn.sum() < self.min_region_area:
                    continue

                # Connected components in the FN region (with stats for area)
                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                    fn, connectivity=8
                )
                if num_labels <= 1:
                    continue

                component_ids = np.arange(1, num_labels)
                areas = stats[1:, cv2.CC_STAT_AREA]

                if deterministic:
                    # Top-K largest components, no random selection.
                    order = np.argsort(-areas)
                    keep = areas[order] >= self.min_region_area
                    selected = component_ids[order][keep][: self.max_components].tolist()
                else:
                    # Original stochastic behaviour for training-time augmentation.
                    num_to_select = min(
                        random.randint(1, self.max_components), len(component_ids)
                    )
                    selected = random.sample(component_ids.tolist(), num_to_select)

                if not selected:
                    continue

                brush_mask = np.zeros((H, W), dtype=np.uint8)
                brush_mid = (brush_min + brush_max) // 2

                for comp_id in selected:
                    comp = (labels == comp_id).astype(np.uint8)

                    if deterministic:
                        # Brush size proportional to component diameter, capped
                        # to the configured range. Yields a clean, repeatable
                        # dilation that scales with the error region.
                        comp_area = int(comp.sum())
                        diam = int(np.sqrt(comp_area))
                        brush_width = int(np.clip(diam // 4, brush_min, brush_max))
                        ksize = brush_width | 1
                        kernel = cv2.getStructuringElement(
                            cv2.MORPH_ELLIPSE, (ksize, ksize)
                        )
                        dilated = cv2.dilate(comp, kernel, iterations=1)
                    else:
                        brush_width = random.randint(brush_min, brush_max)
                        ksize = brush_width | 1
                        kernel = cv2.getStructuringElement(
                            cv2.MORPH_ELLIPSE, (ksize, ksize)
                        )
                        # Make irregular: zero out ~15 % of kernel pixels
                        mask_out = np.random.random(kernel.shape) < 0.15
                        kernel[mask_out] = 0
                        dilated = cv2.dilate(comp, kernel, iterations=1)

                        # Overshoot
                        overshoot = max(1, int(brush_width * self.overshoot_fraction))
                        ok = overshoot | 1
                        overshoot_kernel = cv2.getStructuringElement(
                            cv2.MORPH_ELLIPSE, (ok, ok)
                        )
                        dilated = cv2.dilate(dilated, overshoot_kernel, iterations=1)

                    brush_mask = np.maximum(brush_mask, dilated)

                if not deterministic:
                    # Random gaps
                    if random.random() < self.gap_probability:
                        gap_mask = np.random.random((H, W)) < self.gap_rate
                        brush_mask[gap_mask] = 0

                    # Spatial jitter (simple translation)
                    jitter_range = max(1, brush_min // 3)
                    dx = random.randint(-jitter_range, jitter_range)
                    dy = random.randint(-jitter_range, jitter_range)
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    brush_mask = cv2.warpAffine(brush_mask, M, (W, H))

                result[b, c] = brush_mask.astype(np.float32)

        return torch.tensor(result, dtype=torch.float32, device=device)


# ------------------------------------------------------------------
# Curriculum helpers
# ------------------------------------------------------------------


def get_prompt_config(
    epoch: int, total_epochs: int, config: Optional[dict] = None
) -> Dict[str, float]:
    """Return prompt-mode probability weights for the current epoch."""
    if config is None:
        config = {}

    unprompted_warmup = config.get("unprompted_warmup", 0.2)
    final_weights = config.get(
        "prompt_weights",
        {"none": 0.35, "points": 0.2, "rough_mask": 0.3, "both": 0.15},
    )

    progress = epoch / max(total_epochs, 1)

    if progress < unprompted_warmup:
        return {"none": 1.0, "points": 0.0, "rough_mask": 0.0, "both": 0.0}
    elif progress < 0.4:
        return {"none": 0.6, "points": 0.15, "rough_mask": 0.2, "both": 0.05}
    elif progress < 0.7:
        return {"none": 0.4, "points": 0.2, "rough_mask": 0.3, "both": 0.1}
    else:
        return dict(final_weights)


def get_roughness(epoch: int, total_epochs: int) -> str:
    """Return roughness level based on training progress (curriculum)."""
    progress = epoch / max(total_epochs, 1)
    if progress < 0.3:
        return random.choice(["heavy", "medium"])
    elif progress < 0.7:
        return random.choice(["medium", "light"])
    else:
        return random.choice(["light", "light", "medium"])
