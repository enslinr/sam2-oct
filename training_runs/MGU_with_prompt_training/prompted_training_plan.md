# Prompted Training Loop Implementation Plan

## Overview

Extend the existing SAM2-based OCT segmentation training to support **interactive prompting** via point prompts and rough mask prompts. The model currently trains in automatic mode (no prompts) using per-class learnable mask tokens. This plan adds the ability to condition predictions on user-provided prompts, using an online (Approach B) prompt generation strategy where the model's own detached predictions are used to simulate realistic correction prompts during training.

**Scope**: Validate on the MGU dataset only (currently ~75% IoU, significant room for improvement). Extend to combined multi-dataset training only after the approach is validated.

---

## Architecture Context

- The model uses **per-class learnable mask tokens** (replacing SAM's original 4 mask tokens) with one token per class in the 13-class superset.
- The **prompt encoder** is already called in the forward pass with `None` inputs, returning `no_mask_embed` as the dense embedding and empty sparse embeddings.
- The **image encoder is unfrozen** and trained end-to-end.
- The mask decoder receives: image embeddings + positional encoding, sparse prompt embeddings, dense prompt embeddings, and the per-class mask tokens.

---

## Phase 1: Point Prompt Generation Module

### Task 1.1: Create `PromptGenerator` class

Create a new file (e.g., `prompt_generator.py`) with a class that generates point prompts online from GT masks and the model's own detached predictions.

**Inputs:**
- `gt_masks`: `(B, num_classes, H, W)` — ground truth one-hot masks in original or transformed image space
- `pred_masks`: `(B, num_classes, H, W)` — model's current predictions (detached, binarised at 0.5 threshold)
- `num_pos_points`: int (default 3) — max positive points per class
- `num_neg_points`: int (default 1) — max negative points per class

**Logic per class per image:**

1. Compute **false negative region**: `fn = gt & ~pred` (model missed these pixels — most valuable correction signal)
2. Compute **true positive region**: `tp = gt & pred` (reinforcement)
3. Compute **false positive region**: `fp = ~gt & pred` (negative correction)
4. Sample positive points:
   - Prefer sampling from `fn` region if it has sufficient area (>10 pixels)
   - Fall back to `tp` region if `fn` is empty
   - If both empty (class not present), skip this class
5. Sample negative points from `fp` region if it has sufficient area
6. Add **random jitter** of ±3 pixels to sampled points to prevent overfitting to exact coordinates

**Output format** — must match SAM2's prompt encoder expected input:
- `point_coords`: `(B, N, 2)` — pixel coordinates (x, y)
- `point_labels`: `(B, N)` — 1 for positive, 0 for negative, -1 for padding

**Important details:**
- Points must be in the **transformed image coordinate space** (i.e., after resize/pad to 1024×1024), not original image space
- When a class has no valid region to sample from, pad with coordinates (0, 0) and label -1
- Randomly subsample: don't always give all possible correction points — sample between 1 and `num_pos_points` per class to vary prompt density

### Task 1.2: Point sampling utility

Implement a `sample_points_from_mask(binary_mask, n)` helper:
- Find all nonzero pixel coordinates in the mask
- If fewer than `n` pixels, return all of them
- Otherwise, randomly sample `n` without replacement
- Return as (x, y) coordinate pairs

---

## Phase 2: Rough Mask Prompt Generation Module

### Task 2.1: Create rough mask simulation functions

Add to `prompt_generator.py` (or a separate `rough_mask_generator.py`).

**Strategy: Error-region correction brush** — simulate a user who sees the model's mistakes and roughly brushes over the error regions to correct them.

**Function `generate_rough_mask_prompts`:**

**Inputs:**
- `gt_masks`: `(B, num_classes, H, W)` — ground truth
- `pred_masks`: `(B, num_classes, H, W)` — model's detached predictions
- `roughness`: `str` — one of `'light'`, `'medium'`, `'heavy'` controlling brush size

**Logic per class per image:**

1. Compute false negative region: `fn = gt & ~pred`
2. If `fn` is empty for this class, return zeros (no correction needed)
3. Find connected components within the `fn` region using `cv2.connectedComponents`
4. Randomly select a subset of connected components (1 to 3) to simulate partial correction (user doesn't fix everything)
5. For each selected component:
   - Dilate with an **irregular brush kernel** to simulate imprecise brushing:
     - `'light'`: brush width 3–8 pixels
     - `'medium'`: brush width 8–20 pixels
     - `'heavy'`: brush width 20–40 pixels
   - The kernel should be non-circular: create an elliptical structuring element, then randomly zero out ~15% of its pixels
6. Apply **overshoot**: dilate the brushed region by an additional `brush_width // 4` pixels (user goes over the lines)
7. Optionally add **random gaps**: zero out ~8% of pixels in the brushed mask (user didn't cover every pixel)
8. Apply small **spatial jitter**: shift the mask by a random offset of ±`brush_width // 3` pixels (elastic deformation or simple translation)

**Output:**
- `rough_masks`: `(B, num_classes, H, W)` — float32, values in [0, 1]

**Dependencies:** OpenCV (`cv2`) for morphological operations. Check that this is available in the training environment; if not, implement with `torch` and `scipy.ndimage` instead.

### Task 2.2: Roughness curriculum function

**Function `get_roughness(epoch, total_epochs)`:**

```
progress = epoch / total_epochs
if progress < 0.3:  return random.choice(['heavy', 'medium'])
if progress < 0.7:  return random.choice(['medium', 'light'])
else:               return random.choice(['light', 'light', 'medium'])
```

Starts with generous brush strokes (easy for the model to use), gradually decreases to sparse/rough strokes.

---

## Phase 3: Multi-Channel Mask Encoder

### Task 3.1: Build `MultiChannelMaskEncoder`

The existing SAM2 prompt encoder's mask path (`_embed_masks`) uses a small CNN that takes a **single-channel** 256×256 mask input. We need a new encoder that takes **num_classes channels** simultaneously (one per class brush mask).

**Architecture:**

Create a new `nn.Module` called `MultiChannelMaskEncoder`:

```
Input: (B, num_classes, 256, 256)  — rough brush masks, one channel per class

Conv2d(num_classes, 16, kernel_size=3, stride=2, padding=1)  → (B, 16, 128, 128)
LayerNorm2d(16) + GELU
Conv2d(16, 32, kernel_size=3, stride=2, padding=1)           → (B, 32, 64, 64)
LayerNorm2d(32) + GELU
Conv2d(32, embed_dim, kernel_size=1)                         → (B, 256, 64, 64)

Output: (B, embed_dim, 64, 64)  — dense embedding, same shape as image embeddings
```

**Key details:**
- `embed_dim` should match `prompt_encoder.embed_dim` (256 for SAM2)
- Output spatial dimensions must match `image_embedding_size` (64×64 for SAM2)
- The rough masks need to be **resized to 256×256** before being fed to this encoder, regardless of the actual image dimensions
- **Initialise weights** with small values (e.g., Kaiming init with `a=0` or similar) so that early in training the mask encoder output is near-zero and doesn't disrupt the already-working automatic segmentation
- This module should be a **new trainable component** — add it to the model and the optimiser's parameter groups

### Task 3.2: Integrate with the prompt encoder / forward pass

Find where the prompt encoder is currently called with `None` mask input. Modify the forward pass logic:

```python
if rough_mask_prompts is not None:
    # Resize rough masks to 256x256
    rough_masks_resized = F.interpolate(rough_mask_prompts, size=(256, 256), mode='bilinear', align_corners=False)
    # Pass through multi-channel encoder
    dense_embeddings = self.multi_channel_mask_encoder(rough_masks_resized)
    # This REPLACES the no_mask_embed default
else:
    # Existing behaviour: prompt encoder returns no_mask_embed
    sparse_embeddings, dense_embeddings = self.prompt_encoder(points=None, boxes=None, masks=None)
```

**Critical**: The dense embeddings from the multi-channel mask encoder are **added to the image embeddings** in the mask decoder (same as SAM2's existing behaviour: `src = image_embeddings + dense_prompt_embeddings`). Verify this is how the current code works and ensure the new encoder's output follows the same path.

### Task 3.3: Handle combined point + mask prompts

When both point prompts and rough mask prompts are provided:
- Point prompts → sparse embeddings via the existing prompt encoder's `_embed_points` method
- Rough masks → dense embeddings via the new `MultiChannelMaskEncoder`
- Both are fed to the mask decoder as usual

When only points are provided:
- Point prompts → sparse embeddings
- Dense embeddings → `no_mask_embed` (existing default)

When only rough masks are provided:
- Sparse embeddings → empty tensor `(B, 0, embed_dim)` (no sparse prompts)
- Rough masks → dense embeddings via the new encoder

---

## Phase 4: Modified Training Loop

### Task 4.1: Prompt probability curriculum

**Function `get_prompt_config(epoch, total_epochs)`:**

Returns the probability distribution over prompt modes for the current epoch.

```
progress = epoch / total_epochs

if progress < 0.2:
    # Pure automatic — let model stabilise first
    weights = {'none': 1.0, 'points': 0.0, 'rough_mask': 0.0, 'both': 0.0}
elif progress < 0.4:
    # Introduce prompts gradually
    weights = {'none': 0.6, 'points': 0.15, 'rough_mask': 0.2, 'both': 0.05}
elif progress < 0.7:
    # Balanced mix
    weights = {'none': 0.4, 'points': 0.2, 'rough_mask': 0.3, 'both': 0.1}
else:
    # Mature training — prompts common
    weights = {'none': 0.35, 'points': 0.2, 'rough_mask': 0.3, 'both': 0.15}
```

These are starting values — expose them as config/hyperparameters so they can be tuned.

### Task 4.2: Modify the training step

The current training step does approximately:

```
1. Load batch (images, gt_masks)
2. Forward pass through image encoder
3. Call prompt encoder with None → sparse_embeddings, dense_embeddings
4. Call mask decoder → pred_masks
5. Compute loss
6. Backward + optimiser step
```

**Modified training step:**

```
1. Load batch (images, gt_masks)
2. Forward pass through image encoder → image_embeddings

3. [NEW] Teacher prediction (for prompt generation):
   - with torch.no_grad():
       - Call prompt encoder with None → default sparse/dense embeddings
       - Call mask decoder → teacher_pred_logits
       - teacher_pred_masks = (teacher_pred_logits.sigmoid() > 0.5)

4. [NEW] Select prompt mode for this batch:
   - prompt_mode = random.choices(['none', 'points', 'rough_mask', 'both'],
                                   weights=get_prompt_config(epoch, total_epochs))

5. [NEW] Generate prompts based on mode:
   - if 'points' or 'both':
       point_coords, point_labels = prompt_generator.generate_point_prompts(
           gt_masks, teacher_pred_masks)
   - if 'rough_mask' or 'both':
       roughness = get_roughness(epoch, total_epochs)
       rough_masks = prompt_generator.generate_rough_mask_prompts(
           gt_masks, teacher_pred_masks, roughness)

6. [NEW] Build embeddings:
   - if points present:
       sparse_embeddings, _ = prompt_encoder(points=(point_coords, point_labels),
                                              boxes=None, masks=None)
     else:
       sparse_embeddings = empty (B, 0, embed_dim)
   
   - if rough_masks present:
       dense_embeddings = multi_channel_mask_encoder(rough_masks)
     else:
       _, dense_embeddings = prompt_encoder(points=None, boxes=None, masks=None)

7. Call mask decoder with sparse_embeddings, dense_embeddings → pred_logits

8. [NEW] Weighted loss:
   - base_loss = compute_loss(pred_logits, gt_masks)
   - loss_weight = 2.0 if prompt_mode != 'none' else 1.0
   - loss = loss_weight * base_loss

9. Backward + optimiser step
```

### Task 4.3: Double forward pass optimisation

The teacher prediction in step 3 requires a full forward pass through the mask decoder. This doubles compute per prompted batch. **Optimisation options** (implement one):

- **Option A (simplest)**: Accept the overhead. The teacher pass is with `torch.no_grad()` so it's faster than the training pass (no grad computation/storage). For MGU's small dataset this is acceptable.
- **Option B**: Only compute teacher predictions every N batches and cache them for the intervening batches.
- **Option C**: During the unprompted epochs (progress < 0.2), skip the teacher pass entirely since no prompts are generated.

**Recommendation**: Implement Option A + Option C. Skip teacher pass when `prompt_mode == 'none'`.

### Task 4.4: Logging

Log the following to Weights & Biases per epoch:
- `prompt_mode_distribution`: dict of how many batches used each mode
- `prompted_loss`: average loss for prompted batches
- `unprompted_loss`: average loss for unprompted batches
- `prompted_iou`: IoU for prompted batches (to track if prompts actually help)
- `unprompted_iou`: IoU for unprompted batches

---

## Phase 5: Evaluation

### Task 5.1: Evaluation modes

The validation/test loop should support three evaluation modes:

1. **Automatic mode** (no prompts) — this is the existing evaluation, serves as baseline comparison
2. **Simulated interactive mode** — run automatic inference first, then generate correction prompts from the errors, run a second forward pass with prompts. Report both automatic and prompted metrics.
3. **Oracle prompted mode** (optional, for upper-bound analysis) — generate prompts directly from GT masks (sample random positive points from GT foreground, brush strokes from GT regions). This shows the ceiling of how much prompts can help.

**For validation during training**: Use mode 1 (automatic) only — this keeps validation comparable to existing runs and avoids doubling validation time.

**For final evaluation on the test set**: Run both mode 1 and mode 2.

### Task 5.2: Simulated interactive evaluation

```
1. Run automatic inference → pred_masks_auto
2. Compute automatic metrics (IoU, Dice)
3. Generate correction prompts from (gt_masks, pred_masks_auto)
4. Run prompted inference with the correction prompts → pred_masks_prompted
5. Compute prompted metrics (IoU, Dice)
6. Report improvement: prompted_iou - automatic_iou per class
```

---

## Phase 6: Configuration and Hyperparameters

### Task 6.1: New config parameters

Add these to the training config (wherever hyperparameters are currently defined):

```yaml
# Prompted training config
prompted_training:
  enabled: true
  
  # Curriculum schedule (epoch fractions)
  unprompted_warmup: 0.2        # fraction of training with no prompts
  
  # Prompt mode weights (after warmup) — will be interpolated by curriculum
  prompt_weights:
    none: 0.35
    points: 0.2
    rough_mask: 0.3
    both: 0.15
  
  # Point prompt config
  points:
    max_positive_per_class: 3
    max_negative_per_class: 1
    jitter_pixels: 3
    min_region_area: 10         # min pixels in region to sample from
  
  # Rough mask config
  rough_mask:
    brush_widths:
      light: [3, 8]
      medium: [8, 20]
      heavy: [20, 40]
    overshoot_fraction: 0.25    # overshoot = brush_width * this
    gap_probability: 0.3        # probability of adding random gaps
    gap_rate: 0.08              # fraction of pixels to remove as gaps
    max_components: 3           # max FN components to correct per class
  
  # Loss weighting
  prompted_loss_weight: 2.0
  unprompted_loss_weight: 1.0
  
  # Multi-channel mask encoder
  mask_encoder:
    intermediate_channels: [16, 32]
    output_dim: 256             # must match prompt_encoder.embed_dim
    input_resolution: 256       # SAM2's expected mask input size
```

---

## Implementation Order

Execute phases in this order:

1. **Phase 1** (Point prompts) — implement and unit test the `PromptGenerator` with point sampling. Write a quick test that takes dummy GT/pred masks and verifies output shapes and coordinate ranges.
2. **Phase 3** (Multi-channel mask encoder) — implement the `MultiChannelMaskEncoder` module. Test that output shape matches expected dense embedding dimensions.
3. **Phase 2** (Rough mask generation) — implement the brush simulation functions. Visually verify by saving a few generated rough masks as images to confirm they look realistic.
4. **Phase 4** (Training loop) — integrate everything into the training loop. Start with a short debug run (2-3 epochs, small subset) to verify:
   - No shape mismatches
   - Loss decreases
   - Prompted and unprompted batches both work
   - Gradients flow through the new mask encoder
5. **Phase 6** (Config) — wire up all hyperparameters to the config system
6. **Phase 5** (Evaluation) — implement the simulated interactive evaluation mode
7. **Full training run** on MGU dataset

---

## Important Constraints and Gotchas

1. **Coordinate space**: Point prompts must be in the **transformed/padded 1024×1024 space**, not original image space. The rough masks must be in the same space as the GT masks used for loss computation, then resized to 256×256 for the mask encoder.

2. **Detach teacher predictions**: The teacher forward pass for prompt generation must be fully detached (`torch.no_grad()` context). Gradients must NOT flow through the prompt generation path.

3. **Mask encoder initialisation**: Initialise the `MultiChannelMaskEncoder` with small weights so it produces near-zero output initially. This prevents the new module from disrupting the already-trained automatic segmentation when fine-tuning from a checkpoint.

4. **Per-class prompt generation**: Prompts are generated **per class per image**, not globally. Some classes may get prompts while others don't (if the model already predicts them well). This is intentional and realistic.

5. **Existing prompt encoder stays frozen for mask path**: The new `MultiChannelMaskEncoder` replaces the dense embedding path only when rough masks are provided. The existing `prompt_encoder._embed_points` is still used for point prompts. Do not modify the existing prompt encoder's weights or architecture.

6. **Backward compatibility**: When `prompted_training.enabled = false` or when `prompt_mode == 'none'`, the training step must be identical to the current training loop. No performance regression on automatic mode.

7. **Memory**: The teacher forward pass adds memory overhead. If GPU OOM occurs, reduce batch size or implement Option B from Task 4.3 (cache teacher predictions every N steps).

8. **OpenCV dependency**: The rough mask generation uses `cv2` for morphological operations and connected components. Verify this is installed in the training conda environment on the HPC cluster. If not, add `opencv-python-headless` to dependencies.
