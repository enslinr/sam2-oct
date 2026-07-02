
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from unittest.mock import MagicMock
import sys

# Mock dependencies
sys.modules["hydra"] = MagicMock()
sys.modules["hydra.utils"] = MagicMock()
sys.modules["hydra.core"] = MagicMock()
sys.modules["hydra.core.global_hydra"] = MagicMock()
sys.modules["omegaconf"] = MagicMock()
sys.modules["sam2.modeling.sam.mask_decoder"] = MagicMock()
sys.modules["sam2.modeling.sam.prompt_encoder"] = MagicMock()
sys.modules["sam2.modeling.sam2_base"] = MagicMock()
sys.modules["sam2.modeling.sam2_utils"] = MagicMock()
sys.modules["sam2.modeling.sam2_utils"] = MagicMock()
sys.modules["semantic_sam2.training_utils"] = MagicMock()
sys.modules["matplotlib"] = MagicMock()
sys.modules["matplotlib.pyplot"] = MagicMock()
sys.modules["cv2"] = MagicMock()
sys.modules["cv2"] = MagicMock()
sys.modules["albumentations"] = MagicMock()
sys.modules["setup_imports"] = MagicMock()

# Import evaluate from train_semantic_sam2
# We need to mock things that train_semantic_sam2 imports
with torch.no_grad():
    from training_runs.Combined.test_run.train_semantic_sam2 import evaluate, SegmentationMetrics

# Mock SegmentationMetrics to verify calls
# Since we imported the class, we can patch it or just use the real one if it works.
# The real one is simple enough.

def test_separate_statistics():
    print("Testing separate validation statistics...")
    
    # Setup
    device = torch.device("cpu")
    num_classes = 11
    ignore_index = 255
    decoder_class_counts = {"Disease": 11, "Healthy": 9}
    
    # Mock model
    model = MagicMock()
    model.eval.return_value = None
    model.train.return_value = None
    
    # Mock forward_semantic_logits
    # It should return logits of shape [B, C, H, W]
    # We need to patch forward_semantic_logits in the module
    
    # Mock criterion
    criterion = MagicMock()
    criterion.return_value = torch.tensor(0.5)
    
    # Mock DataLoader
    # Batch 1: Disease
    batch1 = {
        "image": torch.randn(2, 3, 64, 64),
        "mask": torch.zeros(2, 64, 64, dtype=torch.long),
        "dataset_name": ["Disease", "Disease"]
    }
    # Batch 2: Healthy
    batch2 = {
        "image": torch.randn(2, 3, 64, 64),
        "mask": torch.zeros(2, 64, 64, dtype=torch.long),
        "dataset_name": ["Healthy", "Healthy"]
    }
    # Batch 3: Mixed (if supported)
    batch3 = {
        "image": torch.randn(2, 3, 64, 64),
        "mask": torch.zeros(2, 64, 64, dtype=torch.long),
        "dataset_name": ["Disease", "Healthy"]
    }
    
    dataloader = [batch1, batch2, batch3]
    
    # Patch forward_semantic_logits
    from training_runs.Combined.test_run import train_semantic_sam2
    
    def mock_forward(model, images, dataset_ids):
        batch_size = images.size(0)
        # Return random logits
        # Note: In real model, channels depend on dataset. 
        # But forward_semantic_logits usually returns padded logits if we implemented it that way?
        # Wait, forward_semantic_logits calls model._forward_sam_heads.
        # And we implemented padding in _forward_sam_heads.
        # So it returns [B, max_classes, H, W].
        max_classes = 11
        return torch.randn(batch_size, max_classes, 64, 64)
        
    train_semantic_sam2.forward_semantic_logits = mock_forward
    train_semantic_sam2.iter_with_progress = lambda x, y: x # Mock progress bar
    
    # Run evaluate
    metrics = evaluate(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        num_classes=num_classes,
        ignore_index=ignore_index,
        decoder_class_counts=decoder_class_counts,
    )
    
    print("Metrics keys:", metrics.keys())
    
    # Verify keys exist
    assert "Disease/iou_score" in metrics
    assert "Healthy/iou_score" in metrics
    assert "total_loss" in metrics
    
    print("Verification successful: Metrics are separated by dataset.")

if __name__ == "__main__":
    test_separate_statistics()
