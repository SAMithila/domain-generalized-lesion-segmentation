"""
Evaluation Script for Medical Image Segmentation
Portfolio version - cleaned from university code
"""

from src.models.unet.unet_model import UNet
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

# Import after adding to path


def compute_metrics(preds, targets, threshold=0.5):
    """Compute IoU and Dice metrics"""
    preds = (preds > threshold).astype(np.uint8)
    targets = (targets > 0).astype(np.uint8)
    intersection = (preds & targets).sum(axis=(1, 2))
    union = (preds | targets).sum(axis=(1, 2))
    iou = (intersection + 1e-10) / (union + 1e-10)
    dice = (2 * intersection + 1e-10) / \
        (preds.sum(axis=(1, 2)) + targets.sum(axis=(1, 2)) + 1e-10)
    return iou.mean(), dice.mean()


def save_visualization(image, mask, pred, idx, output_dir):
    """Save visualization of input, ground truth, and prediction"""
    image = image.transpose(1, 2, 0)  # [C, H, W] -> [H, W, C]
    image = (image * 0.5 + 0.5) * 255  # Denormalize from [-1,1] to [0,255]

    # Ensure mask and pred are 2D
    mask = mask.squeeze() * 255  # Remove channel dim if present
    pred = pred.squeeze()  # Remove channel dim if present
    pred = (pred > 0.5).astype(np.uint8) * 255  # Binarize

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(image.astype(np.uint8))
    ax[0].set_title('Input Image')
    ax[1].imshow(mask, cmap='gray')
    ax[1].set_title('Ground Truth')
    ax[2].imshow(pred, cmap='gray')
    ax[2].set_title('Prediction')

    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(f"{output_dir}/segmentation_{idx:04d}.png")
    plt.close()


def demo_evaluation():
    """Demo evaluation with sample data"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model = UNet(n_channels=3, n_classes=1).to(device)
    print("Model loaded successfully!")

    # Create sample data for demo
    with torch.no_grad():
        for i in range(3):  # Generate 3 sample visualizations
            # Create random sample data
            image = torch.randn(1, 3, 256, 256).to(device)
            mask = torch.randn(1, 1, 256, 256).to(device)

            # Forward pass
            output = model(image)
            output = torch.sigmoid(output[0])  # Apply sigmoid

            # Convert to numpy for visualization
            image_np = image[0].cpu().numpy()
            mask_np = mask[0].cpu().numpy()
            output_np = output.cpu().numpy().squeeze(0)  # [1, H, W] -> [H, W]

            # Ensure output is 2D for visualization
            output_np = output_np.squeeze()  # [256, 256]

            # Save visualization
            save_visualization(image_np, mask_np, output_np,
                               i, 'examples/output_segmentations')

    print("Demo evaluation complete!")
    print("Check examples/output_segmentations/ for sample outputs")


if __name__ == '__main__':
    demo_evaluation()
