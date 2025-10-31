
"""
Medical Image Data Loader
Portfolio version with demo data generation
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import os


class DemoMedicalDataset(Dataset):
    """Demo dataset for portfolio showcasing"""

    def __init__(self, num_samples=100, image_size=256):
        self.num_samples = num_samples
        self.image_size = image_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate synthetic medical image data
        image = np.random.rand(
            self.image_size, self.image_size, 3).astype(np.float32)

        # Create synthetic lesion mask (circle)
        center_x, center_y = np.random.randint(50, 200, 2)
        radius = np.random.randint(20, 50)
        y, x = np.ogrid[:self.image_size, :self.image_size]
        mask = ((x - center_x)**2 + (y - center_y)
                ** 2 <= radius**2).astype(np.float32)
        mask = mask[..., np.newaxis]  # Add channel dimension

        # Normalize and convert to tensors
        image = (image - 0.5) / 0.5  # Normalize to [-1, 1]
        image = torch.from_numpy(image).permute(2, 0, 1)  # HWC to CHW
        mask = torch.from_numpy(mask).permute(2, 0, 1)

        return image, mask


def get_demo_loaders(batch_size=4):
    """Get demo data loaders for portfolio"""
    dataset = DemoMedicalDataset(num_samples=50)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader, loader  # Same for train and val in demo


# Demo loaders for portfolio showcase
demo_train_loader, demo_val_loader = get_demo_loaders(batch_size=4)

if __name__ == '__main__':
    # Test the data loader
    train_loader, val_loader = get_demo_loaders()
    for images, masks in train_loader:
        print(f"Batch - Images: {images.shape}, Masks: {masks.shape}")
        break
    print("Data loader working correctly!")
