import os
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import random

train_transform = A.Compose([
    A.Resize(256, 256, interpolation=cv2.INTER_AREA),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=30, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2, p=0.3),
    A.RandomCrop(height=224, width=224, p=0.4),
    A.PadIfNeeded(min_height=256, min_width=256, p=1.0),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])

test_transform = A.Compose([
    A.Resize(256, 256, interpolation=cv2.INTER_AREA),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])

class SegmentationDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None, is_ph2=False):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.is_ph2 = is_ph2
        self.images = []
        for f in sorted(os.listdir(img_dir)):
            if (f.endswith('.jpg') and not self.is_ph2) or (f.endswith('.bmp') and self.is_ph2):
                mask_name = f.replace('.bmp', '_lesion.bmp') if self.is_ph2 else f"gt_{f.replace('.jpg', '.png')}"
                if os.path.exists(os.path.join(self.mask_dir, mask_name)):
                    self.images.append(f)
        print(f"Found {len(self.images)} valid image-mask pairs in {self.img_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        mask_name = img_name.replace('.bmp', '_lesion.bmp') if self.is_ph2 else f"gt_{img_name.replace('.jpg', '.png')}"
        image = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, img_name)), cv2.COLOR_BGR2RGB)
        mask = (cv2.imread(os.path.join(self.mask_dir, mask_name), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask'].unsqueeze(0).float()
        return image, mask

def get_loaders(data_dir):
    is_ph2 = 'ph2' in data_dir.lower()
    train_dataset = SegmentationDataset(
        os.path.join(data_dir, 'sub_train/images'),
        os.path.join(data_dir, 'sub_train/masks'),
        transform=train_transform, is_ph2=is_ph2
    )
    val_dataset = SegmentationDataset(
        os.path.join(data_dir, 'sub_val/images'),
        os.path.join(data_dir, 'sub_val/masks'),
        transform=test_transform, is_ph2=is_ph2
    )
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    return train_loader, val_loader

# HAM10000 loaders
ham10000_test_dataset = SegmentationDataset(
    '/home/samia/MedSAM/data/ham10000/sub_test/images',
    '/home/samia/MedSAM/data/ham10000/sub_test/masks',
    transform=test_transform, is_ph2=False
)
ham10000_test_loader = DataLoader(ham10000_test_dataset, batch_size=1, shuffle=False)
