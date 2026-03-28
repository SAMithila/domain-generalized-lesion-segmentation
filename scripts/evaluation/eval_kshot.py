import argparse
import torch
import numpy as np
from unet_model import UNet
from data_loader_single import (
    SegmentationDataset, test_transform
)
from torch.utils.data import DataLoader
from sklearn.metrics import jaccard_score

def compute_metrics(preds, labels, threshold=0.5):
    preds_bin = (preds >= threshold).astype(np.uint8)
    labels_bin = labels.astype(np.uint8)
    if np.sum(labels_bin) == 0 or np.sum(preds_bin) == 0:
        return 0.0, 0.0, 0.0
    lesion_iou = jaccard_score(labels_bin.flatten(), preds_bin.flatten(),
                               average='binary', pos_label=1)
    bg_iou = jaccard_score(labels_bin.flatten(), preds_bin.flatten(),
                           average='binary', pos_label=0)
    miou = (lesion_iou + bg_iou) / 2
    intersection = np.sum(preds_bin * labels_bin)
    dice = (2 * intersection) / (np.sum(preds_bin) + np.sum(labels_bin))
    return lesion_iou, miou, dice

parser = argparse.ArgumentParser()
parser.add_argument('--model_path', type=str, required=True)
parser.add_argument('--dataset',    type=str, required=True,
                    choices=['isic', 'ph2'],
                    help='Which test set to evaluate on')
parser.add_argument('--device',     type=str, default='cuda')
args = parser.parse_args()

# Select test data path and is_ph2 flag
if args.dataset == 'isic':
    img_dir  = '/home/samia/MedSAM/data/isic2018/sub_test/images'
    mask_dir = '/home/samia/MedSAM/data/isic2018/sub_test/masks'
    is_ph2   = False
else:
    img_dir  = '/home/samia/MedSAM/data/ph2/sub_test/images'
    mask_dir = '/home/samia/MedSAM/data/ph2/sub_test/masks'
    is_ph2   = True

dataset = SegmentationDataset(img_dir, mask_dir,
                              transform=test_transform, is_ph2=is_ph2)
loader  = DataLoader(dataset, batch_size=1, shuffle=False)

device = torch.device(args.device)
model  = UNet(n_channels=3, n_classes=1).to(device)
model.load_state_dict(torch.load(args.model_path, map_location=device))
model.eval()

lesion_ious, mious, dices = [], [], []
with torch.no_grad():
    for images, masks in loader:
        images = images.to(device).float()
        out    = model(images)
        preds  = torch.sigmoid(out[0] if isinstance(out, tuple) else out)
        for i in range(len(images)):
            pred_np = preds[i].cpu().numpy().squeeze()
            mask_np = masks[i].cpu().numpy().squeeze()
            l_iou, miou, dice = compute_metrics(pred_np, mask_np)
            lesion_ious.append(l_iou)
            mious.append(miou)
            dices.append(dice)

print(f'{args.dataset.upper()} Test ({len(dices)} samples)')
print(f'Lesion IoU: {np.mean(lesion_ious):.4f}')
print(f'mIoU:       {np.mean(mious):.4f}')
print(f'Dice:       {np.mean(dices):.4f}')
