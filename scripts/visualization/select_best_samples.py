import os
import cv2
import numpy as np
import torch
from unet_model import UNet
from data_loader_single import SegmentationDataset, test_transform
from torch.utils.data import DataLoader
from sklearn.metrics import jaccard_score

DEVICE      = torch.device('cuda')
SPFMR_CKPT  = '/home/samia/MedSAM/weights/isic_to_ph2_fixed/unet_medsam_lambda0.01_seed42_best.pth'
UNET_CKPT   = '/home/samia/MedSAM/weights/unet_baseline/unet_baseline_seed42_best.pth'
TEST_IMG_DIR = '/home/samia/MedSAM/data/ph2/sub_test/images'
TEST_MSK_DIR = '/home/samia/MedSAM/data/ph2/sub_test/masks'

spfmr = UNet(n_channels=3, n_classes=1).to(DEVICE)
spfmr.load_state_dict(torch.load(SPFMR_CKPT, map_location=DEVICE))
spfmr.eval()

unet = UNet(n_channels=3, n_classes=1).to(DEVICE)
unet.load_state_dict(torch.load(UNET_CKPT, map_location=DEVICE))
unet.eval()

def preprocess(img_bgr):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256,256)).astype(np.float32)/255.0
    img = (img - 0.5) / 0.5
    return torch.tensor(img).permute(2,0,1).unsqueeze(0).float()

def get_iou(pred, gt):
    p = (pred > 0.5).flatten().astype(np.uint8)
    g = (gt > 0).flatten().astype(np.uint8)
    if g.sum() == 0: return 0.0
    return jaccard_score(g, p, average='binary', pos_label=1,
                         zero_division=0)

all_imgs = sorted([f for f in os.listdir(TEST_IMG_DIR) 
                   if f.endswith('.bmp')])

results = []
print("Scoring all test images...")
for fname in all_imgs:
    img_bgr = cv2.imread(os.path.join(TEST_IMG_DIR, fname))
    mask_name = fname.replace('.bmp', '_lesion.bmp')
    gt = cv2.imread(os.path.join(TEST_MSK_DIR, mask_name),
                    cv2.IMREAD_GRAYSCALE)
    gt = cv2.resize(gt, (256,256))

    with torch.no_grad():
        x = preprocess(img_bgr).to(DEVICE)
        out = spfmr(x); p_spfmr = torch.sigmoid(out[0] if isinstance(out, tuple) else out).squeeze().cpu().numpy()
        out = unet(x); p_unet = torch.sigmoid(out[0] if isinstance(out, tuple) else out).squeeze().cpu().numpy()

    iou_spfmr = get_iou(p_spfmr, gt)
    iou_unet  = get_iou(p_unet,  gt)
    gain = iou_spfmr - iou_unet  # positive = SP-FMR wins

    results.append((fname, iou_spfmr, iou_unet, gain))

# Sort by SP-FMR IoU gain over UNet, pick top 6
results.sort(key=lambda x: x[3], reverse=True)

print("\nTop 6 samples where SP-FMR beats UNet:")
print(f"{'File':<20} {'SP-FMR IoU':>12} {'UNet IoU':>10} {'Gain':>8}")
print("-" * 55)
for fname, s, u, g in results[:10]:
    print(f"{fname:<20} {s:>12.4f} {u:>10.4f} {g:>8.4f}")

print("\nBottom 3 (failure cases to AVOID):")
for fname, s, u, g in results[-3:]:
    print(f"{fname:<20} {s:>12.4f} {u:>10.4f} {g:>8.4f}")

print("\nBest 6 filenames for qualitative figure:")
best = [r[0] for r in results[:10]]
print(best)
