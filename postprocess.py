import cv2
import numpy as np
import torch
import os
from unet_model import UNet
from data_loader_single import SegmentationDataset, test_transform
from torch.utils.data import DataLoader
from sklearn.metrics import jaccard_score

def keep_largest_component(mask):
    if mask.sum() == 0:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest_label).astype(np.uint8)

def postprocess_mask(pred_prob, threshold=0.5):
    mask = (pred_prob > threshold).astype(np.uint8)
    mask = keep_largest_component(mask)
    return mask

def iou(p, g):
    if g.sum() == 0 or p.sum() == 0: return 0.0
    return jaccard_score(g.flatten(), p.flatten(),
                         average='binary', pos_label=1,
                         zero_division=0)

def eval_model(ckpt_path, test_img_dir, test_msk_dir, 
               is_ph2=True, thresholds=[0.5,0.55,0.6,0.65,0.7]):
    DEVICE = torch.device('cuda')
    model = UNet(n_channels=3, n_classes=1).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    dataset = SegmentationDataset(test_img_dir, test_msk_dir,
                                   transform=test_transform, 
                                   is_ph2=is_ph2)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    results = {t: [] for t in thresholds}
    results['raw_0.5'] = []

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(DEVICE).float()
            out = model(images)
            prob = torch.sigmoid(
                out[0] if isinstance(out,tuple) else out)\
                .squeeze().cpu().numpy()
            gt_bin = (masks.squeeze().numpy() > 0).astype(np.uint8)

            # Raw (no post-processing)
            results['raw_0.5'].append(
                iou((prob>0.5).astype(np.uint8), gt_bin))

            # With post-processing
            for t in thresholds:
                pred = postprocess_mask(prob, threshold=t)
                results[t].append(iou(pred, gt_bin))

    return {k: np.mean(v) for k,v in results.items()}

# Test on PH2 (cross-domain) - all 3 seeds
print("\n=== PH2 Test (ISIC→PH2 cross-domain) ===")
print(f"{'Method':<25} {'Seed42':>8} {'Seed123':>8} {'Seed456':>8} {'Mean':>8}")
print("-" * 55)

seeds = [42, 123, 456]
thresholds = [0.5, 0.55, 0.6, 0.65, 0.7]

seed_results = {}
for seed in seeds:
    ckpt = f'/home/samia/MedSAM/weights/isic_to_ph2_fixed/unet_medsam_lambda0.01_seed{seed}_best.pth'
    r = eval_model(ckpt,
                   '/home/samia/MedSAM/data/ph2/sub_test/images',
                   '/home/samia/MedSAM/data/ph2/sub_test/masks',
                   is_ph2=True, thresholds=thresholds)
    seed_results[seed] = r

# Print raw first
vals = [seed_results[s]['raw_0.5'] for s in seeds]
print(f"{'No postprocess (t=0.5)':<25} "
      f"{vals[0]:>8.4f} {vals[1]:>8.4f} {vals[2]:>8.4f} "
      f"{np.mean(vals):>8.4f}")

# Print each threshold
for t in thresholds:
    vals = [seed_results[s][t] for s in seeds]
    print(f"{'Postproc t='+str(t):<25} "
          f"{vals[0]:>8.4f} {vals[1]:>8.4f} {vals[2]:>8.4f} "
          f"{np.mean(vals):>8.4f}")

