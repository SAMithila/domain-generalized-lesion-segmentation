import cv2
import numpy as np
import torch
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
    return keep_largest_component(mask)

def iou_dice(p, g):
    if g.sum() == 0 or p.sum() == 0: return 0.0, 0.0
    i = jaccard_score(g.flatten(), p.flatten(),
                      average='binary', pos_label=1,
                      zero_division=0)
    d = 2*i / (1+i)
    return i, d

def eval_model(ckpt, img_dir, msk_dir, is_ph2):
    DEVICE = torch.device('cuda')
    model = UNet(n_channels=3, n_classes=1).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()
    dataset = SegmentationDataset(img_dir, msk_dir,
                                   transform=test_transform,
                                   is_ph2=is_ph2)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    ious, dices = [], []
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(DEVICE).float()
            out = model(images)
            prob = torch.sigmoid(
                out[0] if isinstance(out,tuple) else out)\
                .squeeze().cpu().numpy()
            gt_bin = (masks.squeeze().numpy()>0).astype(np.uint8)
            pred = postprocess_mask(prob, threshold=0.5)
            i, d = iou_dice(pred, gt_bin)
            ious.append(i); dices.append(d)
    return np.mean(ious), np.std(ious), np.mean(dices), np.std(dices)

BASE = '/home/samia/MedSAM/weights'
DATA = '/home/samia/MedSAM/data'

experiments = [
    ('ISIC→PH2',  f'{BASE}/isic_to_ph2_fixed',
     f'{DATA}/ph2/sub_test/images',
     f'{DATA}/ph2/sub_test/masks', True),
    ('PH2→ISIC',  f'{BASE}/ph2_to_isic_fixed',
     f'{DATA}/isic2018/sub_test/images',
     f'{DATA}/isic2018/sub_test/masks', False),
    ('HAM→ISIC',  f'{BASE}/ham_to_isic',
     f'{DATA}/isic2018/sub_test/images',
     f'{DATA}/isic2018/sub_test/masks', False),
    ('HAM→PH2',   f'{BASE}/ham_to_ph2',
     f'{DATA}/ph2/sub_test/images',
     f'{DATA}/ph2/sub_test/masks', True),
    ('ISIC→HAM',  f'{BASE}/isic_to_ham',
     f'{DATA}/ham10000/sub_test/images',
     f'{DATA}/ham10000/sub_test/masks', False),
]

SEEDS = [42, 123, 456]

print("\n=== Results WITH Post-processing (t=0.5 + largest component) ===")
print(f"{'Direction':<12} {'IoU mean':>10} {'IoU std':>8} "
      f"{'Dice mean':>10} {'Dice std':>8}")
print("-" * 55)

results_file = open('/home/samia/MedSAM/results/postprocess_results.txt', 'w')
results_file.write("Post-processing Results (t=0.5 + largest component)\n")
results_file.write("="*55 + "\n")

for name, weight_dir, img_dir, msk_dir, is_ph2 in experiments:
    seed_ious, seed_dices = [], []
    for seed in SEEDS:
        ckpt = f'{weight_dir}/unet_medsam_lambda0.01_seed{seed}_best.pth'
        try:
            mi, si, md, sd = eval_model(ckpt, img_dir, msk_dir, is_ph2)
            seed_ious.append(mi)
            seed_dices.append(md)
        except Exception as e:
            print(f"  Skipping {name} seed{seed}: {e}")

    if seed_ious:
        mean_iou  = np.mean(seed_ious)
        std_iou   = np.std(seed_ious)
        mean_dice = np.mean(seed_dices)
        std_dice  = np.std(seed_dices)
        print(f"{name:<12} {mean_iou:>10.4f} {std_iou:>8.4f} "
              f"{mean_dice:>10.4f} {std_dice:>8.4f}")
        results_file.write(
            f"{name}: IoU={mean_iou:.4f}±{std_iou:.4f} "
            f"Dice={mean_dice:.4f}±{std_dice:.4f}\n")

results_file.close()
print(f"\nSaved to results/postprocess_results.txt")
