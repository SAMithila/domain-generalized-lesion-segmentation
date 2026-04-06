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

BASE  = '/home/samia/MedSAM/weights/kshot'
ISIC_TEST = '/home/samia/MedSAM/data/isic2018/sub_test/images'
ISIC_MSK  = '/home/samia/MedSAM/data/isic2018/sub_test/masks'
PH2_TEST  = '/home/samia/MedSAM/data/ph2/sub_test/images'
PH2_MSK   = '/home/samia/MedSAM/data/ph2/sub_test/masks'
SEEDS = [42, 123, 456]

print("\nK-shot Results WITH Post-processing (t=0.5 + largest component)")
print("=" * 75)
print(f"{'K':>4} | {'ISIC IoU':>16} | {'ISIC Dice':>16} | "
      f"{'PH2 IoU':>16} | {'PH2 Dice':>16}")
print("-" * 75)

latex_rows = []
results_out = open('/home/samia/MedSAM/results/kshot_postprocess_results.txt', 'w')
results_out.write("K-shot Post-processing Results\n")
results_out.write("="*55 + "\n")

for K in [1, 5, 10, 20]:
    isic_ious, isic_dices = [], []
    ph2_ious,  ph2_dices  = [], []

    for seed in SEEDS:
        ckpt = f'{BASE}/k{K}_seed{seed}/unet_medsam_lambda0.01_seed{seed}_best.pth'
        try:
            ii, _, id_, _ = eval_model(ckpt, ISIC_TEST, ISIC_MSK, False)
            pi, _, pd_, _ = eval_model(ckpt, PH2_TEST,  PH2_MSK,  True)
            isic_ious.append(ii);  isic_dices.append(id_)
            ph2_ious.append(pi);   ph2_dices.append(pd_)
        except Exception as e:
            print(f"  Skipping K={K} seed={seed}: {e}")

    if isic_ious:
        ii  = np.mean(isic_ious); ii_s = np.std(isic_ious)
        id_ = np.mean(isic_dices); id_s = np.std(isic_dices)
        pi  = np.mean(ph2_ious);  pi_s = np.std(ph2_ious)
        pd_ = np.mean(ph2_dices); pd_s = np.std(ph2_dices)
        n   = len(isic_ious)

        print(f"{K:>4} | {ii:.3f} ± {ii_s:.3f} | {id_:.3f} ± {id_s:.3f} | "
              f"{pi:.3f} ± {pi_s:.3f} | {pd_:.3f} ± {pd_s:.3f} | n={n}")

        results_out.write(
            f"K={K}: ISIC IoU={ii:.4f}±{ii_s:.4f} "
            f"Dice={id_:.4f}±{id_s:.4f} | "
            f"PH2 IoU={pi:.4f}±{pi_s:.4f} "
            f"Dice={pd_:.4f}±{pd_s:.4f}\n")

        latex_rows.append(
            f"{K} & {ii:.3f}~$\\pm$~{ii_s:.3f} & "
            f"{id_:.3f}~$\\pm$~{id_s:.3f} & "
            f"{pi:.3f}~$\\pm$~{pi_s:.3f} & "
            f"{pd_:.3f}~$\\pm$~{pd_s:.3f} \\\\")
    else:
        print(f"{K:>4} | {'no weights found':>16}")

results_out.close()
print("\nLaTeX rows:")
for row in latex_rows:
    print(row)
print(f"\nSaved to results/kshot_postprocess_results.txt")
