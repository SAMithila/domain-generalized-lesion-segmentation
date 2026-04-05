import numpy as np
import re

with open('/home/samia/MedSAM/results/kshot_results.txt') as f:
    content = f.read()

results = {}

# Split by seed blocks
blocks = re.split(r'\n---+\n', content)

for block in blocks:
    k_match = re.search(r'K=(\d+)\s+seed=(\d+)', block)
    if not k_match:
        continue
    K = int(k_match.group(1))
    seed = int(k_match.group(2))
    if K not in results:
        results[K] = {'isic_iou':[], 'isic_dice':[],
                      'ph2_iou':[], 'ph2_dice':[]}

    # Find ISIC section
    isic_match = re.search(
        r'ISIC Test.*?Lesion IoU:\s*([\d.]+).*?Dice:\s*([\d.]+)',
        block, re.DOTALL)
    # Find PH2 section
    ph2_match = re.search(
        r'PH2 Test.*?Lesion IoU:\s*([\d.]+).*?Dice:\s*([\d.]+)',
        block, re.DOTALL)

    if isic_match and ph2_match:
        results[K]['isic_iou'].append(float(isic_match.group(1)))
        results[K]['isic_dice'].append(float(isic_match.group(2)))
        results[K]['ph2_iou'].append(float(ph2_match.group(1)))
        results[K]['ph2_dice'].append(float(ph2_match.group(2)))

print("\nK-shot Results Summary (mean ± std, λ=0.01, ISIC→PH2)")
print("=" * 75)
print(f"{'K':>4} | {'ISIC IoU':>16} | {'ISIC Dice':>16} | "
      f"{'PH2 IoU':>16} | {'PH2 Dice':>16} | n")
print("-" * 75)

latex_rows = []
for K in [1, 5, 10, 20]:
    if K not in results or not results[K]['isic_iou']:
        print(f"{K:>4} | {'pending':>16} | {'pending':>16} | "
              f"{'pending':>16} | {'pending':>16} |")
        continue
    r = results[K]
    n = len(r['isic_iou'])
    ii  = np.mean(r['isic_iou']);  ii_s = np.std(r['isic_iou'])
    id_ = np.mean(r['isic_dice']); id_s = np.std(r['isic_dice'])
    pi  = np.mean(r['ph2_iou']);   pi_s = np.std(r['ph2_iou'])
    pd_ = np.mean(r['ph2_dice']);  pd_s = np.std(r['ph2_dice'])

    print(f"{K:>4} | {ii:.3f} ± {ii_s:.3f} | {id_:.3f} ± {id_s:.3f} | "
          f"{pi:.3f} ± {pi_s:.3f} | {pd_:.3f} ± {pd_s:.3f} | n={n}")

    latex_rows.append(
        f"{K} & {ii:.3f}~$\\pm$~{ii_s:.3f} & {id_:.3f}~$\\pm$~{id_s:.3f}"
        f" & {pi:.3f}~$\\pm$~{pi_s:.3f} & {pd_:.3f}~$\\pm$~{pd_s:.3f} \\\\")

print("\nLaTeX rows:")
for row in latex_rows:
    print(row)
