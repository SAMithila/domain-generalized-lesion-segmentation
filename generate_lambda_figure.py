import sys
sys.path.insert(0, '/home/samia/MedSAM')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

lambdas = [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0]
x = np.arange(len(lambdas))

# Validation set results (for lambda selection)
isic_val_iou = [0.669, 0.660, 0.648, 0.615, 0.617, 0.621, 0.619]
isic_val_std = [0.050, 0.058, 0.042, 0.007, 0.019, 0.033, 0.029]
ph2_val_iou  = [0.814, 0.809, 0.791, 0.789, 0.794, 0.784, 0.766]
ph2_val_std  = [0.009, 0.005, 0.022, 0.012, 0.011, 0.024, 0.026]

fig, ax = plt.subplots(figsize=(9, 5))

ax.errorbar(x, isic_val_iou, yerr=isic_val_std, fmt='s-',
            color='steelblue', linewidth=2, capsize=4,
            label='ISIC2018 (In-Domain, Val)')
ax.errorbar(x, ph2_val_iou, yerr=ph2_val_std, fmt='o-',
            color='crimson', linewidth=2, capsize=4,
            label='PH2 (Cross-Domain, Val)')

# Mark best lambda
best_idx = ph2_val_iou.index(max(ph2_val_iou))
ax.plot(best_idx, ph2_val_iou[best_idx], 'o',
        markersize=12, color='crimson',
        markerfacecolor='none', markeredgewidth=2.5)
ax.annotate(f'Best\n(λ={lambdas[best_idx]})',
            xy=(best_idx, ph2_val_iou[best_idx]),
            xytext=(best_idx+0.4, ph2_val_iou[best_idx]+0.012),
            fontsize=9, color='crimson',
            arrowprops=dict(arrowstyle='->', color='crimson'))

ax.set_xticks(x)
ax.set_xticklabels([str(l) for l in lambdas])
ax.set_xlabel('Regularization Strength λ', fontsize=12)
ax.set_ylabel('mIoU', fontsize=12)
ax.set_title(
    'Effect of Regularization Strength λ on Segmentation Performance',
    fontsize=13)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_ylim(0.55, 0.88)

plt.tight_layout()

for ext in ['pdf', 'png']:
    path = f'/home/samia/MedSAM/results/fig_lambda_ablation_postproc.{ext}'
    plt.savefig(path, dpi=300, bbox_inches='tight')
    print(f"Saved: {path}")
