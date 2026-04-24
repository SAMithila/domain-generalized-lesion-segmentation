# SP-FMR: Self-Prompted Foundation Model Regularization for Low-Shot Domain Generalization in Lesion Segmentation

**Paper:** Foundation-Model Regularization for Low-Shot Domain Generalization in Lesion Segmentation  
**Authors:** Samia Afrin, Zhe (Jeff) Chen  
**Affiliation:** La Trobe University  
**Target Journal:** Array (Elsevier)

---

## Overview

SP-FMR is a novel training paradigm for data-efficient cross-domain skin lesion segmentation. Rather than using MedSAM as a direct segmenter, we repurpose it as a **frozen training-time regularizer** that guides a lightweight UNet student toward domain-invariant representations using only **10 annotated images** per domain. At inference time, **only the UNet student is used** — no MedSAM required.

---

## Key Results (with post-processing, λ=0.01, mean±std over 3 seeds)

| Train → Test | IoU | Dice |
|---|---|---|
| ISIC → PH2 | 0.718 ± 0.009 | 0.814 ± 0.009 |
| ISIC → HAM10000 | 0.618 ± 0.012 | 0.713 ± 0.010 |
| PH2 → ISIC | 0.671 ± 0.009 | 0.753 ± 0.008 |
| HAM → ISIC | 0.576 ± 0.003 | 0.679 ± 0.004 |
| HAM → PH2 | 0.611 ± 0.019 | 0.734 ± 0.020 |

### Inference Efficiency (NVIDIA RTX 4080 SUPER)
| Model | Parameters | Inference Time | Speedup |
|---|---|---|---|
| MedSAM (ViT-B) | 93.74M | 94.72 ± 5.21ms | 1x |
| SP-FMR (student only) | 31.04M | 4.65 ± 0.12ms | 20x |

---

## Framework Input Image -> UNet (student) -> Coarse Mask | Bounding Box Prompt (automatic) | Frozen MedSAM (teacher) -> Refined Mask | Consistency Loss (lambda) + Supervised Loss | Updated UNet (only student trained) ---

## Pretrained MedSAM Weights

```bash
mkdir -p work_dir/MedSAM
wget https://zenodo.org/record/7966544/files/medsam_vit_b.pth -P work_dir/MedSAM/
```

---

## Training

### SP-FMR (recommended: 3 seeds)
```bash
for SEED in 42 123 456; do
    python train_unet_with_medsam.py         --data_dir ./data/isic2018         --medsam_checkpoint ./work_dir/MedSAM/medsam_vit_b.pth         --output_dir ./weights/isic_to_ph2         --lambda_reg 0.01         --epochs 200         --batch_size 4         --lr 1e-4         --seed ${SEED}         --device cuda
done
```

### Key Hyperparameters
| Parameter | Value | Description |
|---|---|---|
| --lambda_reg | 0.01 | Regularization weight (optimal for cross-domain) |
| --epochs | 200 | Training epochs |
| --batch_size | 4 | Batch size |
| --lr | 1e-4 | Learning rate (AdamW) |

### Baseline UNet
```bash
python scripts/training/train_unet_baseline.py     --data_dir ./data/isic2018     --output_dir ./weights/unet_baseline     --epochs 200 --seed 42 --device cuda
```

---

## Evaluation

### Cross-domain with post-processing (all 5 directions)
```bash
python eval_with_postprocess.py
# Saved to results/postprocess_results.txt
```

### K-shot scaling (K=1,5,10,20)
```bash
python eval_kshot_postprocess.py
# Saved to results/kshot_postprocess_results.txt
```

### Lambda ablation on validation set (for lambda selection)
```bash
python eval_ablation_val.py
# Saved to results/ablation_val_results.txt
# lambda=0.01 confirmed as optimal (PH2 Val IoU: 0.814)
```

### Lambda ablation on test set
```bash
python eval_ablation_postprocess.py
# Saved to results/ablation_postprocess_results.txt
```

---

## Post-processing

Largest connected component filter applied after segmentation:

```python
import cv2, numpy as np

def keep_largest_component(mask):
    if mask.sum() == 0: return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    if n <= 1: return mask
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest).astype(np.uint8)
```

Post-processing is applied to SP-FMR. Baselines use raw output for fair comparison.

---

## Lambda Selection Protocol

Lambda is selected using the **validation set only** — never the test set.

```bash
python eval_ablation_val.py
# lambda=0.01 is optimal (PH2 Val IoU: 0.814)
```

---

## Generate Figures

```bash
# Lambda ablation figure
python generate_lambda_figure.py

# Qualitative comparison
PYTHONPATH=/home/samia/MedSAM python scripts/visualization/generate_qualitative.py
```

---

## Citation

```bibtex
@article{afrin2025spfmr,
  title={Foundation-Model Regularization for Low-Shot Domain Generalization in Lesion Segmentation},
  author={Afrin, Samia and Chen, Zhe},
  journal={Array},
  year={2025},
  publisher={Elsevier}
}
```

---

## Acknowledgements

This work builds on MedSAM by Ma et al. (https://github.com/bowang-lab/MedSAM).  
This research was supported by La Trobe University.
