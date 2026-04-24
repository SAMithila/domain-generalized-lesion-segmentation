# SP-FMR: Self-Prompted Foundation Model Regularization for Low-Shot Domain Generalization in Lesion Segmentation
**Paper:** Foundation-Model Regularization for Low-Shot Domain Generalization in Lesion Segmentation

**Authors:** Samia Afrin, Zhe (Jeff) Chen

**Affiliation:** La Trobe University

**Target Journal:** Array (Elsevier)

---

## Overview
SP-FMR is a novel training paradigm for data-efficient cross-domain skin lesion segmentation. Rather than using MedSAM as a direct segmenter, we repurpose it as a **frozen training-time regularizer** that guides a lightweight UNet student toward domain-invariant representations using only **10 annotated images** per domain. At inference time, **only the UNet student is used** — no MedSAM required.


## Framework
```
Input Image --> UNet Student --> Coarse Mask
|
Bounding Box Prompt (automatic, no human interaction)
|
Frozen MedSAM Teacher --> Refined Mask
|
Consistency Loss (lambda) + Supervised Loss
|
Updated UNet (only student parameters trained)

At inference: Input Image --> UNet Student --> Final Prediction (MedSAM not needed at deployment)
```
---

## Key Results (with post-processing, lambda=0.01, mean +/- std over 3 seeds)

| Train -> Test   | IoU (mean +/- std) | Dice (mean +/- std) |
|---|---|---|
| ISIC -> PH2     | 0.718 +/- 0.009    | 0.814 +/- 0.009     |
| ISIC -> HAM10000| 0.618 +/- 0.012    | 0.713 +/- 0.010     |
| PH2  -> ISIC    | 0.671 +/- 0.009    | 0.753 +/- 0.008     |
| HAM  -> ISIC    | 0.576 +/- 0.003    | 0.679 +/- 0.004     |
| HAM  -> PH2     | 0.611 +/- 0.019    | 0.734 +/- 0.020     |

### Inference Efficiency (NVIDIA RTX 4080 SUPER, 100 runs, 256x256 input)

| Model                  | Parameters | Inference Time      | Speedup |
|---|---|---|---|
| MedSAM (ViT-B encoder) | 93.74M     | 94.72 +/- 5.21ms   | 1x      |
| SP-FMR (student only)  | 31.04M     | 4.65  +/- 0.12ms   | **20x** |

---

## Repository Structure

```
MedSAM/ 
├── train_unet_with_medsam.py             # Main SP-FMR training script 
├── evaluate_unet_medsam_pipeline.py      # Main evaluation script 
├── eval_with_postprocess.py              # Cross-domain eval with post-processing 
├── eval_ablation_postprocess.py          # Lambda ablation with post-processing 
├── eval_ablation_val.py                  # Lambda ablation on validation set 
├── eval_kshot_postprocess.py             # K-shot scaling with post-processing 
├── generate_lambda_figure.py             # Lambda ablation line chart 
├── postprocess.py                        # Post-processing utilities 
├── summarize_kshot.py                    # K-shot results parser 
├── unet_model.py                         # UNet architecture definition 
├── data_loader_single.py                 # Dataset loader 
├── utils.py                              # Utility functions
├── MedSAM_Inference.py                   # MedSAM inference utility 
├── scripts/
│ ├── run_kshot.sh                        # K-shot experiment runner 
│ ├── training/ 
│ │ └── train_unet_baseline.py            # Baseline UNet (no regularization)
│ ├── evaluation/ 
│ │ └── eval_kshot.py                     # K-shot evaluation 
│ └── visualization/ 
│   ├── generate_qualitative.py           # Qualitative figure generation 
│   └── select_best_samples.py            # Best sample selection utility 
├── results/
│ ├── postprocess_results.txt             # Cross-domain with post-processing 
│ ├── kshot_postprocess_results.txt       # K-shot with post-processing 
│ ├── ablation_val_results.txt            # Lambda ablation (validation set) 
│ ├── ablation_postprocess_results.txt    # Lambda ablation (test set) 
│ ├── fig_lambda_ablation_postproc.pdf    # Lambda ablation figure 
│ └── qualitative/                        # Qualitative comparison figures 
└── work_dir/MedSAM/ 
└── medsam_vit_b.pth                      # MedSAM checkpoint (download separately)
```
---

## Environment Setup

```bash
conda create -n medsam_m1 python=3.9
conda activate medsam_m1

# PyTorch with CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Other dependencies
pip install opencv-python scikit-image albumentations matplotlib
pip install pandas tqdm scikit-learn pillow

# SAM (required for MedSAM)
pip install git+https://github.com/facebookresearch/segment-anything.git
```

---

## Data Setup

| Dataset  | Train | Val | Test | Download |
|---|---|---|---|---|
| ISIC2018 | 10    | 100 | 1000 | https://challenge.isic-archive.com/data/ |
| PH2      | 10    | 95  | 95   | https://www.fc.up.pt/addi/ph2database.html |
| HAM10000 | 10    | -   | 1000 | https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection |

### Expected Directory Structure

```
data/ 
├── isic2018/ 
│ ├── sub_train/
│ │ ├── images/ # 10 training images (.jpg) 
│ │ └── masks/ # masks named gt_ISIC_*.png 
│ ├── sub_val/ 
│ │ ├── images/ # 100 validation images 
│ │ └── masks/ 
│ └── sub_test/ 
│   ├── images/ # 1000 test images 
│   └── masks/ 
├── ph2/ 
│ ├── sub_train/ 
│ │ ├── images/ # 10 training images (.bmp) 
│ │ └── masks/ # masks named *_lesion.bmp 
│ ├── sub_val/ 
│ │ ├── images/ # 95 validation images 
│ │ └── masks/ 
│ └── sub_test/ 
│   ├── images/ # 95 test images 
│   └── masks/ 
└── ham10000/ 
  ├── sub_train/
  │ ├── images/ # 10 training images 
  │ └── masks/ 
  └── sub_test/ 
    ├── images/ # 1000 test images 
    └── masks/
```

---

## Pretrained MedSAM Weights

```bash
mkdir -p work_dir/MedSAM
wget https://zenodo.org/record/7966544/files/medsam_vit_b.pth -P work_dir/MedSAM/
```

---

## Training

### SP-FMR Training (recommended: run 3 seeds for statistical validation)

```bash
conda activate medsam_m1

for SEED in 42 123 456; do
    python train_unet_with_medsam.py \
        --data_dir ./data/isic2018 \
        --medsam_checkpoint ./work_dir/MedSAM/medsam_vit_b.pth \
        --output_dir ./weights/isic_to_ph2 \
        --lambda_reg 0.01 \
        --epochs 200 \
        --batch_size 4 \
        --lr 1e-4 \
        --seed ${SEED} \
        --device cuda
done
```

### Key Hyperparameters

| Parameter     | Value      | Description |
|---|---|---|
| --lambda_reg  | 0.01       | Regularization weight (optimal for cross-domain generalization) |
| --epochs      | 200        | Training epochs |
| --batch_size  | 4          | Batch size |
| --lr          | 1e-4       | Learning rate (AdamW optimizer) |
| --seed        | 42/123/456 | Random seeds (run all 3 for mean +/- std) |

### Baseline UNet (no regularization)

```bash
python scripts/training/train_unet_baseline.py \
    --data_dir ./data/isic2018 \
    --output_dir ./weights/unet_baseline \
    --epochs 200 \
    --seed 42 \
    --device cuda
```

---

## Evaluation

### 1. Cross-domain generalization with post-processing (all 5 directions)

```bash
python eval_with_postprocess.py
# Results saved to: results/postprocess_results.txt
```

### 2. K-shot scaling experiment (K=1, 5, 10, 20)

```bash
python eval_kshot_postprocess.py
# Results saved to: results/kshot_postprocess_results.txt
```

### 3. Lambda ablation on validation set (for lambda selection — do this first)

```bash
python eval_ablation_val.py
# Results saved to: results/ablation_val_results.txt
# lambda=0.01 confirmed as optimal (PH2 Val IoU: 0.814)
```

### 4. Lambda ablation on test set

```bash
python eval_ablation_postprocess.py
# Results saved to: results/ablation_postprocess_results.txt
```

---

## Post-processing

A largest connected component filter is applied after segmentation to remove spurious isolated predictions:

```python
import cv2
import numpy as np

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
```

**Note:** Post-processing is applied to SP-FMR predictions only.
Baselines (MedSAM, UNet) use raw output for fair comparison.

---

## Lambda Selection Protocol

**Important:** Lambda is selected using the **validation set only** — the test set is never used for hyperparameter selection.

```bash
# Step 1: Select lambda using validation set
python eval_ablation_val.py
# lambda=0.01 is optimal (PH2 Val IoU: 0.814 +/- 0.009)

# Step 2: Report final results on test set using selected lambda
python eval_with_postprocess.py
```

---

## Generate Figures

### Lambda ablation figure (line chart)

```bash
python generate_lambda_figure.py
# Saved to: results/fig_lambda_ablation_postproc.pdf
#           results/fig_lambda_ablation_postproc.png
```

### Qualitative comparison figure

```bash
PYTHONPATH=/home/samia/MedSAM \
    python scripts/visualization/generate_qualitative.py
# Saved to: results/qualitative/qualitative_final.png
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

This work builds on [MedSAM](https://github.com/bowang-lab/MedSAM) by Ma et al.  
This research was supported by La Trobe University.
