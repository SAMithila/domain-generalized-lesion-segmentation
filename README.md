# SP-FMR: Self-Prompted Foundation Model Regularization for Low-Shot Domain Generalization in Lesion Segmentation

> **Paper:** Data-efficient Domain Generalization Lesion Segmentation Model with Large Foundational AI  
> **Authors:** Samia Afrin, Zhe (Jeff) Chen  
> **Affiliation:** La Trobe University  
> **Target Journal:** Array (Elsevier)

---

## Overview

SP-FMR is a novel training paradigm for data-efficient cross-domain skin lesion segmentation. Rather than using MedSAM as a direct segmenter, we repurpose it as a **frozen training-time regularizer** that guides a lightweight UNet student toward domain-invariant representations — using only **10 annotated images per domain**.

### Key Results
- ISIC→PH2: mIoU **70.19%**, Dice **75.34%** (10-shot)
- PH2→ISIC: mIoU **73.36%**, Dice **75.30%** (10-shot)
- Consistent generalization across 5 transfer directions (ISIC, PH2, HAM10000)
- λ=0.01 achieves optimal cross-domain generalization
- Bounding box prompts outperform point prompts by up to **39×**

---

## Framework
```
Input Image → UNet (student) → Coarse Mask
                    ↓
            Bounding Box Prompt
                    ↓
            Frozen MedSAM (teacher) → Refined Mask
                    ↓
            Consistency Loss (λ) + Supervised Loss
                    ↓
            Updated UNet (only student trained)
```

At inference time, **only the UNet is used** — no MedSAM required.

---

## Repository Structure
```
├── train_unet_with_medsam.py      # Main SP-FMR training script
├── evaluate_unet_medsam_pipeline.py # Main evaluation script
├── unet_model.py                  # UNet architecture
├── data_loader_single.py          # Dataset loader
├── utils.py                       # Utility functions
├── MedSAM_Inference.py            # MedSAM inference utility
│
├── scripts/
│   ├── run_kshot.sh               # K-shot experiment runner
│   ├── training/
│   │   └── train_unet_baseline.py # Baseline UNet training
│   ├── evaluation/
│   │   └── eval_kshot.py          # K-shot evaluation
│   └── visualization/
│       ├── generate_qualitative.py # Qualitative figure generation
│       └── select_best_samples.py  # Best sample selection
│
└── results/
    ├── kshot_results.txt           # K-shot scaling results
    ├── cross_dataset_all_results.txt # Cross-dataset results
    └── qualitative/
        └── qualitative_final.png   # Qualitative comparison figure
```

---

## Environment Setup
```bash
conda create -n medsam_m1 python=3.9
conda activate medsam_m1

# Install PyTorch (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install MedSAM dependencies
pip install -e .
pip install opencv-python scikit-image albumentations matplotlib pandas tqdm scikit-learn
```

---

## Data Setup

### Datasets
| Dataset | Training Samples | Test Samples | Source |
|---------|-----------------|--------------|--------|
| ISIC2018 | 10 | 1000 | [ISIC Archive](https://challenge.isic-archive.com/data/) |
| PH2 | 10 | 95 | [PH2 Database](https://www.fc.up.pt/addi/ph2%20database.html) |
| HAM10000 | 10 | 1000 | [Kaggle](https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection) |

### Expected Directory Structure
```
data/
├── isic2018/
│   ├── sub_train/images/    # 10 training images (.jpg)
│   ├── sub_train/masks/     # 10 training masks (.png)
│   ├── sub_val/images/      # validation images
│   ├── sub_val/masks/
│   ├── sub_test/images/     # 1000 test images
│   └── sub_test/masks/
├── ph2/
│   ├── sub_train/images/    # 10 training images (.bmp)
│   ├── sub_train/masks/     # masks named *_lesion.bmp
│   ├── sub_val/
│   └── sub_test/
└── ham10000/
    ├── sub_train/
    ├── sub_val/
    └── sub_test/
```

---

## Pretrained Weights

Download MedSAM checkpoint:
```bash
# Place at: work_dir/MedSAM/medsam_vit_b.pth
wget https://zenodo.org/record/7966544/files/medsam_vit_b.pth \
     -P work_dir/MedSAM/
```

---

## Training

### Main SP-FMR Training
```bash
conda activate medsam_m1

python train_unet_with_medsam.py \
    --data_dir ./data/isic2018 \
    --medsam_checkpoint ./work_dir/MedSAM/medsam_vit_b.pth \
    --output_dir ./weights/isic_to_ph2 \
    --lambda_reg 0.01 \
    --epochs 200 \
    --batch_size 4 \
    --lr 1e-4 \
    --seed 42 \
    --device cuda
```

### Key Hyperparameters
| Parameter | Value | Description |
|-----------|-------|-------------|
| `--lambda_reg` | 0.01 | Regularization weight (optimal for cross-domain) |
| `--epochs` | 200 | Training epochs |
| `--batch_size` | 4 | Batch size |
| `--lr` | 1e-4 | Learning rate |
| `--seed` | 42/123/456 | Random seeds (run all 3) |

### Multi-seed Training (recommended)
```bash
for SEED in 42 123 456; do
    python train_unet_with_medsam.py \
        --data_dir ./data/isic2018 \
        --medsam_checkpoint ./work_dir/MedSAM/medsam_vit_b.pth \
        --output_dir ./weights/isic_to_ph2/seed_${SEED} \
        --lambda_reg 0.01 \
        --epochs 200 \
        --seed ${SEED} \
        --device cuda
done
```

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

### Evaluate on target domain
```bash
python scripts/evaluation/eval_kshot.py \
    --model_path ./weights/isic_to_ph2/seed_42/unet_medsam_lambda0.01_seed42_best.pth \
    --dataset ph2 \
    --device cuda
```

### K-shot scaling experiments (K=1,5,10,20)
```bash
bash scripts/run_kshot.sh
```

Results saved to `results/kshot_results.txt`.

---

## Cross-Domain Results

All experiments use λ=0.01, mean over 3 seeds (42, 123, 456):

| Train → Test | Lesion IoU | mIoU (%) | Dice (%) |
|---|---|---|---|
| ISIC → PH2 | 0.633 | 70.19 | 75.34 |
| ISIC → HAM10000 | 0.587 | 68.35 | 69.77 |
| PH2 → ISIC | 0.657 | 73.36 | 75.30 |
| HAM → ISIC | 0.517 | 62.35 | 63.92 |
| HAM → PH2 | 0.612 | 68.27 | 73.13 |

---

## Server Access (La Trobe ewok02)
```bash
# Connect
ssh -p 10200 samia@10.180.48.1

# Activate environment
conda activate medsam_m1
cd ~/MedSAM
```

---

## Qualitative Results

![Qualitative Comparison](results/qualitative/qualitative_final.png)

Each row: Input | Ground Truth | MedSAM zero-shot | UNet few-shot | SP-FMR (ours)

---

## Citation
```bibtex
@article{afrin2025spfmr,
  title={Data-efficient Domain Generalization Lesion Segmentation Model with Large Foundational AI},
  author={Afrin, Samia and Chen, Zhe},
  journal={Array},
  year={2025},
  publisher={Elsevier}
}
```

---

## Acknowledgements

This work builds on [MedSAM](https://github.com/bowang-lab/MedSAM) 
by Ma et al. We thank the authors for making their code publicly available.
This research was supported by La Trobe University.
