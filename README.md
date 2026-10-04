# Data-Efficient Domain Generalization for Skin Lesion Segmentation with a Frozen Foundation Model

Code for **SP-FMR** (self-prompted foundation-model regularization).

**Authors:** Samia Afrin, Zhe Chen — La Trobe University
**Manuscript:** in preparation for *Array* (Elsevier)

## Overview

SP-FMR trains a compact UNet student from only **K = 10 labeled source images**. A frozen MedSAM teacher is used **only during training**:

1. The student predicts a coarse lesion mask.
2. A bounding-box prompt is derived from that mask automatically (no human interaction).
3. Frozen MedSAM refines the mask from the prompt.
4. A consistency loss aligns the student with the refined mask, alongside the supervised loss.

```
L(θ) = L_sup(ŷ, y) + λ · L_reg(ŷ, ỹ)        (BCE + Dice for both terms)
```

```
Input image --> UNet student --> coarse mask
                                     |
                          bounding-box prompt (automatic)
                                     |
                      frozen MedSAM teacher --> refined mask
                                     |
              consistency loss (λ) + supervised loss
                                     |
                 update UNet only (MedSAM is never updated)

Inference:  Input image --> UNet student --> prediction
            (no prompts, no MedSAM)
```

## Scope and limitations

- Evaluation covers three public **dermoscopy** datasets (ISIC2018, PH2, HAM10000). Other modalities are not tested.
- This is a segmentation component only. It has not been validated on clinical hardware or in a complete clinical pipeline.
- λ is selected on the **validation subset of the target domain** (PH2 validation). Target images are never used for gradient updates, but model selection is therefore not fully target-agnostic.
- The paper does not analyze learned representations, so no claim is made that the student learns domain-invariant features.

## Results

Metrics are lesion-class IoU and Dice on held-out test subsets (ISIC2018: 1,000 images; PH2: 95; HAM10000 as target: 1,000). Values are mean ± std over three seeds (42, 123, 456), λ = 0.01, with post-processing (see below).

### Cross-dataset transfer (paper Table 5)

| Train → Test | IoU | Dice |
|---|---|---|
| ISIC → PH2 | 0.718 ± 0.009 | 0.814 ± 0.009 |
| ISIC → HAM10000 | 0.618 ± 0.012 | 0.713 ± 0.010 |
| PH2 → ISIC | 0.671 ± 0.009 | 0.753 ± 0.008 |
| HAM → ISIC | 0.576 ± 0.003 | 0.679 ± 0.004 |
| HAM → PH2 | 0.611 ± 0.019 | 0.734 ± 0.020 |

The ISIC → PH2 row comes from the cross-dataset evaluation. It differs slightly from the K = 10 row below, which comes from a separate set of runs.

### Number of labeled source images, ISIC → PH2 (paper Table 3)

| K | ISIC IoU | ISIC Dice | PH2 IoU | PH2 Dice |
|---|---|---|---|---|
| 1 | 0.488 ± 0.039 | 0.575 ± 0.052 | 0.659 ± 0.041 | 0.755 ± 0.048 |
| 5 | 0.517 ± 0.014 | 0.600 ± 0.011 | 0.683 ± 0.065 | 0.773 ± 0.057 |
| 10 | 0.579 ± 0.009 | 0.673 ± 0.011 | 0.720 ± 0.020 | 0.817 ± 0.014 |
| 20 | 0.597 ± 0.027 | 0.695 ± 0.022 | 0.599 ± 0.006 | 0.705 ± 0.004 |

The drop at K = 20 on PH2 may reflect sampling variability given the small training and validation subsets.

### Baselines (paper Table 1)

| Method | ISIC IoU | ISIC Dice | PH2 IoU | PH2 Dice |
|---|---|---|---|---|
| MedSAM zero-shot | 0.381 | 0.513 | 0.375 | 0.447 |
| UNet few-shot (10 images) | [fill in] | [fill in] | [fill in] | [fill in] |
| UNet, full source data (reference) | 0.629 | 0.728 | 0.673 | 0.758 |
| SP-FMR (λ = 0.01) | 0.579 | 0.673 | 0.720 | 0.817 |

### Inference efficiency (paper Table 6)

NVIDIA RTX 4080 SUPER, mean over 100 runs, 256×256 input.

| Model | Parameters | Inference time |
|---|---|---|
| MedSAM (ViT-B encoder) | 93.74M | 94.72 ± 5.21 ms |
| SP-FMR (student only) | 31.04M | 4.65 ± 0.12 ms |

These timings are for the reported hardware only.

## Repository structure

```
MedSAM/
├── train_unet_with_medsam.py             # SP-FMR training
├── evaluate_unet_medsam_pipeline.py      # Main evaluation
├── eval_with_postprocess.py              # Cross-domain evaluation with post-processing (Table 5)
├── eval_kshot_postprocess.py             # K-shot scaling with post-processing (Table 3)
├── eval_ablation_val.py                  # Lambda ablation on the validation set (Figure 3, λ selection)
├── eval_ablation_postprocess.py          # Lambda ablation on the test set
├── generate_lambda_figure.py             # Lambda ablation figure (Figure 3)
├── postprocess.py                        # Post-processing utilities
├── summarize_kshot.py                    # K-shot results parser
├── unet_model.py                         # UNet definition
├── data_loader_single.py                 # Dataset loader
├── utils.py
├── MedSAM_Inference.py                   # MedSAM inference utility
├── scripts/
│   ├── run_kshot.sh                      # K-shot experiment runner
│   ├── training/train_unet_baseline.py   # Baseline UNet (no MedSAM term)
│   ├── evaluation/eval_kshot.py          # K-shot evaluation
│   └── visualization/                    # Qualitative figure scripts
├── results/                              # Result files and figures
└── work_dir/MedSAM/medsam_vit_b.pth      # MedSAM checkpoint (download separately)
```

## Setup

```bash
conda create -n medsam_m1 python=3.9
conda activate medsam_m1

# PyTorch with CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

pip install opencv-python scikit-image albumentations matplotlib
pip install pandas tqdm scikit-learn pillow

# SAM (required for MedSAM)
pip install git+https://github.com/facebookresearch/segment-anything.git
```

MedSAM weights:

```bash
mkdir -p work_dir/MedSAM
wget https://zenodo.org/record/7966544/files/medsam_vit_b.pth -P work_dir/MedSAM/
```

## Data

| Dataset | Train | Val | Test | Source |
|---|---|---|---|---|
| ISIC2018 | 10 | 100 | 1,000 | https://challenge.isic-archive.com/data/ |
| PH2 | 10 | 95 | 95 | https://www.fc.up.pt/addi/ph2database.html |
| HAM10000 | 10 | – | 1,000 | https://doi.org/10.7910/DVN/DBW86T |

For HAM10000 the experiments use the mask-paired images in our processed collection. Split definitions and processed-mask provenance: [add link or folder].

Expected layout:

```
data/
├── isic2018/   sub_train/{images,masks}  sub_val/{images,masks}  sub_test/{images,masks}
├── ph2/        sub_train/{images,masks}  sub_val/{images,masks}  sub_test/{images,masks}
└── ham10000/   sub_train/{images,masks}  sub_test/{images,masks}
```

ISIC masks are named `gt_ISIC_*.png`; PH2 masks are named `*_lesion.bmp`.

## Training

### SP-FMR (run all three seeds)

```bash
conda activate medsam_m1

for SEED in 42 123 456; do
    python train_unet_with_medsam.py \
        --data_dir ./data/isic2018 \
        --medsam_checkpoint ./work_dir/MedSAM/medsam_vit_b.pth \
        --output_dir ./weights/isic_to_ph2 \
        --lambda_reg 0.01 \
        --epochs [match paper] \
        --batch_size 4 \
        --lr 1e-4 \
        --seed ${SEED} \
        --device cuda
done
```

| Setting | Value |
|---|---|
| Student | UNet, ResNet-34 encoder (ImageNet-pretrained) |
| Teacher | MedSAM ViT-B, frozen |
| Input | 256 × 256, intensity scaled to [0, 1] |
| Optimizer | AdamW, lr 1e-4, weight decay 1e-5 |
| Batch size | 4 |
| Early stopping | patience 15 epochs on validation Dice |
| λ | 0.01 (selected on validation) |
| Seeds | 42, 123, 456 |

### Baseline UNet (no MedSAM term)

```bash
python scripts/training/train_unet_baseline.py \
    --data_dir ./data/isic2018 \
    --output_dir ./weights/unet_baseline \
    --seed 42 \
    --device cuda
```

## Evaluation

| Paper item | Command | Output |
|---|---|---|
| Table 5 (cross-dataset) | `python eval_with_postprocess.py` | `results/postprocess_results.txt` |
| Table 3 (K-shot) | `python eval_kshot_postprocess.py` | `results/kshot_postprocess_results.txt` |
| Figure 3 (λ selection, validation) | `python eval_ablation_val.py` | `results/ablation_val_results.txt` |
| λ ablation, test set | `python eval_ablation_postprocess.py` | `results/ablation_postprocess_results.txt` |

### Lambda selection protocol

λ is selected on the validation set, and the test set is not used for hyperparameter selection. Validation includes the target-domain (PH2) validation subset, so selection is not fully target-agnostic (see Scope and limitations).

```bash
python eval_ablation_val.py          # λ = 0.01 gives the highest PH2 validation mIoU (0.814 ± 0.009)
python eval_with_postprocess.py      # report test results with the selected λ
```

## Post-processing

A largest-connected-component filter (8-connectivity) removes spurious isolated predictions:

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

[State here which methods receive post-processing in Table 1 and Figure 4. This must match the paper.]

## Figures

```bash
python generate_lambda_figure.py
# results/fig_lambda_ablation_postproc.pdf / .png

PYTHONPATH=/path/to/MedSAM python scripts/visualization/generate_qualitative.py
# results/qualitative/
```

Qualitative examples are selected, not random. [State the selection criterion used for Figure 4.]

## Citation

Citation details will be added after publication.

```bibtex
@article{afrin2026spfmr,
  title   = {Data-Efficient Domain Generalization for Skin Lesion Segmentation with a Frozen Foundation Model},
  author  = {Afrin, Samia and Chen, Zhe},
  journal = {Array},
  year    = {2026},
  note    = {in preparation}
}
```

## License and acknowledgements

Apache-2.0.

This work builds on [MedSAM](https://github.com/bowang-lab/MedSAM) (Ma et al., *Nature Communications*, 2024) and the Segment Anything Model. This research was supported by La Trobe University; computational resources were provided by the university's GPU cluster.
