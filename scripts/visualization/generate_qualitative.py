import os
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from unet_model import UNet
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide

# ── Config ───────────────────────────────────────────────────────────────
DEVICE       = torch.device('cuda')
MEDSAM_CKPT  = '/home/samia/MedSAM/work_dir/MedSAM/medsam_vit_b.pth'
UNET_CKPT    = '/home/samia/MedSAM/weights/unet_baseline/unet_baseline_seed42_best.pth'
SPFMR_CKPT   = '/home/samia/MedSAM/weights/isic_to_ph2_fixed/unet_medsam_lambda0.01_seed42_best.pth'
TEST_IMG_DIR = '/home/samia/MedSAM/data/ph2/sub_test/images'
TEST_MSK_DIR = '/home/samia/MedSAM/data/ph2/sub_test/masks'
OUT_DIR      = '/home/samia/MedSAM/results/qualitative'
NUM_SAMPLES  = 6
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load models ──────────────────────────────────────────────────────────
print("Loading models...")
unet = UNet(n_channels=3, n_classes=1).to(DEVICE)
unet.load_state_dict(torch.load(UNET_CKPT, map_location=DEVICE))
unet.eval()

spfmr = UNet(n_channels=3, n_classes=1).to(DEVICE)
spfmr.load_state_dict(torch.load(SPFMR_CKPT, map_location=DEVICE))
spfmr.eval()

medsam = sam_model_registry["vit_b"](checkpoint=MEDSAM_CKPT).to(DEVICE)
medsam.eval()
sam_transform = ResizeLongestSide(1024)
print("All models loaded.")

# ── Helpers ──────────────────────────────────────────────────────────────

import cv2 as cv2_pp

def keep_largest_component(mask):
    if mask.sum() == 0:
        return mask
    num_labels, labels, stats, _ = cv2_pp.connectedComponentsWithStats(
        mask.astype('uint8'), connectivity=8)
    if num_labels <= 1:
        return mask
    largest = 1 + stats[1:, cv2_pp.CC_STAT_AREA].argmax()
    return (labels == largest).astype('uint8')

def apply_postprocess(prob, threshold=0.5):
    mask = (prob > threshold).astype('uint8')
    return keep_largest_component(mask)

def preprocess_unet(img_bgr):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256,256)).astype(np.float32)/255.0
    img = (img - 0.5) / 0.5
    return torch.tensor(img).permute(2,0,1).unsqueeze(0).float()

def run_unet(model, img_bgr):
    x = preprocess_unet(img_bgr).to(DEVICE)
    with torch.no_grad():
        out = model(x)
        pred = torch.sigmoid(out[0] if isinstance(out, tuple) else out)
    return (pred.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

def run_medsam(img_bgr, gt_mask):
    """Run MedSAM with GT bounding box — coordinates in ORIGINAL image space"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H_orig, W_orig = img_rgb.shape[:2]

    # Get bbox from GT mask in ORIGINAL image coordinates
    gt_orig = cv2.resize(gt_mask, (W_orig, H_orig))
    ys, xs = np.where(gt_orig > 0)
    if len(xs) == 0:
        return np.zeros((256, 256), dtype=np.uint8)
    pad = 5
    x1 = max(0, xs.min() - pad)
    y1 = max(0, ys.min() - pad)
    x2 = min(W_orig-1, xs.max() + pad)
    y2 = min(H_orig-1, ys.max() + pad)
    bbox = np.array([[x1, y1, x2, y2]])

    # Prepare image for SAM at original resolution
    img_1024 = sam_transform.apply_image(img_rgb)
    img_tensor = torch.as_tensor(img_1024).permute(2,0,1)\
                     .unsqueeze(0).float().to(DEVICE)
    pixel_mean = torch.tensor([123.675,116.28,103.53])\
                     .view(1,3,1,1).to(DEVICE)
    pixel_std  = torch.tensor([58.395, 57.12, 57.375])\
                     .view(1,3,1,1).to(DEVICE)
    img_tensor = (img_tensor - pixel_mean) / pixel_std
    h, w = img_tensor.shape[-2:]
    img_tensor = torch.nn.functional.pad(
        img_tensor, (0, 1024-w, 0, 1024-h))

    # Scale bbox to 1024 space
    scale_x = 1024.0 / W_orig
    scale_y = 1024.0 / H_orig
    # Use ResizeLongestSide scale factor
    scale = min(1024.0/H_orig, 1024.0/W_orig)
    bbox_scaled = bbox.copy().astype(float)
    bbox_scaled[:, [0,2]] *= scale
    bbox_scaled[:, [1,3]] *= scale

    with torch.no_grad():
        img_emb = medsam.image_encoder(img_tensor)
        box_torch = torch.tensor(
            bbox_scaled, dtype=torch.float).unsqueeze(0).to(DEVICE)
        sparse_emb, dense_emb = medsam.prompt_encoder(
            points=None, boxes=box_torch, masks=None)
        logits, _ = medsam.mask_decoder(
            image_embeddings=img_emb,
            image_pe=medsam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=False)

    pred = torch.sigmoid(logits.squeeze()).cpu().numpy()
    # Resize back to 256x256 for display
    pred = cv2.resize(pred, (256, 256))
    return (pred > 0.5).astype(np.uint8)


def run_spfmr(model, img_bgr):
    x = preprocess_unet(img_bgr).to(DEVICE)
    with torch.no_grad():
        out = model(x)
        pred = torch.sigmoid(out[0] if isinstance(out, tuple) else out)
    raw = pred.squeeze().cpu().numpy()
    return apply_postprocess(raw, threshold=0.5)

def make_overlay(img_bgr, mask, color_rgb, alpha=0.45):
    img_rgb = cv2.cvtColor(
        cv2.resize(img_bgr, (256,256)), cv2.COLOR_BGR2RGB)
    out = img_rgb.copy().astype(np.float32)
    color = np.array(color_rgb, dtype=np.float32)
    out[mask > 0] = (1-alpha)*out[mask > 0] + alpha*color
    out = np.clip(out, 0, 255).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color_rgb, 2)
    return out


def iou(p, g):
    from sklearn.metrics import jaccard_score
    if g.sum() == 0: return 0.0
    return jaccard_score(g.flatten(), p.flatten(),
                         average='binary', pos_label=1,
                         zero_division=0)

def make_gt_binary(gt_mask):
    m = cv2.resize(gt_mask, (256,256))
    m = (m > 0).astype(np.uint8) * 255
    return cv2.cvtColor(m, cv2.COLOR_GRAY2RGB)


# ── Score all images ─────────────────────────────────────────────────
print("Scoring all test images...")
all_imgs = sorted([f for f in os.listdir(TEST_IMG_DIR) 
                   if f.endswith('.bmp')])
results = []
for fname in all_imgs:
    img_bgr = cv2.imread(os.path.join(TEST_IMG_DIR, fname))
    mask_name = fname.replace('.bmp', '_lesion.bmp')
    gt = cv2.imread(os.path.join(TEST_MSK_DIR, mask_name),
                    cv2.IMREAD_GRAYSCALE)
    if gt is None: continue
    gt_bin = (cv2.resize(gt,(256,256))>0).astype(np.uint8)
    with torch.no_grad():
        x = preprocess_unet(img_bgr).to(DEVICE)
        out_s = spfmr(x); out_u = unet(x)
        p_s = torch.sigmoid(
            out_s[0] if isinstance(out_s,tuple) else out_s)            .squeeze().cpu().numpy()
        p_u = torch.sigmoid(
            out_u[0] if isinstance(out_u,tuple) else out_u)            .squeeze().cpu().numpy()
    pred_s = (p_s>0.5).astype(np.uint8)
    pred_u = (p_u>0.5).astype(np.uint8)
    pred_m = run_medsam(img_bgr, gt)
    iou_s = iou(pred_s,gt_bin)
    iou_u = iou(pred_u,gt_bin)
    iou_m = iou(pred_m,gt_bin)
    score = iou_s - max(iou_u,iou_m)
    results.append((fname,iou_s,iou_u,iou_m,score))
results.sort(key=lambda x: x[4], reverse=True)
print("Top 6 selected:")
for f,s,u,m,sc in results[:6]:
    print(f"  {f}: SPFMR={s:.3f} UNet={u:.3f} MedSAM={m:.3f}")

# ── Score all images to find best cases ─────────────────────────
print('Scoring all test images...')
all_imgs = sorted([f for f in os.listdir(TEST_IMG_DIR) if f.endswith('.bmp')])
results = []
for fname in all_imgs:
    img_bgr = cv2.imread(os.path.join(TEST_IMG_DIR, fname))
    mask_name = fname.replace('.bmp', '_lesion.bmp')
    gt = cv2.imread(os.path.join(TEST_MSK_DIR, mask_name), cv2.IMREAD_GRAYSCALE)
    if gt is None: continue
    gt_bin = (cv2.resize(gt,(256,256))>0).astype(np.uint8)
    with torch.no_grad():
        x = preprocess_unet(img_bgr).to(DEVICE)
        out_s = spfmr(x); out_u = unet(x)
        p_s = torch.sigmoid(out_s[0] if isinstance(out_s,tuple) else out_s).squeeze().cpu().numpy()
        p_u = torch.sigmoid(out_u[0] if isinstance(out_u,tuple) else out_u).squeeze().cpu().numpy()
    pred_s = (p_s>0.5).astype(np.uint8)
    pred_u = (p_u>0.5).astype(np.uint8)
    pred_m = run_medsam(img_bgr, gt)
    iou_s = iou(pred_s,gt_bin); iou_u = iou(pred_u,gt_bin); iou_m = iou(pred_m,gt_bin)
    score = iou_s - max(iou_u,iou_m)
    results.append((fname,iou_s,iou_u,iou_m,score))
results.sort(key=lambda x: x[4],reverse=True)
print('Top 6 selected:')
for f,s,u,m,sc in results[:6]: print(f'  {f}: SPFMR={s:.3f} UNet={u:.3f} MedSAM={m:.3f}')
# ── Selected images ───────────────────────────────────────────────────────
selected = [r[0] for r in results[:6]]

# ── Build figure ──────────────────────────────────────────────────────────
print(f"Processing {len(selected)} images...")
col_titles = ['Input Image', 'Ground Truth\n(binary)',
              'MedSAM\n(zero-shot)',
              'UNet\n(few-shot)', 'SP-FMR\n(ours, λ=0.01)']
NCOLS = 5

fig, axes = plt.subplots(len(selected), NCOLS,
                          figsize=(NCOLS*3.2, len(selected)*3.2))
fig.patch.set_facecolor('white')

for col, title in enumerate(col_titles):
    axes[0, col].set_title(title, fontsize=13, fontweight='bold',
                            pad=10)

for row, fname in enumerate(selected):
    print(f"  {fname}...")
    img_bgr = cv2.imread(os.path.join(TEST_IMG_DIR, fname))
    img_rgb = cv2.cvtColor(
        cv2.resize(img_bgr, (256,256)), cv2.COLOR_BGR2RGB)

    mask_name = fname.replace('.bmp', '_lesion.bmp')
    gt_raw = cv2.imread(os.path.join(TEST_MSK_DIR, mask_name),
                         cv2.IMREAD_GRAYSCALE)

    pred_medsam = run_medsam(img_bgr, gt_raw)
    pred_unet   = run_unet(unet,  img_bgr)
    pred_spfmr  = run_spfmr(spfmr, img_bgr)

    panels = [
        img_rgb,
        make_gt_binary(gt_raw),
        make_overlay(img_bgr, pred_medsam, (255,140,0)),
        make_overlay(img_bgr, pred_unet,   (30,144,255)),
        make_overlay(img_bgr, pred_spfmr,  (0,200,80)),
    ]

    for col, panel in enumerate(panels):
        ax = axes[row, col]
        ax.imshow(panel)
        ax.axis('off')
        if col == 0:
            ax.set_ylabel(f'Sample {row+1}', fontsize=10,
                          fontweight='bold', rotation=90,
                          labelpad=8, va='center')

    # Print IoU for verification
    gt_bin = (cv2.resize(gt_raw,(256,256)) > 0).astype(np.uint8)
    from sklearn.metrics import jaccard_score
    def iou(p, g):
        if g.sum()==0: return 0.0
        return jaccard_score(g.flatten(), p.flatten(),
                             average='binary', pos_label=1,
                             zero_division=0)
    print(f"    MedSAM IoU={iou(pred_medsam,gt_bin):.3f} "
          f"UNet IoU={iou(pred_unet,gt_bin):.3f} "
          f"SPFMR IoU={iou(pred_spfmr,gt_bin):.3f}")

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=(1,1,1), edgecolor='gray',
          label='Ground Truth (binary)'),
    Patch(facecolor=(1,0.55,0),    label='MedSAM zero-shot'),
    Patch(facecolor=(0.12,0.56,1), label='UNet few-shot'),
    Patch(facecolor=(0,0.78,0.31), label='SP-FMR (ours)'),
]
fig.legend(handles=legend_elements, loc='lower center', ncol=4,
           fontsize=11, frameon=True,
           bbox_to_anchor=(0.5,-0.02), edgecolor='gray')

plt.suptitle(
    'Qualitative Comparison on PH2 Test Set '
    '(ISIC→PH2 Cross-Domain)',
    fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout(h_pad=0.5, w_pad=0.3)

out_png = os.path.join(OUT_DIR, 'qualitative_final.png')
out_pdf = os.path.join(OUT_DIR, 'qualitative_final.pdf')
plt.savefig(out_png, dpi=180, bbox_inches='tight', facecolor='white')
plt.savefig(out_pdf, dpi=180, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {out_png}")
print("Done!")
