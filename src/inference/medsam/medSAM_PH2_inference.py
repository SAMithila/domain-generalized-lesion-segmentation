"""
usage example:
python MedSAM_PH2_Inference.py --image_dir /home/samia/MedSAM/data/ph2/sub_test/images/ --gt_path /home/samia/MedSAM/data/ph2/sub_test/masks/ --split test -o /home/samia/MedSAM/assets/ph2_output/ --device cuda
"""
# -*- coding: utf-8 -*-
import glob
import argparse
import torch.nn.functional as F
from skimage.morphology import binary_erosion, binary_dilation, disk
from skimage.filters import threshold_otsu
from skimage import io, transform, color, measure
from segment_anything import sam_model_registry
import torch
from os.path import join
import os
import matplotlib.pyplot as plt
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures

# Argument parsing
parser = argparse.ArgumentParser(
    description="Run inference on PH2 dataset based on MedSAM")
parser.add_argument("--image_dir", type=str, default="images/ph2/",
                    help="directory containing PH2 images")
parser.add_argument("-o", "--seg_path", type=str,
                    default="assets/ph2_output/", help="path to the segmentation folder")
parser.add_argument("--gt_path", type=str, default="ground_truth/ph2/",
                    help="path to the ground truth folder")
parser.add_argument("--split", type=str, default="test",
                    choices=["train", "val", "test"], help="dataset split: train, val, or test")
parser.add_argument("--device", type=str, default="cuda:0", help="device")
parser.add_argument("-chk", "--checkpoint", type=str,
                    default="work_dir/MedSAM/medsam_vit_b.pth", help="path to the trained model")
args = parser.parse_args()

print(f"Matplotlib backend: {matplotlib.get_backend()}")

# Visualization functions


def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([251 / 255, 252 / 255, 30 / 255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h,
                 edgecolor="blue", facecolor=(0, 0, 0, 0)))


def compute_center_box(image, image_path):
    hsv = color.rgb2hsv(image)
    lower_brown = np.array([0, 0.1, 0])
    upper_brown = np.array([0.15, 1, 0.9])
    mask_brown1 = np.logical_and.reduce((hsv[..., 0] >= lower_brown[0], hsv[..., 0] <= upper_brown[0],
                                         hsv[..., 1] >= lower_brown[1], hsv[..., 2] <= upper_brown[2]))
    lower_brown2 = np.array([0.85, 0.1, 0])
    upper_brown2 = np.array([1, 1, 0.9])
    mask_brown2 = np.logical_and.reduce((hsv[..., 0] >= lower_brown2[0], hsv[..., 0] <= upper_brown2[0],
                                         hsv[..., 1] >= lower_brown2[1], hsv[..., 2] <= upper_brown2[2]))
    lesion_mask = np.logical_or(mask_brown1, mask_brown2)

    value_channel = hsv[..., 2]
    thresh_value = threshold_otsu(value_channel[lesion_mask])
    lesion_mask[lesion_mask] = value_channel[lesion_mask] < thresh_value

    se = disk(3)
    lesion_mask = binary_erosion(lesion_mask, se)
    lesion_mask = binary_dilation(lesion_mask, se)

    labeled = measure.label(lesion_mask)
    regions = measure.regionprops(labeled)

    if not regions:
        H, W = image.shape[:2]
        cx, cy = W // 2, H // 2
        box_size = min(H, W) // 3
        print(
            f"No valid regions for {image_path}, using center fallback: [{cx}, {cy}], size: {box_size}")
    else:
        largest = max(regions, key=lambda r: r.area)
        if largest.area < 1000:
            H, W = image.shape[:2]
            cx, cy = W // 2, H // 2
            box_size = min(H, W) // 3
            print(
                f"Low area ({largest.area}) for {image_path}, using center fallback: [{cx}, {cy}], size: {box_size}")
        else:
            cy, cx = largest.centroid
            box_size = int(np.sqrt(largest.area) * 2)

    half_size = box_size // 2
    x1 = max(0, int(cx - half_size))
    y1 = max(0, int(cy - half_size))
    x2 = min(image.shape[1], int(cx + half_size))
    y2 = min(image.shape[0], int(cy + half_size))

    debug_filename = f"thresh_debug_{os.path.basename(image_path).replace('.bmp', '')}.jpg"
    io.imsave(debug_filename, lesion_mask.astype(np.uint8) * 255)

    return np.array([[x1, y1, x2, y2]])


@torch.no_grad()
def medsam_inference(medsam_model, img_embed, box_1024, H, W, threshold=0.4):
    box_torch = torch.as_tensor(
        box_1024, dtype=torch.float, device=img_embed.device)
    if len(box_torch.shape) == 2:
        box_torch = box_torch[:, None, :]  # (B, 1, 4)
    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=None, boxes=box_torch, masks=None)
    low_res_logits, _ = medsam_model.mask_decoder(
        image_embeddings=img_embed,
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )
    low_res_pred = torch.sigmoid(low_res_logits)  # (1, 1, 256, 256)
    low_res_pred = F.interpolate(low_res_pred, size=(
        H, W), mode="bilinear", align_corners=False)  # (1, 1, H, W)
    low_res_pred = low_res_pred.squeeze().cpu().numpy()  # (H, W)
    medsam_seg = (low_res_pred > threshold).astype(np.uint8)
    return medsam_seg


def compute_metrics(pred_mask, gt_mask):
    pred_mask = (pred_mask > 0.4).astype(np.uint8)
    gt_mask = (gt_mask > 0).astype(np.uint8)
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    lesion_iou = intersection / union if union > 0 else 0.0
    intersection_bg = np.logical_and(1 - pred_mask, 1 - gt_mask).sum()
    union_bg = np.logical_or(1 - pred_mask, 1 - gt_mask).sum()
    bg_iou = intersection_bg / union_bg if union_bg > 0 else 0.0
    miou = (lesion_iou + bg_iou) / 2
    pred_sum = pred_mask.sum()
    gt_sum = gt_mask.sum()
    dice = (2.0 * intersection) / (pred_sum +
                                   gt_sum) if (pred_sum + gt_sum) > 0 else 0.0
    return lesion_iou, miou, dice


# Load model
device = args.device
try:
    medsam_model = sam_model_registry["vit_b"](checkpoint=args.checkpoint)
    medsam_model = medsam_model.to(device)
    medsam_model.eval()
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# Ensure output directory exists
os.makedirs(args.seg_path, exist_ok=True)
if args.gt_path and not os.path.exists(args.gt_path):
    os.makedirs(args.gt_path, exist_ok=True)

# Process all images in the directory
image_files = glob.glob(os.path.join(args.image_dir, "*.bmp"))
if not image_files:
    raise ValueError(f"No images found in {args.image_dir}")

# Check dimensions of all images
dimensions = []
for img_path in image_files:
    img_np = io.imread(img_path)
    if len(img_np.shape) == 2:
        img_np = np.repeat(img_np[:, :, None], 3, axis=-1)
    H, W, _ = img_np.shape
    dimensions.append((H, W))

# Verify if all images have the same dimensions
unique_dims = set(dimensions)
if len(unique_dims) > 1:
    print(f"Warning: Images have different dimensions: {unique_dims}")
else:
    print(f"All images have the same dimensions: {unique_dims.pop()}")

# Check ground truth dimensions
gt_files = glob.glob(os.path.join(args.gt_path, "*_lesion.bmp"))
if gt_files:
    gt_dimensions = []
    for gt_path in gt_files:
        gt_mask = io.imread(gt_path)
        gt_H, gt_W = gt_mask.shape[:2]
        gt_dimensions.append((gt_H, gt_W))
    if set(gt_dimensions) != unique_dims:
        print(
            f"Warning: Ground truth masks have dimensions {set(gt_dimensions)} which differ from images {unique_dims}")

# Process images
ious, mious, dices = [], [], []
for img_path in image_files:
    try:
        # Load and preprocess image
        img_np = io.imread(img_path)
        if len(img_np.shape) == 2:
            img_3c = np.repeat(img_np[:, :, None], 3, axis=-1)
        else:
            img_3c = img_np
        H, W, _ = img_3c.shape

        # Image preprocessing
        img_1024 = transform.resize(
            img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
        img_1024 = (img_1024 - img_1024.min()) / \
            np.clip(img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None)
        img_1024_tensor = torch.tensor(img_1024).float().permute(
            2, 0, 1).unsqueeze(0).to(device)

        # Compute bounding box
        box_np = compute_center_box(img_3c, img_path)
        box_1024 = box_np / np.array([W, H, W, H]) * 1024

        # Run inference
        with torch.no_grad():
            image_embedding = medsam_model.image_encoder(img_1024_tensor)
        medsam_seg = medsam_inference(
            medsam_model, image_embedding, box_1024, H, W)

        # Load ground truth
        base_name = os.path.basename(img_path).replace('.bmp', '')
        gt_path = os.path.join(args.gt_path, f'{base_name}_lesion.bmp')
        if not os.path.exists(gt_path):
            print(
                f"Ground truth not found for {img_path}: {gt_path}. Skipping metrics.")
            continue

        gt_mask = io.imread(gt_path)
        if len(gt_mask.shape) > 2:
            gt_mask = gt_mask[:, :, 0]
        gt_mask = (gt_mask > 0).astype(np.uint8)

        if gt_mask.shape != (H, W):
            print(
                f"Resizing GT mask for {img_path} from {gt_mask.shape} to {(H, W)}")
            gt_mask = transform.resize(
                gt_mask, (H, W), order=0, preserve_range=True).astype(np.uint8)

        # Compute metrics
        lesion_iou, miou, dice = compute_metrics(medsam_seg, gt_mask)
        ious.append(lesion_iou)
        mious.append(miou)
        dices.append(dice)
        print(
            f"IoU for {img_path}: {lesion_iou:.4f}, mIoU: {miou:.4f}, Dice: {dice:.4f}")

        # Save segmentation result
        seg_filename = join(args.seg_path, "seg_" + os.path.basename(img_path))
        io.imsave(seg_filename, medsam_seg, check_contrast=False)
        print(f"Saved segmentation to {seg_filename}")

        # Visualization
        try:
            fig, ax = plt.subplots(1, 2, figsize=(10, 5))
            ax[0].imshow(img_3c)
            show_box(box_np[0], ax[0])
            ax[0].set_title("Input Image and Bounding Box")
            ax[1].imshow(img_3c)
            show_mask(medsam_seg, ax[1])
            show_box(box_np[0], ax[1])
            ax[1].set_title(
                f"MedSAM Segmentation (IoU: {lesion_iou:.4f}, Dice: {dice:.4f})")
            vis_filename = join(
                args.seg_path, "vis_" + os.path.basename(img_path).replace('.bmp', '.png'))
            plt.savefig(vis_filename, bbox_inches='tight', dpi=100)
            print(f"Saved visualization to {vis_filename}")
            plt.close(fig)
        except Exception as vis_error:
            print(f"Error during visualization for {img_path}: {vis_error}")
            plt.close(fig)

    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        continue

# Compute and print average metrics
if ious:
    print(f"Mean Lesion IoU across {len(ious)} images: {np.mean(ious):.4f}")
    print(f"Mean IoU (mIoU) across {len(mious)} images: {np.mean(mious):.4f}")
    print(
        f"Mean Dice (mDice) across {len(dices)} images: {np.mean(dices):.4f}")
else:
    print("No metrics computed; check ground truth availability.")
