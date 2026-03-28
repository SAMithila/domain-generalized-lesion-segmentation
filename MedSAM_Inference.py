# -*- coding: utf-8 -*-
"""
usage example:
python MedSAM_Inference.py --image_dir images/ -o assets/ --device cuda
python MedSAM_Inference.py --image_dir data/isic2018/images/train/ --gt_path data/isic2018/ground_truth/train/ --split train -o assets/isic_train/ --device cuda
"""

# %% load environment
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures
import numpy as np
import matplotlib.pyplot as plt
import os
from os.path import join
import torch
from segment_anything import sam_model_registry
from skimage import io, transform, color, measure
from skimage.filters import threshold_otsu
from skimage.morphology import binary_erosion, binary_dilation, disk
import torch.nn.functional as F
import argparse
import glob

# Debugging output directory and backend
parser = argparse.ArgumentParser(description="Run inference on testing set based on MedSAM")
parser.add_argument(
    "--image_dir",
    type=str,
    default="images/",
    help="directory containing images",
)
parser.add_argument(
    "-o",
    "--seg_path",
    type=str,
    default="assets/",
    help="path to the segmentation folder",
)
parser.add_argument(
    "--gt_path",  # New argument
    type=str,
    default="ground_truth/",
    help="path to the ground truth folder",
)
parser.add_argument(
    "--split",
    type=str,
    default="train",
    choices=["train", "val", "test"],
    help="dataset split: train, val, or test",
)
parser.add_argument(
    "--device",
    type=str,
    default="cuda:0",
    help="device",
)
parser.add_argument(
    "-chk",
    "--checkpoint",
    type=str,
    default="work_dir/MedSAM/medsam_vit_b.pth",
    help="path to the trained model",
)
args = parser.parse_args()

print(f"Matplotlib backend: {matplotlib.get_backend()}")

# Visualization functions (unchanged)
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
    ax.add_patch(
        plt.Rectangle((x0, y0), w, h, edgecolor="blue", facecolor=(0, 0, 0, 0))
    )

def compute_center_box(image):
    """Compute a center-based bounding box for the lesion using HSV and Otsu."""
    # Convert to HSV
    hsv = color.rgb2hsv(image)
    # Mask for brown lesions (Hue: 0-0.1 or 0.9-1 for red-brown, Saturation >0.2, Value <0.8)
    lower_brown = np.array([0, 0.2, 0])
    upper_brown = np.array([0.1, 1, 0.8])
    mask_brown1 = np.logical_and.reduce((hsv[..., 0] >= lower_brown[0], hsv[..., 0] <= upper_brown[0],
                                         hsv[..., 1] >= lower_brown[1], hsv[..., 2] <= upper_brown[2]))
    lower_brown2 = np.array([0.9, 0.2, 0])
    upper_brown2 = np.array([1, 1, 0.8])
    mask_brown2 = np.logical_and.reduce((hsv[..., 0] >= lower_brown2[0], hsv[..., 0] <= upper_brown2[0],
                                         hsv[..., 1] >= lower_brown2[1], hsv[..., 2] <= upper_brown2[2]))
    lesion_mask = np.logical_or(mask_brown1, mask_brown2)
    
    # Apply Otsu on value channel for refinement
    value_channel = hsv[..., 2]
    thresh_value = threshold_otsu(value_channel[lesion_mask])
    lesion_mask[lesion_mask] = value_channel[lesion_mask] < thresh_value  # Darker areas
    
    # Morphological cleanup
    se = disk(3)  # Small structuring element
    lesion_mask = binary_erosion(lesion_mask, se)
    lesion_mask = binary_dilation(lesion_mask, se)
    
    # Find largest connected component
    labeled = measure.label(lesion_mask)
    regions = measure.regionprops(labeled)
    if not regions:
        # Fallback: Use image center with default size
        H, W = image.shape[:2]
        cx, cy = W // 2, H // 2
        box_size = min(H, W) // 5  # 20% of min dimension
    else:
        largest = max(regions, key=lambda r: r.area)
        cy, cx = largest.centroid  # Center of largest lesion
        box_size = int(np.sqrt(largest.area) * 2)  # Approximate diameter, scaled

    # Create box: [x1, y1, x2, y2], clipped to image
    half_size = box_size // 2
    x1 = max(0, int(cx - half_size))
    y1 = max(0, int(cy - half_size))
    x2 = min(image.shape[1], int(cx + half_size))
    y2 = min(image.shape[0], int(cy + half_size))
    
    # Debug: Save thresholded mask
    io.imsave("thresh_debug.jpg", lesion_mask.astype(np.uint8) * 255)
    
    return np.array([[x1, y1, x2, y2]])

@torch.no_grad()
def medsam_inference(medsam_model, img_embed, box_1024, H, W, threshold=0.5):
    box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=img_embed.device)
    if len(box_torch.shape) == 2:
        box_torch = box_torch[:, None, :]  # (B, 1, 4)

    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )
    low_res_logits, _ = medsam_model.mask_decoder(
        image_embeddings=img_embed,
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )

    low_res_pred = torch.sigmoid(low_res_logits)  # (1, 1, 256, 256)
    low_res_pred = F.interpolate(
        low_res_pred,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )  # (1, 1, H, W)
    low_res_pred = low_res_pred.squeeze().cpu().numpy()  # (H, W)
    medsam_seg = (low_res_pred > threshold).astype(np.uint8)
    return medsam_seg

def compute_iou(pred_mask, gt_mask):
    """
    Compute the Intersection over Union (IoU) between predicted and ground truth masks.
    Args:
        pred_mask (np.ndarray): Predicted binary mask (0s and 1s).
        gt_mask (np.ndarray): Ground truth binary mask (0s and 1s).
    Returns:
        float: IoU score.
    """
    assert pred_mask.shape == gt_mask.shape, "Masks must have the same shape"
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 0.0  # Handle case where both masks are empty
    iou = intersection / union
    return iou

def compute_dice(pred_mask, gt_mask):
    """
    Compute the Dice coefficient between predicted and ground truth masks.
    Args:
        pred_mask (np.ndarray): Predicted binary mask (0s and 1s).
        gt_mask (np.ndarray): Ground truth binary mask (0s and 1s).
    Returns:
        float: Dice coefficient.
    """
    assert pred_mask.shape == gt_mask.shape, "Masks must have the same shape"
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    pred_sum = pred_mask.sum()
    gt_sum = gt_mask.sum()
    if (pred_sum + gt_sum) == 0:
        return 0.0  # Handle case where both masks are empty
    dice = (2.0 * intersection) / (pred_sum + gt_sum)
    return dice

# %% load model and image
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
# Only create gt_path if it’s provided (avoid creating empty dirs for val/test)
if args.gt_path and not os.path.exists(args.gt_path):
    os.makedirs(args.gt_path, exist_ok=True)

# Dynamically adjust paths based on split
if args.split == "train":
    default_image_dir = "data/isic2018/images/train/"
    default_gt_path = "data/isic2018/ground_truth/train/"
elif args.split == "val":
    default_image_dir = "data/isic2018/images/val/"
    default_gt_path = "data/isic2018/ground_truth/val/"
else:  # test
    default_image_dir = "data/isic2018/images/test/"
    default_gt_path = "data/isic2018/ground_truth/test/"

# Override defaults with command-line args if provided
args.image_dir = args.image_dir if args.image_dir != "images/" else default_image_dir
args.gt_path = args.gt_path if args.gt_path != "ground_truth/" else default_gt_path

# Process all images in the directory
image_files = glob.glob(os.path.join(args.image_dir, "*.[jp][pn]g"))
if not image_files:
    raise ValueError(f"No images found in {args.image_dir}")

# New: Check dimensions of all images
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

# Optionally, check ground truth dimensions
gt_files = glob.glob(os.path.join(args.gt_path, "*.png"))
if gt_files:
    gt_dimensions = []
    for gt_path in gt_files:
        gt_mask = io.imread(gt_path)
        gt_H, gt_W = gt_mask.shape[:2]  # Grayscale or RGB, take first two dims
        gt_dimensions.append((gt_H, gt_W))
    if set(gt_dimensions) != unique_dims:
        print(f"Warning: Ground truth masks have dimensions {set(gt_dimensions)} "
              f"which differ from images {unique_dims}")

ious = []
dices = []  # New: Store Dice scores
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
            img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
        ).astype(np.uint8)
        img_1024 = (img_1024 - img_1024.min()) / np.clip(
            img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None
        )  # normalize to [0, 1]
        img_1024_tensor = (
            torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)
        )

        # Use fixed box instead of computing per image
        box_np = np.array([[W//4, H//4, 3*W//4, 3*H//4]])  # Quarter to three-quarter of image
        # Clip the fixed box to current image dimensions to avoid out-of-bounds
        box_np[0][0] = max(0, box_np[0][0])
        box_np[0][1] = max(0, box_np[0][1])
        box_np[0][2] = min(W, box_np[0][2])
        box_np[0][3] = min(H, box_np[0][3])
        print(f"Using fixed bounding box for {img_path}: {box_np}")

        # Scale to 1024x1024
        box_1024 = box_np / np.array([W, H, W, H]) * 1024

        # Run inference
        with torch.no_grad():
            image_embedding = medsam_model.image_encoder(img_1024_tensor)
        medsam_seg = medsam_inference(medsam_model, image_embedding, box_1024, H, W)

        # Load ground truth
        base_name = os.path.basename(img_path).replace('.jpg', '').replace('.png', '')
        gt_path = os.path.join(args.gt_path, f'gt_{base_name}.png')
        if not os.path.exists(gt_path):
            print(f"Ground truth not found for {img_path}: {gt_path}. Skipping IoU and Dice.")
            continue
        
        gt_mask = io.imread(gt_path)
        if len(gt_mask.shape) > 2:
            gt_mask = gt_mask[:, :, 0]  # Assume grayscale if RGB
        gt_mask = (gt_mask > 0).astype(np.uint8)  # Binarize

        # Ensure GT mask matches image dimensions
        if gt_mask.shape != (H, W):
            print(f"Resizing GT mask for {img_path} from {gt_mask.shape} to {(H, W)}")
            gt_mask = transform.resize(gt_mask, (H, W), order=0, preserve_range=True).astype(np.uint8)

        # Compute IoU and Dice
        iou = compute_iou(medsam_seg, gt_mask)
        dice = compute_dice(medsam_seg, gt_mask)
        ious.append(iou)
        dices.append(dice)
        print(f"IoU for {img_path}: {iou:.4f}, Dice: {dice:.4f}")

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
            ax[1].set_title(f"MedSAM Segmentation (IoU: {iou:.4f}, Dice: {dice:.4f})")
            
            vis_filename = join(args.seg_path, "vis_" + os.path.basename(img_path))
            try:
                plt.savefig(vis_filename, bbox_inches='tight', dpi=100)
                print(f"Saved visualization to {vis_filename}")
            except Exception as save_error:
                print(f"Failed to save visualization to {vis_filename}: {save_error}")
            finally:
                plt.close(fig)
        except Exception as vis_error:
            print(f"Error during visualization for {img_path}: {vis_error}")
            plt.close(fig)

    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        continue

# Compute mIoU and mDice
if ious:
    miou = np.mean(ious)
    mdice = np.mean(dices)
    print(f"Mean IoU (mIoU) across {len(ious)} images: {miou:.4f}")
    print(f"Mean Dice (mDice) across {len(dices)} images: {mdice:.4f}")
else:
    print("No IoUs or Dice scores computed; check ground truth availability.")