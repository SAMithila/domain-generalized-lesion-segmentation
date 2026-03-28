import argparse
import torch
import numpy as np
from unet_model import UNet
from data_loader import isic_val_loader, val_loader, isic_test_loader, ph2_val_loader, ph2_test_loader
from skimage import io, transform
from sklearn.metrics import jaccard_score
import matplotlib.pyplot as plt
import os
from os.path import join
from segment_anything import sam_model_registry
from utils import generate_bounding_box
from torch.utils.data import ConcatDataset

# Metric computation
def compute_metrics(preds, labels, threshold=0.5):
    preds_bin = (preds >= threshold).astype(np.uint8)
    labels_bin = labels.astype(np.uint8)
    if np.sum(labels_bin) == 0 or np.sum(preds_bin) == 0:
        lesion_iou = 0.0
        lesion_dice = 0.0
    else:
        lesion_iou = jaccard_score(labels_bin.flatten(), preds_bin.flatten(), average='binary', pos_label=1)
        intersection = np.sum(preds_bin * labels_bin)
        pred_sum = np.sum(preds_bin)
        true_sum = np.sum(labels_bin)
        lesion_dice = (2 * intersection) / (pred_sum + true_sum) if (pred_sum + true_sum) > 0 else 0.0
    bg_iou = jaccard_score(labels_bin.flatten(), preds_bin.flatten(), average='binary', pos_label=0)
    miou = (lesion_iou + bg_iou) / 2
    return lesion_iou, miou, lesion_dice

# Visualization function
def visualize_result(image, unet_mask, medsam_mask, bbox, gt_mask, filename):
    image = np.clip(image, 0, 1)
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 4, 1)
    plt.imshow(image)
    plt.title("Input Image")
    plt.subplot(1, 4, 2)
    plt.imshow(unet_mask, cmap='gray')
    if bbox is not None:
        plt.gca().add_patch(plt.Rectangle((bbox[0], bbox[1]), bbox[2]-bbox[0], bbox[3]-bbox[1], edgecolor='r', facecolor='none'))
    plt.title("UNet Mask + Bbox")
    plt.subplot(1, 4, 3)
    plt.imshow(medsam_mask, cmap='gray')
    plt.title("MedSAM Refined Mask")
    plt.subplot(1, 4, 4)
    plt.imshow(gt_mask, cmap='gray')
    plt.title("Ground Truth")
    filename = os.path.splitext(filename)[0] + '.png'
    plt.savefig(filename, bbox_inches='tight', dpi=100)
    plt.close()

# MedSAM inference function
@torch.no_grad()
def medsam_inference(model, img_embed, box_1024, H, W, threshold=0.5):
    box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=img_embed.device)
    if len(box_torch.shape) == 1:
        box_torch = box_torch[None, :]  # (1,4)
    elif len(box_torch.shape) == 2 and box_torch.shape[0] == 1 and box_torch.shape[1] == 4:
        pass
    else:
        box_torch = box_torch[:4][None, :]
    box_torch = box_torch[:, None, :]  # (1,1,4)
    sparse_embeddings, dense_embeddings = model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )
    low_res_logits, _ = model.mask_decoder(
        image_embeddings=img_embed,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )
    low_res_pred = torch.sigmoid(low_res_logits)  # (1, 1, 256, 256)
    low_res_pred = torch.nn.functional.interpolate(
        low_res_pred,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )  # (1, 1, H, W)
    low_res_pred = low_res_pred.squeeze().cpu().numpy()  # (H, W)
    medsam_seg = (low_res_pred > threshold).astype(np.uint8)
    return medsam_seg

# Parse arguments
parser = argparse.ArgumentParser(description='Evaluate UNet -> MedSAM refinement pipeline.')
parser.add_argument('--unet_model_path', type=str, required=True, help='Path to UNet model weights')
parser.add_argument('--medsam_checkpoint', type=str, default='work_dir/MedSAM/medsam_vit_b.pth', help='Path to MedSAM checkpoint')
parser.add_argument('--output_dir', type=str, default='assets/pipeline_output/', help='Output directory for segmentations and visualizations')
parser.add_argument('--max_samples', type=int, default=10, help='Max samples to evaluate per set')
parser.add_argument('--device', type=str, default='cuda', help='Device for inference')
args = parser.parse_args()

# Set device
device = torch.device(args.device if (torch.cuda.is_available() or (args.device == 'mps' and torch.backends.mps.is_available())) else 'cpu')
print(f"Using device: {device}")

# Load UNet model
unet_model = UNet(n_channels=3, n_classes=1).to(device)
unet_model.load_state_dict(torch.load(args.unet_model_path, map_location=device))
unet_model.eval()

# Load MedSAM model
medsam_model = sam_model_registry["vit_b"](checkpoint=args.medsam_checkpoint).to(device)
medsam_model.image_encoder = medsam_model.image_encoder.to("cpu")
medsam_model.eval()

# Ensure output directory exists
os.makedirs(args.output_dir, exist_ok=True)
for dataset_name in ['ISIC2018 Validation', 'ISIC2018 Test', 'PH2 Validation', 'PH2 Test']:
    os.makedirs(join(args.output_dir, dataset_name.lower().replace(' ', '_')), exist_ok=True)

# Pipeline evaluation
def evaluate_pipeline(loader, name, max_samples=10):
    lesion_ious, mious, lesion_dices = [], [], []
    sample_count = 0
    for images, masks in loader:
        if sample_count >= max_samples:
            break
        images = images.to(device).float()  # [B, C, H, W]
        masks = masks.numpy().squeeze(1)  # [B, H, W]
        batch_size = images.shape[0]
        
        # Step 1: UNet inference
        with torch.no_grad():
            unet_outputs = unet_model(images)  # [B, 1, H, W] or tuple
            if isinstance(unet_outputs, tuple):
                unet_outputs = unet_outputs[0]  # Use main output
            unet_preds = torch.sigmoid(unet_outputs).cpu().numpy().squeeze(1)  # [B, H, W]
        
        for i in range(batch_size):
            if sample_count >= max_samples:
                break
            # Step 2: Generate bounding box from UNet mask
            bbox = generate_bounding_box(unet_preds[i])  # [x_min, y_min, x_max, y_max]
            
            # Step 3: Prepare image for MedSAM
            H_orig, W_orig = images[i].shape[1:3]  # [C, H, W] -> H, W
            img_np = images[i].cpu().permute(1, 2, 0).numpy()  # [H, W, C]
            img_1024 = transform.resize(img_np, (1024, 1024), order=3, preserve_range=True).astype(np.uint8)
            img_1024 = (img_1024 - img_1024.min()) / np.clip(img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None)
            img_1024_tensor = torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to("cpu")  # cpu for encoder  # [1, C, 1024, 1024]
            
            # Step 4: Scale bbox to 1024x1024
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                print(f"Invalid bbox for sample {sample_count+1}, using fixed box")
                bbox = [W_orig//10, H_orig//10, 9*W_orig//10, 9*H_orig//10]  # Fallback
            box_1024 = np.array(bbox) / np.array([W_orig, H_orig, W_orig, H_orig]) * 1024
            box_1024 = np.atleast_2d(box_1024)  # Ensure (1,4) shape
            
            # Step 5: MedSAM inference
            with torch.no_grad():
                image_embedding = medsam_model.image_encoder(img_1024_tensor).to(device)
            refined_mask = medsam_inference(medsam_model, image_embedding, box_1024, H_orig, W_orig, threshold=0.5)
            
            # Step 6: Get image filename from underlying dataset
            dataset_idx = 0
            sample_idx = sample_count
            if isinstance(loader.dataset, ConcatDataset):
                cumsum = loader.dataset.cumulative_sizes
                for j, size in enumerate(cumsum):
                    if sample_count < size:
                        dataset_idx = j
                        sample_idx = sample_count - (cumsum[j-1] if j > 0 else 0)
                        break
            else:
                sample_idx = sample_count
            img_name = loader.dataset.datasets[dataset_idx].images[sample_idx] if isinstance(loader.dataset, ConcatDataset) else loader.dataset.images[sample_idx]
            
            # Step 7: Save UNet mask
            unet_mask_norm = (unet_preds[i] - unet_preds[i].min()) / (unet_preds[i].max() - unet_preds[i].min() + 1e-8)  # Normalize to [0,1]
            io.imsave(join(args.output_dir, name.lower().replace(' ', '_'), f"unet_mask_{os.path.basename(img_name)}"),
                      (unet_mask_norm > 0.5).astype(np.uint8) * 255, check_contrast=False)
            
            # Step 8: Compute metrics
            lesion_iou, miou, lesion_dice = compute_metrics(refined_mask, masks[i])
            lesion_ious.append(lesion_iou)
            mious.append(miou)
            lesion_dices.append(lesion_dice)
            
            # Step 9: Save visualization
            vis_filename = join(args.output_dir, name.lower().replace(' ', '_'), f"vis_{os.path.basename(img_name)}")
            visualize_result(img_np, unet_preds[i], refined_mask, bbox, masks[i], vis_filename)
            
            sample_count += 1
        
    avg_lesion_iou = np.mean(lesion_ious) if lesion_ious else 0.0
    avg_miou = np.mean(mious) if mious else 0.0
    avg_lesion_dice = np.mean(lesion_dices) if lesion_dices else 0.0
    print(f'{name} ({sample_count} samples) - Avg Lesion IoU: {avg_lesion_iou:.4f}, Avg mIoU: {avg_miou:.4f}, Avg Lesion Dice: {avg_lesion_dice:.4f}')
    return avg_lesion_iou, avg_miou, avg_lesion_dice

# Run evaluation
print(f"Evaluating UNet -> MedSAM pipeline with UNet model {args.unet_model_path}...")
evaluate_pipeline(isic_val_loader, 'ISIC2018 Validation', max_samples=args.max_samples)
evaluate_pipeline(ph2_val_loader, 'PH2 Validation', max_samples=args.max_samples)
evaluate_pipeline(isic_test_loader, 'ISIC2018 Test', max_samples=args.max_samples)
evaluate_pipeline(ph2_test_loader, 'PH2 Test', max_samples=args.max_samples)