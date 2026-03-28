import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import random
from unet_model import UNet
from data_loader_single import get_loaders
from segment_anything import sam_model_registry
from torch.optim.lr_scheduler import ReduceLROnPlateau
from skimage import io

# Set seed for reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Loss functions
def dice_loss(pred, target, smooth=1e-5):
    pred = torch.sigmoid(pred)
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    intersection = (pred * target).sum()
    return 1 - ((2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth))

def combined_loss(pred, target):
    bce = F.binary_cross_entropy_with_logits(pred, target)
    dice = dice_loss(pred, target)
    return bce + dice

def reg_loss(unet_feats, medsam_feats, projection=None):
    # Project UNet features (1024 channels) to MedSAM feature space (256 channels)
    if projection is None:
        projection = nn.Conv2d(1024, 256, kernel_size=1).to(unet_feats.device)
    unet_feats = projection(unet_feats)
    # Interpolate to match MedSAM feature spatial size (64x64)
    unet_feats = F.interpolate(unet_feats, size=medsam_feats.shape[2:], mode='bilinear', align_corners=False)
    return F.mse_loss(unet_feats, medsam_feats)

# Training and validation
def train_epoch(model, medsam, loader, optimizer, criterion, lambda_reg, device, epoch):
    model.train()
    medsam.eval()
    total_loss = 0.0
    projection = nn.Conv2d(1024, 256, kernel_size=1).to(device)
    projection.eval()
    for i, (images, masks) in enumerate(loader):
        images, masks = images.to(device), masks.to(device)
        images_medsam = F.interpolate(images.cpu(), size=(1024, 1024), mode='bilinear', align_corners=False)
        optimizer.zero_grad()
        preds, unet_feats = model(images)  # preds: [B, 1, 256, 256], unet_feats: [B, 1024, 16, 16]
        with torch.no_grad():
            medsam_feats = medsam.image_encoder(images_medsam)  # [B, 256, 64, 64]
        seg_loss = criterion(preds, masks)
        r_loss = reg_loss(unet_feats, medsam_feats.to(device), projection)
        loss = seg_loss + lambda_reg * r_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if i == 0:
            pred_mask = torch.sigmoid(preds[0]).detach().cpu().numpy().squeeze()
            io.imsave(f"train_pred_epoch{epoch}.png", (pred_mask > 0.5).astype(np.uint8) * 255)
    return total_loss / len(loader)

def validate(model, medsam, loader, criterion, lambda_reg, device, epoch):
    model.eval()
    medsam.eval()
    total_loss = 0.0
    batch_losses = []
    projection = nn.Conv2d(1024, 256, kernel_size=1).to(device)
    projection.eval()
    with torch.no_grad():
        for i, (images, masks) in enumerate(loader):
            images, masks = images.to(device), masks.to(device)
            # Resize images for MedSAM (1024x1024)
            images_medsam = F.interpolate(images.cpu(), size=(1024, 1024), mode='bilinear', align_corners=False)
            preds, unet_feats = model(images)
            medsam_feats = medsam.image_encoder(images_medsam)
            seg_loss = criterion(preds, masks)
            r_loss = reg_loss(unet_feats, medsam_feats.to(device), projection)
            loss = seg_loss + lambda_reg * r_loss
            batch_losses.append(loss.item())
            total_loss += loss.item()
            if i == 0:
                pred_mask = torch.sigmoid(preds[0]).detach().cpu().numpy().squeeze()
                io.imsave(f"val_pred_epoch{epoch}.png", (pred_mask > 0.5).astype(np.uint8) * 255)
        print(f"Validation batch losses: {batch_losses}")
    return total_loss / len(loader)

# Main function
def main(args):
    # Set seed for reproducibility
    set_seed(args.seed)
    print(f"Using seed: {args.seed}")
    
    device = torch.device(args.device if (args.device == 'cuda' and torch.cuda.is_available()) or (args.device == 'mps' and torch.backends.mps.is_available()) else 'cpu')
    print(f"Using device: {device}")

    # Load models
    model = UNet(n_channels=3, n_classes=1).to(device)
    medsam = sam_model_registry["vit_b"](checkpoint=args.medsam_checkpoint).to("cpu")
    medsam.eval()
    for param in medsam.parameters():
        param.requires_grad = False

    # Optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    criterion = combined_loss

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    best_val_loss = float('inf')
    train_loader, val_loader = get_loaders(args.data_dir)
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, medsam, train_loader, optimizer, criterion, args.lambda_reg, device, epoch)
        val_loss = validate(model, medsam, val_loader, criterion, args.lambda_reg, device, epoch)
        print(f"Epoch [{epoch+1}/{args.epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Include seed in filename for multi-seed experiments
            model_name = f"unet_medsam_lambda{args.lambda_reg}_seed{args.seed}_best.pth"
            torch.save(model.state_dict(), os.path.join(args.output_dir, model_name))
        
        scheduler.step(val_loss)

    print(f"Best model saved to {os.path.join(args.output_dir, f'unet_medsam_lambda{args.lambda_reg}_seed{args.seed}_best.pth')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train UNet with MedSAM regularization")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to data directory')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for models')
    parser.add_argument('--medsam_checkpoint', type=str, required=True, help='Path to MedSAM checkpoint')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--lambda_reg', type=float, default=0.1, help='Regularization weight')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--device', type=str, default='cuda', help='Device for training')
    args = parser.parse_args()
    main(args)