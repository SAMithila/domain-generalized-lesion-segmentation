# SAM regularization module
import argparse
import torch
import torch.optim as optim
from torch.nn import BCEWithLogitsLoss
from unet_model import UNet
from data_loader import train_loader, val_loader, custom_collate
from utils import generate_bounding_box
from segment_anything import sam_model_registry, SamPredictor
import random
import numpy as np

# Parse arguments
parser = argparse.ArgumentParser(
    description='Train UNet with SAM regularization on ISIC2018 + PH2.')
parser.add_argument('--data_dir', type=str, default='data',
                    help='Base data directory')
parser.add_argument('--seed', type=int, default=123, help='Random seed')
parser.add_argument('--lambda_reg', type=float, default=0.1,
                    help='SAM regularization weight')
parser.add_argument('--sam_checkpoint', type=str,
                    default='sam_vit_h_4b8939.pth', help='SAM checkpoint path')
args = parser.parse_args()

# Set seeds for reproducibility
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Initialize UNet model
model = UNet(n_channels=3, n_classes=1).to(device)

# Initialize SAM model
sam_model = sam_model_registry['vit_h'](
    checkpoint=args.sam_checkpoint).to(device)
sam_predictor = SamPredictor(sam_model)
sam_model.eval()

# Loss and optimizer
criterion_sup = BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]).to(device))
criterion_reg = BCEWithLogitsLoss()  # No pos_weight for reg
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5)

# Training loop
num_epochs = 100
best_val_loss = float('inf')
patience = 10
epochs_no_improve = 0

for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for images, masks in train_loader:
        images = images.to(device).float()  # [B, C, H, W]
        masks = masks.to(device).float()    # [B, 1, H, W]
        optimizer.zero_grad()

        # UNet forward
        outputs = model(images)  # [B, 1, H, W]

        # Generate SAM masks (per image in batch)
        m_sam_list = []
        for i in range(images.size(0)):
            # Image to numpy for SAM (RGB, HWC, uint8)
            img_np = (images[i].cpu().permute(
                1, 2, 0).numpy() * 255).astype(np.uint8)
            sam_predictor.set_image(img_np)
            # Bounding box prompt from GT mask
            bbox = generate_bounding_box(masks[i])
            # SAM prediction
            sam_masks, _, _ = sam_predictor.predict(
                box=np.array(bbox),
                multimask_output=False
            )
            m_sam = torch.from_numpy(sam_masks[0]).float().to(
                device).unsqueeze(0)  # [1, H, W]
            m_sam_list.append(m_sam)
        m_sam = torch.stack(m_sam_list, dim=0)  # [B, 1, H, W]

        # Losses
        loss_sup = criterion_sup(outputs, masks)
        loss_reg = criterion_reg(outputs, m_sam)
        loss = loss_sup + args.lambda_reg * loss_reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item()
    avg_train_loss = train_loss / len(train_loader)
    print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}')

    # Validate (only sup loss)
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device).float()
            masks = masks.to(device).float()
            outputs = model(images)
            loss = criterion_sup(outputs, masks)
            val_loss += loss.item()
    avg_val_loss = val_loss / len(val_loader)
    print(f'Val Loss: {avg_val_loss:.4f}')

    scheduler.step(avg_val_loss)

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(),
                   f'unet_sam_lambda{args.lambda_reg}_seed{args.seed}_best.pth')
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
    if epochs_no_improve >= patience:
        print("Early stopping triggered")
        break

# Save final model
torch.save(model.state_dict(),
           f'unet_sam_lambda{args.lambda_reg}_seed{args.seed}_final.pth')
print(
    f"Training complete. Best model saved as 'unet_sam_lambda{args.lambda_reg}_seed{args.seed}_best.pth'.")
