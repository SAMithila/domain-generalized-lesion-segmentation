import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from unet_model import UNet
from data_loader import train_loader, val_loader
import argparse
import os

# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', default='/home/samia/MedSAM/data/')
parser.add_argument('--output_dir', default='weights')
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--batch_size', type=int, default=1)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--device', default='cuda')
args = parser.parse_args()

device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Model, loss, optimizer
model = UNet(n_channels=3, n_classes=1).to(
    device)  # Changed to n_channels and n_classes
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

# Create output directory
os.makedirs(args.output_dir, exist_ok=True)

# Initialize best validation loss
best_val_loss = float('inf')

# Training loop
for epoch in range(args.epochs):
    model.train()
    train_loss = 0
    for images, masks in train_loader:
        images = images.to(device).float()
        masks = masks.to(device).float()
        if len(masks.shape) == 3:  # [batch, H, W] -> [batch, 1, H, W]
            masks = masks.unsqueeze(1)
        print(f"Images shape: {images.shape}, type: {type(images)}")
        print(f"Masks shape: {masks.shape}, type: {type(masks)}")
        optimizer.zero_grad()
        outputs = model(images)
        outputs = outputs[0]  # Select segmentation output from tuple (out, b)
        loss = criterion(outputs, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item()
    avg_train_loss = train_loss / len(train_loader)
    print(f'Epoch {epoch+1}/{args.epochs}, Train Loss: {avg_train_loss:.4f}')

    # Validation loop
    model.eval()
    with torch.no_grad():
        val_loss = 0
        for images, masks in val_loader:
            images = images.to(device).float()
            masks = masks.to(device).float()
            if len(masks.shape) == 3:  # [batch, H, W] -> [batch, 1, H, W]
                masks = masks.unsqueeze(1)
            outputs = model(images)
            # Select segmentation output from tuple (out, b)
            outputs = outputs[0]
            val_loss += criterion(outputs, masks).item()
        avg_val_loss = val_loss / len(val_loader)
        print(f'Validation Loss: {avg_val_loss:.4f}')

    # Save model
    torch.save(model.state_dict(), f"{args.output_dir}/unet_final.pth")
    if epoch == 0 or avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), f"{args.output_dir}/unet_best.pth")
