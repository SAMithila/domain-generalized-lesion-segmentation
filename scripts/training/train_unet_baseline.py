import os
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import numpy as np
from unet_model import UNet
from data_loader_single import get_loaders

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir',   type=str, required=True)
parser.add_argument('--output_dir', type=str, required=True)
parser.add_argument('--epochs',     type=int, default=200)
parser.add_argument('--lr',         type=float, default=1e-4)
parser.add_argument('--seed',       type=int, default=42)
parser.add_argument('--device',     type=str, default='cuda')
args = parser.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
os.makedirs(args.output_dir, exist_ok=True)
device = torch.device(args.device)

train_loader, val_loader = get_loaders(args.data_dir)

model = UNet(n_channels=3, n_classes=1).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=args.lr)

best_val_loss = float('inf')
model_name = f"unet_baseline_seed{args.seed}_best.pth"

for epoch in range(args.epochs):
    # Train
    model.train()
    for images, masks in train_loader:
        images, masks = images.to(device).float(), masks.to(device).float()
        optimizer.zero_grad()
        out = model(images)
        out = out[0] if isinstance(out, tuple) else out
        loss = criterion(out, masks)
        loss.backward()
        optimizer.step()

    # Validate
    model.eval()
    val_losses = []
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device).float(), masks.to(device).float()
            out = model(images)
            out = out[0] if isinstance(out, tuple) else out
            val_losses.append(criterion(out, masks).item())
    val_loss = np.mean(val_losses)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(),
                   os.path.join(args.output_dir, model_name))

    if epoch % 20 == 0:
        print(f"Epoch {epoch}/{args.epochs} val_loss={val_loss:.4f} "
              f"best={best_val_loss:.4f}")

print(f"Done. Best model: {os.path.join(args.output_dir, model_name)}")
