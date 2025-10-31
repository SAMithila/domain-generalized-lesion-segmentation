# utils.py
import cv2
import numpy as np
import torch


def generate_bounding_box(mask):
    """
    Generate a bounding box from a binary mask.
    Args:
        mask (torch.Tensor): Binary mask [1, H, W] or [H, W], values 0 or 1.
    Returns:
        list: Bounding box [x_min, y_min, x_max, y_max].
    """
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    if len(mask.shape) == 3:
        mask = mask.squeeze(0)
    mask = (mask > 0).astype(np.uint8)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # Default full image if no lesion
        return [0, 0, mask.shape[1], mask.shape[0]]

    x, y, w, h = cv2.boundingRect(contours[0])
    return [x, y, x + w, y + h]
