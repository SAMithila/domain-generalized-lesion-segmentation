"""import cv2
import numpy as np
import torch

def generate_bounding_box(mask):
    """
#   Generate a bounding box from a probability or binary mask.
#    Args:
#        mask (torch.Tensor or np.ndarray): Probability map [1, H, W] or [H, W].
#    Returns:
#        list: Bounding box [x_min, y_min, x_max, y_max]."""
"""
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    if len(mask.shape) == 3:
        mask = mask.squeeze(0)
    
    # Normalize and threshold with lower value to capture weak predictions
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)  # Normalize to [0,1]
    mask = (mask > 0.5).astype(np.uint8)  # Lower threshold to avoid empty masks
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        # Smarter default: central 50% of image to avoid full-image bbox
        H, W = mask.shape
        center_x, center_y = W // 2, H // 2
        size = min(W, H) // 4  # 25% of smallest dimension
        return [center_x - size, center_y - size, center_x + size, center_y + size]
    
    # Use largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    padding = 20  # Increased to 20 pixels
    x_min = max(0, x - padding)
    y_min = max(0, y - padding)
    x_max = min(mask.shape[1], x + w + padding)
    y_max = min(mask.shape[0], y + h + padding)
    return [x_min, y_min, x_max, y_max]"""

import cv2
import numpy as np
import torch

def generate_bounding_box(mask, threshold=0.5, padding=20):
    """
    Generate a bounding box from a probability or binary mask.
    Args:
        mask (torch.Tensor or np.ndarray): Probability map [1, H, W] or [H, W].
        threshold (float): Threshold for binarizing the mask (default: 0.5).
        padding (int): Padding in pixels for the bounding box (default: 20).
    Returns:
        list: Bounding box [x_min, y_min, x_max, y_max].
    """
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    if len(mask.shape) == 3:
        mask = mask.squeeze(0)
    
    # Normalize and binarize
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)  # Normalize to [0,1]
    mask_bin = (mask > 0.7).astype(np.uint8)
    
    # Find contours
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        # Default box: 50% of image centered
        H, W = mask.shape
        size = min(W, H) // 2  # 50% of smallest dimension
        center_x, center_y = W // 2, H // 2
        return [center_x - size, center_y - size, center_x + size, center_y + size]
    
    # Use largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Add padding
    x_min = max(0, x - padding)
    y_min = max(0, y - padding)
    x_max = min(mask.shape[1], x + w + padding)
    y_max = min(mask.shape[0], y + h + padding)
    
    # Ensure valid box
    if x_max <= x_min or y_max <= y_min:
        H, W = mask.shape
        size = min(W, H) // 2
        center_x, center_y = W // 2, H // 2
        return [center_x - size, center_y - size, center_x + size, center_y + size]
    
    return [x_min, y_min, x_max, y_max]