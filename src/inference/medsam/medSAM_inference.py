"""
MedSAM Inference - Portfolio Version
Medical Segment Anything Model for interactive segmentation
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from skimage import transform


class MedSAMInference:
    def __init__(self):
        self.model_info = {
            "Architecture": "Vision Transformer + Prompt Encoder",
            "Input": "Medical images + bounding box prompts",
            "Output": "Segmentation masks",
            "Application": "Interactive medical image segmentation"
        }

    def show_mask(self, mask, ax, random_color=False):
        """Visualize segmentation mask"""
        if random_color:
            color = np.concatenate(
                [np.random.random(3), np.array([0.6])], axis=0)
        else:
            color = np.array([251/255, 252/255, 30/255, 0.6])
        h, w = mask.shape[-2:]
        mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
        ax.imshow(mask_image)

    def show_box(self, box, ax):
        """Visualize bounding box"""
        x0, y0 = box[0], box[1]
        w, h = box[2] - box[0], box[3] - box[1]
        ax.add_patch(
            plt.Rectangle((x0, y0), w, h, edgecolor="blue",
                          facecolor=(0, 0, 0, 0), lw=2)
        )

    def simulate_medsam_inference(self, image, box):
        """
        Simulate MedSAM inference for portfolio
        In real implementation, uses actual MedSAM model
        """
        H, W = image.shape[:2]

        # Simulate medical image preprocessing
        img_1024 = transform.resize(
            image, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
        ).astype(np.uint8)

        # Scale box to 1024x1024
        box_1024 = box / np.array([W, H, W, H]) * 1024

        # Simulate segmentation (in real case, model prediction)
        center_x = (box_1024[0] + box_1024[2]) / 2
        center_y = (box_1024[1] + box_1024[3]) / 2
        size = min(box_1024[2] - box_1024[0], box_1024[3] - box_1024[1]) / 2

        # Generate coordinates
        y, x = np.ogrid[:1024, :1024]
        mask_1024 = ((x - center_x)**2 + (y - center_y)
                     ** 2 <= size**2).astype(np.float32)

        # Resize back to original dimensions
        mask = transform.resize(
            mask_1024, (H, W), order=0, preserve_range=True)
        medsam_seg = (mask > 0.5).astype(np.uint8)

        return medsam_seg

    def run_inference(self, image_size=512):
        """Run MedSAM inference demonstration"""
        print("MedSAM Medical Image Segmentation")
        print("=" * 50)

        for key, value in self.model_info.items():
            print(f"{key}: {value}")

        # Generate synthetic medical image
        medical_image = np.random.rand(image_size, image_size, 3) * 255
        medical_image = medical_image.astype(np.uint8)

        # Define bounding box (simulating user input)
        box = np.array([150, 150, 350, 350])  # [x1, y1, x2, y2]

        # Run inference simulation
        segmentation = self.simulate_medsam_inference(medical_image, box)

        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Input image
        axes[0].imshow(medical_image)
        axes[0].set_title('Medical Image')
        axes[0].axis('off')

        # Image with bounding box
        axes[1].imshow(medical_image)
        self.show_box(box, axes[1])
        axes[1].set_title('Image + Bounding Box')
        axes[1].axis('off')

        # Segmentation result
        axes[2].imshow(medical_image)
        self.show_mask(segmentation, axes[2])
        self.show_box(box, axes[2])
        axes[2].set_title('MedSAM Segmentation')
        axes[2].axis('off')

        plt.tight_layout()

        # Save output
        os.makedirs('examples/output_segmentations', exist_ok=True)
        plt.savefig('examples/output_segmentations/medsam_inference.png',
                    dpi=150, bbox_inches='tight')
        plt.close()

        print(f"\nOutput saved: examples/output_segmentations/medsam_inference.png")
        print("\nMedSAM Features:")
        print("• Prompt-based medical image segmentation")
        print("• Bounding box encoding for precise guidance")
        print("• Transformer architecture for global context")
        print("• Interactive refinement capabilities")


def main():
    inference = MedSAMInference()
    inference.run_inference()


if __name__ == "__main__":
    main()
