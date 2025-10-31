"""
Medical Image Segmentation Portfolio - Main Demo
Main showcase of U-Net and medical image segmentation capabilities
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
# Add to imports
from src.inference.medsam.medsam_inference import MedSAMDemo
from src.inference.medsam.evaluate_pipeline import MedSAMPipelineDemo
from src.training.medsam.train_unet_medsam import MedSAMTrainingDemo


class PortfolioDemo:
    def __init__(self):
        self.models_info = {
            "U-Net": "Custom implementation with encoder-decoder architecture",
            "Training Pipeline": "Multi-GPU support with medical image preprocessing",
            "Evaluation": "Dice score, IoU, and visualization tools"
        }

    def show_portfolio(self):
        """Main portfolio demonstration"""
        print("=" * 60)
        print("MEDICAL IMAGE SEGMENTATION PORTFOLIO")
        print("=" * 60)

        print("\n🔬 IMPLEMENTED FEATURES:")
        print("- Custom U-Net architecture for medical images")
        print("- Data loaders with medical image augmentation")
        print("- Training pipeline with loss functions (Dice, BCE)")
        print("- Evaluation metrics (IoU, Dice score)")
        print("- Result visualization and analysis tools")

        print("\n🛠️  TECHNICAL STACK:")
        print("- PyTorch for deep learning framework")
        print("- Medical image preprocessing and augmentation")
        print("- Multi-GPU training support")
        print("- Comprehensive evaluation framework")

        print("\n📁 PROJECT STRUCTURE:")
        print("medical-segmentation-portfolio/")
        print("├── src/models/unet/          # U-Net implementation")
        print("├── src/training/             # Training scripts")
        print("├── src/inference/            # Evaluation & demo")
        print("└── src/utils/                # Data loaders & utilities")

    def create_sample_segmentation(self):
        """Create sample segmentation visualization"""
        print("\n🎨 Generating sample segmentation output...")

        # Create sample medical image and segmentation
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Sample medical image (simulated MRI/CT)
        medical_image = np.random.rand(256, 256) * 255
        axes[0].imshow(medical_image, cmap='gray')
        axes[0].set_title('Medical Image (Input)')
        axes[0].axis('off')

        # Sample ground truth mask (simulated lesion)
        y, x = np.ogrid[-128:128, -128:128]
        ground_truth = x**2 + y**2 <= 80**2
        axes[1].imshow(ground_truth, cmap='jet')
        axes[1].set_title('Ground Truth Mask')
        axes[1].axis('off')

        # Sample model prediction
        prediction = x**2 + y**2 <= 75**2  # Slightly different for demo
        axes[2].imshow(prediction, cmap='jet')
        axes[2].set_title('Model Prediction')
        axes[2].axis('off')

        plt.tight_layout()

        # Ensure output directory exists
        os.makedirs('examples/output_segmentations', exist_ok=True)
        plt.savefig('examples/output_segmentations/portfolio_demo.png',
                    dpi=150, bbox_inches='tight')
        plt.close()

        print("✅ Sample visualization saved to: examples/output_segmentations/portfolio_demo.png")


def main():
    """Main portfolio demonstration"""
    demo = PortfolioDemo()
    demo.show_portfolio()
    demo.create_sample_segmentation()

    print("\n" + "=" * 60)
    print("🚀 GETTING STARTED")
    print("=" * 60)
    print("1. Train model:    python src/training/train_unet.py")
    print("2. Evaluate:       python src/inference/evaluate.py")
    print("3. Run data demo:  python src/utils/data_loader.py")
    print("\n📚 This portfolio demonstrates medical image segmentation")
    print("   expertise using U-Net architecture and PyTorch.")

    print("\n" + "="*70)
    print("🔄 MEDSAM INTEGRATION DEMONSTRATIONS")
    print("="*70)

    # MedSAM inference demo
    medsam_demo = MedSAMDemo()
    medsam_demo.create_demo()

    # Pipeline demo
    pipeline_demo = MedSAMPipelineDemo()
    pipeline_demo.demonstrate_pipeline()

    # Training integration demo
    training_demo = MedSAMTrainingDemo()
    training_demo.demonstrate_training()

    print("\n" + "="*70)
    print("🚀 PORTFOLIO USAGE - COMPLETE SUITE")
    print("="*70)
    print("U-Net Implementation:")
    print("  python src/training/train_unet.py")
    print("  python src/inference/evaluate.py")
    print("")
    print("MedSAM Implementation:")
    print("  python src/inference/medsam/medsam_inference_demo.py")
    print("  python src/inference/medsam/medsam_pipeline_demo.py")
    print("  python src/training/medsam/train_medsam_integration.py")
    print("")
    print("📚 Portfolio demonstrates expertise in both traditional and")
    print("   modern medical image segmentation approaches.")


if __name__ == "__main__":
    main()
