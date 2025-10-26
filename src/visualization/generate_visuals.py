# src/visualization/generate_visuals.py

import os
import sys
import numpy as np
import pandas as pd
import spectral
import matplotlib.pyplot as plt
from PIL import Image
import cv2 # Import OpenCV for blending

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Define paths
PROCESSED_DATA_DIR = 'data_processed'
FUSED_DIR = os.path.join('results', 'fused_segmentation')
VIS_OUTPUT_DIR = os.path.join('results', 'visualizations') # Save plots here
os.makedirs(VIS_OUTPUT_DIR, exist_ok=True)

# --- Configuration ---
CONFIG = {
    "FOLD_TO_PROCESS": 0,
    "NUM_CLASSES": 5,
    "TUMOR_CLASS_ID": 2, # The ID for "Tumor"
    "OVERLAY_COLOR": [0, 0, 255], # BGR color for OpenCV (Red)
    "OVERLAY_OPACITY": 0.5, # 50% transparency
}

# Define class colors (as RGB) for the Ground Truth plot
CLASS_COLORS_RGB = [
    [0, 0, 0],       # 0: Unlabeled
    [0, 255, 0],     # 1: Normal (Green)
    [255, 0, 0],     # 2: Tumor (Red)
    [0, 0, 255],     # 3: Vessel (Blue)
    [80, 80, 80]     # 4: Background (Gray)
]
CLASS_COLORS_MAP = np.array(CLASS_COLORS_RGB, dtype=np.uint8)

# Suppress spectral warning
spectral.settings.envi_support_nonlowercase_params = True

def convert_mask_to_rgb(mask):
    """Converts a 2D class mask (H, W) to a 3D RGB image (H, W, 3)."""
    if mask is None: return np.zeros((256, 256, 3), dtype=np.uint8)
    try:
        rgb_image = CLASS_COLORS_MAP[mask]
        return rgb_image
    except IndexError:
        mask_clipped = np.clip(mask, 0, len(CLASS_COLORS_MAP)-1)
        return CLASS_COLORS_MAP[mask_clipped]

def create_synthetic_rgb(hsi_cube):
    """Creates a synthetic RGB image from a *processed* HSI cube (128 bands)."""
    if hsi_cube is None: return np.zeros((256, 256, 3), dtype=np.uint8)
    try:
        # Indices for Red (~650nm), Green (~550nm), Blue (~470nm)
        red_band = hsi_cube[:, :, 56]
        green_band = hsi_cube[:, :, 28]
        blue_band = hsi_cube[:, :, 6]
        
        rgb_image = np.stack([red_band, green_band, blue_band], axis=-1)
        
        vmin, vmax = np.percentile(rgb_image, [1, 99])
        rgb_image = np.clip(rgb_image, vmin, vmax)
        rgb_image = (rgb_image - vmin) / (vmax - vmin + 1e-8)
        return (rgb_image * 255).astype(np.uint8)
    except Exception as e:
         print(f"Error creating synthetic RGB: {e}")
         return np.zeros((hsi_cube.shape[0], hsi_cube.shape[1], 3), dtype=np.uint8)

def create_overlap_image(s_rgb_image, fused_map):
    """Overlaps the fused tumor prediction on the synthetic RGB image."""
    if s_rgb_image is None or fused_map is None:
        return np.zeros((256, 256, 3), dtype=np.uint8)

    # Create a blank mask for the overlay color
    # Note: OpenCV uses BGR, so [0, 0, 255] is Red
    overlay = np.zeros(s_rgb_image.shape, dtype=np.uint8)
    
    # Find all pixels where the fused map predicts "Tumor" (Class 2)
    tumor_mask = (fused_map == CONFIG["TUMOR_CLASS_ID"])
    
    # Set those pixels to our overlay color
    overlay[tumor_mask] = CONFIG["OVERLAY_COLOR"]
    
    # Blend the original sRGB image with the overlay
    # cv2.addWeighted(src1, alpha, src2, beta, gamma)
    # final_image = sRGB * (1 - opacity) + overlay * (opacity)
    opacity = CONFIG["OVERLAY_OPACITY"]
    final_image = cv2.addWeighted(overlay, opacity, s_rgb_image, 1 - opacity, 0)
    
    return final_image

def plot_and_save_visualization(data_dict, folder_name, save_path):
    """Plots a 1x3 comparison grid and saves it."""
    print(f"Plotting comparison for {folder_name}...")
    
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    fig.suptitle(f"Segmentation Results for: {folder_name}", fontsize=20)
    
    # 1. Synthetic RGB
    axes[0].imshow(data_dict["sRGB"])
    axes[0].set_title("Synthetic RGB")
    axes[0].axis('off')
    
    # 2. Ground Truth
    axes[1].imshow(data_dict["Ground Truth"])
    axes[1].set_title("Ground Truth (Red=Tumor)")
    axes[1].axis('off')
    
    # 3. Fused Overlay
    axes[2].imshow(data_dict["Fused Overlay"])
    axes[2].set_title("Fused Prediction (Red=Tumor)")
    axes[2].axis('off')
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # Save the figure
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to: {save_path}")
    plt.close(fig) # Close the figure to free memory

# --- Main Execution ---
if __name__ == "__main__":
    fold_idx = CONFIG["FOLD_TO_PROCESS"]
    print(f"--- Generating Visualizations for Fold {fold_idx} ---")
    
    test_manifest_path = os.path.join(project_root, f'test_fold_{fold_idx}.csv')
    if not os.path.exists(test_manifest_path):
        sys.exit(f"ERROR: Test manifest not found at {test_manifest_path}")
        
    test_df = pd.read_csv(test_manifest_path)
    
    # Get a list of all test samples for this fold
    samples_to_visualize = test_df['folder_name'].unique()
    print(f"Generating visualizations for {len(samples_to_visualize)} samples from test_fold_{fold_idx}...")
    
    for folder_name in tqdm(samples_to_visualize, desc="Generating Visuals"):
        try:
            # --- Load data ---
            hsi_path = os.path.join(PROCESSED_DATA_DIR, folder_name, f"{folder_name}_reflectance.npy")
            gt_path = os.path.join(PROCESSED_DATA_DIR, folder_name, f"{folder_name}_ground_truth.npy")
            fused_path = os.path.join(FUSED_DIR, folder_name, f"fused_seg_fold{fold_idx}.npy")

            if not all(os.path.exists(p) for p in [hsi_path, gt_path, fused_path]):
                print(f"Warning: Skipping {folder_name}, missing one or more required .npy files.")
                continue

            hsi_cube = np.load(hsi_path)
            gt_map = np.load(gt_path)
            fused_map = np.load(fused_path)

            # --- Generate images ---
            sRGB_image = create_synthetic_rgb(hsi_cube)
            gt_rgb = convert_mask_to_rgb(gt_map)
            overlay_image = create_overlap_image(sRGB_image, fused_map)

            # --- Plot and Save ---
            data_dict = {
                "sRGB": sRGB_image,
                "Ground Truth": gt_rgb,
                "Fused Overlay": overlay_image
            }
            save_path = os.path.join(VIS_OUTPUT_DIR, f'comparison_fold{fold_idx}_{folder_name}.png')
            plot_and_save_visualization(data_dict, folder_name, save_path)

        except Exception as e:
            print(f"!!! FAILED to generate visualization for {folder_name}: {e}")
            import traceback
            traceback.print_exc()

    print("\n--- Visualization Script Complete ---")