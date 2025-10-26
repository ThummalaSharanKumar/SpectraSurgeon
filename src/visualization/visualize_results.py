# src/visualization/visualize_results.py

import os
import sys
import numpy as np
import pandas as pd
import spectral
import matplotlib.pyplot as plt
from PIL import Image
import joblib
import torch
from tqdm import tqdm

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import necessary components
try:
    from src.models.unet_spatial import UNetSpatial
    from src.data_utils.patch_feature_dataset import PatchFeatureDataset
    from src.models.ensemble_fuse import (
        CONFIG as FUSE_CONFIG, 
        load_hkm_map, 
        generate_catboost_predictions, 
        generate_unet_predictions
    )
    from catboost import CatBoostClassifier
except ImportError as e:
    print(f"Error importing modules for viz: {e}")
    sys.exit(1)

# Define paths
PROCESSED_DATA_DIR = 'data_processed'
FUSED_DIR = os.path.join('results', 'fused_segmentation')
TMD_DIR = os.path.join('results', 'tmd_maps')
MODEL_DIR = os.path.join('results', 'models')
VIS_OUTPUT_DIR = os.path.join('results', 'visualizations') # Save plots here

os.makedirs(VIS_OUTPUT_DIR, exist_ok=True)

# Define class colors (as RGB)
CLASS_COLORS_RGB = [
    [0, 0, 0],       # 0: Unlabeled
    [0, 255, 0],     # 1: Normal (Green)
    [255, 0, 0],     # 2: Tumor (Red)
    [0, 0, 255],     # 3: Vessel (Blue)
    [80, 80, 80]     # 4: Background (Gray)
]
CLASS_NAMES = ["Unlabeled", "Normal", "Tumor", "Vessel", "Background"]
CLASS_COLORS_MAP = np.array(CLASS_COLORS_RGB, dtype=np.uint8)

# Suppress spectral warning
spectral.settings.envi_support_nonlowercase_params = True

def convert_mask_to_rgb(mask):
    """Converts a 2D class mask (H, W) to a 3D RGB image (H, W, 3)."""
    if mask is None: return np.zeros((256, 256, 3), dtype=np.uint8)
    try:
        rgb_image = CLASS_COLORS_MAP[mask]
        return rgb_image
    except IndexError as e:
        print(f"Error converting mask to RGB: {e}. Mask may have values > {len(CLASS_COLORS_MAP)-1}.")
        mask_clipped = np.clip(mask, 0, len(CLASS_COLORS_MAP)-1)
        return CLASS_COLORS_MAP[mask_clipped]
    except Exception as e:
        print(f"Error converting mask: {e}")
        return np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)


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

def load_data_for_visualization(folder_name, fold_idx=0):
    """Loads all necessary data for a single patient capture."""
    print(f"Loading all data for: {folder_name}")
    
    # 1. Load Processed HSI Cube (for sRGB)
    hsi_cube_path = os.path.join(PROCESSED_DATA_DIR, folder_name, f"{folder_name}_reflectance.npy")
    hsi_cube = np.load(hsi_cube_path) if os.path.exists(hsi_cube_path) else None
    
    # 2. Load Ground Truth
    gt_path = os.path.join(PROCESSED_DATA_DIR, folder_name, f"{folder_name}_ground_truth.npy")
    gt_map = np.load(gt_path) if os.path.exists(gt_path) else None
    
    # 3. Load Fused Map (already generated)
    fused_filename = f"fused_seg_fold{fold_idx}.npy"
    fused_path = os.path.join(FUSED_DIR, folder_name, fused_filename)
    fused_map = np.load(fused_path) if os.path.exists(fused_path) else None
    if fused_map is None: print(f"Warning: Fused map not found at {fused_path}")

    # 4. Load TMD Map (already generated)
    tmd_filename = f"tmd_map_fold{fold_idx}.png"
    tmd_path = os.path.join(TMD_DIR, folder_name, tmd_filename)
    tmd_map = np.array(Image.open(tmd_path)) if os.path.exists(tmd_path) else None
    if tmd_map is None: print(f"Warning: TMD map not found at {tmd_path}")
    
    # 5. Re-generate U-Net-only prediction map
    un_map = None
    un_model_path = os.path.join(MODEL_DIR, f'unet_fold_{fold_idx}.pth')
    if os.path.exists(un_model_path):
        print("  Generating U-Net prediction...")
        unet_model = UNetSpatial(n_channels=FUSE_CONFIG["NMF_K"], n_classes=FUSE_CONFIG["NUM_CLASSES"]).to(FUSE_CONFIG["DEVICE"])
        unet_model.load_state_dict(torch.load(un_model_path, map_location=FUSE_CONFIG["DEVICE"]))
        un_pred_map, _ = generate_unet_predictions(unet_model, folder_name, device=FUSE_CONFIG["DEVICE"])
        un_map = un_pred_map
    else:
        print(f"Warning: U-Net model not found at {un_model_path}, skipping U-Net viz.")

    return {
        "sRGB": create_synthetic_rgb(hsi_cube),
        "Ground Truth": convert_mask_to_rgb(gt_map),
        "U-Net (Standalone)": convert_mask_to_rgb(un_map),
        "Fused (Final)": convert_mask_to_rgb(fused_map),
        "TMD Map": tmd_map if tmd_map is not None else np.zeros((hsi_cube.shape[0], hsi_cube.shape[1], 3), dtype=np.uint8)
    }
    
def plot_comparison(data_dict, folder_name, save_path):
    """Plots a 2x3 comparison grid and saves it."""
    print(f"Plotting comparison for {folder_name}...")
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    fig.suptitle(f"Segmentation Results for: {folder_name}", fontsize=20, y=1.02)
    
    maps_to_plot = {
        (0, 0): ("sRGB", "Synthetic RGB"),
        (0, 1): ("Ground Truth", "Ground Truth"),
        (0, 2): ("TMD Map", "TMD Map (Fused)"),
        (1, 0): ("U-Net (Standalone)", "U-Net (Standalone)"),
        (1, 1): ("Fused (Final)", "Fused (CatBoost + HKM + KNN)"),
    }
    
    for (r, c), (key, title) in maps_to_plot.items():
        if data_dict[key] is not None:
            axes[r, c].imshow(data_dict[key])
            axes[r, c].set_title(title)
        else:
            axes[r, c].text(0.5, 0.5, f"{title}\n(Not Found)", ha='center', va='center', fontsize=12)
            axes[r, c].set_title(title)
        axes[r, c].axis('off')

    # Empty placeholder plot
    axes[1, 2].axis('off') 
    axes[1, 2].text(0.5, 0.5, "Placeholder", ha='center', va='center', fontsize=12)
    axes[1, 2].set_title("Placeholder")

    patches = [plt.Rectangle((0,0),1,1, color=np.array(c)/255.) for c in CLASS_COLORS_RGB[1:]] # Ignore class 0
    labels = CLASS_NAMES[1:]
    fig.legend(patches, labels, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.01))
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    
    # Save the figure
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to: {save_path}")
    plt.close(fig) # Close the figure to free memory

if __name__ == "__main__":
    # --- Configuration ---
    FOLD_IDX = 0
    test_manifest = os.path.join(project_root, f'test_fold_{FOLD_IDX}.csv')
    if not os.path.exists(test_manifest):
        sys.exit(f"ERROR: Test manifest not found at {test_manifest}")
    
    test_df = pd.read_csv(test_manifest)
    
    # Get a list of samples to visualize (e.g., first 5)
    samples_to_visualize = test_df['folder_name'].unique()[:5]
    print(f"Generating visualizations for {len(samples_to_visualize)} samples from test_fold_{FOLD_IDX}...")
    
    for folder_name in samples_to_visualize:
        try:
            data_dict = load_data_for_visualization(folder_name, fold_idx=FOLD_IDX)
            save_path = os.path.join(VIS_OUTPUT_DIR, f'comparison_fold{FOLD_IDX}_{folder_name}.png')
            plot_comparison(data_dict, folder_name, save_path)
        except Exception as e:
            print(f"!!! FAILED to generate visualization for {folder_name}: {e}")
            import traceback
            traceback.print_exc()

    print("\n--- Visualization Script Complete ---")