# src/evaluation/evaluate_unet.py
# (V7 - Evaluates the 77-Channel U-Net)

import torch
import os
import sys
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import joblib
import numpy as np
import spectral
import pandas as pd
import cv2
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import warnings

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path: # Add only if not already present
    sys.path.insert(0, project_root)

# Import Dataset and Model
try:
    # Import the 77-channel dataset and the TOTAL_FEATURES constant
    from src.data_utils.patch_feature_dataset import PatchFeatureDataset, TOTAL_FEATURES
    from src.models.unet_spatial import UNet # Correct name
except ImportError as e:
    print(f"ERROR: Could not import required modules: {e}")
    sys.exit(1)

# Import helper functions from ensemble_fuse (using robust import)
try:
    from src.models.ensemble_fuse import get_patient_folder_name, extract_patches_2d, reconstruct_image_from_patches_2d
except ImportError as e:
    print(f"ERROR: Could not import helper functions from ensemble_fuse: {e}")
    # Define fallbacks if needed, or exit if critical
    sys.exit(1)


# Add spectral setting
spectral.settings.envi_support_nonlowercase_params = True

# --- Configuration ---
CONFIG = {
    "FOLD_TO_EVALUATE": 0,
    "BATCH_SIZE": 16, # Adjust if you hit memory errors during evaluation
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    # =========================================================================
    # THIS IS THE CHANGE: Use 77 input channels
    # =========================================================================
    "INPUT_CHANNELS": TOTAL_FEATURES, # 77
    # =========================================================================
    "NUM_CLASSES": 4, # 4 classes (remapped 0-3)
    "PATCH_SIZE": 128,
    "USE_AMP": True # Set based on your device/preference
}
# =========================================================================
# THIS IS THE CHANGE: Load the 77-channel model
# =========================================================================
CONFIG["MODEL_PATH"] = os.path.join(project_root, 'results', 'models', f'unet_fold_{CONFIG["FOLD_TO_EVALUATE"]}_77ch.pth')
# =========================================================================
CONFIG["TEST_MANIFEST"] = os.path.join(project_root, f'test_fold_{CONFIG["FOLD_TO_EVALUATE"]}.csv')
CONFIG["OUTPUT_DIR"] = os.path.join(project_root, 'results', 'unet_predictions_77ch') # New output folder
os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)


def calculate_metrics(y_true, y_pred, num_classes):
    """Calculates metrics, handling label remapping and ignoring background."""
    print("Calculating final metrics...")
    y_true_flat, y_pred_flat = y_true.flatten(), y_pred.flatten()

    # Remap GT: [1, 2, 3, 4] -> [0, 1, 2, 3] to match model output space
    y_true_remapped = np.copy(y_true_flat)
    y_true_remapped[y_true_flat > 0] = y_true_flat[y_true_flat > 0] - 1

    # Filter background (original class 0) using original GT
    non_bg_mask = y_true_flat != 0

    if not np.any(non_bg_mask):
        print("Warning: No labeled (non-background) pixels found in test set ground truth.")
        return 0, 0, 0, pd.DataFrame(), np.array([])

    # Apply mask to BOTH remapped GT and predictions
    y_true_filtered = y_true_remapped[non_bg_mask]
    y_pred_filtered = y_pred_flat[non_bg_mask] # Use predictions corresponding to non-BG GT

    # Labels for evaluation are [0, 1, 2, 3] corresponding to original [1, 2, 3, 4]
    labels = list(range(num_classes)) # Evaluate on 0, 1, 2, 3
    target_names = [f"Class {i+1}" for i in labels] # Display as Class 1, 2, 3, 4

    f1_macro = f1_score(y_true_filtered, y_pred_filtered, average='macro', labels=labels, zero_division=0)

    dice_per_class, iou_per_class = [], []
    metrics_data = []
    tumor_class_remapped = 1 # Original class 2 (Tumor) is now class 1
    for cls_remapped in labels:
        cls_original = cls_remapped + 1 # Get original class label for reporting
        pred_inds, target_inds = (y_pred_filtered == cls_remapped), (y_true_filtered == cls_remapped)
        intersection = (pred_inds & target_inds).sum()
        pred_sum = pred_inds.sum()
        target_sum = target_inds.sum()
        union = pred_sum + target_sum - intersection

        dice = (2. * intersection) / (pred_sum + target_sum + 1e-8)
        iou = intersection / (union + 1e-8)
        sensitivity = intersection / (target_sum + 1e-8) # Recall
        precision = intersection / (pred_sum + 1e-8)

        dice_per_class.append(dice)
        iou_per_class.append(iou)
        metrics_data.append({
            'Class': cls_original, # Report using original class number
            'Dice': dice,
            'IoU': iou,
            'Sensitivity': sensitivity,
            'Precision': precision,
            'Support': target_sum
        })

    avg_dice, avg_iou = np.mean(dice_per_class), np.mean(iou_per_class)
    metrics_df = pd.DataFrame(metrics_data)

    print("\n--- Classification Report (Test Set, Original Classes 1-4) ---")
    print(classification_report(y_true_filtered, y_pred_filtered, labels=labels, target_names=target_names, zero_division=0))

    print("\n--- Confusion Matrix (Test Set, Original Classes 1-4) ---")
    print(f"(Rows=True, Cols=Pred, Labels={target_names})") # Use target names for clarity
    cm = confusion_matrix(y_true_filtered, y_pred_filtered, labels=labels)
    print(cm)

    return f1_macro, avg_iou, avg_dice, metrics_df, cm

# --- Main Evaluation Script ---
if __name__ == "__main__":
    print(f"--- Starting U-Net 77-Channel Evaluation for Fold {CONFIG['FOLD_TO_EVALUATE']} ---")
    print(f"Using device: {CONFIG['DEVICE']}")
    print(f"Evaluating model: {CONFIG['MODEL_PATH']}")
    print(f"Evaluating on manifest: {CONFIG['TEST_MANIFEST']}")

    fold_id = CONFIG['FOLD_TO_EVALUATE'] # Define fold_id

    if not os.path.exists(CONFIG['MODEL_PATH']):
        print(f"!!! ERROR: Model file not found at {CONFIG['MODEL_PATH']}"); sys.exit(1)
    if not os.path.exists(CONFIG['TEST_MANIFEST']):
        print(f"!!! ERROR: Test manifest not found at {CONFIG['TEST_MANIFEST']}"); sys.exit(1)

    # --- Load Test Patient List ---
    try:
        test_df = pd.read_csv(CONFIG["TEST_MANIFEST"])
        patient_ids = test_df['patient_id'].unique()
        print(f"Found {len(patient_ids)} test patients for fold {fold_id}.")
    except Exception as e:
        print(f"!!! ERROR reading test manifest {CONFIG['TEST_MANIFEST']}: {e}"); sys.exit(1)


    # --- Load Model ---
    # =========================================================================
    # THIS IS THE CHANGE: Initialize with 77 input channels
    # =========================================================================
    model = UNet(in_channels=CONFIG["INPUT_CHANNELS"], out_channels=CONFIG["NUM_CLASSES"]).to(CONFIG["DEVICE"])
    try:
        # Load with strict=True, it should match now
        model.load_state_dict(torch.load(CONFIG["MODEL_PATH"], map_location=CONFIG["DEVICE"]), strict=True)
        print("Model state_dict loaded successfully (strict=True).")
    except Exception as e:
        print(f"!!! ERROR loading model state_dict: {e}"); sys.exit(1)
    model.eval()

    # --- Define paths ---
    GT_DIR = os.path.join(project_root, 'data_processed')
    NMF_FEATURE_DIR = os.path.join(GT_DIR, 'features') # Not used here, features are pre-loaded by dataset
    MANIFEST_PATH = os.path.join(project_root, 'manifest.csv')
    
    # =========================================================================
    # THIS IS THE CHANGE: Use the 77-channel PatchFeatureDataset
    # =========================================================================
    try:
        print(f"Loading test patches from: {CONFIG['TEST_MANIFEST']}")
        test_dataset = PatchFeatureDataset(
            manifest_path=CONFIG["TEST_MANIFEST"],
            patch_size=CONFIG["PATCH_SIZE"],
            apply_augmentation=False
        )
    except Exception as e:
         print(f"!!! ERROR creating 77-ch test dataset: {e}"); sys.exit(1)

    if len(test_dataset) == 0: print("ERROR: Test dataset is empty."); sys.exit(1)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=False, num_workers=0)
    # =========================================================================


    # --- Run Inference Per Patient ---
    all_preds, all_gts = [], []

    with torch.no_grad():
        # We now iterate through the loader, which gives us patches directly
        for feature_patches, gt_patches in tqdm(test_loader, desc=f"Evaluating U-Net 77-ch Fold {fold_id}"):
            
            feature_patches = feature_patches.to(CONFIG["DEVICE"])
            # gt_patches are (N, H, W) with original labels 0-4
            
            with torch.amp.autocast(device_type=CONFIG["DEVICE"].lower(), enabled=(CONFIG["DEVICE"] == "cuda" and CONFIG["USE_AMP"])):
                 outputs = model(feature_patches) # (N, 4, H, W)
            
            preds = torch.argmax(outputs, dim=1) # (N, H, W) with labels 0-3
            
            all_preds.append(preds.cpu().numpy())
            all_gts.append(gt_patches.cpu().numpy()) # Append original GT patches

    # --- Calculate Overall Metrics ---
    if not all_preds or not all_gts:
         print("ERROR: No predictions were generated for any patient.")
         sys.exit(1)

    try:
        all_predictions_map = np.concatenate(all_preds)
        all_ground_truths_map = np.concatenate(all_gts)
        print(f"Overall Prediction shape: {all_predictions_map.shape}, Overall Ground truth shape: {all_ground_truths_map.shape}")
    except ValueError as e:
        print(f"ERROR concatenating maps (likely shape mismatch): {e}")
        sys.exit(1)


    # Calculate and Print Final Metrics on the full concatenated maps
    f1_macro, avg_iou, avg_dice, metrics_df, cm = calculate_metrics(all_ground_truths_map, all_predictions_map, CONFIG["NUM_CLASSES"])

    print("\n--- Per-Class Metrics (Calculated Over All Test Patches) ---")
    print(metrics_df.to_string(index=False))

    print("\n--- U-Net 77-ch Evaluation Complete ---")
    print(f"Results for Fold {fold_id} Test Set (Patch Level):")
    print(f"📈 Overall Macro F1-Score: {f1_macro:.4f}")
    print(f"📐 Overall Average Intersection over Union (IoU): {avg_iou:.4f}")
    print(f"🎯 Overall Average Dice Score (DSC): {avg_dice:.4f}")
    
    # Calculate Tumor Specific Metrics from the dataframe
    tumor_metrics_row = metrics_df[metrics_df['Class'] == 2] # Find row for original Class 2
    if not tumor_metrics_row.empty:
        tumor_metrics = tumor_metrics_row.iloc[0]
        print("--- Tumor Specific ---")
        print(f"Tumor Dice:         {tumor_metrics['Dice']:.4f}")
        print(f"Tumor Sensitivity:  {tumor_metrics['Sensitivity']:.4f}")
        print(f"Tumor IoU:          {tumor_metrics['IoU']:.4f}")
        print(f"Tumor Precision:    {tumor_metrics['Precision']:.4f}")
    else:
        print("--- Tumor Specific ---")
        print("Metrics for Tumor (Class 2) not available (possibly no support).")

    print("----------------------------------")