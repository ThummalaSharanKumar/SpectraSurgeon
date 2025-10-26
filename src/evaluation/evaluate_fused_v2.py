# src/evaluation/evaluate_fused.py
# FINAL CORRECT VERSION - Evaluates SCALED V1 Pipeline

import numpy as np
import os
import pandas as pd
from tqdm import tqdm
import warnings

# =============================================================================
# SCALED V1 Change: Import the SCALED V1 pipeline function + helper
# =============================================================================
from src.models.ensemble_fuse import run_fusion_pipeline_scaled_v1, get_patient_folder_name # Import SCALED V1 pipeline + helper

# Helper function to calculate metrics
def calculate_metrics(gt_map, pred_map, num_classes=4, tumor_class=2):
    """Calculates metrics, handling label remapping and ignoring background."""
    metrics = {}
    gt_flat = gt_map.flatten()
    pred_flat = pred_map.flatten() # Predicted labels should be 0, 1, 2, 3

    # Remap GT: [1, 2, 3, 4] -> [0, 1, 2, 3] to match model output space
    gt_remapped = np.copy(gt_flat)
    gt_remapped[gt_flat > 0] = gt_flat[gt_flat > 0] - 1

    # Filter background (original class 0) using original GT
    non_bg_mask = gt_flat != 0

    if not np.any(non_bg_mask):
        print("Warning: No labeled (non-background) pixels in GT.")
        return {'dice': np.nan, 'sensitivity': np.nan, 'specificity': np.nan, 'iou': np.nan} # Return NaN if no GT

    gt_filtered = gt_remapped[non_bg_mask]
    pred_filtered = pred_flat[non_bg_mask] # Use predictions corresponding to non-BG GT

    labels_eval = list(range(num_classes)) # Evaluate on 0, 1, 2, 3
    tumor_class_remapped = tumor_class - 1 # Original tumor class 2 is now 1

    gt_binary = (gt_filtered == tumor_class_remapped)
    pred_binary = (pred_filtered == tumor_class_remapped)

    tp = np.sum(gt_binary & pred_binary)
    fp = np.sum(~gt_binary & pred_binary)
    fn = np.sum(gt_binary & ~pred_binary)
    tn = np.sum((gt_filtered != tumor_class_remapped) & (pred_filtered != tumor_class_remapped))

    metrics['dice'] = (2 * tp) / (2 * tp + fp + fn + 1e-7)
    metrics['sensitivity'] = tp / (tp + fn + 1e-7)
    metrics['specificity'] = tn / (tn + fp + 1e-7) if (tn + fp) > 0 else 0.0
    metrics['iou'] = tp / (tp + fp + fn + 1e-7)
    return metrics

# =============================================================================

def evaluate_fold_scaled_v1(fold_id): # Renamed function
    """
    Generates predictions and evaluates them for a given test fold
    USING THE SCALED V1 FUSED PIPELINE.
    """
    print(f"--- Starting SCALED V1 Fused Evaluation for Fold {fold_id} ---")

    # --- 1. Define All Project Paths ---
    THIS_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    SRC_DIR = os.path.dirname(THIS_SCRIPT_DIR)
    BASE_DIR = os.path.dirname(SRC_DIR) # Project Root

    DATA_PATHS = {
        'processed': os.path.join(BASE_DIR, 'data_processed'),
        'features': os.path.join(BASE_DIR, 'data_processed', 'features')
    }

    MODEL_PATHS = {
        'catboost': os.path.join(BASE_DIR, 'results', 'models'),
        'unet': os.path.join(BASE_DIR, 'results', 'models')
    }

    # --- SCALED V1 Change: Use scaled output paths ---
    OUTPUT_PATHS = {
        'fused_seg_scaled_v1': os.path.join(BASE_DIR, 'results', 'fused_segmentation_scaled_v1'),
        'tmd_maps_scaled_v1': os.path.join(BASE_DIR, 'results', 'tmd_maps_uncertainty_scaled_v1')
    }

    os.makedirs(OUTPUT_PATHS['fused_seg_scaled_v1'], exist_ok=True)
    os.makedirs(OUTPUT_PATHS['tmd_maps_scaled_v1'], exist_ok=True)

    TEST_CSV = os.path.join(BASE_DIR, f'test_fold_{fold_id}.csv')
    GT_DIR = DATA_PATHS['processed']
    MANIFEST_PATH = os.path.join(BASE_DIR, 'manifest.csv')

    try:
        test_df = pd.read_csv(TEST_CSV)
    except FileNotFoundError:
        print(f"ERROR: Test file not found at {TEST_CSV}")
        return

    patient_ids = test_df['patient_id'].unique()
    print(f"Found {len(patient_ids)} test patients for fold {fold_id}.")

    # =========================================================================
    # Phase 1: Generation
    # Call run_fusion_pipeline_scaled_v1
    # =========================================================================
    print(f"\n--- Phase 1: Generating SCALED V1 Fused Predictions for {len(patient_ids)} patients ---")
    for patient_id in tqdm(patient_ids, desc="Generating SCALED V1 Fused Predictions"):
        patient_id_str = str(patient_id)
        try:
             patient_folder_name = get_patient_folder_name(patient_id, MANIFEST_PATH)
        except FileNotFoundError:
             print(f"Warning: Could not find folder name for {patient_id_str} in manifest. Skipping generation.")
             continue

        # --- SCALED V1 Change: Check prediction path in scaled folder ---
        pred_path = os.path.join(OUTPUT_PATHS['fused_seg_scaled_v1'], patient_folder_name, f"fused_seg_fold{fold_id}.npy")

        # if os.path.exists(pred_path):
        #     print(f"Skipping generation for {patient_folder_name}, prediction exists.")
        #     continue

        try:
            # --- SCALED V1 Change: Call the scaled pipeline function ---
            run_fusion_pipeline_scaled_v1(
                patient_id=patient_id_str,
                data_paths=DATA_PATHS,
                model_paths=MODEL_PATHS,
                output_paths=OUTPUT_PATHS, # Pass SCALED V1 paths
                fold_id=fold_id
            )
        except Exception as e:
            print(f"ERROR processing {patient_id_str} ({patient_folder_name}): {e}")
            import traceback
            traceback.print_exc()
            continue
    print("--- SCALED V1 Fused Generation Complete ---")

    # =========================================================================
    # Phase 2 - Evaluation
    # =========================================================================
    print(f"\n--- Phase 2: Calculating SCALED V1 Fused Metrics ---")
    all_metrics = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        for patient_id in tqdm(patient_ids, desc="Calculating SCALED V1 Fused Metrics"):
            patient_id_str = str(patient_id)
            try:
                 patient_folder_name = get_patient_folder_name(patient_id, MANIFEST_PATH)
            except FileNotFoundError:
                 print(f"Warning: Could not find folder name for {patient_id_str} in manifest. Skipping metrics.")
                 continue

             # --- SCALED V1 Change: Load prediction from scaled folder ---
            pred_path = os.path.join(OUTPUT_PATHS['fused_seg_scaled_v1'], patient_folder_name, f"fused_seg_fold{fold_id}.npy")
            gt_path = os.path.join(GT_DIR, patient_folder_name, f'{patient_folder_name}_ground_truth.npy')

            if not os.path.exists(pred_path):
                print(f"Warning: SCALED V1 Prediction for {patient_folder_name} not found at {pred_path}. Skipping.")
                continue
            if not os.path.exists(gt_path):
                print(f"Warning: Ground truth for {patient_folder_name} not found at {gt_path}. Skipping.")
                continue

            try:
                pred_map = np.load(pred_path) # Predicted labels 0, 1, 2, 3
                gt_map = np.load(gt_path)     # Original labels 0, 1, 2, 3, 4
            except Exception as e:
                print(f"Error loading files for patient {patient_folder_name}: {e}")
                continue

            patient_metrics = calculate_metrics(gt_map, pred_map, num_classes=4, tumor_class=2) # Tumor is original class 2
            patient_metrics['patient_id'] = patient_id
            all_metrics.append(patient_metrics)

    # --- 3. Aggregate and Print Results ---
    if not all_metrics:
        print("No metrics calculated. Please check file paths and generated predictions.")
        return

    metrics_df = pd.DataFrame(all_metrics)

    print(f"\n--- Final SCALED V1 Fused Results for Fold {fold_id} ---")

    mean_dice = metrics_df['dice'].dropna().mean()
    std_dice = metrics_df['dice'].dropna().std()
    mean_sens = metrics_df['sensitivity'].dropna().mean()
    std_sens = metrics_df['sensitivity'].dropna().std()
    mean_spec = metrics_df['specificity'].dropna().mean()
    std_spec = metrics_df['specificity'].dropna().std()
    mean_iou = metrics_df['iou'].dropna().mean()
    std_iou = metrics_df['iou'].dropna().std()

    print("\n--- Per-Patient SCALED V1 Fused Metrics ---")
    print(metrics_df.to_string())

    print("\n--- Aggregated SCALED V1 Fused Metrics (Mean ± Std Dev) ---")
    print(f"Tumor Dice:         {mean_dice:.4f} ± {std_dice:.4f}")
    print(f"Tumor Sensitivity:  {mean_sens:.4f} ± {std_sens:.4f}")
    print(f"Tumor Specificity:  {mean_spec:.4f} ± {std_spec:.4f}")
    print(f"Tumor IoU:          {mean_iou:.4f} ± {std_iou:.4f}")
    print("------------------------------------------")

if __name__ == '__main__':
    FOLD_TO_EVALUATE = 0
    # Call the scaled V1 function
    evaluate_fold_scaled_v1(FOLD_TO_EVALUATE)