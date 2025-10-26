# src/evaluation/evaluate_cb_pixelwise.py
# (Saves probability maps needed for our new "Refiner" plan)

import numpy as np
import os
import pandas as pd
from tqdm import tqdm
import warnings
import cv2
import joblib
from catboost import CatBoostClassifier

# --- Project-specific imports ---
# Import only the helper functions we need
from src.models.ensemble_fuse import get_patient_folder_name
from scipy.ndimage import uniform_filter 

# =============================================================================
# Define Project Root More Robustly
# =============================================================================
_THIS_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_SCRIPT_DIR, '..', '..'))
_DATA_PROCESSED_DIR = os.path.join(_PROJECT_ROOT, 'data_processed')
_FEATURES_DIR = os.path.join(_DATA_PROCESSED_DIR, 'features')
_RESULTS_MODELS_DIR = os.path.join(_PROJECT_ROOT, 'results', 'models')
_MANIFEST_PATH = os.path.join(_PROJECT_ROOT, 'manifest.csv')
# =========================================================================
# New output folder for V1 probabilities
# =========================================================================
_OUTPUT_DIR = os.path.join(_PROJECT_ROOT, 'results', 'cb_v1_prob_maps') 
os.makedirs(_OUTPUT_DIR, exist_ok=True)

# Helper function to calculate metrics
def calculate_metrics(gt_map, pred_map, num_classes=4, tumor_class=2):
    metrics = {}
    gt_flat = gt_map.flatten()
    pred_flat = pred_map.flatten()
    gt_remapped = np.copy(gt_flat)
    gt_remapped[gt_flat > 0] = gt_flat[gt_flat > 0] - 1
    non_bg_mask = gt_flat != 0
    if not np.any(non_bg_mask):
        print("Warning: No labeled (non-background) pixels in GT.")
        return {'dice': np.nan, 'sensitivity': np.nan, 'specificity': np.nan, 'iou': np.nan}
    gt_filtered = gt_remapped[non_bg_mask]
    pred_filtered = pred_flat[non_bg_mask]
    labels_eval = list(range(num_classes)) 
    tumor_class_remapped = tumor_class - 1 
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

def evaluate_cb_pixelwise_and_save_probs(fold_id=0):
    """
    Evaluates the pixel-wise performance of a CatBoost model
    AND SAVES THE PROBABILITY MAPS.
    """
    print(f"--- Starting CatBoost V1 Pixel-Wise Prob Map Generation for Fold {fold_id} ---")

    # --- 1. Define Paths ---
    TEST_CSV = os.path.join(_PROJECT_ROOT, f'test_fold_{fold_id}.csv')
    GT_DIR = _DATA_PROCESSED_DIR
    MANIFEST_PATH = _MANIFEST_PATH

    # --- Load the CB model (use the UN-TUNED V1 model) ---
    print("Loading UN-TUNED V1 CatBoost model...")
    cb_model_path = os.path.join(_RESULTS_MODELS_DIR, f'catboost_fold_{fold_id}.cbm')
    if not os.path.exists(cb_model_path):
        print(f"ERROR: Model file not found: {cb_model_path}"); return
    cb_model = CatBoostClassifier(); cb_model.load_model(cb_model_path)
    
    # Define feature names (must match training)
    K_nmf = 15; D_ae = 32
    feature_names_list = ([f'nmf_{i}' for i in range(K_nmf)] +
                          [f'ae_{i}' for i in range(D_ae)] +
                          [f'nmf_mean_5x5_{i}' for i in range(K_nmf)] +
                          [f'nmf_std_5x5_{i}' for i in range(K_nmf)])

    try: test_df = pd.read_csv(TEST_CSV)
    except FileNotFoundError: print(f"ERROR: Test file not found at {TEST_CSV}"); return

    patient_ids = test_df['patient_id'].unique()
    print(f"Found {len(patient_ids)} test patients for fold {fold_id}.")

    # =========================================================================
    # Phase 1: Generation & Evaluation (Combined Loop)
    # =========================================================================
    print(f"\n--- Generating CB V1 Pixel-Wise Prob Maps & Evaluating ---")
    all_metrics = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        for patient_id in tqdm(patient_ids, desc="Evaluating Patients (Pixel-Wise)"):
            patient_id_str = str(patient_id)
            try:
                 patient_folder_name = get_patient_folder_name(patient_id, MANIFEST_PATH)
            except FileNotFoundError:
                 print(f"Warning: Could not find folder name for {patient_id_str}. Skipping.")
                 continue

            # --- Load NMF, AE Features, and GT ---
            nmf_path = os.path.join(_FEATURES_DIR, patient_folder_name, 'nmf_k15.npy')
            ae_path = os.path.join(_FEATURES_DIR, patient_folder_name, 'ae_embeddings_d32.npy')
            gt_path = os.path.join(GT_DIR, patient_folder_name, f'{patient_folder_name}_ground_truth.npy')

            if not all(os.path.exists(p) for p in [nmf_path, ae_path, gt_path]):
                print(f"Warning: Missing NMF, AE, or GT file for {patient_folder_name}. Skipping.")
                continue

            try:
                nmf_features = np.load(nmf_path); ae_features = np.load(ae_path); gt_map = np.load(gt_path)
                H, W, _ = nmf_features.shape
            except Exception as e:
                print(f"Error loading files for patient {patient_folder_name}: {e}")
                continue

            # --- Create Feature Matrix (NMF+AE+Neigh) ---
            window_size = 5; window_shape = (window_size, window_size, 1)
            nmf_mean = uniform_filter(nmf_features, size=window_shape, mode='reflect')
            nmf_sqr = nmf_features**2; nmf_mean_sqr = uniform_filter(nmf_sqr, size=window_shape, mode='reflect')
            nmf_var = nmf_mean_sqr - (nmf_mean**2); nmf_var[nmf_var < 0] = 0; nmf_std = np.sqrt(nmf_var)
            pixel_features = np.concatenate((nmf_features, ae_features, nmf_mean, nmf_std), axis=-1)
            pixel_features_flat = pixel_features.reshape(-1, len(feature_names_list))

            # --- Predict with CB Model ---
            pixel_features_df = pd.DataFrame(pixel_features_flat, columns=feature_names_list)
            cb_probs_flat = cb_model.predict_proba(pixel_features_df)
            cb_probs_map = cb_probs_flat.reshape(H, W, -1) # (H, W, 4)
            cb_pred_map = np.argmax(cb_probs_map, axis=-1).astype(np.uint8) # Labels 0, 1, 2, 3

            # --- Apply Filter ---
            cb_labels_float = cb_pred_map.astype(np.float32)
            filtered_map_float = cv2.bilateralFilter(src=cb_labels_float, d=9, sigmaColor=75, sigmaSpace=75)
            filtered_pred_map = np.round(filtered_map_float).astype(np.uint8)

            # =========================================================================
            # Save the probability map
            # =========================================================================
            pred_save_dir = os.path.join(_OUTPUT_DIR, patient_folder_name)
            os.makedirs(pred_save_dir, exist_ok=True)
            np.save(os.path.join(pred_save_dir, f"cb_v1_prob_map_fold{fold_id}.npy"), cb_probs_map) # Save (H, W, 4)
            # =========================================================================

            # --- Calculate Metrics (on filtered labels) ---
            patient_metrics = calculate_metrics(gt_map, filtered_pred_map, num_classes=4, tumor_class=2)
            patient_metrics['patient_id'] = patient_id
            all_metrics.append(patient_metrics)

    # --- 3. Aggregate and Print Results ---
    if not all_metrics:
        print("No metrics calculated. Please check file paths and generated predictions.")
        return

    metrics_df = pd.DataFrame(all_metrics)
    print(f"\n--- Final CB V1 PIXEL-WISE Results for Fold {fold_id} ---")
    
    mean_dice = metrics_df['dice'].dropna().mean(); std_dice = metrics_df['dice'].dropna().std()
    mean_sens = metrics_df['sensitivity'].dropna().mean(); std_sens = metrics_df['sensitivity'].dropna().std()
    mean_spec = metrics_df['specificity'].dropna().mean(); std_spec = metrics_df['specificity'].dropna().std()
    mean_iou = metrics_df['iou'].dropna().mean(); std_iou = metrics_df['iou'].dropna().std()

    print("\n--- Per-Patient CB V1 PIXEL-WISE Metrics ---")
    print(metrics_df.to_string())
    print("\n--- Aggregated CB V1 PIXEL-WISE Metrics (Mean ± Std Dev) ---")
    print(f"Tumor Dice:         {mean_dice:.4f} ± {std_dice:.4f}")
    print(f"Tumor Sensitivity:  {mean_sens:.4f} ± {std_sens:.4f}")
    print(f"Tumor Specificity:  {mean_spec:.4f} ± {std_spec:.4f}")
    print(f"Tumor IoU:          {mean_iou:.4f} ± {std_iou:.4f}")
    print("------------------------------------------")

if __name__ == '__main__':
    FOLD_TO_EVALUATE = 0
    evaluate_cb_pixelwise_and_save_probs(FOLD_TO_EVALUATE)