# src/evaluation/evaluate_cb_patch_fused.py
# Evaluates the "CatBoost-Patch" model *with* HKM fusion.

import numpy as np
import pandas as pd
import os
import sys
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import joblib
from tqdm import tqdm
from scipy.stats import mode as scipy_mode # For majority voting

# --- Add project root to path ---
_THIS_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_SCRIPT_DIR, '..', '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# --- Import from our project scripts ---
try:
    from src.data_utils.patch_context_dataset import (
        create_spatial_feature_matrix,
        MANIFEST_PATH, NMF_K, AE_DIM, PATCH_SIZE
    )
    from src.models.hkm_segmentation import apply_hkm # Import HKM function
    from src.models.ensemble_fuse import get_patient_folder_name # Import folder helper
except ImportError as e:
    print(f"ERROR: Could not import required modules: {e}")
    sys.exit(1)

# --- Define paths ---
MODEL_SAVE_DIR = os.path.join(_PROJECT_ROOT, 'results', 'models')
DATA_PROCESSED_DIR = os.path.join(_PROJECT_ROOT, 'data_processed')
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, 'results', 'cb_patch_fused_predictions') # New output folder
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Helper function to calculate metrics
def calculate_tumor_metrics(y_true, y_pred, tumor_class_index=1):
    """Calculates detailed metrics for the tumor class."""
    gt_binary = (y_true == tumor_class_index)
    pred_binary = (y_pred == tumor_class_index)

    tp = np.sum(gt_binary & pred_binary)
    fp = np.sum(~gt_binary & pred_binary)
    fn = np.sum(gt_binary & ~pred_binary)
    tn = np.sum(~gt_binary & ~pred_binary) 

    dice = (2 * tp) / (2 * tp + fp + fn + 1e-7)
    sensitivity = tp / (tp + fn + 1e-7)
    specificity = tn / (tn + fp + 1e-7) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp + 1e-7)
    iou = tp / (tp + fp + fn + 1e-7)
    
    return {
        "Dice": dice,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Precision": precision,
        "IoU": iou
    }

# --- Main Evaluation Function ---
def evaluate_patch_model_fused(fold_id=0):
    """
    Evaluates the trained CatBoost-Patch model on the test set for Fold 0,
    applying HKM fusion.
    """
    print(f"--- Starting CatBoost-Patch + HKM FUSION Evaluation for Fold {fold_id} ---")

    # --- 1. Load Test Patient IDs ---
    TEST_CSV = os.path.join(_PROJECT_ROOT, f'test_fold_{fold_id}.csv')
    try:
        test_df = pd.read_csv(TEST_CSV)
        test_patient_ids = test_df['patient_id'].unique()
        print(f"Found {len(test_patient_ids)} test patients.")
    except FileNotFoundError:
        print(f"ERROR: Test file not found at {TEST_CSV}")
        return

    # --- 2. Load Model ---
    MODEL_PATH = os.path.join(MODEL_SAVE_DIR, f'catboost_fold_{fold_id}_patch_model.cbm')
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found: {MODEL_PATH}")
        return
        
    print(f"Loading model: {MODEL_PATH}")
    model = CatBoostClassifier()
    model.load_model(MODEL_PATH)
    
    # --- 3. Create placeholder for all features & labels ---
    all_fused_preds = []
    all_gts_remapped = [] # We will store remapped GT for metrics
    all_gts_original = [] # Store original GT for non-bg filtering
    
    print("\n--- Generating Fused Predictions for Test Set ---")
    
    for patient_id in tqdm(test_patient_ids, desc="Fusing and Evaluating Patients"):
        patient_id_str = str(patient_id)
        try:
            patient_folder_name = get_patient_folder_name(patient_id_str, MANIFEST_PATH)
        except FileNotFoundError:
            print(f"Warning: Skipping {patient_id_str}, folder name not found.")
            continue
            
        # --- A. Create Feature Matrix (for this patient only) ---
        print(f"\nProcessing patient: {patient_folder_name}")
        print("  Creating feature matrix...")
        X_test, y_test_orig, feature_names = create_spatial_feature_matrix(
            [patient_id], MANIFEST_PATH, NMF_K, AE_DIM, PATCH_SIZE
        )
        
        if X_test.size == 0:
            print(f"Warning: No features loaded for {patient_folder_name}. Skipping.")
            continue
            
        # Remap original GT labels [1,2,3,4] -> [0,1,2,3]
        y_test_remapped = y_test_orig - 1
        
        # --- B. Generate Pixel-wise Predictions ---
        print("  Generating pixel-wise predictions...")
        test_pool = Pool(data=X_test, feature_names=feature_names)
        y_pred_flat = model.predict(test_pool).flatten() # (N_pixels,)
        
        # --- C. Load Reflectance and GT Map (Full Size) ---
        print("  Loading full-size maps for fusion...")
        try:
            gt_path = os.path.join(DATA_PROCESSED_DIR, patient_folder_name, f'{patient_folder_name}_ground_truth.npy')
            reflectance_path = os.path.join(DATA_PROCESSED_DIR, patient_folder_name, f'{patient_folder_name}_reflectance.npy')
            gt_map_full = np.load(gt_path) # (H, W) with labels 0-4
            reflectance_cube = np.load(reflectance_path)
            H, W = gt_map_full.shape
        except Exception as e:
            print(f"Error loading full maps for {patient_folder_name}: {e}")
            continue
            
        # --- D. Reconstruct the Pixel-wise Prediction Map ---
        # Create an empty map (H, W) and fill it with predictions
        pred_map_pixelwise = np.zeros(H * W, dtype=np.uint8) 
        non_bg_mask_flat = (gt_map_full.flatten() != 0)
        pred_map_pixelwise[non_bg_mask_flat] = y_pred_flat # Place predictions
        pred_map_pixelwise = pred_map_pixelwise.reshape(H, W) # (H, W) with labels 0-3
        
        # --- E. Run HKM ---
        print("  Running HKM...")
        hkm_map = apply_hkm(reflectance_cube, n_clusters=150)
        
        # --- F. Apply Majority Vote Fusion ---
        print("  Applying majority vote fusion...")
        fused_map = np.zeros_like(hkm_map)
        
        for region_id in np.unique(hkm_map):
            if region_id == 0: continue # Skip background region
            region_mask = (hkm_map == region_id)
            
            # Get all pixel-wise predictions within this region
            # Exclude background pixels (value 0) from the voting
            valid_pixels_in_region_mask = region_mask & (pred_map_pixelwise != 0) # This might be too strict if 0 is a valid class
            
            # Let's vote using ALL pixels in the region, including predicted background (0)
            pixels_in_region = pred_map_pixelwise[region_mask]
            
            if pixels_in_region.size > 0:
                # Find the most frequent prediction (the mode)
                majority_label = scipy_mode(pixels_in_region, keepdims=True)[0][0]
                fused_map[region_mask] = majority_label
            else:
                fused_map[region_mask] = 0 # Assign to background if region is empty
        
        # --- G. Store Results for Final Metrics ---
        all_fused_preds.append(fused_map.flatten())
        all_gts_original.append(gt_map_full.flatten()) # Store original 0-4 labels
        
    print("\n--- Prediction and Fusion Complete ---")

    # --- 4. Calculate Final Metrics ---
    if not all_fused_preds:
        print("ERROR: No fused predictions were generated. Exiting.")
        return

    # Concatenate all patient maps into one giant array
    y_pred_final = np.concatenate(all_fused_preds)
    y_true_final_orig = np.concatenate(all_gts_original)
    
    # Remap GT [1,2,3,4] -> [0,1,2,3]
    y_true_final_remapped = np.copy(y_true_final_orig)
    y_true_final_remapped[y_true_final_orig > 0] = y_true_final_orig[y_true_final_orig > 0] - 1
    
    # Filter out original background (label 0)
    non_bg_mask_final = (y_true_final_orig != 0)
    
    y_true_eval = y_true_final_remapped[non_bg_mask_final]
    y_pred_eval = y_pred_final[non_bg_mask_final]
    
    labels = [0, 1, 2, 3]
    target_names = ["Class 1 (Normal)", "Class 2 (Tumor)", "Class 3 (Vessel)", "Class 4 (Other)"]
    tumor_class_index = 1 # Remapped tumor index

    print("\n--- Classification Report (FUSED Test Set, Pixel-wise, Non-Background) ---")
    print(classification_report(y_true_eval, y_pred_eval, labels=labels, target_names=target_names, zero_division=0))

    print("\n--- Confusion Matrix (FUSED Test Set, Pixel-wise, Non-Background) ---")
    print(f"(Rows=True, Cols=Pred, Labels={target_names})")
    print(confusion_matrix(y_true_eval, y_pred_eval, labels=labels))
    
    # --- Calculate Specific Tumor Metrics ---
    print("\n--- Aggregated FUSED Tumor-Specific Metrics ---")
    
    tumor_metrics = calculate_tumor_metrics(y_true_eval, y_pred_eval, tumor_class_index=tumor_class_index)
    
    print(f"Tumor (Class 2) Dice:     {tumor_metrics['Dice']:.4f}")
    print(f"Tumor (Class 2) Sensitivity: {tumor_metrics['Sensitivity']:.4f}")
    print(f"Tumor (Class 2) Precision:   {tumor_metrics['Precision']:.4f}")
    print(f"Tumor (Class 2) Specificity: {tumor_metrics['Specificity']:.4f}")
    print(f"Tumor (Class 2) IoU:         {tumor_metrics['IoU']:.4f}")
    print("------------------------------------------")

if __name__ == '__main__':
    evaluate_patch_model_fused(fold_id=0)