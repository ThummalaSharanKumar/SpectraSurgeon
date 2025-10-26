# src/evaluation/evaluate_cb_patch_tuned.py
# Evaluates the new "TUNED CatBoost-Patch" model.

import numpy as np
import pandas as pd
import os
import sys
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import joblib
from tqdm import tqdm

# --- Add project root to path ---
_THIS_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_SCRIPT_DIR, '..', '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# --- Import from our new dataset script ---
try:
    from src.data_utils.patch_context_dataset import (
        create_spatial_feature_matrix,
        MANIFEST_PATH, NMF_K, AE_DIM, PATCH_SIZE
    )
except ImportError as e:
    print(f"ERROR: Could not import from patch_context_dataset: {e}")
    sys.exit(1)

# --- Define paths ---
MODEL_SAVE_DIR = os.path.join(_PROJECT_ROOT, 'results', 'models')

# Helper function to calculate metrics
def calculate_tumor_metrics(y_true, y_pred, tumor_class_index=1):
    """Calculates detailed metrics for the tumor class."""
    gt_binary = (y_true == tumor_class_index)
    pred_binary = (y_pred == tumor_class_index)

    tp = np.sum(gt_binary & pred_binary)
    fp = np.sum(~gt_binary & pred_binary)
    fn = np.sum(gt_binary & ~pred_binary)
    # Specificity is relative to all OTHER non-background classes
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
def evaluate_tuned_patch_model(fold_id=0):
    """
    Evaluates the trained CatBoost-Patch model on the test set for Fold 0.
    """
    print(f"--- Starting TUNED CatBoost-Patch Evaluation for Fold {fold_id} ---")

    # --- 1. Load Test Patient IDs ---
    TEST_CSV = os.path.join(_PROJECT_ROOT, f'test_fold_{fold_id}.csv')
    try:
        test_df = pd.read_csv(TEST_CSV)
        test_patient_ids = test_df['patient_id'].unique()
        print(f"Found {len(test_patient_ids)} test patients.")
    except FileNotFoundError:
        print(f"ERROR: Test file not found at {TEST_CSV}")
        return

    # --- 2. Create Test Feature Matrix ---
    print("Creating test feature matrix (this will take time)...")
    X_test, y_test_orig, feature_names = create_spatial_feature_matrix(
        test_patient_ids, MANIFEST_PATH, NMF_K, AE_DIM, PATCH_SIZE
    )
    
    if X_test.size == 0:
        print("ERROR: No test data was loaded. Exiting.")
        return

    # --- 3. Remap Labels ---
    # Map [1, 2, 3, 4] -> [0, 1, 2, 3]
    y_test = y_test_orig - 1
    print("Test data loading and remapping complete.")
    print(f"Test features shape: {X_test.shape}")
    print(f"Test labels shape: {y_test.shape}")


    # --- 4. Load Model ---
    # =========================================================================
    # THIS IS THE CHANGE: Load the TUNED model
    # =========================================================================
    MODEL_PATH = os.path.join(MODEL_SAVE_DIR, f'catboost_fold_{fold_id}_tuned_patch_model.cbm')
    # =========================================================================
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found: {MODEL_PATH}")
        return
        
    print(f"Loading model: {MODEL_PATH}")
    model = CatBoostClassifier()
    model.load_model(MODEL_PATH)
    
    # --- 5. Generate Predictions ---
    print("Generating predictions on test set...")
    # Create Pool object with feature names to ensure compatibility
    test_pool = Pool(data=X_test, label=y_test, feature_names=feature_names)
    y_pred = model.predict(test_pool).flatten() # (N_pixels,)
    
    print("Prediction complete.")

    # --- 6. Calculate Metrics ---
    labels = [0, 1, 2, 3]
    target_names = ["Class 1 (Normal)", "Class 2 (Tumor)", "Class 3 (Vessel)", "Class 4 (Other)"]
    tumor_class_index = 1 # This is the remapped label for Tumor

    print("\n--- Classification Report (Test Set, Pixel-wise, Non-Background) ---")
    print(classification_report(y_test, y_pred, labels=labels, target_names=target_names, zero_division=0))

    print("\n--- Confusion Matrix (Test Set, Pixel-wise, Non-Background) ---")
    print(f"(Rows=True, Cols=Pred, Labels={target_names})")
    print(confusion_matrix(y_test, y_pred, labels=labels))
    
    # --- Calculate Specific Tumor Metrics ---
    print("\n--- Aggregated Tumor-Specific Metrics ---")
    
    tumor_metrics = calculate_tumor_metrics(y_test, y_pred, tumor_class_index=tumor_class_index)
    
    print(f"Tumor (Class 2) Dice:     {tumor_metrics['Dice']:.4f}")
    print(f"Tumor (Class 2) Sensitivity: {tumor_metrics['Sensitivity']:.4f}")
    print(f"Tumor (Class 2) Precision:   {tumor_metrics['Precision']:.4f}")
    print(f"Tumor (Class 2) Specificity: {tumor_metrics['Specificity']:.4f}")
    print(f"Tumor (Class 2) IoU:         {tumor_metrics['IoU']:.4f}")
    print("------------------------------------------")


if __name__ == '__main__':
    evaluate_tuned_patch_model(fold_id=0)