# src/training/train_catboost_patch_tuned.py
# (V2 - Trains the final TUNED CatBoost-Patch model)

import numpy as np
import pandas as pd
import os
import sys
from catboost import CatBoostClassifier, Pool
from sklearn.utils.class_weight import compute_class_weight
import joblib
from tqdm import tqdm

# --- Add project root to path ---
_THIS_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_SCRIPT_DIR, '..', '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# --- Import from our dataset script ---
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
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# =============================================================================
# --- Parameters found by Optuna (Tuned for Tumor F1) ---
# =============================================================================
BEST_PARAMS = {
    'depth': 10,
    'learning_rate': 0.0449268404760338,
    'l2_leaf_reg': 4.518285031205075,
    'subsample': 0.6815865303808567,
    'bootstrap_type': 'Bernoulli', # Required for subsample
}
# =============================================================================

def train_final_tuned_patch_model(fold_id=0, best_params=None):
    """
    Trains the final tuned CatBoost-Patch model on Fold 0.
    """
    if best_params is None:
        print("Error: Best parameters not provided.")
        return

    print(f"--- Starting FINAL Tuned CatBoost-Patch Training for Fold {fold_id} ---")
    print("Using parameters from Optuna (Tuned for Tumor F1):")
    for key, value in best_params.items():
        print(f"  {key}: {value}")

    # --- 1. Load Patient IDs ---
    TRAIN_CSV = os.path.join(_PROJECT_ROOT, f'train_fold_{fold_id}.csv')
    VAL_CSV = os.path.join(_PROJECT_ROOT, f'val_fold_{fold_id}.csv')
    
    train_df = pd.read_csv(TRAIN_CSV)
    train_patient_ids = train_df['patient_id'].unique()
    
    val_df = pd.read_csv(VAL_CSV)
    val_patient_ids = val_df['patient_id'].unique()

    # --- 2. Create Feature Matrices ---
    print("Creating training feature matrix (this will take time)...")
    X_train, y_train_orig, feature_names = create_spatial_feature_matrix(
        train_patient_ids, MANIFEST_PATH, NMF_K, AE_DIM, PATCH_SIZE
    )
    
    print("Creating validation feature matrix...")
    X_val, y_val_orig, _ = create_spatial_feature_matrix(
        val_patient_ids, MANIFEST_PATH, NMF_K, AE_DIM, PATCH_SIZE
    )
    
    if X_train.size == 0 or X_val.size == 0:
        print("ERROR: No data was loaded for training or validation. Exiting.")
        return

    # --- 3. Remap Labels ---
    y_train = y_train_orig - 1
    y_val = y_val_orig - 1
    print("Label remapping complete.")

    # --- 4. Calculate Class Weights ---
    class_labels = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=class_labels, y=y_train)
    class_weights_dict = dict(zip(class_labels, weights))
    print(f"Using class weights: {class_weights_dict}")

    # --- 5. Create CatBoost Pools ---
    print("Creating CatBoost pools...")
    train_pool = Pool(data=X_train, label=y_train, feature_names=feature_names)
    val_pool = Pool(data=X_val, label=y_val, feature_names=feature_names)

    # --- 6. Initialize and Train Model ---
    model_params = {
        'iterations': 2000, 
        'loss_function': 'MultiClass',
        'eval_metric': 'TotalF1', # Use TotalF1 for early stopping
        'random_seed': 42,
        'early_stopping_rounds': 100, 
        'class_weights': class_weights_dict,
        'verbose': 100 
    }
    model_params.update(best_params) # Add our tuned parameters

    model = CatBoostClassifier(**model_params)

    print("\nStarting final 'Tuned CatBoost-Patch' model training...")
    model.fit(train_pool, eval_set=val_pool)

    # --- 7. Save Final Tuned Model ---
    # =========================================================================
    # Save to a new file to distinguish from the untuned patch model
    # =========================================================================
    MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, f'catboost_fold_{fold_id}_tuned_patch_model.cbm')
    model.save_model(MODEL_SAVE_PATH)
    
    print(f"\n--- Training Complete ---")
    print(f"Best iteration: {model.get_best_iteration()}")
    print(f"Best validation score (TotalF1): {model.get_best_score()['validation']['TotalF1']:.6f}")
    print(f"✅ Final 'Tuned CatBoost-Patch' model saved to: {MODEL_SAVE_PATH}")


if __name__ == '__main__':
    train_final_tuned_patch_model(fold_id=0, best_params=BEST_PARAMS)