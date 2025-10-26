# src/training/train_catboost_tuned_v1.py

import numpy as np
import pandas as pd
import os
import joblib
from catboost import CatBoostClassifier, Pool
from sklearn.utils.class_weight import compute_class_weight
# Ensure PixelFeatureDataset can be imported
try:
    from src.data_utils.pixel_feature_dataset import PixelFeatureDataset
except ImportError:
    print("Error: Could not import PixelFeatureDataset. Check PYTHONPATH or script location.")
    import sys
    _THIS_SCRIPT_DIR_FALLBACK = os.path.dirname(os.path.abspath(__file__))
    _SRC_DIR_FALLBACK = os.path.dirname(_THIS_SCRIPT_DIR_FALLBACK)
    _BASE_DIR_FALLBACK = os.path.dirname(_SRC_DIR_FALLBACK)
    if _BASE_DIR_FALLBACK not in sys.path:
        sys.path.insert(0, _BASE_DIR_FALLBACK)
    from src.data_utils.pixel_feature_dataset import PixelFeatureDataset

from tqdm import tqdm

# --- Define Global Paths ---
_THIS_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_THIS_SCRIPT_DIR)
_BASE_DIR = os.path.dirname(_SRC_DIR) # Project Root
_MANIFEST_PATH = os.path.join(_BASE_DIR, 'manifest.csv')
_RESULTS_MODELS_DIR = os.path.join(_BASE_DIR, 'results', 'models')


def get_training_data(dataset, patient_ids_to_load):
    """Filters data using the dataset's get_data method."""
    X, y = dataset.get_data(patient_ids_to_load)
    y = y - 1 # Map [1, 2, 3, 4] -> [0, 1, 2, 3]
    return X, y

def train_final_tuned_v1_fold(fold_id=0, best_params=None):
    """
    Trains the final tuned v1 model for a specific fold using best parameters.
    Uses NMF + AE + Neighborhood features.
    """
    if best_params is None:
        print("Error: Best parameters not provided.")
        return

    print(f"\n--- Starting FINAL Tuned V1 Training for Fold {fold_id} (NMF+AE+Neigh) ---")
    print("Using parameters from Optuna:")
    for key, value in best_params.items():
        print(f"  {key}: {value}")

    # --- 1. Define Paths ---
    TRAIN_CSV = os.path.join(_BASE_DIR, f'train_fold_{fold_id}.csv')
    VAL_CSV = os.path.join(_BASE_DIR, f'val_fold_{fold_id}.csv')

    # --- 2. Initialize Dataset (Load ALL features) ---
    print(f"Initializing PixelFeatureDataset from: {_MANIFEST_PATH}")
    dataset = PixelFeatureDataset(
        _MANIFEST_PATH,
        use_neighborhood=True,
        use_ae=True
    )
    feature_names = dataset.get_feature_names()
    print(f"Training with {len(feature_names)} features.")

    # --- 3. Load Data ---
    print("Loading training data...")
    train_df = pd.read_csv(TRAIN_CSV)
    train_patient_ids = train_df['patient_id'].unique()
    X_train, y_train = get_training_data(dataset, train_patient_ids)

    print("Loading validation data...")
    val_df = pd.read_csv(VAL_CSV)
    val_patient_ids = val_df['patient_id'].unique()
    X_val, y_val = get_training_data(dataset, val_patient_ids)
    print("Data loading complete.")

    # --- 4. Create CatBoost Pools ---
    train_pool = Pool(data=X_train, label=y_train, feature_names=feature_names)
    val_pool = Pool(data=X_val, label=y_val, feature_names=feature_names)

    # --- 5. Calculate Class Weights ---
    class_labels = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=class_labels, y=y_train)
    class_weights_dict = dict(zip(class_labels, weights))
    print(f"Using class weights: {class_weights_dict}")

    # --- 6. Initialize Model with Best Parameters ---
    # Combine fixed params with Optuna's best params
    model_params = {
        'iterations': 2000, # Allow potentially longer training with early stopping
        'loss_function': 'MultiClass',
        'eval_metric': 'TotalF1',
        'random_seed': 42,
        'early_stopping_rounds': 100, # Standard early stopping
        'class_weights': class_weights_dict,
        'bootstrap_type': 'Bernoulli', # Ensure this is set
        'verbose': 100 # Show progress during final training
    }
    model_params.update(best_params) # Add/overwrite with Optuna's best

    model = CatBoostClassifier(**model_params)

    # --- 7. Train Final Model ---
    print("\nStarting final model training...")
    model.fit(train_pool, eval_set=val_pool)

    # --- 8. Save Final Tuned Model ---
    FINAL_MODEL_SAVE_PATH = os.path.join(_RESULTS_MODELS_DIR, f'catboost_fold_{fold_id}_tuned_v1.cbm')
    os.makedirs(_RESULTS_MODELS_DIR, exist_ok=True) # Ensure directory exists
    model.save_model(FINAL_MODEL_SAVE_PATH)
    print(f"\n✅ Final Tuned V1 model saved successfully to: {FINAL_MODEL_SAVE_PATH}")
    print(f"Best iteration: {model.get_best_iteration()}")
    print(f"Best validation score (TotalF1): {model.get_best_score()['validation']['TotalF1']:.6f}")


if __name__ == '__main__':
    # --- Parameters found by Optuna ---
    best_params_from_optuna = {
        'depth': 4,
        'learning_rate': 0.02087973191282394,
        'l2_leaf_reg': 1.0253577493360204,
        'subsample': 0.7746112854427106
    }
    # ------------------------------------

    train_final_tuned_v1_fold(fold_id=0, best_params=best_params_from_optuna)