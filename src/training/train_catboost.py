# src/training/train_catboost.py (v_scaled_v1 - With StandardScaler)

import numpy as np
import pandas as pd
import os
import joblib # For saving the scaler
from catboost import CatBoostClassifier, Pool
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler # <-- Added import
from src.data_utils.pixel_feature_dataset import PixelFeatureDataset
from tqdm import tqdm

def get_training_data(dataset, patient_ids_to_load):
    """
    Filters data using the dataset's get_data method.
    Assumes dataset loads NMF, AE, and Neighborhood features.
    """
    X, y = dataset.get_data(patient_ids_to_load)
    # Map labels [1, 2, 3, 4] -> [0, 1, 2, 3]
    y = y - 1
    return X, y

def train_scaled_v1_fold(fold_id=0): # Renamed function
    """
    Trains a scaled v1 model for a specific fold using StandardScaler and class_weights.
    Uses NMF + AE + Neighborhood features.
    """
    print(f"\n--- Starting SCALED V1 Training for Fold {fold_id} (NMF+AE+Neigh) ---")

    # --- 1. Define Paths ---
    THIS_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    SRC_DIR = os.path.dirname(THIS_SCRIPT_DIR)
    BASE_DIR = os.path.dirname(SRC_DIR) # Project Root

    TRAIN_CSV = os.path.join(BASE_DIR, f'train_fold_{fold_id}.csv')
    VAL_CSV = os.path.join(BASE_DIR, f'val_fold_{fold_id}.csv')
    MANIFEST_PATH = os.path.join(BASE_DIR, 'manifest.csv')
    # =========================================================================
    # Path for saving the scaler
    SCALER_SAVE_DIR = os.path.join(BASE_DIR, 'results', 'scalers')
    os.makedirs(SCALER_SAVE_DIR, exist_ok=True)
    SCALER_SAVE_PATH = os.path.join(SCALER_SAVE_DIR, f'scaler_fold_{fold_id}.pkl')
    # =========================================================================

    # --- 2. Initialize Dataset (Load ALL features) ---
    print(f"Initializing PixelFeatureDataset from: {MANIFEST_PATH}")
    dataset = PixelFeatureDataset(
        MANIFEST_PATH,
        use_neighborhood=True,
        use_ae=True
    )

    feature_names = dataset.get_feature_names()
    print(f"Loading {len(feature_names)} features (NMF+AE+Neighborhood).")

    # --- 3. Load Data ---
    print("Loading training data...")
    train_df = pd.read_csv(TRAIN_CSV)
    train_patient_ids = train_df['patient_id'].unique()
    X_train, y_train = get_training_data(dataset, train_patient_ids)

    print("Loading validation data...")
    val_df = pd.read_csv(VAL_CSV)
    val_patient_ids = val_df['patient_id'].unique()
    X_val, y_val = get_training_data(dataset, val_patient_ids)

    print(f"Training data shape: {X_train.shape}")
    print(f"Validation data shape: {X_val.shape}")

    # =========================================================================
    # THIS IS THE CHANGE: Fit and apply StandardScaler
    # =========================================================================
    print("Fitting StandardScaler on training data...")
    scaler = StandardScaler()
    scaler.fit(X_train) # Fit ONLY on training data

    print(f"Saving scaler to: {SCALER_SAVE_PATH}")
    joblib.dump(scaler, SCALER_SAVE_PATH)

    print("Applying scaling to training and validation data...")
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    print("Scaling complete.")
    # =========================================================================

    # --- 4. Create CatBoost Pools (using SCALED data) ---
    train_pool = Pool(data=X_train_scaled, label=y_train, feature_names=feature_names)
    val_pool = Pool(data=X_val_scaled, label=y_val, feature_names=feature_names)

    # --- 5. Calculate Class Weights ---
    class_labels = np.unique(y_train)
    print(f"Calculating balanced class weights for labels: {class_labels}")
    weights = compute_class_weight(class_weight='balanced', classes=class_labels, y=y_train)
    class_weights_dict = dict(zip(class_labels, weights))
    print(f"Using class weights: {class_weights_dict}")

    # --- 6. Initialize and Train Model ---
    model = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.05,
        depth=10,
        loss_function='MultiClass',
        eval_metric='TotalF1',
        random_seed=42,
        early_stopping_rounds=100,
        class_weights=class_weights_dict, # Use calculated weights
        verbose=100
    )

    print("\nStarting model training (Scaled V1)...")
    model.fit(train_pool, eval_set=val_pool) # Train on scaled data

    # --- 7. Save Scaled Model ---
    # =========================================================================
    # Save to a new '_scaled_v1' file
    # =========================================================================
    SCALED_MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'results', 'models', f'catboost_fold_{fold_id}_scaled_v1.cbm')

    model.save_model(SCALED_MODEL_SAVE_PATH)
    print(f"\n✅ Scaled V1 model saved successfully to: {SCALED_MODEL_SAVE_PATH}")

if __name__ == '__main__':
    # Re-train fold 0 with scaling
    train_scaled_v1_fold(fold_id=0)