import numpy as np
import pandas as pd
import os
from catboost import CatBoostClassifier, Pool
from sklearn.utils.class_weight import compute_class_weight
from src.data_utils.pixel_feature_dataset import PixelFeatureDataset
from tqdm import tqdm

def get_training_data(dataset, patient_ids_to_load):
    """
    Filters data using the dataset's get_data method
    """
    # This uses the method we confirmed from your file
    X, y = dataset.get_data(patient_ids_to_load)
    
    # Map labels [1, 2, 3, 4] -> [0, 1, 2, 3]
    y = y - 1 
    return X, y

def train_fold(fold_id=0):
    """
    Trains a new v2 model for a specific fold, excluding AE features.
    """
    print(f"\n--- Starting v2 Training for Fold {fold_id} (AE Features Excluded) ---")
    
    # --- 1. Define Paths ---
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    
    TRAIN_CSV = os.path.join(BASE_DIR, f'train_fold_{fold_id}.csv')
    VAL_CSV = os.path.join(BASE_DIR, f'val_fold_{fold_id}.csv')
    MANIFEST_PATH = os.path.join(BASE_DIR, 'manifest.csv')
    
    # --- 2. Initialize Dataset (THE KEY CHANGE) ---
    print(f"Initializing PixelFeatureDataset from: {MANIFEST_PATH}")
    
    # <-- THIS IS THE CHANGE
    # We are explicitly setting use_ae=False.
    # This will load only NMF + Neighborhood features.
    dataset = PixelFeatureDataset(
        MANIFEST_PATH, 
        use_neighborhood=True, 
        use_ae=False 
    )
    
    # Get the shorter feature list (47 features)
    feature_names = dataset.get_feature_names()
    print(f"Training with {len(feature_names)} features (AE features EXCLUDED).")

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

    # --- 4. Create CatBoost Pools ---
    train_pool = Pool(data=X_train, label=y_train, feature_names=feature_names)
    val_pool = Pool(data=X_val, label=y_val, feature_names=feature_names)

    # --- 5. Calculate Class Weights ---
    class_labels = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=class_labels, y=y_train)
    class_weights = dict(zip(class_labels, weights))
    print(f"Using class weights: {class_weights}")

    # --- 6. Initialize and Train Model ---
    # (Using the same parameters as your original script)
    model = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.05,
        depth=10,
        loss_function='MultiClass',
        eval_metric='TotalF1',
        random_seed=42,
        # task_type="GPU", # Commented out to ensure it runs on CPU or GPU
        early_stopping_rounds=100,
        class_weights=class_weights,
        verbose=100
    )

    print("\nStarting model training...")
    model.fit(train_pool, eval_set=val_pool)

    # --- 7. Save New Model ---
    # <-- THIS IS THE CHANGE
    # We save to a new '_v2' file
    NEW_MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'results', 'models', f'catboost_fold_{fold_id}_v2.cbm')
    
    model.save_model(NEW_MODEL_SAVE_PATH)
    print(f"\n✅ New v2 model saved successfully to: {NEW_MODEL_SAVE_PATH}")

if __name__ == '__main__':
    # We'll just re-train fold 0 for now to test our fix
    train_fold(fold_id=0)