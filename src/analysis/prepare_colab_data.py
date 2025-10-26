import numpy as np
import pandas as pd
import os
import joblib
from tqdm import tqdm

# --- Import your dataset utility ---
from src.data_utils.pixel_feature_dataset import PixelFeatureDataset

# =============================================================================
# HELPER FUNCTION — This is the same one from the SHAP script
# =============================================================================
def get_training_data(dataset, patient_ids_to_load):
    X_all, y_all = [], []
    patient_set = set(patient_ids_to_load)
    print("Filtering in-memory data for test patients...")
    for i in tqdm(range(len(dataset.labels)), desc="Filtering pixels"):
        if dataset.patient_ids[i] in patient_set:
            X_all.append(dataset.features[i])
            y_all.append(dataset.labels[i])
    if not X_all:
        raise ValueError("No data found for the given test patient IDs.")
    X = np.stack(X_all, axis=0)
    y = np.stack(y_all, axis=0)
    y = y - 1 # Map [1,2,3,4] -> [0,1,2,3]
    return X, y

# =============================================================================
# MAIN SCRIPT
# =============================================================================
def prepare_data(fold_id=0, n_samples=50000):
    print(f"--- Preparing Colab Data Packet for Fold {fold_id} ---")

    # --- 1. Define Paths ---
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    TEST_CSV = os.path.join(BASE_DIR, f'test_fold_{fold_id}.csv')
    MANIFEST_PATH = os.path.join(BASE_DIR, 'manifest.csv')
    OUTPUT_FILE = os.path.join(BASE_DIR, 'results', 'colab_test_data.pkl')
    
    # =========================================================================
    # THIS IS THE FIX:
    # Defining the feature names exactly as the model expects them.
    # =========================================================================
    print("Defining corrected feature names...")
    nmf_features = [f'NMF_{i}' for i in range(15)]
    ae_features = [f'AE_{i}' for i in range(32)]
    neighborhood_features = [f'NMF_Mean_{i}' for i in range(15)] + [f'NMF_Std_{i}' for i in range(15)]
    all_feature_names = nmf_features + ae_features + neighborhood_features
    print(f"Total features: {len(all_feature_names)}")
    # =========================================================================
    
    # --- 3. Load Test Patients ---
    print("Loading test patient IDs...")
    test_df = pd.read_csv(TEST_CSV)
    test_patient_ids = test_df['patient_id'].unique()

    print(f"Initializing PixelFeatureDataset from: {MANIFEST_PATH}")
    dataset = PixelFeatureDataset(MANIFEST_PATH) 

    # --- 4. Filter for Test Patients ---
    X_test, y_test = get_training_data(dataset, test_patient_ids)
    print(f"Loaded {X_test.shape[0]} non-background test pixels.")

    # --- 5. Sample Data ---
    print(f"Sampling {n_samples} pixels...")
    indices = np.random.choice(X_test.shape[0], n_samples, replace=False)
    X_sample = X_test[indices]
    
    # --- 6. Package and Save Data ---
    print("Packaging data with corrected feature names...")
    data_packet = {
        'X_sample_df': pd.DataFrame(X_sample, columns=all_feature_names),
        'feature_names': all_feature_names,
        'tumor_class_index': 1 # (label 2 -> index 1)
    }
    
    joblib.dump(data_packet, OUTPUT_FILE)
    print(f"\n✅ Data packet saved successfully to: {OUTPUT_FILE}")

if __name__ == '__main__':
    prepare_data(fold_id=0, n_samples=50000)