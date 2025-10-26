import numpy as np
import pandas as pd
import os
import shap
import catboost
import matplotlib.pyplot as plt
import joblib
from tqdm import tqdm

# --- Import your dataset utility ---
from src.data_utils.pixel_feature_dataset import PixelFeatureDataset

# =============================================================================
# HELPER FUNCTION — FILTER TEST PATIENTS
# This function will now work because 'dataset.patient_ids' exists.
# =============================================================================
def get_training_data(dataset, patient_ids_to_load):
    """
    Filters the already-loaded data from the dataset object.
    """
    X_all, y_all = [], []

    # Convert patient IDs to a set for faster lookup
    patient_set = set(patient_ids_to_load)

    print("Filtering in-memory data for test patients...")

    # We use the attributes directly, which will now work
    for i in tqdm(range(len(dataset.labels)), desc="Filtering pixels"):
        if dataset.patient_ids[i] in patient_set:
            X_all.append(dataset.features[i])
            y_all.append(dataset.labels[i])

    if not X_all:
        print("⚠️ Warning: No data found for the given test patient IDs.")
        return np.array([]), np.array([])

    # Stack into final numpy arrays
    X = np.stack(X_all, axis=0)
    y = np.stack(y_all, axis=0)

    # Map labels [1, 2, 3, 4] → [0, 1, 2, 3] (for CatBoost indexing)
    y = y - 1

    return X, y

# =============================================================================
# MAIN SHAP ANALYSIS FUNCTION
# =============================================================================
def run_shap_analysis(fold_id=0, n_samples=5000):
    """
    Loads a CatBoost model and test data, runs SHAP explainability,
    and saves the resulting feature importance and summary plots.
    """
    print(f"\n--- Starting SHAP Analysis for Fold {fold_id} ---")

    # --- 1. Define Paths ---
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

    MODEL_PATH = os.path.join(BASE_DIR, 'results', 'models', f'catboost_fold_{fold_id}.cbm')
    TEST_CSV = os.path.join(BASE_DIR, f'test_fold_{fold_id}.csv')
    MANIFEST_PATH = os.path.join(BASE_DIR, 'manifest.csv')
    OUTPUT_DIR = os.path.join(BASE_DIR, 'results', 'explainability')

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Model: {MODEL_PATH}")
    print(f"Test Set: {TEST_CSV}")
    print(f"Output Dir: {OUTPUT_DIR}")

    # --- 2. Define Feature Names ---
    nmf_features = [f'nmf_{i}' for i in range(15)]
    ae_features = [f'ae_{i}' for i in range(32)]
    neighborhood_features = [f'nmf_mean_5x5_{i}' for i in range(15)] + [f'nmf_std_5x5_{i}' for i in range(15)]

    all_feature_names = nmf_features + ae_features + neighborhood_features
    print(f"Total features: {len(all_feature_names)}")

    # --- 3. Load Test Patients ---
    print("Loading test patient IDs...")
    test_df = pd.read_csv(TEST_CSV)
    test_patient_ids = test_df['patient_id'].unique()

    print(f"Initializing PixelFeatureDataset from: {MANIFEST_PATH}")
    # This loads ALL data and will now correctly save patient_ids
    dataset = PixelFeatureDataset(MANIFEST_PATH) 

    # --- 4. Filter for Test Patients ---
    # We call our helper function, which will now succeed
    X_test, y_test = get_training_data(dataset, test_patient_ids)
    print(f"Loaded {X_test.shape[0]} non-background test pixels.")

    # --- 5. Sample Data for SHAP ---
    if X_test.shape[0] == 0:
        print("ERROR: No test pixels were loaded. Cannot run SHAP.")
        return
        
    if X_test.shape[0] > n_samples:
        print(f"Sampling {n_samples} pixels for SHAP analysis...")
        indices = np.random.choice(X_test.shape[0], n_samples, replace=False)
        X_sample = X_test[indices]
        y_sample = y_test[indices]
    else:
        print("Using all available test pixels for SHAP analysis.")
        X_sample = X_test
        y_sample = y_test

    # Convert to DataFrame for SHAP
    X_sample_df = pd.DataFrame(X_sample, columns=all_feature_names)

    # --- 6. Load Model ---
    print("Loading CatBoost model...")
    model = catboost.CatBoostClassifier()
    model.load_model(MODEL_PATH)

    # --- 7. Prepare for SHAP ---
    tumor_class_index = 1  # (label 2 → index 1 after shift)
    print(f"Tumor class label '2' corresponds to model index '{tumor_class_index}'")

    print("Initializing SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(model)

    print("Calculating SHAP values... (this may take several minutes)")
    shap_values = explainer.shap_values(X_sample_df)
    print("SHAP computation complete.")

    # --- 8. Generate Plots ---
    print("Saving global feature importance plot...")
    plt.figure()
    shap.summary_plot(shap_values, X_sample_df, plot_type="bar", show=False)
    plt.title(f"Global Feature Importance (Fold {fold_id})")
    plt.savefig(os.path.join(OUTPUT_DIR, f"shap_global_importance_fold{fold_id}.png"), bbox_inches='tight')
    plt.close()

    print(f"Saving SHAP summary plot for Tumor class (index {tumor_class_index})...")
    plt.figure()
    shap.summary_plot(shap_values[tumor_class_index], X_sample_df, show=False)
    plt.title(f"SHAP Summary for Tumor Class (Fold {fold_id})")
    plt.savefig(os.path.join(OUTPUT_DIR, f"shap_tumor_class_summary_fold{fold_id}.png"), bbox_inches='tight')
    plt.close()

    print(f"✅ SHAP Analysis Complete. Plots saved in: {OUTPUT_DIR}\n")


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == '__main__':
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    os.makedirs(os.path.join(BASE_DIR, 'results', 'explainability'), exist_ok=True)
    run_shap_analysis(fold_id=0)