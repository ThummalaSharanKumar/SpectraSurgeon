# src/visualization/explain_catboost.py (v2 - Using Built-in Importance)

import os
import sys
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import matplotlib.pyplot as plt

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Define paths
RESULTS_DIR = 'results'
MODEL_DIR = os.path.join(RESULTS_DIR, 'models')
VIS_DIR = os.path.join(RESULTS_DIR, 'explainability')
NMF_VIS_DIR = os.path.join(RESULTS_DIR, 'nmf_visualizations')

os.makedirs(VIS_DIR, exist_ok=True)

# --- Configuration ---
CONFIG = {
    "FOLD_TO_PROCESS": 0,
    "NMF_K": 15, # Must match the NMF K value
    "AE_DIM": 32, # Must match the AE dim
    "USE_AE_FEATURES": True, # Must match training
    "USE_NEIGHBORHOOD": True, # Must match training
    "TOP_N_FEATURES": 25 # How many top features to plot
}

def generate_feature_importance_plot(fold_idx=0):
    """
    Loads a trained CatBoost model and saves a plot of its
    built-in feature importance.
    """
    print(f"--- Starting Feature Importance for Fold {fold_idx} ---")
    
    # --- 1. Load Model ---
    model_path = os.path.join(MODEL_DIR, f'catboost_fold_{fold_idx}.cbm')
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}.")
        return
        
    model = CatBoostClassifier()
    model.load_model(model_path)
    print(f"Loaded model: {model_path}")

    # --- 2. Get Feature Importance ---
    try:
        feature_names = model.feature_names_
        importances = model.get_feature_importance()
        
        if feature_names is None:
             raise ValueError("Feature names not found in the loaded CatBoost model.")
        
        # Reconstruct feature names if they are not stored (fallback)
        if len(feature_names) != len(importances):
            print("Warning: Feature name mismatch. Reconstructing feature names...")
            k_nmf = CONFIG["NMF_K"]
            k_ae = CONFIG["AE_DIM"]
            
            feature_names = [f'NMF_{i}' for i in range(k_nmf)]
            if CONFIG["USE_AE_FEATURES"]:
                feature_names.extend([f'AE_{i}' for i in range(k_ae)])
            if CONFIG["USE_NEIGHBORHOOD"]:
                feature_names.extend([f'NMF_Mean_{i}' for i in range(k_nmf)])
                feature_names.extend([f'NMF_Std_{i}' for i in range(k_nmf)])
            
            if len(feature_names) != len(importances):
                 print(f"ERROR: Mismatch in generated feature names ({len(feature_names)}) vs model importances ({len(importances)}).")
                 return

    except Exception as e:
        print(f"ERROR getting feature importance: {e}")
        return

    # --- 3. Create DataFrame and Sort ---
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10))

    # --- 4. Generate and Save Plot ---
    output_path = os.path.join(VIS_DIR, f'feature_importance_fold_{fold_idx}.png')
    print(f"Saving feature importance plot to: {output_path}")

    try:
        plt.figure(figsize=(10, 12))
        plt.ioff() # Turn off interactive mode
        top_df = importance_df.head(CONFIG["TOP_N_FEATURES"])
        plt.barh(top_df['feature'], top_df['importance'], color='steelblue')
        plt.xlabel("Feature Importance")
        plt.ylabel("Features")
        plt.title(f"Top {CONFIG['TOP_N_FEATURES']} Feature Importances (CatBoost Fold {fold_idx})")
        plt.gca().invert_yaxis() # Display top feature at the top
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print("Plot saved successfully.")
    except Exception as e:
        print(f"ERROR generating plot: {e}")

if __name__ == "__main__":
    generate_feature_importance_plot(fold_idx=CONFIG["FOLD_TO_PROCESS"])
    print("\n--- Explainability Script Complete ---")
    
    # Also display the NMF plot path for reference
    nmf_plot_path = os.path.join(NMF_VIS_DIR, f'nmf_components_k{CONFIG["NMF_K"]}.png')
    if os.path.exists(nmf_plot_path):
        print(f"NMF Endmember plot is available at: {nmf_plot_path}")
    else:
        print(f"NMF Endmember plot not found at: {nmf_plot_path}")