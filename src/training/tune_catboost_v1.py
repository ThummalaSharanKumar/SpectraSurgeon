# src/training/tune_catboost_v1.py (v2 - Added bootstrap_type)

import numpy as np
import pandas as pd
import os
import joblib
import optuna # Import Optuna
from catboost import CatBoostClassifier, Pool
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score # To calculate F1 score
# Make sure PixelFeatureDataset is imported correctly
try:
    from src.data_utils.pixel_feature_dataset import PixelFeatureDataset
except ImportError:
    # Add fallback path logic if necessary, similar to evaluation scripts
    print("Error: Could not import PixelFeatureDataset. Check PYTHONPATH or script location.")
    import sys
    _THIS_SCRIPT_DIR_FALLBACK = os.path.dirname(os.path.abspath(__file__))
    _SRC_DIR_FALLBACK = os.path.dirname(_THIS_SCRIPT_DIR_FALLBACK)
    _BASE_DIR_FALLBACK = os.path.dirname(_SRC_DIR_FALLBACK)
    if _BASE_DIR_FALLBACK not in sys.path:
        sys.path.insert(0, _BASE_DIR_FALLBACK)
    from src.data_utils.pixel_feature_dataset import PixelFeatureDataset

from tqdm import tqdm
import logging

# --- Setup Logging (Optional: Reduces Optuna verbosity) ---
# optuna.logging.set_verbosity(optuna.logging.WARNING)

# --- Define Global Paths (Robustly) ---
_THIS_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_THIS_SCRIPT_DIR)
_BASE_DIR = os.path.dirname(_SRC_DIR) # Project Root
_MANIFEST_PATH = os.path.join(_BASE_DIR, 'manifest.csv')


def get_training_data(dataset, patient_ids_to_load):
    """Filters data using the dataset's get_data method."""
    X, y = dataset.get_data(patient_ids_to_load)
    y = y - 1 # Map [1, 2, 3, 4] -> [0, 1, 2, 3]
    return X, y

def objective(trial, X_train, y_train, X_val, y_val, feature_names, class_weights_dict):
    """
    Objective function for Optuna to maximize (Validation Macro F1 Score).
    """
    # --- Suggest Hyperparameters ---
    params = {
        'iterations': 1500,
        'loss_function': 'MultiClass',
        'eval_metric': 'TotalF1',
        'random_seed': 42,
        'early_stopping_rounds': 50,
        'verbose': 0,
        'class_weights': class_weights_dict,
        # Parameters to tune:
        'depth': trial.suggest_int('depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-1, 10.0, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        # =========================================================================
        # THIS IS THE FIX: Set bootstrap_type compatible with subsample
        # =========================================================================
        'bootstrap_type': 'Bernoulli',
        # =========================================================================
    }

    # --- Create Pools ---
    train_pool = Pool(data=X_train, label=y_train, feature_names=feature_names)
    val_pool = Pool(data=X_val, label=y_val, feature_names=feature_names)

    # --- Train Model ---
    model = CatBoostClassifier(**params)
    try:
        model.fit(train_pool, eval_set=val_pool)
    except Exception as e:
         print(f"Error during CatBoost training in trial {trial.number}: {e}")
         # Optuna needs a value returned, even on failure. Return a bad score.
         return -1.0 # Or raise optuna.TrialPruned() if preferred


    # --- Evaluate on Validation Set ---
    y_pred_val = model.predict(val_pool).flatten() # Get predicted labels

    # --- Calculate Macro F1 Score ---
    # Labels [0, 1, 2, 3] correspond to original [1, 2, 3, 4]
    f1_macro = f1_score(y_val, y_pred_val, average='macro', labels=range(4), zero_division=0)

    # Optuna maximizes the returned value
    return f1_macro


# --- Main Tuning Script ---
if __name__ == "__main__":
    fold_id = 0
    n_trials = 40 # Number of hyperparameter combinations to try

    print(f"--- Starting Optuna Hyperparameter Tuning for CatBoost V1 Fold {fold_id} ---")
    print(f"Number of trials: {n_trials}")

    # --- Load Data (Train + Val only) ---
    TRAIN_CSV = os.path.join(_BASE_DIR, f'train_fold_{fold_id}.csv')
    VAL_CSV = os.path.join(_BASE_DIR, f'val_fold_{fold_id}.csv')

    print(f"Initializing PixelFeatureDataset from: {_MANIFEST_PATH}")
    dataset = PixelFeatureDataset(
        _MANIFEST_PATH,
        use_neighborhood=True,
        use_ae=True
    )
    feature_names = dataset.get_feature_names()

    print("Loading training data...")
    train_df = pd.read_csv(TRAIN_CSV)
    train_patient_ids = train_df['patient_id'].unique()
    X_train, y_train = get_training_data(dataset, train_patient_ids)

    print("Loading validation data...")
    val_df = pd.read_csv(VAL_CSV)
    val_patient_ids = val_df['patient_id'].unique()
    X_val, y_val = get_training_data(dataset, val_patient_ids)
    print("Data loading complete.")

    # --- Calculate Class Weights (do this once) ---
    class_labels = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=class_labels, y=y_train)
    class_weights_dict = dict(zip(class_labels, weights))
    print(f"Using class weights: {class_weights_dict}")

    # --- Run Optuna Study ---
    study = optuna.create_study(direction='maximize') # We want to maximize F1 score
    objective_func = lambda trial: objective(trial, X_train, y_train, X_val, y_val, feature_names, class_weights_dict)

    print(f"\nStarting Optuna optimization ({n_trials} trials)...")
    try:
        study.optimize(objective_func, n_trials=n_trials)
    except Exception as e:
         print(f"\nAn error occurred during Optuna optimization: {e}")
         # Print best results found so far, even if optimization was interrupted
         pass # Allow script to continue to print results

    # --- Print Best Results ---
    print("\n--- Optuna Tuning Complete ---")
    if study.trials: # Check if any trials completed
        print(f"Number of finished trials: {len(study.trials)}")
        try:
            best_trial = study.best_trial
            print(f"Best trial found:")
            print(f"  Value (Max Validation F1 Macro): {best_trial.value:.6f}")
            print(f"  Best Parameters:")
            for key, value in best_trial.params.items():
                print(f"    {key}: {value}")
        except ValueError:
            print("No successful trials completed. Could not determine best parameters.")
    else:
        print("No trials completed.")


    print("\nUse these parameters to re-train the final V1 model.")