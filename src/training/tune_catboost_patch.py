# src/training/tune_catboost_patch.py
# (V3 - Corrected F1 score calculation in objective)

import numpy as np
import pandas as pd
import os
import sys
import optuna # Import Optuna
from catboost import CatBoostClassifier, Pool
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score # To calculate F1 score
import joblib
from tqdm import tqdm
import logging

# --- Setup Logging (Optional: Reduces Optuna verbosity) ---
# optuna.logging.set_verbosity(optuna.logging.WARNING)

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
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# =============================================================================
# OPTUNA OBJECTIVE FUNCTION
# =============================================================================
def objective(trial, X_train, y_train, X_val, y_val, feature_names, class_weights_dict):
    """
    Objective function for Optuna to maximize (TUMOR F1 Score).
    """
    # --- Suggest Hyperparameters ---
    params = {
        'iterations': 1500, # Max iterations, will use early stopping
        'loss_function': 'MultiClass',
        'eval_metric': 'TotalF1', # Use TotalF1 for early stopping metric
        'random_seed': 42,
        'early_stopping_rounds': 50, # Stop earlier if no improvement
        'verbose': 0, # Suppress CatBoost logs during tuning trials
        'class_weights': class_weights_dict, # Use pre-calculated weights
        'bootstrap_type': 'Bernoulli', # Required for subsample
        
        # Parameters to tune:
        'depth': trial.suggest_int('depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1.0, 10.0, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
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
         return -1.0 # Return a bad score

    # --- Evaluate on Validation Set ---
    y_pred_val = model.predict(val_pool).flatten() # Get predicted labels

    # =========================================================================
    # THIS IS THE FIX: Calculate F1 for all classes, then select Tumor F1
    # =========================================================================
    # Remapped labels: 0=Normal, 1=Tumor, 2=Vessel, 3=Other
    all_class_labels = [0, 1, 2, 3]
    tumor_class_index = 1 
    
    # Calculate F1 score for all classes (average=None returns an array)
    f1_all_classes = f1_score(y_val, y_pred_val, average=None, labels=all_class_labels, zero_division=0)
    
    # Get the F1 score for the tumor class (at index 1)
    f1_tumor = f1_all_classes[tumor_class_index]
    # =========================================================================

    # Optuna maximizes the returned value
    return f1_tumor # Return the F1 score for the tumor class

# --- Main Tuning Script ---
if __name__ == "__main__":
    fold_id = 0
    n_trials = 40 # Number of hyperparameter combinations to try

    print(f"--- Starting Optuna Tuning for CatBoost-Patch (Tumor F1) Fold {fold_id} ---")
    print(f"Number of trials: {n_trials}")

    # --- Load Data (Train + Val only) ---
    TRAIN_CSV = os.path.join(_PROJECT_ROOT, f'train_fold_{fold_id}.csv')
    VAL_CSV = os.path.join(_PROJECT_ROOT, f'val_fold_{fold_id}.csv')

    train_df = pd.read_csv(TRAIN_CSV)
    train_patient_ids = train_df['patient_id'].unique()
    val_df = pd.read_csv(VAL_CSV)
    val_patient_ids = val_df['patient_id'].unique()

    # --- Create Feature Matrices ---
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
        sys.exit(1)

    # --- Remap Labels ---
    y_train = y_train_orig - 1
    y_val = y_val_orig - 1
    print("Label remapping complete.")
    
    # --- Calculate Class Weights (do this once) ---
    class_labels = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=class_labels, y=y_train)
    class_weights_dict = dict(zip(class_labels, weights))
    print(f"Using class weights: {class_weights_dict}")

    # --- Run Optuna Study ---
    study = optuna.create_study(direction='maximize') # We want to maximize Tumor F1
    objective_func = lambda trial: objective(trial, X_train, y_train, X_val, y_val, feature_names, class_weights_dict)

    print(f"\nStarting Optuna optimization ({n_trials} trials)...")
    try:
        study.optimize(objective_func, n_trials=n_trials)
    except Exception as e:
         print(f"\nAn error occurred during Optuna optimization: {e}")
         pass 

    # --- Print Best Results ---
    print("\n--- Optuna Tuning Complete ---")
    if study.trials: 
        print(f"Number of finished trials: {len(study.trials)}")
        try:
            best_trial = study.best_trial
            print(f"Best trial found:")
            print(f"  Value (Max Validation TUMOR F1): {best_trial.value:.6f}")
            print(f"  Best Parameters:")
            for key, value in best_trial.params.items():
                print(f"    {key}: {value}")
        except ValueError:
            print("No successful trials completed. Could not determine best parameters.")
    else:
        print("No trials completed.")

    print("\nUse these parameters to re-train the final 'Tuned CatBoost-Patch' model.")