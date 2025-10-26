# src/data_utils/patch_context_dataset.py
# New dataset for the "CatBoost-Patch" model.

import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
from numpy.lib.stride_tricks import as_strided

# --- Add project root to path ---
_THIS_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(_THIS_SCRIPT_DIR, '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# --- Define paths relative to project root ---
PROCESSED_DATA_DIR = os.path.join(project_root, 'data_processed')
FEATURE_DIR = os.path.join(PROCESSED_DATA_DIR, 'features')
MANIFEST_PATH = os.path.join(project_root, 'manifest.csv')

# --- Configuration ---
NMF_K = 15
AE_DIM = 32
PATCH_SIZE = 5 # We'll use a 5x5 patch
PAD_WIDTH = PATCH_SIZE // 2 # Pad by 2 on each side for a 5x5 patch

# Total features = (patch_size*patch_size * nmf_k) + (patch_size*patch_size * ae_dim)
TOTAL_FEATURES = (PATCH_SIZE * PATCH_SIZE * NMF_K) + (PATCH_SIZE * PATCH_SIZE * AE_DIM) # 1175

# --- Helper to get folder name ---
def get_patient_folder_name_for_context(patient_id, manifest_path):
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest file not found at: {manifest_path}")
    manifest_df = pd.read_csv(manifest_path)
    manifest_df['patient_id'] = manifest_df['patient_id'].astype(str)
    patient_id_str = str(patient_id)
    patient_row = manifest_df[manifest_df['patient_id'] == patient_id_str]
    if patient_row.empty:
        raise FileNotFoundError(f"Patient ID {patient_id_str} not found in manifest {manifest_path}")
    gt_path_relative = patient_row['gt_path'].iloc[0]
    patient_folder_name = os.path.basename(os.path.dirname(gt_path_relative))
    return patient_folder_name

def create_spatial_feature_matrix(patient_id_list, manifest_path, nmf_k, ae_dim, patch_size):
    """
    Creates the master (N_pixels, N_features) matrix for a list of patients.
    """
    pad_width = patch_size // 2
    
    # Calculate feature vector size
    nmf_feats = (patch_size * patch_size * nmf_k)
    ae_feats = (patch_size * patch_size * ae_dim)
    total_feats = nmf_feats + ae_feats
    
    print(f"Creating spatial feature matrix with {total_feats} features per pixel.")
    
    X_all = []
    y_all = []
    
    for patient_id in tqdm(patient_id_list, desc="Processing patients for patch context"):
        try:
            folder_name = get_patient_folder_name_for_context(patient_id, manifest_path)
            
            # --- Load all necessary files ---
            nmf_path = os.path.join(FEATURE_DIR, folder_name, f'nmf_k{nmf_k}.npy')
            ae_path = os.path.join(FEATURE_DIR, folder_name, f'ae_embeddings_d{ae_dim}.npy')
            gt_path = os.path.join(PROCESSED_DATA_DIR, folder_name, f"{folder_name}_ground_truth.npy")
            
            if not all(os.path.exists(p) for p in [nmf_path, ae_path, gt_path]):
                print(f"Warning: Missing files for {folder_name}. Skipping.")
                continue
                
            nmf_map = np.load(nmf_path) # (H, W, 15)
            ae_map = np.load(ae_path)   # (H, W, 32)
            gt_map = np.load(gt_path)  # (H, W)
            
            # --- 1. Pad the feature maps ---
            # Pad with 'reflect' mode to handle edges
            nmf_padded = np.pad(nmf_map, ((pad_width, pad_width), (pad_width, pad_width), (0, 0)), mode='reflect')
            ae_padded = np.pad(ae_map, ((pad_width, pad_width), (pad_width, pad_width), (0, 0)), mode='reflect')
            
            # --- 2. Create sliding window views ---
            # Use as_strided to create overlapping patches (views) without copying data
            # Shape (H, W, patch_size, patch_size, n_channels)
            nmf_patches_view = as_strided(
                nmf_padded,
                shape=(gt_map.shape[0], gt_map.shape[1], patch_size, patch_size, nmf_k),
                strides=(nmf_padded.strides[0], nmf_padded.strides[1], 
                         nmf_padded.strides[0], nmf_padded.strides[1], nmf_padded.strides[2])
            )
            ae_patches_view = as_strided(
                ae_padded,
                shape=(gt_map.shape[0], gt_map.shape[1], patch_size, patch_size, ae_dim),
                strides=(ae_padded.strides[0], ae_padded.strides[1], 
                         ae_padded.strides[0], ae_padded.strides[1], ae_padded.strides[2])
            )

            # --- 3. Flatten the patch views ---
            # Shape (H*W, patch_size*patch_size*n_channels)
            nmf_flat_patches = nmf_patches_view.reshape(gt_map.shape[0] * gt_map.shape[1], -1)
            ae_flat_patches = ae_patches_view.reshape(gt_map.shape[0] * gt_map.shape[1], -1)
            
            # --- 4. Concatenate NMF and AE flattened patches ---
            # Shape (H*W, 1175)
            X_patient = np.concatenate((nmf_flat_patches, ae_flat_patches), axis=1)
            y_patient = gt_map.flatten() # (H*W,)
            
            # --- 5. Filter for labeled (non-background) pixels ---
            non_bg_mask = (y_patient != 0)
            X_patient_filtered = X_patient[non_bg_mask]
            y_patient_filtered = y_patient[non_bg_mask]
            
            X_all.append(X_patient_filtered)
            y_all.append(y_patient_filtered)
            
        except Exception as e:
            print(f"Error processing patient {patient_id} ({folder_name}): {e}")
            import traceback
            traceback.print_exc()

    if not X_all:
        print("ERROR: No data was loaded. Check paths and file integrity.")
        return np.array([]), np.array([]), []

    X_final = np.concatenate(X_all, axis=0)
    y_final = np.concatenate(y_all, axis=0)
    
    # --- Create Feature Names (all 1175 of them) ---
    feature_names = []
    # NMF features: nmf_p0_0_k0, nmf_p0_0_k1 ... nmf_p4_4_k14
    for y in range(patch_size):
        for x in range(patch_size):
            for k in range(nmf_k):
                feature_names.append(f"nmf_p{y}_{x}_k{k}")
    # AE features: ae_p0_0_d0, ae_p0_0_d1 ... ae_p4_4_d31
    for y in range(patch_size):
        for x in range(patch_size):
            for d in range(ae_dim):
                feature_names.append(f"ae_p{y}_{x}_d{d}")
    
    print(f"Final feature matrix shape: {X_final.shape}")
    print(f"Final labels shape: {y_final.shape}")
    
    return X_final, y_final, feature_names

# --- Example Usage (Optional: run directly to test) ---
if __name__ == "__main__":
    print(f"--- Running Patch Context Dataset Test ---")
    print(f"Total features expected: {TOTAL_FEATURES}")
    
    try:
        val_manifest_path = os.path.join(project_root, 'val_fold_0.csv')
        val_manifest_df = pd.read_csv(val_manifest_path)
        val_patient_ids = val_manifest_df['patient_id'].unique()
        
        # Test on just the validation set
        X_val, y_val, names = create_spatial_feature_matrix(
            patient_id_list=val_patient_ids,
            manifest_path=MANIFEST_PATH,
            nmf_k=NMF_K,
            ae_dim=AE_DIM,
            patch_size=PATCH_SIZE
        )

        print("\n--- Dataset Test Complete ---")
        print(f"Features shape: {X_val.shape}")
        print(f"Labels shape: {y_val.shape}")
        print(f"Number of features: {len(names)}")
        print("Sample feature names:", names[:3], "...", names[-3:])
        print("Label distribution:", np.unique(y_val, return_counts=True))
        if X_val.shape[1] == TOTAL_FEATURES:
            print("✅ Feature count matches expected count.")
        else:
            print(f"❌ ERROR: Feature count mismatch! Expected {TOTAL_FEATURES}, got {X_val.shape[1]}")

    except FileNotFoundError as e:
        print(f"\nERROR during test: {e}")
    except Exception as e:
        print(f"\nAn unexpected error occurred during test: {e}")
        import traceback
        traceback.print_exc()