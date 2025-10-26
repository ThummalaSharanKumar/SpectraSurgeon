# src/utils/create_manifest.py (v3 - Preserve Folder Name)
import os, pandas as pd, sys
from tqdm import tqdm
print("--- Creating Manifest from Processed Data ---")
PROCESSED_DATA_DIR = 'data_processed'; OUTPUT_FILE = 'manifest.csv'
if not os.path.isdir(PROCESSED_DATA_DIR): print(f"!!! ERROR: '{PROCESSED_DATA_DIR}' not found."); sys.exit(1)
manifest_data = []; patient_folders = [d for d in os.listdir(PROCESSED_DATA_DIR) if os.path.isdir(os.path.join(PROCESSED_DATA_DIR, d)) and '-' in d]
print(f"Scanning {len(patient_folders)} processed folders...")
for folder_name in tqdm(sorted(patient_folders), desc="Creating Manifest"): # Keep original folder_name
    try:
        patient_id_str, capture_id_str = folder_name.split('-') # Still parse for basic info if needed
        processed_folder_path = os.path.join(PROCESSED_DATA_DIR, folder_name) # Use original folder_name
        hsi_path = os.path.join(processed_folder_path, f'{folder_name}_reflectance.npy') # Use original folder_name
        gt_path = os.path.join(processed_folder_path, f'{folder_name}_ground_truth.npy') # Use original folder_name
        if os.path.exists(hsi_path) and os.path.exists(gt_path):
            manifest_data.append({
                'patient_id': patient_id_str, # Store parsed ID
                'capture_id': capture_id_str, # Store parsed ID
                'folder_name': folder_name, # *** Store the original folder name ***
                'hsi_path': hsi_path,
                'gt_path': gt_path
            })
        else: print(f"--- WARNING: Skipping '{folder_name}'. Missing .npy files.")
    except Exception as e: print(f"--- ERROR processing '{folder_name}': {e}")
if not manifest_data: print("!!! ERROR: No valid entries found."); sys.exit(1)
manifest_df = pd.DataFrame(manifest_data)
# Ensure columns are in a sensible order
manifest_df = manifest_df[['patient_id', 'capture_id', 'folder_name', 'hsi_path', 'gt_path']]
manifest_df.to_csv(OUTPUT_FILE, index=False); print(f"\n--- Success! Created {OUTPUT_FILE} with {len(manifest_df)} entries. ---")
print("\nSample of manifest.csv:")
print(manifest_df.head())