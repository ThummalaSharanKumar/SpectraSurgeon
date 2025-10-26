# src/data_utils/patch_feature_dataset.py
# (V3 - Now creates 77-channel patches for U-Net)

import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from scipy.ndimage import uniform_filter, standard_deviation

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
# This constant is now available for import by other scripts
TOTAL_FEATURES = NMF_K + AE_DIM + NMF_K + NMF_K # 77 features

# --- Helper to get folder name (same as in ensemble_fuse) ---
def get_patient_folder_name_for_patch(patient_id, manifest_path):
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest file not found at: {manifest_path}")
    # Load manifest only if needed, or pass df
    manifest_df = pd.read_csv(manifest_path)
    manifest_df['patient_id'] = manifest_df['patient_id'].astype(str)
    patient_id_str = str(patient_id)
    patient_row = manifest_df[manifest_df['patient_id'] == patient_id_str]
    if patient_row.empty:
        raise FileNotFoundError(f"Patient ID {patient_id_str} not found in manifest {manifest_path}")
    gt_path_relative = patient_row['gt_path'].iloc[0]
    patient_folder_name = os.path.basename(os.path.dirname(gt_path_relative))
    return patient_folder_name

class PatchFeatureDataset(Dataset):
    """
    Loads pre-computed NMF and AE features, computes neighborhood stats,
    and yields 77-channel patches for U-Net.
    """
    def __init__(self, manifest_path, patch_size=128, apply_augmentation=False):
        
        print(f"Initializing PatchFeatureDataset (77-channel) from: {manifest_path}")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

        self.manifest = pd.read_csv(manifest_path)
        self.patch_size = patch_size
        self.apply_augmentation = apply_augmentation
        self.nmf_feature_name = f"nmf_k{NMF_K}.npy"
        self.ae_feature_name = f"ae_embeddings_d{AE_DIM}.npy"
        self.gt_name_suffix = "_ground_truth.npy"
        self.num_features = TOTAL_FEATURES

        # --- Load all feature maps into memory first ---
        print("Pre-loading all feature maps into memory...")
        self.feature_maps = {} # Dict to store {folder_name: feature_map}
        self.gt_maps = {}     # Dict to store {folder_name: gt_map}
        
        patient_ids = self.manifest['patient_id'].unique()
        for patient_id in tqdm(patient_ids, desc="Loading data for patches"):
            try:
                folder_name = get_patient_folder_name_for_patch(patient_id, MANIFEST_PATH)
                
                nmf_path = os.path.join(FEATURE_DIR, folder_name, self.nmf_feature_name)
                ae_path = os.path.join(FEATURE_DIR, folder_name, self.ae_feature_name)
                gt_path = os.path.join(PROCESSED_DATA_DIR, folder_name, f"{folder_name}{self.gt_name_suffix}")

                if not all(os.path.exists(p) for p in [nmf_path, ae_path, gt_path]):
                    print(f"Warning: Missing one or more files for {folder_name}. Skipping.")
                    continue

                nmf_features = np.load(nmf_path)
                ae_features = np.load(ae_path)
                gt_map = np.load(gt_path)
                
                # Compute neighborhood features
                window_size = 5
                window_shape = (window_size, window_size, 1)
                nmf_mean = uniform_filter(nmf_features, size=window_shape, mode='reflect')
                nmf_sqr = nmf_features**2
                nmf_mean_sqr = uniform_filter(nmf_sqr, size=window_shape, mode='reflect')
                nmf_var = nmf_mean_sqr - (nmf_mean**2)
                nmf_var[nmf_var < 0] = 0
                nmf_std = np.sqrt(nmf_var)
                
                # Stack all features (H, W, 77)
                full_feature_map = np.concatenate((nmf_features, ae_features, nmf_mean, nmf_std), axis=-1)
                
                self.feature_maps[folder_name] = full_feature_map.astype(np.float32)
                self.gt_maps[folder_name] = gt_map

            except Exception as e:
                print(f"Error loading data for patient {patient_id} ({folder_name}): {e}")
                import traceback
                traceback.print_exc()


        # --- Calculate all possible patch coordinates ---
        self.patches = []
        print("Calculating patch coordinates...")
        for folder_name in self.gt_maps.keys():
            h, w = self.gt_maps[folder_name].shape
            stride = patch_size // 2 # Overlapping stride

            for y in range(0, h - patch_size + 1, stride):
                for x in range(0, w - patch_size + 1, stride):
                    # Store folder_name and top-left corner (y, x)
                    self.patches.append((folder_name, y, x))

        if not self.patches:
             raise ValueError(f"Initialization failed: No valid patches calculated from '{manifest_path}'.")

        print(f"Initialized dataset. Found {len(self.patches)} total patches.")

        # --- Define Augmentation/Preprocessing ---
        self.aug_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
        ]) if self.apply_augmentation else None

        self.to_tensor = ToTensorV2() # Converts numpy (H, W, C) to torch (C, H, W)

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        if idx >= len(self.patches):
            raise IndexError("Index out of bounds")

        patient_folder_name, y_start, x_start = self.patches[idx]
        y_end = y_start + self.patch_size
        x_end = x_start + self.patch_size

        try:
            # Get pre-loaded maps
            feature_map = self.feature_maps[patient_folder_name] # (H, W, 77)
            mask = self.gt_maps[patient_folder_name]             # (H, W)

            # Extract the required patch
            feature_patch = feature_map[y_start:y_end, x_start:x_end, :]
            mask_patch = mask[y_start:y_end, x_start:x_end]

            # Remap labels [1, 2, 3, 4] -> [0, 1, 2, 3]
            mask_remapped = np.copy(mask_patch)
            mask_remapped[mask_patch > 0] = mask_patch[mask_patch > 0] - 1

            # Apply augmentations if needed
            if self.apply_augmentation and self.aug_transform:
                augmented = self.aug_transform(image=feature_patch, mask=mask_remapped)
                feature_patch, mask_remapped = augmented['image'], augmented['mask']

            # Convert to tensor (C, H, W)
            transformed = self.to_tensor(image=feature_patch, mask=mask_remapped)
            feature_tensor = transformed['image']
            mask_tensor = transformed['mask'].long() # Ensure mask is LongTensor

            return feature_tensor, mask_tensor

        except KeyError:
             print(f"ERROR: Key {patient_folder_name} not found in pre-loaded maps. This shouldn't happen.")
        except Exception as e:
            print(f"ERROR loading patch for index {idx} ({patient_folder_name}) at (y:{y_start}, x:{x_start}): {type(e).__name__} - {e}")

        # Return dummy tensors on error
        dummy_features = torch.zeros((self.num_features, self.patch_size, self.patch_size), dtype=torch.float)
        dummy_mask = torch.zeros((self.patch_size, self.patch_size), dtype=torch.long)
        return dummy_features, dummy_mask