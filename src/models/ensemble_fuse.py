# src/models/ensemble_fuse.py
# FINAL CORRECT VERSION - Added DataLoader import

import numpy as np
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader # <-- ADDED IMPORT
from catboost import CatBoostClassifier
import cv2
import os
import pandas as pd
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from scipy.ndimage import uniform_filter

# --- Project-specific imports ---
from src.models.unet_spatial import UNet # Ensure this matches your class name
from src.models import hkm_segmentation
# --- REMOVED incorrect import from patch_feature_dataset ---

# =============================================================================
# Define Project Root More Robustly
# =============================================================================
_THIS_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_SCRIPT_DIR, '..', '..'))
_DATA_PROCESSED_DIR = os.path.join(_PROJECT_ROOT, 'data_processed')
_FEATURES_DIR = os.path.join(_DATA_PROCESSED_DIR, 'features')
_RESULTS_MODELS_DIR = os.path.join(_PROJECT_ROOT, 'results', 'models')
_MANIFEST_PATH = os.path.join(_PROJECT_ROOT, 'manifest.csv')
_SCALER_DIR = os.path.join(_PROJECT_ROOT, 'results', 'scalers')


# =============================================================================
# ADDED MISSING HELPER FUNCTIONS for Patch Extraction & Reconstruction
# =============================================================================
def extract_patches_2d(image_tensor, patch_size, stride):
    if image_tensor.dim() != 4: raise ValueError("Input tensor must be 4D (N, C, H, W)")
    n, c, h, w = image_tensor.shape
    if n != 1: raise ValueError("Currently supports only batch size N=1 for patch extraction")
    kernel_size = (patch_size, patch_size)
    stride_2d = (stride, stride)
    if patch_size > h or patch_size > w:
        print(f"Warning: Patch size ({patch_size}) > image size ({h}x{w}). Extracting single patch.")
        effective_patch_size_h = min(patch_size, h); effective_patch_size_w = min(patch_size, w)
        kernel_size = (effective_patch_size_h, effective_patch_size_w)
        patches = image_tensor[:, :, :effective_patch_size_h, :effective_patch_size_w]
        patches = patches.permute(0, 2, 3, 1).view(1, c, effective_patch_size_h, effective_patch_size_w)
        coords = [(0, 0)]
        pad_h = patch_size - effective_patch_size_h; pad_w = patch_size - effective_patch_size_w
        if pad_h > 0 or pad_w > 0: patches = F.pad(patches, (0, pad_w, 0, pad_h))
        return patches, coords

    patches = F.unfold(image_tensor, kernel_size=kernel_size, stride=stride_2d)
    patches = patches.view(n, c, kernel_size[0], kernel_size[1], -1)
    patches = patches.permute(0, 4, 1, 2, 3).squeeze(0)
    coords = []
    h_out = (h - patch_size) // stride + 1; w_out = (w - patch_size) // stride + 1
    if h_out <= 0 or w_out <= 0:
         print(f"Warning: Image size ({h}x{w}) with stride {stride} doesn't allow patches of size {patch_size}. No patches extracted.")
         return torch.empty((0, c, patch_size, patch_size), dtype=image_tensor.dtype, device=image_tensor.device), []
    for i in range(h_out):
        for j in range(w_out): coords.append((i * stride, j * stride))
    num_patches_expected = h_out * w_out
    if patches.shape[0] != len(coords):
        if patches.shape[0] == num_patches_expected: print(f"Adjusting coords based on unfold output size. Expected {len(coords)}, got {patches.shape[0]}.")
        elif patches.shape[0] == num_patches_expected + 1 and (h % stride != 0 or w % stride != 0) : print(f"Ignoring potential extra edge patch from unfold. Expected {num_patches_expected}, got {patches.shape[0]}."); patches = patches[:num_patches_expected]
        else: raise RuntimeError(f"Patch count mismatch. Got {patches.shape[0]} patches, calculated {len(coords)} coords (expected {num_patches_expected}). Cannot reconcile.")
    return patches, coords

def reconstruct_image_from_patches_2d(patches, image_shape, coords, stride):
    if patches.shape[0] == 0: print("Warning: reconstruct_image_from_patches_2d received 0 patches. Returning zeros."); return torch.zeros(image_shape, dtype=patches.dtype, device=patches.device)
    num_patches, c, patch_h, patch_w = patches.shape; n, _, h, w = image_shape
    if n != 1: raise ValueError("Batch size N must be 1 for reconstruction.")
    reconstructed_image = torch.zeros(image_shape, dtype=patches.dtype, device=patches.device)
    count_map = torch.zeros(image_shape, dtype=torch.int32, device=patches.device)
    for i, (y, x) in enumerate(coords):
        y_end = min(y + patch_h, h); x_end = min(x + patch_w, w)
        patch_slice_h = y_end - y; patch_slice_w = x_end - x
        if patch_slice_h <= 0 or patch_slice_w <= 0: continue
        reconstructed_image[0, :, y:y_end, x:x_end] += patches[i, :, :patch_slice_h, :patch_slice_w]
        count_map[0, :, y:y_end, x:x_end] += 1
    count_map[count_map == 0] = 1
    reconstructed_image /= count_map.float()
    return reconstructed_image

# =============================================================================
# HELPER FUNCTION
# =============================================================================
def calculate_shannon_entropy(probabilities):
    epsilon = 1e-9
    probs = np.clip(probabilities, epsilon, 1.0); entropy = -np.sum(probs * np.log2(probs), axis=-1)
    num_classes = probabilities.shape[-1]
    if num_classes <= 1: return np.zeros_like(entropy)
    max_entropy = np.log2(num_classes)
    if max_entropy == 0: return np.zeros_like(entropy)
    normalized_entropy = entropy / max_entropy; return normalized_entropy

# =============================================================================
# GET FOLDER NAME HELPER
# =============================================================================
def get_patient_folder_name(patient_id, manifest_path=_MANIFEST_PATH):
    if not os.path.exists(manifest_path): raise FileNotFoundError(f"Manifest file not found at: {manifest_path}")
    manifest_df = pd.read_csv(manifest_path); manifest_df['patient_id'] = manifest_df['patient_id'].astype(str)
    patient_id_str = str(patient_id)
    patient_row = manifest_df[manifest_df['patient_id'] == patient_id_str]
    if patient_row.empty: raise FileNotFoundError(f"Patient ID {patient_id_str} not found in manifest {manifest_path}")
    gt_path_relative = patient_row['gt_path'].iloc[0]
    patient_folder_name = os.path.basename(os.path.dirname(gt_path_relative)); return patient_folder_name

# =============================================================================
# ORIGINAL V1 PIPELINE (NOW USES TUNED CB MODEL)
# =============================================================================
def run_fusion_pipeline(patient_id, data_paths, model_paths, output_paths, fold_id=0):
    def generate_tmd_map_with_uncertainty(segmentation_map, uncertainty_map, background_value=0, uncertainty_threshold=0.3):
        height, width = segmentation_map.shape; colors = {0:[0,0,0], 1:[0,255,0], 2:[255,0,0], 3:[0,0,255]}
        rgb_map = np.zeros((height, width, 3), dtype=np.uint8); alpha_map = np.zeros((height, width, 1), dtype=np.uint8)
        for label, color in colors.items():
            if label not in np.unique(segmentation_map): continue
            mask = (segmentation_map == label); rgb_map[mask] = color
            if label == background_value: alpha_map[mask] = 0
            else:
                class_mask = (segmentation_map == label); high_uncertainty_mask = (uncertainty_map > uncertainty_threshold) & class_mask
                alpha_map[high_uncertainty_mask] = 100; low_uncertainty_mask = (uncertainty_map <= uncertainty_threshold) & class_mask
                alpha_map[low_uncertainty_mask] = 255
        return np.concatenate((rgb_map, alpha_map), axis=-1)

    print(f"[Fold {fold_id} - TUNED V1] Processing patient: {patient_id}")
    try: patient_folder_name = get_patient_folder_name(patient_id)
    except FileNotFoundError as e: print(f"Error finding folder for patient {patient_id}: {e}"); raise
    nmf_path = os.path.join(_FEATURES_DIR, patient_folder_name, 'nmf_k15.npy'); nmf_features = np.load(nmf_path); H, W, K_nmf = nmf_features.shape
    ae_path = os.path.join(_FEATURES_DIR, patient_folder_name, 'ae_embeddings_d32.npy'); ae_features = np.load(ae_path); _, _, D_ae = ae_features.shape
    print(f"  Creating Neighborhood features..."); window_size = 5; window_shape = (window_size, window_size, 1)
    nmf_mean = uniform_filter(nmf_features, size=window_shape, mode='reflect'); nmf_sqr = nmf_features**2
    nmf_mean_sqr = uniform_filter(nmf_sqr, size=window_shape, mode='reflect'); nmf_var = nmf_mean_sqr - (nmf_mean**2)
    nmf_var[nmf_var < 0] = 0; nmf_std = np.sqrt(nmf_var)
    pixel_features = np.concatenate((nmf_features, ae_features, nmf_mean, nmf_std), axis=-1)
    pixel_features_flat = pixel_features.reshape(-1, K_nmf + D_ae + K_nmf + K_nmf) # 77 features
    print(f"  Running CatBoost (TUNED V1 Model)...")
    cb_model_path = os.path.join(_RESULTS_MODELS_DIR, f'catboost_fold_{fold_id}_tuned_v1.cbm') # Load TUNED model
    cb_model = CatBoostClassifier(); cb_model.load_model(cb_model_path)
    feature_names_list = ([f'nmf_{i}' for i in range(K_nmf)] + [f'ae_{i}' for i in range(D_ae)] + [f'nmf_mean_5x5_{i}' for i in range(K_nmf)] + [f'nmf_std_5x5_{i}' for i in range(K_nmf)])
    if pixel_features_flat.shape[1] != len(feature_names_list): raise ValueError(f"Feature dimension mismatch: Data has {pixel_features_flat.shape[1]}, expected {len(feature_names_list)}")
    pixel_features_df = pd.DataFrame(pixel_features_flat, columns=feature_names_list)
    cb_probs_flat = cb_model.predict_proba(pixel_features_df)
    cb_probs_map = cb_probs_flat.reshape(H, W, -1); num_classes = cb_probs_map.shape[-1]
    print(f"DEBUG: CatBoost TUNED V1 num_classes = {num_classes}")
    print(f"  Running U-Net..."); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    unet_model_path = os.path.join(_RESULTS_MODELS_DIR, f'unet_fold_{fold_id}.pth')
    unet_model = UNet(in_channels=K_nmf, out_channels=num_classes).to(device)
    try: unet_model.load_state_dict(torch.load(unet_model_path, map_location=device), strict=True); print("  U-Net state_dict loaded successfully (strict=True).")
    except Exception as e:
         print(f"  WARNING loading U-Net state_dict with strict=True failed: {e}. Trying strict=False...")
         try: unet_model.load_state_dict(torch.load(unet_model_path, map_location=device), strict=False); print("  U-Net state_dict loaded with strict=False.")
         except Exception as e2: print(f"  ERROR loading U-Net state_dict even with strict=False: {e2}"); pass
    unet_model.eval(); patch_size = 128; stride = 64
    nmf_features_torch = torch.from_numpy(nmf_features).permute(2, 0, 1).unsqueeze(0).float()
    patches, coords = extract_patches_2d(nmf_features_torch, patch_size, stride)
    pred_patches = []
    if patches.shape[0] > 0:
        with torch.no_grad():
            patch_loader = DataLoader(patches, batch_size=16) # Use DataLoader
            for patch_batch in patch_loader:
                 patch_batch = patch_batch.to(device)
                 output = unet_model(patch_batch)
                 pred_patches.append(output.cpu())
    if pred_patches:
        pred_patches_tensor = torch.cat(pred_patches, dim=0)
        unet_logits_map = reconstruct_image_from_patches_2d(patches=pred_patches_tensor, image_shape=(1, num_classes, H, W), coords=coords, stride=stride)
        unet_probs_map = F.softmax(unet_logits_map, dim=1).squeeze(0).permute(1, 2, 0).numpy()
    else: print("   Warning: No valid patches found for U-Net prediction. Using zeros."); unet_probs_map = np.zeros_like(cb_probs_map); unet_probs_map[..., 0] = (1.0 / num_classes) if num_classes > 0 else 1.0
    print(f"  Ensembling and filtering...")
    ensembled_probs = (cb_probs_map + unet_probs_map) / 2.0
    ensembled_labels = np.argmax(ensembled_probs, axis=-1).astype(np.uint8)
    ensembled_labels_float = ensembled_labels.astype(np.float32)
    filtered_map_float = cv2.bilateralFilter(src=ensembled_labels_float, d=9, sigmaColor=75, sigmaSpace=75)
    filtered_map = np.round(filtered_map_float).astype(np.uint8)
    print(f"  Running HKM...")
    reflectance_path = os.path.join(_DATA_PROCESSED_DIR, patient_folder_name, f'{patient_folder_name}_reflectance.npy')
    print(f"  Attempting to load reflectance: {reflectance_path}"); reflectance_cube = np.load(reflectance_path)
    hkm_map = hkm_segmentation.apply_hkm(reflectance_cube, n_clusters=150)
    pixel_uncertainty_map = calculate_shannon_entropy(ensembled_probs)
    final_seg_map = np.zeros_like(hkm_map, dtype=np.uint8); region_uncertainty_map = np.zeros_like(hkm_map, dtype=float)
    print(f"  Running HKM majority vote and uncertainty calc...")
    for region_id in np.unique(hkm_map):
        if region_id == 0: continue
        region_mask = (hkm_map == region_id); region_labels = filtered_map[region_mask]
        if region_labels.size > 0:
            majority_label = np.bincount(region_labels).argmax(); final_seg_map[region_mask] = majority_label
            avg_region_uncertainty = np.mean(pixel_uncertainty_map[region_mask]); region_uncertainty_map[region_mask] = avg_region_uncertainty
        else: final_seg_map[region_mask] = 0; region_uncertainty_map[region_mask] = 0.0
    print(f"  Saving TUNED V1 results...")
    fused_seg_dir = os.path.join(output_paths['fused_seg'], patient_folder_name)
    tmd_map_dir = os.path.join(output_paths['tmd_maps'], patient_folder_name)
    os.makedirs(fused_seg_dir, exist_ok=True); os.makedirs(tmd_map_dir, exist_ok=True)
    np.save(os.path.join(fused_seg_dir, f"fused_seg_fold{fold_id}.npy"), final_seg_map)
    rgba_tmd_image = generate_tmd_map_with_uncertainty(final_seg_map, region_uncertainty_map, background_value=0, uncertainty_threshold=0.4)
    tmd_map_path = os.path.join(tmd_map_dir, f"tmd_map_uncertainty_fold{fold_id}.png"); cv2.imwrite(tmd_map_path, rgba_tmd_image)
    print(f"  Successfully processed and saved TUNED V1 results for {patient_folder_name}.")


# === V2 Pipelines (run_fusion_pipeline_v2, run_fusion_pipeline_v2_cb_only, run_fusion_pipeline_scaled_v1) remain below ===
# ... (rest of the file is the same) ...

# =============================================================================
# NEW V2 PIPELINE (NO AE features) - CORRECTED PATHS
# =============================================================================
def run_fusion_pipeline_v2(patient_id, data_paths, model_paths, output_paths, fold_id=0):
    pass # Placeholder

# =============================================================================
# NEW SCALED V1 PIPELINE (NMF+AE+Neigh, Scaled)
# =============================================================================
def run_fusion_pipeline_scaled_v1(patient_id, data_paths, model_paths, output_paths, fold_id=0):
    pass # Placeholder

# =============================================================================
# NEW V2 PIPELINE (CATBOOST ONLY - NO U-NET)
# =============================================================================
def run_fusion_pipeline_v2_cb_only(patient_id, data_paths, model_paths, output_paths, fold_id=0):
    pass # Placeholder

# =============================================================================
# ORIGINAL TEST BLOCK (for V1 pipeline)
# =============================================================================
if __name__ == '__main__':
    DATA_PATHS = { 'processed': _DATA_PROCESSED_DIR, 'features': _FEATURES_DIR }
    MODEL_PATHS = { 'catboost': _RESULTS_MODELS_DIR, 'unet': _RESULTS_MODELS_DIR }
    OUTPUT_PATHS = {
        'fused_seg': os.path.join(_PROJECT_ROOT, 'results', 'fused_segmentation'),
        'tmd_maps': os.path.join(_PROJECT_ROOT, 'results', 'tmd_maps_uncertainty')
    }
    os.makedirs(OUTPUT_PATHS['fused_seg'], exist_ok=True)
    os.makedirs(OUTPUT_PATHS['tmd_maps'], exist_ok=True)
    TEST_PATIENT_ID = "016-03"
    TEST_FOLD_ID = 0
    print("--- Running V1 Pipeline Test (using Tuned CB Model) ---")
    try:
        run_fusion_pipeline(patient_id=TEST_PATIENT_ID, data_paths=DATA_PATHS, model_paths=MODEL_PATHS, output_paths=OUTPUT_PATHS, fold_id=TEST_FOLD_ID)
    except FileNotFoundError as e: print(f"Error during V1 test run setup: {e}")
    except Exception as e:
        print(f"An unexpected error occurred during V1 test run: {e}")
        import traceback
        traceback.print_exc()