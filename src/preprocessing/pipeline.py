# src/preprocessing/pipeline.py (v3 - Added Resampling)

import os
import sys
import numpy as np
import spectral
import cv2
from scipy.signal import savgol_filter, medfilt2d
import joblib

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

# Define paths relative to project root
DATA_RAW_DIR = 'data_raw'
PROCESSED_DATA_DIR = 'data_processed'

# Ensure spectral doesn't warn about headers
spectral.settings.envi_support_nonlowercase_params = True

# --- Parameters ---
SG_WINDOW, SG_ORDER, MEDIAN_KERNEL_SIZE = 7, 3, 3
N_BANDS_RESAMPLED = 128 # Define the target number of bands
STANDARD_WAVELENGTHS = np.linspace(450, 900, N_BANDS_RESAMPLED) # Define target wavelengths

def preprocess_cube(patient_folder_path):
    base_name = os.path.basename(patient_folder_path)
    if '-' not in base_name: return False # Skip non-patient folders

    raw_folder = os.path.join(patient_folder_path, base_name)
    paths = {f: os.path.join(raw_folder, n) for f, n in [("raw_hdr", 'raw.hdr'), ("dark_hdr", 'darkReference.hdr'), ("white_hdr", 'whiteReference.hdr'), ("gtMap_hdr", 'gtMap.hdr')]}
    missing_files = [os.path.basename(p) + " or data" for k, p in paths.items() if not os.path.exists(p) or not os.path.exists(p.replace('.hdr', ''))]
    if missing_files: print(f"Skipping {base_name}: Missing {', '.join(missing_files)}"); return False

    try:
        raw_img = spectral.open_image(paths['raw_hdr']).load(); dark_img = spectral.open_image(paths['dark_hdr']).load()
        white_img = spectral.open_image(paths['white_hdr']).load(); gt_map = spectral.open_image(paths['gtMap_hdr']).read_band(0)
        raw_h, raw_w, _ = raw_img.shape; gt_h, gt_w = gt_map.shape; dark_h, dark_w, _ = dark_img.shape; white_h, white_w, _ = white_img.shape

        # Resize references if needed
        if not (raw_h == gt_h == dark_h == white_h and raw_w == gt_w == dark_w == white_w):
             print(f"Warning: Dim mismatch {base_name}. Resizing refs.")
             dark_img = cv2.resize(dark_img.squeeze(), (raw_w, raw_h), cv2.INTER_NEAREST)[..., np.newaxis]
             white_img = cv2.resize(white_img.squeeze(), (raw_w, raw_h), cv2.INTER_NEAREST)[..., np.newaxis]
             if gt_map.shape != (raw_h, raw_w): print(f"ERROR: GT size irreconcilable {base_name}. Skipping."); return False

        # Calibration
        denominator = white_img - dark_img + 1e-8; reflectance = np.clip(np.divide(raw_img - dark_img, denominator), 0, 1).astype(np.float32)

        # Spectral Crop
        raw_hdr_info = spectral.envi.read_envi_header(paths['raw_hdr']); wavelengths_orig = np.array([float(w) for w in raw_hdr_info['wavelength']])
        band_indices = np.where((wavelengths_orig >= 450) & (wavelengths_orig <= 900))[0]
        if len(band_indices) == 0: print(f"ERROR: No bands in 450-900nm {base_name}. Skipping."); return False
        reflectance_cropped = reflectance[:, :, band_indices]
        wavelengths_cropped = wavelengths_orig[band_indices] # Keep track of wavelengths after cropping

        # Denoising
        try: reflectance_sg = savgol_filter(reflectance_cropped, SG_WINDOW, SG_ORDER, axis=2)
        except ValueError: print(f"Warning: SG failed {base_name}. Skipping SG."); reflectance_sg = reflectance_cropped
        reflectance_denoised = np.array([medfilt2d(reflectance_sg[:,:,i], MEDIAN_KERNEL_SIZE) for i in range(reflectance_sg.shape[2])]).transpose(1,2,0)

        # --- NEW: Spectral Resampling ---
        # Resample along the spectral axis (axis=2) from wavelengths_cropped to STANDARD_WAVELENGTHS
        h, w, b_cropped = reflectance_denoised.shape
        reflectance_resampled = np.zeros((h, w, N_BANDS_RESAMPLED), dtype=np.float32)
        # Apply interpolation pixel by pixel (can be slow, but robust)
        # Faster alternative: reshape, apply interp, reshape back if memory allows
        for r in range(h):
             for c in range(w):
                  reflectance_resampled[r, c, :] = np.interp(
                       STANDARD_WAVELENGTHS, wavelengths_cropped, reflectance_denoised[r, c, :]
                  )
        # --------------------------------

        # Prepare Save Paths
        output_dir = os.path.join(PROCESSED_DATA_DIR, base_name);
        try: os.makedirs(output_dir, exist_ok=True)
        except OSError as e: print(f"!!! FAILED to create dir {output_dir}: {e}"); return False
        hsi_save_path = os.path.join(output_dir, f'{base_name}_reflectance.npy')
        gt_save_path = os.path.join(output_dir, f'{base_name}_ground_truth.npy')

        # Save RESAMPLED HSI and GT
        np.save(hsi_save_path, reflectance_resampled.astype(np.float32)) # Save the 128-band cube
        np.save(gt_save_path, gt_map.astype(np.uint8))

        # Post-Save Verification
        hsi_saved_ok = os.path.exists(hsi_save_path); gt_saved_ok = os.path.exists(gt_save_path)
        if not (hsi_saved_ok and gt_saved_ok): print(f"!!! FAILED post-save check {base_name}."); return False
        return True

    except Exception as e:
        print(f"!!! FAILED processing {base_name}: {type(e).__name__} - {e}"); import traceback; traceback.print_exc(); return False