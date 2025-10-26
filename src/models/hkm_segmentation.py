# src/models/hkm_segmentation.py

import os
import sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from tqdm import tqdm
import joblib # For saving intermediate results or models if needed
import cv2 # For potential morphology operations

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

# Define paths relative to project root
PROCESSED_DATA_DIR = 'data_processed'
# Define where to save HKM segmentation maps
HKM_OUTPUT_DIR = os.path.join(PROCESSED_DATA_DIR, 'hkm_segmentation')

os.makedirs(HKM_OUTPUT_DIR, exist_ok=True)

# --- HKM Configuration ---
CONFIG = {
    "N_CLUSTERS": 24, # Target number of clusters (as used in Leon et al.)
    "INIT_METHOD": 'k-means++', # K-Means initialization
    "N_INIT": 5, # Number of times K-Means runs with different centroids
    "MAX_ITER_KMEANS": 100, # Max iterations for a single K-Means run
    "RANDOM_STATE": 42,
    "APPLY_TO_ALL": True, # Flag to process all data or just a sample
}

def load_processed_cube_for_hkm(folder_name):
    """Loads a preprocessed reflectance cube for HKM."""
    filename = f"{folder_name}_reflectance.npy"
    filepath = os.path.join(PROCESSED_DATA_DIR, folder_name, filename)
    if os.path.exists(filepath):
        try:
            cube = np.load(filepath)
            # Basic validation
            if cube is None or cube.ndim != 3 or cube.shape[2] == 0:
                 print(f"Warning: Invalid cube shape loaded from {filepath}. Skipping.")
                 return None
            return cube
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None
    else:
        # print(f"Warning: Processed file not found: {filepath}") # Reduce verbosity
        return None

def apply_hkm(cube, n_clusters, init='k-means++', n_init=5, max_iter=100, random_state=42):
    """
    Applies K-Means clustering to the pixels of an HSI cube.
    Hierarchical K-Means usually involves multiple steps, but often a single K-Means
    with a sufficient number of clusters provides good initial segmentation.
    A true HKM might apply K-Means, then split the largest cluster, etc.
    For simplicity matching Leon et al.'s likely approach, we use standard K-Means.

    Args:
        cube (np.array): Preprocessed HSI cube (H, W, B).
        n_clusters (int): The target number of clusters (K).
        init, n_init, max_iter, random_state: K-Means parameters.

    Returns:
        np.array: Segmentation map (H, W) with cluster labels (0 to K-1).
                  Returns None if clustering fails.
    """
    h, w, b = cube.shape
    # Reshape cube into a 2D array (N_pixels, N_bands)
    pixel_vectors = cube.reshape(-1, b)

    # Filter out pure black pixels if necessary (can improve clustering)
    # mask = np.any(pixel_vectors > 0.01, axis=1)
    # valid_pixels = pixel_vectors[mask]
    # if valid_pixels.shape[0] < n_clusters:
    #     print(f"Warning: Not enough valid pixels ({valid_pixels.shape[0]}) for {n_clusters} clusters. Skipping.")
    #     return None # Cannot cluster if fewer points than clusters

    # Use all pixels for simplicity, handle potential errors
    valid_pixels = pixel_vectors
    if valid_pixels.shape[0] < n_clusters:
         print(f"Warning: Fewer pixels ({valid_pixels.shape[0]}) than clusters ({n_clusters}). Reducing K.")
         n_clusters = max(1, valid_pixels.shape[0]) # Reduce K, ensure at least 1

    try:
        print(f"  Applying K-Means (k={n_clusters})...")
        kmeans = KMeans(n_clusters=n_clusters,
                        init=init,
                        n_init=n_init,
                        max_iter=max_iter,
                        random_state=random_state,
                        verbose=0) # Set verbose=1 for more details
        # Fit K-Means on the valid pixel data
        kmeans.fit(valid_pixels)

        # Create the segmentation map
        # Assign labels back to the original pixel grid structure
        # Note: If filtering was used, assigning back needs care
        segmentation_map = kmeans.labels_.reshape(h, w)

        # Optional: Apply morphological opening/closing to smooth small regions
        # kernel = np.ones((3,3), np.uint8)
        # segmentation_map_smooth = cv2.morphologyEx(segmentation_map.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        # segmentation_map_smooth = cv2.morphologyEx(segmentation_map_smooth, cv2.MORPH_CLOSE, kernel)
        # return segmentation_map_smooth

        return segmentation_map.astype(np.uint8) # Return as integer labels

    except Exception as e:
        print(f"  ERROR during K-Means fitting: {e}")
        return None

# --- Main Execution ---
if __name__ == "__main__":
    print(f"--- Starting HKM Segmentation Generation ---")

    # Determine which files to process
    if CONFIG["APPLY_TO_ALL"]:
        # Process all data based on manifest.csv
        manifest_path = os.path.join('.', 'manifest.csv') # Assumes manifest in root
        if not os.path.exists(manifest_path):
             sys.exit(f"ERROR: Cannot apply to all. Manifest not found: {manifest_path}")
        all_df = pd.read_csv(manifest_path)
        print(f"Processing all {len(all_df)} cubes listed in {manifest_path}...")
    else:
        # Example: Process only Fold 0 test set for faster testing
        fold_manifest = os.path.join('.', 'test_fold_0.csv')
        if not os.path.exists(fold_manifest):
             sys.exit(f"ERROR: Test manifest for Fold 0 not found: {fold_manifest}")
        all_df = pd.read_csv(fold_manifest)
        print(f"Processing {len(all_df)} cubes from {fold_manifest}...")

    success_count = 0
    fail_count = 0
    for _, row in tqdm(all_df.iterrows(), total=len(all_df), desc="Generating HKM maps"):
        if 'folder_name' not in row:
            print("ERROR: 'folder_name' missing from manifest row. Skipping.")
            fail_count += 1
            continue
        folder_name = row['folder_name']

        # Load the preprocessed cube
        cube = load_processed_cube_for_hkm(folder_name)
        if cube is None:
            print(f"Skipping HKM for {folder_name} (load failed).")
            fail_count += 1
            continue

        # Apply HKM (K-Means)
        hkm_map = apply_hkm(cube, n_clusters=CONFIG["N_CLUSTERS"],
                            init=CONFIG["INIT_METHOD"], n_init=CONFIG["N_INIT"],
                            max_iter=CONFIG["MAX_ITER_KMEANS"], random_state=CONFIG["RANDOM_STATE"])

        if hkm_map is not None:
            # Save the HKM map
            hkm_subdir = os.path.join(HKM_OUTPUT_DIR, folder_name)
            os.makedirs(hkm_subdir, exist_ok=True)
            hkm_filename = f"hkm_k{CONFIG['N_CLUSTERS']}.npy"
            hkm_save_path = os.path.join(hkm_subdir, hkm_filename)
            try:
                np.save(hkm_save_path, hkm_map)
                success_count += 1
            except Exception as e:
                 print(f"ERROR saving HKM map for {folder_name}: {e}")
                 fail_count += 1
        else:
            print(f"Skipping save for {folder_name} (HKM failed).")
            fail_count += 1

    print("\n--- HKM Segmentation Generation Complete ---")
    print(f"Successfully generated HKM maps for: {success_count} cubes.")
    if fail_count > 0:
        print(f"Failed to generate/save HKM maps for: {fail_count} cubes.")
    print(f"HKM maps saved in subdirectories under: {HKM_OUTPUT_DIR}")