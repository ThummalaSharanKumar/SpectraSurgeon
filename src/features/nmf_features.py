# src/features/nmf_features.py (v3 - Use Folder Name)

import os, sys, numpy as np, pandas as pd
from sklearn.decomposition import NMF
import joblib, matplotlib.pyplot as plt, spectral
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); sys.path.insert(0, project_root)
PROCESSED_DATA_DIR = 'data_processed'; FEATURE_DIR = os.path.join(PROCESSED_DATA_DIR, 'features')
NMF_MODEL_DIR = os.path.join('results', 'reducers'); NMF_VIS_DIR = os.path.join('results', 'nmf_visualizations')
MANIFEST_DIR = '.'
os.makedirs(FEATURE_DIR, exist_ok=True); os.makedirs(NMF_MODEL_DIR, exist_ok=True); os.makedirs(NMF_VIS_DIR, exist_ok=True)
spectral.settings.envi_support_nonlowercase_params = True

# --- CORRECTED: Use folder_name ---
def load_processed_cube(folder_name):
    """Loads a preprocessed reflectance cube using the exact folder name."""
    filename = f"{folder_name}_reflectance.npy"
    filepath = os.path.join(PROCESSED_DATA_DIR, folder_name, filename) # Use folder_name directly
    if not os.path.exists(filepath): print(f"DEBUG: File check FAILED for: {filepath}"); return None
    try:
        cube = np.load(filepath)
        if cube is None or cube.size == 0 or cube.ndim < 3: print(f"DEBUG: Invalid file: {filepath}"); return None
        return cube
    except Exception as e: print(f"DEBUG: Error loading {filepath}: {type(e).__name__} - {e}"); return None
# --- End Correction ---

def train_nmf(data_list, n_components, max_iter=300, random_state=42):
    print(f"Training NMF k={n_components}..."); pixel_matrix = np.concatenate(data_list, axis=0); pixel_matrix = np.maximum(pixel_matrix, 0)
    if pixel_matrix.shape[0] > 1_000_000: print(f"Subsampling 1M pixels..."); rng = np.random.default_rng(random_state); indices = rng.choice(pixel_matrix.shape[0], 1_000_000, replace=False); pixel_matrix = pixel_matrix[indices]
    nmf_model = NMF(n_components=n_components, init='nndsvda', max_iter=max_iter, random_state=random_state, solver='mu', beta_loss='kullback-leibler', tol=1e-4, verbose=1)
    nmf_model.fit(pixel_matrix); print(f"NMF done. Recons. error: {nmf_model.reconstruction_err_:.4f}"); return nmf_model

def visualize_nmf_components(nmf_model, wavelengths, save_path):
    plt.figure(figsize=(12, 6)); plt.ioff() # Turn off interactive mode
    for i, component in enumerate(nmf_model.components_): plt.plot(wavelengths, component, label=f'Comp {i+1}')
    plt.xlabel('Wavelength (nm)'); plt.ylabel('Intensity'); plt.title(f'NMF Components (k={nmf_model.n_components})')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5)); plt.grid(True); plt.tight_layout(rect=[0, 0, 0.85, 1])
    plt.savefig(save_path); plt.close(); print(f"NMF components saved: {save_path}")

def apply_nmf_to_cube(nmf_model, cube):
    h, w, b = cube.shape; pixels = cube.reshape(h * w, b); pixels = np.maximum(pixels, 0)
    nmf_features = nmf_model.transform(pixels); feature_map = nmf_features.reshape(h, w, nmf_model.n_components); return feature_map

# --- CORRECTED: Use folder_name ---
def get_wavelengths_from_data(sample_folder_name):
    """ Reads wavelengths from a sample raw HDR file, using folder name """
    try:
        # Construct path back to the raw HDR using the original folder name
        raw_hdr_path = os.path.join('data_raw', sample_folder_name, sample_folder_name, 'raw.hdr')
        if not os.path.exists(raw_hdr_path): print(f"Warning: Raw HDR not found at {raw_hdr_path}"); return None
        hdr_info = spectral.envi.read_envi_header(raw_hdr_path)
        wavelengths = np.array([float(w) for w in hdr_info['wavelength']])
        indices = np.where((wavelengths >= 450) & (wavelengths <= 900))[0]
        if len(indices) == 0: return None
        return wavelengths[indices]
    except Exception as e: print(f"Error reading wavelengths for {sample_folder_name}: {e}"); return None
# --- End Correction ---

if __name__ == "__main__":
    N_COMPONENTS = 15; NUM_TRAIN_SAMPLES_FOR_NMF = 20; FOLD_TO_PROCESS = 0
    train_manifest_path = os.path.join(MANIFEST_DIR, f'train_fold_{FOLD_TO_PROCESS}.csv')
    print(f"Loading data from {train_manifest_path} for NMF training...")
    if not os.path.exists(train_manifest_path): sys.exit(f"ERROR: {train_manifest_path} not found.")

    train_df = pd.read_csv(train_manifest_path)
    # Check if 'folder_name' column exists
    if 'folder_name' not in train_df.columns:
        sys.exit("ERROR: 'folder_name' column not found in manifest. Please regenerate manifest and splits.")

    sample_df = train_df.sample(n=min(NUM_TRAIN_SAMPLES_FOR_NMF, len(train_df)), random_state=42)

    training_pixels_list = []; processed_wavelengths = None
    sample_folder_name_for_wv = None; load_success_count = 0

    print("--- Starting Data Loading ---")
    for _, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc="Loading training cubes"):
        # --- CORRECTED: Pass folder_name ---
        cube = load_processed_cube(row['folder_name'])
        # --- End Correction ---
        if cube is not None:
            load_success_count += 1
            h, w, b = cube.shape; training_pixels_list.append(cube.reshape(h * w, b))
            if sample_folder_name_for_wv is None: sample_folder_name_for_wv = row['folder_name']

    print(f"--- Data Loading Complete: Successfully loaded {load_success_count}/{len(sample_df)} cubes ---")
    if not training_pixels_list: sys.exit("ERROR: No valid training data loaded.")

    if sample_folder_name_for_wv: processed_wavelengths = get_wavelengths_from_data(sample_folder_name_for_wv)
    num_bands_in_data = training_pixels_list[0].shape[1]
    if processed_wavelengths is None or len(processed_wavelengths) != num_bands_in_data:
        print(f"Warning: Using default wavelengths ({num_bands_in_data} bands, 450-900nm)."); processed_wavelengths = np.linspace(450, 900, num_bands_in_data)

    nmf_model = train_nmf(training_pixels_list, n_components=N_COMPONENTS)
    model_filename = f"nmf_reducer_k{N_COMPONENTS}.pkl"; model_save_path = os.path.join(NMF_MODEL_DIR, model_filename)
    joblib.dump(nmf_model, model_save_path); print(f"NMF model saved to: {model_save_path}")
    vis_filename = f"nmf_components_k{N_COMPONENTS}.png"; vis_save_path = os.path.join(NMF_VIS_DIR, vis_filename)
    visualize_nmf_components(nmf_model, processed_wavelengths, vis_save_path)

    print("\nApplying trained NMF to all datasets...")
    all_manifests = []
    for i in range(5):
        for split in ['train', 'val', 'test']:
            manifest_path = os.path.join(MANIFEST_DIR, f'{split}_fold_{i}.csv')
            if os.path.exists(manifest_path): df = pd.read_csv(manifest_path); df['split'] = split; df['fold'] = i; all_manifests.append(df)
            else: print(f"Warning: Manifest not found {manifest_path}")
    if not all_manifests: sys.exit("ERROR: No split manifests found.")
    full_df = pd.concat(all_manifests, ignore_index=True); print(f"Applying NMF to {len(full_df)} total cubes...")
    apply_failed_count = 0
    for _, row in tqdm(full_df.iterrows(), total=len(full_df), desc=f"Applying NMF k={N_COMPONENTS}"):
        # --- CORRECTED: Pass folder_name ---
        cube = load_processed_cube(row['folder_name'])
        # --- End Correction ---
        if cube is not None:
            if cube.shape[2] != num_bands_in_data: print(f"ERROR: Band mismatch {row['folder_name']}. Skipping."); apply_failed_count += 1; continue
            try:
                feature_map = apply_nmf_to_cube(nmf_model, cube)
                # --- CORRECTED: Use folder_name for save path ---
                feature_subdir = os.path.join(FEATURE_DIR, row['folder_name'])
                # --- End Correction ---
                os.makedirs(feature_subdir, exist_ok=True); feature_filename = f"nmf_k{N_COMPONENTS}.npy"; feature_save_path = os.path.join(feature_subdir, feature_filename)
                np.save(feature_save_path, feature_map.astype(np.float32))
            except Exception as e: print(f"Error applying NMF to {row['folder_name']}: {e}"); apply_failed_count += 1
        else: apply_failed_count += 1
    print("\n--- NMF Feature Engineering Complete ---")
    if apply_failed_count > 0: print(f"Warning: Failed to apply/save NMF for {apply_failed_count} cubes.")