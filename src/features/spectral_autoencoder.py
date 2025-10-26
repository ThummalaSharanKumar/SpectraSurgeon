# src/features/spectral_autoencoder.py

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import sys
from tqdm import tqdm
import joblib # Using joblib for consistency, though torch.save is used here

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

# Define paths relative to project root
PROCESSED_DATA_DIR = 'data_processed'
FEATURE_DIR = os.path.join(PROCESSED_DATA_DIR, 'features')
RESULTS_DIR = 'results'
ENCODER_SAVE_DIR = os.path.join(RESULTS_DIR, 'models') # Changed to save in models subdir
ENCODER_SAVE_PATH = os.path.join(ENCODER_SAVE_DIR, 'spectral_encoder.pth')
MANIFEST_DIR = '.' # Assumes manifest CSVs are in the root

os.makedirs(FEATURE_DIR, exist_ok=True)
os.makedirs(ENCODER_SAVE_DIR, exist_ok=True)

# --- Configuration ---
CONFIG = {
    "N_BANDS": 128,          # Expected number of spectral bands after preprocessing
    "EMBEDDING_DIM": 32,     # Size of the compressed feature vector
    "EPOCHS": 30,            # Number of epochs (adjust based on convergence)
    "BATCH_SIZE": 1024,      # Larger batch size for pixel-level training
    "LEARNING_RATE": 1e-3,
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "NUM_PIXELS_TO_TRAIN": 2_000_000, # Max pixels from training set for AE
    "FOLD_TO_USE": 0,        # Use Fold 0 training data
}

# --- 1D Autoencoder Architecture ---
class SpectralEncoder(nn.Module):
    def __init__(self, input_dim=CONFIG["N_BANDS"], embedding_dim=CONFIG["EMBEDDING_DIM"]):
        super().__init__()
        # Calculate expected size after pooling
        conv_output_len = input_dim // 8
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2), # Slightly larger kernel
            nn.BatchNorm1d(16), nn.ReLU(True), nn.MaxPool1d(2), # 128 -> 64
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32), nn.ReLU(True), nn.MaxPool1d(2), # 64 -> 32
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(True), nn.MaxPool1d(2), # 32 -> 16
            nn.Flatten(),
            nn.Linear(64 * conv_output_len, embedding_dim),
            nn.ReLU(True) # Add ReLU activation to embedding
        )
    def forward(self, x):
        # Input x shape: (Batch, N_Bands) -> need (Batch, 1, N_Bands) for Conv1d
        if x.ndim == 2: x = x.unsqueeze(1)
        return self.encoder(x)

class SpectralDecoder(nn.Module):
    def __init__(self, input_dim=CONFIG["N_BANDS"], embedding_dim=CONFIG["EMBEDDING_DIM"]):
        super().__init__()
        conv_output_len = input_dim // 8
        self.linear_input_size = 64 * conv_output_len
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, self.linear_input_size),
            nn.ReLU(True),
            nn.Unflatten(1, (64, conv_output_len)), # Reshape for ConvTranspose1d
            nn.ConvTranspose1d(64, 32, kernel_size=2, stride=2), # 16 -> 32
            nn.BatchNorm1d(32), nn.ReLU(True),
            nn.ConvTranspose1d(32, 16, kernel_size=2, stride=2), # 32 -> 64
            nn.BatchNorm1d(16), nn.ReLU(True),
            nn.ConvTranspose1d(16, 1, kernel_size=2, stride=2), # 64 -> 128
            nn.Sigmoid() # Output reflectance [0, 1]
        )
    def forward(self, x):
        x = self.decoder(x)
        # Output shape: (Batch, 1, N_Bands) -> squeeze to (Batch, N_Bands)
        return x.squeeze(1)

class SpectralAutoencoder(nn.Module):
    def __init__(self, input_dim=CONFIG["N_BANDS"], embedding_dim=CONFIG["EMBEDDING_DIM"]):
        super().__init__()
        self.encoder = SpectralEncoder(input_dim, embedding_dim)
        self.decoder = SpectralDecoder(input_dim, embedding_dim)
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# --- Dataset for Loading Only Spectra ---
class SpectralPixelDataset(Dataset):
    def __init__(self, manifest_path, max_pixels=None, random_state=42):
        self.manifest_path = manifest_path
        self.pixels = self._load_all_pixels(max_pixels, random_state)
        if self.pixels is None or len(self.pixels) == 0:
             raise ValueError("Failed to load any pixels for the SpectralPixelDataset.")

    def _load_all_pixels(self, max_pixels, random_state):
        print(f"Loading spectral pixels from manifest: {self.manifest_path}")
        if not os.path.exists(self.manifest_path):
             print(f"ERROR: Manifest file not found: {self.manifest_path}")
             return None
        df = pd.read_csv(self.manifest_path)
        all_pixels_list = []
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading cubes for pixels"):
            # Use hsi_path which points to processed reflectance .npy
            reflectance_path = row['hsi_path']
            if not os.path.exists(reflectance_path):
                print(f"Warning: File not found {reflectance_path}, skipping.")
                continue
            try:
                cube = np.load(reflectance_path)
                h, w, b = cube.shape
                # Crucial check for band number consistency
                if b != CONFIG["N_BANDS"]:
                     print(f"Warning: Cube {reflectance_path} has {b} bands, expected {CONFIG['N_BANDS']}. Skipping.")
                     continue
                pixels = cube.reshape(h * w, b)
                # Filter out pure black pixels (optional, might improve training)
                # valid_pixels = pixels[np.any(pixels > 0.01, axis=1)]
                # if valid_pixels.shape[0] > 0:
                #    all_pixels_list.append(valid_pixels.astype(np.float32))
                all_pixels_list.append(pixels.astype(np.float32)) # Keep all pixels for now
            except Exception as e:
                 print(f"Error loading {reflectance_path}: {e}")

        if not all_pixels_list:
            print("ERROR: No pixels could be loaded from the manifest files.")
            return None

        full_pixel_matrix = np.concatenate(all_pixels_list, axis=0)
        
        if max_pixels is not None and full_pixel_matrix.shape[0] > max_pixels:
            print(f"Subsampling {max_pixels} pixels from {full_pixel_matrix.shape[0]}...")
            rng = np.random.default_rng(random_state)
            indices = rng.choice(full_pixel_matrix.shape[0], max_pixels, replace=False)
            return full_pixel_matrix[indices]
        else:
            return full_pixel_matrix

    def __len__(self):
        return len(self.pixels)

    def __getitem__(self, idx):
        spectrum = self.pixels[idx]
        return torch.from_numpy(spectrum)

# --- Function to Apply Encoder ---
def apply_encoder_to_cube(encoder_model, cube, device):
    """Applies trained encoder to an HSI cube to generate embeddings."""
    h, w, b = cube.shape
    pixels = cube.reshape(h * w, b).astype(np.float32)

    encoder_model.eval() # Set model to evaluation mode
    embeddings_list = []
    batch_size = 8192 # Process in manageable batches

    with torch.no_grad():
        for i in range(0, pixels.shape[0], batch_size):
            batch = pixels[i:i+batch_size]
            batch_tensor = torch.from_numpy(batch).to(device)
            embeddings = encoder_model(batch_tensor) # Encoder expects (B, C) -> (B, 1, C) handled internally
            embeddings_list.append(embeddings.cpu().numpy())

    full_embeddings = np.concatenate(embeddings_list, axis=0) # Shape: (H*W, embedding_dim)
    embedding_map = full_embeddings.reshape(h, w, CONFIG["EMBEDDING_DIM"])
    return embedding_map

# --- Main Training and Application ---
if __name__ == "__main__":
    print(f"--- Starting Self-Supervised Spectral Autoencoder Training ---")
    print(f"Using device: {CONFIG['DEVICE']}")

    # --- 1. Load Data ---
    train_manifest = os.path.join(MANIFEST_DIR, f'train_fold_{CONFIG["FOLD_TO_USE"]}.csv')
    try:
        pixel_dataset = SpectralPixelDataset(train_manifest, max_pixels=CONFIG["NUM_PIXELS_TO_TRAIN"])
        pixel_loader = DataLoader(pixel_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=True, num_workers=0)
    except ValueError as e:
        print(f"ERROR creating dataset: {e}")
        sys.exit(1)
    except FileNotFoundError as e:
         print(f"ERROR: {e}")
         sys.exit(1)


    # --- 2. Initialize Model, Loss, Optimizer ---
    model = SpectralAutoencoder().to(CONFIG["DEVICE"])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["LEARNING_RATE"])

    # --- 3. Training Loop ---
    print(f"Training Autoencoder for {CONFIG['EPOCHS']} epochs...")
    for epoch in range(CONFIG["EPOCHS"]):
        model.train()
        running_loss = 0.0
        pbar = tqdm(pixel_loader, desc=f"Epoch {epoch+1}/{CONFIG['EPOCHS']}")
        for spectra in pbar:
            spectra = spectra.to(CONFIG["DEVICE"])
            outputs = model(spectra)
            loss = criterion(outputs, spectra)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix({'loss': running_loss / (pbar.n + 1)}) # Use pbar.n for number processed

        epoch_loss = running_loss / len(pixel_loader)
        print(f"Epoch {epoch+1} finished. Average Loss: {epoch_loss:.6f}")

    # --- 4. Save the Encoder Part ---
    torch.save(model.encoder.state_dict(), ENCODER_SAVE_PATH)
    print(f"Trained spectral encoder saved to: {ENCODER_SAVE_PATH}")

    # --- 5. Apply Encoder to ALL Datasets ---
    print("\nApplying trained encoder to all datasets...")
    encoder_model = SpectralEncoder().to(CONFIG["DEVICE"])
    encoder_model.load_state_dict(torch.load(ENCODER_SAVE_PATH))
    encoder_model.eval()

    all_manifests = []
    for i in range(5):
        for split in ['train', 'val', 'test']:
            manifest_path = os.path.join(MANIFEST_DIR, f'{split}_fold_{i}.csv')
            if os.path.exists(manifest_path):
                df = pd.read_csv(manifest_path); df['split'] = split; df['fold'] = i; all_manifests.append(df)
            else: print(f"Warning: Manifest not found {manifest_path}")
    if not all_manifests: sys.exit("ERROR: No split manifests found.")
    full_df = pd.concat(all_manifests, ignore_index=True)

    print(f"Generating embeddings for {len(full_df)} total cubes...")
    apply_failed_count = 0
    for _, row in tqdm(full_df.iterrows(), total=len(full_df), desc=f"Encoding Embeddings"):
        cube_path = row['hsi_path'] # Path to processed reflectance.npy
        if not os.path.exists(cube_path):
             print(f"Warning: Cube file not found {cube_path}, skipping encoding.")
             apply_failed_count += 1
             continue
        try:
            cube = np.load(cube_path)
            if cube.shape[2] != CONFIG["N_BANDS"]:
                 print(f"Warning: Cube {cube_path} band count mismatch ({cube.shape[2]}). Skipping encoding.")
                 apply_failed_count += 1
                 continue

            embedding_map = apply_encoder_to_cube(encoder_model, cube, CONFIG["DEVICE"])

            # Save the embedding map
            feature_subdir = os.path.join(FEATURE_DIR, row['folder_name']) # Use folder_name from manifest
            os.makedirs(feature_subdir, exist_ok=True)
            embedding_filename = f"ae_embeddings_d{CONFIG['EMBEDDING_DIM']}.npy"
            embedding_save_path = os.path.join(feature_subdir, embedding_filename)
            np.save(embedding_save_path, embedding_map.astype(np.float32))
        except Exception as e:
             print(f"Error applying encoder to {cube_path}: {e}")
             apply_failed_count += 1

    print("\n--- Spectral Autoencoder Processing Complete ---")
    if apply_failed_count > 0:
        print(f"Warning: Failed to generate/save embeddings for {apply_failed_count} cubes.")