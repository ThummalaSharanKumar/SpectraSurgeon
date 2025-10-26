# src/preprocessing/preprocess_all.py
import os, sys
from tqdm import tqdm
from joblib import Parallel, delayed
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); sys.path.insert(0, project_root)
from src.preprocessing.pipeline import preprocess_cube, DATA_RAW_DIR, PROCESSED_DATA_DIR

if __name__ == "__main__":
    print(f"--- Starting Bulk Preprocessing ---"); print(f"Source: {DATA_RAW_DIR}, Dest: {PROCESSED_DATA_DIR}")
    if not os.path.isdir(DATA_RAW_DIR): print(f"ERROR: Raw data dir not found. Exiting."); sys.exit(1)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    patient_folders = [os.path.join(DATA_RAW_DIR, d) for d in os.listdir(DATA_RAW_DIR) if os.path.isdir(os.path.join(DATA_RAW_DIR, d)) and '-' in d]
    if not patient_folders: print(f"ERROR: No patient folders found. Exiting."); sys.exit(1)
    print(f"Found {len(patient_folders)} folders to process.")
    # Use only 2 cores in parallel to reduce memory usage
    # Change this line in preprocess_all.py
    results = Parallel(n_jobs=1, backend="loky")(delayed(preprocess_cube)(folder) for folder in tqdm(patient_folders, desc="Preprocessing Cubes"))
    success_count = sum(1 for r in results if r); failed_count = len(results) - success_count
    print("\n--- Bulk Preprocessing Complete ---"); print(f"Success: {success_count}, Failed: {failed_count}"); print(f"Output: {PROCESSED_DATA_DIR}")