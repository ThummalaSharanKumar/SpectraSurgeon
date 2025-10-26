# src/utils/split_data.py
import pandas as pd, os, sys
from sklearn.model_selection import train_test_split
print("--- Performing 5x Repeated Patient-Level Splits ---")
MANIFEST_FILE = 'manifest.csv'; OUTPUT_DIR = '.'; NUM_FOLDS = 5; TRAIN_RATIO = 0.60; VAL_RATIO = 0.20
if not os.path.exists(MANIFEST_FILE): print(f"!!! ERROR: '{MANIFEST_FILE}' not found."); sys.exit(1)
manifest_df = pd.read_csv(MANIFEST_FILE); print(f"Loaded manifest: {len(manifest_df)} captures.")
patient_ids = manifest_df['patient_id'].unique(); print(f"Found {len(patient_ids)} unique patients.")
if len(patient_ids) < 3: print("!!! ERROR: Not enough patients for split."); sys.exit(1)
for i in range(NUM_FOLDS):
    print(f"\n--- Creating Fold {i} ---"); fold_rs = 42 + i
    train_pats, tmp_pats = train_test_split(patient_ids, test_size=1.0 - TRAIN_RATIO, random_state=fold_rs)
    test_prop_in_tmp = (1.0 - TRAIN_RATIO - VAL_RATIO) / (1.0 - TRAIN_RATIO)
    val_pats, test_pats = train_test_split(tmp_pats, test_size=test_prop_in_tmp, random_state=fold_rs)
    print(f"Fold {i}: {len(train_pats)} train, {len(val_pats)} val, {len(test_pats)} test patients.")
    train_df, val_df, test_df = manifest_df[manifest_df['patient_id'].isin(train_pats)], manifest_df[manifest_df['patient_id'].isin(val_pats)], manifest_df[manifest_df['patient_id'].isin(test_pats)]
    print(f"  -> {len(train_df)} train, {len(val_df)} val, {len(test_df)} test captures.")
    train_df.to_csv(os.path.join(OUTPUT_DIR, f'train_fold_{i}.csv'), index=False)
    val_df.to_csv(os.path.join(OUTPUT_DIR, f'val_fold_{i}.csv'), index=False)
    test_df.to_csv(os.path.join(OUTPUT_DIR, f'test_fold_{i}.csv'), index=False)
print("\n--- Success! Created 5 sets of split files. ---")