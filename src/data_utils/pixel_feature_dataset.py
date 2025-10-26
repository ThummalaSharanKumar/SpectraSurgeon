import numpy as np
import pandas as pd
import os
from tqdm import tqdm
from scipy.ndimage import uniform_filter 
import joblib

class PixelFeatureDataset:
    def __init__(self, manifest_path, use_neighborhood=True, use_ae=True, nmf_feature_name='nmf_k15', ae_feature_name='ae_embeddings_d32'):
        print(f"Initializing PixelFeatureDataset from: {manifest_path}")
        self.manifest = pd.read_csv(manifest_path)
        self.use_neighborhood = use_neighborhood
        self.use_ae = use_ae
        self.nmf_feature_name = nmf_feature_name
        self.ae_feature_name = ae_feature_name
        self._load_and_prepare_data()

    def _load_single_sample(self, patient_id):
        
        # Get the row for this patient from the manifest
        patient_row = self.manifest[self.manifest['patient_id'] == patient_id]
        if patient_row.empty:
            raise FileNotFoundError(f"Patient ID {patient_id} not found in manifest.")
        
        gt_path = patient_row['gt_path'].iloc[0] # e.g., 'data_processed/004-02/ground_truth.npy'
        
        # Get the patient's data directory (e.g., 'data_processed/004-02')
        patient_dir = os.path.dirname(gt_path)
        
        # Get the main processed directory (e.g., 'data_processed')
        processed_dir = os.path.dirname(patient_dir)
        
        # Get the *folder name* (e.g., "004-02") from the gt_path
        patient_folder_name = os.path.basename(patient_dir) # This gets "004-02"
        
        # Construct feature paths
        nmf_path = os.path.join(processed_dir, 'features', patient_folder_name, f'{self.nmf_feature_name}.npy')
        ae_path = os.path.join(processed_dir, 'features', patient_folder_name, f'{self.ae_feature_name}.npy')
        
        # Load features
        nmf_features = np.load(nmf_path)
        gt_map = np.load(gt_path)
        
        features_list = [nmf_features]
        
        if self.use_ae:
            try:
                ae_features = np.load(ae_path)
                features_list.append(ae_features)
            except FileNotFoundError:
                print(f"Warning: AE features not found for {patient_folder_name}. Skipping.")
                pass

        # =====================================================================
        # THIS IS THE FIX:
        # Replaced the incorrect 'standard_deviation' function with a
        # mathematically correct and efficient calculation.
        # =====================================================================
        if self.use_neighborhood:
            # 5x5 mean and std dev
            window_size = 5
            window_shape = (window_size, window_size, 1) # Define the filter shape
            
            # Calculate mean (this was correct)
            nmf_mean = uniform_filter(nmf_features, size=window_shape, mode='reflect')
            
            # Calculate std dev efficiently
            # std = sqrt( E[X^2] - (E[X])^2 )
            
            # E[X^2]
            nmf_sqr = nmf_features**2
            nmf_mean_sqr = uniform_filter(nmf_sqr, size=window_shape, mode='reflect')
            
            # E[X]^2
            nmf_mean_pow2 = nmf_mean**2
            
            # Variance = E[X^2] - E[X]^2
            nmf_var = nmf_mean_sqr - nmf_mean_pow2
            
            # Clip at 0 to avoid sqrt of small negative numbers from floating point error
            nmf_var[nmf_var < 0] = 0 
            
            nmf_std = np.sqrt(nmf_var)
            
            features_list.extend([nmf_mean, nmf_std])
        # =====================================================================
        # END OF FIX
        # =====================================================================
        
        # Concatenate all features
        all_features = np.concatenate(features_list, axis=-1)
        
        # Unroll features and labels
        H, W, C = all_features.shape
        features_unrolled = all_features.reshape((H * W, C))
        labels_unrolled = gt_map.reshape((H * W,))
        
        # Filter out background (class 0)
        non_bg_mask = (labels_unrolled != 0)
        features_filtered = features_unrolled[non_bg_mask]
        labels_filtered = labels_unrolled[non_bg_mask]
        
        # Create patient ID list (using the original ID, e.g., 4) for filtering later
        patient_ids_filtered = [patient_id] * len(labels_filtered)
        
        return features_filtered, labels_filtered, patient_ids_filtered

    def _load_and_prepare_data(self):
        print("Loading all features and labels into memory...")
        all_features_list = []
        all_labels_list = []
        all_patient_ids_list = []
        
        # This loop is correct
        for patient_id in tqdm(self.manifest['patient_id'].unique(), desc="Loading Samples"):
            try:
                features, labels, patient_ids = self._load_single_sample(patient_id)
                all_features_list.append(features)
                all_labels_list.append(labels)
                all_patient_ids_list.append(patient_ids)
            except Exception as e:
                print(f"Warning: Could not load data for patient {patient_id}. Error: {e}")
                continue
        
        # This part will now work because the lists won't be empty
        self.features = np.concatenate(all_features_list, axis=0)
        self.labels = np.concatenate(all_labels_list, axis=0)
        self.patient_ids = np.concatenate(all_patient_ids_list, axis=0) 
        
        print(f"Loaded total {len(self.labels)} labeled pixels with {self.features.shape[1]} features each.")

    def get_feature_names(self):
        nmf_k = 15 
        ae_d = 32 
        
        nmf_features = [f'nmf_{i}' for i in range(nmf_k)]
        ae_features = [f'ae_{i}' for i in range(ae_d)] if self.use_ae else []
        neighborhood_features = []
        if self.use_neighborhood:
            neighborhood_features.extend([f'nmf_mean_5x5_{i}' for i in range(nmf_k)])
            neighborhood_features.extend([f'nmf_std_5x5_{i}'for i in range(nmf_k)])
            
        return nmf_features + ae_features + neighborhood_features

    def get_data(self, patient_ids=None):
        """
        Returns features and labels. If patient_ids are provided,
        it filters the data for those patients.
        """
        if patient_ids is None:
            # Return all data
            return self.features, self.labels
        
        # Filter by patient_ids
        patient_set = set(patient_ids)
        # Convert self.patient_ids to the same type as patient_ids for comparison
        mask = np.array([pid in patient_set for pid in self.patient_ids])
        
        return self.features[mask], self.labels[mask]