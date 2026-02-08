"""
Data Preprocessing for Phase 4 AI Models
Loads Phase 3 transport features and prepares for training
"""

import numpy as np
import pandas as pd
import h5py
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import json
from typing import Tuple, Dict, Any

class NanowireDataPreprocessor:
    """Preprocess Phase 3 transport features for AI training"""
    
    def __init__(self, data_path: str = 'data/Transport_Features_Final/'):
        self.data_path = data_path
        self.scalers = {}
        self.data_stats = {}
        
    def load_all_data(self, max_samples: int = None, 
                   use_scaled: bool = True, 
                   use_fixed: bool = False) -> Dict[str, np.ndarray]:
        """
        Load all data from Phase 3 HDF5 files
        
        Args:
            max_samples: Maximum number of samples to load (for testing)
        
        Returns:
            Dictionary with arrays: parameters, features, conductance, labels
        """
        print(f"Loading data from {self.data_path}")
        
        all_data = {
            'parameters': [],
            'features': [],
            'conductance': [],
            'labels': []
        }
        
        # Find all HDF5 files
        h5_files = []
        if os.path.exists(self.data_path):
            all_files = os.listdir(self.data_path)
            
            # Try fixed data first if requested
            if use_fixed:
                fixed_dir = 'data/Transport_Features_Fixed/'
                if os.path.exists(fixed_dir):
                    fixed_files = [f for f in os.listdir(fixed_dir) if f.endswith('.h5') and 'fixed' in f]
                    if fixed_files:
                        print(f"Using fixed data files ({len(fixed_files)} files)")
                        h5_files = [os.path.join(fixed_dir, f) for f in sorted(fixed_files)]
                        self.data_path = fixed_dir  # Update path for metadata
                    else:
                        print("No fixed data found, falling back to scaled...")
                        use_fixed = False
            
            if not use_fixed:
                # Prioritize scaled files if available
                scaled_files = [f for f in all_files if f.endswith('.h5') and 'scaled' in f]
                regular_files = [f for f in all_files if f.endswith('.h5') and 'scaled' not in f]
                
                if use_scaled and scaled_files:
                    print(f"Using scaled data files ({len(scaled_files)} files)")
                    h5_files = [os.path.join(self.data_path, f) for f in sorted(scaled_files)]
                else:
                    print(f"Using regular data files ({len(regular_files)} files)")
                    h5_files = [os.path.join(self.data_path, f) for f in sorted(regular_files)]
        
        if not h5_files:
            # Fallback: create synthetic data for testing
            print("No HDF5 files found. Creating synthetic data for testing.")
            return self._create_synthetic_data(1000)
        
        # Load data from each file
        total_samples = 0
        for h5_file in sorted(h5_files):
            try:
                with h5py.File(h5_file, 'r') as f:
                    # Get number of samples in this file
                    n_samples = f['parameters'].shape[0]
                    
                    # Check if we've reached max_samples
                    if max_samples and total_samples >= max_samples:
                        break
                    
                    # Determine how many samples to take from this file
                    samples_to_take = n_samples
                    if max_samples:
                        remaining = max_samples - total_samples
                        samples_to_take = min(remaining, n_samples)
                    
                    # Load data
                    all_data['parameters'].append(f['parameters'][:samples_to_take])
                    all_data['features'].append(f['features'][:samples_to_take])
                    all_data['conductance'].append(f['conductance'][:samples_to_take])
                    all_data['labels'].append(f['yield_labels'][:samples_to_take])
                    
                    total_samples += samples_to_take
                    print(f"  Loaded {samples_to_take} samples from {os.path.basename(h5_file)}")
                    
                    if max_samples and total_samples >= max_samples:
                        break
                        
            except Exception as e:
                print(f"Error loading {h5_file}: {e}")
                continue
        
        # Concatenate all batches
        for key in all_data:
            if all_data[key]:  # Check if list is not empty
                all_data[key] = np.concatenate(all_data[key], axis=0)
            else:
                all_data[key] = np.array([])
        
        print(f"Total samples loaded: {len(all_data['labels'])}")
        
        # Calculate and store statistics
        self._calculate_statistics(all_data)
        
        return all_data
    
    def _create_synthetic_data(self, n_samples: int) -> Dict[str, np.ndarray]:
        """Create synthetic data for testing when real data is not available"""
        print(f"Creating synthetic data for testing ({n_samples} samples)")
        
        # Synthetic fabrication parameters (6 parameters as in Phase 2)
        parameters = np.random.randn(n_samples, 6)
        
        # Synthetic topological features (6 features as in Phase 3)
        features = np.random.randn(n_samples, 6)
        # Ensure some features are correlated (like real data)
        features[:, 1] = 0.3 * features[:, 0] + 0.7 * np.random.randn(n_samples)
        features[:, 3] = -0.5 * features[:, 2] + 0.5 * np.random.randn(n_samples)
        
        # Synthetic conductance spectra (100 energy points)
        conductance = np.random.rand(n_samples, 100)
        # Add some structure to conductance
        for i in range(n_samples):
            x = np.linspace(-2, 2, 100)
            conductance[i] = np.exp(-x**2) + 0.1 * np.random.randn(100)
        
        # Synthetic yield labels (60-70% yield as expected)
        labels = (np.random.rand(n_samples) > 0.35).astype(int)
        
        all_data = {
            'parameters': parameters,
            'features': features,
            'conductance': conductance,
            'labels': labels
        }
        
        self._calculate_statistics(all_data)
        
        return all_data
    
    def _calculate_statistics(self, data: Dict[str, np.ndarray]):
        """Calculate and store data statistics"""
        if len(data['features']) > 0:
            self.data_stats = {
                'n_samples': len(data['labels']),
                'feature_means': np.mean(data['features'], axis=0).tolist(),
                'feature_stds': np.std(data['features'], axis=0).tolist(),
                'yield_percentage': np.mean(data['labels']) * 100,
                'feature_names': [
                    'topological_gap', 'zbp_height', 'localization_length',
                    'disorder_score', 'andreev_index', 'robustness'
                ],
                'parameter_names': [
                    'growth_temp', 'al_thickness', 'disorder_strength',
                    'interface_roughness', 'magnetic_field', 'etching_depth'
                ]
            }
    
    def preprocess_features(self, features: np.ndarray, 
                           fit_scaler: bool = True) -> np.ndarray:
        """
        Normalize features using MinMaxScaler
        
        Args:
            features: Input features array
            fit_scaler: Whether to fit new scaler or use existing
        
        Returns:
            Normalized features
        """
        if 'features' not in self.scalers or fit_scaler:
            self.scalers['features'] = MinMaxScaler()
            features_normalized = self.scalers['features'].fit_transform(features)
        else:
            features_normalized = self.scalers['features'].transform(features)
        
        return features_normalized
    
    def preprocess_conductance(self, conductance: np.ndarray,
                              fit_scaler: bool = True) -> np.ndarray:
        """
        Normalize conductance spectra
        
        Args:
            conductance: Conductance spectra array
            fit_scaler: Whether to fit new scaler or use existing
        
        Returns:
            Normalized conductance
        """
        if 'conductance' not in self.scalers or fit_scaler:
            self.scalers['conductance'] = MinMaxScaler()
            # Reshape for scaler: (n_samples * n_points, 1)
            original_shape = conductance.shape
            conductance_flat = conductance.reshape(-1, 1)
            conductance_normalized = self.scalers['conductance'].fit_transform(conductance_flat)
            conductance_normalized = conductance_normalized.reshape(original_shape)
        else:
            original_shape = conductance.shape
            conductance_flat = conductance.reshape(-1, 1)
            conductance_normalized = self.scalers['conductance'].transform(conductance_flat)
            conductance_normalized = conductance_normalized.reshape(original_shape)
        
        return conductance_normalized
    
    def split_data(self, features: np.ndarray, labels: np.ndarray,
                  test_size: float = 0.15, val_size: float = 0.15,
                  random_state: int = 42) -> Tuple:
        """
        Split data into train, validation, and test sets
        
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            features, labels, test_size=test_size, random_state=random_state
        )
        
        # Second split: train vs val
        val_relative = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_relative, random_state=random_state
        )
        
        print(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        print(f"Train yield: {np.mean(y_train)*100:.1f}%, "
              f"Val yield: {np.mean(y_val)*100:.1f}%, "
              f"Test yield: {np.mean(y_test)*100:.1f}%")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_preprocessing_info(self, output_dir: str):
        """Save scalers and statistics for reproducibility"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save scalers
        import joblib
        scalers_path = os.path.join(output_dir, 'scalers.joblib')
        joblib.dump(self.scalers, scalers_path)
        
        # Save statistics
        stats_path = os.path.join(output_dir, 'data_statistics.json')
        with open(stats_path, 'w') as f:
            json.dump(self.data_stats, f, indent=2)
        
        print(f"Saved preprocessing info to {output_dir}")
    
    def load_preprocessing_info(self, input_dir: str):
        """Load saved scalers and statistics"""
        import joblib
        
        scalers_path = os.path.join(input_dir, 'scalers.joblib')
        if os.path.exists(scalers_path):
            self.scalers = joblib.load(scalers_path)
        
        stats_path = os.path.join(input_dir, 'data_statistics.json')
        if os.path.exists(stats_path):
            with open(stats_path, 'r') as f:
                self.data_stats = json.load(f)
        
        print(f"Loaded preprocessing info from {input_dir}")

# Quick test function
def test_preprocessor():
    """Test the data preprocessor"""
    print("Testing NanowireDataPreprocessor...")
    
    preprocessor = NanowireDataPreprocessor()
    
    # Load data (with small sample for testing)
    data = preprocessor.load_all_data(max_samples=100)
    
    if len(data['labels']) > 0:
        # Preprocess features
        features_normalized = preprocessor.preprocess_features(data['features'])
        
        # Preprocess conductance
        conductance_normalized = preprocessor.preprocess_conductance(data['conductance'])
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
            features_normalized, data['labels']
        )
        
        print(f"\nTest successful!")
        print(f"Features shape: {features_normalized.shape}")
        print(f"Conductance shape: {conductance_normalized.shape}")
        print(f"Data split shapes: {X_train.shape}, {X_val.shape}, {X_test.shape}")
        
        # Save preprocessing info
        preprocessor.save_preprocessing_info('outputs/phase4_model_training/')
        
        return True
    else:
        print("No data loaded")
        return False

if __name__ == "__main__":
    test_preprocessor()
