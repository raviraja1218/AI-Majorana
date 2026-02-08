#!/usr/bin/env python3
"""
Dataset Builder for 50,000 Nanowire Configurations - FIXED VERSION
Handles parameter mismatches gracefully
"""

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm
import gc
import json
from datetime import datetime
from pathlib import Path
import sys
from typing import List, Dict, Tuple, Optional

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from simulator.analytical_models.defect_models import DefectModels

class DatasetBuilder:
    """Memory-efficient batch processing for nanowire dataset"""
    
    def __init__(self, batch_size: int = 10000, n_batches: int = 5, 
                 defect_size: Tuple[int, int, int] = (100, 100, 50),
                 device: str = 'auto', seed: int = 42,
                 parameter_file: Optional[str] = None):
        """
        Initialize dataset builder
        
        Args:
            batch_size: Samples per batch
            n_batches: Number of batches
            defect_size: Size of defect maps (x, y, z)
            device: 'cpu' or 'cuda'
            seed: Random seed
            parameter_file: Optional custom parameter file
        """
        self.batch_size = batch_size
        self.n_batches = n_batches
        self.total_samples = batch_size * n_batches
        self.defect_size = defect_size
        self.seed = seed
        
        # Initialize defect model
        self.defect_model = DefectModels(device=device, seed=seed)
        
        # Load parameters
        if parameter_file is None:
            self.parameter_file = Path("data/Raw_Defect_Maps/parameter_samples.csv")
        else:
            self.parameter_file = Path(parameter_file)
        
        if not self.parameter_file.exists():
            raise FileNotFoundError(f"Parameter file not found: {self.parameter_file}")
        
        self.parameters_df = pd.read_csv(self.parameter_file)
        
        # Verify we have enough parameters
        if len(self.parameters_df) < self.total_samples:
            print(f"⚠️  Warning: Need {self.total_samples} parameters, but only {len(self.parameters_df)} available")
            print(f"   Using first {self.total_samples} samples")
            self.parameters_df = self.parameters_df.head(self.total_samples)
        
        # Define default parameter values for missing ones
        self.default_parameters = {
            'correlation_length': 12.0,
            'anisotropy': (1.0, 1.0, 0.3),
            'thermal_correlation': 25.0,
            'chemical_correlation': 6.0,
            'impurity_concentration': 0.015,
            'modulation_direction': 'z',
            'wavelength': 60.0,
            'strain_amplitude': 0.015,
            'defect_density': 0.0015,
            'pinning_strength': 0.6,
        }
        
        print("=" * 70)
        print("DATASET BUILDER INITIALIZED")
        print("=" * 70)
        print(f"Total samples: {self.total_samples:,}")
        print(f"Batch size: {self.batch_size:,}")
        print(f"Number of batches: {self.n_batches}")
        print(f"Defect map size: {defect_size}")
        print(f"Device: {self.defect_model.device}")
        print(f"Seed: {seed}")
        print(f"Parameters loaded: {len(self.parameters_df):,} samples")
        print(f"Parameter columns: {list(self.parameters_df.columns)}")
        print("=" * 70)
    
    def _get_parameter(self, params_dict: Dict, key: str, sample_idx: int) -> float:
        """Get parameter value with fallback to defaults"""
        if key in params_dict:
            return params_dict[key]
        elif key in self.default_parameters:
            return self.default_parameters[key]
        else:
            # Generate reasonable default based on key
            if 'temperature' in key:
                return 375.0
            elif 'thickness' in key:
                return 12.0
            elif 'roughness' in key:
                return 1.0
            elif 'strength' in key or 'amplitude' in key:
                return 0.5
            elif 'length' in key or 'correlation' in key:
                return 10.0
            elif 'density' in key or 'concentration' in key:
                return 0.01
            elif 'field' in key:
                return 1.0
            else:
                return 0.5
    
    def generate_batch(self, batch_idx: int, output_dir: str = "data/Raw_Defect_Maps") -> Dict:
        """
        Generate a single batch of nanowire defect maps
        
        Args:
            batch_idx: Batch index (0-based)
            output_dir: Directory to save batch
        
        Returns:
            Dictionary with batch statistics
        """
        start_idx = batch_idx * self.batch_size
        end_idx = min(start_idx + self.batch_size, len(self.parameters_df))
        actual_batch_size = end_idx - start_idx
        
        print(f"\nGenerating Batch {batch_idx + 1}/{self.n_batches}")
        print(f"Samples: {start_idx + 1} to {end_idx}")
        print(f"Actual batch size: {actual_batch_size}")
        
        # Get parameters for this batch
        batch_params = self.parameters_df.iloc[start_idx:end_idx]
        
        # Initialize arrays for defect maps
        defect_types = [
            'interface_roughness',
            'thickness_variation', 
            'chemical_disorder',
            'spin_orbit_modulation',
            'vortex_probability'
        ]
        
        # Prepare storage
        batch_stats = {
            'batch_index': batch_idx,
            'start_sample': start_idx,
            'end_sample': end_idx,
            'generation_date': datetime.now().isoformat(),
            'defect_statistics': []
        }
        
        # Create batch file
        output_path = Path(output_dir) / f"batch_{batch_idx + 1}.h5"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with h5py.File(output_path, 'w') as f:
            # Store parameters
            param_group = f.create_group('parameters')
            for col in batch_params.columns:
                param_group.create_dataset(col, data=batch_params[col].values)
            
            # Create datasets for defect maps
            defect_group = f.create_group('defect_maps')
            
            # Pre-allocate datasets
            for defect_type in defect_types:
                defect_group.create_dataset(
                    defect_type,
                    shape=(actual_batch_size, *self.defect_size),
                    dtype=np.float32,
                    compression='gzip',
                    compression_opts=3
                )
            
            # Generate defect maps for each sample
            for i in tqdm(range(actual_batch_size), desc=f"Batch {batch_idx + 1}"):
                sample_idx = start_idx + i
                
                # Get parameters for this sample
                sample_params = batch_params.iloc[i].to_dict()
                
                # Prepare defect model parameters with fallbacks
                model_params = {
                    'size': self.defect_size,
                    'rms_roughness': self._get_parameter(sample_params, 'rms_roughness', sample_idx),
                    'correlation_length': self._get_parameter(sample_params, 'correlation_length', sample_idx),
                    'anisotropy': self.default_parameters['anisotropy'],
                    'mean_thickness': self._get_parameter(sample_params, 'al_thickness', sample_idx),
                    'thickness_std': self._get_parameter(sample_params, 'thickness_std', sample_idx),
                    'temperature': self._get_parameter(sample_params, 'growth_temperature', sample_idx),
                    'thermal_correlation': self._get_parameter(sample_params, 'thermal_correlation', sample_idx),
                    'disorder_strength': self._get_parameter(sample_params, 'disorder_strength', sample_idx),
                    'chemical_correlation': self._get_parameter(sample_params, 'chemical_correlation', sample_idx),
                    'impurity_concentration': self._get_parameter(sample_params, 'impurity_concentration', sample_idx),
                    'strain_amplitude': self._get_parameter(sample_params, 'strain_amplitude', sample_idx),
                    'wavelength': self._get_parameter(sample_params, 'wavelength', sample_idx),
                    'modulation_direction': self.default_parameters['modulation_direction'],
                    'defect_density': self._get_parameter(sample_params, 'defect_density', sample_idx),
                    'pinning_strength': self._get_parameter(sample_params, 'pinning_strength', sample_idx),
                    'magnetic_field': self._get_parameter(sample_params, 'magnetic_field', sample_idx)
                }
                
                # Generate defects
                defects = self.defect_model.generate_nanowire_defects(model_params)
                
                # Store in HDF5
                for defect_type, defect_map in defects.items():
                    defect_group[defect_type][i] = defect_map.astype(np.float32)
                
                # Calculate and store statistics for this sample
                sample_stats = self.defect_model.validate_defect_statistics(defects)
                sample_stats['sample_id'] = int(sample_idx + 1)
                batch_stats['defect_statistics'].append(sample_stats)
                
                # Clear memory
                del defects
                if i % 100 == 0:  # Garbage collect every 100 samples
                    gc.collect()
            
            # Add metadata
            f.attrs['batch_index'] = batch_idx
            f.attrs['batch_size'] = actual_batch_size
            f.attrs['defect_size'] = self.defect_size
            f.attrs['generation_date'] = datetime.now().isoformat()
            f.attrs['seed'] = self.seed
            f.attrs['device'] = str(self.defect_model.device)
        
        print(f"  Batch saved to: {output_path}")
        print(f"  File size: {output_path.stat().st_size / 1e9:.2f} GB")
        
        # Calculate batch-level statistics
        self._calculate_batch_statistics(batch_stats, output_path)
        
        return batch_stats
    
    def _calculate_batch_statistics(self, batch_stats: Dict, batch_path: Path):
        """Calculate and add batch-level statistics"""
        # Calculate means across all samples in batch
        all_stats = []
        for sample_stat in batch_stats['defect_statistics']:
            sample_means = {}
            for defect_type, stats in sample_stat.items():
                if defect_type != 'sample_id':
                    sample_means[defect_type] = stats['mean']
            all_stats.append(sample_means)
        
        # Convert to DataFrame for easy statistics
        stats_df = pd.DataFrame(all_stats)
        
        batch_stats['batch_statistics'] = {
            'defect_means': stats_df.mean().to_dict(),
            'defect_stds': stats_df.std().to_dict(),
            'defect_mins': stats_df.min().to_dict(),
            'defect_maxs': stats_df.max().to_dict()
        }
        
        # Save statistics to JSON
        stats_path = batch_path.parent / f"batch_{batch_stats['batch_index'] + 1}_stats.json"
        with open(stats_path, 'w') as f:
            json.dump(batch_stats, f, indent=2, default=str)
        
        print(f"  Statistics saved to: {stats_path}")
    
    def combine_batches(self, output_dir: str = "data/Raw_Defect_Maps"):
        """
        Combine all batches into a single master dataset
        
        Args:
            output_dir: Directory containing batch files
        """
        print("\n" + "=" * 70)
        print("COMBINING BATCHES INTO MASTER DATASET")
        print("=" * 70)
        
        output_path = Path(output_dir)
        master_file = output_path / "nanowire_dataset.h5"
        
        # Check all batch files exist
        batch_files = []
        total_samples = 0
        for i in range(self.n_batches):
            batch_file = output_path / f"batch_{i + 1}.h5"
            if not batch_file.exists():
                print(f"⚠️  Batch file not found: {batch_file}")
                continue
            batch_files.append(batch_file)
            
            # Count samples in this batch
            with h5py.File(batch_file, 'r') as f:
                batch_samples = f.attrs.get('batch_size', self.batch_size)
                total_samples += batch_samples
        
        if not batch_files:
            raise FileNotFoundError("No batch files found to combine")
        
        print(f"Combining {len(batch_files)} batch files...")
        print(f"Total samples: {total_samples}")
        
        # Create master file
        with h5py.File(master_file, 'w') as master_f:
            # Copy parameters from first batch to get structure
            with h5py.File(batch_files[0], 'r') as first_batch:
                # Copy parameter structure
                first_batch.copy('parameters', master_f)
                
                # Initialize defect map datasets in master file
                defect_group = master_f.create_group('defect_maps')
                for defect_name in first_batch['defect_maps'].keys():
                    defect_shape = (total_samples, *first_batch['defect_maps'][defect_name].shape[1:])
                    defect_group.create_dataset(
                        defect_name,
                        shape=defect_shape,
                        dtype=np.float32,
                        compression='gzip',
                        compression_opts=3
                    )
            
            # Copy data from each batch
            sample_offset = 0
            for batch_idx, batch_file in enumerate(tqdm(batch_files, desc="Combining batches")):
                with h5py.File(batch_file, 'r') as batch_f:
                    batch_size = batch_f.attrs.get('batch_size', self.batch_size)
                    
                    # Copy parameters
                    for param_name in batch_f['parameters'].keys():
                        param_data = batch_f[f'parameters/{param_name}'][:]
                        master_f[f'parameters/{param_name}'][sample_offset:sample_offset + batch_size] = param_data
                    
                    # Copy defect maps
                    for defect_name in batch_f['defect_maps'].keys():
                        defect_data = batch_f[f'defect_maps/{defect_name}'][:]
                        master_f[f'defect_maps/{defect_name}'][sample_offset:sample_offset + batch_size] = defect_data
                    
                    sample_offset += batch_size
            
            # Add comprehensive metadata
            master_f.attrs['total_samples'] = total_samples
            master_f.attrs['defect_size'] = self.defect_size
            master_f.attrs['creation_date'] = datetime.now().isoformat()
            master_f.attrs['batch_size'] = self.batch_size
            master_f.attrs['n_batches'] = len(batch_files)
            master_f.attrs['seed'] = self.seed
            master_f.attrs['description'] = f"{total_samples:,} synthetic nanowire configurations with 5 defect types"
        
        print(f"\nMaster dataset created: {master_file}")
        print(f"File size: {master_file.stat().st_size / 1e9:.2f} GB")
        print(f"Total samples: {total_samples:,}")
        
        # Create dataset metadata
        self._create_dataset_metadata(master_file)
        
        return master_file
    
    def _create_dataset_metadata(self, dataset_path: Path):
        """Create comprehensive metadata file for the dataset"""
        metadata = {
            'dataset_info': {
                'name': 'Majorana Nanowire Synthetic Dataset',
                'version': '1.0',
                'creation_date': datetime.now().isoformat(),
                'defect_types': 5,
                'defect_map_size': self.defect_size,
                'file_format': 'HDF5',
                'compression': 'gzip level 3'
            },
            'defect_types': {
                'interface_roughness': 'Gaussian random field with exponential correlation',
                'thickness_variation': 'Temperature-correlated thickness fluctuations',
                'chemical_disorder': 'Anderson-type random potential',
                'spin_orbit_modulation': 'Strain-derived spin-orbit coupling variations',
                'vortex_probability': 'Vortex pinning probability at defects'
            }
        }
        
        metadata_path = dataset_path.parent / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Dataset metadata saved to: {metadata_path}")

def build_dataset_test():
    """Test function to build a small dataset"""
    print("=" * 70)
    print("TEST DATASET GENERATION")
    print("=" * 70)
    
    # Record start time
    start_time = datetime.now()
    
    try:
        # Initialize dataset builder with small test size
        builder = DatasetBuilder(
            batch_size=100,
            n_batches=2,
            defect_size=(20, 20, 10),
            device='auto',
            seed=42
        )
        
        # Generate batches
        print("\nGenerating test batches...")
        for batch_idx in range(builder.n_batches):
            print(f"\n--- Batch {batch_idx + 1}/{builder.n_batches} ---")
            batch_stats = builder.generate_batch(batch_idx)
            print(f"✅ Batch {batch_idx + 1} completed")
        
        # Combine batches
        print("\nCombining batches...")
        master_dataset = builder.combine_batches()
        
        # Validate
        print("\nValidating dataset...")
        # Simple validation - just check file exists
        if master_dataset.exists():
            size_mb = master_dataset.stat().st_size / 1e6
            print(f"✅ Test dataset created: {master_dataset}")
            print(f"   Size: {size_mb:.2f} MB")
        else:
            print(f"❌ Dataset file not created")
            return False
        
        total_time = datetime.now() - start_time
        
        print("\n" + "=" * 70)
        print("TEST DATASET GENERATION COMPLETE")
        print("=" * 70)
        print(f"Total time: {total_time}")
        print(f"Total samples: {builder.total_samples}")
        print(f"Dataset: {master_dataset}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during test: {e}")
        import traceback
        traceback.print_exc()
        return False

def build_dataset_full():
    """Build the full 50,000 sample dataset"""
    print("=" * 70)
    print("FULL DATASET GENERATION (50,000 samples)")
    print("=" * 70)
    
    # Record start time
    start_time = datetime.now()
    
    try:
        # Initialize dataset builder
        builder = DatasetBuilder(
            batch_size=10000,
            n_batches=5,
            defect_size=(50, 50, 25),  # Reduced for memory
            device='auto',
            seed=42
        )
        
        # Generate batches
        print("\nGenerating batches...")
        all_batch_stats = []
        for batch_idx in range(builder.n_batches):
            print(f"\n--- Batch {batch_idx + 1}/{builder.n_batches} ---")
            batch_stats = builder.generate_batch(batch_idx)
            all_batch_stats.append(batch_stats)
            
            # Save progress
            progress_file = Path("outputs/phase2_defect_maps/progress_logs") / f"batch_{batch_idx + 1}_complete.txt"
            progress_file.parent.mkdir(parents=True, exist_ok=True)
            with open(progress_file, 'w') as f:
                f.write(f"Batch {batch_idx + 1} completed at: {datetime.now().isoformat()}\n")
        
        # Combine batches
        print("\nCombining all batches...")
        master_dataset = builder.combine_batches()
        
        total_time = datetime.now() - start_time
        
        print("\n" + "=" * 70)
        print("DATASET GENERATION COMPLETE")
        print("=" * 70)
        print(f"Total time: {total_time}")
        print(f"Total samples: {builder.total_samples:,}")
        print(f"Master dataset: {master_dataset}")
        print(f"File size: {master_dataset.stat().st_size / 1e9:.2f} GB")
        
        # Create completion marker
        with open("outputs/PHASE2_COMPLETE.txt", "w") as f:
            f.write(f"Phase 2 completed: {datetime.now().isoformat()}\n")
            f.write(f"Total samples: {builder.total_samples}\n")
            f.write(f"Dataset: {master_dataset}\n")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during dataset generation: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate nanowire dataset')
    parser.add_argument('--test', action='store_true', help='Run test with small dataset')
    parser.add_argument('--full', action='store_true', help='Run full 50,000 sample dataset')
    
    args = parser.parse_args()
    
    if args.test:
        success = build_dataset_test()
    elif args.full:
        success = build_dataset_full()
    else:
        print("Please specify --test or --full")
        print("Example: python src/simulator/dataset_builder_fixed.py --test")
        success = False
    
    if success:
        print("\n✅ Dataset generation successful!")
    else:
        print("\n❌ Dataset generation failed.")
