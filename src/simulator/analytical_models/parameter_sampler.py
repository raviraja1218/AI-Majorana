#!/usr/bin/env python3
"""
Parameter Space Sampler for Nanowire Defect Generation
Uses Latin Hypercube Sampling for 50,000 configurations
"""

import numpy as np
import pandas as pd
from scipy.stats import qmc
import json
from datetime import datetime
from pathlib import Path

class ParameterSampler:
    """Latin Hypercube Sampling for nanowire parameters"""
    
    def __init__(self, n_samples: int = 50000, seed: int = 42):
        """
        Initialize sampler
        
        Args:
            n_samples: Number of samples to generate
            seed: Random seed for reproducibility
        """
        self.n_samples = n_samples
        self.seed = seed
        np.random.seed(seed)
        
        # Define parameter ranges (based on literature)
        self.parameter_ranges = {
            # Growth parameters
            'growth_temperature': (300.0, 450.0),  # °C
            'al_thickness': (5.0, 20.0),  # nm
            'etching_depth': (1.0, 5.0),  # nm
            
            # Defect parameters
            'rms_roughness': (0.3, 1.5),  # nm
            'correlation_length': (5.0, 20.0),  # nm
            'thickness_std': (0.5, 3.0),  # nm
            'thermal_correlation': (10.0, 40.0),  # nm
            'disorder_strength': (0.1, 1.0),  # normalized
            'chemical_correlation': (2.0, 10.0),  # nm
            'impurity_concentration': (0.001, 0.05),  # fraction
            'strain_amplitude': (0.005, 0.03),  # normalized
            'wavelength': (30.0, 100.0),  # nm
            'defect_density': (0.0005, 0.005),  # defects/nm^3
            'pinning_strength': (0.2, 0.8),  # normalized
            'magnetic_field': (0.0, 2.0),  # Tesla
        }
        
        self.parameter_names = list(self.parameter_ranges.keys())
        self.n_parameters = len(self.parameter_names)
        
        print(f"ParameterSampler initialized:")
        print(f"  Samples: {n_samples:,}")
        print(f"  Parameters: {self.n_parameters}")
        print(f"  Seed: {seed}")
    
    def generate_latin_hypercube(self) -> np.ndarray:
        """
        Generate Latin Hypercube samples
        
        Returns:
            Array of shape (n_samples, n_parameters)
        """
        print("Generating Latin Hypercube samples...")
        
        # Create Latin Hypercube sampler
        sampler = qmc.LatinHypercube(d=self.n_parameters, seed=self.seed)
        samples = sampler.random(n=self.n_samples)
        
        print(f"  Raw samples shape: {samples.shape}")
        
        # Scale samples to parameter ranges manually (to avoid qmc.scale issue)
        scaled_samples = np.zeros_like(samples)
        for i, param_name in enumerate(self.parameter_names):
            low, high = self.parameter_ranges[param_name]
            # Manual scaling: [0, 1] -> [low, high]
            scaled_samples[:, i] = low + (high - low) * samples[:, i]
        
        print(f"  Generated {len(scaled_samples):,} samples")
        print(f"  Scaled samples shape: {scaled_samples.shape}")
        return scaled_samples
    
    def add_correlations(self, samples: np.ndarray) -> np.ndarray:
        """
        Add realistic correlations between parameters
        
        Args:
            samples: Uncorrelated samples
        
        Returns:
            Samples with added correlations
        """
        print("Adding parameter correlations...")
        
        # Create correlation matrix (based on physical relationships)
        n_params = samples.shape[1]
        target_corr = np.eye(n_params)
        
        # Map parameter names to indices
        param_to_idx = {name: idx for idx, name in enumerate(self.parameter_names)}
        
        # Positive correlations
        correlations = {
            # Higher temp -> more defects
            ('growth_temperature', 'rms_roughness'): 0.6,
            ('growth_temperature', 'thickness_std'): 0.5,
            ('growth_temperature', 'disorder_strength'): 0.4,
            
            # Thicker Al -> better uniformity
            ('al_thickness', 'rms_roughness'): -0.3,
            ('al_thickness', 'thickness_std'): -0.4,
            
            # More etching -> more roughness
            ('etching_depth', 'rms_roughness'): 0.4,
            
            # Disorder strength correlates with chemical parameters
            ('disorder_strength', 'impurity_concentration'): 0.7,
            ('disorder_strength', 'defect_density'): 0.6,
            
            # Strain correlates with thickness variations
            ('strain_amplitude', 'thickness_std'): 0.5,
        }
        
        for (param1, param2), corr_value in correlations.items():
            if param1 in param_to_idx and param2 in param_to_idx:
                idx1 = param_to_idx[param1]
                idx2 = param_to_idx[param2]
                target_corr[idx1, idx2] = corr_value
                target_corr[idx2, idx1] = corr_value
        
        # Ensure positive definite
        target_corr = self._make_positive_definite(target_corr)
        
        # Apply correlation transformation
        try:
            L = np.linalg.cholesky(target_corr)
            correlated_samples = samples @ L.T
        except np.linalg.LinAlgError:
            print("  Warning: Cholesky decomposition failed, using uncorrelated samples")
            correlated_samples = samples
        
        # Re-scale to original ranges while preserving correlations
        for i in range(n_params):
            param_name = self.parameter_names[i]
            low, high = self.parameter_ranges[param_name]
            
            # Current bounds
            current_min = correlated_samples[:, i].min()
            current_max = correlated_samples[:, i].max()
            
            # Linear rescale
            if current_max > current_min:  # Avoid division by zero
                correlated_samples[:, i] = low + (correlated_samples[:, i] - current_min) * \
                                          (high - low) / (current_max - current_min)
        
        print(f"  Applied {len(correlations)} correlations")
        return correlated_samples
    
    def _make_positive_definite(self, matrix: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
        """Ensure matrix is positive definite"""
        # Add small value to diagonal
        matrix = matrix + epsilon * np.eye(matrix.shape[0])
        
        # Check if positive definite
        try:
            np.linalg.cholesky(matrix)
            return matrix
        except np.linalg.LinAlgError:
            # Use nearest positive definite matrix
            from scipy.linalg import eigh
            vals, vecs = eigh(matrix)
            vals = np.maximum(vals, epsilon)
            return vecs @ np.diag(vals) @ vecs.T
    
    def save_samples(self, samples: np.ndarray, output_dir: str = "data/Raw_Defect_Maps"):
        """
        Save samples to CSV and JSON
        
        Args:
            samples: Generated samples
            output_dir: Directory to save files
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create DataFrame
        df = pd.DataFrame(samples, columns=self.parameter_names)
        
        # Add sample IDs
        df.insert(0, 'sample_id', range(1, len(df) + 1))
        
        # Save to CSV
        csv_path = output_path / "parameter_samples.csv"
        df.to_csv(csv_path, index=False)
        print(f"  Samples saved to CSV: {csv_path}")
        print(f"  CSV file size: {csv_path.stat().st_size / 1e6:.2f} MB")
        
        # Save to JSON (first 100 samples for inspection)
        json_path = output_path / "parameter_samples.json"
        sample_dict = {
            'metadata': {
                'generation_date': datetime.now().isoformat(),
                'n_samples': self.n_samples,
                'n_parameters': self.n_parameters,
                'seed': self.seed,
                'method': 'Latin Hypercube Sampling with correlations'
            },
            'parameter_ranges': self.parameter_ranges,
            'samples': df.head(100).to_dict('records')
        }
        
        with open(json_path, 'w') as f:
            json.dump(sample_dict, f, indent=2)
        print(f"  Metadata saved to JSON: {json_path}")
        
        # Save statistics
        stats_path = output_path / "parameter_statistics.csv"
        stats_df = pd.DataFrame({
            'parameter': self.parameter_names,
            'mean': df[self.parameter_names].mean(),
            'std': df[self.parameter_names].std(),
            'min': df[self.parameter_names].min(),
            'max': df[self.parameter_names].max(),
            'q25': df[self.parameter_names].quantile(0.25),
            'q50': df[self.parameter_names].quantile(0.50),
            'q75': df[self.parameter_names].quantile(0.75)
        })
        stats_df.to_csv(stats_path, index=False)
        print(f"  Statistics saved to: {stats_path}")
        
        return df
    
    def analyze_samples(self, samples: np.ndarray):
        """
        Analyze sample distribution and correlations
        
        Args:
            samples: Generated samples
        """
        print("\nSample Analysis:")
        print("-" * 40)
        
        df = pd.DataFrame(samples, columns=self.parameter_names)
        
        # Basic statistics
        print("\nParameter Statistics (first 5 parameters):")
        stats = df[self.parameter_names[:5]].describe()
        print(stats.round(3))
        
        # Correlation matrix
        print("\nTop Correlations (|r| > 0.3):")
        corr_matrix = df.corr()
        
        # Find high correlations
        high_corrs = []
        for i in range(len(self.parameter_names)):
            for j in range(i+1, len(self.parameter_names)):
                corr = corr_matrix.iloc[i, j]
                if abs(corr) > 0.3:
                    high_corrs.append((self.parameter_names[i], 
                                      self.parameter_names[j], 
                                      round(corr, 3)))
        
        # Sort by absolute correlation
        high_corrs.sort(key=lambda x: abs(x[2]), reverse=True)
        
        for param1, param2, corr in high_corrs[:10]:  # Show top 10
            print(f"  {param1} - {param2}: {corr:.3f}")
        
        print(f"\nTotal correlations > |0.3|: {len(high_corrs)}")
        
        return df, corr_matrix

def generate_parameter_space():
    """Main function to generate parameter space"""
    print("=" * 70)
    print("PARAMETER SPACE GENERATION")
    print("=" * 70)
    
    # Initialize sampler
    sampler = ParameterSampler(n_samples=50000, seed=42)
    
    # Generate samples
    print("\n1. Generating Latin Hypercube samples...")
    samples = sampler.generate_latin_hypercube()
    
    print("\n2. Adding correlations...")
    correlated_samples = sampler.add_correlations(samples)
    
    print("\n3. Analyzing samples...")
    df, corr_matrix = sampler.analyze_samples(correlated_samples)
    
    print("\n4. Saving results...")
    df = sampler.save_samples(correlated_samples)
    
    print("\n" + "=" * 70)
    print("PARAMETER GENERATION COMPLETE")
    print(f"Generated {len(df):,} samples with {sampler.n_parameters} parameters")
    print("=" * 70)
    
    return df

if __name__ == "__main__":
    # Generate parameter space
    print("Starting parameter space generation...")
    df = generate_parameter_space()
    
    # Create visualization of parameter distributions
    print("\nCreating visualizations...")
    import matplotlib.pyplot as plt
    
    # Plot histograms of first 6 parameters
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    param_names = df.columns[1:7]  # Skip sample_id
    
    for i, param_name in enumerate(param_names):
        ax = axes[i]
        ax.hist(df[param_name].values, bins=50, alpha=0.7, edgecolor='black')
        ax.set_xlabel(param_name.replace('_', ' '))
        ax.set_ylabel('Frequency')
        ax.set_title(f'Distribution of {param_name.replace("_", " ")}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Ensure output directory exists
    output_dir = Path("outputs/phase2_defect_maps")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(output_dir / "parameter_distributions.png", 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\nParameter distribution plot saved to:")
    print(f"  outputs/phase2_defect_maps/parameter_distributions.png")
    
    # Test file existence
    csv_file = Path("data/Raw_Defect_Maps/parameter_samples.csv")
    if csv_file.exists():
        print(f"\n✅ Parameter file created successfully:")
        print(f"   Location: {csv_file}")
        print(f"   Size: {csv_file.stat().st_size / 1e6:.2f} MB")
        print(f"   Samples: {len(df):,}")
        print(f"   Parameters: {len(df.columns) - 1}")  # minus sample_id
    else:
        print(f"\n❌ ERROR: Parameter file not created!")
