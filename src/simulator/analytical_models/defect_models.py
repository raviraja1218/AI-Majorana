#!/usr/bin/env python3
"""
Defect Models for Majorana Nanowire Simulation
Implementation of 5 defect types using analytical models
"""

import numpy as np
import torch
from scipy import ndimage
from typing import Tuple, Dict, Optional
import warnings

class DefectModels:
    """Analytical models for 5 types of nanowire defects"""
    
    def __init__(self, device: str = 'auto', seed: Optional[int] = None):
        """
        Initialize defect models
        
        Args:
            device: 'cpu' or 'cuda' or 'auto'
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
        
        # Auto-detect device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"DefectModels initialized on device: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # ================== MODEL 1: INTERFACE ROUGHNESS ==================
    
    def interface_roughness(self, size: Tuple[int, int, int] = (100, 100, 100),
                          rms_roughness: float = 1.0,
                          correlation_length: float = 10.0,
                          anisotropy: Tuple[float, float, float] = (1.0, 1.0, 0.3)) -> np.ndarray:
        """
        Generate 3D Gaussian random field for interface roughness
        
        Args:
            size: (x, y, z) dimensions in nm
            rms_roughness: Root mean square roughness in nm
            correlation_length: Characteristic length scale in nm
            anisotropy: (x, y, z) anisotropy factors
        
        Returns:
            3D array of roughness heights
        """
        # Create grid
        x = np.linspace(-size[0]/2, size[0]/2, size[0])
        y = np.linspace(-size[1]/2, size[1]/2, size[1])
        z = np.linspace(-size[2]/2, size[2]/2, size[2])
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # Apply anisotropy
        X = X / anisotropy[0]
        Y = Y / anisotropy[1]
        Z = Z / anisotropy[2]
        
        # Generate Gaussian random field
        noise = np.random.randn(*size)
        
        # Create Gaussian kernel for correlation
        kernel_size = int(4 * correlation_length)
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        # Create Gaussian kernel
        kernel = np.exp(-0.5 * (np.arange(-kernel_size//2, kernel_size//2 + 1) / 
                               (correlation_length/2.355))**2)
        kernel = kernel / kernel.sum()
        
        # Convolve in 3D (this is simplified - in practice use FFT)
        roughness = ndimage.convolve1d(noise, kernel, axis=0)
        roughness = ndimage.convolve1d(roughness, kernel, axis=1)
        roughness = ndimage.convolve1d(roughness, kernel, axis=2)
        
        # Normalize to desired RMS roughness
        current_rms = np.std(roughness)
        if current_rms > 0:
            roughness = roughness * (rms_roughness / current_rms)
        
        # Add mean interface position
        roughness = roughness - np.mean(roughness)
        
        return roughness
    
    # ================== MODEL 2: THICKNESS VARIATION ==================
    
    def thickness_variation(self, size: Tuple[int, int, int] = (100, 100, 100),
                          mean_thickness: float = 10.0,
                          thickness_std: float = 1.5,
                          temperature: float = 350.0,
                          thermal_correlation: float = 20.0) -> np.ndarray:
        """
        Generate temperature-correlated thickness variations
        
        Args:
            size: (x, y, z) dimensions
            mean_thickness: Mean Al shell thickness in nm
            thickness_std: Standard deviation of thickness in nm
            temperature: Growth temperature in °C
            thermal_correlation: Thermal correlation length in nm
        
        Returns:
            3D array of thickness values
        """
        # Base thickness with Gaussian fluctuations
        base_thickness = mean_thickness + np.random.randn(*size) * thickness_std * 0.5
        
        # Add thermal correlation (simulated with low-pass filter)
        # Create temperature gradient (hot center, cooler edges)
        x = np.linspace(-1, 1, size[0])
        y = np.linspace(-1, 1, size[1])
        z = np.linspace(-1, 1, size[2])
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # Radial temperature profile
        R = np.sqrt(X**2 + Y**2 + Z**2)
        temperature_profile = np.exp(-R**2 / 0.5)  # Gaussian temperature profile
        
        # Scale by temperature
        temp_factor = temperature / 350.0  # Normalize to 350°C
        temperature_variation = temperature_profile * temp_factor * thickness_std * 0.3
        
        # Thermal expansion effect (thicker at higher temp)
        thermal_expansion = 23e-6  # Thermal expansion coefficient for Al (1/K)
        delta_T = temperature - 350.0
        expansion_factor = 1 + thermal_expansion * delta_T
        
        # Combine effects
        thickness = base_thickness + temperature_variation
        thickness = thickness * expansion_factor
        
        # Ensure positive thickness
        thickness = np.maximum(thickness, 0.1 * mean_thickness)
        
        return thickness
    
    # ================== MODEL 3: CHEMICAL DISORDER ==================
    
    def chemical_disorder(self, size: Tuple[int, int, int] = (100, 100, 100),
                        disorder_strength: float = 0.5,
                        correlation_length: float = 5.0,
                        impurity_concentration: float = 0.01) -> np.ndarray:
        """
        Generate Anderson-type random potential for chemical disorder
        
        Args:
            size: (x, y, z) dimensions
            disorder_strength: Normalized disorder strength (0-1)
            correlation_length: Spatial correlation of impurities
            impurity_concentration: Fraction of sites with impurities
        
        Returns:
            3D array of disorder potential
        """
        # Generate random impurity positions
        impurities = np.random.rand(*size) < impurity_concentration
        
        # Assign random potential values to impurities
        disorder = np.zeros(size)
        disorder[impurities] = np.random.randn(np.sum(impurities)) * disorder_strength
        
        # Apply correlation (Gaussian blur)
        sigma = correlation_length / 2.355  # Convert to sigma for Gaussian
        disorder = ndimage.gaussian_filter(disorder, sigma=sigma)
        
        # Normalize
        if np.std(disorder) > 0:
            disorder = disorder / np.std(disorder) * disorder_strength
        
        return disorder
    
    # ================== MODEL 4: SPIN-ORBIT MODULATION ==================
    
    def spin_orbit_modulation(self, size: Tuple[int, int, int] = (100, 100, 100),
                            strain_amplitude: float = 0.01,
                            wavelength: float = 50.0,
                            direction: str = 'z') -> np.ndarray:
        """
        Generate strain-derived spin-orbit coupling variations
        
        Args:
            size: (x, y, z) dimensions
            strain_amplitude: Max strain amplitude (dimensionless)
            wavelength: Characteristic wavelength in nm
            direction: 'x', 'y', or 'z' for modulation direction
        
        Returns:
            3D array of spin-orbit modulation factor
        """
        # Create coordinate grids
        x = np.arange(size[0])
        y = np.arange(size[1])
        z = np.arange(size[2])
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # Choose modulation direction
        if direction == 'x':
            coord = X
        elif direction == 'y':
            coord = Y
        else:  # 'z'
            coord = Z
        
        # Create sinusoidal modulation with random phase
        phase = np.random.uniform(0, 2*np.pi)
        modulation = strain_amplitude * np.sin(2*np.pi * coord / wavelength + phase)
        
        # Add random spatial variations
        random_mod = np.random.randn(*size) * strain_amplitude * 0.2
        modulation = modulation + random_mod
        
        # Apply Gaussian smoothing
        modulation = ndimage.gaussian_filter(modulation, sigma=2.0)
        
        return modulation
    
    # ================== MODEL 5: VORTEX FORMATION ==================
    
    def vortex_formation(self, size: Tuple[int, int, int] = (100, 100, 100),
                       defect_density: float = 0.001,
                       pinning_strength: float = 0.5,
                       magnetic_field: float = 1.0) -> np.ndarray:
        """
        Generate probability map for vortex pinning at defects
        
        Args:
            size: (x, y, z) dimensions
            defect_density: Density of pinning sites (defects/nm^3)
            pinning_strength: Strength of pinning potential (0-1)
            magnetic_field: Applied magnetic field in Tesla
        
        Returns:
            3D array of vortex formation probability (0-1)
        """
        # Generate random defect positions
        total_sites = size[0] * size[1] * size[2]
        n_defects = int(total_sites * defect_density)
        
        defect_map = np.zeros(size)
        
        if n_defects > 0:
            # Random defect positions
            defect_positions = np.random.choice(total_sites, n_defects, replace=False)
            defect_indices = np.unravel_index(defect_positions, size)
            
            # Assign random pinning strengths
            strengths = np.random.rand(n_defects) * pinning_strength
            defect_map[defect_indices] = strengths
            
            # Spread pinning influence with Gaussian
            defect_map = ndimage.gaussian_filter(defect_map, sigma=3.0)
        
        # Magnetic field dependence
        # Higher field increases vortex density
        field_factor = magnetic_field / 2.0  # Normalize to 2 Tesla
        vortex_probability = 1 - np.exp(-field_factor * defect_map)
        
        # Ensure range [0, 1]
        vortex_probability = np.clip(vortex_probability, 0, 1)
        
        return vortex_probability
    
    # ================== COMBINED DEFECT MODEL ==================
    
    def generate_nanowire_defects(self, params: Dict) -> Dict[str, np.ndarray]:
        """
        Generate all 5 defect types for a nanowire
        
        Args:
            params: Dictionary containing all parameters
        
        Returns:
            Dictionary with all defect maps
        """
        # Extract parameters with defaults
        size = params.get('size', (100, 100, 100))
        
        # Generate each defect type
        defects = {}
        
        # 1. Interface roughness
        defects['interface_roughness'] = self.interface_roughness(
            size=size,
            rms_roughness=params.get('rms_roughness', 1.0),
            correlation_length=params.get('correlation_length', 10.0),
            anisotropy=params.get('anisotropy', (1.0, 1.0, 0.3))
        )
        
        # 2. Thickness variation
        defects['thickness_variation'] = self.thickness_variation(
            size=size,
            mean_thickness=params.get('mean_thickness', 10.0),
            thickness_std=params.get('thickness_std', 1.5),
            temperature=params.get('temperature', 350.0),
            thermal_correlation=params.get('thermal_correlation', 20.0)
        )
        
        # 3. Chemical disorder
        defects['chemical_disorder'] = self.chemical_disorder(
            size=size,
            disorder_strength=params.get('disorder_strength', 0.5),
            correlation_length=params.get('chemical_correlation', 5.0),
            impurity_concentration=params.get('impurity_concentration', 0.01)
        )
        
        # 4. Spin-orbit modulation
        defects['spin_orbit_modulation'] = self.spin_orbit_modulation(
            size=size,
            strain_amplitude=params.get('strain_amplitude', 0.01),
            wavelength=params.get('wavelength', 50.0),
            direction=params.get('modulation_direction', 'z')
        )
        
        # 5. Vortex formation probability
        defects['vortex_probability'] = self.vortex_formation(
            size=size,
            defect_density=params.get('defect_density', 0.001),
            pinning_strength=params.get('pinning_strength', 0.5),
            magnetic_field=params.get('magnetic_field', 1.0)
        )
        
        return defects
    
    # ================== VALIDATION METHODS ==================
    
    def validate_defect_statistics(self, defects: Dict[str, np.ndarray]) -> Dict:
        """
        Calculate statistics for defect validation
        
        Args:
            defects: Dictionary of defect maps
        
        Returns:
            Dictionary of statistics
        """
        stats = {}
        
        for name, defect_map in defects.items():
            stats[name] = {
                'mean': float(np.mean(defect_map)),
                'std': float(np.std(defect_map)),
                'min': float(np.min(defect_map)),
                'max': float(np.max(defect_map)),
                'rms': float(np.sqrt(np.mean(defect_map**2))),
                'skewness': float(self._skewness(defect_map)),
                'kurtosis': float(self._kurtosis(defect_map))
            }
        
        return stats
    
    def _skewness(self, data: np.ndarray) -> float:
        """Calculate skewness of data"""
        data_flat = data.flatten()
        mean = np.mean(data_flat)
        std = np.std(data_flat)
        if std == 0:
            return 0.0
        return np.mean(((data_flat - mean) / std) ** 3)
    
    def _kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis of data"""
        data_flat = data.flatten()
        mean = np.mean(data_flat)
        std = np.std(data_flat)
        if std == 0:
            return 0.0
        return np.mean(((data_flat - mean) / std) ** 4) - 3

# ================== TEST FUNCTION ==================

def test_defect_models():
    """Test function to verify defect models work"""
    print("Testing Defect Models...")
    print("-" * 50)
    
    # Initialize model
    model = DefectModels(device='auto', seed=42)
    
    # Test parameters
    test_params = {
        'size': (50, 50, 50),  # Smaller for testing
        'rms_roughness': 1.2,
        'correlation_length': 12.0,
        'anisotropy': (1.0, 1.0, 0.4),
        'mean_thickness': 12.0,
        'thickness_std': 1.2,
        'temperature': 375.0,
        'thermal_correlation': 25.0,
        'disorder_strength': 0.6,
        'chemical_correlation': 6.0,
        'impurity_concentration': 0.015,
        'strain_amplitude': 0.015,
        'wavelength': 60.0,
        'modulation_direction': 'z',
        'defect_density': 0.0015,
        'pinning_strength': 0.6,
        'magnetic_field': 1.5
    }
    
    # Generate defects
    print("Generating defect maps...")
    defects = model.generate_nanowire_defects(test_params)
    
    # Calculate statistics
    print("\nDefect Statistics:")
    print("-" * 30)
    stats = model.validate_defect_statistics(defects)
    
    for defect_name, defect_stats in stats.items():
        print(f"\n{defect_name}:")
        for stat_name, value in defect_stats.items():
            print(f"  {stat_name}: {value:.4f}")
    
    # Memory usage
    total_memory = 0
    for defect_map in defects.values():
        total_memory += defect_map.nbytes
    
    print(f"\nTotal memory usage: {total_memory / 1e6:.2f} MB")
    print(f"Number of defect types: {len(defects)}")
    
    # GPU memory if using GPU
    if torch.cuda.is_available():
        print(f"GPU Memory allocated: {torch.cuda.memory_allocated() / 1e6:.2f} MB")
        print(f"GPU Memory cached: {torch.cuda.memory_reserved() / 1e6:.2f} MB")
    
    print("\n" + "=" * 50)
    print("Defect models test COMPLETE!")
    
    return defects, stats

if __name__ == "__main__":
    # Run test
    defects, stats = test_defect_models()
    
    # Save test results
    import json
    with open("outputs/phase2_defect_maps/test_defect_models.json", "w") as f:
        json.dump(stats, f, indent=2)
    
    print("\nTest results saved to: outputs/phase2_defect_maps/test_defect_models.json")
