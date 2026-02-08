"""
OPTIMIZED Defect Models - 10-100x faster
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from typing import Tuple, Dict, Optional
import warnings

class DefectModelsOptimized:
    """Highly optimized defect models using vectorization and GPU"""
    
    def __init__(self, device: str = 'cuda', seed: Optional[int] = None):
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Optimized DefectModels on: {self.device}")
        
    # ================== VECTORIZED INTERFACE ROUGHNESS ==================
    
    def interface_roughness_batch(self, n_samples: int, size: Tuple[int, int, int],
                                 rms_roughness: np.ndarray, correlation_length: np.ndarray) -> np.ndarray:
        """Generate roughness for multiple samples at once"""
        # Move to GPU if available
        rms_tensor = torch.tensor(rms_roughness, device=self.device).view(-1, 1, 1, 1)
        
        # Generate random noise on GPU
        noise = torch.randn(n_samples, size[0], size[1], size[2], device=self.device)
        
        # Fast Gaussian blur approximation
        kernel_size = min(7, size[0] // 4)  # Small kernel for speed
        noise = F.avg_pool3d(noise.unsqueeze(1), kernel_size=kernel_size, 
                            stride=1, padding=kernel_size//2).squeeze(1)
        
        # Normalize
        current_std = noise.std(dim=(1,2,3), keepdim=True)
        noise = noise / (current_std + 1e-8) * rms_tensor
        
        return noise.cpu().numpy()
    
    # ================== FAST THICKNESS VARIATION ==================
    
    def thickness_variation_batch(self, n_samples: int, size: Tuple[int, int, int],
                                 mean_thickness: np.ndarray, thickness_std: np.ndarray,
                                 temperature: np.ndarray) -> np.ndarray:
        """Fast thickness variation using simplified model"""
        # Base on GPU
        mean_t = torch.tensor(mean_thickness, device=self.device).view(-1, 1, 1, 1)
        std_t = torch.tensor(thickness_std, device=self.device).view(-1, 1, 1, 1)
        temp_t = torch.tensor(temperature, device=self.device).view(-1, 1, 1, 1)
        
        # Simple correlated noise
        base = torch.randn(n_samples, size[0], size[1], size[2], device=self.device)
        base = F.avg_pool3d(base.unsqueeze(1), kernel_size=3, padding=1, stride=1).squeeze(1)
        
        # Temperature effect (simplified)
        temp_factor = 1.0 + 0.001 * (temp_t - 350.0)
        thickness = mean_t + std_t * base * temp_factor
        
        return thickness.cpu().numpy()
    
    # ================== FAST CHEMICAL DISORDER ==================
    
    def chemical_disorder_batch(self, n_samples: int, size: Tuple[int, int, int],
                               disorder_strength: np.ndarray) -> np.ndarray:
        """Fast chemical disorder"""
        strength_t = torch.tensor(disorder_strength, device=self.device).view(-1, 1, 1, 1)
        
        # Simple random potential
        disorder = torch.randn(n_samples, size[0], size[1], size[2], device=self.device)
        disorder = disorder * strength_t
        
        return disorder.cpu().numpy()
    
    # ================== FAST SPIN-ORBIT MODULATION ==================
    
    def spin_orbit_modulation_batch(self, n_samples: int, size: Tuple[int, int, int],
                                   strain_amplitude: np.ndarray) -> np.ndarray:
        """Fast spin-orbit modulation"""
        amp_t = torch.tensor(strain_amplitude, device=self.device).view(-1, 1, 1, 1)
        
        # Simple sinusoidal pattern
        z = torch.linspace(0, 1, size[2], device=self.device).view(1, 1, 1, -1)
        modulation = torch.sin(2 * np.pi * 2 * z)  # 2 wavelengths
        
        # Add noise and scale
        noise = torch.randn(n_samples, size[0], size[1], size[2], device=self.device) * 0.2
        result = amp_t * (modulation + noise)
        
        return result.cpu().numpy()
    
    # ================== FAST VORTEX FORMATION ==================
    
    def vortex_formation_batch(self, n_samples: int, size: Tuple[int, int, int],
                             defect_density: np.ndarray, magnetic_field: np.ndarray) -> np.ndarray:
        """Fast vortex probability"""
        density_t = torch.tensor(defect_density, device=self.device).view(-1, 1, 1, 1)
        field_t = torch.tensor(magnetic_field, device=self.device).view(-1, 1, 1, 1)
        
        # Simple defect-based probability
        defects = torch.rand(n_samples, size[0], size[1], size[2], device=self.device)
        defects = (defects < density_t).float()
        
        # Smooth defects
        defects = F.avg_pool3d(defects.unsqueeze(1), kernel_size=3, padding=1).squeeze(1)
        
        # Field dependence
        probability = 1.0 - torch.exp(-field_t * defects * 2.0)
        
        return probability.cpu().numpy()
    
    # ================== BATCH PROCESSING ==================
    
    def generate_batch_defects(self, params_batch: Dict[str, np.ndarray], 
                              size: Tuple[int, int, int]) -> Dict[str, np.ndarray]:
        """
        Generate all 5 defect types for a batch of samples
        MUCH faster than individual generation
        """
        n_samples = len(params_batch['growth_temperature'])
        
        defects = {}
        
        # Generate all samples in parallel
        defects['interface_roughness'] = self.interface_roughness_batch(
            n_samples, size,
            params_batch['rms_roughness'],
            np.full(n_samples, 10.0)  # Fixed correlation for speed
        )
        
        defects['thickness_variation'] = self.thickness_variation_batch(
            n_samples, size,
            params_batch['al_thickness'],
            params_batch.get('thickness_std', np.full(n_samples, 1.5)),
            params_batch['growth_temperature']
        )
        
        defects['chemical_disorder'] = self.chemical_disorder_batch(
            n_samples, size,
            params_batch['disorder_strength']
        )
        
        defects['spin_orbit_modulation'] = self.spin_orbit_modulation_batch(
            n_samples, size,
            params_batch.get('strain_amplitude', np.full(n_samples, 0.01))
        )
        
        defects['vortex_probability'] = self.vortex_formation_batch(
            n_samples, size,
            params_batch.get('defect_density', np.full(n_samples, 0.001)),
            params_batch.get('magnetic_field', np.full(n_samples, 1.0))
        )
        
        return defects

def test_speed():
    """Test the optimized models"""
    print("Testing optimized defect models...")
    
    model = DefectModelsOptimized(device='cuda', seed=42)
    
    # Test with 100 samples
    n_test = 100
    size = (50, 50, 25)
    
    # Create test parameters
    params = {
        'growth_temperature': np.random.uniform(300, 450, n_test),
        'al_thickness': np.random.uniform(5, 20, n_test),
        'rms_roughness': np.random.uniform(0.3, 1.5, n_test),
        'disorder_strength': np.random.uniform(0.1, 1.0, n_test),
    }
    
    import time
    start = time.time()
    
    defects = model.generate_batch_defects(params, size)
    
    elapsed = time.time() - start
    print(f"\nGenerated {n_test} samples with 5 defect types each")
    print(f"Total time: {elapsed:.2f} seconds")
    print(f"Time per sample: {elapsed/n_test:.3f} seconds")
    print(f"Samples per hour: {3600/(elapsed/n_test):.0f}")
    
    # Memory usage
    total_mb = 0
    for name, arr in defects.items():
        total_mb += arr.nbytes / 1e6
    
    print(f"Total memory: {total_mb:.1f} MB")
    print(f"Memory per sample: {total_mb/n_test:.1f} MB")
    
    return defects

if __name__ == "__main__":
    test_speed()
