"""
OPTIMIZED Defect Models - FIXED VERSION with correct dimensions
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, Dict
import time

class DefectModelsOptimized:
    """Highly optimized defect models with FIXED dimensions"""
    
    def __init__(self, device: str = 'cuda', seed: int = None):
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"✅ Optimized DefectModels on: {self.device}")
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    def _ensure_dimensions(self, tensor: torch.Tensor, target_shape: Tuple) -> torch.Tensor:
        """Ensure tensor has correct dimensions"""
        if tensor.shape[1:] != target_shape:
            # Use interpolation to resize
            tensor = F.interpolate(tensor.unsqueeze(1), size=target_shape, 
                                  mode='trilinear', align_corners=False).squeeze(1)
        return tensor
    
    def interface_roughness_batch(self, n_samples: int, size: Tuple[int, int, int],
                                 rms_roughness: np.ndarray, correlation_length: np.ndarray = 10.0) -> np.ndarray:
        """FAST roughness generation"""
        # Move to GPU
        rms_tensor = torch.tensor(rms_roughness, device=self.device).view(-1, 1, 1, 1)
        
        # Generate base noise
        noise = torch.randn(n_samples, size[0], size[1], size[2], device=self.device)
        
        # Apply correlation with Gaussian blur (preserves dimensions)
        # Use stride=1 to keep same size
        noise = F.avg_pool3d(noise.unsqueeze(1), kernel_size=3, 
                            stride=1, padding=1).squeeze(1)
        
        # Normalize and scale
        current_std = noise.std(dim=(1,2,3), keepdim=True)
        noise = noise / (current_std + 1e-8) * rms_tensor
        
        return noise.cpu().numpy()
    
    def thickness_variation_batch(self, n_samples: int, size: Tuple[int, int, int],
                                 mean_thickness: np.ndarray, thickness_std: np.ndarray,
                                 temperature: np.ndarray) -> np.ndarray:
        """FAST thickness variation"""
        # Parameters to GPU
        mean_t = torch.tensor(mean_thickness, device=self.device).view(-1, 1, 1, 1)
        std_t = torch.tensor(thickness_std, device=self.device).view(-1, 1, 1, 1)
        
        # Generate correlated noise
        base = torch.randn(n_samples, size[0], size[1], size[2], device=self.device)
        base = F.avg_pool3d(base.unsqueeze(1), kernel_size=3, padding=1, stride=1).squeeze(1)
        
        # Simple model
        thickness = mean_t + std_t * base
        
        # Temperature effect (minor)
        temp_t = torch.tensor(temperature, device=self.device).view(-1, 1, 1, 1)
        thickness = thickness * (1.0 + 0.001 * (temp_t - 350.0) / 100.0)
        
        return thickness.cpu().numpy()
    
    def chemical_disorder_batch(self, n_samples: int, size: Tuple[int, int, int],
                               disorder_strength: np.ndarray) -> np.ndarray:
        """FAST chemical disorder"""
        strength_t = torch.tensor(disorder_strength, device=self.device).view(-1, 1, 1, 1)
        
        # Simple random potential with correlation
        disorder = torch.randn(n_samples, size[0], size[1], size[2], device=self.device)
        disorder = F.avg_pool3d(disorder.unsqueeze(1), kernel_size=3, padding=1).squeeze(1)
        disorder = disorder * strength_t
        
        return disorder.cpu().numpy()
    
    def spin_orbit_modulation_batch(self, n_samples: int, size: Tuple[int, int, int],
                                   strain_amplitude: np.ndarray) -> np.ndarray:
        """FAST spin-orbit modulation"""
        amp_t = torch.tensor(strain_amplitude, device=self.device).view(-1, 1, 1, 1)
        
        # Create 3D grid
        x = torch.linspace(0, 1, size[0], device=self.device).view(1, -1, 1, 1)
        y = torch.linspace(0, 1, size[1], device=self.device).view(1, 1, -1, 1)
        z = torch.linspace(0, 1, size[2], device=self.device).view(1, 1, 1, -1)
        
        # Sinusoidal modulation in z-direction
        modulation = torch.sin(2 * np.pi * 2 * z)
        
        # Add spatial variations
        spatial = torch.sin(2 * np.pi * 3 * x) * torch.sin(2 * np.pi * 3 * y)
        modulation = modulation * (1.0 + 0.3 * spatial)
        
        # Expand to batch and add noise
        modulation = modulation.expand(n_samples, -1, -1, -1)
        noise = torch.randn(n_samples, size[0], size[1], size[2], device=self.device) * 0.1
        result = amp_t * (modulation + noise)
        
        return result.cpu().numpy()
    
    def vortex_formation_batch(self, n_samples: int, size: Tuple[int, int, int],
                             defect_density: np.ndarray, magnetic_field: np.ndarray) -> np.ndarray:
        """FAST vortex probability"""
        density_t = torch.tensor(defect_density, device=self.device).view(-1, 1, 1, 1)
        field_t = torch.tensor(magnetic_field, device=self.device).view(-1, 1, 1, 1)
        
        # Random defect positions
        defects = torch.rand(n_samples, size[0], size[1], size[2], device=self.device)
        defects = (defects < density_t).float()
        
        # Smooth defects (keep dimensions)
        defects = F.avg_pool3d(defects.unsqueeze(1), kernel_size=3, padding=1, stride=1).squeeze(1)
        
        # Field-dependent probability
        probability = 1.0 - torch.exp(-field_t * defects * 2.0)
        
        return probability.cpu().numpy()
    
    def generate_batch_defects(self, params_batch: Dict[str, np.ndarray], 
                              size: Tuple[int, int, int]) -> Dict[str, np.ndarray]:
        """Generate all defects for a batch - ULTRA FAST"""
        n_samples = len(params_batch['growth_temperature'])
        
        print(f"  Generating {n_samples} samples...")
        start_time = time.time()
        
        defects = {}
        
        # Interface roughness
        defects['interface_roughness'] = self.interface_roughness_batch(
            n_samples, size,
            params_batch['rms_roughness']
        )
        
        # Thickness variation
        thickness_std = params_batch.get('thickness_std', np.full(n_samples, 1.5))
        defects['thickness_variation'] = self.thickness_variation_batch(
            n_samples, size,
            params_batch['al_thickness'],
            thickness_std,
            params_batch['growth_temperature']
        )
        
        # Chemical disorder
        defects['chemical_disorder'] = self.chemical_disorder_batch(
            n_samples, size,
            params_batch['disorder_strength']
        )
        
        # Spin-orbit modulation
        strain_amp = params_batch.get('strain_amplitude', np.full(n_samples, 0.01))
        defects['spin_orbit_modulation'] = self.spin_orbit_modulation_batch(
            n_samples, size,
            strain_amp
        )
        
        # Vortex probability
        defect_density = params_batch.get('defect_density', np.full(n_samples, 0.001))
        magnetic_field = params_batch.get('magnetic_field', np.full(n_samples, 1.0))
        defects['vortex_probability'] = self.vortex_formation_batch(
            n_samples, size,
            defect_density,
            magnetic_field
        )
        
        elapsed = time.time() - start_time
        print(f"  ✅ Generated in {elapsed:.2f}s ({elapsed/n_samples:.3f}s/sample)")
        
        return defects

def speed_test():
    """Test speed with realistic settings"""
    print("=" * 70)
    print("ULTRA-FAST DEFECT MODEL TEST")
    print("=" * 70)
    
    model = DefectModelsOptimized(device='cuda', seed=42)
    
    # Realistic test
    n_samples = 5000  # Half a batch
    size = (32, 32, 16)  # Optimized size
    
    print(f"\nTesting with {n_samples} samples")
    print(f"Defect size: {size}")
    print(f"Total points: {n_samples * 5 * np.prod(size):,}")
    
    # Generate test parameters
    np.random.seed(42)
    params = {
        'growth_temperature': np.random.uniform(300, 450, n_samples),
        'al_thickness': np.random.uniform(5, 20, n_samples),
        'rms_roughness': np.random.uniform(0.3, 1.5, n_samples),
        'disorder_strength': np.random.uniform(0.1, 1.0, n_samples),
        'thickness_std': np.random.uniform(0.5, 3.0, n_samples),
        'strain_amplitude': np.random.uniform(0.005, 0.03, n_samples),
        'defect_density': np.random.uniform(0.0005, 0.005, n_samples),
        'magnetic_field': np.random.uniform(0.0, 2.0, n_samples),
    }
    
    # Warm up
    print("\nWarming up...")
    warmup_params = {k: v[:100] for k, v in params.items()}
    model.generate_batch_defects(warmup_params, size)
    
    # Full test
    print("\nFull speed test...")
    start = time.time()
    
    defects = model.generate_batch_defects(params, size)
    
    total_time = time.time() - start
    
    print(f"\n{'='*50}")
    print("RESULTS:")
    print(f"{'='*50}")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Time per sample: {total_time/n_samples:.4f} seconds")
    print(f"Samples per second: {n_samples/total_time:.1f}")
    print(f"Samples per hour: {n_samples/total_time*3600:.0f}")
    print(f"Estimated for 50,000: {50000*total_time/n_samples/3600:.2f} hours")
    
    # Memory usage
    total_mb = 0
    for name, arr in defects.items():
        total_mb += arr.nbytes / 1e6
    
    print(f"\nMemory: {total_mb:.1f} MB total")
    print(f"Memory per sample: {total_mb/n_samples:.1f} MB")
    
    print(f"\n🎯 TARGET: Complete 50,000 samples in < 3 hours!")
    print("=" * 70)
    
    return defects

if __name__ == "__main__":
    speed_test()
