"""
CORRECTED Optimized Defect Models - FINAL WORKING VERSION
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, Dict
import time

class DefectModelsCorrected:
    """Corrected models that preserve dimensions"""
    
    def __init__(self, device: str = 'cuda', seed: int = None):
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"✅ Corrected DefectModels on: {self.device}")
    
    def _ensure_correct_size(self, tensor: torch.Tensor, target_size: Tuple[int, int, int]) -> torch.Tensor:
        """Ensure tensor has correct dimensions"""
        if tensor.shape[1:] != target_size:
            # Resize using interpolation
            tensor = F.interpolate(tensor.unsqueeze(1), size=target_size, 
                                  mode='trilinear', align_corners=False).squeeze(1)
        return tensor
    
    def interface_roughness_batch(self, n_samples: int, size: Tuple[int, int, int],
                                 rms_roughness: np.ndarray) -> np.ndarray:
        """Roughness with correct dimensions"""
        rms_tensor = torch.tensor(rms_roughness, device=self.device).view(-1, 1, 1, 1)
        
        # Generate noise
        noise = torch.randn(n_samples, size[0], size[1], size[2], device=self.device)
        
        # Apply correlation
        noise = F.avg_pool3d(noise.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
        
        # Normalize
        current_std = noise.std(dim=(1,2,3), keepdim=True)
        noise = noise / (current_std + 1e-8) * rms_tensor
        
        # Ensure correct size
        noise = self._ensure_correct_size(noise, size)
        
        return noise.cpu().numpy()
    
    def thickness_variation_batch(self, n_samples: int, size: Tuple[int, int, int],
                                 mean_thickness: np.ndarray, thickness_std: np.ndarray,
                                 temperature: np.ndarray) -> np.ndarray:
        """Thickness with correct dimensions"""
        mean_t = torch.tensor(mean_thickness, device=self.device).view(-1, 1, 1, 1)
        std_t = torch.tensor(thickness_std, device=self.device).view(-1, 1, 1, 1)
        
        # Correlated noise
        base = torch.randn(n_samples, size[0], size[1], size[2], device=self.device)
        base = F.avg_pool3d(base.unsqueeze(1), kernel_size=3, padding=1, stride=1).squeeze(1)
        
        thickness = mean_t + std_t * base
        
        # Ensure correct size
        thickness = self._ensure_correct_size(thickness, size)
        
        return thickness.cpu().numpy()
    
    def chemical_disorder_batch(self, n_samples: int, size: Tuple[int, int, int],
                               disorder_strength: np.ndarray) -> np.ndarray:
        """Chemical disorder with correct dimensions"""
        strength_t = torch.tensor(disorder_strength, device=self.device).view(-1, 1, 1, 1)
        
        disorder = torch.randn(n_samples, size[0], size[1], size[2], device=self.device)
        disorder = F.avg_pool3d(disorder.unsqueeze(1), kernel_size=3, padding=1).squeeze(1)
        disorder = disorder * strength_t
        
        # Ensure correct size
        disorder = self._ensure_correct_size(disorder, size)
        
        return disorder.cpu().numpy()
    
    def spin_orbit_modulation_batch(self, n_samples: int, size: Tuple[int, int, int],
                                   strain_amplitude: np.ndarray) -> np.ndarray:
        """Spin-orbit with correct dimensions"""
        amp_t = torch.tensor(strain_amplitude, device=self.device).view(-1, 1, 1, 1)
        
        # Create modulation pattern
        z = torch.linspace(0, 1, size[2], device=self.device).view(1, 1, 1, -1)
        modulation = torch.sin(2 * np.pi * 2 * z)
        modulation = modulation.expand(n_samples, size[0], size[1], -1)
        
        # Add noise
        noise = torch.randn(n_samples, size[0], size[1], size[2], device=self.device) * 0.1
        result = amp_t * (modulation + noise)
        
        # Ensure correct size
        result = self._ensure_correct_size(result, size)
        
        return result.cpu().numpy()
    
    def vortex_formation_batch(self, n_samples: int, size: Tuple[int, int, int],
                             defect_density: np.ndarray, magnetic_field: np.ndarray) -> np.ndarray:
        """Vortex probability with correct dimensions"""
        density_t = torch.tensor(defect_density, device=self.device).view(-1, 1, 1, 1)
        field_t = torch.tensor(magnetic_field, device=self.device).view(-1, 1, 1, 1)
        
        # Defects
        defects = torch.rand(n_samples, size[0], size[1], size[2], device=self.device)
        defects = (defects < density_t).float()
        defects = F.avg_pool3d(defects.unsqueeze(1), kernel_size=3, padding=1, stride=1).squeeze(1)
        
        probability = 1.0 - torch.exp(-field_t * defects * 2.0)
        
        # Ensure correct size
        probability = self._ensure_correct_size(probability, size)
        
        return probability.cpu().numpy()
    
    def generate_batch_defects(self, params_batch: Dict[str, np.ndarray], 
                              size: Tuple[int, int, int]) -> Dict[str, np.ndarray]:
        """Generate all defects with dimension checking"""
        n_samples = len(params_batch['growth_temperature'])
        
        print(f"  Generating {n_samples} samples, target size: {size}")
        start_time = time.time()
        
        # Generate each defect type
        defects = {}
        
        defects['interface_roughness'] = self.interface_roughness_batch(
            n_samples, size, params_batch['rms_roughness']
        )
        
        thickness_std = params_batch.get('thickness_std', np.full(n_samples, 1.5))
        defects['thickness_variation'] = self.thickness_variation_batch(
            n_samples, size,
            params_batch['al_thickness'],
            thickness_std,
            params_batch['growth_temperature']
        )
        
        defects['chemical_disorder'] = self.chemical_disorder_batch(
            n_samples, size, params_batch['disorder_strength']
        )
        
        strain_amp = params_batch.get('strain_amplitude', np.full(n_samples, 0.01))
        defects['spin_orbit_modulation'] = self.spin_orbit_modulation_batch(
            n_samples, size, strain_amp
        )
        
        defect_density = params_batch.get('defect_density', np.full(n_samples, 0.001))
        magnetic_field = params_batch.get('magnetic_field', np.full(n_samples, 1.0))
        defects['vortex_probability'] = self.vortex_formation_batch(
            n_samples, size, defect_density, magnetic_field
        )
        
        # Verify all dimensions
        for name, data in defects.items():
            if data.shape[1:] != size:
                print(f"    ⚠️  {name}: {data.shape[1:]} != {size}")
                # Convert to tensor and resize
                data_tensor = torch.tensor(data).unsqueeze(1)
                data_tensor = F.interpolate(data_tensor, size=size, 
                                           mode='trilinear', align_corners=False).squeeze(1)
                defects[name] = data_tensor.numpy()
                print(f"    ✅ Resized to: {defects[name].shape[1:]}")
        
        elapsed = time.time() - start_time
        print(f"  ✅ Generated in {elapsed:.2f}s ({elapsed/n_samples:.3f}s/sample)")
        
        return defects

def test_corrected():
    """Test corrected models"""
    print("Testing corrected defect models...")
    
    model = DefectModelsCorrected(device='cuda', seed=42)
    
    # Test
    n_test = 1000
    size = (32, 32, 16)
    
    params = {
        'growth_temperature': np.random.uniform(300, 450, n_test),
        'al_thickness': np.random.uniform(5, 20, n_test),
        'rms_roughness': np.random.uniform(0.3, 1.5, n_test),
        'disorder_strength': np.random.uniform(0.1, 1.0, n_test),
    }
    
    defects = model.generate_batch_defects(params, size)
    
    print(f"\n✅ All defects have correct size: {size}")
    for name, data in defects.items():
        print(f"  {name}: {data.shape}")
    
    return defects

if __name__ == "__main__":
    test_corrected()
