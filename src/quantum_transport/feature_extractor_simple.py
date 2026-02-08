#!/usr/bin/env python3
"""
Simplified feature extractor without problematic SciPy imports
"""

import numpy as np
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)

class SimpleFeatureExtractor:
    """Extract topological features without complex dependencies"""
    
    def __init__(self, 
                 energy_range: Tuple[float, float] = (-2.0, 2.0),
                 resolution: int = 100):
        """
        Initialize feature extractor
        
        Parameters:
        -----------
        energy_range : tuple
            (min_energy, max_energy) in meV
        resolution : int
            Number of energy points for conductance calculations
        """
        self.energy_range = energy_range
        self.resolution = resolution
        
        # Energy array for conductance calculations
        self.energies = np.linspace(energy_range[0], energy_range[1], resolution)
        
        logger.info(f"SimpleFeatureExtractor initialized")
    
    def extract_features(self, 
                        conductance: np.ndarray,
                        energies: np.ndarray = None) -> Dict[str, float]:
        """
        Extract all 6 topological features from conductance spectrum
        Using only numpy, no SciPy
        """
        if energies is None:
            energies = self.energies
        
        if len(conductance) != len(energies):
            raise ValueError(f"Conductance length {len(conductance)} "
                           f"doesn't match energies length {len(energies)}")
        
        features = {}
        
        # 1. Topological gap (simple version)
        features['topological_gap'] = self._simple_topological_gap(
            conductance, energies)
        
        # 2. Zero-bias peak height
        features['zbp_height'] = self._simple_zbp_height(
            conductance, energies)
        
        # 3. MZM localization length
        features['localization_length'] = self._simple_localization_length(
            conductance, energies)
        
        # 4. Disorder intensity score
        features['disorder_score'] = self._simple_disorder_score(
            conductance)
        
        # 5. Andreev state proliferation index
        features['andreev_index'] = self._simple_andreev_index(
            conductance, energies)
        
        # 6. Topological robustness
        features['robustness'] = self._simple_robustness(features)
        
        return features
    
    def _simple_topological_gap(self, conductance, energies):
        """Simple gap calculation"""
        # Find minimum conductance near zero
        zero_idx = np.argmin(np.abs(energies))
        window = min(10, len(energies) // 4)
        
        start = max(0, zero_idx - window)
        end = min(len(conductance), zero_idx + window)
        
        avg_conductance = np.mean(conductance[start:end])
        
        # Gap is inversely related to conductance at zero
        if avg_conductance > 0:
            gap = 0.2 / avg_conductance  # Simple heuristic
        else:
            gap = 0.2
        
        return float(np.clip(gap, 0.01, 0.5))
    
    def _simple_zbp_height(self, conductance, energies):
        """Simple ZBP height calculation"""
        zero_idx = np.argmin(np.abs(energies))
        window = min(5, len(energies) // 10)
        
        start = max(0, zero_idx - window)
        end = min(len(conductance), zero_idx + window)
        
        return float(np.max(conductance[start:end]))
    
    def _simple_localization_length(self, conductance, energies):
        """Simple localization length estimation"""
        zbp_height = self._simple_zbp_height(conductance, energies)
        
        if zbp_height < 0.1:
            return 100.0
        
        # Find width at half maximum
        half_max = zbp_height / 2
        
        # Simple search for width
        above_half = conductance > half_max
        if not np.any(above_half):
            return 100.0
        
        indices = np.where(above_half)[0]
        width_energy = energies[indices[-1]] - energies[indices[0]]
        
        if width_energy > 0:
            return 10.0 / width_energy  # Simple inverse relation
        else:
            return 10.0
    
    def _simple_disorder_score(self, conductance):
        """Simple disorder score"""
        # Use variance as disorder measure
        return float(np.var(conductance))
    
    def _simple_andreev_index(self, conductance, energies):
        """Simple Andreev index"""
        # Count local maxima as a proxy for Andreev states
        # Simple peak counting without SciPy
        peaks = 0
        for i in range(1, len(conductance) - 1):
            if conductance[i] > conductance[i-1] and conductance[i] > conductance[i+1]:
                if conductance[i] > 0.1:  # Minimum peak height
                    peaks += 1
        
        # Normalize
        max_peaks = len(conductance) // 10
        return float(min(peaks / max_peaks, 1.0))
    
    def _simple_robustness(self, features):
        """Simple robustness calculation"""
        gap = features.get('topological_gap', 0.0)
        zbp = features.get('zbp_height', 0.0)
        disorder = features.get('disorder_score', 1.0)
        
        # Simple formula
        robustness = (gap / 0.2) * (zbp / 2.0) * np.exp(-disorder)
        
        return float(np.clip(robustness, 0.0, 1.0))
    
    def determine_yield_label(self, features, threshold=0.5):
        """
        Determine if nanowire is viable (1) or failed (0)
        """
        robustness = features.get('robustness', 0.0)
        zbp_height = features.get('zbp_height', 0.0)
        
        viable = (robustness > threshold) and (zbp_height > 0.1)
        
        return 1 if viable else 0

def test_simple_extractor():
    """Test the simple feature extractor"""
    print("Testing SimpleFeatureExtractor...")
    
    extractor = SimpleFeatureExtractor(energy_range=(-1.0, 1.0), resolution=200)
    
    # Create test conductance
    energies = np.linspace(-1.0, 1.0, 200)
    
    # Simulated topological phase
    conductance = 1.8 * np.exp(-energies**2 / 0.05)
    conductance += 0.1 * np.random.randn(200)
    conductance = np.clip(conductance, 0.0, None)
    
    # Extract features
    features = extractor.extract_features(conductance, energies)
    
    print("Extracted features:")
    for name, value in features.items():
        print(f"  {name}: {value:.4f}")
    
    # Determine yield
    yield_label = extractor.determine_yield_label(features)
    print(f"Yield label: {yield_label} ({'viable' if yield_label else 'failed'})")
    
    return extractor, features

if __name__ == "__main__":
    test_simple_extractor()
