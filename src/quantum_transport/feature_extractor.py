#!/usr/bin/env python3
"""
Feature extraction from quantum transport calculations

Extracts 6 topological features from nanowire simulations:
1. Topological gap Δₜₒₚ
2. Zero-bias peak height
3. MZM localization length ξ
4. Disorder intensity score
5. Andreev state proliferation index
6. Topological robustness
"""

import numpy as np
from scipy import signal, optimize
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)

class FeatureExtractor:
    """Extract topological features from transport calculations"""
    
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
        
        logger.info(f"FeatureExtractor initialized")
        logger.info(f"  Energy range: {energy_range} meV")
        logger.info(f"  Resolution: {resolution} points")
    
    def extract_features(self, 
                        conductance: np.ndarray,
                        energies: np.ndarray = None) -> Dict[str, float]:
        """
        Extract all 6 topological features from conductance spectrum
        
        Parameters:
        -----------
        conductance : np.ndarray
            Conductance spectrum in units of e²/h
        energies : np.ndarray, optional
            Energy values corresponding to conductance points
            
        Returns:
        --------
        features : dict
            Dictionary with all 6 features
        """
        if energies is None:
            energies = self.energies
        
        if len(conductance) != len(energies):
            raise ValueError(f"Conductance length {len(conductance)} "
                           f"doesn't match energies length {len(energies)}")
        
        features = {}
        
        # 1. Topological gap
        features['topological_gap'] = self._calculate_topological_gap(
            conductance, energies)
        
        # 2. Zero-bias peak height
        features['zbp_height'] = self._calculate_zbp_height(
            conductance, energies)
        
        # 3. MZM localization length
        features['localization_length'] = self._calculate_localization_length(
            conductance, energies)
        
        # 4. Disorder intensity score
        features['disorder_score'] = self._calculate_disorder_score(
            conductance)
        
        # 5. Andreev state proliferation index
        features['andreev_index'] = self._calculate_andreev_index(
            conductance, energies)
        
        # 6. Topological robustness
        features['robustness'] = self._calculate_robustness(features)
        
        logger.debug(f"Extracted features: {features}")
        return features
    
    def _calculate_topological_gap(self, conductance, energies):
        """
        Calculate topological gap from conductance spectrum
        
        The topological gap is estimated as the energy range
        around zero where conductance is suppressed.
        """
        # Find energy where conductance drops below threshold
        threshold = 0.1  # e²/h
        
        # Find first energy where conductance > threshold on each side
        positive_side = energies > 0
        negative_side = energies < 0
        
        if np.any(positive_side):
            pos_cond = conductance[positive_side]
            pos_energies = energies[positive_side]
            above_threshold = pos_cond > threshold
            if np.any(above_threshold):
                gap_positive = pos_energies[above_threshold][0]
            else:
                gap_positive = np.max(pos_energies)
        else:
            gap_positive = 0.0
        
        if np.any(negative_side):
            neg_cond = conductance[negative_side]
            neg_energies = energies[negative_side]
            above_threshold = neg_cond > threshold
            if np.any(above_threshold):
                # Take absolute value since energy is negative
                gap_negative = abs(neg_energies[above_threshold][-1])
            else:
                gap_negative = abs(np.min(neg_energies))
        else:
            gap_negative = 0.0
        
        # Topological gap is the minimum of the two sides
        topological_gap = min(gap_positive, gap_negative)
        
        # Convert to meV
        return float(topological_gap)
    
    def _calculate_zbp_height(self, conductance, energies):
        """
        Calculate zero-bias peak height
        
        Height of conductance peak at or near zero energy.
        """
        # Find index closest to zero energy
        zero_idx = np.argmin(np.abs(energies))
        
        # Take average of a few points around zero
        window = min(3, len(energies) // 10)
        start = max(0, zero_idx - window)
        end = min(len(conductance), zero_idx + window + 1)
        
        zbp_height = np.mean(conductance[start:end])
        
        return float(zbp_height)
    
    def _calculate_localization_length(self, conductance, energies):
        """
        Estimate MZM localization length from conductance spectrum
        
        Uses width of zero-bias peak as proxy for localization length.
        Wider peak suggests more extended states.
        """
        # Find full width at half maximum of zero-bias peak
        zbp_height = self._calculate_zbp_height(conductance, energies)
        
        if zbp_height < 0.01:  # No significant peak
            return 100.0  # Large value indicating no localization
        
        half_max = zbp_height / 2
        
        # Find where conductance drops below half-max
        above_half = conductance > half_max
        if not np.any(above_half):
            return 100.0
        
        # Energy range where conductance > half-max
        energy_range = energies[above_half]
        if len(energy_range) == 0:
            return 100.0
        
        width = np.max(energy_range) - np.min(energy_range)
        
        # Localization length inversely proportional to peak width
        # ξ ∝ 1/ΔE (Heisenberg uncertainty)
        if width > 0:
            localization_length = 1.0 / width
        else:
            localization_length = 100.0
        
        # Clip to reasonable range (0-100 nm)
        return float(np.clip(localization_length, 1.0, 100.0))
    
    def _calculate_disorder_score(self, conductance):
        """
        Calculate disorder intensity score
        
        Measures fluctuations in conductance spectrum.
        More fluctuations indicate stronger disorder effects.
        """
        # Smooth conductance to separate disorder effects from topological features
        window_size = max(3, len(conductance) // 20)
        if window_size % 2 == 0:
            window_size += 1
        
        smoothed = signal.savgol_filter(conductance, window_size, 2)
        
        # Disorder score is RMS of residuals
        residuals = conductance - smoothed
        disorder_score = np.sqrt(np.mean(residuals**2))
        
        return float(disorder_score)
    
    def _calculate_andreev_index(self, conductance, energies):
        """
        Calculate Andreev state proliferation index
        
        Measures abundance of subgap states from disorder.
        Higher values indicate more Andreev bound states.
        """
        # Count conductance peaks within the gap region
        # Use topological gap estimated earlier
        topological_gap = self._calculate_topological_gap(conductance, energies)
        
        if topological_gap < 0.01:  # No clear gap
            return 1.0  # Maximum Andreev states
        
        # Find peaks within ±topological_gap
        in_gap = np.abs(energies) < topological_gap
        
        if not np.any(in_gap):
            return 0.0
        
        gap_conductance = conductance[in_gap]
        
        # Find peaks in gap region
        peaks, properties = signal.find_peaks(gap_conductance, 
                                            height=0.05,  # Minimum peak height
                                            distance=len(gap_conductance)//10)
        
        # Andreev index is normalized number of peaks
        max_possible_peaks = len(gap_conductance) // 5  # Reasonable maximum
        andreev_index = len(peaks) / max_possible_peaks
        
        return float(np.clip(andreev_index, 0.0, 1.0))
    
    def _calculate_robustness(self, features):
        """
        Calculate overall topological robustness
        
        Composite metric based on all other features.
        Higher values indicate more robust topological phase.
        """
        # Extract individual features
        gap = features.get('topological_gap', 0.0)
        zbp = features.get('zbp_height', 0.0)
        disorder = features.get('disorder_score', 1.0)
        andreev = features.get('andreev_index', 1.0)
        
        # Robustness formula (heuristic)
        # Large gap + high ZBP + low disorder + few Andreev states = high robustness
        
        # Normalize and weight features
        gap_score = np.tanh(gap / 0.1)  # Cap at ~0.1 meV
        zbp_score = np.clip(zbp / 2.0, 0.0, 1.0)  # Cap at 2e²/h
        
        # Disorder and Andreev states reduce robustness
        disorder_penalty = np.exp(-disorder / 0.1)
        andreev_penalty = 1.0 - andreev
        
        # Combined robustness score
        robustness = gap_score * zbp_score * disorder_penalty * andreev_penalty
        
        return float(np.clip(robustness, 0.0, 1.0))
    
    def determine_yield_label(self, features, threshold=0.5):
        """
        Determine if nanowire is viable (1) or failed (0)
        
        Parameters:
        -----------
        features : dict
            Extracted features
        threshold : float
            Robustness threshold for viability
            
        Returns:
        --------
        yield_label : int
            1 for viable, 0 for failed
        """
        robustness = features.get('robustness', 0.0)
        zbp_height = features.get('zbp_height', 0.0)
        
        # Criteria for viable Majorana nanowire:
        # 1. Sufficient robustness
        # 2. Significant zero-bias peak
        viable = (robustness > threshold) and (zbp_height > 0.1)
        
        return 1 if viable else 0

def test_extractor():
    """Test the feature extractor"""
    print("Testing FeatureExtractor...")
    
    # Create extractor
    extractor = FeatureExtractor(energy_range=(-1.0, 1.0), resolution=200)
    
    # Create test conductance spectrum (simulated topological phase)
    energies = np.linspace(-1.0, 1.0, 200)
    
    # Simulated conductance with zero-bias peak
    conductance = np.zeros_like(energies)
    
    # Topological gap region
    gap = 0.2  # meV
    in_gap = np.abs(energies) < gap
    
    # Zero-bias peak (Lorentzian)
    zbp_center = 0.0
    zbp_width = 0.05
    zbp_height = 1.8
    conductance = zbp_height / (1 + (energies - zbp_center)**2 / zbp_width**2)
    
    # Add some disorder-induced fluctuations
    np.random.seed(42)
    disorder = 0.1 * np.random.randn(len(energies))
    conductance += disorder
    
    # Ensure non-negative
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
    # Run test
    test_extractor()
