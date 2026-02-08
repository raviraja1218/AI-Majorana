import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Tuple
import os

class OptimizationModule:
    """Real-time parameter optimization using Phase 5 RL agent"""
    
    def __init__(self):
        self.base_path = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.rl_agent = None
        self.optimized_params = None
        self.baseline_yield = 0.47  # From Phase 4
        
        self.load_models()
        self.load_optimized_parameters()
    
    def load_models(self):
        """Load trained models"""
        # Load RL agent
        rl_path = os.path.join(self.base_path, 'models/saved_models/rl_agent/production_final_agent.pt')
        if os.path.exists(rl_path):
            self.rl_agent = torch.load(rl_path, map_location='cpu')
            self.rl_agent.eval()  # Set to evaluation mode
    
    def load_optimized_parameters(self):
        """Load optimized parameters from Phase 5"""
        params_path = os.path.join(self.base_path, 'outputs/phase5_tables/table8_optimized_parameters.csv')
        if os.path.exists(params_path):
            self.optimized_params = pd.read_csv(params_path)
    
    def normalize_parameters(self, params: Dict[str, float]) -> np.ndarray:
        """Normalize parameters to [0, 1] range"""
        # Parameter ranges (from Phase 2)
        ranges = {
            'magnetic_field': (0.5, 2.0),
            'growth_temperature': (300, 450),
            'disorder_strength': (0.0, 1.0),
            'interface_roughness': (0.3, 1.5),
            'al_thickness': (5.0, 20.0),
            'chemical_potential': (-1.0, 1.0)
        }
        
        normalized = []
        for param_name in ['magnetic_field', 'growth_temperature', 'disorder_strength',
                          'interface_roughness', 'al_thickness', 'chemical_potential']:
            value = params[param_name]
            min_val, max_val = ranges[param_name]
            normalized.append((value - min_val) / (max_val - min_val))
        
        return np.array(normalized, dtype=np.float32)
    
    def denormalize_parameters(self, normalized: np.ndarray) -> Dict[str, float]:
        """Denormalize parameters from [0, 1] range"""
        ranges = {
            'magnetic_field': (0.5, 2.0),
            'growth_temperature': (300, 450),
            'disorder_strength': (0.0, 1.0),
            'interface_roughness': (0.3, 1.5),
            'al_thickness': (5.0, 20.0),
            'chemical_potential': (-1.0, 1.0)
        }
        
        param_names = ['magnetic_field', 'growth_temperature', 'disorder_strength',
                      'interface_roughness', 'al_thickness', 'chemical_potential']
        
        params = {}
        for i, param_name in enumerate(param_names):
            min_val, max_val = ranges[param_name]
            value = normalized[i] * (max_val - min_val) + min_val
            params[param_name] = float(value)
        
        return params
    
    def predict_yield(self, params: Dict[str, float]) -> float:
        """
        Predict yield for given parameters
        
        Simplified yield prediction based on:
        1. Magnetic field near optimal (1.2 T)
        2. Low disorder (< 0.3)
        3. Good interface (< 1.0 nm RMS)
        4. Appropriate thickness (10-18 nm)
        5. Temperature in optimal range (350-400°C)
        """
        # Score each parameter
        scores = []
        
        # Magnetic field score (optimal: 1.2 T)
        b_field = params['magnetic_field']
        b_score = np.exp(-((b_field - 1.2) ** 2) / (2 * 0.3 ** 2))
        scores.append(b_score)
        
        # Disorder score (lower is better)
        disorder = params['disorder_strength']
        d_score = np.exp(-disorder / 0.3)
        scores.append(d_score)
        
        # Interface roughness score (lower is better)
        roughness = params['interface_roughness']
        r_score = np.exp(-roughness / 0.8)
        scores.append(r_score)
        
        # Thickness score (optimal: 15 nm)
        thickness = params['al_thickness']
        t_score = np.exp(-((thickness - 15.0) ** 2) / (2 * 3.0 ** 2))
        scores.append(t_score)
        
        # Temperature score (optimal: 375°C)
        temp = params['growth_temperature']
        temp_score = np.exp(-((temp - 375.0) ** 2) / (2 * 25.0 ** 2))
        scores.append(temp_score)
        
        # Chemical potential score (optimal: 0.05 meV)
        chem_pot = params['chemical_potential']
        chem_score = np.exp(-((chem_pot - 0.05) ** 2) / (2 * 0.2 ** 2))
        scores.append(chem_score)
        
        # Calculate overall yield (weighted average)
        weights = [0.25, 0.20, 0.15, 0.15, 0.15, 0.10]  # From Phase 5 SHAP analysis
        weighted_score = np.sum([s * w for s, w in zip(scores, weights)])
        
        # Scale to realistic yield range (0.2 to 0.85)
        min_yield = 0.20
        max_yield = 0.85
        yield_pred = min_yield + weighted_score * (max_yield - min_yield)
        
        return min(max(yield_pred, 0.0), 1.0)
    
    def get_suggestions(self, params: Dict[str, float]) -> Dict[str, float]:
        """
        Get RL agent suggestions for parameter improvements
        
        Returns suggested parameter adjustments
        """
        if self.rl_agent is None:
            return {"error": "RL agent not loaded"}
        
        # Normalize current parameters
        normalized_params = self.normalize_parameters(params)
        
        # Convert to tensor
        input_tensor = torch.FloatTensor(normalized_params).unsqueeze(0)
        
        # Get RL agent output
        with torch.no_grad():
            if hasattr(self.rl_agent, 'predict'):
                suggestions = self.rl_agent.predict(input_tensor)
            else:
                suggestions = self.rl_agent(input_tensor)
        
        # Convert to numpy and denormalize
        suggestions_np = suggestions.squeeze().numpy()
        suggested_params = self.denormalize_parameters(suggestions_np)
        
        # Calculate improvements
        improvements = {}
        for key in suggested_params:
            current = params[key]
            suggested = suggested_params[key]
            improvement = suggested - current
            improvements[key] = {
                'current': current,
                'suggested': suggested,
                'improvement': improvement,
                'percent_change': (improvement / current * 100) if current != 0 else 0
            }
        
        return improvements
    
    def compare_to_optimized(self, params: Dict[str, float]) -> Dict[str, Dict[str, float]]:
        """Compare current parameters to Phase 5 optimized parameters"""
        if self.optimized_params is None:
            return {"error": "Optimized parameters not loaded"}
        
        comparison = {}
        
        # Get optimized values
        optimized_row = self.optimized_params.iloc[0]
        
        for param_name in params.keys():
            if param_name in optimized_row.index:
                current = params[param_name]
                optimized = optimized_row[param_name]
                
                comparison[param_name] = {
                    'current': current,
                    'optimized': optimized,
                    'difference': optimized - current,
                    'percent_difference': ((optimized - current) / current * 100) if current != 0 else 0
                }
        
        return comparison
