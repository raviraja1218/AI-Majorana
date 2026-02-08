"""
SimpleEnvironment: Gym-like environment without gym dependency
"""
import numpy as np
import torch
import tensorflow as tf
from src.reinforcement_learning.surrogate_model import SurrogateModel

class SimpleEnvironment:
    """Simple environment mimicking Gym interface"""
    def __init__(self):
        # State space: 6 fabrication parameters
        self.observation_space = type('obj', (object,), {
            'shape': (6,),
            'low': 0.0,
            'high': 1.0,
            'dtype': np.float32
        })()
        
        # Action space: Parameter adjustments
        self.action_space = type('obj', (object,), {
            'shape': (5,),
            'low': -0.01,
            'high': 0.01,
            'dtype': np.float32
        })()
        
        # Load surrogate model
        self.surrogate = SurrogateModel()
        
        # Initialize state
        self.state = np.array([0.5, 0.5, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        self.step_count = 0
        self.max_steps = 100
        
        # Parameter names and ranges
        self.param_names = [
            "growth_temp",      # 300-450°C
            "al_thickness",     # 5-20 nm
            "disorder",         # 0-1 normalized
            "interface_rough",  # 0.3-1.5 nm RMS
            "magnetic_field",   # 0-2 Tesla
            "etching_depth"     # 1-5 nm
        ]
        
        self.param_ranges = np.array([
            [300, 450],    # temperature (°C)
            [5, 20],       # thickness (nm)
            [0, 1],        # disorder (normalized)
            [0.3, 1.5],    # roughness (nm)
            [0, 2],        # magnetic field (T)
            [1, 5]         # etching (nm)
        ])
        
    def reset(self):
        """Reset environment to initial state"""
        self.state = np.array([0.5, 0.5, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        self.step_count = 0
        return self.state.copy()
    
    def step(self, action):
        """Take a step in the environment"""
        # Apply action to first 5 parameters
        new_state = self.state.copy()
        new_state[:5] += action
        new_state = np.clip(new_state, 0.0, 1.0)
        
        # Calculate reward
        reward = self._calculate_reward(new_state)
        
        # Update state
        self.state = new_state
        self.step_count += 1
        
        # Check termination conditions
        done = False
        if reward > 0.85:  # High yield achieved
            done = True
            reward += 10.0
        elif self.step_count >= self.max_steps:
            done = True
        
        # Info dictionary
        info = {
            "step": self.step_count,
            "yield_prob": self._predict_yield(new_state),
            "gap": self._predict_gap(new_state)
        }
        
        return self.state.copy(), reward, done, info
    
    def _calculate_reward(self, state):
        """Multi-objective reward function"""
        # Get predictions
        yield_prob = self._predict_yield(state)
        gap_pred = self._predict_gap(state)
        
        # Base reward from yield
        reward = yield_prob * 0.7
        
        # Add gap contribution
        gap_norm = min(gap_pred / 0.2, 1.0)
        reward += gap_norm * 0.2
        
        # Add uniformity contribution
        uniformity = 1.0 / (1.0 + np.var(state))
        reward += uniformity * 0.1
        
        return float(reward)
    
    def _predict_yield(self, state):
        """Predict yield probability"""
        features = state.reshape(1, -1)
        yield_prob = self.surrogate.predict_yield(features)
        return float(yield_prob)
    
    def _predict_gap(self, state):
        """Predict topological gap"""
        features = state.reshape(1, -1)
        gap = self.surrogate.predict_gap(features)
        return float(gap)
    
    def render(self):
        """Print current state"""
        print(f"Step: {self.step_count}")
        print(f"State: {self.state}")
        print(f"Yield: {self._predict_yield(self.state):.3f}")
        print(f"Gap: {self._predict_gap(self.state):.5f}")
