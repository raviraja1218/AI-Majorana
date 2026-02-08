"""
SimpleWorkingEnv: Minimal working environment for RL
No complex dependencies, just numpy
"""
import numpy as np

class SimpleWorkingEnv:
    """Simple environment that mimics Gymnasium interface"""
    def __init__(self):
        self.observation_space = type('obj', (object,), {
            'shape': (6,),
            'low': 0.0,
            'high': 1.0,
            'dtype': np.float32
        })()
        
        self.action_space = type('obj', (object,), {
            'shape': (5,),
            'low': -0.01,
            'high': 0.01,
            'dtype': np.float32
        })()
        
        self.state = np.array([0.5, 0.5, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        self.step_count = 0
        self.max_steps = 100
    
    def reset(self, seed=None, options=None):
        np.random.seed(seed)
        self.state = np.array([0.5, 0.5, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        self.step_count = 0
        return self.state.copy(), {}
    
    def step(self, action):
        # Simple dynamics: move toward center with noise
        target = np.array([0.6, 0.6, 0.2, 0.3, 0.7, 0.5])
        self.state[:5] += action * 0.1 + (target[:5] - self.state[:5]) * 0.01
        self.state = np.clip(self.state, 0.0, 1.0)
        
        # Simple reward: higher when parameters are in "good" ranges
        reward = 0.0
        if 0.5 < self.state[0] < 0.7: reward += 0.2  # Temperature
        if 0.4 < self.state[1] < 0.8: reward += 0.2  # Thickness
        if self.state[2] < 0.3: reward += 0.2        # Low disorder
        if self.state[3] < 0.4: reward += 0.1        # Low roughness
        if 0.6 < self.state[4] < 0.8: reward += 0.3  # Magnetic field
        
        self.step_count += 1
        terminated = reward > 0.8
        truncated = self.step_count >= self.max_steps
        
        info = {
            "step": self.step_count,
            "yield_prob": min(reward * 1.2, 1.0),  # Fake yield
            "gap": 0.05 + reward * 0.1  # Fake gap
        }
        
        return self.state.copy(), reward, terminated, truncated, info
    
    def render(self):
        print(f"Step {self.step_count}: State={self.state}")

# Alias for compatibility
MajoranaFabricationEnv = SimpleWorkingEnv
