"""
SimpleTestEnv: Minimal working environment for testing
"""
import numpy as np

class SimpleTestEnv:
    def __init__(self):
        self.observation_space = type('obj', (object,), {
            'shape': (6,),
            'dtype': np.float32
        })()
        
        self.action_space = type('obj', (object,), {
            'shape': (5,),
            'dtype': np.float32
        })()
        
        self.state = np.array([0.5, 0.5, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        self.step_count = 0
    
    def reset(self, seed=None, options=None):
        self.state = np.array([0.5, 0.5, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        self.step_count = 0
        return self.state.copy(), {}
    
    def step(self, action):
        # Simple dynamics
        self.state[:5] += action * 0.5
        self.state = np.clip(self.state, 0.0, 1.0)
        
        # Simple reward
        reward = np.mean(self.state) + np.random.uniform(-0.1, 0.1)
        
        self.step_count += 1
        terminated = self.step_count >= 10
        truncated = False
        
        info = {"step": self.step_count}
        
        return self.state.copy(), float(reward), terminated, truncated, info
