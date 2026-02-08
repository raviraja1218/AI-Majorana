"""
MajoranaFabricationEnv: Final version with fallback
"""
try:
    # Try to import gymnasium
    import gymnasium as gym
    from gymnasium import spaces
    GYMNASIUM_AVAILABLE = True
except ImportError:
    print("⚠️ Gymnasium not available, using simple environment")
    GYMNASIUM_AVAILABLE = False

import numpy as np

if GYMNASIUM_AVAILABLE:
    # Full version with gymnasium
    class MajoranaFabricationEnv(gym.Env):
        def __init__(self):
            super().__init__()
            self.observation_space = spaces.Box(0.0, 1.0, (6,), np.float32)
            self.action_space = spaces.Box(-0.01, 0.01, (5,), np.float32)
            
            # Try to load surrogate, but have fallback
            try:
                from .surrogate_model import SurrogateModel
                self.surrogate = SurrogateModel()
                self.use_surrogate = True
            except:
                print("⚠️ Surrogate model failed, using simple dynamics")
                self.use_surrogate = False
            
            self.state = np.array([0.5, 0.5, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
            self.step_count = 0
            self.max_steps = 100
        
        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.state = np.array([0.5, 0.5, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
            self.step_count = 0
            return self.state.copy(), {}
        
        def step(self, action):
            self.state[:5] += action
            self.state = np.clip(self.state, 0.0, 1.0)
            
            if self.use_surrogate:
                reward = self._calculate_reward_with_surrogate()
            else:
                reward = self._calculate_simple_reward()
            
            self.step_count += 1
            terminated = reward > 0.85
            truncated = self.step_count >= self.max_steps
            
            info = {"step": self.step_count}
            
            return self.state.copy(), reward, terminated, truncated, info
        
        def _calculate_reward_with_surrogate(self):
            """Use surrogate model for reward"""
            try:
                yield_prob = self.surrogate.predict_yield(self.state)
                gap_pred = self.surrogate.predict_gap(self.state)
                reward = yield_prob * 0.7 + min(gap_pred / 0.2, 1.0) * 0.2
                return float(reward)
            except:
                return self._calculate_simple_reward()
        
        def _calculate_simple_reward(self):
            """Simple reward calculation"""
            reward = np.mean(self.state[:4])  # Average of first 4 params
            # Bonus for magnetic field in optimal range
            if 0.6 < self.state[4] < 0.8:
                reward += 0.2
            # Penalty for high disorder
            if self.state[2] > 0.8:
                reward -= 0.3
            return float(np.clip(reward, 0, 1))
    
else:
    # Simple version without gymnasium
    class MajoranaFabricationEnv:
        def __init__(self):
            self.observation_space = type('obj', (object,), {
                'shape': (6,), 'dtype': np.float32
            })()
            self.action_space = type('obj', (object,), {
                'shape': (5,), 'dtype': np.float32
            })()
            
            try:
                from .surrogate_model import SurrogateModel
                self.surrogate = SurrogateModel()
                self.use_surrogate = True
            except:
                self.use_surrogate = False
            
            self.state = np.array([0.5, 0.5, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
            self.step_count = 0
            self.max_steps = 100
        
        def reset(self, seed=None, options=None):
            self.state = np.array([0.5, 0.5, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
            self.step_count = 0
            return self.state.copy(), {}
        
        def step(self, action):
            self.state[:5] += action
            self.state = np.clip(self.state, 0.0, 1.0)
            
            if self.use_surrogate:
                try:
                    yield_prob = self.surrogate.predict_yield(self.state)
                    gap_pred = self.surrogate.predict_gap(self.state)
                    reward = yield_prob * 0.7 + min(gap_pred / 0.2, 1.0) * 0.2
                except:
                    reward = self._calculate_simple_reward()
            else:
                reward = self._calculate_simple_reward()
            
            self.step_count += 1
            terminated = reward > 0.85 or self.step_count >= self.max_steps
            truncated = False
            
            info = {"step": self.step_count}
            
            return self.state.copy(), float(reward), terminated, truncated, info
        
        def _calculate_simple_reward(self):
            reward = np.mean(self.state[:4])
            if 0.6 < self.state[4] < 0.8:
                reward += 0.2
            if self.state[2] > 0.8:
                reward -= 0.3
            return float(np.clip(reward, 0, 1))
