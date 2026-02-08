"""
Fixed Majorana fabrication environment for RL.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

class MajoranaFabricationEnv(gym.Env):
    """Environment for optimizing Majorana nanowire fabrication."""
    
    def __init__(self, surrogate_model=None):
        super().__init__()
        
        # State space: 6 fabrication parameters [0,1] normalized
        # [magnetic_field, temperature, disorder, roughness, thickness, chemical_potential]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            dtype=np.float32
        )
        
        # Action space: small adjustments to parameters
        self.action_space = spaces.Box(
            low=np.array([-0.1, -0.1, -0.1, -0.1, -0.1, -0.1]),
            high=np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]),
            dtype=np.float32
        )
        
        # Store surrogate model if provided
        self.surrogate_model = surrogate_model
        
        # Initial state (middle of parameter space)
        self.state = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        
        # Episode tracking
        self.step_count = 0
        self.max_steps = 100
        
        print("✅ MajoranaFabricationEnv created")
        if surrogate_model:
            print("✅ Surrogate model attached")
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Reset to initial state
        self.state = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        self.step_count = 0
        
        return self.state, {}
    
    def step(self, action):
        # Apply action (clip to valid range)
        self.state = np.clip(self.state + action, 0.0, 1.0)
        
        # Calculate reward
        if self.surrogate_model:
            # Use surrogate model if available
            try:
                reward = self.surrogate_model.predict(self.state)
            except:
                reward = self._calculate_reward_physics()
        else:
            # Physics-based reward
            reward = self._calculate_reward_physics()
        
        # Update step count
        self.step_count += 1
        
        # Check termination
        terminated = self.step_count >= self.max_steps
        truncated = False
        
        return self.state, float(reward), terminated, truncated, {}
    
    def _calculate_reward_physics(self):
        """Calculate physics-based reward."""
        # Based on Phase 4 SHAP analysis and physics knowledge
        magnetic_field = self.state[0]  # Higher is better (0-2 Tesla)
        temperature = self.state[1]  # Optimal around 375°C (0.375 normalized)
        disorder = self.state[2]  # Lower is better
        roughness = self.state[3]  # Lower is better
        thickness = self.state[4]  # Higher is better (5-20nm)
        chemical_potential = self.state[5]  # Optimal around middle
        
        reward = (
            magnetic_field * 0.2 +  # Positive effect
            (1 - disorder) * 0.3 +  # Negative effect (inverted)
            (1 - roughness) * 0.2 +  # Negative effect (inverted)
            thickness * 0.1 +  # Positive effect
            (0.5 - abs(temperature - 0.375)) * 0.1 +  # Optimal at 375°C
            (0.5 - abs(chemical_potential - 0.5)) * 0.1  # Optimal at middle
        )
        
        # Add small noise
        reward += np.random.normal(0, 0.02)
        
        return max(0, min(1, reward))  # Clip to [0,1]
    
    def render(self):
        pass

# Test function
def test_environment():
    """Test the fixed environment."""
    env = MajoranaFabricationEnv()
    
    print(f"State space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Test reset
    state, info = env.reset()
    print(f"Initial state: {state}")
    
    # Test a few steps
    total_reward = 0
    for i in range(5):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        print(f"Step {i+1}: action={action[:2]}, reward={reward:.3f}, new_state={next_state[:2]}")
        
        if terminated or truncated:
            break
    
    print(f"Total reward: {total_reward:.3f}")
    
    return env

if __name__ == "__main__":
    test_environment()
