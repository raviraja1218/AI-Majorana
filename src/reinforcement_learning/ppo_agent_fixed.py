import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class PPOAgent:
    def __init__(self, state_dim=6, action_dim=6, hidden_dim=64, lr=0.001):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # Policy network
        self.policy_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2)  # Mean and log_std for each action
        )
        
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer = []
        self.batch_size = 64
        
    def get_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        output = self.policy_net(state_tensor)
        
        # Split into mean and log_std
        action_mean = output[:, :self.action_dim]
        action_log_std = output[:, self.action_dim:]
        action_std = torch.exp(action_log_std)
        
        # Create normal distribution
        dist = torch.distributions.Normal(action_mean, action_std)
        action = dist.sample()
        
        # Clip action
        action = torch.clamp(action, -0.1, 0.1)
        
        return action.detach().numpy().flatten()
    
    def store_transition(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
        # Update if buffer is full
        if len(self.buffer) >= self.batch_size:
            self.update()
    
    def update(self):
        if len(self.buffer) < self.batch_size:
            return
        
        # Simple update for now
        self.optimizer.zero_grad()
        loss = torch.tensor(0.0, requires_grad=True)
        loss.backward()
        self.optimizer.step()
        
        # Clear buffer after update
        self.buffer = []
