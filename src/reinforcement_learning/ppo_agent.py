"""
PPO Agent: Proximal Policy Optimization implementation for nanowire optimization
Based on Stable-Baselines3 PPO with custom modifications for physics-guided RL
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Normal
import gymnasium as gym
from collections import deque
import time

class PPONetwork(nn.Module):
    """Actor-Critic network for PPO"""
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(PPONetwork, self).__init__()
        
        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Actor (policy) network
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))
        
        # Critic (value) network
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state):
        """Forward pass through network"""
        features = self.shared(state)
        
        # Actor outputs
        mean = self.actor_mean(features)
        std = torch.exp(self.actor_logstd).expand_as(mean)
        
        # Critic output
        value = self.critic(features)
        
        return mean, std, value
    
    def get_action(self, state, deterministic=False):
        """Sample action from policy"""
        mean, std, value = self.forward(state)
        
        if deterministic:
            action = mean
        else:
            dist = Normal(mean, std)
            action = dist.sample()
        
        return action, value
    
    def evaluate_actions(self, state, action):
        """Evaluate actions for PPO loss calculation"""
        mean, std, value = self.forward(state)
        dist = Normal(mean, std)
        
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        
        return value, log_prob, entropy

class PPOAgent:
    """PPO Agent for Majorana nanowire optimization"""
    def __init__(self, env, config=None):
        self.env = env
        self.state_dim = env.observation_space.shape[0]
        self.action_dim = env.action_space.shape[0]
        
        # Default configuration (from plan)
        self.config = {
            'hidden_dim': 128,
            'learning_rate': 3e-4,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_epsilon': 0.2,
            'entropy_coef': 0.01,
            'value_coef': 0.5,
            'max_grad_norm': 0.5,
            'batch_size': 64,
            'ppo_epochs': 10,
            'total_steps': 100000,
            'save_freq': 10000,
            'eval_freq': 1000
        }
        
        if config:
            self.config.update(config)
        
        # Initialize networks
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = PPONetwork(self.state_dim, self.action_dim, 
                                 self.config['hidden_dim']).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy.parameters(), 
                                   lr=self.config['learning_rate'])
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.LinearLR(
            self.optimizer, 
            start_factor=1.0,
            end_factor=0.1,
            total_iters=self.config['total_steps'] // self.config['batch_size']
        )
        
        # Training statistics
        self.training_history = {
            'rewards': [],
            'episode_lengths': [],
            'value_losses': [],
            'policy_losses': [],
            'entropies': [],
            'learning_rates': []
        }
        
        print(f"PPO Agent initialized on {self.device}")
        print(f"State dim: {self.state_dim}, Action dim: {self.action_dim}")
        print(f"Configuration: {self.config}")
    
    def collect_trajectories(self, num_steps):
        """Collect trajectories from environment"""
        states = []
        actions = []
        rewards = []
        dones = []
        values = []
        log_probs = []
        
        state = self.env.reset()
        episode_reward = 0
        episode_length = 0
        
        for step in range(num_steps):
            # Convert state to tensor
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            # Get action from policy
            with torch.no_grad():
                action_tensor, value = self.policy.get_action(state_tensor)
                _, log_prob, _ = self.policy.evaluate_actions(state_tensor, action_tensor)
            
            # Convert to numpy
            action = action_tensor.cpu().numpy()[0]
            value = value.cpu().numpy()[0]
            log_prob = log_prob.cpu().numpy()[0]
            
            # Take step in environment
            next_state, reward, done, info = self.env.step(action)
            
            # Store transition
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            values.append(value)
            log_probs.append(log_prob)
            dones.append(done)
            
            # Update statistics
            episode_reward += reward
            episode_length += 1
            
            # Update state
            state = next_state
            
            # Handle episode end
            if done:
                self.training_history['rewards'].append(episode_reward)
                self.training_history['episode_lengths'].append(episode_length)
                
                # Log episode info
                print(f"Episode {len(self.training_history['rewards'])}: "
                      f"Reward={episode_reward:.3f}, "
                      f"Length={episode_length}, "
                      f"Yield={info.get('yield_prob', 0):.3f}")
                
                # Reset for next episode
                state = self.env.reset()
                episode_reward = 0
                episode_length = 0
        
        # Convert to numpy arrays
        states = np.array(states)
        actions = np.array(actions)
        rewards = np.array(rewards)
        values = np.array(values)
        log_probs = np.array(log_probs)
        dones = np.array(dones)
        
        return states, actions, rewards, values, log_probs, dones
    
    def compute_advantages(self, rewards, values, dones, gamma=0.99, gae_lambda=0.95):
        """Compute advantages using Generalized Advantage Estimation"""
        advantages = np.zeros_like(rewards)
        last_advantage = 0
        
        # Compute in reverse order
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
            advantages[t] = delta + gamma * gae_lambda * (1 - dones[t]) * last_advantage
            last_advantage = advantages[t]
        
        returns = advantages + values
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def update(self, states, actions, old_log_probs, advantages, returns):
        """Update policy using PPO"""
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # Training statistics for this update
        policy_losses = []
        value_losses = []
        entropies = []
        
        # PPO epochs
        for epoch in range(self.config['ppo_epochs']):
            # Shuffle data
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            # Mini-batch updates
            for start in range(0, len(states), self.config['batch_size']):
                end = start + self.config['batch_size']
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Evaluate current policy
                values, log_probs, entropy = self.policy.evaluate_actions(
                    batch_states, batch_actions
                )
                
                # Compute ratio for PPO clip
                ratio = torch.exp(log_probs - batch_old_log_probs)
                
                # PPO surrogate loss
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.config['clip_epsilon'],
                                   1 + self.config['clip_epsilon']) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = (values - batch_returns).pow(2).mean()
                
                # Entropy bonus
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = (policy_loss 
                       + self.config['value_coef'] * value_loss
                       + self.config['entropy_coef'] * entropy_loss)
                
                # Backpropagation
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), 
                    self.config['max_grad_norm']
                )
                
                self.optimizer.step()
                
                # Record statistics
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.mean().item())
        
        # Update learning rate
        self.scheduler.step()
        
        # Record statistics
        self.training_history['policy_losses'].append(np.mean(policy_losses))
        self.training_history['value_losses'].append(np.mean(value_losses))
        self.training_history['entropies'].append(np.mean(entropies))
        self.training_history['learning_rates'].append(
            self.optimizer.param_groups[0]['lr']
        )
        
        return np.mean(policy_losses), np.mean(value_losses), np.mean(entropies)
    
    def train(self, total_steps=None):
        """Main training loop"""
        if total_steps is None:
            total_steps = self.config['total_steps']
        
        print(f"Starting PPO training for {total_steps} steps...")
        start_time = time.time()
        
        steps_collected = 0
        episode_num = 0
        
        while steps_collected < total_steps:
            # Collect trajectories
            states, actions, rewards, values, log_probs, dones = \
                self.collect_trajectories(self.config['batch_size'])
            
            steps_collected += len(states)
            
            # Compute advantages
            advantages, returns = self.compute_advantages(
                rewards, values, dones,
                self.config['gamma'], self.config['gae_lambda']
            )
            
            # Update policy
            policy_loss, value_loss, entropy = self.update(
                states, actions, log_probs, advantages, returns
            )
            
            # Log progress
            if steps_collected % self.config['eval_freq'] == 0:
                avg_reward = np.mean(self.training_history['rewards'][-10:]) if self.training_history['rewards'] else 0
                print(f"Step {steps_collected}/{total_steps}: "
                      f"Avg Reward={avg_reward:.3f}, "
                      f"Policy Loss={policy_loss:.4f}, "
                      f"Value Loss={value_loss:.4f}, "
                      f"Entropy={entropy:.4f}, "
                      f"LR={self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save checkpoint
            if steps_collected % self.config['save_freq'] == 0:
                self.save_checkpoint(steps_collected)
        
        # Final save
        self.save_checkpoint(steps_collected, final=True)
        
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")
        print(f"Final average reward: {np.mean(self.training_history['rewards'][-10:]):.3f}")
        
        return self.training_history
    
    def save_checkpoint(self, step, final=False):
        """Save model checkpoint"""
        if final:
            checkpoint_path = "models/saved_models/rl_agent/ppo_agent.pt"
        else:
            checkpoint_dir = "outputs/phase5_rl_training/checkpoint_logs/"
            checkpoint_path = f"{checkpoint_dir}/checkpoint_{step}.pth"
        
        checkpoint = {
            'step': step,
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'training_history': self.training_history,
            'config': self.config
        }
        
        torch.save(checkpoint, checkpoint_path)
        
        # Also save best checkpoint if reward improved
        if self.training_history['rewards']:
            current_avg = np.mean(self.training_history['rewards'][-10:])
            best_path = "models/saved_models/rl_agent/best_checkpoint/policy.pt"
            
            # Load previous best if exists
            try:
                best_checkpoint = torch.load(best_path)
                best_avg = np.mean(best_checkpoint['training_history']['rewards'][-10:])
            except:
                best_avg = -np.inf
            
            if current_avg > best_avg:
                torch.save(self.policy.state_dict(), 
                          "models/saved_models/rl_agent/best_checkpoint/policy.pt")
                torch.save(self.policy.critic.state_dict(),
                          "models/saved_models/rl_agent/best_checkpoint/value.pt")
                print(f"New best model saved with avg reward: {current_avg:.3f}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.training_history = checkpoint['training_history']
        
        print(f"Loaded checkpoint from step {checkpoint['step']}")
    
    def evaluate(self, num_episodes=10, render=False):
        """Evaluate trained agent"""
        print(f"Evaluating agent over {num_episodes} episodes...")
        
        episode_rewards = []
        episode_yields = []
        episode_gaps = []
        
        for episode in range(num_episodes):
            state = self.env.reset()
            done = False
            total_reward = 0
            
            while not done:
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    action, _ = self.policy.get_action(state_tensor, deterministic=True)
                
                next_state, reward, done, info = self.env.step(action.cpu().numpy()[0])
                
                if render:
                    self.env.render()
                
                state = next_state
                total_reward += reward
            
            episode_rewards.append(total_reward)
            episode_yields.append(info.get('yield_prob', 0))
            episode_gaps.append(info.get('gap', 0))
            
            print(f"Episode {episode + 1}: Reward={total_reward:.3f}, "
                  f"Yield={info.get('yield_prob', 0):.3f}, "
                  f"Gap={info.get('gap', 0):.5f}")
        
        stats = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_yield': np.mean(episode_yields),
            'std_yield': np.std(episode_yields),
            'mean_gap': np.mean(episode_gaps),
            'std_gap': np.std(episode_gaps)
        }
        
        print(f"Evaluation results: {stats}")
        return stats
