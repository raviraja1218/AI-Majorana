"""
Fixed PINN model without tensor shape errors
"""
import torch
import torch.nn as nn
import numpy as np

class SimplePhysicsPINN(nn.Module):
    def __init__(self, input_dim=6, hidden_dims=[128, 64, 32]):
        super().__init__()
        
        # Simple feedforward network
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())  # Output in [0, 1]
        
        self.network = nn.Sequential(*layers)
        
        # Learnable physics parameters
        self.disorder_coeff = nn.Parameter(torch.tensor(4.0))
        self.roughness_coeff = nn.Parameter(torch.tensor(1.5))
        
    def forward(self, x):
        """Simple forward pass"""
        normalized = self.network(x)
        gap = 0.01 + 0.24 * normalized  # Scale to [0.01, 0.25] meV
        return gap
    
    def physics_constraint_loss(self, x, y_pred):
        """
        Fixed physics constraints without tensor shape errors
        """
        # Extract parameters
        disorder = x[:, 2:3]
        roughness = x[:, 3:4]
        robustness = x[:, 5:6]
        
        # 1. Expected functional form loss
        expected_gap = 0.2 * torch.exp(
            -self.disorder_coeff * disorder - 
            self.roughness_coeff * roughness
        )
        expected_gap = expected_gap * (0.8 + 0.4 * robustness)
        form_loss = torch.mean((y_pred - expected_gap) ** 2)
        
        # 2. Monotonicity constraint (SIMPLIFIED - no gradient computations)
        # For a random subset, check if higher disorder generally means lower gap
        n_check = min(100, x.size(0))
        indices = torch.randperm(x.size(0))[:n_check]
        x_check = x[indices]
        y_check = y_pred[indices]
        
        # Sort by disorder
        disorder_vals = x_check[:, 2]
        gap_vals = y_check.squeeze()
        
        # Get sort indices
        _, sort_idx = torch.sort(disorder_vals)
        sorted_gaps = gap_vals[sort_idx]
        
        # Check monotonicity: count how many times gap increases when disorder increases
        gap_diff = sorted_gaps[1:] - sorted_gaps[:-1]
        increasing_count = torch.sum(gap_diff > 0).float()
        total_pairs = len(gap_diff)
        
        # Penalize too many increasing pairs (should be rare)
        monotonicity_loss = increasing_count / total_pairs
        
        # 3. Correlation with robustness (SIMPLIFIED)
        gap_norm = (y_pred - 0.01) / 0.24
        robust_norm = robustness
        
        # Simple covariance calculation
        gap_mean = torch.mean(gap_norm)
        robust_mean = torch.mean(robust_norm)
        covariance = torch.mean((gap_norm - gap_mean) * (robust_norm - robust_mean))
        
        # We want positive correlation
        correlation_loss = torch.relu(-covariance)
        
        # 4. Physical bounds (already enforced but add small penalty)
        bound_loss = torch.mean(torch.relu(0.009 - y_pred)) + torch.mean(torch.relu(y_pred - 0.251))
        
        # Weighted combination
        total_physics_loss = (
            0.5 * form_loss +           # Medium form constraint
            0.8 * monotonicity_loss +   # Medium monotonicity
            0.3 * correlation_loss +    # Medium correlation
            0.1 * bound_loss            # Weak bounds
        )
        
        return total_physics_loss, {
            'form': form_loss.item(),
            'monotonicity': monotonicity_loss.item(),
            'correlation': correlation_loss.item() if hasattr(correlation_loss, 'item') else 0.0,
            'bounds': bound_loss.item()
        }

def create_simple_pinn(input_dim=6, hidden_dims=[128, 64, 32]):
    """Factory function"""
    return SimplePhysicsPINN(input_dim, hidden_dims)
