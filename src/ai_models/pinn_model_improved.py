"""
Improved Physics-Informed Neural Network (PINN) with stronger physics constraints
"""
import torch
import torch.nn as nn
import numpy as np

class ImprovedPhysicsInformedNN(nn.Module):
    def __init__(self, input_dim=6, hidden_dims=[128, 128, 64], dropout_rate=0.1):
        super().__init__()
        
        # Build network with skip connections
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.LeakyReLU(0.1))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())  # Output in [0, 1], will scale to gap range
        
        self.network = nn.Sequential(*layers)
        
        # Physics knowledge parameters (learned from data)
        self.disorder_coeff = nn.Parameter(torch.tensor(3.0))  # Δ ∝ exp(-α·disorder)
        self.roughness_coeff = nn.Parameter(torch.tensor(1.5))  # Δ ∝ exp(-β·roughness)
        
    def forward(self, x):
        # x: [batch_size, 6] where features are:
        # 0: temperature, 1: thickness, 2: disorder, 
        # 3: roughness, 4: magnetic field, 5: robustness
        
        # Scale output from [0,1] to gap range [0.01, 0.25] meV
        raw_output = self.network(x)
        gap = 0.01 + 0.24 * raw_output  # Scale to physical range
        
        return gap
    
    def physics_loss(self, x, y_pred):
        """
        Stronger physics constraints:
        1. Monotonicity: gap decreases with disorder
        2. Known functional form: Δ ∝ exp(-α·disorder - β·roughness)
        3. Bounds: 0.01 ≤ Δ ≤ 0.25 meV
        4. Smoothness: small second derivatives
        5. Correlation with robustness
        """
        batch_size = x.size(0)
        
        # 1. Monotonicity constraint (strong penalty)
        # Compute gradient of gap w.r.t disorder
        disorder = x[:, 2:3]  # Shape: [batch_size, 1]
        disorder.requires_grad = True
        
        # Recompute prediction with disorder gradient
        gap_from_disorder = self.forward(torch.cat([x[:, :2], disorder, x[:, 3:]], dim=1))
        
        # Gradient: d(gap)/d(disorder) should be ≤ 0
        dgap_ddisorder = torch.autograd.grad(
            gap_from_disorder, disorder,
            grad_outputs=torch.ones_like(gap_from_disorder),
            create_graph=True,
            retain_graph=True,
            allow_unused=True
        )[0]
        
        # Strong penalty for positive gradients
        monotonicity_loss = torch.mean(torch.relu(dgap_ddisorder + 0.01))  # Allow small positive
        
        # 2. Functional form constraint (weak guidance)
        # Expected gap form: Δ ≈ 0.2 * exp(-α·disorder - β·roughness)
        expected_gap = 0.2 * torch.exp(
            -self.disorder_coeff * x[:, 2] - 
            self.roughness_coeff * x[:, 3]
        ).unsqueeze(1)
        
        form_loss = torch.mean((y_pred - expected_gap) ** 2)
        
        # 3. Bounds constraint (already enforced by sigmoid scaling, but add penalty)
        lower_bound_loss = torch.mean(torch.relu(0.005 - y_pred))  # Below 0.01 meV
        upper_bound_loss = torch.mean(torch.relu(y_pred - 0.26))   # Above 0.25 meV
        bounds_loss = lower_bound_loss + upper_bound_loss
        
        # 4. Smoothness constraint (small second derivatives)
        # Compute gradient w.r.t all inputs
        x_all = x.clone().detach().requires_grad_(True)
        gap_all = self.forward(x_all)
        
        # First gradients
        grad_first = torch.autograd.grad(
            gap_all, x_all,
            grad_outputs=torch.ones_like(gap_all),
            create_graph=True,
            retain_graph=True,
            allow_unused=True
        )[0]
        
        # Second gradients (curvature)
        smoothness_loss = torch.tensor(0.0)
        if grad_first is not None:
            for i in range(x_all.size(1)):
                grad_second = torch.autograd.grad(
                    grad_first[:, i], x_all,
                    grad_outputs=torch.ones_like(grad_first[:, i]),
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                if grad_second is not None:
                    smoothness_loss += torch.mean(grad_second ** 2)
        
        # 5. Correlation with robustness (gap should correlate with robustness)
        robustness = x[:, 5:6]
        gap_mean = torch.mean(y_pred)
        robust_mean = torch.mean(robustness)
        
        covariance = torch.mean((y_pred - gap_mean) * (robustness - robust_mean))
        gap_std = torch.std(y_pred)
        robust_std = torch.std(robustness)
        
        if gap_std > 1e-6 and robust_std > 1e-6:
            correlation = covariance / (gap_std * robust_std)
            # Want positive correlation
            correlation_loss = torch.relu(-correlation)
        else:
            correlation_loss = torch.tensor(0.0)
        
        # Weighted combination
        physics_loss = (
            1.0 * monotonicity_loss +      # Strong monotonicity
            0.1 * form_loss +              # Weak form guidance
            0.5 * bounds_loss +            # Medium bounds
            0.01 * smoothness_loss +       # Weak smoothness
            0.2 * correlation_loss         # Medium correlation
        )
        
        return physics_loss, {
            'monotonicity': monotonicity_loss.item(),
            'form': form_loss.item(),
            'bounds': bounds_loss.item(),
            'smoothness': smoothness_loss.item() if isinstance(smoothness_loss, torch.Tensor) else smoothness_loss,
            'correlation': correlation_loss.item()
        }
    
    def train_step(self, x, y_true, optimizer, physics_weight=0.3):
        """Training step with physics constraints"""
        self.train()
        optimizer.zero_grad()
        
        # Forward pass
        y_pred = self.forward(x)
        
        # Data loss (MSE)
        data_loss = torch.mean((y_pred - y_true.unsqueeze(1)) ** 2)
        
        # Physics loss
        physics_loss, physics_components = self.physics_loss(x, y_pred)
        
        # Total loss
        total_loss = data_loss + physics_weight * physics_loss
        
        # Backward pass
        total_loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Calculate R² for monitoring
        with torch.no_grad():
            ss_res = torch.sum((y_true.unsqueeze(1) - y_pred) ** 2)
            ss_tot = torch.sum((y_true.unsqueeze(1) - torch.mean(y_true.unsqueeze(1))) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        return {
            'total_loss': total_loss.item(),
            'data_loss': data_loss.item(),
            'physics_loss': physics_loss.item(),
            'r2': r2.item(),
            'physics_components': physics_components
        }
    
    def validate(self, x, y_true):
        """Validation step"""
        self.eval()
        with torch.no_grad():
            y_pred = self.forward(x)
            
            # MSE
            mse = torch.mean((y_pred - y_true.unsqueeze(1)) ** 2)
            
            # R²
            ss_res = torch.sum((y_true.unsqueeze(1) - y_pred) ** 2)
            ss_tot = torch.sum((y_true.unsqueeze(1) - torch.mean(y_true.unsqueeze(1))) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            
            # Physics constraint satisfaction
            physics_loss, physics_components = self.physics_loss(x, y_pred)
            
            # MAE
            mae = torch.mean(torch.abs(y_pred - y_true.unsqueeze(1)))
            
        return {
            'mse': mse.item(),
            'r2': r2.item(),
            'mae': mae.item(),
            'physics_loss': physics_loss.item(),
            'physics_components': physics_components
        }
