"""
Physics-Informed Neural Network (PINN) for Majorana nanowire gap prediction
Combines original and improved approaches
"""
import torch
import torch.nn as nn
import numpy as np
import os
from datetime import datetime

class PhysicsInformedNN(nn.Module):
    def __init__(self, input_dim=6, hidden_dims=[128, 128, 64], dropout_rate=0.1):
        super().__init__()
        
        # Build network with skip connections for better gradient flow
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.LeakyReLU(0.1))
            if dropout_rate > 0 and i < len(hidden_dims) - 1:  # No dropout before output
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer: predict gap in [0.01, 0.25] meV range
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())  # Output in [0, 1]
        
        self.network = nn.Sequential(*layers)
        
        # Physics parameters (initialized from domain knowledge)
        self.register_buffer('base_gap', torch.tensor(0.2))  # Typical Al gap
        self.disorder_suppression = nn.Parameter(torch.tensor(3.0))  # Δ ∝ exp(-α·disorder)
        self.roughness_suppression = nn.Parameter(torch.tensor(1.5))  # Δ ∝ exp(-β·roughness)
        
    def forward(self, x):
        """
        Forward pass with physics-informed scaling
        x: [batch_size, 6] - fabrication parameters
        Returns: predicted gap in meV [0.01, 0.25]
        """
        # Network predicts normalized gap [0, 1]
        normalized_gap = self.network(x)
        
        # Scale to physical range [0.01, 0.25] meV
        gap = 0.01 + 0.24 * normalized_gap
        
        return gap
    
    def physics_guided_prediction(self, x):
        """
        Alternative: physics-guided prediction using learned parameters
        Useful for validation and understanding
        """
        # Extract parameters
        temperature = x[:, 0]
        thickness = x[:, 1]
        disorder = x[:, 2]
        roughness = x[:, 3]
        magnetic_field = x[:, 4]
        robustness = x[:, 5]
        
        # Physics-based calculation with learned coefficients
        disorder_term = torch.exp(-self.disorder_suppression * disorder)
        roughness_term = torch.exp(-self.roughness_suppression * roughness)
        
        # Magnetic field enhancement (saturates around 2T)
        B_enhancement = 1.0 + 0.1 * torch.clamp(magnetic_field, 0, 2.0)
        
        # Temperature effect (minimal in our range)
        T_suppression = 1.0 - 0.001 * torch.clamp(temperature - 350, 0)
        
        # Calculate gap
        physics_gap = self.base_gap * disorder_term * roughness_term * B_enhancement * T_suppression
        
        # Clip to physical range
        physics_gap = torch.clamp(physics_gap, 0.01, 0.25)
        
        return physics_gap.unsqueeze(1)
    
    def physics_loss(self, x, y_pred, mode='strong'):
        """
        Physics constraints loss function
        mode: 'strong' for training, 'weak' for validation
        """
        batch_size = x.size(0)
        
        # Extract parameters
        disorder = x[:, 2:3]
        roughness = x[:, 3:4]
        robustness = x[:, 5:6]
        
        # 1. MONOTONICITY CONSTRAINT (most important)
        # Gap should decrease with increasing disorder
        disorder.requires_grad = True
        
        # Create input tensor with requires_grad on disorder
        x_with_grad = torch.cat([
            x[:, :2].detach(),  # temperature, thickness
            disorder,
            x[:, 3:].detach()   # roughness, magnetic_field, robustness
        ], dim=1)
        
        # Predict gap with gradient tracking
        gap_grad = self.forward(x_with_grad)
        
        # Compute gradient d(gap)/d(disorder)
        dgap_ddisorder = torch.autograd.grad(
            outputs=gap_grad,
            inputs=disorder,
            grad_outputs=torch.ones_like(gap_grad),
            create_graph=True,
            retain_graph=True,
            allow_unused=True
        )[0]
        
        # Penalty for positive gradients (gap increasing with disorder)
        if dgap_ddisorder is not None:
            # Allow small positive gradients (0.005) for numerical stability
            monotonicity_loss = torch.mean(torch.relu(dgap_ddisorder + 0.005))
        else:
            monotonicity_loss = torch.tensor(0.0, device=x.device)
        
        # 2. PHYSICS-BOUNDED CONSTRAINTS
        # Gap should be in physical range [0.01, 0.25] meV
        lower_bound = torch.relu(0.009 - y_pred)  # Penalty below 0.01
        upper_bound = torch.relu(y_pred - 0.251)  # Penalty above 0.25
        bound_loss = torch.mean(lower_bound + upper_bound)
        
        # 3. ROUGHNESS CONSTRAINT
        # Gap should also decrease with roughness (weaker than disorder)
        roughness.requires_grad = True
        x_rough_grad = torch.cat([
            x[:, :3].detach(),
            roughness,
            x[:, 4:].detach()
        ], dim=1)
        
        gap_rough_grad = self.forward(x_rough_grad)
        dgap_droughness = torch.autograd.grad(
            outputs=gap_rough_grad,
            inputs=roughness,
            grad_outputs=torch.ones_like(gap_rough_grad),
            create_graph=True,
            retain_graph=True,
            allow_unused=True
        )[0]
        
        if dgap_droughness is not None:
            roughness_loss = torch.mean(torch.relu(dgap_droughness + 0.01))
        else:
            roughness_loss = torch.tensor(0.0, device=x.device)
        
        # 4. CORRELATION WITH ROBUSTNESS
        # Higher robustness should correlate with larger gap
        gap_normalized = (y_pred - 0.01) / 0.24  # Back to [0,1]
        robustness_normalized = robustness
        
        # Calculate correlation
        gap_mean = torch.mean(gap_normalized)
        robust_mean = torch.mean(robustness_normalized)
        
        covariance = torch.mean((gap_normalized - gap_mean) * (robustness_normalized - robust_mean))
        gap_std = torch.std(gap_normalized)
        robust_std = torch.std(robustness_normalized)
        
        if gap_std > 1e-6 and robust_std > 1e-6:
            correlation = covariance / (gap_std * robust_std)
            # Want positive correlation (penalize negative)
            correlation_loss = torch.relu(-correlation)
        else:
            correlation_loss = torch.tensor(0.0, device=x.device)
        
        # Weighted loss components
        if mode == 'strong':
            # Strong physics guidance for training
            weights = {
                'monotonicity': 2.0,
                'bounds': 0.5,
                'roughness': 0.3,
                'correlation': 0.2
            }
        else:
            # Weaker for validation
            weights = {
                'monotonicity': 1.0,
                'bounds': 0.1,
                'roughness': 0.1,
                'correlation': 0.05
            }
        
        total_physics_loss = (
            weights['monotonicity'] * monotonicity_loss +
            weights['bounds'] * bound_loss +
            weights['roughness'] * roughness_loss +
            weights['correlation'] * correlation_loss
        )
        
        # Return loss and components for monitoring
        physics_components = {
            'monotonicity': monotonicity_loss.item() if hasattr(monotonicity_loss, 'item') else monotonicity_loss,
            'bounds': bound_loss.item() if hasattr(bound_loss, 'item') else bound_loss,
            'roughness': roughness_loss.item() if hasattr(roughness_loss, 'item') else roughness_loss,
            'correlation': correlation_loss.item() if hasattr(correlation_loss, 'item') else correlation_loss
        }
        
        return total_physics_loss, physics_components
    
    def save(self, path, optimizer=None, epoch=None, metrics=None):
        """Save model checkpoint"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'epoch': epoch,
            'metrics': metrics
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        torch.save(checkpoint, path)
        print(f"✓ Model saved to {path}")
    
    @classmethod
    def load(cls, path, device='cpu'):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=device)
        
        # Create model instance
        model = cls()
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        print(f"✓ Model loaded from {path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        
        if 'metrics' in checkpoint:
            print(f"  Metrics: {checkpoint['metrics']}")
        
        return model

def create_pinn_model(input_dim=6, hidden_dims=[128, 128, 64], dropout_rate=0.1):
    """Factory function to create PINN model"""
    return PhysicsInformedNN(input_dim, hidden_dims, dropout_rate)

def train_pinn_model(model, train_loader, val_loader, epochs=1000, 
                     lr=1e-3, physics_weight=0.3, save_dir='models/saved_models/pinn/'):
    """Training loop for PINN"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, verbose=True
    )
    
    # Create save directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_dir, f'pinn_{timestamp}')
    os.makedirs(save_path, exist_ok=True)
    
    # Training history
    history = {
        'train_loss': [], 'val_loss': [], 'train_r2': [], 'val_r2': [],
        'physics_components': [], 'learning_rate': []
    }
    
    best_val_r2 = -float('inf')
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_losses = []
        train_r2s = []
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            # Forward pass
            y_pred = model(batch_x)
            
            # Data loss (MSE)
            data_loss = torch.mean((y_pred - batch_y.unsqueeze(1)) ** 2)
            
            # Physics loss
            physics_loss, physics_components = model.physics_loss(batch_x, y_pred, mode='strong')
            
            # Total loss
            total_loss = data_loss + physics_weight * physics_loss
            
            # Backward pass
            optimizer.zero_grad()
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Calculate R² for this batch
            with torch.no_grad():
                ss_res = torch.sum((batch_y.unsqueeze(1) - y_pred) ** 2)
                ss_tot = torch.sum((batch_y.unsqueeze(1) - torch.mean(batch_y.unsqueeze(1))) ** 2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            
            train_losses.append(total_loss.item())
            train_r2s.append(r2.item())
        
        # Validation phase
        model.eval()
        val_losses = []
        val_r2s = []
        val_physics_components = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                
                y_pred = model(batch_x)
                
                # Validation loss (data only, weak physics)
                data_loss = torch.mean((y_pred - batch_y.unsqueeze(1)) ** 2)
                physics_loss, physics_components = model.physics_loss(batch_x, y_pred, mode='weak')
                total_loss = data_loss + 0.1 * physics_weight * physics_loss
                
                # R² calculation
                ss_res = torch.sum((batch_y.unsqueeze(1) - y_pred) ** 2)
                ss_tot = torch.sum((batch_y.unsqueeze(1) - torch.mean(batch_y.unsqueeze(1))) ** 2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
                
                val_losses.append(total_loss.item())
                val_r2s.append(r2.item())
                val_physics_components.append(physics_components)
        
        # Calculate epoch statistics
        avg_train_loss = np.mean(train_losses)
        avg_train_r2 = np.mean(train_r2s)
        avg_val_loss = np.mean(val_losses)
        avg_val_r2 = np.mean(val_r2s)
        
        # Update learning rate scheduler
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save to history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_r2'].append(avg_train_r2)
        history['val_r2'].append(avg_val_r2)
        history['physics_components'].append(val_physics_components)
        history['learning_rate'].append(current_lr)
        
        # Print progress
        if epoch % 10 == 0:
            print(f"Epoch {epoch:4d}/{epochs}: "
                  f"Train Loss: {avg_train_loss:.6f}, Train R²: {avg_train_r2:.4f}, "
                  f"Val Loss: {avg_val_loss:.6f}, Val R²: {avg_val_r2:.4f}, "
                  f"LR: {current_lr:.2e}")
        
        # Save best model
        if avg_val_r2 > best_val_r2:
            best_val_r2 = avg_val_r2
            model.save(
                os.path.join(save_path, 'best_model.pt'),
                optimizer=optimizer,
                epoch=epoch,
                metrics={'val_r2': best_val_r2, 'val_loss': avg_val_loss}
            )
        
        # Early stopping check
        if epoch > 50 and avg_val_r2 < 0.1:
            print(f"Early stopping at epoch {epoch}: R² too low ({avg_val_r2:.4f})")
            break
    
    # Save final model
    model.save(
        os.path.join(save_path, 'final_model.pt'),
        optimizer=optimizer,
        epoch=epochs,
        metrics={'val_r2': avg_val_r2, 'val_loss': avg_val_loss}
    )
    
    # Save training history
    history_path = os.path.join(save_path, 'training_history.npz')
    np.savez(history_path, **history)
    print(f"✓ Training history saved to {history_path}")
    
    return model, history, save_path
