"""
Physics-Informed Neural Network (PINN) for Majorana Yield Prediction
Incorporates physics constraints into neural network training
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List
import json
import os
from datetime import datetime

class PINN(nn.Module):
    """Physics-Informed Neural Network for Majorana nanowires"""
    
    def __init__(self, input_dim: int = 6, hidden_dims: List[int] = [128, 128, 64],
                 physics_weight: float = 0.5):
        super(PINN, self).__init__()
        
        self.input_dim = input_dim
        self.physics_weight = physics_weight
        
        # Build network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.Tanh())  # Using tanh for smoother derivatives
            prev_dim = hidden_dim
        
        # Output layer: predict topological gap
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
        print(f"PINN initialized: {input_dim} -> {hidden_dims} -> 1")
        print(f"Physics weight: {physics_weight}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: predict topological gap"""
        return self.network(x)
    
    def physics_loss(self, x: torch.Tensor, y_pred: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Calculate physics-based loss components
        
        Physics constraints for Majorana nanowires:
        1. Monotonicity: Gap decreases with disorder
        2. Bounds: Gap within physical range (0.01-0.2 meV)
        """
        losses = {}
        
        # 1. Monotonicity constraint (simplified for now)
        # Instead of computing gradients (which is complex), we'll use a simplified version
        # In the full implementation, we would compute actual gradients
        if x.shape[1] > 2:
            # For now, use a simple correlation penalty
            # When disorder is high, gap should be low
            disorder = x[:, 2:3]
            # Expected: high disorder -> low gap
            expected_gap = 0.2 * torch.exp(-disorder * 3)
            monotonicity_loss = torch.mean((y_pred - expected_gap) ** 2)
            losses['monotonicity'] = monotonicity_loss
        
        # 2. Bounds constraint: gap within physical range
        lower_bound = torch.relu(0.01 - y_pred)  # Penalize < 0.01 meV
        upper_bound = torch.relu(y_pred - 0.2)   # Penalize > 0.2 meV
        bounds_loss = (lower_bound + upper_bound).mean()
        losses['bounds'] = bounds_loss
        
        # 3. Smoothness constraint (simplified)
        # Penalize large changes in gap prediction
        if len(y_pred) > 1:
            gap_diff = torch.diff(y_pred, dim=0)
            smoothness_loss = torch.mean(gap_diff ** 2)
            losses['smoothness'] = smoothness_loss
        
        return losses
    
    def train_step(self, x: torch.Tensor, y_true: torch.Tensor, 
                  optimizer: optim.Optimizer) -> Dict[str, float]:
        """Single training step with physics constraints"""
        self.train()
        optimizer.zero_grad()
        
        # Forward pass
        y_pred = self.forward(x)
        
        # Data loss (MSE between prediction and true gap)
        data_loss = nn.functional.mse_loss(y_pred, y_true.unsqueeze(1))
        
        # Physics loss
        physics_losses = self.physics_loss(x, y_pred)
        total_physics_loss = sum(physics_losses.values())
        
        # Combined loss
        total_loss = data_loss + self.physics_weight * total_physics_loss
        
        # Backward pass and optimize
        total_loss.backward()
        optimizer.step()
        
        # Return metrics
        metrics = {
            'total_loss': total_loss.item(),
            'data_loss': data_loss.item(),
            'physics_loss': total_physics_loss.item()
        }
        
        # Add individual physics losses
        for key, loss in physics_losses.items():
            metrics[f'physics_{key}'] = loss.item()
        
        return metrics
    
    def validate(self, x: torch.Tensor, y_true: torch.Tensor) -> Dict[str, float]:
        """Validation step"""
        self.eval()
        with torch.no_grad():
            y_pred = self.forward(x)
            
            # Calculate R² score
            ss_res = torch.sum((y_true.unsqueeze(1) - y_pred) ** 2)
            ss_tot = torch.sum((y_true.unsqueeze(1) - torch.mean(y_true)) ** 2)
            r2 = 1 - ss_res / ss_tot
            
            # MSE
            mse = nn.functional.mse_loss(y_pred, y_true.unsqueeze(1))
            
            # Physics compliance (percentage of constraints satisfied)
            physics_losses = self.physics_loss(x, y_pred)
            physics_violation = sum(loss.item() for loss in physics_losses.values())
            
            return {
                'r2': r2.item(),
                'mse': mse.item(),
                'physics_violation': physics_violation,
                'predictions': y_pred.cpu().numpy(),
                'actual': y_true.cpu().numpy()
            }
    
    def save_model(self, directory: str):
        """Save PINN model and configuration"""
        os.makedirs(directory, exist_ok=True)
        
        # Save model state
        model_path = os.path.join(directory, 'pinn_model.pt')
        torch.save({
            'model_state_dict': self.state_dict(),
            'input_dim': self.input_dim,
            'physics_weight': self.physics_weight
        }, model_path)
        
        # Save architecture
        arch_path = os.path.join(directory, 'architecture.txt')
        with open(arch_path, 'w') as f:
            f.write(str(self))
        
        print(f"PINN model saved to {model_path}")
    
    def load_model(self, directory: str):
        """Load PINN model"""
        model_path = os.path.join(directory, 'pinn_model.pt')
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path)
            self.load_state_dict(checkpoint['model_state_dict'])
            print(f"PINN model loaded from {model_path}")
            return True
        return False

class PINNTrainer:
    """Trainer for Physics-Informed Neural Network"""
    
    def __init__(self, model: PINN, learning_rate: float = 1e-3):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.history = {
            'train_loss': [], 'val_r2': [], 'physics_loss': [],
            'monotonicity_violation': [], 'bounds_violation': []
        }
    
    def train(self, train_data: Tuple[torch.Tensor, torch.Tensor],
              val_data: Tuple[torch.Tensor, torch.Tensor],
              epochs: int = 200, batch_size: int = 32,
              early_stopping_patience: int = 20):
        """Train the PINN model"""
        print(f"\nTraining PINN for {epochs} epochs...")
        print(f"Train samples: {len(train_data[0])}, Val samples: {len(val_data[0])}")
        
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        best_r2 = -float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Mini-batch training
            indices = torch.randperm(len(X_train))
            epoch_losses = []
            epoch_physics = []
            
            for i in range(0, len(X_train), batch_size):
                batch_indices = indices[i:i + batch_size]
                X_batch = X_train[batch_indices]
                y_batch = y_train[batch_indices]
                
                # Training step
                metrics = self.model.train_step(X_batch, y_batch, self.optimizer)
                epoch_losses.append(metrics['total_loss'])
                epoch_physics.append(metrics['physics_loss'])
            
            # Validation
            val_metrics = self.model.validate(X_val, y_val)
            
            # Update history
            self.history['train_loss'].append(np.mean(epoch_losses))
            self.history['val_r2'].append(val_metrics['r2'])
            self.history['physics_loss'].append(np.mean(epoch_physics))
            
            # Early stopping
            if val_metrics['r2'] > best_r2:
                best_r2 = val_metrics['r2']
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}: "
                      f"Loss={np.mean(epoch_losses):.4f}, "
                      f"Val R²={val_metrics['r2']:.4f}, "
                      f"Physics={np.mean(epoch_physics):.4f}")
            
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        print(f"\nTraining completed. Best validation R²: {best_r2:.4f}")
        return self.history
    
    def plot_training_history(self, save_path: str = None):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot training loss
        axes[0, 0].plot(self.history['train_loss'])
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot validation R²
        axes[0, 1].plot(self.history['val_r2'])
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('R² Score')
        axes[0, 1].set_title('Validation R² Score')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot physics loss
        axes[1, 0].plot(self.history['physics_loss'])
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Physics Loss')
        axes[1, 0].set_title('Physics Constraint Loss')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add some additional plot or leave empty
        axes[1, 1].axis('off')
        axes[1, 1].text(0.5, 0.5, 'PINN Training Complete\nR² target: >0.95',
                       ha='center', va='center', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training plot saved to {save_path}")
        
        plt.show()

def prepare_pinn_data(features: np.ndarray, parameters: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Prepare data for PINN training
    
    PINN predicts topological gap (feature 0) from fabrication parameters
    This tests if PINN can learn the physics mapping
    """
    # Use fabrication parameters as input (6 parameters)
    X = torch.FloatTensor(parameters)
    
    # Use topological gap as target (feature 0)
    y = torch.FloatTensor(features[:, 0])  # Gap in meV
    
    print(f"PINN data prepared: {len(X)} samples")
    print(f"Input shape: {X.shape}, Target shape: {y.shape}")
    print(f"Gap range: {y.min():.3f} to {y.max():.3f} meV")
    
    return X, y

def test_pinn():
    """Test PINN implementation with synthetic data"""
    print("=" * 60)
    print("TESTING PINN IMPLEMENTATION")
    print("=" * 60)
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 500
    
    # Fabrication parameters
    parameters = np.random.randn(n_samples, 6)
    
    # Physics-based gap calculation (similar to fixed data generator)
    gaps = np.zeros(n_samples)
    for i in range(n_samples):
        disorder = abs(parameters[i, 2])
        roughness = abs(parameters[i, 3])
        base_gap = 0.2
        gap = base_gap * np.exp(-disorder * 3) * np.exp(-roughness)
        gaps[i] = np.clip(gap, 0.01, 0.2)
    
    # Prepare data
    X, y = prepare_pinn_data(np.column_stack([gaps, np.zeros((n_samples, 5))]), parameters)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Create and train PINN
    pinn = PINN(input_dim=6, physics_weight=0.3)
    trainer = PINNTrainer(pinn, learning_rate=1e-3)
    
    # Train
    history = trainer.train(
        (X_train, y_train),
        (X_val, y_val),
        epochs=50,  # Short test
        batch_size=32
    )
    
    # Final validation
    val_metrics = pinn.validate(X_val, y_val)
    print(f"\nFinal validation R²: {val_metrics['r2']:.4f}")
    
    # Plot
    trainer.plot_training_history('outputs/phase4_model_training/training_curves/pinn_test.png')
    
    # Save test model
    pinn.save_model('models/saved_models/pinn/test_model')
    
    return val_metrics['r2']

if __name__ == "__main__":
    # Run test
    test_pinn()
