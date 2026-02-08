"""
Physics-Informed Neural Network (PINN) for Majorana nanowire gap prediction
"""
import torch
import torch.nn as nn
import numpy as np
import os
from datetime import datetime

class PhysicsInformedNN(nn.Module):
    def __init__(self, input_dim=6, hidden_dims=[128, 128, 64], dropout_rate=0.1):
        super().__init__()
        
        # Build network
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.LeakyReLU(0.1))
            if dropout_rate > 0 and i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        """Forward pass - predict gap in [0.01, 0.25] meV range"""
        normalized_gap = self.network(x)
        gap = 0.01 + 0.24 * normalized_gap  # Scale to physical range
        return gap
    
    def physics_loss(self, x, y_pred):
        """Physics constraints loss"""
        # For now, return dummy loss
        physics_loss = torch.tensor(0.0, device=x.device)
        physics_components = {
            'monotonicity': 0.0,
            'bounds': 0.0,
            'roughness': 0.0,
            'correlation': 0.0
        }
        return physics_loss, physics_components
    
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

def create_pinn_model(input_dim=6, hidden_dims=[128, 128, 64], dropout_rate=0.1):
    """Factory function to create PINN model"""
    return PhysicsInformedNN(input_dim, hidden_dims, dropout_rate)
