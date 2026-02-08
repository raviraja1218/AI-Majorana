"""
Load Phase 4-5 models and datasets for dashboard.
"""
import pickle
import h5py
import torch
import tensorflow as tf
import numpy as np
import pandas as pd

class DataLoader:
    def __init__(self):
        self.models = {}
        self.datasets = {}
        
    def load_dnn_model(self):
        """Load Phase 4 DNN model (AUC=0.9972)"""
        try:
            model = tf.keras.models.load_model('models/saved_models/dnn/fixed_data_model/model.h5')
            self.models['dnn'] = model
            print("✓ DNN model loaded (AUC=0.9972)")
            return model
        except Exception as e:
            print(f"✗ Error loading DNN: {e}")
            return None
    
    def load_gap_predictor(self):
        """Load Phase 4 gap predictor (R²=0.9730)"""
        try:
            model = torch.load('outputs/phase4b_pinn/mlp_20260123_050259/best_model.pt')
            model.eval()
            self.models['gap_predictor'] = model
            print("✓ Gap predictor loaded (R²=0.9730)")
            return model
        except Exception as e:
            print(f"✗ Error loading gap predictor: {e}")
            return None
    
    def load_shap_values(self):
        """Load Phase 4 SHAP importance"""
        try:
            shap_df = pd.read_csv('outputs/phase4_shap/feature_importance_ranked.csv')
            self.datasets['shap'] = shap_df
            print("✓ SHAP values loaded")
            return shap_df
        except Exception as e:
            print(f"✗ Error loading SHAP: {e}")
            return None
    
    def load_design_space(self):
        """Load Phase 5 design space (50k samples)"""
        try:
            with h5py.File('data/Phase5_RL_Dataset/rl_training_data.h5', 'r') as f:
                design_data = {
                    'parameters': f['parameters'][:],
                    'yields': f['yields'][:],
                    'gaps': f['gaps'][:]
                }
            self.datasets['design_space'] = design_data
            print("✓ Design space loaded (50k samples)")
            return design_data
        except Exception as e:
            print(f"✗ Error loading design space: {e}")
            return None
    
    def load_optimized_parameters(self):
        """Load Phase 5 optimized parameters"""
        try:
            optimized = pd.read_csv('outputs/phase5_tables/table8_optimized_parameters.csv')
            self.datasets['optimized'] = optimized
            print("✓ Optimized parameters loaded")
            return optimized
        except Exception as e:
            print(f"✗ Error loading optimized parameters: {e}")
            return None

# Initialize global data loader
data_loader = DataLoader()
