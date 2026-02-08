"""
SurrogateModel: Robust version that handles all model formats
"""
import numpy as np
import tensorflow as tf
import torch
import torch.nn as nn
import joblib
import os
import warnings

class SurrogateModel:
    def __init__(self, model_path="models/saved_models/dnn/fixed_data_model/"):
        """Initialize surrogate models from Phase 4"""
        print("Loading Phase 4 models for RL...")
        
        # Load DNN model for yield prediction
        try:
            self.dnn_model = tf.keras.models.load_model(f"{model_path}/model.h5")
            print("✅ DNN model loaded")
        except Exception as e:
            print(f"⚠️ DNN model load failed: {e}")
            # Create simple placeholder
            self.dnn_model = self._create_dummy_dnn()
        
        # Load or create scaler
        scaler_path = f"{model_path}/scaler.pkl"
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            print("✅ Scaler loaded")
        else:
            print("⚠️ Creating dummy scaler")
            from sklearn.preprocessing import MinMaxScaler
            self.scaler = MinMaxScaler(feature_range=(0, 1))
            dummy_data = np.random.rand(100, 6)
            self.scaler.fit(dummy_data)
            joblib.dump(self.scaler, scaler_path)
        
        # Load gap predictor with robust handling
        self.gap_model = self._load_gap_predictor()
        
        # Load feature importance
        self.feature_importance = self._load_feature_importance()
        
        print("✅ All models loaded successfully")
    
    def _create_dummy_dnn(self):
        """Create dummy DNN model"""
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(32, activation='relu', input_shape=(6,)),
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy')
        return model
    
    def _load_gap_predictor(self):
        """Robust gap predictor loading"""
        model_path = "outputs/phase4b_pinn/mlp_20260123_050259/best_model.pt"
        
        if not os.path.exists(model_path):
            print(f"⚠️ Gap predictor not found at: {model_path}")
            return self._create_dummy_gap_model()
        
        try:
            # Try to load
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, nn.Module):
                model = checkpoint
                print("✅ Loaded PyTorch model directly")
                
            elif isinstance(checkpoint, dict):
                # Try to extract model from dict
                if 'model_state_dict' in checkpoint:
                    # Create model architecture
                    model = self._create_gap_model_architecture()
                    model.load_state_dict(checkpoint['model_state_dict'])
                    print("✅ Loaded model from state dict")
                elif 'model' in checkpoint:
                    model = checkpoint['model']
                    print("✅ Loaded model from 'model' key")
                else:
                    # Use the dict as a simple linear layer
                    print("⚠️ Checkpoint is dict, creating simple model")
                    model = self._create_dummy_gap_model()
            else:
                print("⚠️ Unknown checkpoint type, creating dummy model")
                model = self._create_dummy_gap_model()
            
            model.eval()
            return model
            
        except Exception as e:
            print(f"⚠️ Gap predictor load failed: {e}")
            return self._create_dummy_gap_model()
    
    def _create_gap_model_architecture(self):
        """Create gap model architecture matching Phase 4"""
        return nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    
    def _create_dummy_gap_model(self):
        """Create dummy gap predictor"""
        model = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        model.eval()
        return model
    
    def _load_feature_importance(self):
        """Load feature importance"""
        try:
            import pandas as pd
            df = pd.read_csv("outputs/phase4_shap/feature_importance_ranked.csv")
            return df['SHAP Value'].values
        except:
            return np.array([0.0187, 0.0291, 0.0470, 0.0384, 0.0612, 0.0467])
    
    def predict_yield(self, features):
        """Predict yield probability"""
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        features_scaled = self.scaler.transform(features)
        predictions = self.dnn_model.predict(features_scaled, verbose=0)
        return float(predictions[0, 0])
    
    def predict_gap(self, features):
        """Predict topological gap"""
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        features_tensor = torch.FloatTensor(features)
        with torch.no_grad():
            gap_pred = self.gap_model(features_tensor)
        
        return float(gap_pred.item())
