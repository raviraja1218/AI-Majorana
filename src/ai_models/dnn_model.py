"""
DNN Baseline Model for Yield Prediction
Deep Neural Network for topological feature classification
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

class DNNModel:
    """Deep Neural Network for yield prediction"""
    
    def __init__(self, input_shape: int = 6, model_name: str = "dnn_baseline"):
        self.input_shape = input_shape
        self.model_name = model_name
        self.model = None
        self.history = None
        self.metrics = {}
        
    def build_model(self, dropout_rate: float = 0.3, 
                   l2_reg: float = 1e-4) -> models.Model:
        """
        Build DNN architecture
        
        Args:
            dropout_rate: Dropout rate for regularization
            l2_reg: L2 regularization strength
        
        Returns:
            Compiled Keras model
        """
        # Input layer
        inputs = layers.Input(shape=(self.input_shape,))
        
        # Hidden layers with batch normalization and dropout
        x = layers.Dense(256, activation='relu', 
                        kernel_regularizer=regularizers.l2(l2_reg))(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout_rate)(x)
        
        x = layers.Dense(128, activation='relu',
                        kernel_regularizer=regularizers.l2(l2_reg))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout_rate)(x)
        
        x = layers.Dense(64, activation='relu',
                        kernel_regularizer=regularizers.l2(l2_reg/2))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout_rate * 0.66)(x)
        
        # Output layer (binary classification)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        
        # Create model
        model = models.Model(inputs=inputs, outputs=outputs, name=self.model_name)
        
        # Compile model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')
            ]
        )
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_val, y_val,
             epochs: int = 100, batch_size: int = 32,
             callbacks: list = None) -> dict:
        """
        Train the DNN model
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            epochs: Maximum training epochs
            batch_size: Batch size
            callbacks: List of Keras callbacks
        
        Returns:
            Training history
        """
        # Build model if not already built
        if self.model is None:
            self.build_model()
        
        # Default callbacks
        if callbacks is None:
            callbacks = self._get_default_callbacks()
        
        print(f"Training DNN model: {self.model_name}")
        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        print(f"Positive samples: {np.sum(y_train)}/{len(y_train)} "
              f"({np.mean(y_train)*100:.1f}%)")
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history.history
    
    def _get_default_callbacks(self) -> list:
        """Get default training callbacks"""
        # Create output directory
        model_dir = f"models/saved_models/dnn/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(model_dir, exist_ok=True)
        
        callbacks = [
            # Early stopping
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            # Learning rate reduction
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            ),
            # Model checkpoint
            ModelCheckpoint(
                filepath=os.path.join(model_dir, 'best_model.h5'),
                monitor='val_auc',
                mode='max',
                save_best_only=True,
                verbose=1
            ),
            # CSV logger
            tf.keras.callbacks.CSVLogger(
                filename=os.path.join(model_dir, 'training_log.csv')
            )
        ]
        
        return callbacks
    
    def evaluate(self, X_test, y_test) -> dict:
        """
        Evaluate model on test set
        
        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        print(f"Evaluating on test set: {len(X_test)} samples")
        
        # Get predictions
        y_pred_prob = self.model.predict(X_test, verbose=0).flatten()
        y_pred = (y_pred_prob > 0.5).astype(int)
        
        # Calculate metrics
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, 
            f1_score, roc_auc_score, confusion_matrix,
            classification_report
        )
        
        # Handle edge cases for small datasets
        unique_classes = np.unique(y_test)
        if len(unique_classes) < 2:
            print(f"Warning: Only one class present in test set ({unique_classes[0]})")
            # Return basic metrics without AUC
            self.metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': 0.0 if len(np.unique(y_pred)) < 2 else precision_score(y_test, y_pred, zero_division=0),
                'recall': 0.0 if len(np.unique(y_pred)) < 2 else recall_score(y_test, y_pred, zero_division=0),
                'f1': 0.0,
                'auc': 0.5,  # Neutral value for single class
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                'classification_report': classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            }
        else:
            # Normal case with both classes present
            self.metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1': f1_score(y_test, y_pred, zero_division=0),
                'auc': roc_auc_score(y_test, y_pred_prob),
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                'classification_report': classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            }
        
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'auc': roc_auc_score(y_test, y_pred_prob),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        # Print results
        print("\n" + "=" * 50)
        print("DNN MODEL EVALUATION")
        print("=" * 50)
        for metric, value in self.metrics.items():
            if metric not in ['confusion_matrix', 'classification_report']:
                print(f"{metric.capitalize()}: {value:.4f}")
        
        print(f"\nConfusion Matrix:")
        cm = self.metrics['confusion_matrix']
        print(f"  TN: {cm[0][0]}, FP: {cm[0][1]}")
        print(f"  FN: {cm[1][0]}, TP: {cm[1][1]}")
        
        return self.metrics
    
    def save_model(self, directory: str = None):
        """Save model and metrics"""
        if directory is None:
            directory = f"models/saved_models/dnn/{self.model_name}"
        
        os.makedirs(directory, exist_ok=True)
        
        # Save model
        model_path = os.path.join(directory, 'model.h5')
        self.model.save(model_path)
        
        # Save metrics
        metrics_path = os.path.join(directory, 'metrics.json')
        with open(metrics_path, 'w') as f:
            # Convert any numpy types to Python native
                import numpy as np
                def convert(obj):
                    if isinstance(obj, np.integer):
                        return int(obj)
                    elif isinstance(obj, np.floating):
                        return float(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, dict):
                        return {k: convert(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [convert(item) for item in obj]
                    else:
                        return obj
                
                json.dump(convert(self.metrics), f, indent=2)
        
        # Save architecture summary
        summary_path = os.path.join(directory, 'architecture.txt')
        with open(summary_path, 'w') as f:
            self.model.summary(print_fn=lambda x: f.write(x + '\n'))
        
        # Save training history
        if self.history:
            history_path = os.path.join(directory, 'training_history.json')
            with open(history_path, 'w') as f:
                # Convert numpy arrays and float32 to Python native types
                history_dict = {}
                for key, value in self.history.history.items():
                    if hasattr(value, 'tolist'):
                        history_dict[key] = value.tolist()
                    else:
                        history_dict[key] = [float(v) for v in value]
                json.dump(history_dict, f, indent=2)
        
        print(f"Model saved to {directory}")
    
    def load_model(self, directory: str):
        """Load saved model"""
        model_path = os.path.join(directory, 'model.h5')
        if os.path.exists(model_path):
            self.model = tf.keras.models.load_model(model_path)
            print(f"Loaded model from {model_path}")
            
            # Try to load metrics
            metrics_path = os.path.join(directory, 'metrics.json')
            if os.path.exists(metrics_path):
                with open(metrics_path, 'r') as f:
                    self.metrics = json.load(f)
            
            return True
        else:
            print(f"Model not found at {model_path}")
            return False
    
    def plot_training_history(self, save_path: str = None):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        history = self.history.history
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot loss
        axes[0, 0].plot(history['loss'], label='Training Loss')
        axes[0, 0].plot(history['val_loss'], label='Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot accuracy
        axes[0, 1].plot(history['accuracy'], label='Training Accuracy')
        axes[0, 1].plot(history['val_accuracy'], label='Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot AUC
        axes[1, 0].plot(history['auc'], label='Training AUC')
        axes[1, 0].plot(history['val_auc'], label='Validation AUC')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('AUC')
        axes[1, 0].set_title('Training and Validation AUC')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot learning rate
        if 'lr' in history:
            axes[1, 1].plot(history['lr'], label='Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_title('Learning Rate Schedule')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            # Plot precision and recall instead
            if 'precision' in history and 'val_precision' in history:
                axes[1, 1].plot(history['precision'], label='Training Precision')
                axes[1, 1].plot(history['val_precision'], label='Validation Precision')
                axes[1, 1].plot(history['recall'], label='Training Recall', linestyle='--')
                axes[1, 1].plot(history['val_recall'], label='Validation Recall', linestyle='--')
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('Score')
                axes[1, 1].set_title('Precision and Recall')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training plot saved to {save_path}")
        
        plt.show()

# Quick test function
def test_dnn():
    """Test DNN model with synthetic data"""
    print("Testing DNN Model...")
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 1000
    n_features = 6
    
    X = np.random.randn(n_samples, n_features)
    y = (np.random.rand(n_samples) > 0.3).astype(int)  # 70% positive
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    # Create and train model
    dnn = DNNModel(input_shape=n_features, model_name="dnn_test")
    dnn.build_model()
    
    # Train for a few epochs
    history = dnn.train(X_train, y_train, X_val, y_val, epochs=10, batch_size=32)
    
    # Evaluate
    metrics = dnn.evaluate(X_test, y_test)
    
    # Plot training history
    dnn.plot_training_history('outputs/phase4_model_training/training_curves/dnn_test.png')
    
    # Save model
    dnn.save_model('models/saved_models/dnn/test_model')
    
    print("\nDNN test completed successfully!")
    return metrics

if __name__ == "__main__":
    test_dnn()
