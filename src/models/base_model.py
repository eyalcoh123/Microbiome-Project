"""
Base model class for microbiome prediction
"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import joblib
import os


class BaseModel(ABC):
    """Abstract base class for all microbiome prediction models"""
    
    def __init__(self, model_name: str, config: Dict[str, Any]):
        """Initialize base model"""
        self.model_name = model_name
        self.config = config
        self.model = None
        self.is_trained = False
        
    @abstractmethod
    def train(self, X_train: pd.DataFrame, y_train: pd.DataFrame, **kwargs) -> None:
        """Train the model"""
        pass
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        pass
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load a trained model"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        self.model = joblib.load(filepath)
        self.is_trained = True
        print(f"Model loaded from {filepath}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the model"""
        return {
            'model_name': self.model_name,
            'is_trained': self.is_trained,
            'config': self.config
        } 