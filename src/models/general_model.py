"""
General model for microbiome prediction using all parameters
"""

import pandas as pd
import numpy as np
from typing import Dict, Any
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor

from .base_model import BaseModel


class GeneralModel(BaseModel):
    """General model that considers all parameters equally"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize general model"""
        super().__init__("GeneralModel", config)
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the underlying model based on configuration"""
        model_type = self.config['models']['general']['type']
        params = self.config['models']['general']['params']
        
        if model_type == 'xgboost':
            # Use XGBoost for multi-output regression
            base_model = xgb.XGBRegressor(**params)
            self.model = MultiOutputRegressor(base_model)
        elif model_type == 'random_forest':
            # Use Random Forest for multi-output regression
            base_model = RandomForestRegressor(**params)
            self.model = MultiOutputRegressor(base_model)
        elif model_type == 'linear':
            # Use Linear Regression for multi-output regression
            base_model = LinearRegression(**params)
            self.model = MultiOutputRegressor(base_model)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def train(self, X_train: pd.DataFrame, y_train: pd.DataFrame, **kwargs) -> None:
        """Train the general model"""
        print(f"Training {self.model_name}...")
        
        # Store feature names for feature importance
        self.feature_names = X_train.columns.tolist()
        
        # Train the model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        print(f"{self.model_name} training completed")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions using the general model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        predictions = self.model.predict(X)
        
        # Ensure predictions sum to 1 (compositional data constraint)
        predictions = np.maximum(predictions, 0)  # Ensure non-negative
        row_sums = predictions.sum(axis=1, keepdims=True)
        predictions = predictions / row_sums  # Normalize to sum to 1
        
        return predictions
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance if the model supports it"""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        # Fix: Ensure self.model.estimators_ is a list, not a generator, and filter out None estimators
        if (hasattr(self.model, 'estimators_')):
            estimators = list(self.model.estimators_)
            # Filter out None estimators
            estimators = [est for est in estimators if est is not None]
            if (len(estimators) > 0 and hasattr(estimators[0], 'feature_importances_')):
                # For tree-based models
                importances = np.mean([estimator.feature_importances_ 
                                       for estimator in estimators], axis=0)
            else:
                raise ValueError("Feature importance not available for this model type")
            feature_names = getattr(self, 'feature_names', [f'feature_{i}' for i in range(len(importances))])
            return dict(zip(feature_names, importances))
        else:
            raise ValueError("Feature importance not available for this model type") 