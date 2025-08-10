"""
Original seasonal model approach - keeping season as a feature
This might be closer to the original implementation that got better results
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor

from .base_model import BaseModel


class SeasonalModelOriginal(BaseModel):
    """Original seasonal model approach - keeps season as a feature"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize seasonal model"""
        super().__init__("SeasonalModelOriginal", config)
        self.model = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize a single model that can handle season as a feature"""
        # Use the dry_season config as base
        seasonal_config = self.config['models']['seasonal']['dry_season']
        model_type = seasonal_config['type']
        params = seasonal_config['params']
        
        if model_type == 'xgboost':
            base_model = xgb.XGBRegressor(**params)
            self.model = MultiOutputRegressor(base_model)
        elif model_type == 'random_forest':
            base_model = RandomForestRegressor(**params)
            self.model = MultiOutputRegressor(base_model)
        elif model_type == 'linear':
            base_model = LinearRegression(**params)
            self.model = MultiOutputRegressor(base_model)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def train(self, X: pd.DataFrame, y: pd.DataFrame, **kwargs) -> None:
        """Train the model with season as a feature"""
        print(f"Training {self.model_name}...")
        
        # Keep season as a feature - don't remove it
        self.model.fit(X, y)
        
        self.is_trained = True
        print(f"{self.model_name} training completed")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions using the trained model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Make predictions with season as a feature
        predictions = self.model.predict(X)
        
        # Ensure predictions sum to 1 (compositional data constraint)
        predictions = np.maximum(predictions, 0)  # Ensure non-negative
        row_sums = predictions.sum(axis=1, keepdims=True)
        predictions = predictions / row_sums  # Normalize to sum to 1
        
        return predictions
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance"""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        if hasattr(self.model, 'estimators_') and hasattr(self.model.estimators_[0], 'feature_importances_'):
            importances = np.mean([estimator.feature_importances_ 
                                 for estimator in self.model.estimators_], axis=0)
            feature_names = self.model.estimators_[0].feature_names_in_
            return dict(zip(feature_names, importances))
        else:
            return {}
    
    def save_model(self, filepath: str) -> None:
        """Save the model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        import joblib
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load the model"""
        import joblib
        self.model = joblib.load(filepath)
        self.is_trained = True
        print(f"Model loaded from {filepath}")


class SeasonalModelHybrid(BaseModel):
    """Hybrid approach - combines seasonal and general models"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize hybrid seasonal model"""
        super().__init__("SeasonalModelHybrid", config)
        self.seasonal_model = None
        self.general_model = None
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize both seasonal and general models"""
        seasonal_config = self.config['models']['seasonal']['dry_season']
        general_config = self.config['models']['general']
        
        # Seasonal model (keeps season as feature)
        model_type = seasonal_config['type']
        params = seasonal_config['params']
        
        if model_type == 'xgboost':
            base_model = xgb.XGBRegressor(**params)
            self.seasonal_model = MultiOutputRegressor(base_model)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # General model (without season)
        general_type = general_config['type']
        general_params = general_config['params']
        
        if general_type == 'xgboost':
            base_model = xgb.XGBRegressor(**general_params)
            self.general_model = MultiOutputRegressor(base_model)
        else:
            raise ValueError(f"Unsupported model type: {general_type}")
    
    def train(self, X: pd.DataFrame, y: pd.DataFrame, **kwargs) -> None:
        """Train both models"""
        print(f"Training {self.model_name}...")
        
        # Train seasonal model (with season as feature)
        self.seasonal_model.fit(X, y)
        
        # Train general model (without season)
        X_no_season = X.drop(columns=['season'])
        self.general_model.fit(X_no_season, y)
        
        self.is_trained = True
        print(f"{self.model_name} training completed")
    
    def predict(self, X: pd.DataFrame, seasonal_weight: float = 0.7) -> np.ndarray:
        """Make hybrid predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Get seasonal predictions
        seasonal_preds = self.seasonal_model.predict(X)
        
        # Get general predictions
        X_no_season = X.drop(columns=['season'])
        general_preds = self.general_model.predict(X_no_season)
        
        # Combine predictions with weighted average
        hybrid_preds = (seasonal_weight * seasonal_preds + 
                       (1 - seasonal_weight) * general_preds)
        
        # Ensure predictions sum to 1 (compositional data constraint)
        hybrid_preds = np.maximum(hybrid_preds, 0)  # Ensure non-negative
        row_sums = hybrid_preds.sum(axis=1, keepdims=True)
        hybrid_preds = hybrid_preds / row_sums  # Normalize to sum to 1
        
        return hybrid_preds 