"""
Seasonal model for microbiome prediction with separate models for each season
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor

from .base_model import BaseModel


class SeasonalModel(BaseModel):
    """Seasonal model - hybrid approach (best performing)"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize hybrid seasonal model"""
        super().__init__("SeasonalModel", config)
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
    
    def _create_model(self, season_config: Dict[str, Any]):
        """Create a model for a specific season"""
        model_type = season_config['type']
        params = season_config['params']
        
        if model_type == 'xgboost':
            base_model = xgb.XGBRegressor(**params)
            return MultiOutputRegressor(base_model)
        elif model_type == 'random_forest':
            base_model = RandomForestRegressor(**params)
            return MultiOutputRegressor(base_model)
        elif model_type == 'linear':
            base_model = LinearRegression(**params)
            return MultiOutputRegressor(base_model)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def train(self, X: pd.DataFrame, y: pd.DataFrame, **kwargs) -> None:
        """Train both seasonal and general models"""
        print(f"Training {self.model_name}...")
        
        # Train seasonal model (with season as feature)
        self.seasonal_model.fit(X, y)
        
        # Train general model (without season)
        X_no_season = X.drop(columns=['season'])
        self.general_model.fit(X_no_season, y)
        
        self.is_trained = True
        print(f"{self.model_name} training completed")
    
    def predict(self, X: pd.DataFrame, seasonal_weight: float = 0.7) -> np.ndarray:
        """Make hybrid predictions combining seasonal and general models"""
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
    
    def save_model(self, filepath: str) -> None:
        """Save the hybrid model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        import joblib
        import os
        
        # Save both models
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save seasonal model
        seasonal_path = filepath.replace('.pkl', '_seasonal.pkl')
        joblib.dump(self.seasonal_model, seasonal_path)
        
        # Save general model
        general_path = filepath.replace('.pkl', '_general.pkl')
        joblib.dump(self.general_model, general_path)
        
        print(f"Hybrid seasonal model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load the hybrid model"""
        import joblib
        
        # Load both models
        seasonal_path = filepath.replace('.pkl', '_seasonal.pkl')
        general_path = filepath.replace('.pkl', '_general.pkl')
        
        self.seasonal_model = joblib.load(seasonal_path)
        self.general_model = joblib.load(general_path)
        
        self.is_trained = True
        print(f"Hybrid seasonal model loaded from {filepath}")
    
    def predict_by_season(self, X_dry: pd.DataFrame, X_wet: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions separately for each season - RECOMMENDED METHOD"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Predict for dry season
        if 'dry_season' in getattr(self, 'fitted_seasons', []) and len(X_dry) > 0:
            pred_dry = self.seasonal_models['dry_season'].predict(X_dry)
            pred_dry = np.maximum(pred_dry, 0)
            row_sums_dry = pred_dry.sum(axis=1, keepdims=True)
            pred_dry = pred_dry / row_sums_dry
        else:
            pred_dry = np.array([])
        
        # Predict for wet season
        if 'wet_season' in getattr(self, 'fitted_seasons', []) and len(X_wet) > 0:
            pred_wet = self.seasonal_models['wet_season'].predict(X_wet)
            pred_wet = np.maximum(pred_wet, 0)
            row_sums_wet = pred_wet.sum(axis=1, keepdims=True)
            pred_wet = pred_wet / row_sums_wet
        else:
            pred_wet = np.array([])
        
        return pred_dry, pred_wet
    
    def predict_efficient(self, X: pd.DataFrame, season_col: str = 'season') -> np.ndarray:
        """Efficient prediction method that groups by season"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Handle both encoded and original season values
        # Check if season column contains encoded values (float) or original values (string)
        if X[season_col].dtype in ['float64', 'float32', 'int64', 'int32']:
            # Season column has been encoded - use encoded values
            # Assuming dry=0 and wet=1 (or similar encoding)
            season_values = X[season_col].unique()
            if len(season_values) == 2:
                # Find which value corresponds to which season
                # This is a heuristic - in practice, we should track the encoding
                min_val, max_val = min(season_values), max(season_values)
                dry_mask = X[season_col] == min_val
                wet_mask = X[season_col] == max_val
            else:
                # Fallback to original logic
                dry_mask = X[season_col] == 'dry'
                wet_mask = X[season_col] == 'wet'
        else:
            # Original string values
            dry_mask = X[season_col] == 'dry'
            wet_mask = X[season_col] == 'wet'
        
        X_dry = X[dry_mask].drop(columns=[season_col]) if dry_mask.any() else pd.DataFrame()
        X_wet = X[wet_mask].drop(columns=[season_col]) if wet_mask.any() else pd.DataFrame()
        
        # Get predictions for each season
        pred_dry, pred_wet = self.predict_by_season(X_dry, X_wet)
        
        # Determine output shape
        if len(pred_dry) > 0:
            output_shape = pred_dry.shape[1]
        elif len(pred_wet) > 0:
            output_shape = pred_wet.shape[1]
        else:
            raise ValueError("No predictions generated")
        
        # Combine predictions in original order
        predictions = np.zeros((len(X), output_shape))
        
        if len(pred_dry) > 0:
            predictions[dry_mask] = pred_dry
        
        if len(pred_wet) > 0:
            predictions[wet_mask] = pred_wet
        
        return predictions
    
    def debug_predict(self, X: pd.DataFrame, season_col: str = 'season') -> np.ndarray:
        """Debug version of predict with detailed logging"""
        print(f"Debug: Input shape: {X.shape}")
        print(f"Debug: Season distribution: {X[season_col].value_counts().to_dict()}")
        
        # Separate data by season
        dry_mask = X[season_col] == 'dry'
        wet_mask = X[season_col] == 'wet'
        
        X_dry = X[dry_mask].drop(columns=[season_col]) if dry_mask.any() else pd.DataFrame()
        X_wet = X[wet_mask].drop(columns=[season_col]) if wet_mask.any() else pd.DataFrame()
        
        print(f"Debug: Dry season samples: {len(X_dry)}")
        print(f"Debug: Wet season samples: {len(X_wet)}")
        print(f"Debug: Fitted seasons: {getattr(self, 'fitted_seasons', [])}")
        
        # Get predictions for each season
        pred_dry, pred_wet = self.predict_by_season(X_dry, X_wet)
        
        print(f"Debug: Dry predictions shape: {pred_dry.shape}")
        print(f"Debug: Wet predictions shape: {pred_wet.shape}")
        
        # Combine predictions in original order
        if len(pred_dry) > 0 and len(pred_wet) > 0:
            predictions = np.zeros((len(X), pred_dry.shape[1]))
        elif len(pred_dry) > 0:
            predictions = np.zeros((len(X), pred_dry.shape[1]))
        elif len(pred_wet) > 0:
            predictions = np.zeros((len(X), pred_wet.shape[1]))
        else:
            raise ValueError("No predictions generated")
        
        if len(pred_dry) > 0:
            predictions[dry_mask] = pred_dry
        
        if len(pred_wet) > 0:
            predictions[wet_mask] = pred_wet
        
        print(f"Debug: Final predictions shape: {predictions.shape}")
        return predictions
    
    def get_seasonal_feature_importance(self) -> Dict[str, Dict[str, float]]:
        """Get feature importance for each seasonal model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        importance_dict = {}
        
        for season, model in self.seasonal_models.items():
            if hasattr(model, 'estimators_') and hasattr(model.estimators_[0], 'feature_importances_'):
                importances = np.mean([estimator.feature_importances_ 
                                     for estimator in model.estimators_], axis=0)
                importance_dict[season] = importances
            else:
                importance_dict[season] = None
        
        return importance_dict
    
    def save_models(self, base_path: str) -> None:
        """Save all seasonal models"""
        if not self.is_trained:
            raise ValueError("Models must be trained before saving")
        
        import joblib
        import os
        
        for season, model in self.seasonal_models.items():
            filepath = os.path.join(base_path, f"{season}_model.pkl")
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            joblib.dump(model, filepath)
            print(f"Model for {season} saved to {filepath}")
    
    def load_models(self, base_path: str) -> None:
        """Load all seasonal models"""
        import joblib
        import os
        
        for season in self.seasonal_models.keys():
            filepath = os.path.join(base_path, f"{season}_model.pkl")
            if os.path.exists(filepath):
                self.seasonal_models[season] = joblib.load(filepath)
                print(f"Model for {season} loaded from {filepath}")
            else:
                raise FileNotFoundError(f"Model file not found: {filepath}")
        
        self.is_trained = True 

    def predict_hybrid(self, X: pd.DataFrame, general_model, season_col: str = 'season', 
                      seasonal_weight: float = 0.7) -> np.ndarray:
        """Make hybrid predictions combining seasonal and general models"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Get seasonal predictions
        seasonal_preds = self.predict(X, season_col)
        
        # Get general model predictions (remove season column first)
        X_for_general = X.drop(columns=[season_col])
        general_preds = general_model.predict(X_for_general)
        
        # Combine predictions with weighted average
        hybrid_preds = (seasonal_weight * seasonal_preds + 
                       (1 - seasonal_weight) * general_preds)
        
        # Ensure predictions sum to 1 (compositional data constraint)
        hybrid_preds = np.maximum(hybrid_preds, 0)  # Ensure non-negative
        row_sums = hybrid_preds.sum(axis=1, keepdims=True)
        hybrid_preds = hybrid_preds / row_sums  # Normalize to sum to 1
        
        return hybrid_preds 

    def predict_enhanced_seasonal(self, X: pd.DataFrame, season_col: str = 'season') -> np.ndarray:
        """
        Enhanced seasonal prediction that keeps season as a feature and uses ensemble approach
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        predictions = []
        
        for idx, row in X.iterrows():
            season = row[season_col]
            
            # Map season to model key
            if season == 'dry':
                model_key = 'dry_season'
            elif season == 'wet':
                model_key = 'wet_season'
            else:
                # Default to dry season for unknown seasons
                model_key = 'dry_season'
            
            # Keep season column for prediction (encode it)
            X_pred = row.to_frame().T
            
            # Make prediction for this sample
            if model_key in getattr(self, 'fitted_seasons', []):
                pred = self.seasonal_models[model_key].predict(X_pred)
            else:
                # Fallback to global mean if model not fitted
                pred = np.zeros(X_pred.shape[1] - 1)  # Exclude season column
                pred = pred / pred.sum() if pred.sum() > 0 else np.ones(pred.shape) / len(pred)
            
            predictions.append(pred[0])
        
        predictions = np.array(predictions)
        
        # Ensure predictions sum to 1 (compositional data constraint)
        predictions = np.maximum(predictions, 0)  # Ensure non-negative
        row_sums = predictions.sum(axis=1, keepdims=True)
        predictions = predictions / row_sums  # Normalize to sum to 1
        
        return predictions 

    def train_seasonal_aware(self, X: pd.DataFrame, y: pd.DataFrame, season_col: str = 'season'):
        """
        Train a seasonal-aware model that keeps season as a feature instead of splitting data
        """
        print(f"Training {self.model_name} (seasonal-aware approach)...")
        
        # Keep season column and encode it
        X_with_season = X.copy()
        if season_col not in X_with_season.columns:
            raise ValueError(f"Season column '{season_col}' not found in features")
        
        # Create a single model that can handle season as a feature
        seasonal_config = self.config['models']['seasonal']['dry_season']  # Use dry season config
        self.seasonal_aware_model = self._create_model(seasonal_config)
        
        # Train the model on all data with season as a feature
        self.seasonal_aware_model.fit(X_with_season, y)
        
        self.is_trained_seasonal_aware = True
        print(f"{self.model_name} seasonal-aware training completed")
    
    def predict_seasonal_aware(self, X: pd.DataFrame, season_col: str = 'season') -> np.ndarray:
        """
        Predict using the seasonal-aware model that keeps season as a feature
        """
        if not hasattr(self, 'is_trained_seasonal_aware') or not self.is_trained_seasonal_aware:
            raise ValueError("Seasonal-aware model must be trained before making predictions")
        
        # Ensure season column is present
        if season_col not in X.columns:
            raise ValueError(f"Season column '{season_col}' not found in features")
        
        # Make predictions
        predictions = self.seasonal_aware_model.predict(X)
        
        # Ensure predictions sum to 1 (compositional data constraint)
        predictions = np.maximum(predictions, 0)  # Ensure non-negative
        row_sums = predictions.sum(axis=1, keepdims=True)
        predictions = predictions / row_sums  # Normalize to sum to 1
        
        return predictions 