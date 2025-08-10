"""
Data preprocessing module for microbiome prediction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Dict, Optional
import yaml


class DataPreprocessor:
    """Class for preprocessing microbiome data"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize preprocessor with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.is_fitted = False
        # Date handling
        self.date_origin: Optional[pd.Timestamp] = None
    
    def transform_datetime_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Convert datetime features (e.g., collection_date) to numeric days since origin."""
        X_transformed = X.copy()
        if 'collection_date' in X_transformed.columns:
            X_transformed['collection_date'] = pd.to_datetime(X_transformed['collection_date'])
            if fit or self.date_origin is None:
                # Use the earliest date seen during fitting as origin
                self.date_origin = X_transformed['collection_date'].min()
            # Convert to days since origin
            X_transformed['collection_date'] = (
                X_transformed['collection_date'] - self.date_origin
            ).dt.days.astype(float)
        return X_transformed
    
    def encode_categorical_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical features using LabelEncoder"""
        X_encoded = X.copy()
        
        categorical_features = self.config['preprocessing']['categorical_features']
        
        for feature in categorical_features:
            if feature in X_encoded.columns:
                if feature not in self.label_encoders:
                    self.label_encoders[feature] = LabelEncoder()
                    X_encoded[feature] = self.label_encoders[feature].fit_transform(X_encoded[feature])
                else:
                    # Handle unseen categories by fitting on all unique values
                    all_values = self.label_encoders[feature].classes_
                    new_values = X_encoded[feature].unique()
                    # Convert both to numpy arrays of strings to ensure compatibility
                    all_values = np.array(all_values, dtype=str)
                    new_values = np.array(new_values, dtype=str)
                    combined_values = np.unique(np.concatenate((all_values, new_values)))
                    self.label_encoders[feature] = LabelEncoder()
                    self.label_encoders[feature].fit(combined_values)
                    X_encoded[feature] = self.label_encoders[feature].transform(X_encoded[feature].astype(str))
        return X_encoded
    
    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale numerical features using StandardScaler"""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Scaler must be fitted before transforming")
            X_scaled = self.scaler.transform(X)
        
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    def prepare_data(self, X: pd.DataFrame, y: pd.DataFrame, 
                    test_size: float = 0.2, 
                    random_state: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Prepare data for modeling"""
        
        # Transform datetime columns first
        X_dt = self.transform_datetime_features(X, fit=True)
        
        # Encode categorical features
        X_encoded = self.encode_categorical_features(X_dt)
        
        # Scale features
        X_scaled = self.scale_features(X_encoded, fit=True)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, 
            test_size=test_size, 
            random_state=random_state
        )

        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")

        return (
            pd.DataFrame(X_train, columns=X.columns, index=getattr(X_train, "index", None))
            if not isinstance(X_train, pd.DataFrame) else X_train,
            pd.DataFrame(X_test, columns=X.columns, index=getattr(X_test, "index", None))
            if not isinstance(X_test, pd.DataFrame) else X_test,
            pd.DataFrame(y_train, columns=y.columns, index=getattr(y_train, "index", None))
            if not isinstance(y_train, pd.DataFrame) else y_train,
            pd.DataFrame(y_test, columns=y.columns, index=getattr(y_test, "index", None))
            if not isinstance(y_test, pd.DataFrame) else y_test,
        )
    def prepare_seasonal_data(self, X: pd.DataFrame, y: pd.DataFrame, 
                            season_col: str = 'season') -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
        """Prepare data split by season"""
        
        # Transform datetime first
        X_dt = self.transform_datetime_features(X, fit=True)
        
        # Encode categorical features (excluding season for now)
        X_encoded = self.encode_categorical_features(X_dt)
        
        # Use global scaling for consistency across seasons
        X_global_scaled = self.scale_features(X_encoded, fit=True)
        
        # Split by season
        seasonal_data = {}
        seasons = X[season_col].unique()
        
        for season in seasons:
            # Get data for this season
            season_mask = X[season_col] == season
            X_season = X_global_scaled[season_mask].copy()
            y_season = y[season_mask].copy()
            
            # Remove season column from features
            if season_col in X_season.columns:
                X_season = X_season.drop(columns=[season_col])
            
            seasonal_data[season] = (X_season, y_season)
            
            print(f"Season {season}: {X_season.shape[0]} samples")
        
        return seasonal_data
    
    def prepare_timeseries_data(self, baboon_sequences: Dict[str, pd.DataFrame],
                                sequence_length: int = 8,
                                metadata_features: Optional[List[str]] = None,
                                microbiome_cols: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare time series data for LSTM models with enhanced preprocessing and feature engineering"""

        if metadata_features is None:
            metadata_features = self.config['preprocessing']['metadata_features']
        if microbiome_cols is None:
            # This should be passed from the data loader
            raise ValueError("microbiome_cols must be provided")
        
        sequences_X = []
        sequences_y = []
        
        # Enhanced feature engineering
        enhanced_features = metadata_features.copy()
        
        # Use global scaling for consistency across all baboons
        all_features = []
        for baboon_id, baboon_data in baboon_sequences.items():
            if len(baboon_data) >= sequence_length + 1:
                # Add enhanced features
                baboon_data_enhanced = self._add_temporal_features(baboon_data)
                # Transform datetime columns consistently (fit on combined features later)
                X_baboon = baboon_data_enhanced[enhanced_features].copy()
                all_features.append(X_baboon)
        
        if not all_features:
            raise ValueError("No baboons with sufficient samples found")
        
        # Combine all features for global scaling
        combined_features = pd.concat(all_features, ignore_index=True)
        if isinstance(combined_features, pd.Series):
            combined_features = combined_features.to_frame().T
        # Fit date origin on combined features
        combined_dt = self.transform_datetime_features(combined_features, fit=True)
        combined_encoded = self.encode_categorical_features(combined_dt)
        combined_scaled = self.scale_features(combined_encoded, fit=True)
        
        # Now process each baboon with the fitted scaler
        for baboon_id, baboon_data in baboon_sequences.items():
            if len(baboon_data) < sequence_length + 1:
                continue  # Skip baboons with too few samples
            
            # Sort by collection date
            baboon_data = baboon_data.sort_values('collection_date')
            
            # Add enhanced temporal features
            baboon_data_enhanced = self._add_temporal_features(baboon_data)
            
            # Prepare features and targets
            X_baboon = baboon_data_enhanced[enhanced_features].copy()
            y_baboon = baboon_data[microbiome_cols].copy()
            
            # Transform datetime using fitted origin, encode and scale using the fitted scaler
            X_baboon_dt = self.transform_datetime_features(X_baboon, fit=False)
            X_baboon_encoded = self.encode_categorical_features(X_baboon_dt)
            X_baboon_scaled = self.scale_features(X_baboon_encoded, fit=False)  # Use fitted scaler
            
            # Create sequences with overlap for more training data
            for i in range(len(baboon_data) - sequence_length):
                # Input sequence (previous sequence_length samples)
                X_seq = X_baboon_scaled.iloc[i:i+sequence_length].values
                
                # Target (next sample's microbiome composition)
                y_seq = y_baboon.iloc[i+sequence_length].values
                
                # Normalize target to compositional data (sum to 1)
                y_seq = np.maximum(y_seq, 0)  # Ensure non-negative
                y_sum = np.sum(y_seq)
                if y_sum > 0:
                    y_seq = y_seq / y_sum
                
                sequences_X.append(X_seq)
                sequences_y.append(y_seq)
        
        if not sequences_X:
            raise ValueError("No valid sequences found")
        
        print(f"Created {len(sequences_X)} sequences with length {sequence_length}")
        print(f"Input shape: {np.array(sequences_X).shape}")
        print(f"Output shape: {np.array(sequences_y).shape}")
        
        return np.array(sequences_X), np.array(sequences_y)
    
    def _add_temporal_features(self, baboon_data: pd.DataFrame) -> pd.DataFrame:
        """Add temporal and seasonal features to enhance prediction"""
        baboon_data = baboon_data.copy()
        
        # Ensure collection_date is datetime
        baboon_data['collection_date'] = pd.to_datetime(baboon_data['collection_date'])
        
        # Sort by date
        baboon_data = baboon_data.sort_values('collection_date')
        
        # Add temporal features
        baboon_data['days_since_first'] = (baboon_data['collection_date'] - baboon_data['collection_date'].min()).dt.days
        baboon_data['days_since_previous'] = baboon_data['collection_date'].diff().dt.days.fillna(0)
        
        # Add seasonal features
        baboon_data['month_sin'] = np.sin(2 * np.pi * baboon_data['month'] / 12)
        baboon_data['month_cos'] = np.cos(2 * np.pi * baboon_data['month'] / 12)
        
        # Add hydro year features
        baboon_data['hydro_year_sin'] = np.sin(2 * np.pi * baboon_data['hydro_year'] / 365)
        baboon_data['hydro_year_cos'] = np.cos(2 * np.pi * baboon_data['hydro_year'] / 365)
        
        # Add rain features
        baboon_data['rain_squared'] = baboon_data['rain_month_mm'] ** 2
        baboon_data['rain_log'] = np.log1p(baboon_data['rain_month_mm'])
        
        # Add age features
        baboon_data['age_squared'] = baboon_data['age'] ** 2
        baboon_data['age_log'] = np.log1p(baboon_data['age'])
        
        # Add group size features
        baboon_data['group_size_squared'] = baboon_data['group_size'] ** 2
        baboon_data['group_size_log'] = np.log1p(baboon_data['group_size'])
        
        # Add diet PC interactions
        for i in range(1, 14):  # diet_PC1 to diet_PC13
            pc_col = f'diet_PC{i}'
            if pc_col in baboon_data.columns:
                baboon_data[f'{pc_col}_squared'] = baboon_data[pc_col] ** 2
        
        return baboon_data
    
    def inverse_transform_categorical(self, X: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform categorical features"""
        X_inverse = X.copy()
        
        for feature, encoder in self.label_encoders.items():
            if feature in X_inverse.columns:
                X_inverse[feature] = encoder.inverse_transform(X_inverse[feature])
        
        return X_inverse 