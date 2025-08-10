"""
Time series model for microbiome prediction using LSTM
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, GlobalAveragePooling1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

# Set TensorFlow random state for reproducibility
tf.random.set_seed(42)

from .base_model import BaseModel


class TimeSeriesModel(BaseModel):
    """Simplified and effective time series model using LSTM for microbiome prediction"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize time series model"""
        super().__init__("TimeSeriesModel", config)
        self.sequence_length = config['models']['timeseries']['params']['sequence_length']
        self.hidden_units = config['models']['timeseries']['params']['hidden_units']
        self.dropout = config['models']['timeseries']['params']['dropout']
        self.epochs = config['models']['timeseries']['params']['epochs']
        self.batch_size = config['models']['timeseries']['params']['batch_size']
        self.learning_rate = config['models']['timeseries']['params'].get('learning_rate', 0.001)
        self.patience = config['models']['timeseries']['params'].get('patience', 10)
        self.n_features = None
        self.n_outputs = None
        self._initialize_model()
        # Trend/AR storage
        self.A_clr = getattr(self, 'A_clr', None)
        self.b_clr = getattr(self, 'b_clr', None)
        self.trend_global_beta = None
        self.trend_baboon_beta = {}
        self.trend_date_origin = None
        self.max_train_date = None
    
    def _initialize_model(self):
        """Initialize the LSTM model"""
        # Model will be built when we know the input dimensions
        self.model = None
    
    def _build_model(self, n_features: int, n_outputs: int):
        """Build simplified but effective LSTM model"""
        self.n_features = n_features
        self.n_outputs = n_outputs
        
        # Simplified architecture focused on effectiveness
        inputs = Input(shape=(self.sequence_length, n_features))
        
        # Single LSTM layer with moderate regularization
        x = LSTM(self.hidden_units, 
                 return_sequences=False, 
                 recurrent_dropout=0.1,
                 kernel_regularizer=l2(1e-4))(inputs)
        x = Dropout(self.dropout)(x)
        
        # Dense layers with moderate complexity
        x = Dense(self.hidden_units // 2, activation='relu', 
                  kernel_regularizer=l2(1e-4))(x)
        x = Dropout(self.dropout * 0.5)(x)
        
        # Final output layer with softmax for compositional data
        outputs = Dense(n_outputs, activation='softmax')(x)
        
        self.model = tf.keras.Model(inputs=inputs, outputs=outputs)
        
        # Use standard categorical crossentropy for better convergence
        self.model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'mae']
        )
        
        print(f"Simplified LSTM model built with {n_features} input features and {n_outputs} outputs")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, 
              y_val: Optional[np.ndarray] = None, **kwargs) -> None:
        """Train the simplified LSTM model"""
        print(f"Training {self.model_name}...")
        
        # Build model if not already built
        if self.model is None:
            self._build_model(X_train.shape[2], y_train.shape[1])
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # Enhanced callbacks for better training
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if validation_data else 'loss',
                patience=self.patience,
                restore_best_weights=True,
                verbose=0
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if validation_data else 'loss',
                factor=0.5,
                patience=self.patience // 2,
                min_lr=1e-7,
                verbose=0
            )
        ]
        
        # Train the model
        if self.model is None:
            raise ValueError("Model has not been built before training.")
        history = self.model.fit(
            X_train, y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=0
        )
        
        self.is_trained = True
        print(f"{self.model_name} training completed")
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using the simplified LSTM model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if self.model is None:
            raise ValueError("Model not initialized")
        
        predictions = self.model.predict(X, verbose=0)
        
        # Ensure predictions sum to 1 (compositional data constraint)
        predictions = np.maximum(predictions, 0)  # Ensure non-negative
        row_sums = predictions.sum(axis=1, keepdims=True)
        predictions = predictions / row_sums  # Normalize to sum to 1
        
        return predictions
    
    def predict_sequence(self, baboon_sequence: pd.DataFrame, 
                        metadata_features: list, 
                        microbiome_cols: list) -> np.ndarray:
        """Predict for a single baboon's time series"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if len(baboon_sequence) < self.sequence_length:
            raise ValueError(f"Sequence too short. Need at least {self.sequence_length} samples")
        
        # Prepare features for the sequence
        X_seq = baboon_sequence[metadata_features].iloc[-self.sequence_length:].values
        X_seq = X_seq.reshape(1, self.sequence_length, -1)
        
        # Make prediction
        prediction = self.predict(X_seq)
        
        return prediction[0]  # Return single prediction
    
    def save_model(self, filepath: str) -> None:
        """Save the trained LSTM model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        if self.model is not None:
            self.model.save(filepath)
            print(f"LSTM model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load a trained LSTM model"""
        import os
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        import tensorflow as tf
        self.model = tf.keras.models.load_model(filepath)
        self.is_trained = True
        print(f"LSTM model loaded from {filepath}")
    
    def get_model_summary(self) -> str:
        """Get model summary"""
        if self.model is None:
            return "Model not built yet"
        
        # Capture model summary as string
        from io import StringIO
        summary_io = StringIO()
        self.model.summary(print_fn=lambda x: summary_io.write(x + '\n'))
        return summary_io.getvalue() 

    def predict_temporal_neighbors(self, train_metadata, train_microbiome, test_metadata, months_window=6):
        """
        Enhanced temporal neighbor prediction with multiple improvements:
        1. Consider both temporal proximity and seasonal similarity
        2. Use exponential decay for temporal weights
        3. Add seasonal weighting for better predictions
        4. Consider individual baboon patterns as fallback
        """
        import pandas as pd
        import numpy as np
        
        # Ensure dates are datetime
        train_metadata = train_metadata.copy()
        test_metadata = test_metadata.copy()
        train_metadata['collection_date'] = pd.to_datetime(train_metadata['collection_date'])
        test_metadata['collection_date'] = pd.to_datetime(test_metadata['collection_date'])
        
        # Calculate global mean and seasonal means for fallbacks
        global_mean = train_microbiome.mean(axis=0).values
        seasonal_means = {}
        for season in train_metadata['season'].unique():
            season_mask = train_metadata['season'] == season
            seasonal_means[season] = train_microbiome[train_metadata[season_mask].index].mean(axis=0).values
        
        # Prepare output
        predictions = []
        
        for idx, test_row in test_metadata.iterrows():
            test_date = test_row['collection_date']
            test_season = test_row['season']
            window_start = test_date - pd.DateOffset(months=months_window)
            
            # Find all train samples in the window
            mask = (train_metadata['collection_date'] >= window_start) & (train_metadata['collection_date'] < test_date)
            neighbors = train_metadata[mask]
            
            if neighbors.empty:
                # Fallback 1: use seasonal mean if available
                if test_season in seasonal_means:
                    pred = seasonal_means[test_season]
                else:
                    pred = global_mean
            else:
                neighbor_dates = neighbors['collection_date']
                neighbor_seasons = neighbors['season']
                
                # Calculate temporal weights with exponential decay
                delta_days = (test_date - neighbor_dates).dt.days
                temporal_weights = np.exp(-delta_days / 30)  # Exponential decay over 30 days
                
                # Calculate seasonal similarity weights
                seasonal_weights = np.where(neighbor_seasons == test_season, 1.5, 1.0)
                
                # Combine weights
                combined_weights = temporal_weights * seasonal_weights
                combined_weights = combined_weights / combined_weights.sum()
                
                # Get neighbor microbiome data
                neighbor_sample_ids = neighbors['sample']
                neighbor_microbiome = train_microbiome.loc[neighbor_sample_ids]
                
                # Calculate weighted average
                pred = np.average(neighbor_microbiome.values, axis=0, weights=combined_weights)
            
            predictions.append(pred)
        
        # Return as DataFrame
        pred_df = pd.DataFrame(predictions, columns=microbiome_cols, index=test_metadata.index)
        return pred_df 

    def predict_simple_temporal(self, train_metadata, train_microbiome, test_metadata, months_window=3):
        """
        Simple and fast temporal neighbor prediction focusing on time series concept
        """
        import pandas as pd
        import numpy as np
        
        # Ensure dates are datetime
        train_metadata = train_metadata.copy()
        test_metadata = test_metadata.copy()
        train_metadata['collection_date'] = pd.to_datetime(train_metadata['collection_date'])
        test_metadata['collection_date'] = pd.to_datetime(test_metadata['collection_date'])
        
        # Get microbiome columns
        microbiome_cols = [col for col in train_microbiome.columns if col != 'sample']
        train_microbiome_data = train_microbiome[microbiome_cols].values
        
        print("Creating simple time series predictions using temporal neighbors...")
        
        # Calculate global mean for fallback
        global_mean = train_microbiome_data.mean(axis=0)
        
        predictions = []
        
        for idx, test_row in test_metadata.iterrows():
            test_date = test_row['collection_date']
            test_baboon = test_row['baboon_id']
            
            # Find temporal neighbors (same baboon, recent samples)
            baboon_mask = train_metadata['baboon_id'] == test_baboon
            baboon_data = train_metadata[baboon_mask].copy()
            baboon_data = baboon_data.sort_values('collection_date')
            
            # Find samples before the test date within window
            window_start = test_date - pd.DateOffset(months=months_window)
            historical_mask = (baboon_data['collection_date'] >= window_start) & (baboon_data['collection_date'] < test_date)
            neighbors = baboon_data[historical_mask]
            
            if len(neighbors) >= 1:
                # Use the most recent neighbor (simple temporal approach)
                most_recent = neighbors.iloc[-1]
                neighbor_index = most_recent.name
                pred = train_microbiome_data[neighbor_index]
            else:
                # Fallback to global mean
                pred = global_mean
            
            predictions.append(pred)
        
        # Convert to numpy array and ensure compositional
        predictions = np.array(predictions)
        predictions = np.maximum(predictions, 0)
        row_sums = predictions.sum(axis=1, keepdims=True)
        predictions = predictions / row_sums
        
        # Return as DataFrame
        pred_df = pd.DataFrame(predictions, columns=microbiome_cols, index=test_metadata.index)
        return pred_df 

    def predict_sequences_from_metadata(self, train_metadata, train_microbiome, test_metadata, metadata_features, microbiome_cols, preprocessor):
        """
        Create sequences from test metadata and use LSTM model for prediction
        """
        import pandas as pd
        import numpy as np
        
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Ensure dates are datetime
        train_metadata = train_metadata.copy()
        test_metadata = test_metadata.copy()
        train_metadata['collection_date'] = pd.to_datetime(train_metadata['collection_date'])
        test_metadata['collection_date'] = pd.to_datetime(test_metadata['collection_date'])
        
        # Get microbiome columns
        microbiome_cols = [col for col in train_microbiome.columns if col != 'sample']
        train_microbiome_data = train_microbiome[microbiome_cols].values
        
        print("Creating LSTM predictions from test metadata sequences...")
        
        predictions = []
        
        for idx, test_row in test_metadata.iterrows():
            test_date = test_row['collection_date']
            test_baboon = test_row['baboon_id']
            
            # Find historical data for this baboon
            baboon_mask = train_metadata['baboon_id'] == test_baboon
            baboon_data = train_metadata[baboon_mask].copy()
            baboon_data = baboon_data.sort_values('collection_date')
            
            # Find samples before the test date
            historical_mask = baboon_data['collection_date'] < test_date
            historical_samples = baboon_data[historical_mask]
            
            if len(historical_samples) >= self.sequence_length:
                # Use the most recent sequence_length samples
                recent_samples = historical_samples.tail(self.sequence_length)
                
                # Prepare features for the sequence with proper preprocessing
                X_seq_raw = recent_samples[metadata_features].copy()
                X_seq_encoded = preprocessor.encode_categorical_features(X_seq_raw)
                X_seq_scaled = preprocessor.scale_features(X_seq_encoded, fit=False)
                X_seq = X_seq_scaled.values.astype(np.float32)
                X_seq = X_seq.reshape(1, self.sequence_length, -1)
                
                # Make prediction using LSTM
                pred = self.predict(X_seq)[0]
                
            else:
                # Fallback to temporal neighbor prediction
                pred = self.predict_simple_temporal(
                    train_metadata, train_microbiome, 
                    pd.DataFrame([test_row]), months_window=2
                ).iloc[0].values
            
            predictions.append(pred)
        
        # Convert to numpy array and ensure compositional
        predictions = np.array(predictions)
        predictions = np.maximum(predictions, 0)
        row_sums = predictions.sum(axis=1, keepdims=True)
        predictions = predictions / row_sums
        
        # Return as DataFrame
        pred_df = pd.DataFrame(predictions, columns=microbiome_cols, index=test_metadata.index)
        return pred_df 

    def predict_temporal_moving_average(self, train_metadata, train_microbiome, test_metadata, window_size=3):
        """
        Fast time series prediction using temporal moving average approach
        """
        import pandas as pd
        import numpy as np
        
        # Ensure dates are datetime
        train_metadata = train_metadata.copy()
        test_metadata = test_metadata.copy()
        train_metadata['collection_date'] = pd.to_datetime(train_metadata['collection_date'])
        test_metadata['collection_date'] = pd.to_datetime(test_metadata['collection_date'])
        
        # Get microbiome columns
        microbiome_cols = [col for col in train_microbiome.columns if col != 'sample']
        train_microbiome_data = train_microbiome[microbiome_cols].values
        
        print("Creating fast time series predictions using temporal moving average...")
        
        # Calculate global mean for fallback
        global_mean = train_microbiome_data.mean(axis=0)
        
        predictions = []
        
        for idx, test_row in test_metadata.iterrows():
            test_date = test_row['collection_date']
            test_baboon = test_row['baboon_id']
            
            # Find temporal neighbors (same baboon, recent samples)
            baboon_mask = train_metadata['baboon_id'] == test_baboon
            baboon_data = train_metadata[baboon_mask].copy()
            baboon_data = baboon_data.sort_values('collection_date')
            
            # Find samples before the test date
            historical_mask = baboon_data['collection_date'] < test_date
            historical_samples = baboon_data[historical_mask]
            
            if len(historical_samples) >= window_size:
                # Use moving average of recent samples
                recent_samples = historical_samples.tail(window_size)
                neighbor_indices = recent_samples.index
                neighbor_microbiome = train_microbiome_data[neighbor_indices]
                pred = neighbor_microbiome.mean(axis=0)
            elif len(historical_samples) >= 1:
                # Use available samples
                neighbor_indices = historical_samples.index
                neighbor_microbiome = train_microbiome_data[neighbor_indices]
                pred = neighbor_microbiome.mean(axis=0)
            else:
                # Fallback to global mean
                pred = global_mean
            
            predictions.append(pred)
        
        # Convert to numpy array and ensure compositional
        predictions = np.array(predictions)
        predictions = np.maximum(predictions, 0)
        row_sums = predictions.sum(axis=1, keepdims=True)
        predictions = predictions / row_sums
        
        # Return as DataFrame
        pred_df = pd.DataFrame(predictions, columns=microbiome_cols, index=test_metadata.index)
        return pred_df 

    def predict_with_trained_lstm(self, train_metadata, train_microbiome, test_metadata, metadata_features, microbiome_cols, preprocessor):
        """
        Use the trained LSTM model to predict on test data - should give much better results on same data
        """
        import pandas as pd
        import numpy as np
        
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Ensure dates are datetime
        train_metadata = train_metadata.copy()
        test_metadata = test_metadata.copy()
        train_metadata['collection_date'] = pd.to_datetime(train_metadata['collection_date'])
        test_metadata['collection_date'] = pd.to_datetime(test_metadata['collection_date'])
        
        # Get microbiome columns
        microbiome_cols = [col for col in train_microbiome.columns if col != 'sample']
        train_microbiome_data = train_microbiome[microbiome_cols].values
        
        print("Using trained LSTM model for predictions on test data...")
        
        # Calculate global mean for fallback
        global_mean = train_microbiome_data.mean(axis=0)
        
        predictions = []
        
        for idx, test_row in test_metadata.iterrows():
            test_date = test_row['collection_date']
            test_baboon = test_row['baboon_id']
            
            # Find temporal neighbors (same baboon, recent samples)
            baboon_mask = train_metadata['baboon_id'] == test_baboon
            baboon_data = train_metadata[baboon_mask].copy()
            baboon_data = baboon_data.sort_values('collection_date')
            
            # Find samples before the test date
            historical_mask = baboon_data['collection_date'] < test_date
            historical_samples = baboon_data[historical_mask]
            
            if len(historical_samples) >= self.sequence_length:
                # Use the most recent sequence_length samples for LSTM prediction
                recent_samples = historical_samples.tail(self.sequence_length)
                
                # Prepare features for the sequence with proper preprocessing
                X_seq_raw = recent_samples[metadata_features].copy()
                X_seq_encoded = preprocessor.encode_categorical_features(X_seq_raw)
                X_seq_scaled = preprocessor.scale_features(X_seq_encoded, fit=False)
                X_seq = X_seq_scaled.values.astype(np.float32)
                X_seq = X_seq.reshape(1, self.sequence_length, -1)
                
                # Make prediction using trained LSTM
                pred = self.predict(X_seq)[0]
                
            elif len(historical_samples) >= 1:
                # Use available samples with simple average
                neighbor_indices = historical_samples.index
                neighbor_microbiome = train_microbiome_data[neighbor_indices]
                pred = neighbor_microbiome.mean(axis=0)
            else:
                # Fallback to global mean
                pred = global_mean
            
            predictions.append(pred)
        
        # Convert to numpy array and ensure compositional
        predictions = np.array(predictions)
        predictions = np.maximum(predictions, 0)
        row_sums = predictions.sum(axis=1, keepdims=True)
        predictions = predictions / row_sums
        
        # Return as DataFrame
        pred_df = pd.DataFrame(predictions, columns=microbiome_cols, index=test_metadata.index)
        return pred_df 

    def predict_using_training_sequences(self, train_metadata, train_microbiome, test_metadata, metadata_features, microbiome_cols, preprocessor, half_life_days: int = 60, max_neighbors: int = 10):
        """
        Use historical same-baboon samples before the test date with exponential time-decay weighting.
        - Strong, fast time series signal using collection_date directly
        - half_life_days controls recency weighting strength
        - Uses up to max_neighbors most recent historical samples
        """
        import pandas as pd
        import numpy as np
        
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Ensure dates are datetime
        train_md = train_metadata.copy()
        test_md = test_metadata.copy()
        train_md['collection_date'] = pd.to_datetime(train_md['collection_date'])
        test_md['collection_date'] = pd.to_datetime(test_md['collection_date'])
        
        # Get microbiome columns and array for fast slicing
        micro_cols = [col for col in train_microbiome.columns if col != 'sample']
        train_micro_arr = train_microbiome[micro_cols].values
        
        # Precompute per-baboon sorted indices to speed up lookups
        train_md_sorted = train_md.sort_values(['baboon_id', 'collection_date'])
        baboon_to_indices = {}
        for baboon_id, group in train_md_sorted.groupby('baboon_id'):
            baboon_to_indices[baboon_id] = group.index.to_numpy()
        
        predictions = []
        tau = float(half_life_days)  # decay scale in days
        
        for idx, test_row in test_md.iterrows():
            test_date = test_row['collection_date']
            test_baboon = test_row['baboon_id']
            
            indices = baboon_to_indices.get(test_baboon, None)
            if indices is None or len(indices) == 0:
                # No history for this baboon → fallback to globally most recent samples overall
                # Use top-N most recent across all baboons before this date
                before_mask = train_md_sorted['collection_date'] < test_date
                recent_pool = train_md_sorted[before_mask].tail(max_neighbors)
                if len(recent_pool) == 0:
                    # Global mean fallback
                    pred = train_micro_arr.mean(axis=0)
                else:
                    deltas = (test_date - recent_pool['collection_date']).dt.days.astype(float).to_numpy()
                    weights = np.exp(-deltas / tau)
                    weights = weights / (weights.sum() + 1e-12)
                    pred = np.average(train_micro_arr[recent_pool.index.to_numpy()], axis=0, weights=weights)
                predictions.append(pred)
                continue
            
            # Filter to historical samples only
            hist_mask = train_md.loc[indices, 'collection_date'] < test_date
            hist_indices = indices[hist_mask.to_numpy()]
            if len(hist_indices) == 0:
                # No history for this baboon before test date → fallback to global recent pool
                before_mask = train_md_sorted['collection_date'] < test_date
                recent_pool = train_md_sorted[before_mask].tail(max_neighbors)
                if len(recent_pool) == 0:
                    pred = train_micro_arr.mean(axis=0)
                else:
                    deltas = (test_date - recent_pool['collection_date']).dt.days.astype(float).to_numpy()
                    weights = np.exp(-deltas / tau)
                    weights = weights / (weights.sum() + 1e-12)
                    pred = np.average(train_micro_arr[recent_pool.index.to_numpy()], axis=0, weights=weights)
                predictions.append(pred)
                continue
            
            # Take up to max_neighbors most recent historical samples
            hist_df = train_md.loc[hist_indices].sort_values('collection_date')
            recent_hist = hist_df.tail(max_neighbors)
            deltas_days = (test_date - recent_hist['collection_date']).dt.days.astype(float).to_numpy()
            weights = np.exp(-deltas_days / tau)
            weights = weights / (weights.sum() + 1e-12)
            pred = np.average(train_micro_arr[recent_hist.index.to_numpy()], axis=0, weights=weights)
            predictions.append(pred)
        
        # Convert to numpy array and ensure compositional
        predictions = np.array(predictions)
        predictions = np.maximum(predictions, 0)
        row_sums = predictions.sum(axis=1, keepdims=True) + 1e-12
        predictions = predictions / row_sums
        
        # Return as DataFrame
        pred_df = pd.DataFrame(predictions, columns=micro_cols, index=test_md.index)
        return pred_df 

    def predict_last_observation_decay(self, train_metadata, train_microbiome, test_metadata, half_life_days: int = 90, max_neighbors: int = 5):
        """
        Fast, simple time-series predictor using same-baboon historical microbiome with
        exponential time-decay weighting. If history exists, this is close to last-observation,
        but slightly smoothed. Falls back to seasonal/global means when needed.
        """
        import pandas as pd
        import numpy as np
        
        # Ensure dates are datetime
        train_md = train_metadata.copy()
        test_md = test_metadata.copy()
        train_md['collection_date'] = pd.to_datetime(train_md['collection_date'])
        test_md['collection_date'] = pd.to_datetime(test_md['collection_date'])
        
        # Microbiome matrix keyed by sample id for correct alignment
        micro_cols = [col for col in train_microbiome.columns if col != 'sample']
        micro_by_sample = train_microbiome.set_index('sample')[micro_cols]
        
        # Seasonal means and global mean for fallback (compute via metadata -> samples)
        seasonal_means = {}
        for season in train_md['season'].unique():
            season_samples = train_md.loc[train_md['season'] == season, 'sample']
            seasonal_means[season] = micro_by_sample.loc[season_samples].values.mean(axis=0)
        global_mean = micro_by_sample.values.mean(axis=0)
        
        # Precompute per-baboon sorted frames
        train_sorted = train_md.sort_values(['baboon_id', 'collection_date'])
        baboon_to_df = {bid: grp.copy() for bid, grp in train_sorted.groupby('baboon_id')}
        
        tau = float(half_life_days)
        preds = []
        
        for _, row in test_md.iterrows():
            test_date = row['collection_date']
            test_baboon = row['baboon_id']
            test_season = row.get('season', None)
            
            hist_df = baboon_to_df.get(test_baboon)
            if hist_df is None or hist_df.empty:
                pred = seasonal_means.get(test_season, global_mean)
                preds.append(pred)
                continue
            hist_df = hist_df[hist_df['collection_date'] < test_date]
            if hist_df.empty:
                pred = seasonal_means.get(test_season, global_mean)
                preds.append(pred)
                continue
            # Take up to max_neighbors most recent by date
            recent = hist_df.sort_values('collection_date').tail(max_neighbors)
            deltas = (test_date - recent['collection_date']).dt.days.astype(float).to_numpy()
            weights = np.exp(-deltas / max(tau, 1.0))
            weights = weights / (weights.sum() + 1e-12)
            recent_vectors = micro_by_sample.loc[recent['sample']].values
            pred = np.average(recent_vectors, axis=0, weights=weights)
            preds.append(pred)
        
        preds = np.asarray(preds)
        preds = np.maximum(preds, 0)
        preds = preds / (preds.sum(axis=1, keepdims=True) + 1e-12)
        
        return pd.DataFrame(preds, columns=micro_cols, index=test_md.index)

    def fit_global_ar1_operator(self, train_metadata, train_microbiome, ridge_lambda: float = 1e-3):
        """
        Fit a global AR(1) linear operator A such that y_t ≈ A · y_{t-1} using ridge regression over
        all consecutive same-baboon pairs in the training set.
        """
        import numpy as np
        import pandas as pd
        
        md = train_metadata.copy()
        md['collection_date'] = pd.to_datetime(md['collection_date'])
        md = md.sort_values(['baboon_id', 'collection_date'])
        micro_cols = [c for c in train_microbiome.columns if c != 'sample']
        Y_by_sample = train_microbiome.set_index('sample')[micro_cols]
        
        X_list = []
        Y_list = []
        for _, group in md.groupby('baboon_id'):
            if len(group) < 2:
                continue
            prev_samples = group['sample'].iloc[:-1]
            next_samples = group['sample'].iloc[1:]
            X_list.append(Y_by_sample.loc[prev_samples].values)
            Y_list.append(Y_by_sample.loc[next_samples].values)
        if not X_list:
            self.A = None
            return
        X_mat = np.vstack(X_list)
        Y_mat = np.vstack(Y_list)
        F = X_mat.shape[1]
        XtX = X_mat.T @ X_mat
        XtY = X_mat.T @ Y_mat
        A_T = np.linalg.solve(XtX + ridge_lambda * np.eye(F), XtY)
        self.A = A_T.T
        self._micro_cols_cached = micro_cols

    def predict_ar1(self, train_metadata, train_microbiome, test_metadata, mix_with_last: float = 0.3):
        """
        Predict using the fitted global AR(1) operator. For each test sample, find the most recent
        same-baboon observation y_{t-1}, compute y_hat = A · y_{t-1}, and optionally blend with
        last observation: y = (1-mix)*y_hat + mix*y_{t-1}. Fallbacks to seasonal/global means if no history.
        """
        import numpy as np
        import pandas as pd
        if getattr(self, 'A', None) is None:
            raise ValueError("AR(1) operator not fitted. Call fit_global_ar1_operator first.")
        micro_cols = self._micro_cols_cached
        md_train = train_metadata.copy(); md_test = test_metadata.copy()
        md_train['collection_date'] = pd.to_datetime(md_train['collection_date'])
        md_test['collection_date'] = pd.to_datetime(md_test['collection_date'])
        Y_by_sample = train_microbiome.set_index('sample')[micro_cols]
        
        # Seasonal/global fallbacks
        seasonal_means = {}
        for season in md_train['season'].unique():
            season_samples = md_train.loc[md_train['season'] == season, 'sample']
            seasonal_means[season] = Y_by_sample.loc[season_samples].values.mean(axis=0)
        global_mean = Y_by_sample.values.mean(axis=0)
        
        md_sorted = md_train.sort_values(['baboon_id', 'collection_date'])
        baboon_to_df = {bid: grp.copy() for bid, grp in md_sorted.groupby('baboon_id')}
        
        preds = []
        for _, row in md_test.iterrows():
            test_date = row['collection_date']; bid = row['baboon_id']; season = row.get('season', None)
            hist_df = baboon_to_df.get(bid)
            if hist_df is None:
                preds.append(seasonal_means.get(season, global_mean)); continue
            hist_df = hist_df[hist_df['collection_date'] < test_date]
            if hist_df.empty:
                preds.append(seasonal_means.get(season, global_mean)); continue
            last_sample = hist_df.sort_values('collection_date')['sample'].iloc[-1]
            y_prev = Y_by_sample.loc[last_sample].values
            y_hat = self.A @ y_prev
            y_hat = np.maximum(y_hat, 0); y_hat = y_hat / (y_hat.sum() + 1e-12)
            y_prev_comp = np.maximum(y_prev, 0); y_prev_comp = y_prev_comp / (y_prev_comp.sum() + 1e-12)
            y_out = (1 - mix_with_last) * y_hat + mix_with_last * y_prev_comp
            y_out = np.maximum(y_out, 0); y_out = y_out / (y_out.sum() + 1e-12)
            preds.append(y_out)
        preds = np.asarray(preds)
        return pd.DataFrame(preds, columns=micro_cols, index=md_test.index)

    def fit_global_ar1_operator_clr(self, train_metadata, train_microbiome, ridge_lambda: float = 1e-2):
        """
        Fit global AR(1) operator in CLR space with intercept: z_t ≈ A · z_{t-1} + b
        Solved via ridge regression on augmented features [z_{t-1}, 1].
        """
        import numpy as np
        import pandas as pd
        md = train_metadata.copy()
        md['collection_date'] = pd.to_datetime(md['collection_date'])
        md = md.sort_values(['baboon_id', 'collection_date'])
        micro_cols = [c for c in train_microbiome.columns if c != 'sample']
        Y_by_sample = train_microbiome.set_index('sample')[micro_cols]
        X_list = []
        Y_list = []
        for _, grp in md.groupby('baboon_id'):
            if len(grp) < 2:
                continue
            prev_samples = grp['sample'].iloc[:-1]
            next_samples = grp['sample'].iloc[1:]
            X_list.append(Y_by_sample.loc[prev_samples].values)
            Y_list.append(Y_by_sample.loc[next_samples].values)
        if not X_list:
            self.A_clr = None; self.b_clr = None; self._micro_cols_cached = micro_cols; return
        X_prev = np.vstack(X_list); Y_next = np.vstack(Y_list)
        Z_prev = self._clr_transform(X_prev); Z_next = self._clr_transform(Y_next)
        N, F = Z_prev.shape
        Z_aug = np.hstack([Z_prev, np.ones((N, 1))])
        XtX = Z_aug.T @ Z_aug
        R = ridge_lambda * np.eye(F + 1); R[-1, -1] = ridge_lambda * 1e-2
        XtY = Z_aug.T @ Z_next
        W_T = np.linalg.solve(XtX + R, XtY)
        W = W_T.T
        self.A_clr = W[:, :F]; self.b_clr = W[:, F]
        self._micro_cols_cached = micro_cols

    def fit_clr_trend_models(self, train_metadata, train_microbiome, min_samples_per_entity: int = 5, ridge_lambda: float = 1e-2):
        """
        Fit linear trends in CLR space: z_t ≈ beta * t + c, where t is days since origin.
        Stores global beta and per-baboon betas when sufficient samples are available.
        """
        import numpy as np
        import pandas as pd
        md = train_metadata.copy()
        md['collection_date'] = pd.to_datetime(md['collection_date'])
        self.max_train_date = md['collection_date'].max()
        if self.trend_date_origin is None:
            self.trend_date_origin = md['collection_date'].min()
        t_days = (md['collection_date'] - self.trend_date_origin).dt.days.astype(float)
        micro_cols = [c for c in train_microbiome.columns if c != 'sample']
        Y_by_sample = train_microbiome.set_index('sample')[micro_cols]

        # Build design matrix and targets for global trend
        Z_list = []
        T_list = []
        for idx, row in md.iterrows():
            sample = row['sample']
            if sample in Y_by_sample.index:
                y = Y_by_sample.loc[sample].values[None, :]
                z = self._clr_transform(y)[0]
                Z_list.append(z)
                T_list.append(t_days.loc[idx])
        if not Z_list:
            return
        Z = np.vstack(Z_list)    # (N, F)
        T = np.array(T_list).reshape(-1, 1)  # (N, 1)
        # Add intercept
        X = np.hstack([T, np.ones((T.shape[0], 1))])  # (N, 2)
        # Ridge: for each feature f independently
        N, F = Z.shape
        XtX = X.T @ X + ridge_lambda * np.eye(2)
        XtX_inv = np.linalg.inv(XtX)
        beta_global = np.zeros(F)
        for f in range(F):
            XtZ = X.T @ Z[:, f]
            w = XtX_inv @ XtZ  # [beta, c]
            beta_global[f] = w[0]
        self.trend_global_beta = beta_global  # per-feature slope per day in CLR space

        # Per-baboon slopes when enough samples
        self.trend_baboon_beta = {}
        for bid, grp in md.groupby('baboon_id'):
            if len(grp) < min_samples_per_entity:
                continue
            T_b = ((grp['collection_date'] - self.trend_date_origin).dt.days.astype(float)).values.reshape(-1, 1)
            Z_b_list = []
            for _, r in grp.iterrows():
                s = r['sample']
                if s in Y_by_sample.index:
                    z = self._clr_transform(Y_by_sample.loc[s].values[None, :])[0]
                    Z_b_list.append(z)
            if len(Z_b_list) != len(T_b):
                continue
            Z_b = np.vstack(Z_b_list)
            X_b = np.hstack([T_b, np.ones((T_b.shape[0], 1))])
            XtX_b = X_b.T @ X_b + ridge_lambda * np.eye(2)
            XtX_b_inv = np.linalg.inv(XtX_b)
            beta_b = np.zeros(Z_b.shape[1])
            for f in range(Z_b.shape[1]):
                XtZ_b = X_b.T @ Z_b[:, f]
                w_b = XtX_b_inv @ XtZ_b
                beta_b[f] = w_b[0]
            self.trend_baboon_beta[bid] = beta_b

    def predict_ar1_clr(self, train_metadata, train_microbiome, test_metadata, mix_with_last: float = 0.6):
        """
        Predict using CLR-space AR(1) with intercept, blended with last observation in composition space.
        If test_date is beyond the latest training date, use trend-aware forecasting in CLR space
        based on per-baboon (when available) or global slopes, starting from last observation.
        """
        import numpy as np
        import pandas as pd
        if getattr(self, 'A_clr', None) is None or getattr(self, 'b_clr', None) is None:
            raise ValueError("CLR AR(1) operator not fitted. Call fit_global_ar1_operator_clr first.")
        micro_cols = self._micro_cols_cached
        md_train = train_metadata.copy(); md_test = test_metadata.copy()
        md_train['collection_date'] = pd.to_datetime(md_train['collection_date'])
        md_test['collection_date'] = pd.to_datetime(md_test['collection_date'])
        Y_by_sample = train_microbiome.set_index('sample')[micro_cols]
        Y_arr = Y_by_sample.values
        seasonal_means = {}
        for s in md_train['season'].unique():
            season_samples = md_train.loc[md_train['season'] == s, 'sample']
            seasonal_means[s] = Y_by_sample.loc[season_samples].values.mean(axis=0)
        global_mean = Y_arr.mean(axis=0)
        md_sorted = md_train.sort_values(['baboon_id', 'collection_date'])
        baboon_to_df = {bid: grp.copy() for bid, grp in md_sorted.groupby('baboon_id')}
        # Prepare trend models if not already
        if self.trend_global_beta is None or self.max_train_date is None:
            self.fit_clr_trend_models(train_metadata, train_microbiome)
        preds = []
        A = self.A_clr; b = self.b_clr
        for _, row in md_test.iterrows():
            tdate = row['collection_date']; bid = row['baboon_id']; season = row.get('season', None)
            hist_df = baboon_to_df.get(bid)
            if hist_df is None:
                preds.append(seasonal_means.get(season, global_mean)); continue
            hist_df = hist_df[hist_df['collection_date'] < tdate]
            if hist_df.empty:
                preds.append(seasonal_means.get(season, global_mean)); continue
            last_sample = hist_df.sort_values('collection_date')['sample'].iloc[-1]
            last_date = hist_df.sort_values('collection_date')['collection_date'].iloc[-1]
            y_prev = Y_by_sample.loc[last_sample].values[None, :]
            z_prev = self._clr_transform(y_prev)  # (1, F)

            if tdate > self.max_train_date and self.trend_global_beta is not None:
                # Trend-aware forecast beyond training window
                # Increment CLR by slope * delta_days (scaled to years)
                delta_days = (tdate - last_date).days
                scale = 365.0  # days to years scaling for stability
                beta = self.trend_baboon_beta.get(bid, self.trend_global_beta)
                z_fore = z_prev[0] + beta * (delta_days / scale)
                y_hat = self._inv_clr_transform(z_fore[None, :])  # (1, F)
                # Blend low with last observation to avoid overshoot
                mix_fore = min(0.5, max(0.2, delta_days / (3*365.0)))  # more weight to trend as horizon grows
                y_prev_comp = np.maximum(y_prev, 0); y_prev_comp = y_prev_comp / (y_prev_comp.sum(axis=1, keepdims=True) + 1e-12)
                y_out = (1 - mix_fore) * y_prev_comp + mix_fore * y_hat
            else:
                # Within training window: AR(1)+last blend
                z_hat = (z_prev @ A.T) + b[None, :]  # (1, F)
                y_hat = self._inv_clr_transform(z_hat)  # (1, F)
                y_prev_comp = np.maximum(y_prev, 0); y_prev_comp = y_prev_comp / (y_prev_comp.sum(axis=1, keepdims=True) + 1e-12)
                y_out = (1 - mix_with_last) * y_hat + mix_with_last * y_prev_comp
            y_out = np.maximum(y_out, 0); y_out = y_out / (y_out.sum(axis=1, keepdims=True) + 1e-12)
            preds.append(y_out[0])
        preds = np.asarray(preds)
        return pd.DataFrame(preds, columns=micro_cols, index=md_test.index)

    def predict_hybrid_timeseries(self,
                                  train_metadata,
                                  train_microbiome,
                                  test_metadata,
                                  mix_last: float = 0.5,
                                  mix_ar1: float = 0.3,
                                  mix_decay: float = 0.2,
                                  half_life_days: int = 20,
                                  max_neighbors: int = 3):
        """
        Hybrid fast predictor combining last observation, AR(1), and decay neighbors using sample alignment.
        """
        import numpy as np
        import pandas as pd
        assert abs((mix_last + mix_ar1 + mix_decay) - 1.0) < 1e-6, "mix weights must sum to 1"
        md_train = train_metadata.copy(); md_test = test_metadata.copy()
        md_train['collection_date'] = pd.to_datetime(md_train['collection_date'])
        md_test['collection_date'] = pd.to_datetime(md_test['collection_date'])
        micro_cols = [c for c in train_microbiome.columns if c != 'sample']
        Y_by_sample = train_microbiome.set_index('sample')[micro_cols]
        Y_arr = Y_by_sample.values
        seasonal_means = {}
        for season in md_train['season'].unique():
            season_samples = md_train.loc[md_train['season'] == season, 'sample']
            seasonal_means[season] = Y_by_sample.loc[season_samples].values.mean(axis=0)
        global_mean = Y_arr.mean(axis=0)
        md_sorted = md_train.sort_values(['baboon_id', 'collection_date'])
        baboon_to_df = {bid: grp.copy() for bid, grp in md_sorted.groupby('baboon_id')}
        A = getattr(self, 'A', None)
        tau = float(half_life_days)
        preds = []
        for _, row in md_test.iterrows():
            test_date = row['collection_date']; bid = row['baboon_id']; season = row.get('season', None)
            hist_df = baboon_to_df.get(bid)
            if hist_df is None:
                preds.append(seasonal_means.get(season, global_mean)); continue
            hist_df = hist_df[hist_df['collection_date'] < test_date]
            if hist_df.empty:
                preds.append(seasonal_means.get(season, global_mean)); continue
            hist_df = hist_df.sort_values('collection_date')
            last_sample = hist_df['sample'].iloc[-1]
            y_prev = Y_by_sample.loc[last_sample].values
            y_prev = np.maximum(y_prev, 0); y_prev = y_prev / (y_prev.sum() + 1e-12)
            if A is not None:
                y_ar1 = A @ y_prev
                y_ar1 = np.maximum(y_ar1, 0); y_ar1 = y_ar1 / (y_ar1.sum() + 1e-12)
            else:
                y_ar1 = y_prev
            recent = hist_df.tail(max_neighbors)
            deltas = (test_date - recent['collection_date']).dt.days.astype(float).to_numpy()
            w = np.exp(-deltas / max(tau, 1.0)); w = w / (w.sum() + 1e-12)
            y_decay = np.average(Y_by_sample.loc[recent['sample']].values, axis=0, weights=w)
            y_decay = np.maximum(y_decay, 0); y_decay = y_decay / (y_decay.sum() + 1e-12)
            y_out = mix_last * y_prev + mix_ar1 * y_ar1 + mix_decay * y_decay
            y_out = np.maximum(y_out, 0); y_out = y_out / (y_out.sum() + 1e-12)
            preds.append(y_out)
        preds = np.asarray(preds)
        return pd.DataFrame(preds, columns=micro_cols, index=md_test.index) 

    @staticmethod
    def _clr_transform(Y: "np.ndarray", eps: float = 1e-9):
        import numpy as np
        Y = np.asarray(Y, dtype=float)
        Y = np.maximum(Y, eps)
        Y = Y / (Y.sum(axis=1, keepdims=True) + eps)
        logY = np.log(Y)
        mean_log = logY.mean(axis=1, keepdims=True)
        return logY - mean_log

    @staticmethod
    def _inv_clr_transform(Z: "np.ndarray"):
        import numpy as np
        # Recenter to zero-sum then exponentiate and renormalize
        Z = Z - Z.mean(axis=1, keepdims=True)
        X = np.exp(Z)
        X = X / (X.sum(axis=1, keepdims=True) + 1e-12)
        return X 