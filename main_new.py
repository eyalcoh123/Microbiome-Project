"""
Main script for microbiome prediction using three different models:
1. General model - considers all parameters equally
2. Seasonal model - separate models for dry and wet seasons
3. Time series model - LSTM-based model for temporal sequences

Refactored version with unified model logic and separate data preparation
"""

import sys
import os
import yaml
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
import argparse

# Set global random state based on config
import random

def setup_random_state(config):
    """Setup random state based on development mode in config"""
    dev_config = config.get('development', {})
    dev_mode = dev_config.get('mode', True)
    fixed_seed = dev_config.get('random_seed', None)
    
    if dev_mode and fixed_seed is None:
        # Development mode: use different seeds each run
        import time
        current_seed = int(time.time()) % 10000
        np.random.seed(current_seed)
        random.seed(current_seed)
        print(f"Development mode: Using random seed {current_seed}")
    else:
        # Production mode or fixed seed: use consistent results
        seed = fixed_seed if fixed_seed is not None else 42
        np.random.seed(seed)
        random.seed(seed)
        print(f"Production mode: Using fixed seed {seed}")
    
    return dev_mode

# Add src to path
sys.path.append('src')

from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.models.general_model import GeneralModel
from src.models.seasonal_model import SeasonalModel
from src.models.timeseries_model import TimeSeriesModel
from src.evaluation import ModelEvaluator


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


# ============================================================================
# DATA PREPARATION FUNCTIONS
# ============================================================================

def prepare_general_model_data_dev(data_loader: DataLoader, preprocessor: DataPreprocessor) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare data for general model in development mode (raw split; preprocessing happens in runner)"""
    print("Preparing general model data (development mode)...")
    
    # Load and prepare features/targets (raw)
    X, y = data_loader.prepare_features_targets()
    
    # Raw split; do not encode/scale here to keep dev/test logic identical
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=None
    )
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test

def prepare_general_model_data_test(data_loader: DataLoader, preprocessor: DataPreprocessor, test_metadata_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare data for general model in test mode"""
    print("Preparing general model data (test mode)...")
    
    # Load all training data
    X, y = data_loader.prepare_features_targets()
    
    # Load test metadata
    test_metadata = pd.read_csv(test_metadata_path)
    _print_train_test_overlap(data_loader, test_metadata, context="General/Test")
    metadata_features = data_loader.get_metadata_features()
    X_test = test_metadata[metadata_features].copy()
    
    print(f"Training data: {X.shape[0]} samples")
    print(f"Test data: {X_test.shape[0]} samples")

    # To satisfy the return type, ensure all returned values are DataFrames
    return X, X_test, y, pd.DataFrame()  # y_test is empty DataFrame in test mode
    # Prepare seasonal data (separate by season)
    seasonal_data = preprocessor.prepare_seasonal_data(X, y)
    
    # Split each season's data into train/test
    from sklearn.model_selection import train_test_split
    seasonal_train = {}
    seasonal_test = {}
    
    for season, (X_season, y_season) in seasonal_data.items():
        if len(X_season) > 1:
            X_tr, X_te, y_tr, y_te = train_test_split(X_season, y_season, test_size=0.2, random_state=None)
            seasonal_train[season] = (X_tr, y_tr)
            seasonal_test[season] = (X_te, y_te)
            print(f"Season {season}: {len(X_tr)} train, {len(X_te)} test samples")
        else:
            print(f"Season {season}: Not enough samples to split train/test.")
    
    return seasonal_train, seasonal_test, None, None

def prepare_seasonal_model_data_test(data_loader: DataLoader, preprocessor: DataPreprocessor, test_metadata_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare data for seasonal model in test mode"""
    print("Preparing seasonal model data (test mode)...")
    
    # Load all training data
    X, y = data_loader.prepare_features_targets()
    
    # Transform datetime features for training
    X_dt = preprocessor.transform_datetime_features(X, fit=True)
    
    # Prepare training data with season as feature (hybrid approach)
    X_encoded = preprocessor.encode_categorical_features(X_dt)
    X_scaled = preprocessor.scale_features(X_encoded, fit=True)
    
    # Load test metadata
    test_metadata = pd.read_csv(test_metadata_path)
    _print_train_test_overlap(data_loader, test_metadata, context="Seasonal/Test")
    metadata_features = data_loader.get_metadata_features()
    X_test_raw = test_metadata[metadata_features].copy()
    
    # Transform datetime features for test using fitted origin
    X_test_dt = preprocessor.transform_datetime_features(X_test_raw, fit=False)
    
    # Preprocess test data using the same pipeline as training
    X_test_encoded = preprocessor.encode_categorical_features(X_test_dt)
    X_test_scaled = preprocessor.scale_features(X_test_encoded, fit=False)
    
    print(f"Training data: {X_scaled.shape[0]} samples")
    print(f"Test data: {X_test_scaled.shape[0]} samples")
    
    return X_scaled, X_test_scaled, y, pd.DataFrame()  # y_test is empty DataFrame in test mode

def prepare_timeseries_model_data_dev(data_loader: DataLoader, preprocessor: DataPreprocessor, config: Dict[str, Any]) -> Tuple[Dict, Dict, Dict, Dict]:
    """Prepare data for time series model in development mode"""
    print("Preparing time series model data (development mode)...")
    
    # Get baboon sequences
    baboon_sequences = data_loader.get_baboon_sequences()
    metadata_features = data_loader.get_metadata_features()
    microbiome_cols = data_loader.get_microbiome_columns()
    
    # Prepare time series data
    sequence_length = config['models']['timeseries']['params']['sequence_length']
    X_sequences, y_sequences = preprocessor.prepare_timeseries_data(
        baboon_sequences, sequence_length, metadata_features, microbiome_cols
    )
    
    # Split data for time series (maintain temporal order)
    split_idx = int(0.8 * len(X_sequences))
    X_train = X_sequences[:split_idx]
    y_train = y_sequences[:split_idx]
    X_test = X_sequences[split_idx:]
    y_test = y_sequences[split_idx:]
    
    print(f"Train sequences: {len(X_train)}")
    print(f"Test sequences: {len(X_test)}")
    
    return {'X': X_train, 'y': y_train}, {'X': X_test, 'y': y_test}, None, None

def prepare_timeseries_model_data_test(data_loader: DataLoader, preprocessor: DataPreprocessor, test_metadata_path: str, config: Dict[str, Any]) -> Tuple[Dict, Dict, Dict, Dict]:
    """Prepare data for time series model in test mode"""
    print("Preparing time series model data (test mode)...")
    
    # Get baboon sequences for training
    baboon_sequences = data_loader.get_baboon_sequences()
    metadata_features = data_loader.get_metadata_features()
    microbiome_cols = data_loader.get_microbiome_columns()
    
    # Prepare time series data for training (use all data)
    sequence_length = config['models']['timeseries']['params']['sequence_length']
    X_sequences, y_sequences = preprocessor.prepare_timeseries_data(
        baboon_sequences, sequence_length, metadata_features, microbiome_cols
    )
    
    # Load test metadata
    test_metadata = pd.read_csv(test_metadata_path)
    _print_train_test_overlap(data_loader, test_metadata, context="TimeSeries/Test")
    
    print(f"Training sequences: {len(X_sequences)}")
    print(f"Test data: {test_metadata.shape[0]} samples")
    
    return {'X': X_sequences, 'y': y_sequences}, {'metadata': test_metadata}, None, None

def prepare_seasonal_model_data_dev(data_loader: DataLoader, preprocessor: DataPreprocessor) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare data for seasonal model in development mode"""
    print("Preparing seasonal model data (development mode)...")
    
    # Load and prepare features/targets
    X, y = data_loader.prepare_features_targets()
    
    # Transform datetime features first (e.g., collection_date)
    X_dt = preprocessor.transform_datetime_features(X, fit=True)
    
    # Prepare data with season as feature (hybrid approach)
    X_encoded = preprocessor.encode_categorical_features(X_dt)
    X_scaled = preprocessor.scale_features(X_encoded, fit=True)
    
    # Split into train/test
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=None)
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test


# ============================================================================
# UNIFIED MODEL FUNCTIONS
# ============================================================================

def run_general_model_unified(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.DataFrame, 
                             y_test: pd.DataFrame, config: Dict[str, Any], 
                             data_loader: DataLoader, preprocessor: DataPreprocessor) -> Tuple[np.ndarray, GeneralModel]:
    """Unified general model training and prediction logic - mode agnostic"""
    print("\n" + "="*50)
    print("RUNNING GENERAL MODEL")
    print("="*50)
    
    # Preprocess training data
    print("Preprocessing training data...")
    # Transform datetime features first (e.g., collection_date)
    X_train_dt = preprocessor.transform_datetime_features(X_train, fit=True)
    X_train_encoded = preprocessor.encode_categorical_features(X_train_dt)
    X_train_scaled = preprocessor.scale_features(X_train_encoded, fit=True)
    
    # Initialize and train model
    print("Training GeneralModel...")
    general_model = GeneralModel(config)
    general_model.train(X_train_scaled, y_train)
    print("GeneralModel training completed")

    # Print feature importance (top 10)
    try:
        fi = general_model.get_feature_importance()
        top = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:10]
        print("Top GeneralModel features:")
        for name, val in top:
            print(f"  {name}: {val:.4f}")
    except Exception as e:
        print(f"Feature importance unavailable for GeneralModel: {e}")
    
    # Preprocess test data
    print("\nPreprocessing test data...")
    X_test_dt = preprocessor.transform_datetime_features(X_test, fit=False)
    X_test_encoded = preprocessor.encode_categorical_features(X_test_dt)
    X_test_scaled = preprocessor.scale_features(X_test_encoded, fit=False)
    
    # Make predictions
    print("Making predictions...")
    y_pred = general_model.predict(X_test_scaled)
    
    return y_pred, general_model


def run_seasonal_model_unified(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.DataFrame, 
                              y_test: pd.DataFrame, config: Dict[str, Any], 
                              data_loader: DataLoader, preprocessor: DataPreprocessor) -> Tuple[np.ndarray, SeasonalModel]:
    """Unified seasonal model training and prediction logic - mode agnostic"""
    print("\n" + "="*50)
    print("RUNNING SEASONAL MODEL")
    print("="*50)
    
    # Initialize seasonal model
    seasonal_model = SeasonalModel(config)
    
    # Preprocess training data (date -> encode -> scale)
    X_train_dt = preprocessor.transform_datetime_features(X_train, fit=True)
    X_train_enc = preprocessor.encode_categorical_features(X_train_dt)
    X_train_scaled = preprocessor.scale_features(X_train_enc, fit=True)

    # Train hybrid model (seasonal + general)
    print("Training hybrid seasonal model...")
    seasonal_model.train(X_train_scaled, y_train)
    print("Seasonal model training completed")

    # Print feature importance for seasonal and general components (top 10)
    try:
        # Seasonal component
        if hasattr(seasonal_model.seasonal_model, 'estimators_') and seasonal_model.seasonal_model.estimators_:
            import numpy as np
            seas_imp = np.mean([est.feature_importances_ for est in seasonal_model.seasonal_model.estimators_], axis=0)
            seas_pairs = list(zip(X_train_scaled.columns.tolist(), seas_imp))
            seas_top = sorted(seas_pairs, key=lambda x: x[1], reverse=True)[:10]
            print("Top Seasonal component features:")
            for name, val in seas_top:
                print(f"  {name}: {val:.4f}")
        # General component (without season)
        if hasattr(seasonal_model.general_model, 'estimators_') and seasonal_model.general_model.estimators_:
            import numpy as np
            gen_imp = np.mean([est.feature_importances_ for est in seasonal_model.general_model.estimators_], axis=0)
            # drop season column from train features
            gen_cols = [c for c in X_train_scaled.columns if c != 'season']
            gen_pairs = list(zip(gen_cols, gen_imp))
            gen_top = sorted(gen_pairs, key=lambda x: x[1], reverse=True)[:10]
            print("Top General component (within Seasonal) features:")
            for name, val in gen_top:
                print(f"  {name}: {val:.4f}")
    except Exception as e:
        print(f"Feature importance unavailable for SeasonalModel: {e}")
    
    # Preprocess test data with same pipeline
    X_test_dt = preprocessor.transform_datetime_features(X_test, fit=False)
    X_test_enc = preprocessor.encode_categorical_features(X_test_dt)
    X_test_scaled = preprocessor.scale_features(X_test_enc, fit=False)

    # Make predictions using hybrid approach
    print("Making predictions using hybrid seasonal model")
    y_pred = seasonal_model.predict(X_test_scaled)
    
    print(f"Total predictions: {len(y_pred)} samples")
    return y_pred, seasonal_model

def run_timeseries_model_unified(train_data: Dict, test_data: Dict, config: Dict[str, Any], 
                                data_loader: DataLoader, preprocessor: DataPreprocessor) -> Tuple[np.ndarray, TimeSeriesModel]:
    """Unified time series model training and prediction logic - mode agnostic"""
    print("\n" + "="*50)
    print("RUNNING TIME SERIES MODEL")
    print("="*50)
    
    # Initialize time series model
    ts_model = TimeSeriesModel(config)
    
    # Use LSTM approach (same for both modes)
    X_train, y_train = train_data['X'], train_data['y']
    
    # Handle different test data formats
    if 'X' in test_data and 'y' in test_data:
        # Dev mode: test data has X and y
        X_test, y_test = test_data['X'], test_data['y']
        print("Training LSTM model...")
        history = ts_model.train(X_train, y_train, X_test, y_test)
        print("LSTM model training completed")
        
        # Make predictions
        print("Making predictions...")
        y_pred = ts_model.predict(X_test)
    else:
        # Test mode: test data has metadata only
        print("Training LSTM model...")
        history = ts_model.train(X_train, y_train, X_train, y_train)  # Use train data for validation
        print("LSTM model training completed")
        
        # For test mode, we need to create sequences from test metadata
        # This is a simplified approach - in practice, you'd need to create proper sequences
        print("Note: Time series model requires sequential data. Using LSTM predictions for test mode.")
        
        # Use training sequences approach for predictions
        train_metadata = data_loader.train_metadata
        train_microbiome = data_loader.train_data
        test_metadata = test_data['metadata']
        metadata_features = data_loader.get_metadata_features()
        microbiome_cols = data_loader.get_microbiome_columns()
        
        y_pred = ts_model.predict_using_training_sequences(
            train_metadata, train_microbiome, test_metadata, metadata_features, microbiome_cols, preprocessor
        )
    
    return y_pred, ts_model


# =========================================================================
# TEMPORAL SPLIT HELPERS (DEV MODE)
# =========================================================================

def _compute_cutoff_date(data_loader: DataLoader, fraction: float = 0.8):
    import pandas as pd
    if data_loader.combined_data is None:
        data_loader.merge_data()
    df = data_loader.combined_data.copy()
    df['collection_date'] = pd.to_datetime(df['collection_date'])
    return df['collection_date'].quantile(fraction)

def prepare_general_model_data_dev_temporal(data_loader: DataLoader, preprocessor: DataPreprocessor):
    """Temporal dev split: train on earliest 80% by date, test on most recent 20%."""
    import pandas as pd
    if data_loader.combined_data is None:
        data_loader.merge_data()
    combined = data_loader.combined_data.copy()
    combined['collection_date'] = pd.to_datetime(combined['collection_date'])
    cutoff = _compute_cutoff_date(data_loader, 0.8)
    X, y = data_loader.prepare_features_targets()
    train_mask = combined.loc[X.index, 'collection_date'] <= cutoff
    test_mask = ~train_mask
    X_train = X.loc[train_mask].copy()
    X_test = X.loc[test_mask].copy()
    y_train = y.loc[train_mask].copy()
    y_test = y.loc[test_mask].copy()
    print(f"Temporal split -> Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples (cutoff={cutoff.date()})")
    return X_train, X_test, y_train, y_test

def prepare_seasonal_model_data_dev_temporal(data_loader: DataLoader, preprocessor: DataPreprocessor):
    """Temporal dev split for seasonal model with same cutoff logic."""
    import pandas as pd
    if data_loader.combined_data is None:
        data_loader.merge_data()
    combined = data_loader.combined_data.copy()
    combined['collection_date'] = pd.to_datetime(combined['collection_date'])
    cutoff = _compute_cutoff_date(data_loader, 0.8)
    X, y = data_loader.prepare_features_targets()
    train_mask = combined.loc[X.index, 'collection_date'] <= cutoff
    test_mask = ~train_mask
    X_train = X.loc[train_mask].copy()
    X_test = X.loc[test_mask].copy()
    y_train = y.loc[train_mask].copy()
    y_test = y.loc[test_mask].copy()
    print(f"Temporal split -> Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples (cutoff={cutoff.date()})")
    return X_train, X_test, y_train, y_test

def prepare_timeseries_model_data_dev_temporal(data_loader: DataLoader, preprocessor: DataPreprocessor, config: Dict[str, Any]):
    """Temporal dev split for timeseries model based on target dates of sequences."""
    import pandas as pd
    import numpy as np
    if data_loader.combined_data is None:
        data_loader.merge_data()
    combined = data_loader.combined_data.copy()
    combined['collection_date'] = pd.to_datetime(combined['collection_date'])
    cutoff = combined['collection_date'].quantile(0.8)

    baboon_sequences = data_loader.get_baboon_sequences()
    metadata_features = data_loader.get_metadata_features()
    microbiome_cols = data_loader.get_microbiome_columns()
    sequence_length = config['models']['timeseries']['params']['sequence_length']

    # Fit encoders/scaler on train window only (<= cutoff)
    all_feats_train = []
    for df in baboon_sequences.values():
        df2 = df.copy(); df2['collection_date'] = pd.to_datetime(df2['collection_date'])
        df2 = df2[df2['collection_date'] <= cutoff]
        if len(df2) >= sequence_length + 1:
            all_feats_train.append(df2[metadata_features])
    if not all_feats_train:
        raise ValueError("Insufficient data to build training sequences for temporal split")
    feats_concat = pd.concat(all_feats_train, ignore_index=True)
    feats_dt = preprocessor.transform_datetime_features(feats_concat, fit=True)
    _ = preprocessor.encode_categorical_features(feats_dt)
    _ = preprocessor.scale_features(_, fit=True)

    X_train_list, y_train_list, X_test_list, y_test_list = [], [], [], []
    Y_by_sample = data_loader.train_data.set_index('sample')[microbiome_cols]

    for df in baboon_sequences.values():
        df = df.copy(); df['collection_date'] = pd.to_datetime(df['collection_date'])
        df = df.sort_values('collection_date')
        if len(df) < sequence_length + 1:
            continue
        feats_dt = preprocessor.transform_datetime_features(df[metadata_features].copy(), fit=False)
        feats_enc = preprocessor.encode_categorical_features(feats_dt)
        feats_scaled = preprocessor.scale_features(feats_enc, fit=False)
        for i in range(len(df) - sequence_length):
            target_row = df.iloc[i + sequence_length]
            target_date = target_row['collection_date']
            X_seq = feats_scaled.iloc[i:i+sequence_length].values
            y_vec = Y_by_sample.loc[target_row['sample']].values
            y_vec = np.maximum(y_vec, 0); y_vec = y_vec / (y_vec.sum() + 1e-12)
            if target_date <= cutoff:
                X_train_list.append(X_seq); y_train_list.append(y_vec)
            else:
                X_test_list.append(X_seq); y_test_list.append(y_vec)

    if not X_train_list or not X_test_list:
        raise ValueError("Insufficient sequences in one of the temporal splits for timeseries")

    X_train = np.array(X_train_list); y_train = np.array(y_train_list)
    X_test = np.array(X_test_list); y_test = np.array(y_test_list)
    print(f"Temporal split (TS) -> Train sequences: {len(X_train)} | Test sequences: {len(X_test)} (cutoff={cutoff.date()})")
    return {'X': X_train, 'y': y_train}, {'X': X_test, 'y': y_test}, None, None


# =========================================================================
# UTILITIES
# =========================================================================

def _print_train_test_overlap(data_loader: DataLoader, test_metadata: pd.DataFrame, context: str) -> None:
    """Print overlap information between train and test sample IDs (test mode only)."""
    try:
        train_samples = set(data_loader.train_metadata['sample'].astype(str).tolist())
        test_samples = set(test_metadata['sample'].astype(str).tolist()) if 'sample' in test_metadata.columns else set()
        overlap = train_samples.intersection(test_samples)
        if not test_samples:
            print(f"[{context}] Test metadata has no 'sample' column; cannot check overlap.")
        elif overlap:
            sample_preview = list(overlap)[:5]
            print(f"[{context}] Overlapping sample_ids between train and test: {len(overlap)} (e.g., {sample_preview}...)")
        else:
            print(f"[{context}] No overlapping sample_ids between train and test.")
    except Exception as e:
        print(f"[{context}] Could not compute train/test overlap: {e}")

def _write_combined_predictions(data_loader: DataLoader,
                               test_metadata_path: str,
                               seasonal_path: str = 'predicted_microbiome_composition_seasonal_improved.csv',
                               timeseries_path: str = 'predicted_microbiome_composition_timeseries_improved.csv',
                               output_path: str = 'predicted_microbiome_combined.csv') -> None:
    import os
    import pandas as pd
    try:
        if not (os.path.exists(seasonal_path) and os.path.exists(timeseries_path)):
            print("[Combine] Skipping combined output: required prediction files not found.")
            return
        test_metadata = pd.read_csv(test_metadata_path)
        seasonal_df = pd.read_csv(seasonal_path)
        timeseries_df = pd.read_csv(timeseries_path)
        # Parse dates
        test_metadata['collection_date'] = pd.to_datetime(test_metadata['collection_date'])
        # Columns to copy from predictions
        micro_cols = data_loader.get_microbiome_columns()
        # Align order
        seasonal_preds = seasonal_df[micro_cols].reset_index(drop=True)
        timeseries_preds = timeseries_df[micro_cols].reset_index(drop=True)
        # Selection mask: if baboon_id exists in train set -> timeseries, else seasonal
        train_baboons = set(data_loader.train_metadata['baboon_id'].astype(str).tolist())
        if 'baboon_id' not in test_metadata.columns:
            print("[Combine] Test metadata has no 'baboon_id' column; defaulting to seasonal predictions.")
            mask = pd.Series([False] * len(test_metadata))
        else:
            mask = test_metadata['baboon_id'].astype(str).isin(train_baboons)
        n_total = len(test_metadata)
        n_ts = int(mask.sum())
        n_seasonal = int(n_total - n_ts)
        combined = seasonal_preds.copy()
        combined.loc[mask.values, :] = timeseries_preds.loc[mask.values, :].values
        # Write combined file with same structure: test_metadata + preds
        result = pd.concat([test_metadata.reset_index(drop=True), combined], axis=1)
        result.to_csv(output_path, index=False)
        # Earliest date among samples chosen from timeseries path (if any)
        earliest_ts_date = None
        if n_ts > 0:
            earliest_ts_date = test_metadata.loc[mask, 'collection_date'].min()
        print(f"[Combine] Combined predictions saved to {output_path}")
        if earliest_ts_date is not None:
            print(f"[Combine] Selection summary: seasonal={n_seasonal}, timeseries={n_ts}, total={n_total}; earliest timeseries-chosen date={earliest_ts_date.date()}")
        else:
            print(f"[Combine] Selection summary: seasonal={n_seasonal}, timeseries={n_ts}, total={n_total}")
        # Plot timeseries-selected counts by year
        try:
            ts_year_counts = test_metadata.loc[mask, 'collection_date'].dt.year.value_counts().sort_index()
            if len(ts_year_counts) > 0:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(10, 4))
                ts_year_counts.plot(kind='bar', ax=ax, color='#4C78A8')
                ax.set_title('Timeseries-selected predictions by year')
                ax.set_xlabel('Year')
                ax.set_ylabel('Count')
                ax.grid(True, axis='y', alpha=0.3)
                plt.tight_layout()
                plot_path = 'combined_timeseries_selection_by_year.png'
                plt.savefig(plot_path)
                counts_csv = 'combined_timeseries_selection_by_year.csv'
                ts_year_counts.rename('count').to_csv(counts_csv, header=True)
                print(f"[Combine] Timeseries-by-year chart saved to {plot_path} and counts saved to {counts_csv}")
            else:
                print("[Combine] No timeseries-selected samples to plot by year.")
        except Exception as e:
            print(f"[Combine] Failed to create timeseries-by-year chart: {e}")
    except Exception as e:
        print(f"[Combine] Failed to create combined predictions: {e}")


# ============================================================================
# MAIN EXECUTION FUNCTIONS
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Microbiome prediction pipeline")
    parser.add_argument('--mode', choices=['dev', 'test', 'cv', 'grid'], default='dev', help='Run mode: dev (development), test (prediction), cv (cross-validation), or grid (hyperparam search)')
    parser.add_argument('--model', choices=['all', 'general', 'seasonal', 'timeseries'], default='all', help='Which model(s) to run')
    parser.add_argument('--train_from_dev_in_test', action='store_true', help='In test mode, train using dev training set (5096 samples) instead of full original set')
    parser.add_argument('--dev_temporal_split', action='store_true', help='In dev mode, split train/test by collection_date (first 80% train, last 20% test)')
    parser.add_argument('test_metadata', nargs='?', default=None, help='Test metadata CSV file (required in test mode)')
    return parser.parse_args()

def run_development_mode(data_loader: DataLoader, preprocessor: DataPreprocessor, 
                        config: Dict[str, Any], evaluator: ModelEvaluator, selected_model: str, dev_temporal_split: bool) -> Dict[str, Dict[str, float]]:
    """Run development mode with train/test split and evaluation"""
    print("Running in DEVELOPMENT mode (train/test split, evaluation)")
    
    all_results = {}
    
    # Run General Model
    if selected_model in ['all', 'general']:
        print("\n" + "="*50)
        print("RUNNING GENERAL MODEL")
        print("="*50)
        if dev_temporal_split:
            X_train, X_test, y_train, y_test = prepare_general_model_data_dev_temporal(data_loader, preprocessor)
        else:
            X_train, X_test, y_train, y_test = prepare_general_model_data_dev(data_loader, preprocessor)
        y_pred, general_model = run_general_model_unified(X_train, X_test, y_train, y_test, config, 
                                                         data_loader, preprocessor)
        metrics = evaluator.evaluate_predictions(y_test.values, y_pred, "General Model")
        general_model.save_model("models/general_model.pkl")
        all_results["General Model"] = metrics
    
    # Run Seasonal Model
    if selected_model in ['all', 'seasonal']:
        print("\n" + "="*50)
        print("RUNNING SEASONAL MODEL")
        print("="*50)
        if dev_temporal_split:
            X_train, X_test, y_train, y_test = prepare_seasonal_model_data_dev_temporal(data_loader, preprocessor)
        else:
            X_train, X_test, y_train, y_test = prepare_seasonal_model_data_dev(data_loader, preprocessor)
        y_pred, seasonal_model = run_seasonal_model_unified(X_train, X_test, y_train, y_test, config, data_loader, preprocessor)
        if len(y_pred) > 0:
            metrics = evaluator.evaluate_predictions(y_test.values, y_pred, "Seasonal Model")
            seasonal_model.save_model("models/seasonal/seasonal_aware_model.pkl")
            all_results["Seasonal Model"] = metrics
        else:
            print("No predictions available for seasonal model evaluation")
            all_results["Seasonal Model"] = {}
    
    # Run Time Series Model
    if selected_model in ['all', 'timeseries']:
        print("\n" + "="*50)
        print("RUNNING TIME SERIES MODEL")
        print("="*50)
        if dev_temporal_split:
            train_data, test_data, _, _ = prepare_timeseries_model_data_dev_temporal(data_loader, preprocessor, config)
        else:
            train_data, test_data, _, _ = prepare_timeseries_model_data_dev(data_loader, preprocessor, config)
        y_pred, ts_model = run_timeseries_model_unified(train_data, test_data, config, 
                                                       data_loader, preprocessor)
        X_test, y_test = test_data['X'], test_data['y']
        metrics = evaluator.evaluate_predictions(y_test, y_pred, "Time Series Model")
        ts_model.save_model("models/timeseries_model.h5")
        all_results["Time Series Model"] = metrics
    
    return all_results

def run_test_mode(data_loader: DataLoader, preprocessor: DataPreprocessor, 
                  config: Dict[str, Any], test_metadata_path: str, selected_model: str) -> None:
    """Run test mode with full training and prediction on new data"""
    print(f"Running in TEST mode. Predicting for samples in: {test_metadata_path}")
    
    # Run General Model
    if selected_model in ['all', 'general']:
        print("\n" + "="*50)
        print("RUNNING GENERAL MODEL")
        print("="*50)
        X_train, X_test, y_train, y_test = prepare_general_model_data_test(data_loader, preprocessor, test_metadata_path)
        y_pred, general_model = run_general_model_unified(X_train, X_test, y_train, y_test, config, 
                                                         data_loader, preprocessor)

        # Mode-specific actions for test
        # Load the original test metadata to get the sample information
        test_metadata = pd.read_csv(test_metadata_path)
        pred_df = pd.DataFrame(y_pred, columns=pd.Index(data_loader.get_microbiome_columns()))
        result = pd.concat([test_metadata.reset_index(drop=True), pred_df.reset_index(drop=True)], axis=1)
        result.to_csv('predicted_microbiome_composition.csv', index=False)
        print("General model predictions saved to predicted_microbiome_composition.csv")
    
    # Run Seasonal Model
    if selected_model in ['all', 'seasonal']:
        print("\n" + "="*50)
        print("RUNNING SEASONAL MODEL")
        print("="*50)
        X_train, X_test, y_train, y_test = prepare_seasonal_model_data_test(data_loader, preprocessor, test_metadata_path)
        y_pred, seasonal_model = run_seasonal_model_unified(X_train, X_test, y_train, y_test, config, data_loader, preprocessor)
        # Mode-specific actions for test
        if len(y_pred) > 0:
            # For seasonal model, we need to reconstruct the original test metadata
            # Load the original test metadata to get the sample information
            test_metadata = pd.read_csv(test_metadata_path)
            pred_df = pd.DataFrame(y_pred, columns=pd.Index(data_loader.get_microbiome_columns()))
            result = pd.concat([test_metadata.reset_index(drop=True), pred_df.reset_index(drop=True)], axis=1)
            result.to_csv('predicted_microbiome_composition_seasonal_improved.csv', index=False)
            print("Seasonal model predictions saved to predicted_microbiome_composition_seasonal_improved.csv")
        else:
            print("No predictions available for seasonal model")
    
    # Run Time Series Model
    if selected_model in ['all', 'timeseries']:
        print("\n" + "="*50)
        print("RUNNING TIME SERIES MODEL")
        print("="*50)
        train_data, test_data, _, _ = prepare_timeseries_model_data_test(data_loader, preprocessor, test_metadata_path, config)
        y_pred, ts_model = run_timeseries_model_unified(train_data, test_data, config, 
                                                       data_loader, preprocessor)
        
        # Mode-specific actions for test
        # Fit CLR AR(1) operator and use it with last-observation blend
        train_metadata = data_loader.train_metadata
        train_microbiome = data_loader.train_data
        test_metadata = test_data['metadata']
        
        ts_model.fit_global_ar1_operator_clr(train_metadata, train_microbiome, ridge_lambda=5e-3)
        print("Using CLR AR(1) + last-observation blend for timeseries test mode...")
        y_pred = ts_model.predict_ar1_clr(train_metadata, train_microbiome, test_metadata, mix_with_last=0.7)
        # Load the original test metadata to get the sample information
        test_metadata = pd.read_csv(test_metadata_path)
        pred_df = pd.DataFrame(y_pred, columns=pd.Index(data_loader.get_microbiome_columns()))
        result = pd.concat([test_metadata.reset_index(drop=True), pred_df.reset_index(drop=True)], axis=1)
        result.to_csv('predicted_microbiome_composition_timeseries_improved.csv', index=False)
        print("Time series model predictions saved to predicted_microbiome_composition_timeseries_improved.csv")

    # Print dates summary
    try:
        last_train_date = pd.to_datetime(data_loader.train_metadata['collection_date']).max()
        test_metadata_full = pd.read_csv(test_metadata_path)
        last_test_date = pd.to_datetime(test_metadata_full['collection_date']).max()
        print(f"[Test Summary] Last train sample date: {last_train_date.date()} | Last test sample date: {last_test_date.date()}")
    except Exception as e:
        print(f"[Test Summary] Could not compute last train/test dates: {e}")


# ============================================================================
# MAIN ENTRYPOINT
# ============================================================================

def main():
    args = parse_args()
    print("MICROBIOME PREDICTION PROJECT")
    print("="*50)
    
    # Load configuration
    config = load_config()
    
    # Setup random state based on development mode
    dev_mode = setup_random_state(config)
    
    # Initialize components
    # If in test mode with flag, train using dev data (5096 samples)
    mode_for_training = 'dev' if (args.mode == 'test' and args.train_from_dev_in_test) else args.mode
    # CV and GRID modes use dev training data backbone
    if args.mode in ['cv', 'grid']:
        mode_for_training = 'dev'
    data_loader = DataLoader(mode=mode_for_training)
    preprocessor = DataPreprocessor()
    evaluator = ModelEvaluator()
    
    # Load and prepare data
    print("Loading data...")
    data_loader.load_data()
    data_summary = data_loader.get_data_summary()
    
    if args.mode in ['dev', 'test', 'grid', 'cv']:
        print("\nData Summary:")
        for key, value in data_summary.items():
            print(f"{key}: {value}")
    
    # Create models directory
    os.makedirs("models", exist_ok=True)
    
    if args.mode == 'dev':
        # Development mode: split train/test, evaluate
        all_results = run_development_mode(data_loader, preprocessor, config, evaluator, args.model, args.dev_temporal_split)
        
        # Quick evaluation summary
        print("\n" + "="*50)
        print("QUICK EVALUATION SUMMARY")
        print("="*50)
        # Remove empty results
        all_results = {k: v for k, v in all_results.items() if v}
        if all_results:
            for model_name, metrics in all_results.items():
                if metrics:
                    print(f"\n{model_name}:")
                    for metric, value in metrics.items():
                        print(f"  {metric}: {value:.4f}")
        else:
            print("No successful model results to evaluate")
    
    elif args.mode == 'test':
        # Test mode: train on all data, predict for test_metadata
        if not args.test_metadata:
            print("Error: You must provide a test metadata file in test mode.\nUsage: python3 main_new.py --mode test [--train_from_dev_in_test] my_test_metadata.csv")
            return
        run_test_mode(data_loader, preprocessor, config, args.test_metadata, args.model)
        # Attempt to create combined predictions if both files exist
        if args.model in ['all', 'seasonal', 'timeseries']:
            _write_combined_predictions(data_loader, args.test_metadata)
    
    elif args.mode == 'cv':
        # Cross-validation mode: supports general, seasonal, and timeseries
        data_loader.merge_data()
        # General model: 5 folds, grouped by baboon_id
        if args.model in ['general', 'all']:
            evaluator.cross_validate_general(data_loader, config, n_splits=5, group_by='baboon_id')
        # Seasonal model: 4 folds per season, grouped by baboon_id
        if args.model in ['seasonal', 'all']:
            evaluator.cross_validate_seasonal(data_loader, config, n_splits=4, group_by='baboon_id')
        # Time series: anchored expanding-window with 3 folds
        if args.model in ['timeseries', 'all']:
            evaluator.cross_validate_timeseries(data_loader, config, n_folds=3)
    
    elif args.mode == 'grid':
        # Grid search mode
        data_loader.merge_data()
        if args.model == 'general':
            base_cfg = config
            grid = [
                {'n_estimators': 300, 'max_depth': 8, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8},
                {'n_estimators': 500, 'max_depth': 10, 'learning_rate': 0.03, 'subsample': 0.85, 'colsample_bytree': 0.85},
                {'n_estimators': 400, 'max_depth': 9, 'learning_rate': 0.04, 'subsample': 0.9, 'colsample_bytree': 0.8},
                {'n_estimators': 350, 'max_depth': 8, 'learning_rate': 0.06, 'subsample': 0.8, 'colsample_bytree': 0.9},
            ]
            df = evaluator.grid_search_general(data_loader, base_cfg, grid, n_splits=5, group_by='baboon_id')
            print("\nTop candidates (by Bray-Curtis mean, then std):")
            print(df.head(5)[['bray_curtis_mean','bray_curtis_std','params']])
            print("\nIf you want, I can update config/models/general/params with the best candidate. Proceed to next model after? (yes/no)")
        elif args.model == 'seasonal':
            base_cfg = config
            grid = [
                {'n_estimators': 250, 'max_depth': 7, 'learning_rate': 0.06, 'subsample': 0.8, 'colsample_bytree': 0.8},
                {'n_estimators': 300, 'max_depth': 8, 'learning_rate': 0.05, 'subsample': 0.85, 'colsample_bytree': 0.85},
                {'n_estimators': 350, 'max_depth': 8, 'learning_rate': 0.04, 'subsample': 0.9, 'colsample_bytree': 0.8},
            ]
            df = evaluator.grid_search_seasonal(data_loader, base_cfg, grid, n_splits=4, group_by='baboon_id')
            print("\nTop candidates (by Bray-Curtis mean, then std):")
            if not df.empty:
                print(df.head(5)[['bray_curtis_mean','bray_curtis_std','params']])
                print("\nIf you want, I can update config/models/seasonal/*/params with the best candidate. Proceed to next model after? (yes/no)")
            else:
                print("No results produced for seasonal grid search.")
        elif args.model == 'timeseries':
            base_cfg = config
            grid = [
                {'sequence_length': 6, 'hidden_units': 64, 'dropout': 0.3, 'epochs': 30, 'batch_size': 32, 'learning_rate': 0.001},
                {'sequence_length': 4, 'hidden_units': 64, 'dropout': 0.3, 'epochs': 30, 'batch_size': 32, 'learning_rate': 0.0005},
                {'sequence_length': 4, 'hidden_units': 32, 'dropout': 0.2, 'epochs': 20, 'batch_size': 64, 'learning_rate': 0.001},
            ]
            df = evaluator.grid_search_timeseries(data_loader, base_cfg, grid, n_folds=3)
            print("\nTop candidates (by Bray-Curtis mean, then std):")
            if not df.empty:
                print(df.head(5)[['bray_curtis_mean','bray_curtis_std','params']])
                print("\nIf you want, I can update config/models/timeseries/params with the best candidate. Done with timeseries after? (yes/no)")
            else:
                print("No results produced for timeseries grid search.")


if __name__ == "__main__":
    main() 