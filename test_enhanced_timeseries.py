#!/usr/bin/env python3
"""
Test script for enhanced time series model
"""

import sys
import os
import yaml
import numpy as np
import pandas as pd
from typing import Dict, Any

# Add src to path
sys.path.append('src')

from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.models.timeseries_model import TimeSeriesModel
from src.evaluation import ModelEvaluator

def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def main():
    print("Testing Enhanced Time Series Model")
    print("="*50)
    
    # Load configuration
    config = load_config()
    
    # Initialize components
    data_loader = DataLoader(mode="dev")
    preprocessor = DataPreprocessor()
    evaluator = ModelEvaluator()
    
    # Load and prepare data
    print("Loading data...")
    data_loader.load_data()
    data_summary = data_loader.get_data_summary()
    
    print("\nData Summary:")
    for key, value in data_summary.items():
        print(f"{key}: {value}")
    
    # Prepare time series data
    print("\nPreparing time series data...")
    baboon_sequences = data_loader.get_baboon_sequences()
    metadata_features = data_loader.get_metadata_features()
    microbiome_cols = data_loader.get_microbiome_columns()
    
    # Prepare time series data with enhanced features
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
    print(f"Input shape: {X_train.shape}")
    print(f"Output shape: {y_train.shape}")
    
    # Initialize and train enhanced time series model
    print("\nTraining Enhanced Time Series Model...")
    ts_model = TimeSeriesModel(config)
    
    # Train the model
    history = ts_model.train(X_train, y_train, X_test, y_test)
    
    # Make predictions
    print("Making predictions...")
    y_pred = ts_model.predict(X_test)
    
    # Evaluate predictions
    print("Evaluating predictions...")
    metrics = evaluator.evaluate_predictions(y_test, y_pred, "Enhanced Time Series Model")
    
    # Print results
    print("\n" + "="*50)
    print("ENHANCED TIME SERIES MODEL RESULTS")
    print("="*50)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Save model
    os.makedirs("models", exist_ok=True)
    ts_model.save_model("models/enhanced_timeseries_model.h5")
    print(f"\nModel saved to models/enhanced_timeseries_model.h5")
    
    # Compare with previous results
    print("\n" + "="*50)
    print("COMPARISON WITH PREVIOUS RESULTS")
    print("="*50)
    print("Previous Time Series Model: 0.3693 (Bray-Curtis)")
    print(f"Enhanced Time Series Model: {metrics.get('bray_curtis_distance', 'N/A'):.4f}")
    
    improvement = 0.3693 - metrics.get('bray_curtis_distance', 0.3693)
    print(f"Improvement: {improvement:.4f}")
    
    if improvement > 0:
        print("✅ Enhanced model shows improvement!")
    else:
        print("❌ Enhanced model needs further tuning")

if __name__ == "__main__":
    main()
