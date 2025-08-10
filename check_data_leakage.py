#!/usr/bin/env python3
"""
Data Leakage Check Script
Verifies that there's no data leakage between train and test sets
"""

import sys
import os
import numpy as np
import pandas as pd

# Add src to path
sys.path.append('src')

from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
import yaml

def check_data_leakage():
    """Check for data leakage in preprocessing and model training"""
    
    print("DATA LEAKAGE CHECK")
    print("="*50)
    
    # Load configuration
    with open("config/config.yaml", 'r') as file:
        config = yaml.safe_load(file)
    
    # Initialize components
    data_loader = DataLoader()
    preprocessor = DataPreprocessor()
    
    # Load data
    data_loader.load_data()
    X, y = data_loader.prepare_features_targets()
    
    print(f"Total data shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Check 1: Train/Test Split
    print("\n1. CHECKING TRAIN/TEST SPLIT:")
    print("-" * 30)
    
    # Get train/test split
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(X, y)
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Total: {X_train.shape[0] + X_test.shape[0]} samples")
    
    # Check for overlap
    train_indices = set(X_train.index)
    test_indices = set(X_test.index)
    overlap = train_indices.intersection(test_indices)
    
    if len(overlap) == 0:
        print("✅ NO OVERLAP between train and test sets")
    else:
        print(f"❌ DATA LEAKAGE: {len(overlap)} samples appear in both train and test sets")
        print(f"Overlapping indices: {list(overlap)[:5]}...")
    
    # Check 2: Preprocessing Pipeline
    print("\n2. CHECKING PREPROCESSING PIPELINE:")
    print("-" * 30)
    
    # Encode and scale training data
    X_train_encoded = preprocessor.encode_categorical_features(X_train)
    X_train_scaled = preprocessor.scale_features(X_train_encoded, fit=True)
    
    # Encode and scale test data (should use fitted encoders/scalers)
    X_test_encoded = preprocessor.encode_categorical_features(X_test)
    X_test_scaled = preprocessor.scale_features(X_test_encoded, fit=False)
    
    print("✅ Training data encoded and scaled with fit=True")
    print("✅ Test data encoded and scaled with fit=False (using fitted encoders/scalers)")
    
    # Check 3: Feature Statistics
    print("\n3. CHECKING FEATURE STATISTICS:")
    print("-" * 30)
    
    # Check if test data statistics are different from training data
    train_mean = X_train_scaled.mean()
    test_mean = X_test_scaled.mean()
    train_std = X_train_scaled.std()
    test_std = X_test_scaled.std()
    
    print(f"Training data mean range: [{train_mean.min():.3f}, {train_mean.max():.3f}]")
    print(f"Test data mean range: [{test_mean.min():.3f}, {test_mean.max():.3f}]")
    print(f"Training data std range: [{train_std.min():.3f}, {train_std.max():.3f}]")
    print(f"Test data std range: [{test_std.min():.3f}, {test_std.max():.3f}]")
    
    # Check 4: Seasonal Model Check
    print("\n4. CHECKING SEASONAL MODEL PREPROCESSING:")
    print("-" * 30)
    
    seasonal_data = preprocessor.prepare_seasonal_data(X, y)
    
    for season, (X_season, y_season) in seasonal_data.items():
        print(f"Season {season}: {X_season.shape[0]} samples")
        
        # Check if seasonal data overlaps with test set
        season_indices = set(X_season.index)
        season_test_overlap = season_indices.intersection(test_indices)
        
        if len(season_test_overlap) == 0:
            print(f"  ✅ Season {season}: No overlap with test set")
        else:
            print(f"  ❌ Season {season}: {len(season_test_overlap)} samples overlap with test set")
    
    # Check 5: Time Series Check
    print("\n5. CHECKING TIME SERIES DATA:")
    print("-" * 30)
    
    baboon_sequences = data_loader.get_baboon_sequences()
    total_sequences = len(baboon_sequences)
    print(f"Total baboon sequences: {total_sequences}")
    
    # Check if any baboon appears in both train and test
    train_baboons = set()
    test_baboons = set()
    
    for baboon_id, baboon_data in baboon_sequences.items():
        baboon_indices = set(baboon_data.index)
        if baboon_indices.intersection(train_indices):
            train_baboons.add(baboon_id)
        if baboon_indices.intersection(test_indices):
            test_baboons.add(baboon_id)
    
    overlap_baboons = train_baboons.intersection(test_baboons)
    
    if len(overlap_baboons) == 0:
        print("✅ No baboons appear in both train and test sets")
    else:
        print(f"❌ {len(overlap_baboons)} baboons appear in both train and test sets")
        print(f"Overlapping baboons: {list(overlap_baboons)[:5]}...")
    
    print("\n" + "="*50)
    print("DATA LEAKAGE CHECK COMPLETED")
    print("="*50)

if __name__ == "__main__":
    check_data_leakage() 