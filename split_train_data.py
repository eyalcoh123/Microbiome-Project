#!/usr/bin/env python3
"""
Script to split train data and metadata files by randomly selecting 1000 samples
and creating new files: train_test_data.csv and train_test_metadata.csv
"""

import pandas as pd
import numpy as np
import os

def split_train_data():
    """Split train data by randomly selecting 1000 samples"""
    
    print("Loading train data files...")
    
    # Load the original files
    train_data = pd.read_csv('data/train_data.csv')
    train_metadata = pd.read_csv('data/train_metadata.csv')
    
    print(f"Original train_data shape: {train_data.shape}")
    print(f"Original train_metadata shape: {train_metadata.shape}")
    
    # Verify that both files have the same number of rows
    if len(train_data) != len(train_metadata):
        raise ValueError(f"Number of rows don't match: train_data has {len(train_data)} rows, train_metadata has {len(train_metadata)} rows")
    
    print(f"Both files have {len(train_data)} samples")
    
    # Check if sample IDs match (regardless of order)
    train_data_samples = set(train_data['sample'])
    train_metadata_samples = set(train_metadata['sample'])
    
    if train_data_samples != train_metadata_samples:
        print("Warning: Sample IDs don't match between files!")
        print(f"Samples only in train_data: {len(train_data_samples - train_metadata_samples)}")
        print(f"Samples only in train_metadata: {len(train_metadata_samples - train_data_samples)}")
        print("Proceeding with intersection of samples...")
        
        # Use only samples that exist in both files
        common_samples = train_data_samples.intersection(train_metadata_samples)
        print(f"Common samples: {len(common_samples)}")
        
        # Filter both dataframes to only include common samples
        train_data = train_data[train_data['sample'].isin(common_samples)].reset_index(drop=True)
        train_metadata = train_metadata[train_metadata['sample'].isin(common_samples)].reset_index(drop=True)
        
        print(f"After filtering - train_data shape: {train_data.shape}")
        print(f"After filtering - train_metadata shape: {train_metadata.shape}")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Randomly select 1000 sample IDs
    all_samples = train_data['sample'].tolist()
    selected_sample_ids = np.random.choice(all_samples, size=1000, replace=False)
    
    print(f"Randomly selected {len(selected_sample_ids)} samples")
    
    # Create the test files with selected samples
    train_test_data = train_data[train_data['sample'].isin(selected_sample_ids)].copy()
    train_test_metadata = train_metadata[train_metadata['sample'].isin(selected_sample_ids)].copy()
    
    # Create the remaining train files (all samples except the selected ones)
    remaining_sample_ids = [s for s in all_samples if s not in selected_sample_ids]
    remaining_train_data = train_data[train_data['sample'].isin(remaining_sample_ids)].copy()
    remaining_train_metadata = train_metadata[train_metadata['sample'].isin(remaining_sample_ids)].copy()
    
    print(f"Train test data shape: {train_test_data.shape}")
    print(f"Train test metadata shape: {train_test_metadata.shape}")
    print(f"Remaining train data shape: {remaining_train_data.shape}")
    print(f"Remaining train metadata shape: {remaining_train_metadata.shape}")
    
    # Save the new files
    print("\nSaving files...")
    
    # Save test files
    train_test_data.to_csv('data/train_test_data.csv', index=False)
    train_test_metadata.to_csv('data/train_test_metadata.csv', index=False)
    
    # Backup original files and replace with remaining data
    print("Backing up original files...")
    os.rename('data/train_data.csv', 'data/train_data_original.csv')
    os.rename('data/train_metadata.csv', 'data/train_metadata_original.csv')
    
    # Save remaining data as new train files
    remaining_train_data.to_csv('data/train_data.csv', index=False)
    remaining_train_metadata.to_csv('data/train_metadata.csv', index=False)
    
    print("\nSplit completed successfully!")
    print("Files created:")
    print("- data/train_test_data.csv (1000 samples)")
    print("- data/train_test_metadata.csv (1000 samples)")
    print("- data/train_data.csv (5096 samples - remaining)")
    print("- data/train_metadata.csv (5096 samples - remaining)")
    print("\nOriginal files backed up as:")
    print("- data/train_data_original.csv")
    print("- data/train_metadata_original.csv")
    
    # Verify the split
    print("\nVerifying the split...")
    final_train_data = pd.read_csv('data/train_data.csv')
    final_train_metadata = pd.read_csv('data/train_metadata.csv')
    test_data = pd.read_csv('data/train_test_data.csv')
    test_metadata = pd.read_csv('data/train_test_metadata.csv')
    
    print(f"Final train data: {len(final_train_data)} samples")
    print(f"Final train metadata: {len(final_train_metadata)} samples")
    print(f"Test data: {len(test_data)} samples")
    print(f"Test metadata: {len(test_metadata)} samples")
    
    # Verify no overlap between train and test samples
    train_samples = set(final_train_data['sample'])
    test_samples = set(test_data['sample'])
    overlap = train_samples.intersection(test_samples)
    
    if len(overlap) == 0:
        print("✓ No overlap between train and test samples")
    else:
        print(f"⚠ Warning: {len(overlap)} samples found in both train and test sets")
    
    # Show some sample IDs from both sets
    print("\nSample IDs from train set (first 5):")
    for i, sample_id in enumerate(final_train_data['sample'].head()):
        print(f"  {i+1}. {sample_id}")
    
    print("\nSample IDs from test set (first 5):")
    for i, sample_id in enumerate(test_data['sample'].head()):
        print(f"  {i+1}. {sample_id}")

if __name__ == "__main__":
    split_train_data() 