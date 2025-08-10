"""
Data loading and preprocessing module for microbiome prediction
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
import yaml

# Set random state for reproducibility
np.random.seed(42)
import os


class DataLoader:
    """Class for loading and preprocessing microbiome data"""
    
    def __init__(self, config_path: str = "config/config.yaml", mode: str = "dev"):
        """Initialize DataLoader with configuration and mode"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.mode = mode  # "dev" or "test"
        self.train_data = None
        self.train_metadata = None
        self.combined_data = None
        
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load train data and metadata based on mode"""
        print(f"Loading data in {self.mode} mode...")
        
        # Get the appropriate data paths based on mode
        if self.mode == "dev":
            train_data_path = self.config['data']['dev']['train_data_path']
            train_metadata_path = self.config['data']['dev']['train_metadata_path']
        elif self.mode == "test":
            train_data_path = self.config['data']['test']['train_data_path']
            train_metadata_path = self.config['data']['test']['train_metadata_path']
        else:
            raise ValueError(f"Invalid mode: {self.mode}. Must be 'dev' or 'test'")
        
        # Load microbiome data
        self.train_data = pd.read_csv(train_data_path)
        print(f"Loaded microbiome data: {self.train_data.shape}")
        
        # Load metadata
        self.train_metadata = pd.read_csv(train_metadata_path)
        print(f"Loaded metadata: {self.train_metadata.shape}")
        
        return self.train_data, self.train_metadata
    
    def merge_data(self) -> pd.DataFrame:
        """Merge microbiome data with metadata"""
        if self.train_data is None or self.train_metadata is None:
            self.load_data()
        
        # Ensure data is loaded
        if self.train_data is None or self.train_metadata is None:
            raise ValueError("Failed to load data")
        
        # Merge on sample column
        self.combined_data = self.train_data.merge(
            self.train_metadata, 
            on='sample', 
            how='inner'
        )
        
        print(f"Merged data shape: {self.combined_data.shape}")
        return self.combined_data
    
    def get_microbiome_columns(self) -> List[str]:
        """Get list of microbiome family columns"""
        if self.train_data is None:
            self.load_data()
        
        # Ensure data is loaded
        if self.train_data is None:
            raise ValueError("Failed to load train data")
        
        # Exclude 'sample' column, all others are microbiome families
        microbiome_cols = [col for col in self.train_data.columns if col != 'sample']
        return microbiome_cols
    
    def get_metadata_features(self) -> List[str]:
        """Get list of metadata features for prediction"""
        return self.config['preprocessing']['metadata_features']
    
    def get_categorical_features(self) -> List[str]:
        """Get list of categorical features"""
        return self.config['preprocessing']['categorical_features']
    
    def prepare_features_targets(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Prepare features (X) and targets (y) for modeling"""
        if self.combined_data is None:
            self.merge_data()
        
        # Ensure data is merged
        if self.combined_data is None:
            raise ValueError("Failed to merge data")
        
        # Get microbiome columns (targets)
        microbiome_cols = self.get_microbiome_columns()
        
        # Get metadata features
        metadata_features = self.get_metadata_features()
        
        # Prepare features (X)
        X = self.combined_data[metadata_features].copy()
        # print(X)
        
        # Prepare targets (y) - microbiome composition
        y = self.combined_data[microbiome_cols].copy()
        
        # Ensure we return DataFrames
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if not isinstance(y, pd.DataFrame):
            y = pd.DataFrame(y)
        
        print(f"Features shape: {X.shape}")
        print(f"Targets shape: {y.shape}")
        
        return X, y
    
    def get_data_summary(self) -> Dict:
        """Get summary statistics of the data"""
        if self.combined_data is None:
            self.merge_data()
        
        # Ensure data is merged
        if self.combined_data is None:
            raise ValueError("Failed to merge data")
        
        summary = {
            'total_samples': len(self.combined_data),
            'unique_baboons': self.combined_data['baboon_id'].nunique(),
            'date_range': {
                'start': self.combined_data['collection_date'].min(),
                'end': self.combined_data['collection_date'].max()
            },
            'season_distribution': self.combined_data['season'].value_counts().to_dict(),
            'sex_distribution': self.combined_data['sex'].value_counts().to_dict(),
            'microbiome_families': len(self.get_microbiome_columns())
        }
        
        return summary
    
    def get_baboon_sequences(self) -> Dict[str, pd.DataFrame]:
        """Get time series data for each baboon"""
        if self.combined_data is None:
            self.merge_data()
        
        # Ensure data is merged
        if self.combined_data is None:
            raise ValueError("Failed to merge data")
        
        # Convert collection_date to datetime
        data = self.combined_data.copy()
        data['collection_date'] = pd.to_datetime(data['collection_date'])
        
        # Sort by baboon_id and collection_date
        data = data.sort_values(['baboon_id', 'collection_date'])
        
        # Group by baboon_id
        baboon_sequences = {}
        for baboon_id in data['baboon_id'].unique():
            baboon_data = data[data['baboon_id'] == baboon_id].copy()
            baboon_sequences[baboon_id] = baboon_data
        
        return baboon_sequences 
    
    def split_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train and test sets"""
        from sklearn.model_selection import train_test_split
        X, y = self.prepare_features_targets()
        if X is None or y is None or len(X) == 0 or len(y) == 0:
            if X is None or y is None or len(X) == 0 or len(y) == 0:
                raise ValueError("Features and targets must not be empty.")
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=None)
            return X_train, X_test, y_train, y_test