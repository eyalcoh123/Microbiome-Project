"""
Test script to verify the setup is working correctly
"""

import sys
import os

# Add src to path
sys.path.append('src')

def test_imports():
    """Test that all modules can be imported"""
    print("Testing imports...")
    
    try:
        from src.data_loader import DataLoader
        print("✓ DataLoader imported successfully")
    except Exception as e:
        print(f"✗ Failed to import DataLoader: {e}")
        return False
    
    try:
        from src.preprocessing import DataPreprocessor
        print("✓ DataPreprocessor imported successfully")
    except Exception as e:
        print(f"✗ Failed to import DataPreprocessor: {e}")
        return False
    
    try:
        from src.models.general_model import GeneralModel
        print("✓ GeneralModel imported successfully")
    except Exception as e:
        print(f"✗ Failed to import GeneralModel: {e}")
        return False
    
    try:
        from src.models.seasonal_model import SeasonalModel
        print("✓ SeasonalModel imported successfully")
    except Exception as e:
        print(f"✗ Failed to import SeasonalModel: {e}")
        return False
    
    try:
        from src.models.timeseries_model import TimeSeriesModel
        print("✓ TimeSeriesModel imported successfully")
    except Exception as e:
        print(f"✗ Failed to import TimeSeriesModel: {e}")
        return False
    
    try:
        from src.evaluation import ModelEvaluator
        print("✓ ModelEvaluator imported successfully")
    except Exception as e:
        print(f"✗ Failed to import ModelEvaluator: {e}")
        return False
    
    return True

def test_data_loading():
    """Test data loading"""
    print("\nTesting data loading...")
    
    try:
        from src.data_loader import DataLoader
        data_loader = DataLoader()
        
        # Test loading data
        train_data, train_metadata = data_loader.load_data()
        print(f"✓ Data loaded successfully")
        print(f"  - Train data shape: {train_data.shape}")
        print(f"  - Metadata shape: {train_metadata.shape}")
        
        # Test merging data
        combined_data = data_loader.merge_data()
        print(f"✓ Data merged successfully")
        print(f"  - Combined data shape: {combined_data.shape}")
        
        # Test getting microbiome columns
        microbiome_cols = data_loader.get_microbiome_columns()
        print(f"✓ Microbiome columns extracted")
        print(f"  - Number of microbiome families: {len(microbiome_cols)}")
        
        # Test getting data summary
        summary = data_loader.get_data_summary()
        print(f"✓ Data summary generated")
        print(f"  - Total samples: {summary['total_samples']}")
        print(f"  - Unique baboons: {summary['unique_baboons']}")
        
        return True
        
    except Exception as e:
        print(f"✗ Data loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_preprocessing():
    """Test preprocessing"""
    print("\nTesting preprocessing...")
    
    try:
        from src.data_loader import DataLoader
        from src.preprocessing import DataPreprocessor
        
        data_loader = DataLoader()
        preprocessor = DataPreprocessor()
        
        # Load and prepare data
        X, y = data_loader.prepare_features_targets()
        print(f"✓ Features and targets prepared")
        print(f"  - Features shape: {X.shape}")
        print(f"  - Targets shape: {y.shape}")
        
        # Test data preparation
        X_train, X_test, y_train, y_test = preprocessor.prepare_data(X, y, test_size=0.1)
        print(f"✓ Data split successfully")
        print(f"  - Train set: {X_train.shape[0]} samples")
        print(f"  - Test set: {X_test.shape[0]} samples")
        
        return True
        
    except Exception as e:
        print(f"✗ Preprocessing failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model_initialization():
    """Test model initialization"""
    print("\nTesting model initialization...")
    
    try:
        import yaml
        from src.models.general_model import GeneralModel
        from src.models.seasonal_model import SeasonalModel
        from src.models.timeseries_model import TimeSeriesModel
        
        # Load config
        with open("config/config.yaml", 'r') as file:
            config = yaml.safe_load(file)
        
        # Test general model
        general_model = GeneralModel(config)
        print("✓ GeneralModel initialized successfully")
        
        # Test seasonal model
        seasonal_model = SeasonalModel(config)
        print("✓ SeasonalModel initialized successfully")
        
        # Test timeseries model
        timeseries_model = TimeSeriesModel(config)
        print("✓ TimeSeriesModel initialized successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Model initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("MICROBIOME PREDICTION PROJECT - SETUP TEST")
    print("="*50)
    
    # Check if data files exist
    print("Checking data files...")
    if os.path.exists("data/train_data.csv"):
        print("✓ train_data.csv found")
    else:
        print("✗ train_data.csv not found")
        return
    
    if os.path.exists("data/train_metadata.csv"):
        print("✓ train_metadata.csv found")
    else:
        print("✗ train_metadata.csv not found")
        return
    
    # Run tests
    tests = [
        test_imports,
        test_data_loading,
        test_preprocessing,
        test_model_initialization
    ]
    
    all_passed = True
    for test in tests:
        if not test():
            all_passed = False
    
    print("\n" + "="*50)
    if all_passed:
        print("✓ ALL TESTS PASSED! The setup is working correctly.")
        print("You can now run: python main_new.py")
    else:
        print("✗ SOME TESTS FAILED. Please check the errors above.")
    print("="*50)

if __name__ == "__main__":
    main() 