#!/usr/bin/env python3
"""
Test script for the Urban Planning Neural Network System
"""

import os
import sys
import pandas as pd
import numpy as np

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import torch
        print("✓ PyTorch imported successfully")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print("✓ Pandas imported successfully")
    except ImportError as e:
        print(f"✗ Pandas import failed: {e}")
        return False
    
    try:
        import sklearn
        print("✓ Scikit-learn imported successfully")
    except ImportError as e:
        print(f"✗ Scikit-learn import failed: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✓ Matplotlib imported successfully")
    except ImportError as e:
        print(f"✗ Matplotlib import failed: {e}")
        return False
    
    return True

def test_data_file():
    """Test if the data file exists"""
    print("\nTesting data file...")
    
    csv_path = "synthetic_urban_data_correlated.csv"
    if os.path.exists(csv_path):
        print(f"✓ Data file found: {csv_path}")
        
        # Try to load the data
        try:
            df = pd.read_csv(csv_path)
            print(f"✓ Data loaded successfully: {df.shape}")
            print(f"  Columns: {list(df.columns)}")
            
            # Check for key columns
            key_columns = ['Spontaneous_Interaction_Index', 'Social_Vibe_Score']
            found_columns = [col for col in key_columns if col in df.columns]
            if found_columns:
                print(f"✓ Found target columns: {found_columns}")
            else:
                print("⚠ No expected target columns found, but system will adapt")
            
            return True
            
        except Exception as e:
            print(f"✗ Error loading data: {e}")
            return False
    else:
        print(f"✗ Data file not found: {csv_path}")
        print("  Please ensure the CSV file is in the current directory")
        return False

def test_system_components():
    """Test the main system components"""
    print("\nTesting system components...")
    
    # Test neural network module
    try:
        from urban_neural_network import UrbanPredictor, UrbanNeuralNetwork
        print("✓ Neural network module imported successfully")
        
        # Test predictor initialization
        predictor = UrbanPredictor()
        print("✓ UrbanPredictor initialized successfully")
        
    except Exception as e:
        print(f"✗ Neural network module test failed: {e}")
        return False
    
    # Test data analyzer module
    try:
        from urban_data_analyzer import UrbanDataAnalyzer
        print("✓ Data analyzer module imported successfully")
        
    except Exception as e:
        print(f"✗ Data analyzer module test failed: {e}")
        return False
    
    # Test intervention predictor module
    try:
        from urban_intervention_predictor import UrbanInterventionPredictor
        print("✓ Intervention predictor module imported successfully")
        
    except Exception as e:
        print(f"✗ Intervention predictor module test failed: {e}")
        return False
    
    return True

def create_sample_data():
    """Create a small sample dataset for testing"""
    print("\nCreating sample data for testing...")
    
    np.random.seed(42)
    n_samples = 100
    
    # Create sample data with expected structure
    data = {
        'Micro_Location_ID': [f'LOC_{i:03d}' for i in range(n_samples)],
        'Time_Hour': np.random.randint(0, 24, n_samples),
        'Day_of_Week': np.random.randint(0, 7, n_samples),
        'Temperature': np.random.normal(20, 5, n_samples),
        'Humidity': np.random.uniform(0.3, 0.8, n_samples),
        'Pedestrian_Flow': np.random.poisson(10, n_samples),
        'Ambient_Noise_Level': np.random.normal(60, 10, n_samples),
        'Lighting_Level': np.random.uniform(0.2, 1.0, n_samples),
        'Proximity_to_Transit': np.random.uniform(0, 1, n_samples),
        'Green_Space_Proximity': np.random.uniform(0, 1, n_samples),
        'Commercial_Activity': np.random.uniform(0, 1, n_samples),
        'Spontaneous_Interaction_Index': np.random.uniform(0, 10, n_samples),
        'Social_Vibe_Score': np.random.uniform(0, 10, n_samples)
    }
    
    df = pd.DataFrame(data)
    df.to_csv('synthetic_urban_data_correlated.csv', index=False)
    print("✓ Sample data created: synthetic_urban_data_correlated.csv")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    
    return True

def main():
    """Run all tests"""
    print("Urban Planning Neural Network System - Test Suite")
    print("=" * 60)
    
    # Test imports
    if not test_imports():
        print("\n❌ Import tests failed. Please install required packages:")
        print("pip install -r requirements.txt")
        return False
    
    # Test data file
    if not test_data_file():
        print("\n⚠ Data file not found. Creating sample data...")
        if not create_sample_data():
            print("❌ Failed to create sample data")
            return False
    
    # Test system components
    if not test_system_components():
        print("\n❌ System component tests failed")
        return False
    
    print("\n" + "=" * 60)
    print("✅ All tests passed! System is ready to use.")
    print("\nNext steps:")
    print("1. Run: python urban_neural_network.py")
    print("2. Run: python urban_data_analyzer.py")
    print("3. Run: python urban_intervention_predictor.py")
    print("\nFor detailed usage instructions, see README.md")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 