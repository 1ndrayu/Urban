import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class UrbanDataset(Dataset):
    """Custom dataset for urban planning data"""
    def __init__(self, features, targets):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

class UrbanNeuralNetwork(nn.Module):
    """Neural network for urban planning predictions"""
    def __init__(self, input_size, hidden_sizes, output_size, dropout_rate=0.2):
        super(UrbanNeuralNetwork, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_size),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)

class UrbanDataProcessor:
    """Process and prepare urban data for neural network"""
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        self.target_columns = []
        
    def load_and_preprocess(self, csv_path):
        """Load and preprocess the urban data"""
        print(f"Loading data from {csv_path}...")
        df = pd.read_csv(csv_path)
        print(f"Data shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Display basic info
        print("\nData Info:")
        print(df.info())
        print("\nFirst few rows:")
        print(df.head())
        
        return df
    
    def prepare_features(self, df):
        """Prepare features for the neural network"""
        # Identify numeric and categorical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        print(f"\nNumeric columns: {numeric_cols}")
        print(f"Categorical columns: {categorical_cols}")
        
        # Handle categorical variables
        encoded_df = df.copy()
        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                encoded_df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
            else:
                encoded_df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        # Handle time columns if they exist
        time_cols = [col for col in df.columns if 'time' in col.lower() or 'date' in col.lower()]
        for col in time_cols:
            if col in df.columns:
                encoded_df[col] = pd.to_datetime(df[col]).dt.hour  # Extract hour as feature
        
        # Scale numeric features
        numeric_features = encoded_df.select_dtypes(include=[np.number])
        scaled_features = self.scaler.fit_transform(numeric_features)
        
        # Create feature DataFrame
        feature_df = pd.DataFrame(scaled_features, columns=numeric_features.columns)
        
        return feature_df, encoded_df
    
    def split_targets(self, df, target_columns=None):
        """Split features and targets"""
        if target_columns is None:
            # Default target columns for urban planning
            target_columns = ['Spontaneous_Interaction_Index', 'Social_Vibe_Score']
        
        # Find available target columns
        available_targets = [col for col in target_columns if col in df.columns]
        if not available_targets:
            # If none of the specified targets exist, use the last few columns
            available_targets = df.columns[-2:].tolist()
        
        print(f"Using target columns: {available_targets}")
        
        feature_cols = [col for col in df.columns if col not in available_targets]
        
        X = df[feature_cols]
        y = df[available_targets]
        
        return X, y

class UrbanPredictor:
    """Main class for urban planning predictions"""
    def __init__(self, model_config=None):
        self.model_config = model_config or {
            'hidden_sizes': [128, 64, 32],
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 100,
            'dropout_rate': 0.2
        }
        self.processor = UrbanDataProcessor()
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
    
    def train_model(self, csv_path, target_columns=None):
        """Train the neural network model"""
        # Load and preprocess data
        df = self.processor.load_and_preprocess(csv_path)
        feature_df, encoded_df = self.processor.prepare_features(df)
        X, y = self.processor.split_targets(encoded_df, target_columns)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Create datasets
        train_dataset = UrbanDataset(X_train.values, y_train.values)
        test_dataset = UrbanDataset(X_test.values, y_test.values)
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.model_config['batch_size'], 
            shuffle=True
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=self.model_config['batch_size'], 
            shuffle=False
        )
        
        # Initialize model
        input_size = X_train.shape[1]
        output_size = y_train.shape[1]
        
        self.model = UrbanNeuralNetwork(
            input_size=input_size,
            hidden_sizes=self.model_config['hidden_sizes'],
            output_size=output_size,
            dropout_rate=self.model_config['dropout_rate']
        ).to(self.device)
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(
            self.model.parameters(), 
            lr=self.model_config['learning_rate']
        )
        
        # Training loop
        print(f"\nTraining model for {self.model_config['epochs']} epochs...")
        train_losses = []
        test_losses = []
        
        for epoch in range(self.model_config['epochs']):
            # Training
            self.model.train()
            train_loss = 0
            for batch_features, batch_targets in train_loader:
                batch_features = batch_features.to(self.device)
                batch_targets = batch_targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_features)
                loss = criterion(outputs, batch_targets)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation
            self.model.eval()
            test_loss = 0
            with torch.no_grad():
                for batch_features, batch_targets in test_loader:
                    batch_features = batch_features.to(self.device)
                    batch_targets = batch_targets.to(self.device)
                    
                    outputs = self.model(batch_features)
                    loss = criterion(outputs, batch_targets)
                    test_loss += loss.item()
            
            train_losses.append(train_loss / len(train_loader))
            test_losses.append(test_loss / len(test_loader))
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{self.model_config['epochs']}], "
                      f"Train Loss: {train_losses[-1]:.4f}, "
                      f"Test Loss: {test_losses[-1]:.4f}")
        
        # Evaluate model
        self.evaluate_model(test_loader, y.columns.tolist())
        
        # Plot training history
        self.plot_training_history(train_losses, test_losses)
        
        return train_losses, test_losses
    
    def evaluate_model(self, test_loader, target_names):
        """Evaluate the trained model"""
        self.model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_features, batch_targets in test_loader:
                batch_features = batch_features.to(self.device)
                outputs = self.model(batch_features)
                
                all_predictions.extend(outputs.cpu().numpy())
                all_targets.extend(batch_targets.numpy())
        
        predictions = np.array(all_predictions)
        targets = np.array(all_targets)
        
        print("\nModel Evaluation:")
        for i, target_name in enumerate(target_names):
            mse = mean_squared_error(targets[:, i], predictions[:, i])
            r2 = r2_score(targets[:, i], predictions[:, i])
            print(f"{target_name}:")
            print(f"  MSE: {mse:.4f}")
            print(f"  R² Score: {r2:.4f}")
        
        # Plot predictions vs actual
        self.plot_predictions_vs_actual(predictions, targets, target_names)
    
    def plot_training_history(self, train_losses, test_losses):
        """Plot training history"""
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Training Loss')
        plt.plot(test_losses, label='Validation Loss')
        plt.title('Training History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_predictions_vs_actual(self, predictions, targets, target_names):
        """Plot predictions vs actual values"""
        n_targets = len(target_names)
        fig, axes = plt.subplots(1, n_targets, figsize=(5*n_targets, 5))
        
        if n_targets == 1:
            axes = [axes]
        
        for i, target_name in enumerate(target_names):
            axes[i].scatter(targets[:, i], predictions[:, i], alpha=0.6)
            axes[i].plot([targets[:, i].min(), targets[:, i].max()], 
                        [targets[:, i].min(), targets[:, i].max()], 'r--', lw=2)
            axes[i].set_xlabel('Actual')
            axes[i].set_ylabel('Predicted')
            axes[i].set_title(f'{target_name}: Predictions vs Actual')
            axes[i].grid(True)
        
        plt.tight_layout()
        plt.savefig('predictions_vs_actual.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def predict_urban_intervention(self, intervention_data):
        """Predict the impact of urban interventions"""
        if self.model is None:
            raise ValueError("Model must be trained first!")
        
        # Preprocess intervention data
        processed_data = self.processor.prepare_features(intervention_data)[0]
        
        # Make prediction
        self.model.eval()
        with torch.no_grad():
            features = torch.FloatTensor(processed_data.values).to(self.device)
            predictions = self.model(features)
        
        return predictions.cpu().numpy()

def main():
    """Main function to run the urban neural network"""
    print("Urban Planning Neural Network")
    print("=" * 40)
    
    # Initialize predictor
    predictor = UrbanPredictor()
    
    # Train model
    csv_path = "synthetic_urban_data_correlated.csv"
    
    try:
        train_losses, test_losses = predictor.train_model(csv_path)
        print("\nTraining completed successfully!")
        
        # Save the trained model
        torch.save(predictor.model.state_dict(), 'urban_model.pth')
        print("Model saved as 'urban_model.pth'")
        
    except FileNotFoundError:
        print(f"Error: Could not find {csv_path}")
        print("Please ensure the CSV file is in the current directory.")
    except Exception as e:
        print(f"Error during training: {str(e)}")

if __name__ == "__main__":
    main() 