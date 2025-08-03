# Urban Planning Neural Network System

This system provides a comprehensive neural network model for analyzing eccentric urban planning data, focusing on social dynamics and human-centric metrics like spontaneous interaction indices and social vibe scores.

## 🏗️ System Overview

The system consists of three main components:

1. **Neural Network Model** (`urban_neural_network.py`) - Trains and evaluates the neural network
2. **Data Analyzer** (`urban_data_analyzer.py`) - Comprehensive data analysis and visualization
3. **Intervention Predictor** (`urban_intervention_predictor.py`) - Predicts the impact of urban interventions

## 🎯 Key Features

### Web Application Interface
- **📊 Interactive Data Analysis**: Upload CSV files and explore data with dynamic visualizations
- **🤖 Real-time Model Training**: Configure neural networks and monitor training progress live
- **🎯 Intervention Testing**: Test urban interventions with interactive forms and instant predictions
- **📈 Beautiful Visualizations**: Plotly charts and interactive dashboards
- **🔄 Session Management**: Maintain state across different analysis steps

### Eccentric Urban Metrics
- **Spontaneous Interaction Index**: Likelihood of friendly interactions between strangers (0-10)
- **Social Vibe Score**: General energy and atmosphere of an area (0-10)
- **Pedestrian Flow Direction**: Vector indicating dominant movement patterns
- **Micro-location tracking**: 2x2 meter granular spatial analysis
- **Temporal patterns**: High-frequency time-series data

### Neural Network Architecture
- **Multi-layer perceptron** with batch normalization and dropout
- **Adaptive architecture** that adjusts to your data structure
- **GPU acceleration** support for faster training
- **Comprehensive evaluation** with MSE and R² metrics

## 📦 Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure your data file `synthetic_urban_data_correlated.csv` is in the working directory.

## 🚀 Usage

### Option 1: Web Application (Recommended)

Launch the interactive Streamlit web app:

```bash
# Install dependencies
pip install -r requirements.txt

# Run the web app
python run_app.py
```

Or directly with Streamlit:
```bash
streamlit run app.py
```

The web app provides:
- **📊 Data Analysis**: Upload and analyze your urban data with interactive visualizations
- **🤖 Model Training**: Configure and train neural networks with real-time progress tracking
- **🎯 Intervention Predictor**: Test urban interventions and see their predicted impact

### Option 2: Command Line Interface

#### 1. Train the Neural Network

```bash
python urban_neural_network.py
```

This will:
- Load and preprocess your urban data
- Train a neural network model
- Generate training history plots
- Save the trained model as `urban_model.pth`
- Display evaluation metrics

#### 2. Analyze Your Data

```bash
python urban_data_analyzer.py
```

This comprehensive analysis includes:
- **Basic statistics** and data exploration
- **Correlation analysis** with heatmap visualization
- **Temporal patterns** analysis
- **Spatial patterns** analysis
- **Cluster analysis** to identify urban zones
- **Feature importance** analysis for key metrics

#### 3. Predict Urban Interventions

```bash
python urban_intervention_predictor.py
```

This allows you to:
- Test different urban intervention scenarios
- Compare the impact of various interventions
- Get recommendations for optimal interventions
- Predict changes in social dynamics

## 📊 Expected Data Structure

Your CSV file should contain columns that capture the eccentric urban metrics:

### Core Metrics (Target Variables)
- `Spontaneous_Interaction_Index` (0-10 scale)
- `Social_Vibe_Score` (0-10 scale)

### Feature Variables
- **Spatial**: `Micro_Location_ID`, coordinates, proximity metrics
- **Temporal**: `Time_Hour`, `Day_of_Week`, `Date`
- **Environmental**: `Temperature`, `Humidity`, `Lighting_Level`
- **Social**: `Pedestrian_Flow`, `Ambient_Noise_Level`
- **Infrastructure**: `Proximity_to_Transit`, `Green_Space_Proximity`
- **Intervention flags**: `Art_Installation_Present`, `Music_Present`, etc.

## 🎨 Example Urban Interventions

The system can predict the impact of various interventions:

### Art Installations
```python
intervention = {
    'type': 'sculpture',
    'size': 'medium',
    'color': 'vibrant'
}
```

### Seating Arrangements
```python
intervention = {
    'bench_count': 3,
    'arrangement': 'circular',
    'material': 'wood'
}
```

### Lighting Changes
```python
intervention = {
    'intensity': 'medium',
    'color': 'warm',
    'type': 'ambient'
}
```

### Music Addition
```python
intervention = {
    'genre': 'ambient',
    'volume': 'low',
    'tempo': 'slow'
}
```

## 📈 Output Files

The system generates several visualization files:

- `training_history.png` - Neural network training progress
- `predictions_vs_actual.png` - Model performance visualization
- `correlation_heatmap.png` - Feature correlations
- `temporal_analysis_*.png` - Time-based patterns
- `spatial_analysis_*.png` - Location-based patterns
- `cluster_analysis.png` - Urban zone clustering
- `feature_importance.png` - Key feature analysis

## 🔧 Customization

### Model Configuration
You can customize the neural network in `urban_neural_network.py`:

```python
model_config = {
    'hidden_sizes': [128, 64, 32],  # Network architecture
    'learning_rate': 0.001,         # Learning rate
    'batch_size': 32,               # Batch size
    'epochs': 100,                  # Training epochs
    'dropout_rate': 0.2             # Dropout for regularization
}
```

### Target Variables
Specify which columns to predict:

```python
target_columns = ['Spontaneous_Interaction_Index', 'Social_Vibe_Score']
```

## 🧠 Model Architecture

The neural network uses:
- **Input layer**: Adapts to your feature count
- **Hidden layers**: Configurable with ReLU activation
- **Batch normalization**: For stable training
- **Dropout**: For regularization
- **Output layer**: Predicts target variables

## 📋 Requirements

- Python 3.7+
- PyTorch 1.9+
- pandas 1.3+
- scikit-learn 1.0+
- matplotlib 3.4+
- seaborn 0.11+

## 🎯 Use Cases

### Urban Planners
- Predict the social impact of design changes
- Optimize public space layouts
- Test intervention scenarios before implementation

### Researchers
- Analyze urban social dynamics
- Study human behavior patterns
- Generate insights for urban theory

### Policy Makers
- Evidence-based urban interventions
- Data-driven decision making
- Impact assessment of urban policies

## 🔍 Troubleshooting

### Common Issues

1. **File not found**: Ensure `synthetic_urban_data_correlated.csv` is in the working directory
2. **Memory issues**: Reduce batch size or use smaller network architecture
3. **Poor performance**: Check data quality and feature scaling
4. **GPU issues**: The system automatically falls back to CPU if GPU is unavailable

### Data Quality Tips

- Ensure numeric columns don't contain text
- Handle missing values appropriately
- Scale features if they have very different ranges
- Include diverse scenarios in your training data

## 📚 Advanced Usage

### Custom Interventions
Create your own intervention scenarios by modifying the parameters in `urban_intervention_predictor.py`.

### Batch Predictions
Use the trained model to predict multiple scenarios at once by creating a DataFrame with multiple rows.

### Model Persistence
The trained model is saved as `urban_model.pth` and can be loaded for future predictions without retraining.

## 🤝 Contributing

This system is designed to be extensible. You can:
- Add new intervention types
- Implement different neural network architectures
- Create custom evaluation metrics
- Add new visualization types

## 📄 License

This project is open source and available under the MIT License. 