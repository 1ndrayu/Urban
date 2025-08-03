import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
try:
    from urban_neural_network import UrbanPredictor, UrbanNeuralNetwork
    from urban_data_analyzer import UrbanDataAnalyzer
    from urban_intervention_predictor import UrbanInterventionPredictor
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Urban Planning Neural Network",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🏙️ Urban Planning Neural Network</h1>', unsafe_allow_html=True)
    st.markdown("### Analyze eccentric urban data and predict intervention impacts")
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["📊 Data Analysis", "🤖 Model Training", "🎯 Intervention Predictor", "📈 Results Dashboard"]
    )
    
    if page == "📊 Data Analysis":
        data_analysis_page()
    elif page == "🤖 Model Training":
        model_training_page()
    elif page == "🎯 Intervention Predictor":
        intervention_predictor_page()
    elif page == "📈 Results Dashboard":
        results_dashboard_page()

def data_analysis_page():
    st.header("📊 Urban Data Analysis")
    st.markdown("Analyze your urban planning data with comprehensive visualizations and insights.")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload your urban data CSV file",
        type=['csv'],
        help="Upload a CSV file containing urban planning data"
    )
    
    if uploaded_file is not None:
        try:
            # Load data
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Data loaded successfully! Shape: {df.shape}")
            
            # Store in session state
            st.session_state['data'] = df
            st.session_state['data_loaded'] = True
            
            # Basic info
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📋 Data Overview")
                st.write(f"**Shape:** {df.shape}")
                st.write(f"**Columns:** {len(df.columns)}")
                st.write(f"**Memory usage:** {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            
            with col2:
                st.subheader("📊 Data Types")
                dtype_counts = df.dtypes.value_counts()
                fig = px.pie(values=dtype_counts.values, names=dtype_counts.index, title="Data Types Distribution")
                st.plotly_chart(fig, use_container_width=True)
            
            # Analysis options
            st.subheader("🔍 Analysis Options")
            analysis_type = st.selectbox(
                "Choose analysis type:",
                ["Basic Statistics", "Correlation Analysis", "Temporal Analysis", 
                 "Spatial Analysis", "Cluster Analysis", "Feature Importance"]
            )
            
            if analysis_type == "Basic Statistics":
                show_basic_statistics(df)
            elif analysis_type == "Correlation Analysis":
                show_correlation_analysis(df)
            elif analysis_type == "Temporal Analysis":
                show_temporal_analysis(df)
            elif analysis_type == "Spatial Analysis":
                show_spatial_analysis(df)
            elif analysis_type == "Cluster Analysis":
                show_cluster_analysis(df)
            elif analysis_type == "Feature Importance":
                show_feature_importance(df)
                
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")

def show_basic_statistics(df):
    st.subheader("📈 Basic Statistics")
    
    # Numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        st.write("**Numeric Columns Statistics:**")
        st.dataframe(df[numeric_cols].describe())
        
        # Distribution plots
        st.write("**Distribution Plots:**")
        selected_col = st.selectbox("Select column for distribution plot:", numeric_cols)
        
        fig = px.histogram(df, x=selected_col, title=f"Distribution of {selected_col}")
        st.plotly_chart(fig, use_container_width=True)
    
    # Categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        st.write("**Categorical Columns:**")
        for col in categorical_cols:
            st.write(f"**{col}:**")
            value_counts = df[col].value_counts()
            st.dataframe(value_counts.head(10))
            
            # Bar plot
            fig = px.bar(x=value_counts.head(10).index, y=value_counts.head(10).values,
                        title=f"Top 10 values in {col}")
            st.plotly_chart(fig, use_container_width=True)

def show_correlation_analysis(df):
    st.subheader("🔗 Correlation Analysis")
    
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) > 1:
        # Correlation matrix
        corr_matrix = numeric_df.corr()
        
        # Heatmap
        fig = px.imshow(corr_matrix, 
                       title="Correlation Matrix",
                       color_continuous_scale='RdBu',
                       aspect="auto")
        st.plotly_chart(fig, use_container_width=True)
        
        # Strong correlations
        st.write("**Strong Correlations (|r| > 0.5):**")
        strong_corrs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > 0.5:
                    strong_corrs.append({
                        'Variable 1': corr_matrix.columns[i],
                        'Variable 2': corr_matrix.columns[j],
                        'Correlation': corr_value
                    })
        
        if strong_corrs:
            strong_corr_df = pd.DataFrame(strong_corrs)
            st.dataframe(strong_corr_df.sort_values('Correlation', key=abs, ascending=False))
        else:
            st.info("No strong correlations found (|r| > 0.5)")

def show_temporal_analysis(df):
    st.subheader("⏰ Temporal Analysis")
    
    # Find time-related columns
    time_cols = [col for col in df.columns if 'time' in col.lower() or 'date' in col.lower() or 'hour' in col.lower()]
    
    if time_cols:
        st.write(f"**Time-related columns found:** {time_cols}")
        
        selected_time_col = st.selectbox("Select time column:", time_cols)
        
        # Key metrics to analyze
        key_metrics = ['Spontaneous_Interaction_Index', 'Social_Vibe_Score']
        available_metrics = [m for m in key_metrics if m in df.columns]
        
        if available_metrics:
            for metric in available_metrics:
                if metric in df.columns:
                    # Group by time and calculate mean
                    time_analysis = df.groupby(selected_time_col)[metric].agg(['mean', 'std', 'count']).reset_index()
                    
                    # Plot
                    fig = px.line(time_analysis, x=selected_time_col, y='mean',
                                title=f'{metric} by {selected_time_col}',
                                error_y='std')
                    st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No time-related columns found in the dataset.")

def show_spatial_analysis(df):
    st.subheader("🗺️ Spatial Analysis")
    
    # Find location-related columns
    location_cols = [col for col in df.columns if 'location' in col.lower() or 'micro' in col.lower()]
    
    if location_cols:
        st.write(f"**Location-related columns found:** {location_cols}")
        
        selected_location_col = st.selectbox("Select location column:", location_cols)
        
        # Key metrics to analyze
        key_metrics = ['Spontaneous_Interaction_Index', 'Social_Vibe_Score']
        available_metrics = [m for m in key_metrics if m in df.columns]
        
        if available_metrics:
            for metric in available_metrics:
                if metric in df.columns:
                    # Group by location and calculate statistics
                    location_stats = df.groupby(selected_location_col)[metric].agg(['mean', 'std', 'count']).reset_index()
                    
                    # Plot
                    fig = px.bar(location_stats, x=selected_location_col, y='mean',
                               title=f'{metric} by {selected_location_col}',
                               error_y='std')
                    st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No location-related columns found in the dataset.")

def show_cluster_analysis(df):
    st.subheader("🎯 Cluster Analysis")
    
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    
    numeric_df = df.select_dtypes(include=[np.number])
    
    if len(numeric_df.columns) > 1:
        # Standardize data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(numeric_df)
        
        # PCA for visualization
        pca = PCA(n_components=2)
        pca_data = pca.fit_transform(scaled_data)
        
        # K-means clustering
        n_clusters = st.slider("Number of clusters:", 2, 8, 3)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(scaled_data)
        
        # Plot clusters
        cluster_df = pd.DataFrame({
            'PC1': pca_data[:, 0],
            'PC2': pca_data[:, 1],
            'Cluster': clusters
        })
        
        fig = px.scatter(cluster_df, x='PC1', y='PC2', color='Cluster',
                        title=f'Cluster Analysis (PCA) - {n_clusters} clusters',
                        color_continuous_scale='viridis')
        st.plotly_chart(fig, use_container_width=True)
        
        # Cluster analysis
        df_with_clusters = df.copy()
        df_with_clusters['Cluster'] = clusters
        
        st.write("**Cluster Analysis Results:**")
        for cluster in range(n_clusters):
            cluster_data = df_with_clusters[df_with_clusters['Cluster'] == cluster]
            st.write(f"**Cluster {cluster}** (Size: {len(cluster_data)}):")
            
            # Show key metrics if available
            key_metrics = ['Spontaneous_Interaction_Index', 'Social_Vibe_Score']
            for metric in key_metrics:
                if metric in cluster_data.columns:
                    st.write(f"  - Avg {metric}: {cluster_data[metric].mean():.2f}")
    else:
        st.info("Insufficient numeric columns for clustering analysis.")

def show_feature_importance(df):
    st.subheader("🎯 Feature Importance")
    
    target_vars = ['Spontaneous_Interaction_Index', 'Social_Vibe_Score']
    available_targets = [t for t in target_vars if t in df.columns]
    
    if available_targets:
        numeric_df = df.select_dtypes(include=[np.number])
        feature_cols = [col for col in numeric_df.columns if col not in target_vars]
        
        if feature_cols:
            selected_target = st.selectbox("Select target variable:", available_targets)
            
            # Calculate correlations with target
            correlations = numeric_df[feature_cols].corrwith(numeric_df[selected_target]).abs()
            correlations = correlations.sort_values(ascending=True)
            
            # Plot feature importance
            fig = px.bar(x=correlations.values, y=correlations.index, orientation='h',
                        title=f'Feature Importance for {selected_target}',
                        labels={'x': 'Absolute Correlation', 'y': 'Features'})
            st.plotly_chart(fig, use_container_width=True)
            
            # Top features
            st.write("**Top 5 Most Important Features:**")
            top_features = correlations.nlargest(5)
            for feature, corr in top_features.items():
                st.write(f"  - {feature}: {corr:.3f}")
    else:
        st.info("No target variables found for feature importance analysis.")

def model_training_page():
    st.header("🤖 Neural Network Model Training")
    st.markdown("Train a neural network model on your urban planning data.")
    
    # Check if data is loaded
    if 'data_loaded' not in st.session_state or not st.session_state['data_loaded']:
        st.warning("⚠️ Please load data in the Data Analysis page first.")
        return
    
    df = st.session_state['data']
    
    # Model configuration
    st.subheader("⚙️ Model Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        hidden_sizes = st.text_input(
            "Hidden layer sizes (comma-separated):",
            value="128,64,32",
            help="Enter the number of neurons in each hidden layer"
        )
        learning_rate = st.number_input(
            "Learning rate:",
            min_value=0.0001,
            max_value=0.1,
            value=0.001,
            step=0.0001,
            format="%.4f"
        )
    
    with col2:
        batch_size = st.selectbox(
            "Batch size:",
            [16, 32, 64, 128],
            index=1
        )
        epochs = st.slider(
            "Number of epochs:",
            min_value=10,
            max_value=500,
            value=100,
            step=10
        )
        dropout_rate = st.slider(
            "Dropout rate:",
            min_value=0.0,
            max_value=0.5,
            value=0.2,
            step=0.1
        )
    
    # Target selection
    st.subheader("🎯 Target Variables")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) >= 2:
        target_columns = st.multiselect(
            "Select target variables:",
            numeric_cols,
            default=numeric_cols[-2:] if len(numeric_cols) >= 2 else numeric_cols
        )
    else:
        st.error("Need at least 2 numeric columns for training.")
        return
    
    if not target_columns:
        st.error("Please select at least one target variable.")
        return
    
    # Training button
    if st.button("🚀 Start Training", type="primary"):
        with st.spinner("Training model..."):
            try:
                # Parse hidden sizes
                hidden_sizes_list = [int(x.strip()) for x in hidden_sizes.split(',')]
                
                # Create model config
                model_config = {
                    'hidden_sizes': hidden_sizes_list,
                    'learning_rate': learning_rate,
                    'batch_size': batch_size,
                    'epochs': epochs,
                    'dropout_rate': dropout_rate
                }
                
                # Initialize predictor
                predictor = UrbanPredictor(model_config)
                
                # Create temporary CSV file
                temp_csv = "temp_urban_data.csv"
                df.to_csv(temp_csv, index=False)
                
                # Train model
                train_losses, test_losses = predictor.train_model(temp_csv, target_columns)
                
                # Store results in session state
                st.session_state['model'] = predictor
                st.session_state['train_losses'] = train_losses
                st.session_state['test_losses'] = test_losses
                st.session_state['model_trained'] = True
                st.session_state['target_columns'] = target_columns
                
                # Save model
                import torch
                torch.save(predictor.model.state_dict(), 'urban_model.pth')
                
                st.success("✅ Model trained successfully!")
                
                # Show training progress
                show_training_progress(train_losses, test_losses)
                
            except Exception as e:
                st.error(f"Error during training: {str(e)}")

def show_training_progress(train_losses, test_losses):
    st.subheader("📈 Training Progress")
    
    # Create progress plot
    epochs = range(1, len(train_losses) + 1)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=train_losses, mode='lines', name='Training Loss'))
    fig.add_trace(go.Scatter(x=epochs, y=test_losses, mode='lines', name='Validation Loss'))
    
    fig.update_layout(
        title="Training History",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Final metrics
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Final Training Loss", f"{train_losses[-1]:.4f}")
    with col2:
        st.metric("Final Validation Loss", f"{test_losses[-1]:.4f}")

def intervention_predictor_page():
    st.header("🎯 Urban Intervention Predictor")
    st.markdown("Predict the impact of urban interventions using your trained model.")
    
    # Check if model is trained
    if 'model_trained' not in st.session_state or not st.session_state['model_trained']:
        st.warning("⚠️ Please train a model first in the Model Training page.")
        return
    
    # Load trained model
    try:
        predictor = UrbanInterventionPredictor()
        st.success("✅ Trained model loaded successfully!")
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return
    
    # Base scenario
    st.subheader("🏗️ Base Scenario")
    st.markdown("Define the base urban scenario before intervention.")
    
    # Create base scenario form
    base_scenario = {}
    
    col1, col2 = st.columns(2)
    
    with col1:
        base_scenario['Micro_Location_ID'] = st.text_input("Micro Location ID:", value="A1B2C3")
        base_scenario['Time_Hour'] = st.slider("Time Hour:", 0, 23, 14)
        base_scenario['Day_of_Week'] = st.slider("Day of Week (0=Monday):", 0, 6, 2)
        base_scenario['Temperature'] = st.number_input("Temperature (°C):", -10.0, 50.0, 22.0)
        base_scenario['Humidity'] = st.slider("Humidity:", 0.0, 1.0, 0.6)
    
    with col2:
        base_scenario['Pedestrian_Flow'] = st.slider("Pedestrian Flow:", 0, 100, 15)
        base_scenario['Ambient_Noise_Level'] = st.slider("Ambient Noise Level (dB):", 30, 100, 65)
        base_scenario['Lighting_Level'] = st.slider("Lighting Level:", 0.0, 1.0, 0.7)
        base_scenario['Proximity_to_Transit'] = st.slider("Proximity to Transit:", 0.0, 1.0, 0.3)
        base_scenario['Green_Space_Proximity'] = st.slider("Green Space Proximity:", 0.0, 1.0, 0.8)
    
    # Intervention selection
    st.subheader("🎨 Intervention Options")
    
    intervention_type = st.selectbox(
        "Select intervention type:",
        ["Art Installation", "Seating Arrangement", "Lighting Change", "Music Addition"]
    )
    
    # Intervention parameters based on type
    intervention_params = {}
    
    if intervention_type == "Art Installation":
        col1, col2, col3 = st.columns(3)
        with col1:
            intervention_params['type'] = st.selectbox("Installation Type:", ["sculpture", "mural", "interactive"])
        with col2:
            intervention_params['size'] = st.selectbox("Size:", ["small", "medium", "large"])
        with col3:
            intervention_params['color'] = st.selectbox("Color:", ["neutral", "vibrant", "monochrome"])
    
    elif intervention_type == "Seating Arrangement":
        col1, col2, col3 = st.columns(3)
        with col1:
            intervention_params['bench_count'] = st.slider("Bench Count:", 1, 10, 3)
        with col2:
            intervention_params['arrangement'] = st.selectbox("Arrangement:", ["linear", "circular", "scattered"])
        with col3:
            intervention_params['material'] = st.selectbox("Material:", ["wood", "metal", "stone"])
    
    elif intervention_type == "Lighting Change":
        col1, col2, col3 = st.columns(3)
        with col1:
            intervention_params['intensity'] = st.selectbox("Intensity:", ["low", "medium", "high"])
        with col2:
            intervention_params['color'] = st.selectbox("Color:", ["warm", "cool", "neutral"])
        with col3:
            intervention_params['type'] = st.selectbox("Type:", ["ambient", "directional", "accent"])
    
    elif intervention_type == "Music Addition":
        col1, col2, col3 = st.columns(3)
        with col1:
            intervention_params['genre'] = st.selectbox("Genre:", ["ambient", "jazz", "classical", "pop"])
        with col2:
            intervention_params['volume'] = st.selectbox("Volume:", ["low", "medium", "high"])
        with col3:
            intervention_params['tempo'] = st.selectbox("Tempo:", ["slow", "moderate", "fast"])
    
    # Predict button
    if st.button("🔮 Predict Impact", type="primary"):
        with st.spinner("Predicting intervention impact..."):
            try:
                # Map intervention type to internal format
                intervention_map = {
                    "Art Installation": "art_installation",
                    "Seating Arrangement": "seating_arrangement",
                    "Lighting Change": "lighting_change",
                    "Music Addition": "music_addition"
                }
                
                intervention_type_internal = intervention_map[intervention_type]
                
                # Make prediction
                prediction = predictor.predict_intervention_impact(
                    base_scenario, intervention_type_internal, intervention_params
                )
                
                # Display results
                st.subheader("📊 Prediction Results")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Spontaneous Interaction Index", f"{prediction[0]:.2f}")
                with col2:
                    st.metric("Social Vibe Score", f"{prediction[1]:.2f}")
                
                # Visual representation
                fig = go.Figure()
                fig.add_trace(go.Indicator(
                    mode="gauge+number+delta",
                    value=prediction[0],
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Spontaneous Interaction Index"},
                    gauge={'axis': {'range': [0, 10]},
                           'bar': {'color': "darkblue"},
                           'steps': [{'range': [0, 3], 'color': "lightgray"},
                                    {'range': [3, 7], 'color': "gray"},
                                    {'range': [7, 10], 'color': "darkgray"}]}
                ))
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Interpretation
                st.subheader("💡 Interpretation")
                if prediction[0] > 7:
                    st.success("High potential for spontaneous interactions!")
                elif prediction[0] > 4:
                    st.info("Moderate potential for spontaneous interactions.")
                else:
                    st.warning("Low potential for spontaneous interactions.")
                
                if prediction[1] > 7:
                    st.success("Excellent social vibe expected!")
                elif prediction[1] > 4:
                    st.info("Good social vibe expected.")
                else:
                    st.warning("Limited social vibe expected.")
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")

def results_dashboard_page():
    st.header("📈 Results Dashboard")
    st.markdown("View comprehensive results and insights from your urban analysis.")
    
    # Check if we have results
    has_data = 'data_loaded' in st.session_state and st.session_state['data_loaded']
    has_model = 'model_trained' in st.session_state and st.session_state['model_trained']
    
    if not has_data and not has_model:
        st.warning("⚠️ No results available. Please load data and train a model first.")
        return
    
    # Summary metrics
    st.subheader("📊 Summary Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    if has_data:
        df = st.session_state['data']
        with col1:
            st.metric("Data Points", len(df))
        with col2:
            st.metric("Features", len(df.columns))
        with col3:
            numeric_cols = len(df.select_dtypes(include=[np.number]).columns)
            st.metric("Numeric Features", numeric_cols)
        with col4:
            categorical_cols = len(df.select_dtypes(include=['object']).columns)
            st.metric("Categorical Features", categorical_cols)
    
    if has_model:
        with col1:
            final_train_loss = st.session_state['train_losses'][-1]
            st.metric("Final Training Loss", f"{final_train_loss:.4f}")
        with col2:
            final_test_loss = st.session_state['test_losses'][-1]
            st.metric("Final Validation Loss", f"{final_test_loss:.4f}")
        with col3:
            epochs = len(st.session_state['train_losses'])
            st.metric("Training Epochs", epochs)
        with col4:
            target_count = len(st.session_state['target_columns'])
            st.metric("Target Variables", target_count)
    
    # Data insights
    if has_data:
        st.subheader("🔍 Data Insights")
        
        df = st.session_state['data']
        
        # Key metrics distribution
        key_metrics = ['Spontaneous_Interaction_Index', 'Social_Vibe_Score']
        available_metrics = [m for m in key_metrics if m in df.columns]
        
        if available_metrics:
            col1, col2 = st.columns(2)
            
            for i, metric in enumerate(available_metrics):
                with col1 if i == 0 else col2:
                    fig = px.histogram(df, x=metric, title=f"{metric} Distribution")
                    st.plotly_chart(fig, use_container_width=True)
        
        # Correlation heatmap
        numeric_df = df.select_dtypes(include=[np.number])
        if len(numeric_df.columns) > 1:
            st.subheader("🔗 Feature Correlations")
            corr_matrix = numeric_df.corr()
            fig = px.imshow(corr_matrix, 
                           title="Correlation Matrix",
                           color_continuous_scale='RdBu')
            st.plotly_chart(fig, use_container_width=True)
    
    # Model performance
    if has_model:
        st.subheader("🤖 Model Performance")
        
        # Training history
        train_losses = st.session_state['train_losses']
        test_losses = st.session_state['test_losses']
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(1, len(train_losses) + 1)), 
                                    y=train_losses, mode='lines', name='Training Loss'))
        fig.add_trace(go.Scatter(x=list(range(1, len(test_losses) + 1)), 
                                    y=test_losses, mode='lines', name='Validation Loss'))
        
        fig.update_layout(
            title="Training History",
            xaxis_title="Epoch",
            yaxis_title="Loss"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Performance metrics
        st.write("**Model Performance:**")
        st.write(f"- Training completed in {len(train_losses)} epochs")
        st.write(f"- Final training loss: {train_losses[-1]:.4f}")
        st.write(f"- Final validation loss: {test_losses[-1]:.4f}")
        
        if train_losses[-1] > test_losses[-1]:
            st.warning("⚠️ Model may be overfitting (training loss > validation loss)")
        else:
            st.success("✅ Model shows good generalization")

if __name__ == "__main__":
    main() 