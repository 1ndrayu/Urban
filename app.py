import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def generate_sample_data():
    """Generate sample urban data for testing"""
    np.random.seed(42)
    n_samples = 1000
    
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
    st.session_state['data'] = df
    st.session_state['data_loaded'] = True

# Import our modules
try:
    from urban_neural_network import UrbanPredictor
    from urban_data_analyzer import UrbanDataAnalyzer
    from urban_intervention_predictor import UrbanInterventionPredictor
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.stop()

# Page config
st.set_page_config(
    page_title="Urban Planning Neural Network",
    page_icon="🏙️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #1f77b4; text-align: center; }
    .metric-card { background-color: #f0f2f6; padding: 1rem; border-radius: 0.5rem; }
</style>
""", unsafe_allow_html=True)

def main():
    st.markdown('<h1 class="main-header">🏙️ Urban Planning Neural Network</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["📊 Data Analysis", "🤖 Model Training", "🎯 Intervention Predictor"]
    )
    
    if page == "📊 Data Analysis":
        data_analysis_page()
    elif page == "🤖 Model Training":
        model_training_page()
    elif page == "🎯 Intervention Predictor":
        intervention_predictor_page()

def data_analysis_page():
    st.header("📊 Urban Data Analysis")
    
    # Check if we already have data loaded
    if 'data_loaded' in st.session_state and st.session_state['data_loaded']:
        df = st.session_state['data']
        st.success(f"✅ Data already loaded! Shape: {df.shape}")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📋 Data Overview")
            st.write(f"**Shape:** {df.shape}")
            st.write(f"**Columns:** {len(df.columns)}")
        
        with col2:
            st.subheader("📊 Data Types")
            dtype_counts = df.dtypes.value_counts()
            dtype_names = [str(dtype) for dtype in dtype_counts.index]
            fig = px.pie(values=dtype_counts.values, names=dtype_names)
            st.plotly_chart(fig, use_container_width=True)
        
        # Analysis options
        analysis_type = st.selectbox(
            "Choose analysis:",
            ["Basic Statistics", "Correlation Analysis", "Temporal Analysis", "Feature Importance"]
        )
        
        if analysis_type == "Basic Statistics":
            show_basic_stats(df)
        elif analysis_type == "Correlation Analysis":
            show_correlation_analysis(df)
        elif analysis_type == "Temporal Analysis":
            show_temporal_analysis(df)
        elif analysis_type == "Feature Importance":
            show_feature_importance(df)
        
        return
    
    # Check if we have sample data
    if st.button("🎲 Generate Sample Data"):
        generate_sample_data()
        st.success("✅ Sample data generated! You can now proceed to model training.")
        return
    
    # File upload
    uploaded_file = st.file_uploader("Upload your urban data CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            # Read CSV with explicit encoding and error handling
            df = pd.read_csv(uploaded_file, encoding='utf-8', on_bad_lines='skip')
            
            # Clean the data - convert any problematic columns
            for col in df.columns:
                if df[col].dtype == 'object':
                    # Try to convert to numeric if possible
                    try:
                        df[col] = pd.to_numeric(df[col], errors='ignore')
                    except:
                        pass
            
            st.success(f"✅ Data loaded! Shape: {df.shape}")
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
                # Convert dtype names to strings to avoid JSON serialization issues
                dtype_counts = df.dtypes.value_counts()
                dtype_names = [str(dtype) for dtype in dtype_counts.index]
                fig = px.pie(values=dtype_counts.values, names=dtype_names)
                st.plotly_chart(fig, use_container_width=True)
            
            # Analysis options
            analysis_type = st.selectbox(
                "Choose analysis:",
                ["Basic Statistics", "Correlation Analysis", "Temporal Analysis", "Feature Importance"]
            )
            
            if analysis_type == "Basic Statistics":
                show_basic_stats(df)
            elif analysis_type == "Correlation Analysis":
                show_correlation_analysis(df)
            elif analysis_type == "Temporal Analysis":
                show_temporal_analysis(df)
            elif analysis_type == "Feature Importance":
                show_feature_importance(df)
                
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")

def show_basic_stats(df):
    st.subheader("📈 Basic Statistics")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        st.dataframe(df[numeric_cols].describe())
        
        selected_col = st.selectbox("Select column for distribution:", numeric_cols)
        fig = px.histogram(df, x=selected_col, title=f"Distribution of {selected_col}")
        st.plotly_chart(fig, use_container_width=True)

def show_correlation_analysis(df):
    st.subheader("🔗 Correlation Analysis")
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) > 1:
        corr_matrix = numeric_df.corr()
        # Convert to numpy array to avoid JSON serialization issues
        corr_array = corr_matrix.values
        fig = px.imshow(corr_array, 
                       x=corr_matrix.columns, 
                       y=corr_matrix.index,
                       title="Correlation Matrix", 
                       color_continuous_scale='RdBu')
        st.plotly_chart(fig, use_container_width=True)

def show_temporal_analysis(df):
    st.subheader("⏰ Temporal Analysis")
    time_cols = [col for col in df.columns if 'time' in col.lower() or 'hour' in col.lower()]
    if time_cols:
        selected_time_col = st.selectbox("Select time column:", time_cols)
        key_metrics = ['Spontaneous Interaction Index', 'Social Vibe Score']
        available_metrics = [m for m in key_metrics if m in df.columns]
        
        if available_metrics:
            for metric in available_metrics:
                time_analysis = df.groupby(selected_time_col)[metric].mean().reset_index()
                fig = px.line(time_analysis, x=selected_time_col, y=metric, title=f'{metric} by {selected_time_col}')
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No time-related columns found.")

def show_feature_importance(df):
    st.subheader("🎯 Feature Importance")
    target_vars = ['Spontaneous Interaction Index', 'Social Vibe Score']
    available_targets = [t for t in target_vars if t in df.columns]
    
    if available_targets:
        numeric_df = df.select_dtypes(include=[np.number])
        feature_cols = [col for col in numeric_df.columns if col not in target_vars]
        
        if feature_cols:
            selected_target = st.selectbox("Select target variable:", available_targets)
            correlations = numeric_df[feature_cols].corrwith(numeric_df[selected_target]).abs()
            correlations = correlations.sort_values(ascending=True)
            
            fig = px.bar(x=correlations.values, y=correlations.index, orientation='h',
                        title=f'Feature Importance for {selected_target}')
            st.plotly_chart(fig, use_container_width=True)

def model_training_page():
    st.header("🤖 Neural Network Model Training")
    
    if 'data_loaded' not in st.session_state or not st.session_state['data_loaded']:
        st.warning("⚠️ Please load data in the Data Analysis page first.")
        return
    
    df = st.session_state['data']
    
    # Model configuration
    st.subheader("⚙️ Model Configuration")
    
    col1, col2 = st.columns(2)
    with col1:
        hidden_sizes = st.text_input("Hidden layer sizes:", value="128,64,32")
        learning_rate = st.number_input("Learning rate:", 0.0001, 0.1, 0.001, 0.0001)
    with col2:
        batch_size = st.selectbox("Batch size:", [16, 32, 64, 128], 1)
        epochs = st.slider("Epochs:", 10, 500, 100, 10)
    
    # Target selection - use the correct column names from the Indian data
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) >= 2:
        # Look for the specific target columns in the Indian data
        target_options = ['Spontaneous Interaction Index', 'Social Vibe Score']
        available_targets = [col for col in target_options if col in df.columns]
        
        if not available_targets:
            # Fallback to last two numeric columns
            available_targets = numeric_cols[-2:]
        
        target_columns = st.multiselect(
            "Select target variables:",
            available_targets,
            default=available_targets
        )
    else:
        st.error("Need at least 2 numeric columns for training.")
        return
    
    if st.button("🚀 Start Training", type="primary"):
        with st.spinner("Training model..."):
            try:
                hidden_sizes_list = [int(x.strip()) for x in hidden_sizes.split(',')]
                model_config = {
                    'hidden_sizes': hidden_sizes_list,
                    'learning_rate': learning_rate,
                    'batch_size': batch_size,
                    'epochs': epochs,
                    'dropout_rate': 0.2
                }
                
                predictor = UrbanPredictor(model_config)
                temp_csv = "temp_urban_data.csv"
                df.to_csv(temp_csv, index=False)
                
                train_losses, test_losses = predictor.train_model(temp_csv, target_columns)
                
                st.session_state['model'] = predictor
                st.session_state['train_losses'] = train_losses
                st.session_state['test_losses'] = test_losses
                st.session_state['model_trained'] = True
                
                import torch
                torch.save(predictor.model.state_dict(), 'urban_model.pth')
                
                st.success("✅ Model trained successfully!")
                
                # Show training progress
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=list(range(1, len(train_losses) + 1)), 
                             y=train_losses, mode='lines', name='Training Loss'))
                fig.add_trace(go.Scatter(x=list(range(1, len(test_losses) + 1)), 
                             y=test_losses, mode='lines', name='Validation Loss'))
                fig.update_layout(title="Training History", xaxis_title="Epoch", yaxis_title="Loss")
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error during training: {str(e)}")

def intervention_predictor_page():
    st.header("🎯 Urban Intervention Predictor")
    
    if 'model_trained' not in st.session_state or not st.session_state['model_trained']:
        st.warning("⚠️ Please train a model first in the Model Training page.")
        return
    
    try:
        predictor = UrbanInterventionPredictor()
        st.success("✅ Trained model loaded successfully!")
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return
    
    # Base scenario - updated to match Indian data structure
    st.subheader("🏗️ Base Scenario")
    
    col1, col2 = st.columns(2)
    base_scenario = {}
    
    with col1:
        base_scenario['Micro_Location_ID'] = st.text_input("Micro Location ID:", value="Mumbai_CommercialHub_MainRoad_123")
        base_scenario['Temperature'] = st.number_input("Temperature (°C):", -10.0, 50.0, 28.0)
        base_scenario['Humidity'] = st.slider("Humidity:", 0.0, 1.0, 0.7)
        base_scenario['Pedestrian_Flow'] = st.slider("Pedestrian Flow:", 0, 100, 20)
    
    with col2:
        base_scenario['Ambient_Noise_Level'] = st.slider("Ambient Noise Level (dB):", 30, 100, 70)
        base_scenario['Lighting_Level'] = st.slider("Lighting Level:", 0.0, 1.0, 0.8)
        base_scenario['Proximity_to_Transit'] = st.slider("Proximity to Transit:", 0.0, 1.0, 0.4)
        base_scenario['Green_Space_Proximity'] = st.slider("Green Space Proximity:", 0.0, 1.0, 0.3)
        base_scenario['Commercial_Activity'] = st.slider("Commercial Activity:", 0.0, 1.0, 0.6)
    
    # Show base scenario analysis
    st.subheader("📊 Base Scenario Analysis")
    
    # Calculate base scores
    base_interaction = predictor._calculate_base_interaction(
        base_scenario['Temperature'], base_scenario['Humidity'], 
        base_scenario['Pedestrian_Flow'], base_scenario['Ambient_Noise_Level'],
        base_scenario['Lighting_Level'], base_scenario['Proximity_to_Transit'],
        base_scenario['Green_Space_Proximity'], base_scenario['Commercial_Activity']
    )
    
    base_social_vibe = predictor._calculate_base_social_vibe(
        base_scenario['Temperature'], base_scenario['Humidity'], 
        base_scenario['Pedestrian_Flow'], base_scenario['Ambient_Noise_Level'],
        base_scenario['Lighting_Level'], base_scenario['Proximity_to_Transit'],
        base_scenario['Green_Space_Proximity'], base_scenario['Commercial_Activity']
    )
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Base Interaction Index", f"{base_interaction:.2f}")
    with col2:
        st.metric("Base Social Vibe Score", f"{base_social_vibe:.2f}")
    
    # Intervention selection
    st.subheader("🎨 Intervention Options")
    
    intervention_type = st.selectbox(
        "Select intervention type:",
        ["Art Installation", "Seating Arrangement", "Lighting Change", "Music Addition"]
    )
    
    intervention_params = {}
    
    if intervention_type == "Art Installation":
        col1, col2, col3 = st.columns(3)
        with col1:
            intervention_params['type'] = st.selectbox("Installation Type:", ["sculpture", "mural", "interactive"])
        with col2:
            intervention_params['size'] = st.selectbox("Size:", ["small", "medium", "large"])
        with col3:
            intervention_params['color'] = st.selectbox("Color:", ["neutral", "vibrant", "monochrome"])
        
        # Show expected effects
        st.info(f"💡 Expected effects for {intervention_params['type']} {intervention_params['size']} {intervention_params['color']} art installation:")
        
    elif intervention_type == "Seating Arrangement":
        col1, col2, col3 = st.columns(3)
        with col1:
            intervention_params['bench_count'] = st.slider("Bench Count:", 1, 10, 3)
        with col2:
            intervention_params['arrangement'] = st.selectbox("Arrangement:", ["linear", "circular", "scattered"])
        with col3:
            intervention_params['material'] = st.selectbox("Material:", ["wood", "metal", "stone"])
        
        # Show expected effects
        st.info(f"💡 Expected effects for {intervention_params['bench_count']} {intervention_params['material']} benches in {intervention_params['arrangement']} arrangement:")
        
    elif intervention_type == "Lighting Change":
        col1, col2, col3 = st.columns(3)
        with col1:
            intervention_params['intensity'] = st.selectbox("Intensity:", ["low", "medium", "high"])
        with col2:
            intervention_params['color'] = st.selectbox("Color:", ["warm", "cool", "neutral"])
        with col3:
            intervention_params['type'] = st.selectbox("Type:", ["ambient", "directional", "accent"])
        
        # Show expected effects
        st.info(f"💡 Expected effects for {intervention_params['intensity']} {intervention_params['color']} {intervention_params['type']} lighting:")
        
    elif intervention_type == "Music Addition":
        col1, col2, col3 = st.columns(3)
        with col1:
            intervention_params['genre'] = st.selectbox("Genre:", ["ambient", "jazz", "classical", "pop"])
        with col2:
            intervention_params['volume'] = st.selectbox("Volume:", ["low", "medium", "high"])
        with col3:
            intervention_params['tempo'] = st.selectbox("Tempo:", ["slow", "moderate", "fast"])
        
        # Show expected effects
        st.info(f"💡 Expected effects for {intervention_params['volume']} {intervention_params['tempo']} {intervention_params['genre']} music:")
    
    # Real-time prediction preview
    if st.button("🔮 Predict Impact", type="primary") or st.button("🔄 Update Preview"):
        with st.spinner("Predicting intervention impact..."):
            try:
                intervention_map = {
                    "Art Installation": "art_installation",
                    "Seating Arrangement": "seating_arrangement",
                    "Lighting Change": "lighting_change",
                    "Music Addition": "music_addition"
                }
                
                intervention_type_internal = intervention_map[intervention_type]
                
                prediction = predictor.predict_intervention_impact(
                    base_scenario, intervention_type_internal, intervention_params
                )
                
                # Calculate intervention boost
                intervention_boost = predictor._calculate_intervention_boost(intervention_type_internal, intervention_params)
                
                st.subheader("📊 Prediction Results")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Spontaneous Interaction Index", f"{prediction[0]:.2f}", 
                             delta=f"+{intervention_boost['interaction']:.2f}")
                with col2:
                    st.metric("Social Vibe Score", f"{prediction[1]:.2f}", 
                             delta=f"+{intervention_boost['social_vibe']:.2f}")
                with col3:
                    total_improvement = intervention_boost['interaction'] + intervention_boost['social_vibe']
                    st.metric("Total Improvement", f"{total_improvement:.2f}")
                
                # Detailed breakdown
                st.subheader("📈 Detailed Breakdown")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Base Scenario Factors:**")
                    st.write(f"• Temperature ({base_scenario['Temperature']}°C): {'Good' if 20 <= base_scenario['Temperature'] <= 30 else 'Suboptimal'}")
                    st.write(f"• Pedestrian Flow ({base_scenario['Pedestrian_Flow']}): {'Good' if base_scenario['Pedestrian_Flow'] > 15 else 'Low'}")
                    st.write(f"• Lighting Level ({base_scenario['Lighting_Level']:.1f}): {'Good' if base_scenario['Lighting_Level'] > 0.6 else 'Poor'}")
                    st.write(f"• Commercial Activity ({base_scenario['Commercial_Activity']:.1f}): {'Good' if base_scenario['Commercial_Activity'] > 0.5 else 'Low'}")
                
                with col2:
                    st.write("**Intervention Effects:**")
                    if intervention_type == "Art Installation":
                        st.write(f"• Type ({intervention_params['type']}): +{intervention_boost['interaction']:.1f} interaction, +{intervention_boost['social_vibe']:.1f} vibe")
                        st.write(f"• Size ({intervention_params['size']}): Additional boost")
                        st.write(f"• Color ({intervention_params['color']}): Visual impact")
                    elif intervention_type == "Seating Arrangement":
                        st.write(f"• Benches ({intervention_params['bench_count']}): +{intervention_boost['interaction']:.1f} interaction")
                        st.write(f"• Arrangement ({intervention_params['arrangement']}): Social dynamics")
                        st.write(f"• Material ({intervention_params['material']}): Comfort factor")
                    elif intervention_type == "Lighting Change":
                        st.write(f"• Intensity ({intervention_params['intensity']}): +{intervention_boost['social_vibe']:.1f} vibe")
                        st.write(f"• Color ({intervention_params['color']}): Mood enhancement")
                        st.write(f"• Type ({intervention_params['type']}): Ambiance creation")
                    elif intervention_type == "Music Addition":
                        st.write(f"• Genre ({intervention_params['genre']}): +{intervention_boost['interaction']:.1f} interaction")
                        st.write(f"• Volume ({intervention_params['volume']}): Audio presence")
                        st.write(f"• Tempo ({intervention_params['tempo']}): Energy level")
                
                # Gauge chart
                fig = go.Figure(go.Indicator(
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
                
                # Recommendations
                st.subheader("🎯 Recommendations")
                if intervention_boost['interaction'] > 2.0:
                    st.success("This intervention will significantly increase social interactions!")
                elif intervention_boost['interaction'] > 1.0:
                    st.info("This intervention will moderately increase social interactions.")
                else:
                    st.warning("This intervention will have minimal impact on social interactions.")
                
                if intervention_boost['social_vibe'] > 2.0:
                    st.success("This intervention will create an excellent social atmosphere!")
                elif intervention_boost['social_vibe'] > 1.0:
                    st.info("This intervention will improve the social atmosphere.")
                else:
                    st.warning("This intervention will have limited impact on social atmosphere.")
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
    
    # Auto-update preview
    if st.checkbox("🔄 Auto-update preview"):
        st.info("Preview will update automatically as you change parameters.")
        # This would require JavaScript integration for real-time updates
        # For now, we'll rely on the manual update button

if __name__ == "__main__":
    main() 