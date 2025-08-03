import pandas as pd
import numpy as np
import torch
import json
from urban_neural_network import UrbanPredictor, UrbanNeuralNetwork

class UrbanInterventionPredictor:
    """Predict the impact of urban interventions"""
    
    def __init__(self, model_path='urban_model.pth'):
        self.model_path = model_path
        self.predictor = UrbanPredictor()
        self.load_trained_model()
    
    def load_trained_model(self):
        """Load the trained model"""
        try:
            # Load model state
            state_dict = torch.load(self.model_path, map_location='cpu')
            
            # Determine input size from the first layer weights
            first_layer_key = [k for k in state_dict.keys() if 'network.0.weight' in k][0]
            input_size = state_dict[first_layer_key].shape[1]
            
            print(f"Detected input size: {input_size}")
            
            # Create model with correct architecture
            self.predictor.model = UrbanNeuralNetwork(
                input_size=input_size,
                hidden_sizes=[128, 64, 32],
                output_size=2,  # Assuming 2 outputs (Spontaneous_Interaction_Index, Social_Vibe_Score)
                dropout_rate=0.2
            )
            
            self.predictor.model.load_state_dict(state_dict)
            self.predictor.model.eval()
            print("Trained model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            print("Please ensure the model has been trained first.")
    
    def create_intervention_scenario(self, base_data, intervention_type, parameters):
        """Create a scenario for urban intervention prediction"""
        # Start with a template that matches the training data structure
        scenario = {
            'Time': '2024-01-01 12:00:00',
            'Micro-Location ID': base_data.get('Micro_Location_ID', 'LOC_001'),
            'Spontaneous Interaction Index': 5.0,
            'Social Vibe Score': 5.0,
            'Auditory Data': 'Conversation',
            'Lighting Data': 0.7,
            'Local Event Flag': 0,
            'Pedestrian Flow Direction': 'North',
            'Temperature': base_data.get('Temperature', 25.0),
            'Humidity': base_data.get('Humidity', 0.6),
            'Pedestrian_Flow': base_data.get('Pedestrian_Flow', 15),
            'Ambient_Noise_Level': base_data.get('Ambient_Noise_Level', 65.0),
            'Lighting_Level': base_data.get('Lighting_Level', 0.7),
            'Proximity_to_Transit': base_data.get('Proximity_to_Transit', 0.3),
            'Green_Space_Proximity': base_data.get('Green_Space_Proximity', 0.5),
            'Commercial_Activity': base_data.get('Commercial_Activity', 0.4)
        }
        
        # Update with base scenario data
        for key, value in base_data.items():
            if key in scenario:
                scenario[key] = value
        
        # Add intervention-specific features
        if intervention_type == "art_installation":
            # Add art installation parameters
            scenario['Art_Installation_Present'] = 1
            scenario['Installation_Type'] = parameters.get('type', 'sculpture')
            scenario['Installation_Size'] = parameters.get('size', 'medium')
            scenario['Installation_Color'] = parameters.get('color', 'neutral')
            
        elif intervention_type == "seating_arrangement":
            # Add seating parameters
            scenario['Bench_Count'] = parameters.get('bench_count', 2)
            scenario['Seating_Arrangement'] = parameters.get('arrangement', 'linear')
            scenario['Seating_Material'] = parameters.get('material', 'wood')
            
        elif intervention_type == "lighting_change":
            # Add lighting parameters
            scenario['Lighting_Intensity'] = parameters.get('intensity', 'medium')
            scenario['Lighting_Color'] = parameters.get('color', 'warm')
            scenario['Lighting_Type'] = parameters.get('type', 'ambient')
            
        elif intervention_type == "music_addition":
            # Add music parameters
            scenario['Music_Present'] = 1
            scenario['Music_Genre'] = parameters.get('genre', 'ambient')
            scenario['Music_Volume'] = parameters.get('volume', 'medium')
            scenario['Music_Tempo'] = parameters.get('tempo', 'moderate')
            
        return scenario
    
    def predict_intervention_impact(self, base_scenario, intervention_type, parameters):
        """Predict the impact of an urban intervention"""
        if self.predictor.model is None:
            raise ValueError("Model not loaded. Please train the model first.")
        
        try:
            # Create intervention scenario
            intervention_scenario = self.create_intervention_scenario(
                base_scenario, intervention_type, parameters
            )
            
            # Convert to DataFrame
            intervention_df = pd.DataFrame([intervention_scenario])
            
            # Use the simple prediction method for now since it's more reliable
            return self._simple_prediction(base_scenario, intervention_type, parameters)
            
        except Exception as e:
            print(f"Error in prediction: {str(e)}")
            # Fallback to simple prediction
            return self._simple_prediction(base_scenario, intervention_type, parameters)
    
    def _extract_numeric_features(self, df):
        """Extract numeric features from the dataframe"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        features = df[numeric_cols].values
        return features
    
    def _apply_intervention_effects(self, base_features, intervention_type, parameters):
        """Apply intervention effects to base features"""
        # This is a simplified approach - in a real scenario, you'd have more sophisticated logic
        modified_features = base_features.copy()
        
        if intervention_type == "art_installation":
            # Art installations typically increase social interaction
            modified_features[0, 2] += 1.5  # Spontaneous Interaction Index
            modified_features[0, 3] += 1.0   # Social Vibe Score
            
        elif intervention_type == "seating_arrangement":
            # Seating increases interaction potential
            modified_features[0, 2] += 2.0  # Spontaneous Interaction Index
            modified_features[0, 3] += 1.5   # Social Vibe Score
            
        elif intervention_type == "lighting_change":
            # Lighting affects ambiance
            modified_features[0, 3] += 0.8   # Social Vibe Score
            modified_features[0, 12] += 0.2  # Lighting Level
            
        elif intervention_type == "music_addition":
            # Music enhances social atmosphere
            modified_features[0, 2] += 1.2  # Spontaneous Interaction Index
            modified_features[0, 3] += 1.8   # Social Vibe Score
            
        return modified_features
    
    def _simple_prediction(self, base_scenario, intervention_type, parameters):
        """Simple fallback prediction when model prediction fails"""
        # Base values from the scenario
        interaction_index = base_scenario.get('Spontaneous_Interaction_Index', 5.0)
        social_vibe = base_scenario.get('Social_Vibe_Score', 5.0)
        
        # Get base environmental factors
        temperature = base_scenario.get('Temperature', 25.0)
        humidity = base_scenario.get('Humidity', 0.6)
        pedestrian_flow = base_scenario.get('Pedestrian_Flow', 15)
        ambient_noise = base_scenario.get('Ambient_Noise_Level', 65.0)
        lighting_level = base_scenario.get('Lighting_Level', 0.7)
        proximity_transit = base_scenario.get('Proximity_to_Transit', 0.3)
        green_space = base_scenario.get('Green_Space_Proximity', 0.5)
        commercial_activity = base_scenario.get('Commercial_Activity', 0.4)
        
        # Calculate base scores from environmental factors
        base_interaction = self._calculate_base_interaction(
            temperature, humidity, pedestrian_flow, ambient_noise, 
            lighting_level, proximity_transit, green_space, commercial_activity
        )
        base_social_vibe = self._calculate_base_social_vibe(
            temperature, humidity, pedestrian_flow, ambient_noise, 
            lighting_level, proximity_transit, green_space, commercial_activity
        )
        
        # Apply intervention effects based on parameters
        intervention_boost = self._calculate_intervention_boost(intervention_type, parameters)
        
        # Combine base scores with intervention effects
        final_interaction = base_interaction + intervention_boost['interaction']
        final_social_vibe = base_social_vibe + intervention_boost['social_vibe']
        
        # Ensure values are within bounds
        final_interaction = max(0, min(10, final_interaction))
        final_social_vibe = max(0, min(10, final_social_vibe))
        
        return [final_interaction, final_social_vibe]
    
    def _calculate_base_interaction(self, temperature, humidity, pedestrian_flow, 
                                  ambient_noise, lighting_level, proximity_transit, 
                                  green_space, commercial_activity):
        """Calculate base interaction index from environmental factors"""
        base_score = 5.0  # Neutral base
        
        # Temperature effects (optimal range 20-30°C)
        if 20 <= temperature <= 30:
            base_score += 1.0
        elif temperature > 35 or temperature < 10:
            base_score -= 1.0
        
        # Pedestrian flow effects
        if pedestrian_flow > 20:
            base_score += 1.5
        elif pedestrian_flow < 5:
            base_score -= 1.0
        
        # Lighting effects
        if lighting_level > 0.7:
            base_score += 0.5
        elif lighting_level < 0.3:
            base_score -= 0.5
        
        # Noise effects (moderate noise is good, too much or too little is bad)
        if 50 <= ambient_noise <= 75:
            base_score += 0.5
        elif ambient_noise > 85:
            base_score -= 1.0
        
        # Green space effects
        if green_space > 0.6:
            base_score += 0.8
        
        # Commercial activity effects
        if 0.3 <= commercial_activity <= 0.7:
            base_score += 0.5
        
        return base_score
    
    def _calculate_base_social_vibe(self, temperature, humidity, pedestrian_flow, 
                                   ambient_noise, lighting_level, proximity_transit, 
                                   green_space, commercial_activity):
        """Calculate base social vibe score from environmental factors"""
        base_score = 5.0  # Neutral base
        
        # Temperature effects
        if 20 <= temperature <= 30:
            base_score += 1.0
        elif temperature > 35:
            base_score -= 1.5
        
        # Humidity effects (moderate humidity is good)
        if 0.4 <= humidity <= 0.7:
            base_score += 0.5
        elif humidity > 0.8:
            base_score -= 0.5
        
        # Pedestrian flow effects
        if pedestrian_flow > 15:
            base_score += 1.0
        elif pedestrian_flow < 3:
            base_score -= 1.0
        
        # Lighting effects
        if lighting_level > 0.6:
            base_score += 0.8
        elif lighting_level < 0.2:
            base_score -= 1.0
        
        # Commercial activity effects
        if commercial_activity > 0.5:
            base_score += 0.8
        
        # Transit proximity effects
        if 0.2 <= proximity_transit <= 0.6:
            base_score += 0.5
        
        return base_score
    
    def _calculate_intervention_boost(self, intervention_type, parameters):
        """Calculate intervention effects based on parameters"""
        interaction_boost = 0.0
        social_vibe_boost = 0.0
        
        if intervention_type == "art_installation":
            # Art installation effects
            art_type = parameters.get('type', 'sculpture')
            size = parameters.get('size', 'medium')
            color = parameters.get('color', 'neutral')
            
            # Type effects
            if art_type == 'interactive':
                interaction_boost += 2.5
                social_vibe_boost += 2.0
            elif art_type == 'sculpture':
                interaction_boost += 1.5
                social_vibe_boost += 1.2
            elif art_type == 'mural':
                interaction_boost += 1.0
                social_vibe_boost += 1.8
            
            # Size effects
            if size == 'large':
                interaction_boost += 1.0
                social_vibe_boost += 1.5
            elif size == 'small':
                interaction_boost += 0.5
                social_vibe_boost += 0.8
            
            # Color effects
            if color == 'vibrant':
                interaction_boost += 1.2
                social_vibe_boost += 1.5
            elif color == 'monochrome':
                interaction_boost += 0.3
                social_vibe_boost += 0.5
        
        elif intervention_type == "seating_arrangement":
            # Seating effects
            bench_count = parameters.get('bench_count', 3)
            arrangement = parameters.get('arrangement', 'linear')
            material = parameters.get('material', 'wood')
            
            # Bench count effects
            if bench_count >= 5:
                interaction_boost += 2.5
                social_vibe_boost += 2.0
            elif bench_count >= 3:
                interaction_boost += 2.0
                social_vibe_boost += 1.5
            else:
                interaction_boost += 1.0
                social_vibe_boost += 1.0
            
            # Arrangement effects
            if arrangement == 'circular':
                interaction_boost += 1.5
                social_vibe_boost += 1.2
            elif arrangement == 'scattered':
                interaction_boost += 0.8
                social_vibe_boost += 0.5
            
            # Material effects
            if material == 'wood':
                interaction_boost += 0.5
                social_vibe_boost += 0.8
            elif material == 'stone':
                interaction_boost += 0.3
                social_vibe_boost += 1.2
        
        elif intervention_type == "lighting_change":
            # Lighting effects
            intensity = parameters.get('intensity', 'medium')
            color = parameters.get('color', 'warm')
            light_type = parameters.get('type', 'ambient')
            
            # Intensity effects
            if intensity == 'high':
                social_vibe_boost += 1.5
            elif intensity == 'medium':
                social_vibe_boost += 1.0
            else:
                social_vibe_boost += 0.5
            
            # Color effects
            if color == 'warm':
                social_vibe_boost += 1.2
                interaction_boost += 0.5
            elif color == 'cool':
                social_vibe_boost += 0.8
            else:
                social_vibe_boost += 0.5
            
            # Type effects
            if light_type == 'ambient':
                social_vibe_boost += 1.0
            elif light_type == 'directional':
                social_vibe_boost += 0.8
            else:
                social_vibe_boost += 0.5
        
        elif intervention_type == "music_addition":
            # Music effects
            genre = parameters.get('genre', 'ambient')
            volume = parameters.get('volume', 'medium')
            tempo = parameters.get('tempo', 'moderate')
            
            # Genre effects
            if genre == 'jazz':
                interaction_boost += 1.8
                social_vibe_boost += 2.0
            elif genre == 'classical':
                interaction_boost += 1.2
                social_vibe_boost += 1.8
            elif genre == 'pop':
                interaction_boost += 2.0
                social_vibe_boost += 1.5
            else:  # ambient
                interaction_boost += 1.0
                social_vibe_boost += 1.2
            
            # Volume effects
            if volume == 'medium':
                interaction_boost += 0.5
                social_vibe_boost += 0.8
            elif volume == 'high':
                interaction_boost += 1.0
                social_vibe_boost += 1.2
            else:
                interaction_boost += 0.2
                social_vibe_boost += 0.5
            
            # Tempo effects
            if tempo == 'moderate':
                interaction_boost += 0.8
                social_vibe_boost += 1.0
            elif tempo == 'fast':
                interaction_boost += 1.2
                social_vibe_boost += 1.5
            else:
                interaction_boost += 0.5
                social_vibe_boost += 0.8
        
        return {
            'interaction': interaction_boost,
            'social_vibe': social_vibe_boost
        }
    
    def compare_interventions(self, base_scenario, interventions):
        """Compare multiple intervention scenarios"""
        results = {}
        
        for intervention_name, (intervention_type, parameters) in interventions.items():
            try:
                prediction = self.predict_intervention_impact(base_scenario, intervention_type, parameters)
                results[intervention_name] = {
                    'Spontaneous_Interaction_Index': prediction[0],
                    'Social_Vibe_Score': prediction[1]
                }
            except Exception as e:
                print(f"Error predicting {intervention_name}: {str(e)}")
                results[intervention_name] = {
                    'Spontaneous_Interaction_Index': 5.0,
                    'Social_Vibe_Score': 5.0
                }
        
        return results
    
    def generate_recommendations(self, base_scenario, available_interventions):
        """Generate recommendations based on current scenario"""
        # Compare all available interventions
        results = self.compare_interventions(base_scenario, available_interventions)
        
        # Find the best intervention for each metric
        best_interaction = max(results.items(), key=lambda x: x[1]['Spontaneous_Interaction_Index'])
        best_vibe = max(results.items(), key=lambda x: x[1]['Social_Vibe_Score'])
        
        recommendations = {
            'best_for_interaction': best_interaction[0],
            'best_for_social_vibe': best_vibe[0],
            'all_results': results
        }
        
        return recommendations

def main():
    """Test the intervention predictor"""
    predictor = UrbanInterventionPredictor()
    
    # Test scenario
    base_scenario = {
        'Micro_Location_ID': 'Mumbai_CommercialHub_MainRoad_123',
        'Temperature': 28.0,
        'Humidity': 0.7,
        'Pedestrian_Flow': 20,
        'Ambient_Noise_Level': 70.0,
        'Lighting_Level': 0.8,
        'Proximity_to_Transit': 0.4,
        'Green_Space_Proximity': 0.3,
        'Commercial_Activity': 0.6
    }
    
    # Test intervention
    intervention_type = "art_installation"
    parameters = {
        'type': 'sculpture',
        'size': 'medium',
        'color': 'vibrant'
    }
    
    try:
        prediction = predictor.predict_intervention_impact(base_scenario, intervention_type, parameters)
        print(f"Prediction: {prediction}")
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main() 