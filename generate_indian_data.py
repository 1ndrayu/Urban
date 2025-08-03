import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_indian_urban_data():
    """Generate comprehensive Indian urban data with rich variety"""
    
    # Set random seed for reproducibility
    np.random.seed(42)
    random.seed(42)
    
    # Indian city contexts
    cities = [
        "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", 
        "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow",
        "Kanpur", "Nagpur", "Indore", "Thane", "Bhopal",
        "Visakhapatnam", "Pimpri-Chinchwad", "Patna", "Vadodara", "Ghaziabad"
    ]
    
    # Indian neighborhood types
    neighborhood_types = [
        "Residential Colony", "Commercial Hub", "Market Area", "Educational Zone",
        "Industrial Area", "Heritage Quarter", "IT Park", "Slum Settlement",
        "Gated Community", "Transit Hub", "Religious Center", "Recreational Zone",
        "Healthcare District", "Government Complex", "Entertainment District"
    ]
    
    # Indian street types
    street_types = [
        "Main Road", "Gali", "Lane", "Marg", "Path", "Chowk", "Crossing",
        "Circle", "Square", "Plaza", "Market", "Bazaar", "Nagar", "Colony",
        "Sector", "Phase", "Block", "Ward", "Zone", "Area"
    ]
    
    # Rich variety of Indian auditory data
    auditory_data = [
        # Traffic sounds
        "Horn honking", "Engine revving", "Tire screeching", "Brake squealing",
        "Diesel engine noise", "Motorcycle acceleration", "Auto-rickshaw engine",
        "Bus engine", "Truck horn", "Car horn", "Traffic signal beeping",
        
        # Street vendors and markets
        "Vendor calling", "Fruit seller shouting", "Vegetable vendor", "Chai wallah",
        "Paan shop radio", "Street food sizzling", "Ice cream bell", "Newspaper vendor",
        "Flower seller", "Bangle seller", "Mobile repair calls", "Shoe polish",
        
        # Religious and cultural sounds
        "Temple bells", "Mosque azan", "Gurudwara kirtan", "Church bells",
        "Bhajan music", "Qawwali singing", "Garba music", "Dhol beats",
        "Tabla rhythms", "Sitar music", "Flute playing", "Harmonium",
        
        # Construction and work
        "Hammering", "Drilling", "Welding", "Concrete mixing", "Crane operation",
        "Jackhammer", "Saw cutting", "Nail gun", "Excavator", "Bulldozer",
        
        # Nature and environment
        "Bird chirping", "Crow cawing", "Pigeon cooing", "Sparrow songs",
        "Wind rustling", "Rain falling", "Thunder", "Leaves rustling",
        "Water flowing", "Fountain splashing",
        
        # Human activity
        "Children playing", "Laughter", "Conversation", "Mobile ringtones",
        "Footsteps", "Clapping", "Whistling", "Shouting", "Singing",
        "Street games", "Cricket commentary", "Football cheering",
        
        # Entertainment and media
        "Bollywood music", "Radio playing", "TV sounds", "Movie dialogue",
        "Karaoke singing", "Live music", "DJ mixing", "Karaoke machine",
        "Video game sounds", "Arcade games",
        
        # Transportation
        "Metro train", "Local train", "Bus announcements", "Auto-rickshaw meter",
        "Taxi radio", "Bicycle bell", "Rickshaw bell", "Horse cart",
        "Bullock cart", "Tram bell",
        
        # Industrial and commercial
        "Factory machinery", "Generator noise", "Air conditioning", "Refrigerator hum",
        "Printing press", "Photocopier", "Cash register", "Scanner beeping",
        "Security alarm", "Fire alarm",
        
        # Domestic sounds
        "Pressure cooker", "Mixer grinder", "Washing machine", "Vacuum cleaner",
        "Television", "Radio", "Phone ringing", "Doorbell", "Clock ticking",
        "Fan whirring", "Water pump", "Gas stove"
    ]
    
    # Generate 5000 data points
    n_samples = 5000
    data = []
    
    for i in range(n_samples):
        # Generate unique location ID with Indian context
        city = random.choice(cities)
        neighborhood = random.choice(neighborhood_types)
        street = random.choice(street_types)
        street_number = random.randint(1, 999)
        block_number = random.randint(1, 50)
        
        # Create varied location IDs
        location_patterns = [
            f"{city}_{neighborhood.replace(' ', '')}_{street.replace(' ', '')}_{street_number}",
            f"{city}_Block{block_number}_{street.replace(' ', '')}_{street_number}",
            f"{city}_{neighborhood.replace(' ', '')}_Sector{random.randint(1,20)}_{street_number}",
            f"{city}_{street.replace(' ', '')}_{random.randint(1,100)}_Ward{random.randint(1,10)}",
            f"{city}_{neighborhood.replace(' ', '')}_Phase{random.randint(1,5)}_{street_number}",
            f"{city}_Zone{random.randint(1,10)}_{street.replace(' ', '')}_{street_number}",
            f"{city}_{neighborhood.replace(' ', '')}_Area{random.randint(1,50)}_{street_number}",
            f"{city}_{street.replace(' ', '')}_Crossing_{random.randint(1,20)}",
            f"{city}_{neighborhood.replace(' ', '')}_Circle_{random.randint(1,15)}",
            f"{city}_Market_{street.replace(' ', '')}_{street_number}"
        ]
        
        location_id = random.choice(location_patterns)
        
        # Generate time data with realistic patterns
        base_date = datetime(2024, 1, 1)
        random_days = random.randint(0, 365)
        random_hours = random.randint(0, 23)
        random_minutes = random.randint(0, 59)
        
        current_time = base_date + timedelta(days=random_days, hours=random_hours, minutes=random_minutes)
        time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
        
        # Generate realistic urban metrics with correlations
        temperature = np.random.normal(25, 8)  # Indian temperature range
        humidity = np.random.uniform(0.3, 0.9)
        pedestrian_flow = np.random.poisson(15)
        
        # Correlate auditory data with time and location
        hour = current_time.hour
        
        # Different auditory patterns based on time
        if 6 <= hour <= 9:  # Morning rush
            auditory_weights = {
                "Horn honking": 0.3, "Vendor calling": 0.2, "Temple bells": 0.1,
                "Children playing": 0.1, "Bus announcements": 0.1, "Auto-rickshaw engine": 0.1
            }
        elif 9 <= hour <= 17:  # Day time
            auditory_weights = {
                "Vendor calling": 0.2, "Conversation": 0.2, "Radio playing": 0.1,
                "Mobile ringtones": 0.1, "Footsteps": 0.1, "Factory machinery": 0.1
            }
        elif 17 <= hour <= 21:  # Evening
            auditory_weights = {
                "Bollywood music": 0.2, "Street food sizzling": 0.2, "Laughter": 0.1,
                "Cricket commentary": 0.1, "Live music": 0.1, "Children playing": 0.1
            }
        else:  # Night
            auditory_weights = {
                "Dogs barking": 0.2, "Wind rustling": 0.2, "Cricket sounds": 0.2,
                "Footsteps": 0.1, "Conversation": 0.1, "Mobile ringtones": 0.1
            }
        
        # Select auditory data based on weights
        auditory_options = list(auditory_weights.keys())
        auditory_probs = list(auditory_weights.values())
        auditory_data_point = random.choices(auditory_options, weights=auditory_probs)[0]
        
        # Generate correlated metrics
        # Higher pedestrian flow correlates with more social interaction
        social_vibe_base = min(10, max(0, pedestrian_flow / 5 + np.random.normal(0, 2)))
        
        # Auditory data affects social vibe
        if auditory_data_point in ["Bollywood music", "Live music", "Laughter", "Children playing"]:
            social_vibe_base += np.random.uniform(1, 3)
        elif auditory_data_point in ["Horn honking", "Factory machinery", "Drilling"]:
            social_vibe_base -= np.random.uniform(1, 2)
        
        # Temperature affects social interaction
        if 20 <= temperature <= 30:
            social_vibe_base += np.random.uniform(0, 1)
        elif temperature > 35:
            social_vibe_base -= np.random.uniform(1, 2)
        
        social_vibe_score = min(10, max(0, social_vibe_base))
        
        # Spontaneous interaction index correlates with social vibe and pedestrian flow
        interaction_base = social_vibe_score * 0.6 + (pedestrian_flow / 10) * 0.4
        interaction_base += np.random.normal(0, 1)
        spontaneous_interaction_index = min(10, max(0, interaction_base))
        
        # Generate lighting data based on time
        if 6 <= hour <= 18:
            lighting_level = np.random.uniform(0.7, 1.0)
        else:
            lighting_level = np.random.uniform(0.1, 0.6)
        
        # Generate noise level based on auditory data and location
        noise_level = 50  # Base level
        if auditory_data_point in ["Horn honking", "Factory machinery", "Drilling", "Live music"]:
            noise_level += np.random.uniform(20, 40)
        elif auditory_data_point in ["Bird chirping", "Wind rustling", "Temple bells"]:
            noise_level += np.random.uniform(5, 15)
        else:
            noise_level += np.random.uniform(10, 25)
        
        # Generate proximity metrics
        proximity_to_transit = np.random.uniform(0, 1)
        green_space_proximity = np.random.uniform(0, 1)
        commercial_activity = np.random.uniform(0, 1)
        
        # Create data point
        data_point = {
            'Time': time_str,
            'Micro-Location ID': location_id,
            'Spontaneous Interaction Index': round(spontaneous_interaction_index, 2),
            'Social Vibe Score': round(social_vibe_score, 2),
            'Auditory Data': auditory_data_point,
            'Lighting Data': round(lighting_level, 2),
            'Local Event Flag': random.choice([0, 1]),
            'Pedestrian Flow Direction': random.choice(['North', 'South', 'East', 'West', 'Northeast', 'Northwest', 'Southeast', 'Southwest']),
            'Temperature': round(temperature, 1),
            'Humidity': round(humidity, 2),
            'Pedestrian_Flow': pedestrian_flow,
            'Ambient_Noise_Level': round(noise_level, 1),
            'Lighting_Level': round(lighting_level, 2),
            'Proximity_to_Transit': round(proximity_to_transit, 2),
            'Green_Space_Proximity': round(green_space_proximity, 2),
            'Commercial_Activity': round(commercial_activity, 2)
        }
        
        data.append(data_point)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to CSV
    df.to_csv('data.csv', index=False)
    
    print(f"✅ Generated Indian urban data with {len(df)} samples")
    print(f"📊 Unique locations: {df['Micro-Location ID'].nunique()}")
    print(f"🎵 Unique auditory data: {df['Auditory Data'].nunique()}")
    print(f"🏙️ Cities represented: {len(cities)}")
    print(f"📈 Data shape: {df.shape}")
    
    # Show sample of the data
    print("\n📋 Sample data:")
    print(df.head())
    
    return df

if __name__ == "__main__":
    generate_indian_urban_data() 