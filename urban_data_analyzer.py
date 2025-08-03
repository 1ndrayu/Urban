import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class UrbanDataAnalyzer:
    """Analyze and visualize urban planning data"""
    
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None
        self.load_data()
    
    def load_data(self):
        """Load the urban data"""
        try:
            self.df = pd.read_csv(self.csv_path)
            print(f"Data loaded successfully!")
            print(f"Shape: {self.df.shape}")
            print(f"Columns: {list(self.df.columns)}")
        except Exception as e:
            print(f"Error loading data: {str(e)}")
    
    def basic_statistics(self):
        """Generate basic statistics"""
        print("\n" + "="*50)
        print("BASIC STATISTICS")
        print("="*50)
        
        # Numeric columns statistics
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        print(f"\nNumeric columns: {list(numeric_cols)}")
        print("\nDescriptive Statistics:")
        print(self.df[numeric_cols].describe())
        
        # Categorical columns
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            print(f"\nCategorical columns: {list(categorical_cols)}")
            for col in categorical_cols:
                print(f"\n{col} value counts:")
                print(self.df[col].value_counts().head())
    
    def correlation_analysis(self):
        """Analyze correlations between variables"""
        print("\n" + "="*50)
        print("CORRELATION ANALYSIS")
        print("="*50)
        
        # Calculate correlations
        numeric_df = self.df.select_dtypes(include=[np.number])
        correlation_matrix = numeric_df.corr()
        
        # Plot correlation heatmap
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('Correlation Matrix of Urban Planning Variables')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Find strongest correlations
        print("\nStrongest correlations (|r| > 0.5):")
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_value = correlation_matrix.iloc[i, j]
                if abs(corr_value) > 0.5:
                    print(f"{correlation_matrix.columns[i]} vs {correlation_matrix.columns[j]}: {corr_value:.3f}")
    
    def temporal_analysis(self):
        """Analyze temporal patterns in the data"""
        print("\n" + "="*50)
        print("TEMPORAL ANALYSIS")
        print("="*50)
        
        # Check for time-related columns
        time_cols = [col for col in self.df.columns if 'time' in col.lower() or 'date' in col.lower() or 'hour' in col.lower()]
        
        if time_cols:
            print(f"Time-related columns found: {time_cols}")
            
            for col in time_cols:
                if col in self.df.columns:
                    plt.figure(figsize=(12, 6))
                    
                    # Plot temporal patterns for key metrics
                    key_metrics = ['Spontaneous_Interaction_Index', 'Social_Vibe_Score']
                    available_metrics = [m for m in key_metrics if m in self.df.columns]
                    
                    if available_metrics:
                        for i, metric in enumerate(available_metrics):
                            plt.subplot(len(available_metrics), 1, i+1)
                            self.df.groupby(col)[metric].mean().plot(kind='line', marker='o')
                            plt.title(f'{metric} by {col}')
                            plt.ylabel(metric)
                            plt.grid(True)
                    
                    plt.tight_layout()
                    plt.savefig(f'temporal_analysis_{col}.png', dpi=300, bbox_inches='tight')
                    plt.show()
        else:
            print("No time-related columns found in the dataset.")
    
    def spatial_analysis(self):
        """Analyze spatial patterns in the data"""
        print("\n" + "="*50)
        print("SPATIAL ANALYSIS")
        print("="*50)
        
        # Check for location-related columns
        location_cols = [col for col in self.df.columns if 'location' in col.lower() or 'micro' in col.lower()]
        
        if location_cols:
            print(f"Location-related columns found: {location_cols}")
            
            for col in location_cols:
                if col in self.df.columns:
                    # Analyze patterns by location
                    key_metrics = ['Spontaneous_Interaction_Index', 'Social_Vibe_Score']
                    available_metrics = [m for m in key_metrics if m in self.df.columns]
                    
                    if available_metrics:
                        fig, axes = plt.subplots(1, len(available_metrics), figsize=(15, 6))
                        if len(available_metrics) == 1:
                            axes = [axes]
                        
                        for i, metric in enumerate(available_metrics):
                            location_stats = self.df.groupby(col)[metric].agg(['mean', 'std', 'count'])
                            location_stats['mean'].plot(kind='bar', ax=axes[i], color='skyblue')
                            axes[i].set_title(f'{metric} by {col}')
                            axes[i].set_ylabel(metric)
                            axes[i].tick_params(axis='x', rotation=45)
                        
                        plt.tight_layout()
                        plt.savefig(f'spatial_analysis_{col}.png', dpi=300, bbox_inches='tight')
                        plt.show()
        else:
            print("No location-related columns found in the dataset.")
    
    def cluster_analysis(self):
        """Perform cluster analysis on the data"""
        print("\n" + "="*50)
        print("CLUSTER ANALYSIS")
        print("="*50)
        
        # Prepare data for clustering
        numeric_df = self.df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) > 1:
            # Standardize the data
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(numeric_df)
            
            # Perform PCA for visualization
            pca = PCA(n_components=2)
            pca_data = pca.fit_transform(scaled_data)
            
            # Perform K-means clustering
            kmeans = KMeans(n_clusters=3, random_state=42)
            clusters = kmeans.fit_predict(scaled_data)
            
            # Plot clusters
            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(pca_data[:, 0], pca_data[:, 1], c=clusters, cmap='viridis')
            plt.colorbar(scatter)
            plt.title('Cluster Analysis of Urban Data (PCA)')
            plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
            plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
            plt.savefig('cluster_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            # Analyze clusters
            self.df['Cluster'] = clusters
            print("\nCluster Analysis Results:")
            for cluster in range(3):
                cluster_data = self.df[self.df['Cluster'] == cluster]
                print(f"\nCluster {cluster} (Size: {len(cluster_data)}):")
                if 'Spontaneous_Interaction_Index' in cluster_data.columns:
                    print(f"  Avg Spontaneous Interaction Index: {cluster_data['Spontaneous_Interaction_Index'].mean():.2f}")
                if 'Social_Vibe_Score' in cluster_data.columns:
                    print(f"  Avg Social Vibe Score: {cluster_data['Social_Vibe_Score'].mean():.2f}")
        else:
            print("Insufficient numeric columns for clustering analysis.")
    
    def feature_importance_analysis(self):
        """Analyze feature importance for key target variables"""
        print("\n" + "="*50)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*50)
        
        target_vars = ['Spontaneous_Interaction_Index', 'Social_Vibe_Score']
        available_targets = [t for t in target_vars if t in self.df.columns]
        
        if available_targets:
            numeric_df = self.df.select_dtypes(include=[np.number])
            feature_cols = [col for col in numeric_df.columns if col not in target_vars]
            
            if feature_cols:
                fig, axes = plt.subplots(1, len(available_targets), figsize=(15, 6))
                if len(available_targets) == 1:
                    axes = [axes]
                
                for i, target in enumerate(available_targets):
                    # Calculate correlations with target
                    correlations = numeric_df[feature_cols].corrwith(numeric_df[target]).abs()
                    correlations = correlations.sort_values(ascending=True)
                    
                    # Plot feature importance
                    correlations.plot(kind='barh', ax=axes[i], color='lightcoral')
                    axes[i].set_title(f'Feature Importance for {target}')
                    axes[i].set_xlabel('Absolute Correlation')
                
                plt.tight_layout()
                plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
                plt.show()
                
                # Print top features
                for target in available_targets:
                    correlations = numeric_df[feature_cols].corrwith(numeric_df[target]).abs()
                    top_features = correlations.nlargest(5)
                    print(f"\nTop 5 features for {target}:")
                    for feature, corr in top_features.items():
                        print(f"  {feature}: {corr:.3f}")
        else:
            print("No target variables found for feature importance analysis.")
    
    def generate_comprehensive_report(self):
        """Generate a comprehensive analysis report"""
        print("\n" + "="*60)
        print("COMPREHENSIVE URBAN DATA ANALYSIS REPORT")
        print("="*60)
        
        # Run all analyses
        self.basic_statistics()
        self.correlation_analysis()
        self.temporal_analysis()
        self.spatial_analysis()
        self.cluster_analysis()
        self.feature_importance_analysis()
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE")
        print("="*60)
        print("Generated visualizations:")
        print("- correlation_heatmap.png")
        print("- temporal_analysis_*.png")
        print("- spatial_analysis_*.png")
        print("- cluster_analysis.png")
        print("- feature_importance.png")

def main():
    """Main function to run the urban data analyzer"""
    print("Urban Data Analyzer")
    print("=" * 40)
    
    csv_path = "synthetic_urban_data_correlated.csv"
    
    try:
        analyzer = UrbanDataAnalyzer(csv_path)
        analyzer.generate_comprehensive_report()
        
    except FileNotFoundError:
        print(f"Error: Could not find {csv_path}")
        print("Please ensure the CSV file is in the current directory.")
    except Exception as e:
        print(f"Error during analysis: {str(e)}")

if __name__ == "__main__":
    main() 