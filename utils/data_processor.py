import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import json

class DataProcessor:
    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        
    def load_data(self):
        """Load data from various file formats"""
        if self.filepath.endswith('.csv'):
            self.df = pd.read_csv(self.filepath)
        elif self.filepath.endswith(('.xlsx', '.xls')):
            self.df = pd.read_excel(self.filepath)
        else:
            raise ValueError("Unsupported file format")
        
        # Clean column names
        self.df.columns = self.df.columns.str.strip().str.replace(' ', '_')
        return self.df
    
    def get_data_summary(self):
        """Get basic data summary"""
        if self.df is None:
            self.load_data()
            
        return {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.astype(str).to_dict(),
            'memory_usage': self.df.memory_usage(deep=True).sum()
        }
    
    def get_correlation_matrix(self):
        """Calculate correlation matrix"""
        if self.df is None:
            self.load_data()
            
        numeric_df = self.df.select_dtypes(include=[np.number])
        correlation = numeric_df.corr()
        
        # Convert to JSON serializable format
        return {
            'matrix': correlation.round(3).to_dict(),
            'columns': list(correlation.columns)
        }
    
    def get_descriptive_stats(self):
        """Get descriptive statistics"""
        if self.df is None:
            self.load_data()
            
        numeric_df = self.df.select_dtypes(include=[np.number])
        stats = numeric_df.describe().round(3)
        
        return {
            'stats': stats.to_dict(),
            'columns': list(stats.columns),
            'index': list(stats.index)
        }
    
    def get_missing_data(self):
        """Get missing data information"""
        if self.df is None:
            self.load_data()
            
        missing = self.df.isnull().sum()
        missing_percent = (missing / len(self.df)) * 100
        
        return {
            'missing_counts': missing.to_dict(),
            'missing_percent': missing_percent.round(2).to_dict()
        }
    
    def preprocess_data(self, features, target):
        """Preprocess data for regression"""
        if self.df is None:
            self.load_data()
            
        # Select relevant columns
        relevant_cols = features + [target]
        df_selected = self.df[relevant_cols].dropna()
        
        # Handle categorical variables if any
        df_processed = pd.get_dummies(df_selected, drop_first=True)
        
        # Scale numerical features
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(df_processed.drop(columns=[target]))
        
        return {
            'X': scaled_features,
            'y': df_processed[target].values,
            'feature_names': list(df_processed.drop(columns=[target]).columns),
            'scaler': scaler
        }