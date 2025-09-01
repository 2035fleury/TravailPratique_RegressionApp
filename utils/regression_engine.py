import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
import statsmodels.api as sm
import json

class RegressionEngine:
    def __init__(self, dataframe):
        self.df = dataframe
        self.model = None
        
    def simple_linear_regression(self, independent_var, dependent_var):
        """Perform simple linear regression"""
        # Prepare data
        X = self.df[independent_var].values.reshape(-1, 1)
        y = self.df[dependent_var].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Get coefficients
        coefficients = {
            'intercept': float(model.intercept_),
            'slope': float(model.coef_[0])
        }
        
        # Prepare results for plotting
        plot_data = self._prepare_plot_data(X, y, model, independent_var, dependent_var)
        
        return {
            'metrics': {
                'mse': round(mse, 3),
                'rmse': round(rmse, 3),
                'mae': round(mae, 3),
                'r2': round(r2, 3)
            },
            'coefficients': coefficients,
            'equation': f"y = {coefficients['slope']:.3f}*x + {coefficients['intercept']:.3f}",
            'plot_data': plot_data
        }
    
    def multiple_linear_regression(self, independent_vars, dependent_var):
        """Perform multiple linear regression"""
        # Prepare data
        X = self.df[independent_vars]
        y = self.df[dependent_var]
        
        # Add constant for statsmodels
        X_sm = sm.add_constant(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train sklearn model
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Train statsmodels model for detailed statistics
        sm_model = sm.OLS(y, X_sm).fit()
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        adj_r2 = 1 - (1 - r2) * (len(y) - 1) / (len(y) - len(independent_vars) - 1)
        
        # Get coefficients with statistics
        coefficients = []
        for i, var in enumerate(['Intercept'] + independent_vars):
            coefficients.append({
                'variable': var,
                'coefficient': float(sm_model.params[i]),
                'std_error': float(sm_model.bse[i]),
                't_value': float(sm_model.tvalues[i]),
                'p_value': float(sm_model.pvalues[i])
            })
        
        return {
            'metrics': {
                'mse': round(mse, 3),
                'rmse': round(rmse, 3),
                'mae': round(mae, 3),
                'r2': round(r2, 3),
                'adjusted_r2': round(adj_r2, 3)
            },
            'coefficients': coefficients,
            'summary': sm_model.summary2().as_html(),
            'residuals_plot': self._prepare_residuals_plot(y_test, y_pred)
        }
    
    def _prepare_plot_data(self, X, y, model, x_var, y_var):
        """Prepare data for plotting"""
        # Generate prediction line
        x_range = np.linspace(X.min(), X.max(), 100)
        y_pred_range = model.predict(x_range.reshape(-1, 1))
        
        return {
            'actual': {
                'x': X.flatten().tolist(),
                'y': y.tolist(),
                'name': 'Actual Data',
                'mode': 'markers'
            },
            'prediction': {
                'x': x_range.tolist(),
                'y': y_pred_range.tolist(),
                'name': 'Regression Line',
                'mode': 'lines'
            },
            'labels': {
                'x': x_var,
                'y': y_var
            }
        }
    
    def _prepare_residuals_plot(self, y_true, y_pred):
        """Prepare residuals plot data"""
        residuals = y_true - y_pred
        
        return {
            'fitted': y_pred.tolist(),
            'residuals': residuals.tolist(),
            'zero_line': [0] * len(y_pred)
        }