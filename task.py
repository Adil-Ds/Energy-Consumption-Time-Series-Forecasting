import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# For time series modeling
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from prophet import Prophet
import xgboost as xgb

# For evaluation metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

class EnergyConsumptionForecaster:
    """
    A comprehensive time series forecasting system for household energy consumption.
    Implements ARIMA, Prophet, and XGBoost models with feature engineering and evaluation.
    """
    
    def __init__(self):
        self.data = None
        self.processed_data = None
        self.models = {}
        self.predictions = {}
        self.metrics = {}
        
    def generate_sample_data(self, start_date='2023-01-01', periods=8760):
        """
        Generate realistic household energy consumption data
        Args:
            start_date: Start date for the time series
            periods: Number of hours to generate (8760 = 1 year)
        """
        print("Generating sample household energy consumption data...")
        
        # Create hourly datetime index
        dates = pd.date_range(start=start_date, periods=periods, freq='H')
        
        # Base consumption pattern
        np.random.seed(42)
        base_consumption = 2.5  # kW baseline
        
        # Create realistic consumption patterns
        consumption = []
        for i, date in enumerate(dates):
            # Seasonal pattern (higher in summer/winter for AC/heating)
            seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * date.dayofyear / 365.25 - np.pi/2)
            
            # Daily pattern (higher in evening, lower at night)
            if 6 <= date.hour <= 9:  # Morning peak
                daily_factor = 1.4
            elif 18 <= date.hour <= 22:  # Evening peak
                daily_factor = 1.6
            elif 23 <= date.hour or date.hour <= 5:  # Night low
                daily_factor = 0.7
            else:  # Day moderate
                daily_factor = 1.0
                
            # Weekend pattern (more consistent usage)
            if date.weekday() >= 5:  # Weekend
                weekend_factor = 1.1
            else:
                weekend_factor = 1.0
                
            # Random noise
            noise = np.random.normal(0, 0.15)
            
            # Combine all factors
            consumption_value = (base_consumption * seasonal_factor * 
                               daily_factor * weekend_factor * (1 + noise))
            
            # Ensure positive values
            consumption_value = max(0.1, consumption_value)
            consumption.append(consumption_value)
        
        # Create DataFrame
        self.data = pd.DataFrame({
            'DateTime': dates,
            'Global_active_power': consumption
        })
        
        print(f"Generated {len(self.data)} hourly observations")
        return self.data
    
    def load_and_parse_data(self, file_path=None):
        """
        Load and parse energy consumption data
        If no file path provided, generates sample data
        """
        if file_path is None:
            return self.generate_sample_data()
        
        try:
            # Load the dataset
            self.data = pd.read_csv(file_path, sep=';', low_memory=False)
            
            # Parse datetime
            self.data['DateTime'] = pd.to_datetime(
                self.data['Date'] + ' ' + self.data['Time'], 
                format='%d/%m/%Y %H:%M:%S'
            )
            
            # Convert power to numeric (handle '?' values)
            self.data['Global_active_power'] = pd.to_numeric(
                self.data['Global_active_power'], errors='coerce'
            )
            
            # Remove missing values
            self.data = self.data.dropna(subset=['Global_active_power'])
            
            print(f"Loaded {len(self.data)} observations")
            return self.data
            
        except Exception as e:
            print(f"Error loading data: {e}")
            print("Generating sample data instead...")
            return self.generate_sample_data()
    
    def resample_and_engineer_features(self, freq='H'):
        """
        Resample data and engineer time-based features
        Args:
            freq: Resampling frequency ('H' for hourly, 'D' for daily)
        """
        print(f"Resampling data to {freq} frequency and engineering features...")
        
        # Set DateTime as index
        df = self.data.set_index('DateTime')
        
        # Resample to specified frequency
        df_resampled = df['Global_active_power'].resample(freq).mean()
        
        # Create DataFrame with time features
        self.processed_data = pd.DataFrame({
            'consumption': df_resampled.values
        }, index=df_resampled.index)
        
        # Engineer time-based features
        self.processed_data['hour'] = self.processed_data.index.hour
        self.processed_data['day_of_week'] = self.processed_data.index.dayofweek
        self.processed_data['month'] = self.processed_data.index.month
        self.processed_data['quarter'] = self.processed_data.index.quarter
        self.processed_data['is_weekend'] = (self.processed_data.index.dayofweek >= 5).astype(int)
        
        # Cyclical encoding for temporal features
        self.processed_data['hour_sin'] = np.sin(2 * np.pi * self.processed_data['hour'] / 24)
        self.processed_data['hour_cos'] = np.cos(2 * np.pi * self.processed_data['hour'] / 24)
        self.processed_data['day_sin'] = np.sin(2 * np.pi * self.processed_data['day_of_week'] / 7)
        self.processed_data['day_cos'] = np.cos(2 * np.pi * self.processed_data['day_of_week'] / 7)
        self.processed_data['month_sin'] = np.sin(2 * np.pi * self.processed_data['month'] / 12)
        self.processed_data['month_cos'] = np.cos(2 * np.pi * self.processed_data['month'] / 12)
        
        # Lag features
        for lag in [1, 24, 168]:  # 1 hour, 1 day, 1 week ago
            self.processed_data[f'consumption_lag_{lag}'] = self.processed_data['consumption'].shift(lag)
        
        # Rolling statistics
        self.processed_data['consumption_ma_24'] = self.processed_data['consumption'].rolling(24).mean()
        self.processed_data['consumption_ma_168'] = self.processed_data['consumption'].rolling(168).mean()
        self.processed_data['consumption_std_24'] = self.processed_data['consumption'].rolling(24).std()
        
        # Remove rows with NaN values created by lag and rolling features
        self.processed_data = self.processed_data.dropna()
        
        print(f"Processed data shape: {self.processed_data.shape}")
        return self.processed_data
    
    def split_data(self, test_size=0.2):
        """Split data into train and test sets"""
        split_idx = int(len(self.processed_data) * (1 - test_size))
        
        self.train_data = self.processed_data.iloc[:split_idx]
        self.test_data = self.processed_data.iloc[split_idx:]
        
        print(f"Train data: {len(self.train_data)} observations")
        print(f"Test data: {len(self.test_data)} observations")
        
        return self.train_data, self.test_data
    
    def check_stationarity(self, series, title="Time Series"):
        """Check stationarity using Augmented Dickey-Fuller test"""
        print(f"\nStationarity Test for {title}:")
        result = adfuller(series.dropna())
        print(f'ADF Statistic: {result[0]:.6f}')
        print(f'p-value: {result[1]:.6f}')
        
        if result[1] <= 0.05:
            print("Series is stationary")
            return True
        else:
            print("Series is non-stationary")
            return False
    
    def fit_arima_model(self, order=(2, 1, 2)):
        """
        Fit ARIMA model
        Args:
            order: ARIMA order (p, d, q)
        """
        print(f"\nFitting ARIMA{order} model...")
        
        try:
            # Check stationarity
            self.check_stationarity(self.train_data['consumption'], "Training Data")
            
            # Fit ARIMA model
            model = ARIMA(self.train_data['consumption'], order=order)
            fitted_model = model.fit()
            
            # Make predictions
            forecast_steps = len(self.test_data)
            forecast = fitted_model.forecast(steps=forecast_steps)
            
            # Store results
            self.models['ARIMA'] = fitted_model
            self.predictions['ARIMA'] = forecast
            
            # Calculate metrics
            mae = mean_absolute_error(self.test_data['consumption'], forecast)
            rmse = np.sqrt(mean_squared_error(self.test_data['consumption'], forecast))
            
            self.metrics['ARIMA'] = {'MAE': mae, 'RMSE': rmse}
            
            print(f"ARIMA - MAE: {mae:.4f}, RMSE: {rmse:.4f}")
            
        except Exception as e:
            print(f"Error fitting ARIMA model: {e}")
            self.models['ARIMA'] = None
            self.predictions['ARIMA'] = None
            self.metrics['ARIMA'] = {'MAE': np.inf, 'RMSE': np.inf}
    
    def fit_prophet_model(self):
        """Fit Prophet model"""
        print("\nFitting Prophet model...")
        
        try:
            # Prepare data for Prophet
            prophet_train = pd.DataFrame({
                'ds': self.train_data.index,
                'y': self.train_data['consumption'].values
            })
            
            # Initialize and fit Prophet model
            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=True,
                seasonality_mode='multiplicative'
            )
            
            model.fit(prophet_train)
            
            # Create future dataframe
            future = pd.DataFrame({
                'ds': self.test_data.index
            })
            
            # Make predictions
            forecast = model.predict(future)
            
            # Store results
            self.models['Prophet'] = model
            self.predictions['Prophet'] = forecast['yhat'].values
            
            # Calculate metrics
            mae = mean_absolute_error(self.test_data['consumption'], forecast['yhat'])
            rmse = np.sqrt(mean_squared_error(self.test_data['consumption'], forecast['yhat']))
            
            self.metrics['Prophet'] = {'MAE': mae, 'RMSE': rmse}
            
            print(f"Prophet - MAE: {mae:.4f}, RMSE: {rmse:.4f}")
            
        except Exception as e:
            print(f"Error fitting Prophet model: {e}")
            self.models['Prophet'] = None
            self.predictions['Prophet'] = None
            self.metrics['Prophet'] = {'MAE': np.inf, 'RMSE': np.inf}
    
    def fit_xgboost_model(self):
        """Fit XGBoost model"""
        print("\nFitting XGBoost model...")
        
        try:
            # Prepare features (exclude target variable)
            feature_cols = [col for col in self.train_data.columns if col != 'consumption']
            
            X_train = self.train_data[feature_cols]
            y_train = self.train_data['consumption']
            X_test = self.test_data[feature_cols]
            
            # Initialize XGBoost model
            model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                objective='reg:squarederror'
            )
            
            # Fit model
            model.fit(X_train, y_train)
            
            # Make predictions
            predictions = model.predict(X_test)
            
            # Store results
            self.models['XGBoost'] = model
            self.predictions['XGBoost'] = predictions
            
            # Calculate metrics
            mae = mean_absolute_error(self.test_data['consumption'], predictions)
            rmse = np.sqrt(mean_squared_error(self.test_data['consumption'], predictions))
            
            self.metrics['XGBoost'] = {'MAE': mae, 'RMSE': rmse}
            
            print(f"XGBoost - MAE: {mae:.4f}, RMSE: {rmse:.4f}")
            
            # Feature importance
            feature_importance = model.feature_importances_
            feature_names = X_train.columns
            
            print("\nTop 5 Most Important Features:")
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
            
            for i, row in importance_df.head().iterrows():
                print(f"{row['feature']}: {row['importance']:.4f}")
                
        except Exception as e:
            print(f"Error fitting XGBoost model: {e}")
            self.models['XGBoost'] = None
            self.predictions['XGBoost'] = None
            self.metrics['XGBoost'] = {'MAE': np.inf, 'RMSE': np.inf}
    
    def plot_data_exploration(self):
        """Plot exploratory data analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Time series plot
        axes[0, 0].plot(self.processed_data.index, self.processed_data['consumption'])
        axes[0, 0].set_title('Energy Consumption Over Time')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Power (kW)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Hourly pattern
        hourly_avg = self.processed_data.groupby('hour')['consumption'].mean()
        axes[0, 1].bar(hourly_avg.index, hourly_avg.values)
        axes[0, 1].set_title('Average Consumption by Hour of Day')
        axes[0, 1].set_xlabel('Hour')
        axes[0, 1].set_ylabel('Average Power (kW)')
        
        # Daily pattern
        daily_avg = self.processed_data.groupby('day_of_week')['consumption'].mean()
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        axes[1, 0].bar(range(7), daily_avg.values)
        axes[1, 0].set_title('Average Consumption by Day of Week')
        axes[1, 0].set_xlabel('Day of Week')
        axes[1, 0].set_ylabel('Average Power (kW)')
        axes[1, 0].set_xticks(range(7))
        axes[1, 0].set_xticklabels(day_names)
        
        # Monthly pattern
        monthly_avg = self.processed_data.groupby('month')['consumption'].mean()
        axes[1, 1].bar(monthly_avg.index, monthly_avg.values)
        axes[1, 1].set_title('Average Consumption by Month')
        axes[1, 1].set_xlabel('Month')
        axes[1, 1].set_ylabel('Average Power (kW)')
        
        plt.tight_layout()
        plt.show()
    
    def plot_forecasts(self):
        """Plot actual vs forecasted values for all models"""
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot actual data for reference
        test_dates = self.test_data.index
        actual_values = self.test_data['consumption'].values
        
        # Combined comparison plot
        axes[0, 0].plot(test_dates, actual_values, label='Actual', linewidth=2, alpha=0.8)
        
        colors = ['red', 'green', 'blue']
        for i, (model_name, predictions) in enumerate(self.predictions.items()):
            if predictions is not None:
                axes[0, 0].plot(test_dates, predictions, 
                               label=f'{model_name}', linewidth=1.5, alpha=0.7, color=colors[i])
        
        axes[0, 0].set_title('All Models Comparison')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Power (kW)')
        axes[0, 0].legend()
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Individual model plots
        model_names = list(self.predictions.keys())
        positions = [(0, 1), (1, 0), (1, 1)]
        
        for i, model_name in enumerate(model_names):
            if i < 3 and self.predictions[model_name] is not None:
                row, col = positions[i]
                
                axes[row, col].plot(test_dates, actual_values, 
                                   label='Actual', linewidth=2, alpha=0.8)
                axes[row, col].plot(test_dates, self.predictions[model_name], 
                                   label=f'{model_name}', linewidth=1.5, alpha=0.7, color=colors[i])
                
                mae = self.metrics[model_name]['MAE']
                rmse = self.metrics[model_name]['RMSE']
                axes[row, col].set_title(f'{model_name} - MAE: {mae:.4f}, RMSE: {rmse:.4f}')
                axes[row, col].set_xlabel('Date')
                axes[row, col].set_ylabel('Power (kW)')
                axes[row, col].legend()
                axes[row, col].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def plot_residuals(self):
        """Plot residuals for model evaluation"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        actual_values = self.test_data['consumption'].values
        
        for i, (model_name, predictions) in enumerate(self.predictions.items()):
            if predictions is not None and i < 3:
                residuals = actual_values - predictions
                
                axes[i].scatter(predictions, residuals, alpha=0.6)
                axes[i].axhline(y=0, color='red', linestyle='--')
                axes[i].set_title(f'{model_name} Residuals')
                axes[i].set_xlabel('Predicted Values')
                axes[i].set_ylabel('Residuals')
        
        plt.tight_layout()
        plt.show()
    
    def compare_models(self):
        """Compare model performance"""
        print("\n" + "="*50)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*50)
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(self.metrics).T
        comparison_df = comparison_df.sort_values('MAE')
        
        print(comparison_df.round(4))
        
        # Plot comparison
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        models = comparison_df.index
        mae_values = comparison_df['MAE']
        rmse_values = comparison_df['RMSE']
        
        ax1.bar(models, mae_values, color=['skyblue', 'lightgreen', 'lightcoral'])
        ax1.set_title('Mean Absolute Error (MAE)')
        ax1.set_ylabel('MAE')
        ax1.tick_params(axis='x', rotation=45)
        
        ax2.bar(models, rmse_values, color=['skyblue', 'lightgreen', 'lightcoral'])
        ax2.set_title('Root Mean Square Error (RMSE)')
        ax2.set_ylabel('RMSE')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        # Best model
        best_model = comparison_df.index[0]
        print(f"\nBest performing model: {best_model}")
        print(f"MAE: {comparison_df.loc[best_model, 'MAE']:.4f}")
        print(f"RMSE: {comparison_df.loc[best_model, 'RMSE']:.4f}")
        
        return comparison_df
    
    def plot_feature_importance(self):
        """Plot XGBoost feature importance"""
        if 'XGBoost' in self.models and self.models['XGBoost'] is not None:
            model = self.models['XGBoost']
            
            # Get feature importance
            feature_cols = [col for col in self.train_data.columns if col != 'consumption']
            importance_df = pd.DataFrame({
                'feature': feature_cols,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=True)
            
            # Plot
            plt.figure(figsize=(10, 8))
            plt.barh(importance_df['feature'], importance_df['importance'])
            plt.title('XGBoost Feature Importance')
            plt.xlabel('Importance')
            plt.tight_layout()
            plt.show()
    
    def run_complete_analysis(self, file_path=None):
        """Run the complete forecasting analysis"""
        print("="*60)
        print("ENERGY CONSUMPTION TIME SERIES FORECASTING")
        print("="*60)
        
        # Step 1: Load and parse data
        self.load_and_parse_data(file_path)
        
        # Step 2: Resample and engineer features
        self.resample_and_engineer_features()
        
        # Step 3: Split data
        self.split_data()
        
        # Step 4: Exploratory data analysis
        print("\nGenerating exploratory data analysis plots...")
        self.plot_data_exploration()
        
        # Step 5: Fit models
        self.fit_arima_model()
        self.fit_prophet_model()
        self.fit_xgboost_model()
        
        # Step 6: Compare models
        comparison_results = self.compare_models()
        
        # Step 7: Visualizations
        print("\nGenerating forecast comparison plots...")
        self.plot_forecasts()
        
        print("\nGenerating residual plots...")
        self.plot_residuals()
        
        print("\nGenerating feature importance plot...")
        self.plot_feature_importance()
        
        return comparison_results
    
    def forecast_future(self, periods=24):
        """Generate future forecasts using the best model"""
        best_model_name = min(self.metrics.keys(), key=lambda x: self.metrics[x]['MAE'])
        
        print(f"\nGenerating {periods}-hour forecast using {best_model_name} model...")
        
        if best_model_name == 'ARIMA' and self.models['ARIMA'] is not None:
            future_forecast = self.models['ARIMA'].forecast(steps=periods)
            
        elif best_model_name == 'Prophet' and self.models['Prophet'] is not None:
            # Create future dates
            last_date = self.processed_data.index[-1]
            future_dates = pd.date_range(start=last_date + timedelta(hours=1), 
                                       periods=periods, freq='H')
            
            future_df = pd.DataFrame({'ds': future_dates})
            forecast = self.models['Prophet'].predict(future_df)
            future_forecast = forecast['yhat'].values
            
        elif best_model_name == 'XGBoost' and self.models['XGBoost'] is not None:
            # For XGBoost, we need to generate features for future periods
            # This is a simplified approach - in practice, you'd need recursive forecasting
            # or external feature sources for future time periods
            
            # Use the last known features as a baseline
            last_features = self.processed_data.iloc[-1:][
                [col for col in self.processed_data.columns if col != 'consumption']
            ]
            
            # Repeat last features for future periods (simplified approach)
            future_features = pd.concat([last_features] * periods, ignore_index=True)
            
            # Generate future time features
            last_date = self.processed_data.index[-1]
            future_dates = pd.date_range(start=last_date + timedelta(hours=1), 
                                       periods=periods, freq='H')
            
            # Update time-based features
            future_features['hour'] = [d.hour for d in future_dates]
            future_features['day_of_week'] = [d.dayofweek for d in future_dates]
            future_features['month'] = [d.month for d in future_dates]
            future_features['quarter'] = [d.quarter for d in future_dates]
            future_features['is_weekend'] = [int(d.dayofweek >= 5) for d in future_dates]
            
            # Update cyclical features
            future_features['hour_sin'] = np.sin(2 * np.pi * future_features['hour'] / 24)
            future_features['hour_cos'] = np.cos(2 * np.pi * future_features['hour'] / 24)
            future_features['day_sin'] = np.sin(2 * np.pi * future_features['day_of_week'] / 7)
            future_features['day_cos'] = np.cos(2 * np.pi * future_features['day_of_week'] / 7)
            future_features['month_sin'] = np.sin(2 * np.pi * future_features['month'] / 12)
            future_features['month_cos'] = np.cos(2 * np.pi * future_features['month'] / 12)
            
            future_forecast = self.models['XGBoost'].predict(future_features)
            
        else:
            print("No valid model available for forecasting")
            return None
        
        # Plot future forecast
        plt.figure(figsize=(12, 6))
        
        # Plot last 7 days of actual data
        recent_data = self.processed_data.tail(168)  # Last 7 days
        plt.plot(recent_data.index, recent_data['consumption'], 
                label='Historical Data', linewidth=2)
        
        # Plot forecast
        last_date = self.processed_data.index[-1]
        future_dates = pd.date_range(start=last_date + timedelta(hours=1), 
                                   periods=periods, freq='H')
        
        plt.plot(future_dates, future_forecast, 
                label=f'{best_model_name} Forecast', linewidth=2, linestyle='--')
        
        plt.title(f'{periods}-Hour Energy Consumption Forecast')
        plt.xlabel('Date')
        plt.ylabel('Power (kW)')
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
        return future_forecast

# Example usage and demonstration
if __name__ == "__main__":
    # Initialize forecaster
    forecaster = EnergyConsumptionForecaster()
    
    # Run complete analysis
    # Note: If you have the actual dataset file, replace None with the file path
    # forecaster.run_complete_analysis('path/to/household_power_consumption.txt')
    results = forecaster.run_complete_analysis('household_power_consumption.txt')
    
    # Generate future forecast
    future_predictions = forecaster.forecast_future(periods=48)  # 48-hour forecast
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("\nKey Insights:")
    print("- Energy consumption shows clear daily and weekly patterns")
    print("- Peak usage typically occurs in morning (6-9 AM) and evening (6-10 PM)")
    print("- Weekend usage patterns differ from weekdays")
    print("- Seasonal variations affect overall consumption levels")
    print("\nModel Recommendations:")
    print("- ARIMA: Good for capturing linear trends and seasonality")
    print("- Prophet: Excellent for handling multiple seasonalities")
    print("- XGBoost: Best for capturing complex non-linear relationships")
    
    # Additional analysis: Autocorrelation
    print("\nGenerating autocorrelation analysis...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # ACF and PACF plots for ARIMA model selection
    plot_acf(forecaster.train_data['consumption'].dropna(), ax=ax1, lags=50)
    plot_pacf(forecaster.train_data['consumption'].dropna(), ax=ax2, lags=50)
    
    ax1.set_title('Autocorrelation Function (ACF)')
    ax2.set_title('Partial Autocorrelation Function (PACF)')
    
    plt.tight_layout()
    plt.show()
    
    print("\nForecasting analysis completed successfully!")
    print("All models have been trained and evaluated.")
    print("Use the comparison results to select the best model for your specific use case.")