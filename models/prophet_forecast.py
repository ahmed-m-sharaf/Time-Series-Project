import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

def run_prophet_forecast(df, horizon, confidence_interval=0.95):
    """Trains a Prophet model and returns the forecast and backtesting metrics."""
    prophet_df = pd.DataFrame({
        'ds': df['Date'],
        'y': df['Price']
    })
    
    metrics = {'mae': None, 'rmse': None}
    if len(prophet_df) > horizon * 3:
        train_size = len(prophet_df) - horizon
        train_df = prophet_df.iloc[:train_size]
        test_df = prophet_df.iloc[train_size:]
        
        model_bt = Prophet(interval_width=confidence_interval)
        model_bt.fit(train_df)
        
        future_bt = model_bt.make_future_dataframe(periods=horizon, freq='D')
        forecast_bt = model_bt.predict(future_bt)
        
        preds = forecast_bt['yhat'].iloc[-horizon:].values
        actuals = test_df['y'].values
        
        metrics['mae'] = mean_absolute_error(actuals, preds)
        metrics['rmse'] = np.sqrt(mean_squared_error(actuals, preds))
    
    model = Prophet(interval_width=confidence_interval)
    model.fit(prophet_df)
    
    future = model.make_future_dataframe(periods=horizon, freq='D')
    forecast = model.predict(future)
    
    forecast_results = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(horizon + 1)
    
    output_df = pd.DataFrame({
        'Date': forecast_results['ds'],
        'Pred': forecast_results['yhat'],
        'Lower_CI': forecast_results['yhat_lower'],
        'Upper_CI': forecast_results['yhat_upper']
    })
    
    return output_df, metrics
