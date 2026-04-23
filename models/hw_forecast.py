import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import warnings

def run_hw_forecast(df, horizon, trend='add', seasonal='add', seasonal_periods=7, confidence_interval=0.95):
    """Trains a Holt-Winters Exponential Smoothing model and returns the forecast and backtesting metrics."""
    warnings.filterwarnings("ignore")
    series = df['Price'].values
    dates = df['Date'].values
    
    metrics = {'mae': None, 'rmse': None}
    if len(series) > horizon * 3:
        train_size = len(series) - horizon
        train = series[:train_size]
        test = series[train_size:]
        
        try:
            model_bt = ExponentialSmoothing(
                train, 
                trend=trend, 
                seasonal=seasonal, 
                seasonal_periods=seasonal_periods,
                initialization_method="estimated"
            )
            results_bt = model_bt.fit()
            
            preds = results_bt.forecast(horizon)
            
            metrics['mae'] = mean_absolute_error(test, preds)
            metrics['rmse'] = np.sqrt(mean_squared_error(test, preds))
        except Exception as e:
            print(f"Holt-Winters backtesting failed: {e}")
            metrics['mae'] = 0.0
            metrics['rmse'] = 0.0
            
    try:
        model = ExponentialSmoothing(
            series, 
            trend=trend, 
            seasonal=seasonal, 
            seasonal_periods=seasonal_periods,
            initialization_method="estimated"
        )
        results = model.fit()
        
        pred_mean = results.forecast(horizon)
        
        if metrics['rmse'] and metrics['rmse'] > 0:
            std_error = metrics['rmse']
        else:
            std_error = np.std(series[-30:]) if len(series) > 30 else np.std(series)
            
        z_score = 1.96
        if confidence_interval == 0.80: z_score = 1.28
        elif confidence_interval == 0.90: z_score = 1.645
        elif confidence_interval == 0.99: z_score = 2.576
        
        sqrt_h = np.sqrt(np.arange(1, horizon + 1))
        margin_of_error = z_score * std_error * sqrt_h
        
        conf_int_lower = pred_mean - margin_of_error
        conf_int_upper = pred_mean + margin_of_error
        
    except Exception as e:
        print(f"HW Training failed: {e}")
        pred_mean = [series[-1]] * horizon
        conf_int_lower = pred_mean
        conf_int_upper = pred_mean

    last_date = df['Date'].iloc[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq='D')
    
    output_dates = [last_date] + list(future_dates)
    output_preds = [series[-1]] + list(pred_mean)
    output_lower = [series[-1]] + list(conf_int_lower)
    output_upper = [series[-1]] + list(conf_int_upper)
    
    output_df = pd.DataFrame({
        'Date': output_dates,
        'Pred': output_preds,
        'Lower_CI': output_lower,
        'Upper_CI': output_upper
    })
    
    return output_df, metrics
