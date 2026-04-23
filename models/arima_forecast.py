import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import warnings

def run_arima_forecast(df, horizon, p=5, d=1, q=0, confidence_interval=0.95):
    """Trains an ARIMA model and returns the forecast and backtesting metrics."""
    warnings.filterwarnings("ignore")
    alpha = 1.0 - confidence_interval
    series = df['Price'].values
    dates = df['Date'].values
    order = (p, d, q) 
    
    metrics = {'mae': None, 'rmse': None}
    if len(series) > horizon * 3:
        train_size = len(series) - horizon
        train = series[:train_size]
        test = series[train_size:]
        
        try:
            model_bt = ARIMA(train, order=order)
            results_bt = model_bt.fit()
            
            forecast_bt_res = results_bt.get_forecast(steps=horizon)
            preds = forecast_bt_res.predicted_mean
            
            metrics['mae'] = mean_absolute_error(test, preds)
            metrics['rmse'] = np.sqrt(mean_squared_error(test, preds))
        except Exception as e:
            print(f"ARIMA backtesting failed: {e}")
            metrics['mae'] = 0.0
            metrics['rmse'] = 0.0
    
    model = ARIMA(series, order=order)
    results = model.fit()
    
    forecast_res = results.get_forecast(steps=horizon)
    pred_mean = forecast_res.predicted_mean
    conf_int = forecast_res.conf_int(alpha=alpha)
    
    last_date = df['Date'].iloc[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq='D')
    
    output_dates = [last_date] + list(future_dates)
    output_preds = [series[-1]] + list(pred_mean)
    output_lower = [series[-1]] + list(conf_int[:, 0])
    output_upper = [series[-1]] + list(conf_int[:, 1])
    
    output_df = pd.DataFrame({
        'Date': output_dates,
        'Pred': output_preds,
        'Lower_CI': output_lower,
        'Upper_CI': output_upper
    })
    
    return output_df, metrics
