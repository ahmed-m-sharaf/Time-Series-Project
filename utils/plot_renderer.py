import plotly.graph_objects as go
import pandas as pd

def render_forecast_plot(df_historical, df_forecast, model_name, include_sma=False, include_ema=False):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df_historical['Date'],
        y=df_historical['Price'],
        mode='lines',
        name='Historical BTC Price',
        line=dict(color='#1f77b4', width=2)
    ))
    
    if include_sma and 'SMA_30' in df_historical.columns:
        fig.add_trace(go.Scatter(
            x=df_historical['Date'],
            y=df_historical['SMA_30'],
            mode='lines',
            name='30-Day SMA',
            line=dict(color='#ff7f0e', width=1.5, dash='dot')
        ))
        
    if include_ema and 'EMA_30' in df_historical.columns:
        fig.add_trace(go.Scatter(
            x=df_historical['Date'],
            y=df_historical['EMA_30'],
            mode='lines',
            name='30-Day EMA',
            line=dict(color='#2ca02c', width=1.5, dash='dot')
        ))

    fig.add_trace(go.Scatter(
        x=df_forecast['Date'],
        y=df_forecast['Pred'],
        mode='lines',
        name=f'{model_name} Forecast',
        line=dict(color='#d62728', width=2, dash='dash')
    ))
    
    last_historical = df_historical.iloc[-1]
    first_forecast = df_forecast.iloc[0]
    
    x_ci = list(df_forecast['Date']) + list(df_forecast['Date'])[::-1]
    y_ci = list(df_forecast['Upper_CI']) + list(df_forecast['Lower_CI'])[::-1]

    fig.add_trace(go.Scatter(
        x=x_ci,
        y=y_ci,
        fill='toself',
        fillcolor='rgba(214, 39, 40, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        showlegend=True,
        name='Uncertainty Zone'
    ))
    
    fig.add_trace(go.Scatter(
        x=[last_historical['Date']],
        y=[last_historical['Price']],
        mode='markers',
        name='Forecast Start',
        marker=dict(color='black', size=10, symbol='circle-open', line=dict(width=2))
    ))

    fig.update_layout(
        title=f'Bitcoin Price Forecast ({model_name})',
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        hovermode='x unified',
        template='plotly_white',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    return fig

import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
import numpy as np

def render_decomposition_plot(df, column='Price', period=30):
    df_temp = df.set_index('Date')    
    try:
        decomp = seasonal_decompose(df_temp[column].values, model='additive', period=period)
        
        from plotly.subplots import make_subplots
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, 
                            subplot_titles=('Observed', 'Trend', 'Seasonal', 'Residuals'))

        fig.add_trace(go.Scatter(x=df['Date'], y=decomp.observed, mode='lines', name='Observed'), row=1, col=1)
        fig.add_trace(go.Scatter(x=df['Date'], y=decomp.trend, mode='lines', name='Trend'), row=2, col=1)
        fig.add_trace(go.Scatter(x=df['Date'], y=decomp.seasonal, mode='lines', name='Seasonal'), row=3, col=1)
        fig.add_trace(go.Scatter(x=df['Date'], y=decomp.resid, mode='markers', name='Residuals'), row=4, col=1)

        fig.update_layout(height=800, title_text="Seasonal Decomposition", showlegend=False, template='plotly_white')
        return fig
    except Exception as e:
        print(f"Decomposition failed: {e}")
        return go.Figure()

def render_acf_pacf_plots(df, column='Price', lags=40):

    from statsmodels.tsa.stattools import acf, pacf
    from plotly.subplots import make_subplots
    
    series = df[column].dropna()
    
    try:
        acf_vals, acf_confint = acf(series, nlags=lags, alpha=0.05)
        pacf_vals, pacf_confint = pacf(series, nlags=lags, alpha=0.05)
        
        acf_confint = acf_confint - acf_confint.mean(axis=1)[:, None]
        pacf_confint = pacf_confint - pacf_confint.mean(axis=1)[:, None]

        fig = make_subplots(rows=1, cols=2, subplot_titles=('Autocorrelation (ACF)', 'Partial Autocorrelation (PACF)'))

        fig.add_trace(go.Bar(x=np.arange(len(acf_vals)), y=acf_vals, name='ACF', marker_color='blue'), row=1, col=1)
        fig.add_trace(go.Scatter(x=np.arange(len(acf_vals)), y=acf_confint[:, 1], mode='lines', line=dict(color='rgba(255,0,0,0.5)', dash='dash'), name='95% CI'), row=1, col=1)
        fig.add_trace(go.Scatter(x=np.arange(len(acf_vals)), y=acf_confint[:, 0], mode='lines', line=dict(color='rgba(255,0,0,0.5)', dash='dash'), showlegend=False), row=1, col=1)

        fig.add_trace(go.Bar(x=np.arange(len(pacf_vals)), y=pacf_vals, name='PACF', marker_color='green'), row=1, col=2)
        fig.add_trace(go.Scatter(x=np.arange(len(pacf_vals)), y=pacf_confint[:, 1], mode='lines', line=dict(color='rgba(255,0,0,0.5)', dash='dash'), showlegend=False), row=1, col=2)
        fig.add_trace(go.Scatter(x=np.arange(len(pacf_vals)), y=pacf_confint[:, 0], mode='lines', line=dict(color='rgba(255,0,0,0.5)', dash='dash'), showlegend=False), row=1, col=2)

        fig.update_layout(height=400, title_text="ACF & PACF Analysis", showlegend=False, template='plotly_white')
        return fig
    except Exception as e:
        print(f"ACF/PACF calculation failed: {e}")
        return go.Figure()
