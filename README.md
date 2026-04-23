# Bitcoin Price Forecasting Portal

This project is an interactive web application built with Streamlit for analyzing and forecasting Bitcoin (BTC) price trends. It accepts historical standard Kaggle datasets and performs in-depth exploratory data analysis (EDA), backtesting, and future forecasting using statistical models.

## Features
- **Data Ingestion & Overview**: Upload custom Kaggle BTC datasets. Handles missing trading days and timestamp parsing automatically, providing instant dataset statistics and recent data points via an interactive dashboard.
- **Exploratory Time Series Analysis**: Built-in dynamic plots for Seasonal Decomposition and Autocorrelation (ACF/PACF) to quickly understand momentum and underlying seasonality.
- **Dynamic Configuration**: Adjust the forecast horizon and prediction confidence intervals seamlessly using a modern slider interface and organized expanders.
- **Forecasting Engines**: Choose between Facebook's `Prophet`, `ARIMA`, and `Holt-Winters` Exponential Smoothing models with full control over custom hyperparameters.
- **Interactive Visualizations**: Dynamic high-fidelity charts using Plotly highlighting historical data, customizable moving averages (SMA/EMA), forecast uncertainty zones, and predictive trends.
- **Performance Evaluation**: Out-of-the-box backtesting to compute Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) against real historical hold-out samples.

## Setup Instructions

1. **Clone the repository or navigate to the project directory**
2. **Setup Virtual Environment (optional but recommended)**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: Prophet may require C++ compilers on some systems. Please consult the [Prophet installation guide](https://facebook.github.io/prophet/docs/installation.html) if you run into issues).*
4. **Run the Application**
   ```bash
   streamlit run app.py
   ```

## Recommended Dataset
For testing, download standard BTC datasets from Kaggle. A recommended link:
[Bitcoin Historical Data (Kaggle)](https://www.kaggle.com/datasets/mczielinski/bitcoin-historical-data)

## Forecasting Models
Cryptocurrency markets are highly volatile, exhibiting sudden trend breaks, weekend trading variations, and high noise-to-signal ratios. 
- **Prophet**: Chosen for its capability to handle missing data inherently and its robustness against outliers. It decomposes time series into trend, seasonality, and holidays, adapting well to regime changes.
- **ARIMA** (Auto-Regressive Integrated Moving Average): Accounts for the autocorrelation in BTC prices. The `d` component (differencing) handles the non-stationary nature (random-walk like behavior) of financial assets to make stable short-to-medium predictions based on momentum and mean-reversion.
- **Holt-Winters**: Uses exponential smoothing to capture level, trend, and distinct seasonal patterns, gracefully adjusting weights to give strictly more importance to recent pricing data.
