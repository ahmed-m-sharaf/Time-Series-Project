import streamlit as st
import pandas as pd
from utils.data_handler import parse_and_validate_csv, add_technical_indicators
from utils.plot_renderer import render_forecast_plot, render_decomposition_plot, render_acf_pacf_plots
from models.prophet_forecast import run_prophet_forecast
from models.arima_forecast import run_arima_forecast
from models.hw_forecast import run_hw_forecast

st.set_page_config(page_title="Bitcoin Price Forecasting Portal", page_icon="img/iti.png", layout="wide")

st.markdown("""
<style>
    .metric-card {
        background-color: #1E1E1E;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-value {
        font-size: 2em;
        font-weight: bold;
        color: #00FF00;
    }
</style>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1, 8])
with col1:
    st.image("img/iti.png", use_container_width=True)
with col2:
    st.title("Bitcoin Price Forecasting Portal")
st.markdown("Upload a Kaggle Bitcoin historical dataset and generate time-series forecasts using statistical models.")

if 'raw_df' not in st.session_state:
    st.session_state.raw_df = None

with st.sidebar:
    st.header("1. Data Upload")
    uploaded_file = st.file_uploader("Upload BTC CSV (Kaggle Format)", type=['csv'])
    
    price_col = st.selectbox("Price Value to Forecast", options=["Close", "Open", "High", "Low"])
    
    st.header("2. Forecasting Parameters")
    model_selection = st.selectbox("Model Selection", ["Prophet", "ARIMA", "Holt-Winters"])
    
    with st.expander("Model Hyperparameters", expanded=True):
        if model_selection == "ARIMA":
            p_arima = st.number_input("p (AR)", min_value=0, max_value=10, value=5)
            d_arima = st.number_input("d (I)", min_value=0, max_value=5, value=1)
            q_arima = st.number_input("q (MA)", min_value=0, max_value=10, value=0)
        elif model_selection == "Holt-Winters":
            hw_trend = st.selectbox("Trend Component", ["add", "mul", "None"])
            hw_seasonal = st.selectbox("Seasonal Component", ["add", "mul", "None"])
            hw_periods = st.number_input("Seasonal Periods", min_value=2, max_value=365, value=7)
            if hw_trend == "None": hw_trend = None
            if hw_seasonal == "None": hw_seasonal = None
        else:
            st.info("No hyperparameters available for Prophet.")

    st.header("3. Advanced Settings")
    with st.expander("Settings & Visualizations", expanded=False):
        forecast_horizon = st.slider("Forecast Horizon (Days)", min_value=7, max_value=90, value=30, step=1)
        confidence_interval = st.slider("Confidence Interval", min_value=0.50, max_value=0.99, value=0.95, step=0.01)
        include_sma = st.checkbox("Show 30-Day SMA")
        include_ema = st.checkbox("Show 30-Day EMA")
    
    generate_btn = st.button("Generate Forecast", use_container_width=True, type="primary")

if uploaded_file is not None:
    df, error = parse_and_validate_csv(uploaded_file, price_col)
    
    if error:
        st.error(error)
    else:
        st.success(f"Data ingested successfully! {len(df)} days loaded, from {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}.")
        
        with st.expander("View Data Overview", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Recent Data Points**")
                st.dataframe(df.tail(3), use_container_width=True)
            with col2:
                st.write("**Data Statistics**")
                st.dataframe(df.describe(), use_container_width=True)

        st.session_state.raw_df = df

        tab1, tab2 = st.tabs(["Time Series Analysis", "Forecasting"])
        
        with tab1:
            st.subheader("Exploratory Time Series Analysis")
            
            diff_order = st.number_input("Differencing Order (d)", min_value=0, max_value=5, value=0, help="Apply differencing to make the time series stationary.")
            seasonal_diff = st.number_input("Seasonal Differencing (D)", min_value=0, max_value=365, value=0, help="Apply seasonal differencing with specified period.")
            
            if st.button("Generate Time Series Analysis"):
                with st.spinner("Analyzing data..."):
                    ts_df = st.session_state.raw_df.copy()
                    
                    if seasonal_diff > 0:
                        ts_df['Price'] = ts_df['Price'].diff(seasonal_diff)
                    if diff_order > 0:
                        ts_df['Price'] = ts_df['Price'].diff(diff_order)
                        
                    ts_df.dropna(inplace=True)
                    
                    dec_fig = render_decomposition_plot(ts_df, column='Price')
                    st.plotly_chart(dec_fig, use_container_width=True)
                    
                    acf_fig = render_acf_pacf_plots(ts_df, column='Price')
                    st.plotly_chart(acf_fig, use_container_width=True)
                    
        with tab2:
            if generate_btn:
                with st.spinner(f"Training {model_selection} model and generating forecast..."):
                    plot_df = st.session_state.raw_df.copy()
                    if include_sma or include_ema:
                        plot_df = add_technical_indicators(plot_df, sma_window=30, ema_window=30)
                    
                    if model_selection == "Prophet":
                        forecast_df, metrics = run_prophet_forecast(st.session_state.raw_df, horizon=forecast_horizon, confidence_interval=confidence_interval)
                    elif model_selection == "ARIMA":
                        forecast_df, metrics = run_arima_forecast(st.session_state.raw_df, horizon=forecast_horizon, p=p_arima, d=d_arima, q=q_arima, confidence_interval=confidence_interval)
                    elif model_selection == "Holt-Winters":
                        forecast_df, metrics = run_hw_forecast(st.session_state.raw_df, horizon=forecast_horizon, trend=hw_trend, seasonal=hw_seasonal, seasonal_periods=hw_periods, confidence_interval=confidence_interval)
                    
                    st.subheader(f"Price Trend & Forecast ({model_selection})")
                    
                    fig = render_forecast_plot(
                        df_historical=plot_df, 
                        df_forecast=forecast_df, 
                        model_name=model_selection,
                        include_sma=include_sma,
                        include_ema=include_ema
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.subheader("Backtesting Performance Metrics")
                    st.markdown("Metrics computed on historical hold-out set matching the forecast horizon.")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if metrics['mae'] is not None:
                            st.markdown(f'<div class="metric-card"><h4>Mean Absolute Error (MAE)</h4><div class="metric-value">${metrics["mae"]:,.2f}</div></div>', unsafe_allow_html=True)
                        else:
                            st.warning("MAE unavailable (insufficient data for horizon split).")
                            
                    with col2:
                        if metrics['rmse'] is not None:
                            st.markdown(f'<div class="metric-card"><h4>Root Mean Squared Error (RMSE)</h4><div class="metric-value">${metrics["rmse"]:,.2f}</div></div>', unsafe_allow_html=True)
                        else:
                            st.warning("RMSE unavailable (insufficient data for horizon split).")
else:
    st.info("Please upload a CSV file from the sidebar to begin.")
    
    st.markdown("""
    ### About this App
    This time-series forecasting portal is built to ingest standard Kaggle tabular datasets for Bitcoin.
    
    1. **Upload** your dataset via the sidebar.
    2. **Configure** your target columns, models, and prediction parameters.
    3. **Generate** and view backtesting metrics with interactive Plotly charting.
    """)
