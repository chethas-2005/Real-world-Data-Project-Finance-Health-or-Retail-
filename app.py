import streamlit as st
import pandas as pd
from datetime import datetime, timedelta

from src.data_loader import fetch_stock_data, fetch_sp500_tickers
from src.features import add_technical_indicators
from src.visualization import plot_candlestick, plot_forecast, plot_correlation_matrix
from src.models import forecast_prophet, optimize_portfolio

st.set_page_config(page_title="Advanced Financial Dashboard", layout="wide", initial_sidebar_state="expanded")

st.title("📈 Advanced Financial Market Analysis & Prediction")

st.sidebar.header("Portfolio Configuration")
sp500_tickers = fetch_sp500_tickers()
default_tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA']
selected_tickers = st.sidebar.multiselect("Select Tickers for Portfolio", options=sp500_tickers, default=default_tickers)

# Date Range
end_date = datetime.today().date()
start_date = end_date - timedelta(days=365*2) # Default 2 years

start_date = st.sidebar.date_input("Start Date", start_date)
end_date = st.sidebar.date_input("End Date", end_date)

if not selected_tickers:
    st.warning("Please select at least one ticker.")
    st.stop()

# Fetch Data
with st.spinner("Fetching historical data..."):
    data_dict = fetch_stock_data(selected_tickers, start_date, end_date)

if not data_dict:
    st.error("Could not fetch data for the selected tickers.")
    st.stop()

st.success("Data fetched successfully!")

# Tab layout
tab1, tab2, tab3 = st.tabs(["📊 Exploratory Data Analysis", "🔮 Machine Learning Forecasting", "💼 Portfolio Optimization"])

with tab1:
    st.header("Exploratory Data Analysis")
    
    # Select specific ticker to view
    view_ticker = st.selectbox("Select Asset to View Details", options=selected_tickers)
    df = data_dict[view_ticker]
    
    # Feature Engineering
    df_features = add_technical_indicators(df)
    
    st.subheader(f"Interactive Price Chart with Technical Indicators: {view_ticker}")
    fig = plot_candlestick(df_features, title=f"{view_ticker} Price")
    st.plotly_chart(fig, use_container_width=True)

    if len(selected_tickers) > 1:
        st.subheader("Correlation Matrix of Daily Returns")
        corr_fig = plot_correlation_matrix(data_dict)
        st.plotly_chart(corr_fig, use_container_width=True)

with tab2:
    st.header("Time-Series Forecasting (Facebook Prophet)")
    st.write("Predicting future prices based on historical trends, seasonality, and patterns.")
    
    forecast_ticker = st.selectbox("Select Asset to Forecast", options=selected_tickers, key='forecast_ticker')
    periods = st.slider("Forecast Horizon (Days)", min_value=10, max_value=365, value=30)
    
    df_forecast_target = data_dict[forecast_ticker]
    
    with st.spinner("Training Prophet model and generating forecast..."):
        forecast = forecast_prophet(df_forecast_target, periods=periods)
        
    if forecast is not None:
        st.subheader(f"{forecast_ticker} Price Forecast for next {periods} days")
        forecast_fig = plot_forecast(forecast, df_forecast_target, forecast_ticker)
        st.plotly_chart(forecast_fig, use_container_width=True)
    else:
        st.error("Forecasting failed.")

with tab3:
    st.header("Markowitz Portfolio Optimization")
    st.write("Calculates the optimal weights for your selected assets to maximize the Sharpe ratio.")
    
    if len(selected_tickers) < 2:
        st.warning("Please select at least 2 tickers for portfolio optimization.")
    else:
        risk_free_rate = st.number_input("Risk-Free Rate (e.g., 0.02 for 2%)", value=0.02, step=0.01)
        
        with st.spinner("Optimizing portfolio..."):
            optimal_portfolio = optimize_portfolio(data_dict, risk_free_rate)
            
        if optimal_portfolio:
            st.subheader("Optimal Asset Allocation")
            
            # Display weights as a pie chart
            import plotly.express as px
            weights_df = pd.DataFrame(list(optimal_portfolio['weights'].items()), columns=['Ticker', 'Weight'])
            weights_df = weights_df[weights_df['Weight'] > 0.01] # Filter out near-zero weights
            
            fig_pie = px.pie(weights_df, values='Weight', names='Ticker', title="Optimal Portfolio Weights", template='plotly_dark')
            st.plotly_chart(fig_pie, use_container_width=True)
            
            # Display metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Expected Annual Return", f"{optimal_portfolio['expected_return']*100:.2f}%")
            col2.metric("Annual Volatility (Risk)", f"{optimal_portfolio['volatility']*100:.2f}%")
            col3.metric("Sharpe Ratio", f"{optimal_portfolio['sharpe_ratio']:.2f}")
