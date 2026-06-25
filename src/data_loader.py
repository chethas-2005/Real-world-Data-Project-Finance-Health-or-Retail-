import yfinance as yf
import pandas as pd
import streamlit as st
from datetime import datetime, timedelta

@st.cache_data
def fetch_stock_data(tickers, start_date, end_date):
    """
    Fetch historical stock data for given tickers.
    Returns a dictionary of DataFrames.
    """
    data = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start_date, end=end_date)
            # Handle multi-index columns if yf returns them
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            df.dropna(inplace=True)
            if not df.empty:
                data[ticker] = df
        except Exception as e:
            st.error(f"Failed to fetch data for {ticker}: {e}")
    return data

@st.cache_data
def fetch_sp500_tickers():
    """
    Utility to fetch S&P 500 tickers from Wikipedia.
    """
    try:
        url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
        tables = pd.read_html(url)
        sp500_df = tables[0]
        return sp500_df['Symbol'].tolist()
    except Exception:
        return ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA']
