import pandas as pd
import numpy as np

def add_technical_indicators(df):
    """
    Adds Moving Averages, RSI, and MACD to the dataframe.
    """
    # Make a copy to avoid SettingWithCopyWarning
    df = df.copy()
    
    # Ensure 'Close' column exists
    if 'Close' not in df.columns:
        return df

    # Simple Moving Averages
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()

    # Relative Strength Index (RSI) - 14 days
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # MACD
    ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema_12 - ema_26
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    df['20_Day_STD'] = df['Close'].rolling(window=20).std()
    df['Upper_Band'] = df['SMA_20'] + (df['20_Day_STD'] * 2)
    df['Lower_Band'] = df['SMA_20'] - (df['20_Day_STD'] * 2)

    return df
