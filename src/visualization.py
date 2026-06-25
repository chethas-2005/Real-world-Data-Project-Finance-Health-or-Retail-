import plotly.graph_objects as go
import plotly.express as px

def plot_candlestick(df, title="Stock Price"):
    """
    Interactive candlestick chart with Moving Averages.
    """
    fig = go.Figure()
    
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Price'
    ))

    if 'SMA_20' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_20'], opacity=0.7, line=dict(color='blue', width=2), name='SMA 20'))
    if 'SMA_50' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], opacity=0.7, line=dict(color='orange', width=2), name='SMA 50'))

    fig.update_layout(title=title, xaxis_title='Date', yaxis_title='Price', template='plotly_dark')
    return fig

def plot_forecast(forecast, df, ticker):
    """
    Plot Prophet forecast.
    """
    fig = go.Figure()
    
    # Historical data
    df_reset = df.reset_index()
    if df_reset['Date'].dt.tz is not None:
        df_reset['Date'] = df_reset['Date'].dt.tz_localize(None)

    fig.add_trace(go.Scatter(x=df_reset['Date'], y=df_reset['Close'], name='Historical', line=dict(color='white')))
    
    # Forecast
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], name='Forecast', line=dict(color='red')))
    
    # Confidence intervals
    fig.add_trace(go.Scatter(
        x=forecast['ds'].tolist() + forecast['ds'][::-1].tolist(),
        y=forecast['yhat_upper'].tolist() + forecast['yhat_lower'][::-1].tolist(),
        fill='toself',
        fillcolor='rgba(255, 0, 0, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        showlegend=True,
        name='Confidence Interval'
    ))

    fig.update_layout(title=f'{ticker} Price Forecast', xaxis_title='Date', yaxis_title='Price', template='plotly_dark')
    return fig

def plot_correlation_matrix(data_dict):
    """
    Heatmap of daily returns correlation.
    """
    import pandas as pd
    tickers = list(data_dict.keys())
    close_prices = pd.DataFrame({t: data_dict[t]['Close'] for t in tickers})
    returns = close_prices.pct_change().dropna()
    corr = returns.corr()

    fig = px.imshow(corr, text_auto=True, aspect="auto", template='plotly_dark', title="Correlation of Daily Returns")
    return fig
