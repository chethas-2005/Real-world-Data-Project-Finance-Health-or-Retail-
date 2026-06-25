import pandas as pd
import numpy as np
from prophet import Prophet
import scipy.optimize as sco

def forecast_prophet(df, periods=30):
    """
    Forecasting using Facebook Prophet.
    """
    # Prophet requires 'ds' (date) and 'y' (target) columns
    if 'Close' not in df.columns:
        return None

    # Reset index to get Date as a column
    df_prophet = df.reset_index()[['Date', 'Close']]
    df_prophet.rename(columns={'Date': 'ds', 'Close': 'y'}, inplace=True)
    
    # Remove timezone info if present to avoid Prophet issues
    if df_prophet['ds'].dt.tz is not None:
        df_prophet['ds'] = df_prophet['ds'].dt.tz_localize(None)

    model = Prophet(daily_seasonality=False)
    model.fit(df_prophet)

    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    
    return forecast

def optimize_portfolio(data_dict, risk_free_rate=0.02):
    """
    Markowitz Portfolio Optimization.
    data_dict: dictionary of {ticker: dataframe}
    """
    tickers = list(data_dict.keys())
    if len(tickers) < 2:
        return None

    # Align closing prices
    close_prices = pd.DataFrame({t: data_dict[t]['Close'] for t in tickers})
    close_prices.dropna(inplace=True)
    
    # Calculate daily log returns
    returns = np.log(close_prices / close_prices.shift(1)).dropna()
    
    # Annualized mean returns and covariance
    mean_returns = returns.mean() * 252
    cov_matrix = returns.cov() * 252

    num_assets = len(tickers)
    
    def portfolio_performance(weights, mean_returns, cov_matrix):
        returns = np.sum(mean_returns * weights)
        std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        return std, returns

    def negative_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
        p_std, p_ret = portfolio_performance(weights, mean_returns, cov_matrix)
        return -(p_ret - risk_free_rate) / p_std

    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for _ in range(num_assets))
    initial_guess = num_assets * [1. / num_assets]

    optimal_res = sco.minimize(
        negative_sharpe_ratio, 
        initial_guess, 
        args=(mean_returns, cov_matrix, risk_free_rate), 
        method='SLSQP', 
        bounds=bounds, 
        constraints=constraints
    )

    return {
        'weights': dict(zip(tickers, optimal_res.x)),
        'expected_return': portfolio_performance(optimal_res.x, mean_returns, cov_matrix)[1],
        'volatility': portfolio_performance(optimal_res.x, mean_returns, cov_matrix)[0],
        'sharpe_ratio': -optimal_res.fun
    }
