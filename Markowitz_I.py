import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
import scipy.optimize as optimization
NUM_PORTFOLIOS = 10000
# on average there are 252 trading days in a year
NUM_TRADING_DAYS = 252
#stock we are going to handle
stocks = ['AAPL', 'WMT', 'TSLA', 'GE', 'AMZN', 'DB']

# HISTORICAL DATA
start_date = '2012-01-01'
end_date = '2017-01-01'

def download_data():
    # name of the stock, stock values (2010 - 2017) as the values
    stock_data= {}
    for stock in stocks:
        ticker = yf.Ticker(stock)
        stock_data[stock] = ticker.history( start=start_date , end=end_date)['Close']

    return pd.DataFrame(stock_data)

def show_data(data):
    data.plot(figsize=(10,5))
    plt.show()
    plt.close()
# normalization: to measure all variables in comparable metric

def calculate_return(data):
    log_return = np.log(data/data.shift(1))
    return log_return[1:]

def show_statistics(returns):
    print(returns.mean() * NUM_TRADING_DAYS)
    print(returns.cov() * NUM_TRADING_DAYS) # covarianzaaaaa

def show_mean_variance(returns, weights):
    portfolio_return = np.sum(returns.mean() * weights) * NUM_TRADING_DAYS
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * NUM_TRADING_DAYS, weights)))
    print(f'The estimated return of the portfolio is: {portfolio_return}')
    print(f'The expected volatility of the portfolio is : {portfolio_volatility}')

def generate_portfolio(returns):
    portfolio_means = []
    portfolio_risks = []
    portfolio_weights = []

    for _ in range(NUM_PORTFOLIOS):
        w = np.random.random(len(stocks))
        w /= np.sum(w)
        portfolio_weights.append(w)
        portfolio_means.append(np.sum(returns.mean() * w) * NUM_TRADING_DAYS)
        portfolio_risks.append(np.sqrt(np.dot(w.T, np.dot(returns.cov() * NUM_TRADING_DAYS, w))))
    return np.array(portfolio_weights), np.array(portfolio_means), np.array(portfolio_risks)

def show_portfolios(returns, volatilities):
    plt.figure(figsize=(10,6))
    plt.scatter( volatilities, returns, c = returns/volatilities, marker ='o')
    plt.grid(True)
    plt.ylabel('Expected returns')
    plt.xlabel('Expected volatility')
    plt.colorbar(label='Sharpe ratio')
    plt.show()

def statistics(weights, returns):
    portfolio_return = np.sum(returns.mean() * weights) * NUM_TRADING_DAYS
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * NUM_TRADING_DAYS, weights)))
    return np.array([portfolio_return, portfolio_volatility, portfolio_return/portfolio_volatility])

# scipy optimize module can find the minimum of a given portfolio


def min_function_sharpe(weights, returns):
    return -statistics(weights, returns)[2]

# sum w - 1 = 0         f(x)=0 this is the function to minimize
def optimize_portfolio(weights, returns):
    # sum of weights given is 1
    # the maximum of a f(x) is the minimum of -f(x)
    constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) -1}
    bounds = tuple((0,1) for _ in range(len(stocks)))
    return optimization.minimize(fun=min_function_sharpe, x0=weights[0],args=returns, method='SLSQP', bounds=bounds, constraints=constraints)

def print_optimal_portfolio(optimum, returns):
    #print(f'Optimal portfolio: {optimum['x'].round(3)}')
    print(f"Optimal portfolio: {optimum['x'].round(3)}")
    print(f'Expected volatility and sharpe ratio: {statistics(optimum["x"].round(3) , returns)}')

def show_optimal_portfolio(opt, rets, portfolio_rets, portfolio_vols):
    plt.figure(figsize=(10, 6))
    plt.scatter(portfolio_vols, portfolio_rets, c=portfolio_rets / portfolio_vols, marker='o')
    plt.grid(True)
    plt.ylabel('Expected returns')
    plt.xlabel('Expected volatility')
    plt.colorbar(label='Sharpe ratio')
    # plt.plot(statistics(opt['x'], rets)[1], statistics(opt['x'], rets[0]), 'g*' , markersize=20)
    # Obtenemos los estadísticos del portafolio óptimo (retorno, volatilidad, sharpe)
    result = statistics(opt['x'], rets)
    # Graficamos: result[1] es volatilidad (eje X), result[0] es retorno (eje Y)
    plt.plot(result[1], result[0], 'g*', markersize=20)
    plt.show()


if __name__ == '__main__':
    dataset = download_data()
    show_data(dataset)
    log_daily_returns = calculate_return(dataset)
    # show_statistics(log_daily_returns)
    pweights, means,risks = generate_portfolio(log_daily_returns)
    show_portfolios(means, risks)
    optium = optimize_portfolio(pweights, log_daily_returns)
    print_optimal_portfolio(optium, log_daily_returns)
    show_optimal_portfolio(optium, log_daily_returns, means, risks)
