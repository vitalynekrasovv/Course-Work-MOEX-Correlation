import numpy as np
import pandas as pd
from typing import Optional

def log_returns(prices):
    return np.log(prices / prices.shift(1)).dropna()

def rolling_volatility(returns, window=21):
    return returns.rolling(window=window).std()

def fisher_z(corr, eps=1e-06):
    clipped = np.clip(corr, -1 + eps, 1 - eps)
    return np.arctanh(clipped)

def fisher_z_inv(z):
    corr = np.tanh(z)
    np.fill_diagonal(corr, 1.0)
    return corr

def _upper_triangle_mask(n):
    return np.triu(np.ones((n, n), dtype=bool), k=1)

def frobenius_rmse(C_pred, C_true, in_fisher_space=True):
    n = C_pred.shape[0]
    mask = _upper_triangle_mask(n)
    if in_fisher_space:
        a = fisher_z(C_pred)[mask]
        b = fisher_z(C_true)[mask]
    else:
        a = C_pred[mask]
        b = C_true[mask]
    return float(np.sqrt(np.mean((a - b) ** 2)))

def mean_absolute_error_corr(C_pred, C_true):
    mask = _upper_triangle_mask(C_pred.shape[0])
    return float(np.mean(np.abs(C_pred[mask] - C_true[mask])))

def sign_accuracy(C_pred, C_true):
    mask = _upper_triangle_mask(C_pred.shape[0])
    correct = np.sign(C_pred[mask]) == np.sign(C_true[mask])
    return float(correct.mean())

def rolling_corr_matrix(returns, t, window=30):
    start = max(0, t - window)
    hist = returns.iloc[start:t]
    if len(hist) < 5:
        return np.eye(returns.shape[1])
    C = hist.corr().values
    if np.isnan(C).any():
        return np.eye(returns.shape[1])
    return C

def ewma_corr_matrix(returns, t, span=30):
    hist = returns.iloc[:t]
    if len(hist) < 5:
        return np.eye(returns.shape[1])
    ewm_cov = hist.ewm(span=span).cov().iloc[-returns.shape[1]:]
    cov = ewm_cov.values
    diag = np.sqrt(np.diag(cov))
    diag[diag == 0] = 1e-08
    outer = np.outer(diag, diag)
    C = cov / outer
    C = np.clip(C, -1.0, 1.0)
    np.fill_diagonal(C, 1.0)
    if np.isnan(C).any():
        return np.eye(returns.shape[1])
    return C

def future_corr_matrix(returns, t, horizon=7):
    future = returns.iloc[t:t + horizon]
    if len(future) < horizon:
        return None
    C = future.corr().values
    if np.isnan(C).any():
        return None
    return C

def build_edge_features(C_baseline, sector_matrix=None):
    N = C_baseline.shape[0]
    Z = fisher_z(C_baseline)
    if sector_matrix is not None:
        edge_feat = np.stack([Z, sector_matrix.astype(float)], axis=-1)
    else:
        edge_feat = Z[:, :, np.newaxis]
    return edge_feat

def build_sector_matrix(tickers, sector_map):
    N = len(tickers)
    M = np.zeros((N, N), dtype=float)
    sectors = [sector_map.get(t, 'unknown') for t in tickers]
    for i in range(N):
        for j in range(N):
            if sectors[i] == sectors[j] and sectors[i] != 'unknown':
                M[i, j] = 1.0
    return M
if __name__ == '__main__':
    np.random.seed(42)
    T, N = (200, 10)
    prices = pd.DataFrame(np.cumprod(1 + np.random.randn(T, N) * 0.01, axis=0), columns=[f'A{i}' for i in range(N)])
    returns = log_returns(prices)
    t = 100
    C_roll = rolling_corr_matrix(returns, t, window=30)
    C_ewma = ewma_corr_matrix(returns, t, span=30)
    C_true = future_corr_matrix(returns, t, horizon=7)
    Z = fisher_z(C_roll)
    C_back = fisher_z_inv(Z)
