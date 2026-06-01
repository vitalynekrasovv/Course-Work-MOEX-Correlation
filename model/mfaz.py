import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional

def compute_betas(returns, market_returns=None, window=None):
    if market_returns is None:
        market_returns = returns.mean(axis=1)
    if window is not None:
        returns = returns.iloc[-window:]
        market_returns = market_returns.iloc[-window:]
    mkt = market_returns.values
    rhos = np.array([float(np.corrcoef(returns[col].values, mkt)[0, 1]) for col in returns.columns])
    rhos = np.where(np.isfinite(rhos), rhos, 0.0)
    return np.clip(rhos, -1.0, 1.0)

def decompose_corr(C, betas):
    N = C.shape[0]
    C_market = np.outer(betas, betas)
    C_idio = C - C_market
    np.fill_diagonal(C_idio, 0.0)
    np.fill_diagonal(C_market, 1.0)
    C_idio = np.clip(C_idio, -1.0 - C_market, 1.0 - C_market)
    C_idio = np.clip(C_idio, -0.999, 0.999)
    return (C_market, C_idio)

@dataclass
class MFAZResult:
    z_idio: np.ndarray
    C_market: np.ndarray
    C_idio: np.ndarray
    betas: np.ndarray
    C_raw: np.ndarray
    stretch: float

def mfaz_forward(C, betas, eps=1e-06):
    N = C.shape[0]
    C_market, C_idio = decompose_corr(C, betas)
    C_idio_safe = np.clip(C_idio, -1 + eps, 1 - eps)
    z_idio = np.arctanh(C_idio_safe)
    np.fill_diagonal(z_idio, 0.0)
    mask = np.triu_indices(N, k=1)
    z_standard = np.arctanh(np.clip(C, -1 + eps, 1 - eps))
    std_standard = z_standard[mask].std()
    std_idio = z_idio[mask].std()
    stretch = std_idio / std_standard if std_standard > 1e-08 else 1.0
    return MFAZResult(z_idio=z_idio, C_market=C_market, C_idio=C_idio, betas=betas, C_raw=C, stretch=float(stretch))

def mfaz_inverse(z_idio_pred, C_market):
    C_idio_pred = np.tanh(z_idio_pred)
    np.fill_diagonal(C_idio_pred, 0.0)
    C_pred = C_idio_pred + C_market
    C_pred = np.clip(C_pred, -1.0, 1.0)
    C_pred = (C_pred + C_pred.T) / 2.0
    np.fill_diagonal(C_pred, 1.0)
    return C_pred

def mfaz_baseline_delta(C_current, C_future, betas, eps=1e-06):
    mfaz_cur = mfaz_forward(C_current, betas, eps)
    mfaz_fut = mfaz_forward(C_future, betas, eps)
    delta_z = mfaz_fut.z_idio - mfaz_cur.z_idio
    np.fill_diagonal(delta_z, 0.0)
    return delta_z.astype(np.float32)

def edge_weights_original(C, **kw):
    W = np.sqrt(np.clip(2.0 * (1.0 - C), 0.0, None))
    np.fill_diagonal(W, 0.0)
    return W

def edge_weights_relative(C, **kw):
    W = np.sqrt(np.clip(2.0 * (1.0 - C), 0.0, None))
    np.fill_diagonal(W, 0.0)
    mean = W[W > 0].mean()
    return W / mean if mean > 1e-10 else W

def edge_weights_idio(C, betas=None, **kw):
    if betas is None:
        return edge_weights_original(C)
    _, C_idio = decompose_corr(C, betas)
    W = np.sqrt(np.clip(2.0 * (1.0 - C_idio), 0.0, None))
    np.fill_diagonal(W, 0.0)
    return W

def edge_weights_power(C, alpha=2.0, **kw):
    W = np.clip(1.0 - C, 0.0, None) ** alpha
    np.fill_diagonal(W, 0.0)
    return W

def edge_weights_tanh_stretch(C, gamma=3.0, **kw):
    C_max = C[np.triu_indices(C.shape[0], k=1)].max()
    W = np.tanh(gamma * np.clip(C_max - C, 0.0, None))
    np.fill_diagonal(W, 0.0)
    return W

def edge_weights_fisher_dist(C, betas=None, eps=1e-06, **kw):
    if betas is not None:
        _, C_idio = decompose_corr(C, betas)
        C_idio_safe = np.clip(C_idio, -1 + eps, 1 - eps)
        Z = np.arctanh(C_idio_safe)
    else:
        Z = np.arctanh(np.clip(C, -1 + eps, 1 - eps))
    np.fill_diagonal(Z, 0.0)
    sigma = np.abs(Z[np.triu_indices(Z.shape[0], k=1)]).std()
    sigma = max(sigma, 0.01)
    W = np.exp(-np.abs(Z) / sigma)
    np.fill_diagonal(W, 0.0)
    return W

def edge_weights_knn_idio(C, betas=None, k=6, **kw):
    if betas is None:
        C_use = C
    else:
        _, C_use = decompose_corr(C, betas)
    N = C_use.shape[0]
    W = np.zeros((N, N), dtype=np.float64)
    C_off = C_use.copy()
    np.fill_diagonal(C_off, -np.inf)
    k_eff = min(k, N - 1)
    for i in range(N):
        idx = np.argpartition(C_off[i], -k_eff)[-k_eff:]
        mask = C_off[i, idx] > 0
        W[i, idx[mask]] = C_off[i, idx[mask]]
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0.0)
    return W


WEIGHT_FORMULAS = {
    'original': (edge_weights_original, 'sqrt(2(1-C))'),
    'relative': (edge_weights_relative, 'sqrt(2(1-C))/mean'),
    'idio': (edge_weights_idio, 'sqrt(2(1-C_idio))'),
    'power2': (edge_weights_power, '(1-C)^2'),
    'power3': (lambda C, **kw: edge_weights_power(C, alpha=3.0, **kw), '(1-C)^3'),
    'tanh3': (edge_weights_tanh_stretch, 'tanh(3*(Cmax-C))'),
    'tanh5': (lambda C, **kw: edge_weights_tanh_stretch(C, gamma=5.0, **kw), 'tanh(5*(Cmax-C))'),
    'fisher_dist': (edge_weights_fisher_dist, 'exp(-|z*|/sigma)'),
    'knn_idio': (edge_weights_knn_idio, 'top-6 C_idio'),
    'knn_idio_8': (lambda C, **kw: edge_weights_knn_idio(C, k=8, **kw), 'top-8 C_idio'),
}


def get_weight_formula(name):
    if name not in WEIGHT_FORMULAS:
        raise ValueError(f'Неизвестная формула: {name}. Доступные: {list(WEIGHT_FORMULAS.keys())}')
    return WEIGHT_FORMULAS[name][0]

def compare_weight_formulas(C, betas):
    rows = []
    mask = np.triu_indices(C.shape[0], k=1)
    for name, (fn, desc) in WEIGHT_FORMULAS.items():
        try:
            W = fn(C, betas=betas)
            vals = W[mask]
            rows.append({'name': name, 'desc': desc, 'min': vals.min(), 'max': vals.max(), 'mean': vals.mean(), 'std': vals.std(), 'range': vals.max() - vals.min(), 'cv': vals.std() / vals.mean() if vals.mean() > 0 else 0})
        except Exception as e:
            rows.append({'name': name, 'desc': desc, 'error': str(e)})
    df = pd.DataFrame(rows).sort_values('range', ascending=False)
    return df

def mfaz_diagnostics(returns, window=60):
    from utils.math_utils import rolling_corr_matrix
    T = len(returns)
    t = min(T - 1, window + 10)
    betas = compute_betas(returns, window=window)
    C = rolling_corr_matrix(returns, t, window=window)
    eps = 1e-06
    z_standard = np.arctanh(np.clip(C, -1 + eps, 1 - eps))
    result = mfaz_forward(C, betas, eps)
    N = C.shape[0]
    mask = np.triu_indices(N, k=1)
    std_z = z_standard[mask].std()
    std_mfaz = result.z_idio[mask].std()
    return {'stretch': result.stretch, 'betas': betas, 'std_z': std_z, 'std_mfaz': std_mfaz, 'C': C, 'result': result}
if __name__ == '__main__':
    import sys
    sys.path.insert(0, '..')
    import pandas as pd
    import numpy as np
    np.random.seed(42)
    T, N = (200, 10)
    market = np.random.randn(T) * 0.01
    returns_arr = np.column_stack([0.7 * market + np.random.randn(T) * 0.005 for _ in range(N)])
    tickers = [f'A{i}' for i in range(N)]
    dates = pd.date_range('2020-01-01', periods=T, freq='B')
    returns = pd.DataFrame(returns_arr, index=dates, columns=tickers)
    diag = mfaz_diagnostics(returns, window=60)
    C = diag['C']
    betas = diag['betas']
    compare_weight_formulas(C, betas)
