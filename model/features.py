import numpy as np
import pandas as pd
from typing import Optional


F_NODE = 8
F_EDGE = 2
IMOEX_SECTORS = {'SBER': 'banks', 'SBERP': 'banks', 'VTBR': 'banks', 'TCSG': 'banks', 'CBOM': 'banks', 'BSPB': 'banks', 'MOEX': 'finance', 'RENI': 'finance', 'SPBE': 'finance', 'SFIN': 'finance', 'GAZP': 'oil_gas', 'LKOH': 'oil_gas', 'ROSN': 'oil_gas', 'NVTK': 'oil_gas', 'TATN': 'oil_gas', 'TATNP': 'oil_gas', 'SNGS': 'oil_gas', 'SNGSP': 'oil_gas', 'BANE': 'oil_gas', 'BANEP': 'oil_gas', 'TRNFP': 'oil_gas', 'GMKN': 'metals', 'NLMK': 'metals', 'CHMF': 'metals', 'MAGN': 'metals', 'ALRS': 'metals', 'PLZL': 'metals', 'POLY': 'metals', 'RUAL': 'metals', 'MTLR': 'metals', 'MTLRP': 'metals', 'VSMO': 'metals', 'TRMK': 'metals', 'RASP': 'metals', 'ENPG': 'metals', 'YNDX': 'tech', 'OZON': 'tech', 'HHRU': 'tech', 'VKCO': 'tech', 'POSI': 'tech', 'ASTR': 'tech', 'CIAN': 'tech', 'WUSH': 'tech', 'DIAS': 'tech', 'SOFL': 'tech', 'MGNT': 'retail', 'FIVE': 'retail', 'LENT': 'retail', 'FIXP': 'retail', 'BELU': 'retail', 'OKEY': 'retail', 'MTSS': 'telecom', 'RTKM': 'telecom', 'RTKMP': 'telecom', 'MGTSP': 'telecom', 'HYDR': 'energy', 'IRAO': 'energy', 'FEES': 'energy', 'MSNG': 'energy', 'OGKB': 'energy', 'TGKA': 'energy', 'UPRO': 'energy', 'LSNGP': 'energy', 'MRKP': 'energy', 'MRKV': 'energy', 'MRKU': 'energy', 'MRKC': 'energy', 'MSRS': 'energy', 'TGKB': 'energy', 'TGKBP': 'energy', 'IRGZ': 'energy', 'AFLT': 'transport', 'FESH': 'transport', 'GLTR': 'transport', 'NMTP': 'transport', 'FLOT': 'transport', 'PHOR': 'chemicals', 'NKNH': 'chemicals', 'NKNCP': 'chemicals', 'KAZT': 'chemicals', 'KAZTP': 'chemicals', 'PIKK': 'realestate', 'SMLT': 'realestate', 'LSRG': 'realestate', 'ETLN': 'realestate', 'GEMC': 'healthcare', 'MDMG': 'healthcare', 'AGRO': 'agriculture', 'AFKS': 'conglomerate', 'SGZH': 'forestry'}


def _rsi(returns_col, period=14):
    delta = np.diff(returns_col, prepend=returns_col[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    rsi = np.full(len(returns_col), 0.5)
    if period < len(returns_col):
        avg_gain = gain[:period].mean()
        avg_loss = loss[:period].mean()
        for i in range(period, len(returns_col)):
            avg_gain = (avg_gain * (period - 1) + gain[i]) / period
            avg_loss = (avg_loss * (period - 1) + loss[i]) / period
            if avg_loss < 1e-10:
                rsi[i] = 1.0
            else:
                rs = avg_gain / avg_loss
                rsi[i] = rs / (1.0 + rs)
    return rsi

def _z_score_norm(arr, window=21):
    result = np.zeros_like(arr, dtype=float)
    for i in range(len(arr)):
        start = max(0, i - window)
        chunk = arr[start:i + 1]
        mu = chunk.mean()
        sigma = chunk.std()
        if sigma < 1e-10:
            result[i] = 0.0
        else:
            result[i] = np.clip((arr[i] - mu) / sigma, -3.0, 3.0)
    return result

def build_node_features(returns, volumes, macro, t, lookback=30):
    start = max(0, t - lookback)
    N = returns.shape[1]
    pad_len = lookback - (t - start)
    ret_window = returns.iloc[start:t].values
    if volumes is not None:
        vol_window = volumes.iloc[start:t].values
    else:
        vol_window = np.zeros_like(ret_window)
    if macro is not None and 'key_rate' in macro.columns:
        kr_window = macro['key_rate'].iloc[start:t].values
    else:
        kr_window = np.zeros(t - start)
    result = np.zeros((N, lookback, F_NODE), dtype=np.float32)
    for n in range(N):
        r = ret_window[:, n]
        v = vol_window[:, n]
        kr = kr_window
        T_w = len(r)
        feat0 = r
        feat1 = np.array([r[max(0, i - 5):i + 1].std() for i in range(T_w)], dtype=float)
        feat2 = np.array([r[max(0, i - 21):i + 1].std() for i in range(T_w)], dtype=float)
        feat3 = _rsi(r, period=14) if T_w >= 14 else np.full(T_w, 0.5)
        feat4 = _z_score_norm(v, window=21)
        feat5 = np.zeros(T_w)
        for i in range(T_w):
            feat5[i] = r[i] - r[max(0, i - 5)]
        feat6 = np.zeros(T_w)
        for i in range(T_w):
            feat6[i] = r[i] - r[max(0, i - 21)]
        feat7 = kr / 100.0
        feats = np.stack([feat0, feat1, feat2, feat3, feat4, feat5, feat6, feat7], axis=1)
        result[n, pad_len:, :] = feats.astype(np.float32)
    return result

def build_edge_features(C_baseline, sector_matrix=None):
    from utils.math_utils import fisher_z
    N = C_baseline.shape[0]
    Z = fisher_z(C_baseline).astype(np.float32)
    if sector_matrix is not None:
        S = sector_matrix.astype(np.float32)
    else:
        S = np.zeros((N, N), dtype=np.float32)
    return np.stack([Z, S], axis=-1)

def build_sector_matrix(tickers, sector_map):
    N = len(tickers)
    sectors = [sector_map.get(t, 'unknown') for t in tickers]
    M = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            if sectors[i] == sectors[j] and sectors[i] != 'unknown':
                M[i, j] = 1.0
    return M


class GraphSnapshot:
    __slots__ = ['node_feat', 'edge_feat', 'C_baseline', 'Z_baseline', 'delta_Z_true', 'date', 't']

    def __init__(self, node_feat, edge_feat, C_baseline, Z_baseline, delta_Z_true, date, t):
        self.node_feat = node_feat
        self.edge_feat = edge_feat
        self.C_baseline = C_baseline
        self.Z_baseline = Z_baseline
        self.delta_Z_true = delta_Z_true
        self.date = date
        self.t = t

def build_snapshot(returns, volumes, macro, sector_matrix, t, lookback=30, baseline_window=30, horizon=7):
    from utils.math_utils import rolling_corr_matrix, future_corr_matrix, fisher_z
    if t < lookback or t + horizon > len(returns):
        return None
    C_baseline = rolling_corr_matrix(returns, t, window=baseline_window)
    Z_baseline = fisher_z(C_baseline)
    C_future = future_corr_matrix(returns, t, horizon=horizon)
    if C_future is None:
        return None
    Z_future = fisher_z(C_future)
    delta_Z_true = (Z_future - Z_baseline).astype(np.float32)
    node_feat = build_node_features(returns, volumes, macro, t, lookback)
    edge_feat = build_edge_features(C_baseline, sector_matrix)
    return GraphSnapshot(node_feat=node_feat, edge_feat=edge_feat, C_baseline=C_baseline.astype(np.float32), Z_baseline=Z_baseline.astype(np.float32), delta_Z_true=delta_Z_true, date=returns.index[t], t=t)

def build_dataset(returns, volumes=None, macro=None, sector_map=None, lookback=30, baseline_window=30, horizon=7, train_frac=0.7, val_frac=0.15, step=1):
    tickers = list(returns.columns)
    sector_matrix = build_sector_matrix(tickers, sector_map) if sector_map else None
    T_total = len(returns)
    t_start = lookback
    t_end = T_total - horizon
    n_points = (t_end - t_start) // step
    n_train = int(n_points * train_frac)
    n_val = int(n_points * val_frac)
    t_train_end = t_start + n_train * step
    t_val_end = t_train_end + n_val * step
    splits = {'train': range(t_start, t_train_end, step), 'val': range(t_train_end, t_val_end, step), 'test': range(t_val_end, t_end, step)}
    dataset = {'train': [], 'val': [], 'test': []}
    total = sum((len(r) for r in splits.values()))
    done = 0
    for split_name, t_range in splits.items():
        for t in t_range:
            snap = build_snapshot(returns, volumes, macro, sector_matrix, t, lookback, baseline_window, horizon)
            if snap is not None:
                dataset[split_name].append(snap)
            done += 1
    return dataset
