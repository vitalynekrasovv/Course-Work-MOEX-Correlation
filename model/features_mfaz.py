import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional
from model.mfaz import compute_betas, mfaz_forward, mfaz_baseline_delta, WEIGHT_FORMULAS
from model.ricci import ricci_flow_with_surgery, clusters_to_sector_matrix, print_cluster_tree
from model.features import build_node_features as _build_node_features, build_sector_matrix, IMOEX_SECTORS
F_NODE_MFAZ = 9
F_EDGE_MFAZ = 4

def build_node_features_mfaz(returns, volumes, macro, betas, t, lookback=30):
    nf_8 = _build_node_features(returns, volumes, macro, t, lookback)
    N = nf_8.shape[0]
    T = nf_8.shape[1]
    beta_norm = np.clip(betas / 2.0, -1.0, 1.0).astype(np.float32)
    beta_feat = beta_norm[:, np.newaxis, np.newaxis] * np.ones((N, T, 1), dtype=np.float32)
    return np.concatenate([nf_8, beta_feat], axis=-1)

def build_edge_features_mfaz(C, betas, sector_matrix=None, ricci_matrix=None, eps=1e-06):
    N = C.shape[0]
    mfaz = mfaz_forward(C, betas, eps)
    z_star = mfaz.z_idio.astype(np.float32)
    z_full = np.arctanh(np.clip(C, -1 + eps, 1 - eps)).astype(np.float32)
    np.fill_diagonal(z_full, 0.0)
    if sector_matrix is None:
        sector_matrix = np.zeros((N, N), dtype=np.float32)
    if ricci_matrix is None:
        ricci_matrix = np.zeros((N, N), dtype=np.float32)
    return np.stack([z_star, z_full, sector_matrix.astype(np.float32), ricci_matrix.astype(np.float32)], axis=-1)

@dataclass
class GraphSnapshotMFAZ:
    node_feat: np.ndarray
    edge_feat: np.ndarray
    z_star_baseline: np.ndarray
    C_market: np.ndarray
    cluster_ids: np.ndarray
    delta_z_star_true: np.ndarray
    C_true: np.ndarray
    date: object
    t: int
    stretch: float

def build_snapshot_mfaz(returns, volumes, macro, betas, sector_matrix, ricci_matrix, cluster_ids, t, lookback=30, baseline_window=30, horizon=7):
    from utils.math_utils import rolling_corr_matrix, future_corr_matrix
    if t < lookback or t + horizon > len(returns):
        return None
    C_baseline = rolling_corr_matrix(returns, t, window=baseline_window)
    C_future = future_corr_matrix(returns, t, horizon=horizon)
    if C_future is None:
        return None
    mfaz_bl = mfaz_forward(C_baseline, betas)
    z_star_bl = mfaz_bl.z_idio.astype(np.float32)
    C_market = mfaz_bl.C_market.astype(np.float32)
    delta_z_star = mfaz_baseline_delta(C_baseline, C_future, betas)
    if not np.isfinite(delta_z_star).all():
        return None
    node_feat = build_node_features_mfaz(returns, volumes, macro, betas, t, lookback)
    edge_feat = build_edge_features_mfaz(C_baseline, betas, sector_matrix, ricci_matrix)
    if cluster_ids is None:
        cluster_ids = np.zeros(C_baseline.shape[0], dtype=np.int64)
    return GraphSnapshotMFAZ(node_feat=node_feat, edge_feat=edge_feat, z_star_baseline=z_star_bl, C_market=C_market, cluster_ids=cluster_ids.astype(np.int64), delta_z_star_true=delta_z_star, C_true=C_future.astype(np.float32), date=returns.index[t], t=t, stretch=mfaz_bl.stretch)

def clusters_to_ids(result, tickers, level=2, max_clusters=20):
    ticker_to_idx = {ticker: i for i, ticker in enumerate(tickers)}
    ids = np.zeros(len(tickers), dtype=np.int64)
    clusters = result.flat.get(level, [])
    clusters = sorted(clusters, key=len, reverse=True)
    for cluster_id, cluster in enumerate(clusters[:max_clusters], start=1):
        if len(cluster) <= 1:
            continue
        for ticker in cluster:
            idx = ticker_to_idx.get(ticker)
            if idx is not None:
                ids[idx] = cluster_id
    return ids

def compute_ricci_features(returns, tickers, betas, t, window=60, weight_name='idio', theta=-0.5, n_iter=15, level=2, max_clusters=10, device='cpu', verbose=False):
    from utils.math_utils import rolling_corr_matrix
    C = rolling_corr_matrix(returns, t, window=window)
    result = ricci_flow_with_surgery(C, tickers, weight_name=weight_name, betas=betas, n_iter=n_iter, theta=theta, min_cluster=2, max_level=level + 1, device=device)
    if verbose:
        print_cluster_tree(result)
    matrix = clusters_to_sector_matrix(result, level=level)
    ids = clusters_to_ids(result, tickers, level=level, max_clusters=max_clusters)
    return (matrix, ids)

def compute_ricci_matrix(returns, tickers, betas, t, window=60, weight_name='idio', theta=-0.5, n_iter=15, level=2, device='cpu', verbose=False):
    matrix, _ = compute_ricci_features(returns, tickers, betas, t, window=window, weight_name=weight_name, theta=theta, n_iter=n_iter, level=level, device=device, verbose=verbose)
    return matrix

def build_ricci_cache(returns, tickers, betas, t_range, update_every=21, window=60, weight_name='idio', theta=-0.5, n_iter=15, beta_cache=None, include_cluster_ids=False, device='cpu'):
    cache = {}
    current = None
    current_ids = None
    total = len(t_range)
    for i, t in enumerate(t_range):
        if i % update_every == 0 or current is None:
            local_betas = beta_cache[t] if beta_cache is not None else betas
            if include_cluster_ids:
                current, current_ids = compute_ricci_features(returns, tickers, local_betas, t, window=window, weight_name=weight_name, theta=theta, n_iter=n_iter, device=device)
            else:
                current = compute_ricci_matrix(returns, tickers, local_betas, t, window=window, weight_name=weight_name, theta=theta, n_iter=n_iter, device=device)
        cache[t] = (current, current_ids) if include_cluster_ids else current
    return cache

def build_dataset_mfaz(returns, volumes=None, macro=None, sector_map=None, weight_name='idio', theta=-0.5, lookback=30, baseline_window=30, horizon=7, train_frac=0.7, val_frac=0.15, step=1, ricci_every=21, beta_window=60, n_iter=15, device='cpu', market_tickers=None):
    tickers = list(returns.columns)
    N = len(tickers)
    T_total = len(returns)
    if sector_map is None:
        sector_map = IMOEX_SECTORS
    sector_matrix = build_sector_matrix(tickers, sector_map)
    t_start = max(lookback, baseline_window, beta_window)
    t_end = T_total - horizon
    n_points = (t_end - t_start) // step
    n_train = int(n_points * train_frac)
    n_val = int(n_points * val_frac)
    t_train_end = t_start + n_train * step
    t_val_end = t_train_end + n_val * step
    all_t = list(range(t_start, t_end, step))
    valid_mkt = [t for t in market_tickers or [] if t in returns.columns]
    mkt_cols = valid_mkt if valid_mkt else None
    beta_cache = {}
    last_betas = None
    for i, t in enumerate(all_t):
        if i % ricci_every == 0 or last_betas is None:
            ret_slice = returns.iloc[:t]
            market_ret = ret_slice[mkt_cols].mean(axis=1) if mkt_cols else None
            last_betas = compute_betas(ret_slice, market_returns=market_ret, window=beta_window)
        beta_cache[t] = last_betas
    betas = beta_cache[all_t[-1]]
    ricci_cache = build_ricci_cache(returns, tickers, betas, t_range=all_t, update_every=ricci_every, window=baseline_window * 2, weight_name=weight_name, theta=theta, n_iter=n_iter, beta_cache=beta_cache, include_cluster_ids=True, device=device)
    splits = {'train': range(t_start, t_train_end, step), 'val': range(t_train_end, t_val_end, step), 'test': range(t_val_end, t_end, step)}
    dataset = {'train': [], 'val': [], 'test': []}
    total = sum((len(list(r)) for r in splits.values()))
    done = 0
    for split_name, t_range in splits.items():
        for t in t_range:
            ricci_item = ricci_cache.get(t)
            if isinstance(ricci_item, tuple):
                ricci_matrix, cluster_ids = ricci_item
            else:
                ricci_matrix, cluster_ids = (ricci_item, None)
            local_betas = beta_cache[t]
            snap = build_snapshot_mfaz(returns, volumes, macro, local_betas, sector_matrix, ricci_matrix, cluster_ids, t, lookback, baseline_window, horizon)
            if snap is not None:
                dataset[split_name].append(snap)
            done += 1
    return (dataset, betas)

def snapshot_to_tensors_mfaz(snap, device='cpu'):
    import torch

    def t(x):
        return torch.tensor(x, dtype=torch.float32, device=device)

    def ti(x):
        return torch.tensor(x, dtype=torch.long, device=device)
    return (t(snap.node_feat), t(snap.edge_feat), t(snap.z_star_baseline), t(snap.C_market), ti(snap.cluster_ids), t(snap.delta_z_star_true), t(snap.C_true))
