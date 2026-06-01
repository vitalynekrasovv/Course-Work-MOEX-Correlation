import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
from model.mfaz import get_weight_formula

def _lazy_random_walk(W, alpha=0.5):
    N = W.shape[0]
    row_sum = W.sum(axis=1, keepdims=True)
    row_sum = np.where(row_sum < 1e-12, 1.0, row_sum)
    P = (1.0 - alpha) * W / row_sum
    P[np.arange(N), np.arange(N)] = alpha
    return P

def _compute_orc_torch(W_np, alpha, device):
    import torch
    W = torch.as_tensor(W_np, dtype=torch.float32, device=device)
    N = W.shape[0]
    row_sum = W.sum(dim=1, keepdim=True).clamp(min=1e-12)
    P = (1.0 - alpha) * W / row_sum
    idx = torch.arange(N, device=device)
    P[idx, idx] = alpha
    diff = P.unsqueeze(1) - P.unsqueeze(0)
    d = (W.unsqueeze(1) + W.unsqueeze(0)) * 0.5
    eye = torch.eye(N, dtype=torch.bool, device=device)
    valid = ~(eye.unsqueeze(1) | eye.unsqueeze(0))
    w1 = (diff.abs() * d * valid).sum(dim=2)
    W_safe = W.clamp(min=1e-12)
    orc = torch.where(W > 1e-12, 1.0 - w1 / W_safe, torch.zeros_like(W))
    orc = (orc + orc.T) / 2.0
    orc.fill_diagonal_(0.0)
    return orc.cpu().numpy()

def compute_orc(W, alpha=0.5, device='cpu'):
    if device != 'cpu':
        try:
            return _compute_orc_torch(W, alpha, device)
        except Exception:
            pass
    N = W.shape[0]
    P = _lazy_random_walk(W, alpha)
    diff = P[:, np.newaxis, :] - P[np.newaxis, :, :]
    d = (W[:, np.newaxis, :] + W[np.newaxis, :, :]) / 2.0
    eye = np.eye(N, dtype=bool)
    excl_i = eye[:, np.newaxis, :]
    excl_j = eye[np.newaxis, :, :]
    valid = ~(excl_i | excl_j)
    w1 = (np.abs(diff) * d * valid).sum(axis=2)
    with np.errstate(divide='ignore', invalid='ignore'):
        ORC = np.where(W > 1e-12, 1.0 - w1 / W, 0.0)
    ORC = (ORC + ORC.T) / 2.0
    np.fill_diagonal(ORC, 0.0)
    return ORC

def ricci_flow_step(W, ORC, dt=0.1):
    sum_before = W.sum()
    W_new = W * (1.0 - ORC * dt)
    W_new = np.clip(W_new, 0.0, None)
    np.fill_diagonal(W_new, 0.0)
    sum_after = W_new.sum()
    if sum_after > 1e-12:
        W_new = W_new * (sum_before / sum_after)
    return W_new

def _find_connected_components(W, threshold=1e-08):
    N = W.shape[0]
    visited = np.zeros(N, dtype=bool)
    comps = []
    adj = W > threshold
    for start in range(N):
        if visited[start]:
            continue
        comp = []
        queue = [start]
        visited[start] = True
        while queue:
            node = queue.pop()
            comp.append(node)
            for neighbor in np.where(adj[node])[0]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    queue.append(neighbor)
        comps.append(sorted(comp))
    return comps

def neckpinch_surgery(W, ORC, theta=-0.5):
    W_cut = W.copy()
    cut_mask = ORC < theta
    W_cut[cut_mask] = 0.0
    W_cut = (W_cut + W_cut.T) / 2.0
    np.fill_diagonal(W_cut, 0.0)
    n_cut = cut_mask.sum() // 2
    components = _find_connected_components(W_cut)
    return (W_cut, components, n_cut)

@dataclass
class ClusterNode:
    level: int
    indices: list
    children: list = field(default_factory=list)
    W_final: Optional[np.ndarray] = None
    ORC_final: Optional[np.ndarray] = None
    min_orc: float = 0.0

@dataclass
class RicciFlowResult:
    root: ClusterNode
    flat: dict
    tickers: list
    weight_name: str
    theta: float

def _ricci_flow_on_subgraph(W_sub, global_idx, level, n_iter, dt, theta, alpha, min_cluster, max_level, device='cpu'):
    node = ClusterNode(level=level, indices=global_idx)
    n = len(global_idx)
    if n < min_cluster or level >= max_level:
        return node
    W = W_sub.copy()
    for _ in range(n_iter):
        ORC = compute_orc(W, alpha, device=device)
        W = ricci_flow_step(W, ORC, dt)
    ORC_final = compute_orc(W, alpha, device=device)
    node.W_final = W
    node.ORC_final = ORC_final
    mask = np.triu_indices(n, k=1)
    orc_vals = ORC_final[mask]
    node.min_orc = float(orc_vals.min()) if len(orc_vals) > 0 else 0.0
    W_cut, components, n_cut = neckpinch_surgery(W, ORC_final, theta)
    if len(components) <= 1:
        return node
    for comp_local in components:
        if len(comp_local) < min_cluster:
            comp_global = [global_idx[i] for i in comp_local]
            child = ClusterNode(level=level + 1, indices=comp_global)
            node.children.append(child)
            continue
        comp_arr = np.array(comp_local)
        W_sub_next = W_cut[np.ix_(comp_arr, comp_arr)]
        comp_global = [global_idx[i] for i in comp_local]
        child = _ricci_flow_on_subgraph(W_sub_next, comp_global, level + 1, n_iter, dt, theta, alpha, min_cluster, max_level, device=device)
        node.children.append(child)
    return node

def ricci_flow_with_surgery(C, tickers, weight_name='idio', betas=None, n_iter=20, dt=0.05, theta=-0.5, alpha=0.5, min_cluster=3, max_level=5, device='cpu'):
    N = C.shape[0]
    weight_fn = get_weight_formula(weight_name)
    W0 = weight_fn(C, betas=betas)
    root = _ricci_flow_on_subgraph(W0, list(range(N)), level=1, n_iter=n_iter, dt=dt, theta=theta, alpha=alpha, min_cluster=min_cluster, max_level=max_level, device=device)
    flat = {}
    _collect_flat(root, flat, tickers)
    return RicciFlowResult(root=root, flat=flat, tickers=tickers, weight_name=weight_name, theta=theta)

def _collect_flat(node, flat, tickers):
    lvl = node.level
    if lvl not in flat:
        flat[lvl] = []
    flat[lvl].append([tickers[i] for i in node.indices])
    for child in node.children:
        _collect_flat(child, flat, tickers)

def _score_clusters(result, C, sector_map, tickers, target_l2):
    clusters_l2 = result.flat.get(2, [])
    l2_count = len(clusters_l2)
    hit = 1 if target_l2[0] <= l2_count <= target_l2[1] else 0
    N = len(tickers)
    ticker_to_i = {t: i for i, t in enumerate(tickers)}
    mask = np.triu_indices(N, k=1)
    same_cluster = np.zeros((N, N), dtype=bool)
    for cl in clusters_l2:
        idxs = [ticker_to_i[t] for t in cl if t in ticker_to_i]
        for a in idxs:
            for b in idxs:
                same_cluster[a, b] = True
    same_flat = same_cluster[mask]
    C_flat = C[mask]
    intra = C_flat[same_flat].mean() if same_flat.any() else 0.0
    inter = C_flat[~same_flat].mean() if (~same_flat).any() else 1.0
    separation = float(intra / inter) if inter > 1e-08 else 1.0
    sector_align = 0.5
    if sector_map:
        sectors = [sector_map.get(t, 'unknown') for t in tickers]
        same_sector = np.array([sectors[i] == sectors[j] and sectors[i] != 'unknown' for i, j in zip(*mask)])
        if same_sector.any():
            correct = (same_flat == same_sector).sum()
            sector_align = float(correct / len(same_sector))
    return {'l2_count': l2_count, 'hit': hit, 'separation': separation, 'sector_align': sector_align}

def grid_search_ricci(returns, tickers, betas_cache, t_range, sector_map=None, weight_names=None, thetas=None, n_iter=20, window=60, target_l2=(3, 7), n_sample=10, verbose=True):
    from utils.math_utils import rolling_corr_matrix
    if weight_names is None:
        weight_names = ['original', 'relative', 'idio', 'power2', 'tanh3', 'tanh5']
    if thetas is None:
        thetas = [-0.1, -0.2, -0.3, -0.5, -0.7, -0.9]
    t_list = list(t_range)
    if len(t_list) > n_sample:
        idx = np.linspace(0, len(t_list) - 1, n_sample, dtype=int)
        t_list = [t_list[i] for i in idx]
    total = len(weight_names) * len(thetas)
    done = 0
    rows = []
    for wname in weight_names:
        for theta in thetas:
            done += 1
            scores = []
            for t in t_list:
                try:
                    C = rolling_corr_matrix(returns, t, window=window)
                    local_betas = betas_cache.get(t)
                    result = ricci_flow_with_surgery(C, tickers, weight_name=wname, betas=local_betas, n_iter=n_iter, theta=theta, min_cluster=2, max_level=4)
                    s = _score_clusters(result, C, sector_map, tickers, target_l2)
                    scores.append(s)
                except Exception:
                    pass
            if not scores:
                rows.append({'weight': wname, 'theta': theta, 'score': -999})
                continue
            l2_vals = [s['l2_count'] for s in scores]
            hit_rate = float(np.mean([s['hit'] for s in scores]))
            separation = float(np.mean([s['separation'] for s in scores]))
            sector_align = float(np.mean([s['sector_align'] for s in scores]))
            l2_mean = float(np.mean(l2_vals))
            l2_std = float(np.std(l2_vals))
            score = 0.4 * hit_rate + 0.3 * min(separation - 1.0, 1.0) + 0.2 * sector_align - 0.1 * l2_std / max(l2_mean, 1.0)
            rows.append({'weight': wname, 'theta': theta, 'l2_mean': round(l2_mean, 1), 'l2_std': round(l2_std, 2), 'hit_rate': round(hit_rate, 2), 'separation': round(separation, 3), 'sector_align': round(sector_align, 3), 'score': round(score, 4)})
    df = pd.DataFrame(rows).sort_values('score', ascending=False).reset_index(drop=True)
    if verbose:
        print('\nТоп-5 конфигураций:')
        cols = ['weight', 'theta', 'l2_mean', 'hit_rate', 'separation', 'sector_align', 'score']
        print(df[cols].head(5).to_string(index=False))
    return df

def plot_ricci_clusters(result, C, level=2, corr_threshold=0.3, save_path=None, title=None):
    try:
        import networkx as nx
    except ImportError:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    tickers = result.tickers
    N = len(tickers)
    clusters = result.flat.get(level, [])
    used_level = level
    if not clusters or all((len(c) <= 1 for c in clusters)):
        for lvl in sorted(result.flat.keys()):
            cands = [c for c in result.flat[lvl] if len(c) > 1]
            if len(cands) >= 2:
                clusters = result.flat[lvl]
                used_level = lvl
                break
        else:
            clusters = result.flat.get(1, [[t] for t in tickers])
            used_level = 1
    multi_clusters = sorted([c for c in clusters if len(c) > 1], key=len, reverse=True)
    n_multi = len(multi_clusters)
    cluster_id = {t: 0 for t in tickers}
    for cid, cluster in enumerate(multi_clusters, 1):
        for t in cluster:
            cluster_id[t] = cid
    OUTLIER_COLOR = (0.4, 0.4, 0.4, 0.85)
    cmap_multi = plt.cm.get_cmap('tab20', max(n_multi, 1))

    def color_of(cid):
        if cid == 0:
            return OUTLIER_COLOR
        return cmap_multi((cid - 1) % cmap_multi.N)
    node_colors = [color_of(cluster_id[t]) for t in tickers]
    G = nx.Graph()
    G.add_nodes_from(tickers)
    for i in range(N):
        for j in range(i + 1, N):
            if C[i, j] >= corr_threshold:
                G.add_edge(tickers[i], tickers[j], weight=float(C[i, j]))
    weights = [G[u][v]['weight'] for u, v in G.edges()]
    pos = nx.spring_layout(G, weight='weight', seed=42, k=2.5 / np.sqrt(N))
    fig, ax = plt.subplots(figsize=(16, 12))
    fig.patch.set_facecolor('#0D0D0D')
    ax.set_facecolor('#0D0D0D')
    if weights:
        w_arr = np.array(weights)
        alphas = 0.1 + 0.5 * (w_arr - w_arr.min()) / (w_arr.max() - w_arr.min() + 1e-08)
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=float(alphas.mean()), edge_color='#444444', width=0.6)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=350, alpha=0.95)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=7, font_color='white', font_weight='bold')
    legend_items = []
    MAX_LEGEND = 15
    for cid, cluster in enumerate(multi_clusters[:MAX_LEGEND], 1):
        label = f'Кластер {cid} ({len(cluster)} акций): {', '.join(cluster[:4])}'
        if len(cluster) > 4:
            label += f' +{len(cluster) - 4}'
        legend_items.append(mpatches.Patch(color=color_of(cid), label=label))
    if n_multi > MAX_LEGEND:
        legend_items.append(mpatches.Patch(color=cmap_multi(0), label=f'... ещё {n_multi - MAX_LEGEND} кластеров'))
    n_outliers = sum((1 for v in cluster_id.values() if v == 0))
    if n_outliers > 0:
        legend_items.append(mpatches.Patch(color=OUTLIER_COLOR, label=f'Аутлайеры ({n_outliers} акций)'))
    ax.legend(handles=legend_items, loc='upper left', facecolor='#1A1A1A', edgecolor='#444444', labelcolor='white', fontsize=8)
    ttl = title or f'Кластеры Риччи (Level {used_level}) | {result.weight_name}, theta={result.theta}'
    ax.set_title(ttl, color='white', fontsize=13, pad=15)
    ax.axis('off')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)

def print_cluster_tree(result):
    print(f'\nПоток Риччи: {result.weight_name}, theta={result.theta}')
    for level in sorted(result.flat.keys()):
        clusters = result.flat[level]
        print(f'\nLevel {level}: {len(clusters)} кластеров')
        for i, cluster in enumerate(clusters, 1):
            print(f'  [{i}] {', '.join(cluster)}')

def clusters_to_sector_matrix(result, level=2):
    N = len(result.tickers)
    ticker_to_idx = {t: i for i, t in enumerate(result.tickers)}
    M = np.zeros((N, N), dtype=np.float32)
    clusters = result.flat.get(level, [])
    for cluster in clusters:
        idxs = [ticker_to_idx[t] for t in cluster if t in ticker_to_idx]
        for i in idxs:
            for j in idxs:
                M[i, j] = 1.0
    return M
if __name__ == '__main__':
    import sys
    sys.path.insert(0, '..')
    import numpy as np
    np.random.seed(42)
    N = 12
    tickers = [f'S{i // 4 + 1}_A{i % 4 + 1}' for i in range(N)]
    factor = np.random.randn(300) * 0.01
    sector_fcts = [np.random.randn(300) * 0.008 for _ in range(3)]
    returns_arr = np.column_stack([0.6 * factor + 0.4 * sector_fcts[i // 4] + np.random.randn(300) * 0.003 for i in range(N)])
    import pandas as pd
    dates = pd.date_range('2020-01-01', periods=300, freq='B')
    returns = pd.DataFrame(returns_arr, index=dates, columns=tickers)
    from model.mfaz import compute_betas
    from utils.math_utils import rolling_corr_matrix
    t_all = list(range(100, 250))
    beta_cache = {}
    last_b = None
    for i, t in enumerate(t_all):
        if i % 21 == 0 or last_b is None:
            last_b = compute_betas(returns.iloc[:t], window=60)
        beta_cache[t] = last_b
    C = rolling_corr_matrix(returns, 200, 60)
    from model.features import IMOEX_SECTORS
    grid = grid_search_ricci(returns=returns, tickers=tickers, betas_cache=beta_cache, t_range=list(range(150, 230)), sector_map=None, n_iter=10, n_sample=8)
    best_w, best_t = (grid.iloc[0]['weight'], grid.iloc[0]['theta'])
    result = ricci_flow_with_surgery(C, tickers, weight_name=best_w, betas=beta_cache[200], n_iter=15, theta=best_t, min_cluster=2, max_level=4)
    print_cluster_tree(result)
