import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import minimize
from dataclasses import dataclass, field
from typing import Callable
from pathlib import Path
from utils.math_utils import log_returns
from baselines.baselines import RollingBaseline, EWMABaseline


def _project_box_simplex(w, max_weight, min_weight=0.0, n_iter=50):
    import torch
    N = w.shape[-1]
    if N * max_weight < 1.0 - 1e-08 or N * min_weight > 1.0 + 1e-08:
        raise ValueError(f'Infeasible weight bounds for N={N}: sum cannot be 1 with [{min_weight}, {max_weight}]')
    lo = (w - max_weight).min(dim=-1, keepdim=True).values
    hi = (w - min_weight).max(dim=-1, keepdim=True).values
    for _ in range(n_iter):
        tau = (lo + hi) / 2.0
        projected = torch.clamp(w - tau, min_weight, max_weight)
        too_large = projected.sum(dim=-1, keepdim=True) > 1.0
        lo = torch.where(too_large, tau, lo)
        hi = torch.where(too_large, hi, tau)
    tau = (lo + hi) / 2.0
    return torch.clamp(w - tau, min_weight, max_weight)


def min_variance_weights_gpu_batch(
    covs,
    max_weight=0.2,
    device='cuda',
    n_refine=80,
    allow_short=False,
):
    import torch
    K, N, _ = covs.shape
    Sigma = torch.tensor(covs, dtype=torch.float32, device=device)
    ones = torch.ones(K, N, 1, device=device)
    try:
        w = torch.linalg.solve(Sigma, ones).squeeze(-1)
    except Exception:
        w = torch.ones(K, N, device=device) / N
    min_w = -max_weight if allow_short else 0.0
    w = _project_box_simplex(w, max_weight, min_w)
    lr = 0.005
    for _ in range(n_refine):
        grad = 2.0 * torch.bmm(Sigma, w.unsqueeze(-1)).squeeze(-1)
        w = _project_box_simplex(w - lr * grad, max_weight, min_w)
    return w.cpu().numpy()


def corr_to_cov_gpu_batch(corrs, vols, device='cuda'):
    import torch
    C = torch.tensor(corrs, dtype=torch.float32, device=device)
    v = torch.tensor(vols, dtype=torch.float32, device=device).clamp(min=1e-08)
    outer = torch.outer(v, v).unsqueeze(0)
    Cov = C * outer
    Cov = (Cov + Cov.transpose(1, 2)) / 2.0
    eigvals, eigvecs = torch.linalg.eigh(Cov)
    eigvals = eigvals.clamp(min=1e-06)
    Cov_psd = torch.bmm(eigvecs * eigvals.unsqueeze(-2), eigvecs.transpose(1, 2))
    Cov_psd = (Cov_psd + Cov_psd.transpose(1, 2)) / 2.0
    return Cov_psd.cpu().numpy()


def corr_to_cov(corr, vols):
    vols = np.where(vols < 1e-08, 1e-08, vols)
    outer = np.outer(vols, vols)
    cov = corr * outer
    cov = (cov + cov.T) / 2
    eig_vals, eig_vecs = np.linalg.eigh(cov)
    eig_vals = np.clip(eig_vals, 1e-06, None)
    cov = eig_vecs @ np.diag(eig_vals) @ eig_vecs.T
    cov = (cov + cov.T) / 2.0
    return cov


def min_variance_weights(cov, allow_short=False, max_weight=0.2):
    N = cov.shape[0]
    w0 = np.ones(N) / N

    def portfolio_var(w):
        return float(w @ cov @ w)

    def grad(w):
        return 2 * cov @ w
    constraints = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}]
    lb = -max_weight if allow_short else 0.0
    bounds = [(lb, max_weight)] * N
    result = minimize(
        portfolio_var,
        w0,
        jac=grad,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'ftol': 1e-10, 'maxiter': 500},
    )
    if result.success:
        w = result.x
        w = np.clip(w, lb, max_weight)
        w /= w.sum()
        return w
    else:
        return w0



@dataclass
class Strategy:
    name: str
    predict_fn: Callable
    color: str = 'gray'
    linestyle: str = '-'


def make_strategies(returns, model_predictions=None, allow_model_fallback=False):
    strategies = [
        Strategy('Equal-Weight (1/N)', lambda r, t: np.eye(r.shape[1]), '#888888', '--'),
        Strategy('Rolling-20d', RollingBaseline(window=20).predict, '#C0392B', '-'),
        Strategy('Rolling-30d', RollingBaseline(window=30).predict, '#E74C3C', '-'),
        Strategy('EWMA-30d', EWMABaseline(span=30).predict, '#E67E22', '-'),
        Strategy('Rolling-60d', RollingBaseline(window=60).predict, '#F39C12', ':'),
    ]

    if model_predictions is not None:
        fallback = RollingBaseline(30)
        predictions_by_t = {int(k): v for k, v in model_predictions.items()}

        def model_pred_fn(r, t, preds=predictions_by_t):
            t = int(t)
            if t in preds:
                return preds[t]
            if allow_model_fallback:
                return fallback.predict(r, t)
            return None

        strategies.append(Strategy('THGNN-MFAZ', model_pred_fn, '#2ECC71', '-'))

    return strategies


@dataclass
class BacktestResult:
    name: str
    values: np.ndarray
    dates: list
    weights_log: list = field(default_factory=list)
    returns_log: list = field(default_factory=list)
    costs_log: list = field(default_factory=list)


def _non_overlapping_indices(indices, min_gap):
    selected = []
    last_t = None
    for t in sorted({int(i) for i in indices}):
        if last_t is None or t - last_t >= min_gap:
            selected.append(t)
            last_t = t
    return selected



def run_backtest(
    returns,
    strategies,
    horizon=7,
    rebalance_every=7,
    test_start=252,
    test_indices=None,
    vol_window=30,
    transaction_cost=0.001,
    allow_short=False,
    max_weight=0.2,
    target_vol=None,
    max_leverage=1.5,
    device='cpu',
):
    N = returns.shape[1]
    dates = returns.index

    if test_indices is None:
        test_range = list(range(test_start, len(returns) - horizon, rebalance_every))
    else:
        raw_test_range = sorted({
            int(t)
            for t in test_indices
            if test_start <= int(t) < len(returns) - horizon
        })
        test_range = _non_overlapping_indices(raw_test_range, rebalance_every)
        skipped = len(raw_test_range) - len(test_range)

    if not test_range:
        raise ValueError(
            'Backtest has no valid rebalance dates. '
            'Check test_start, horizon, and model prediction timestamps.'
        )

    first_test_t = test_range[0]
    bt = {
        s.name: BacktestResult(s.name, np.array([1.0]), [dates[first_test_t]])
        for s in strategies
    }
    prev_weights = {s.name: np.ones(N) / N for s in strategies}

    total = len(test_range)
    use_gpu = device != 'cpu'
    opt_strats = [s for s in strategies if 'Equal-Weight' not in s.name]

    pred_cache = {s.name: {} for s in opt_strats}
    for s in opt_strats:
        for t in test_range:
            c = s.predict_fn(returns, t)
            if c is not None:
                pred_cache[s.name][t] = c

    for idx, t in enumerate(test_range):
        future = returns.iloc[t:t + horizon]
        if len(future) < horizon:
            break

        hist_vols = returns.iloc[max(0, t - vol_window):t].std().values
        hist_vols = np.where(hist_vols < 1e-08, 1e-08, hist_vols)

        batch_names = []
        batch_corrs = []

        for s in opt_strats:
            c = pred_cache[s.name].get(t)
            if c is not None:
                batch_names.append(s.name)
                batch_corrs.append(c)

        if batch_corrs:
            corrs_arr = np.stack(batch_corrs)

            if use_gpu and (not allow_short):
                covs_arr = corr_to_cov_gpu_batch(corrs_arr, hist_vols, device)
                weights_arr = min_variance_weights_gpu_batch(covs_arr, max_weight, device, allow_short=False)
            elif use_gpu and allow_short:
                covs_arr = corr_to_cov_gpu_batch(corrs_arr, hist_vols, device)
                weights_arr = min_variance_weights_gpu_batch(covs_arr, max_weight, device, allow_short=True)
            else:
                covs_arr = np.stack([corr_to_cov(c, hist_vols) for c in batch_corrs])
                weights_arr = np.stack([
                    min_variance_weights(cov, allow_short, max_weight)
                    for cov in covs_arr
                ])

            w_by_name = dict(zip(batch_names, weights_arr))
        else:
            w_by_name = {}

        simple_returns = np.exp(future.values) - 1

        for strategy in strategies:
            r = bt[strategy.name]

            if 'Equal-Weight' in strategy.name:
                w_new = np.ones(N) / N
            elif strategy.name in w_by_name:
                w_new = w_by_name[strategy.name]
            else:
                w_new = prev_weights[strategy.name].copy()

            if target_vol is not None and target_vol > 0:
                hist_R = returns.iloc[max(0, t - vol_window):t].values
                if len(hist_R) > 5:
                    port_daily = hist_R @ w_new
                    daily_vol = float(np.std(port_daily))
                    annual_vol = daily_vol * np.sqrt(252)
                    if annual_vol > 1e-06:
                        leverage = target_vol / annual_vol
                        leverage = float(np.clip(leverage, 0.0, max_leverage))
                        w_new = w_new * leverage

            w_prev = prev_weights[strategy.name]
            turnover = float(np.sum(np.abs(w_new - w_prev)))
            cost = turnover * transaction_cost

            portfolio_daily = simple_returns @ w_new
            period_return = float(np.prod(1 + portfolio_daily) - 1)
            net_return = period_return - cost

            prev_value = r.values[-1]
            new_value = max(prev_value * (1 + net_return), 1e-06)

            r.values = np.append(r.values, new_value)
            r.dates.append(dates[min(t + horizon, len(dates) - 1)])
            r.weights_log.append(w_new.copy())
            r.returns_log.append(net_return)
            r.costs_log.append(cost)

            prev_weights[strategy.name] = w_new

    return bt





def compute_metrics(bt_results, risk_free_annual=0.16, rebalance_per_year=36):
    rows = []
    rf_per_period = (1 + risk_free_annual) ** (1 / rebalance_per_year) - 1

    for name, r in bt_results.items():
        vals = r.values
        rets = np.array(r.returns_log)

        if len(rets) == 0:
            continue

        total_return = vals[-1] / vals[0] - 1
        n_periods = len(rets)
        annual_return = (1 + total_return) ** (rebalance_per_year / n_periods) - 1
        annual_vol = rets.std() * np.sqrt(rebalance_per_year)

        excess_ret = rets - rf_per_period
        sharpe = (
            float(excess_ret.mean() / excess_ret.std() * np.sqrt(rebalance_per_year))
            if excess_ret.std() > 0 else 0.0
        )

        cumvals = vals
        rolling_max = np.maximum.accumulate(cumvals)
        drawdowns = (cumvals - rolling_max) / rolling_max
        max_dd = float(drawdowns.min())

        calmar = float(annual_return / abs(max_dd)) if max_dd != 0 else 0.0
        win_rate = float((rets > 0).mean())
        avg_cost = float(np.mean(r.costs_log)) if r.costs_log else 0.0

        rows.append({
            'Стратегия': name,
            'Итог. доходность': f'{total_return:.1%}',
            'Годовая доходность': f'{annual_return:.1%}',
            'Годовая волатильность': f'{annual_vol:.1%}',
            'Sharpe Ratio': f'{sharpe:.2f}',
            'Max Drawdown': f'{max_dd:.1%}',
            'Calmar Ratio': f'{calmar:.2f}',
            'Win Rate': f'{win_rate:.1%}',
            'Ср. транз. изд.': f'{avg_cost:.4%}',
            '_sharpe_raw': sharpe,
        })

    df = (
        pd.DataFrame(rows)
        .sort_values('_sharpe_raw', ascending=False)
        .drop(columns=['_sharpe_raw'])
        .reset_index(drop=True)
    )

    return df





def plot_portfolio_values(bt_results, strategies, save_path=None):
    color_map = {s.name: s.color for s in strategies}
    ls_map = {s.name: s.linestyle for s in strategies}
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor('#0D0D0D')
    ax.set_facecolor('#0D0D0D')
    for name, r in bt_results.items():
        dates = [pd.Timestamp(d) for d in r.dates]
        ax.plot(
            dates,
            r.values,
            label=name,
            color=color_map.get(name, '#FFFFFF'),
            linestyle=ls_map.get(name, '-'),
            linewidth=2.0,
            alpha=0.9,
        )

    ax.set_title('Бэктрейдинг: стоимость портфеля (начало = 1.0)', color='white', fontsize=14, pad=15)
    ax.set_xlabel('Дата', color='#AAAAAA')
    ax.set_ylabel('Стоимость портфеля', color='#AAAAAA')
    ax.tick_params(colors='#AAAAAA')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=30, ha='right')

    for spine in ax.spines.values():
        spine.set_edgecolor('#333333')

    ax.grid(color='#222222', linewidth=0.5)
    ax.legend(facecolor='#1A1A1A', edgecolor='#333333', labelcolor='white', fontsize=10)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())

    plt.show()


def plot_drawdowns(bt_results, strategies, save_path=None):
    color_map = {s.name: s.color for s in strategies}
    fig, ax = plt.subplots(figsize=(14, 4))
    fig.patch.set_facecolor('#0D0D0D')
    ax.set_facecolor('#0D0D0D')
    for name, r in bt_results.items():
        vals = r.values
        rolling_max = np.maximum.accumulate(vals)
        drawdowns = (vals - rolling_max) / rolling_max
        dates = [pd.Timestamp(d) for d in r.dates]
        ax.fill_between(dates, drawdowns, 0, alpha=0.3, color=color_map.get(name, 'gray'))
        ax.plot(dates, drawdowns, color=color_map.get(name, 'gray'), linewidth=1.5, label=name)

    ax.set_title('Просадки портфелей', color='white', fontsize=13, pad=12)
    ax.set_xlabel('Дата', color='#AAAAAA')
    ax.set_ylabel('Drawdown', color='#AAAAAA')
    ax.tick_params(colors='#AAAAAA')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=30, ha='right')

    for spine in ax.spines.values():
        spine.set_edgecolor('#333333')

    ax.grid(color='#222222', linewidth=0.5)
    ax.legend(facecolor='#1A1A1A', edgecolor='#333333', labelcolor='white', fontsize=9)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())

    plt.show()


def plot_weights_heatmap(bt_result, tickers, n_dates=50, save_path=None):
    if not bt_result.weights_log:
        return

    weights = np.array(bt_result.weights_log)
    step = max(1, len(weights) // n_dates)
    weights = weights[::step]
    dates = bt_result.dates[::step]
    date_labels = [pd.Timestamp(d).strftime('%Y-%m') for d in dates]

    fig, ax = plt.subplots(figsize=(16, max(4, len(tickers) * 0.35)))
    fig.patch.set_facecolor('#0D0D0D')
    ax.set_facecolor('#0D0D0D')

    if weights.min() < 0:
        lim = max(abs(float(weights.min())), abs(float(weights.max())), 0.01)
        im = ax.imshow(weights.T, aspect='auto', cmap='coolwarm', vmin=-lim, vmax=lim)
    else:
        im = ax.imshow(weights.T, aspect='auto', cmap='YlOrRd', vmin=0, vmax=0.3)

    plt.colorbar(im, ax=ax, label='Вес')
    ax.set_yticks(range(len(tickers)))
    ax.set_yticklabels(tickers, fontsize=8, color='white')
    ax.set_xticks(range(0, len(date_labels), max(1, len(date_labels) // 10)))
    ax.set_xticklabels(
        [date_labels[i] for i in range(0, len(date_labels), max(1, len(date_labels) // 10))],
        rotation=30,
        ha='right',
        fontsize=8,
        color='white',
    )
    ax.set_title(f'Веса портфеля: {bt_result.name}', color='white', fontsize=12)
    ax.tick_params(colors='white')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())

    plt.show()





def full_pipeline(
    prices=None,
    macro=None,
    model_predictions=None,
    returns=None,
    horizon=7,
    test_start=252,
    test_indices=None,
    transaction_cost=0.001,
    risk_free_annual=0.16,
    output_dir='results',
    device='cpu',
    allow_short=False,
    max_weight=0.2,
    target_vol=None,
    max_leverage=1.5,
):
    Path(output_dir).mkdir(exist_ok=True)

    if returns is None:
        if prices is None:
            raise ValueError('Provide either prices or precomputed returns.')
        returns = log_returns(prices)
    else:
        returns = returns.copy()

    backtest_indices = test_indices

    if model_predictions is not None:
        max_start = len(returns) - horizon
        pred_keys = sorted({
            int(t)
            for t in model_predictions.keys()
            if test_start <= int(t) < max_start
        })

        if not pred_keys:
            raise ValueError(
                'model_predictions were provided, but none of their timestamps '
                'fall inside the requested backtest range.'
            )

        if backtest_indices is None:
            backtest_indices = pred_keys
            test_start = pred_keys[0]

    effective_test_start = min(backtest_indices) if backtest_indices is not None else test_start

    strategies = make_strategies(returns, model_predictions)

    bt_results = run_backtest(
        returns=returns,
        strategies=strategies,
        horizon=horizon,
        rebalance_every=horizon,
        test_start=test_start,
        test_indices=backtest_indices,
        transaction_cost=transaction_cost,
        allow_short=allow_short,
        max_weight=max_weight,
        target_vol=target_vol,
        max_leverage=max_leverage,
        device=device,
    )

    metrics = compute_metrics(bt_results, risk_free_annual=risk_free_annual, rebalance_per_year=252 // horizon)

    print('\nРезультаты бэктеста:')
    print(metrics.to_string(index=False))

    metrics.to_csv(f'{output_dir}/backtest_metrics.csv', index=False)

    plot_portfolio_values(bt_results, strategies, save_path=f'{output_dir}/portfolio_values.png')
    plot_drawdowns(bt_results, strategies, save_path=f'{output_dir}/drawdowns.png')

    best_name = metrics.iloc[0]['Стратегия']
    if best_name in bt_results:
        plot_weights_heatmap(
            bt_results[best_name],
            tickers=list(returns.columns),
            save_path=f'{output_dir}/weights_heatmap.png',
        )

    return metrics


if __name__ == '__main__':
    import sys

    sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent))

    from data.loader import load_or_download

    dataset = load_or_download()
    metrics = full_pipeline(
        prices=dataset['prices'],
        macro=None,
        model_predictions=None,
        horizon=7,
        test_start=252,
        transaction_cost=0.001,
        risk_free_annual=0.16,
        output_dir='results',
    )
