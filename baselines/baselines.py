import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
from utils.math_utils import rolling_corr_matrix, ewma_corr_matrix, future_corr_matrix, frobenius_rmse, mean_absolute_error_corr, sign_accuracy

class BaseCorrelationModel:
    name: str = 'Base'

    def predict(self, returns, t):
        raise NotImplementedError

class IdentityBaseline(BaseCorrelationModel):
    name = 'Identity'

    def predict(self, returns, t):
        return np.eye(returns.shape[1])

class RollingBaseline(BaseCorrelationModel):
    name: str

    def __init__(self, window=30):
        self.window = window
        self.name = f'Rolling-{window}d'

    def predict(self, returns, t):
        return rolling_corr_matrix(returns, t, window=self.window)

class EWMABaseline(BaseCorrelationModel):
    name: str

    def __init__(self, span=30):
        self.span = span
        self.name = f'EWMA-{span}d'

    def predict(self, returns, t):
        return ewma_corr_matrix(returns, t, span=self.span)

class PreviousCorrelationBaseline(BaseCorrelationModel):
    name: str

    def __init__(self, horizon=7):
        self.horizon = horizon
        self.name = f'Previous-{horizon}d'

    def predict(self, returns, t):
        return rolling_corr_matrix(returns, t, window=self.horizon)

@dataclass
class EvalResult:
    name: str
    rmse_fisher: list[float] = field(default_factory=list)
    mae_raw: list[float] = field(default_factory=list)
    sign_acc: list[float] = field(default_factory=list)
    dates: list = field(default_factory=list)

    def summary(self):

        def stats(arr):
            a = np.array(arr)
            return {'mean': float(np.mean(a)), 'median': float(np.median(a)), 'std': float(np.std(a)), 'q25': float(np.percentile(a, 25)), 'q75': float(np.percentile(a, 75))}
        return {'model': self.name, 'n_samples': len(self.rmse_fisher), 'RMSE_fisher': stats(self.rmse_fisher), 'MAE_raw': stats(self.mae_raw), 'sign_acc': stats(self.sign_acc)}

def evaluate_baselines(returns, horizon=7, test_start=252, step=1, models=None):
    if models is None:
        models = [
            IdentityBaseline(),
            RollingBaseline(window=21),
            RollingBaseline(window=30),
            RollingBaseline(window=60),
            EWMABaseline(span=21),
            EWMABaseline(span=30),
            PreviousCorrelationBaseline(horizon=horizon),
        ]
    results = {m.name: EvalResult(name=m.name) for m in models}
    dates = returns.index
    total = len(range(test_start, len(returns) - horizon, step))
    for idx, t in enumerate(range(test_start, len(returns) - horizon, step)):
        C_true = future_corr_matrix(returns, t, horizon=horizon)
        if C_true is None:
            continue
        for model in models:
            C_pred = model.predict(returns, t)
            r = results[model.name]
            r.rmse_fisher.append(frobenius_rmse(C_pred, C_true, in_fisher_space=True))
            r.mae_raw.append(mean_absolute_error_corr(C_pred, C_true))
            r.sign_acc.append(sign_accuracy(C_pred, C_true))
            r.dates.append(dates[t])
    return results

def print_baseline_table(results):
    rows = []
    for name, res in results.items():
        s = res.summary()
        rows.append({
            'Модель': s['model'],
            'RMSE(Fisher)': f'{s['RMSE_fisher']['mean']:.4f}',
            'MAE(raw)': f'{s['MAE_raw']['mean']:.4f}',
            'Sign Acc': f'{s['sign_acc']['mean']:.3f}',
            'n': s['n_samples'],
        })
    df = pd.DataFrame(rows).sort_values('RMSE(Fisher)').reset_index(drop=True)
    print('\nСравнение бейзлайнов:')
    print(df.to_string(index=False))
    return df
if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent))
    from data.loader import load_or_download
    from utils.math_utils import log_returns
    dataset = load_or_download()
    returns = log_returns(dataset['prices'])
    results = evaluate_baselines(returns, horizon=7, test_start=252, step=5)
    table = print_baseline_table(results)
    table.to_csv('baseline_results.csv', index=False)
