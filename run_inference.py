import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd
import torch
from model.thgnn_mfaz import THGNNMfaz
from model.features_mfaz import build_dataset_mfaz
from model.train_mfaz import evaluate_mfaz, generate_predictions_mfaz
from model.features import IMOEX_SECTORS
from backtest.backtest import full_pipeline
BASE_DIR = Path(__file__).parent
PROC = BASE_DIR / 'data' / 'processed'
CKPT_CANDIDATES = [BASE_DIR / 'checkpoints_mfaz' / 'best_model.pt', BASE_DIR / 'checkpoints_mfaz' / 'best_model_gpu.pt']
CKPT = next((path for path in CKPT_CANDIDATES if path.exists()), None)
RESULTS = BASE_DIR / 'results_mfaz'
if CKPT is None:
    print('Не найден ни один чекпойнт:')
    for path in CKPT_CANDIDATES:
        print(f'  - {path}')
    print('Скачай best_model.pt или best_model_gpu.pt с сервера и положи в checkpoints_mfaz/')
    sys.exit(1)
print('Загружаю данные...')
returns = pd.read_parquet(PROC / 'returns_clean.parquet')
try:
    volumes = pd.read_parquet(BASE_DIR / 'data' / 'raw' / 'volumes_raw.parquet')
    volumes = volumes.reindex(returns.index, method='ffill')
except FileNotFoundError:
    volumes = None
try:
    macro = pd.read_parquet(PROC / 'macro.parquet')
except FileNotFoundError:
    macro = None
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')
imoex_tickers = list(IMOEX_SECTORS.keys())
print('Строю датасет...')
dataset, betas = build_dataset_mfaz(returns, volumes, macro, sector_map=IMOEX_SECTORS, weight_name='knn_idio', theta=0.7, n_iter=3, lookback=30, horizon=10, train_frac=0.7, val_frac=0.15, step=2, ricci_every=21, device=device, market_tickers=imoex_tickers)
print(f'Загружаю модель: {CKPT.name}')
model = THGNNMfaz(f_node=9, f_edge=4, d_model=64, n_heads_tf=4, n_layers_tf=2, d_ff=128, d_gat=64, n_heads_gat=4, n_layers_gat=1, d_head=64, dropout=0.3, lookback=30)
try:
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
except RuntimeError as e:
    raise SystemExit('Чекпойнт несовместим с текущей архитектурой THGNN-MFAZ (добавлены relation-routed heads / histogram-loss protocol). Нужно переобучить модель через python train_gpu.py или python -m model.train_mfaz.') from e
model = model.to(device)
model.eval()
print(f'Параметров: {model.count_params()['total']:,}')
print('\n=== МЕТРИКИ НА ТЕСТЕ ===')
metrics = evaluate_mfaz(model, dataset['test'], device=device)
for k, v in metrics.items():
    print(f'  {k}: {v:.4f}')
print('\n=== БЭКТРЕЙДИНГ ===')
predictions = generate_predictions_mfaz(model, dataset, split='test', device=device)
full_pipeline(prices=None, returns=returns, model_predictions=predictions, test_indices=sorted(predictions), horizon=10, output_dir=str(RESULTS), device=device, allow_short=True, max_weight=0.2, risk_free_annual=0.0, target_vol=0.12, max_leverage=1.5)
print(f'\nГотово. Результаты в {RESULTS}/')
