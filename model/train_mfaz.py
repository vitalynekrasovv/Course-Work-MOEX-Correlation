import json
import time
import warnings
import numpy as np
import torch
from collections import deque
warnings.filterwarnings('ignore', category=RuntimeWarning, message='invalid value encountered')
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from model.thgnn_mfaz import THGNNMfaz, total_mfaz_loss
from model.features_mfaz import snapshot_to_tensors_mfaz, build_dataset_mfaz


# =============================================================================


def _precompute_snap_tensors(snaps, device):
    return [snapshot_to_tensors_mfaz(s, device=device) for s in snaps]


def evaluate_mfaz(
    model,
    snaps,
    device='cpu',
    sign_weight=0.1,
    corr_weight=0.05,
    hist_weight=0.25,
    huber_beta=1.0,
    tensor_cache=None,
):
    model.eval()

    losses = []
    rmse_zs = []
    rmse_corrs = []
    sign_accs = []
    ss_res_list = []
    ss_tot_list = []

    iterator = tensor_cache if tensor_cache is not None else snaps

    with torch.no_grad():
        for item in iterator:
            if tensor_cache is not None:
                node_features, edge_features, base_z, market_corr, cluster_ids, true_delta, true_corr = item
            else:
                node_features, edge_features, base_z, market_corr, cluster_ids, true_delta, true_corr = (
                    snapshot_to_tensors_mfaz(item, device)
                )

            out = model(node_features, edge_features, base_z, market_corr, cluster_ids=cluster_ids)
            loss = total_mfaz_loss(
                out,
                true_delta,
                true_corr,
                sign_weight=sign_weight,
                corr_weight=corr_weight,
                hist_weight=hist_weight,
                huber_beta=huber_beta,
            )

            losses.append(loss.item())

            N = true_delta.size(0)
            mask = torch.triu(torch.ones(N, N, device=device), diagonal=1).bool()

            predicted_delta = out['delta_z_star'][mask].cpu().numpy()
            true_delta_np = true_delta[mask].cpu().numpy()
            predicted_corr = out['C_pred'][mask].cpu().numpy()
            true_corr_np = true_corr[mask].cpu().numpy()

            rmse_zs.append(float(np.sqrt(np.mean((predicted_delta - true_delta_np) ** 2))))
            rmse_corrs.append(float(np.sqrt(np.mean((predicted_corr - true_corr_np) ** 2))))
            sign_accs.append(float(np.mean(np.sign(predicted_delta) == np.sign(true_delta_np))))
            ss_res_list.append(np.sum((true_delta_np - predicted_delta) ** 2))
            ss_tot_list.append(np.sum((true_delta_np - true_delta_np.mean()) ** 2))

    ss_res = sum(ss_res_list)
    ss_tot = sum(ss_tot_list)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    return {
        'loss': float(np.mean(losses)),
        'rmse_z_star': float(np.mean(rmse_zs)),
        'rmse_corr': float(np.mean(rmse_corrs)),
        'sign_acc': float(np.mean(sign_accs)),
        'r2_z_star': r2,
    }


# =============================================================================


def train_mfaz(
    model,
    dataset,
    n_epochs=60,
    lr=0.0003,
    weight_decay=0.0001,
    sign_weight=0.1,
    corr_weight=0.05,
    hist_weight=0.25,
    huber_beta=1.0,
    patience=12,
    min_epochs=30,
    checkpoint_dir='checkpoints_mfaz',
    device='cpu',
    log_every=5,
    accum_steps=1,
    select_by='sign_acc',
):
    Path(checkpoint_dir).mkdir(exist_ok=True)
    model = model.to(device)
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        lname = name.lower()

        if param.ndim <= 1 or name.endswith('.bias') or 'norm' in lname:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = optim.AdamW(
        [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ],
        lr=lr,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=lr * 0.01)

    train_snaps = dataset['train']
    val_snaps = dataset['val']

    train_tensors = _precompute_snap_tensors(train_snaps, device)
    val_tensors = _precompute_snap_tensors(val_snaps, device)

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_rmse_zs': [],
        'val_r2': [],
        'val_sign_acc': [],
        'val_rmse_corr': [],
        'lr': [],
    }

    SMOOTH_WINDOW = 5
    assert select_by in ('val_loss', 'sign_acc', 'sign_acc_smooth'), (
        f'select_by должно быть одно из val_loss/sign_acc/sign_acc_smooth, не {select_by}'
    )

    higher_is_better = select_by in ('sign_acc', 'sign_acc_smooth')
    best_score = -float('inf') if higher_is_better else float('inf')
    best_val_loss = float('inf')
    sign_window = deque(maxlen=SMOOTH_WINDOW)
    patience_counter = 0
    best_epoch = 0

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        idx = np.random.permutation(len(train_snaps))
        epoch_losses = []
        pending_grads = 0
        optimizer.zero_grad(set_to_none=True)

        for i in idx:
            node_features, edge_features, base_z, market_corr, cluster_ids, true_delta, true_corr = train_tensors[i]
            out = model(node_features, edge_features, base_z, market_corr, cluster_ids=cluster_ids)
            loss = total_mfaz_loss(
                out,
                true_delta,
                true_corr,
                sign_weight=sign_weight,
                corr_weight=corr_weight,
                hist_weight=hist_weight,
                huber_beta=huber_beta,
            )

            if not torch.isfinite(loss):
                continue

            epoch_losses.append(loss.item())
            (loss / max(1, accum_steps)).backward()
            pending_grads += 1

            if pending_grads >= max(1, accum_steps):
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending_grads = 0

        if pending_grads > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()

        if not epoch_losses:
            print(f'Ep {epoch:>3}: все батчи дали NaN/inf, пропускаем эпоху')
            history['train_loss'].append(float('nan'))
            history['val_loss'].append(float('nan'))
            history['val_rmse_zs'].append(float('nan'))
            history['val_r2'].append(0.0)
            history['val_sign_acc'].append(0.0)
            history['val_rmse_corr'].append(float('nan'))
            history['lr'].append(scheduler.get_last_lr()[0])
            patience_counter += 1
            if patience_counter >= patience and epoch >= min_epochs:
                break
            continue

        train_loss = float(np.mean(epoch_losses))
        val_metrics = evaluate_mfaz(
            model,
            val_snaps,
            device,
            sign_weight=sign_weight,
            corr_weight=corr_weight,
            hist_weight=hist_weight,
            huber_beta=huber_beta,
            tensor_cache=val_tensors,
        )

        val_loss = val_metrics['loss']
        current_lr = scheduler.get_last_lr()[0]

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_rmse_zs'].append(val_metrics['rmse_z_star'])
        history['val_r2'].append(val_metrics['r2_z_star'])
        history['val_sign_acc'].append(val_metrics['sign_acc'])
        history['val_rmse_corr'].append(val_metrics['rmse_corr'])
        history['lr'].append(current_lr)
        sign_window.append(val_metrics['sign_acc'])

        if select_by == 'sign_acc':
            current_score = val_metrics['sign_acc']
            improved = current_score > best_score
        elif select_by == 'sign_acc_smooth':
            if len(sign_window) >= 3:
                current_score = sum(sign_window) / len(sign_window)
                improved = current_score > best_score
            else:
                current_score = -float('inf')
                improved = False
        else:
            current_score = val_loss
            improved = current_score < best_score

        if improved:
            best_score = current_score
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), f'{checkpoint_dir}/best_model.pt')
        else:
            patience_counter += 1

        if epoch % log_every == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(
                f"Ep {epoch:>3}/{n_epochs} | train={train_loss:.4f} | "
                f"val={val_loss:.4f} | rmse_z*={val_metrics['rmse_z_star']:.4f} | "
                f"R2={val_metrics['r2_z_star']:.3f} | sign={val_metrics['sign_acc']:.3f} | "
                f"lr={current_lr:.1e} | {elapsed:.1f}s"
            )

        if patience_counter >= patience and epoch >= min_epochs:
            print(f'\nРанняя остановка на эпохе {epoch}')
            break

    if select_by == 'sign_acc':
        print(
            f'\nЛучшая эпоха: {best_epoch}, sign_acc={best_score:.4f} '
            f'(val_loss={best_val_loss:.4f})'
        )
    elif select_by == 'sign_acc_smooth':
        print(
            f'\nЛучшая эпоха: {best_epoch}, sign_acc(MA-5)={best_score:.4f} '
            f'(val_loss={best_val_loss:.4f})'
        )
    else:
        print(f'\nЛучшая эпоха: {best_epoch}, val_loss={best_val_loss:.4f}')

    model.load_state_dict(torch.load(f'{checkpoint_dir}/best_model.pt', map_location=device, weights_only=True))
    test_metrics = evaluate_mfaz(
        model,
        dataset['test'],
        device,
        sign_weight=sign_weight,
        corr_weight=corr_weight,
        hist_weight=hist_weight,
        huber_beta=huber_beta,
    )

    print('\nРезультаты на тесте:')
    print(f"  RMSE (MFAZ z*):  {test_metrics['rmse_z_star']:.4f}")
    print(f"  RMSE (corr):     {test_metrics['rmse_corr']:.4f}")
    print(f"  R2 (MFAZ z*):    {test_metrics['r2_z_star']:.4f}")
    print(f"  Sign accuracy:   {test_metrics['sign_acc']:.3f}")

    history['test_metrics'] = test_metrics
    history['best_epoch'] = best_epoch
    history['loss_config'] = {
        'sign_weight': sign_weight,
        'corr_weight': corr_weight,
        'hist_weight': hist_weight,
        'huber_beta': huber_beta,
        'accum_steps': accum_steps,
    }

    with open(f'{checkpoint_dir}/history.json', 'w') as f:
        json.dump(history, f, indent=2)

    return history


# =============================================================================


def generate_predictions_mfaz(model, dataset, split='test', device='cpu'):
    model.eval()
    predictions = {}

    for snap in dataset[split]:
        node_features, edge_features, base_z, market_corr, cluster_ids, _, _ = snapshot_to_tensors_mfaz(snap, device)

        with torch.no_grad():
            out = model(node_features, edge_features, base_z, market_corr, cluster_ids=cluster_ids)

        predictions[snap.t] = out['C_pred'].cpu().numpy()

    return predictions


# =============================================================================


if __name__ == '__main__':
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent))

    import pandas as pd
    from model.features import IMOEX_SECTORS

    BASE_DIR = Path(__file__).parent.parent
    PROC = BASE_DIR / 'data' / 'processed'
    RESULTS = BASE_DIR / 'results_mfaz'

    meta_files = sorted(PROC.glob('dataset_tqbr_top*.json'))
    dataset_meta_path = meta_files[-1] if meta_files else None

    if dataset_meta_path is not None:
        with open(dataset_meta_path, encoding='utf-8') as f:
            dataset_meta = json.load(f)
    else:
        dataset_meta = {}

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

    imoex_tickers = list(IMOEX_SECTORS.keys())

    dataset, betas = build_dataset_mfaz(
        returns=returns,
        volumes=volumes,
        macro=macro,
        sector_map=IMOEX_SECTORS,
        weight_name='knn_idio',
        theta=0.7,
        n_iter=3,
        lookback=30,
        horizon=10,
        train_frac=0.7,
        val_frac=0.15,
        step=2,
        ricci_every=21,
        device=device,
        market_tickers=imoex_tickers,
    )

    model = THGNNMfaz(
        f_node=9,
        f_edge=4,
        d_model=64,
        n_heads_tf=4,
        n_layers_tf=2,
        d_ff=128,
        d_gat=64,
        n_heads_gat=4,
        n_layers_gat=1,
        d_head=64,
        dropout=0.3,
        lookback=30,
    )

    history = train_mfaz(
        model,
        dataset,
        n_epochs=220,
        lr=0.0003,
        patience=30,
        min_epochs=80,
        weight_decay=0.0002,
        sign_weight=0.5,
        corr_weight=0.05,
        hist_weight=0.35,
        huber_beta=1.0,
        accum_steps=4,
        select_by='sign_acc_smooth',
        checkpoint_dir=str(BASE_DIR / 'checkpoints_mfaz'),
        device=device,
    )

    history['dataset'] = {
        'n_days': int(returns.shape[0]),
        'n_assets': int(returns.shape[1]),
        'first_date': str(returns.index[0].date()),
        'last_date': str(returns.index[-1].date()),
        **dataset_meta,
    }

    with open(RESULTS / 'history_mfaz_latest.json', 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    try:
        from model.ricci import ricci_flow_with_surgery, plot_ricci_clusters
        from utils.math_utils import rolling_corr_matrix

        test_snaps = dataset['test']
        mid_snap = test_snaps[len(test_snaps) // 2]
        t_mid = mid_snap.t

        tickers = list(returns.columns)
        C_mid = rolling_corr_matrix(returns, t_mid, window=60)
        betas_mid = betas

        ricci_result = ricci_flow_with_surgery(
            C_mid,
            tickers,
            weight_name='knn_idio_8',
            betas=betas_mid,
            n_iter=3,
            theta=0.65,
            max_level=3,
            device=device,
        )

        date_str = str(returns.index[t_mid].date())
        plot_ricci_clusters(
            ricci_result,
            C_mid,
            level=3,
            corr_threshold=0.25,
            save_path=str(RESULTS / f'ricci_clusters_{date_str}.png'),
            title=f'Кластеры Риччи | {date_str}',
        )
    except Exception as e:
        pass

    predictions = generate_predictions_mfaz(model, dataset, split='test', device=device)

    from backtest.backtest import full_pipeline

    full_pipeline(
        prices=None,
        returns=returns,
        model_predictions=predictions,
        test_indices=sorted(predictions),
        horizon=10,
        output_dir=str(RESULTS),
        device=device,
        allow_short=True,
        max_weight=0.2,
        risk_free_annual=0.0,
        target_vol=0.12,
        max_leverage=1.5,
    )
