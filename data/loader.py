import time
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
MOEX_ISS = 'https://iss.moex.com/iss'
CBR_BASE = 'https://www.cbr.ru'
DATA_DIR = Path(__file__).parent.parent / 'data' / 'raw'
DATA_DIR.mkdir(parents=True, exist_ok=True)
SLEEP_BETWEEN_REQUESTS = 0.25
MAX_CANDLES_PER_PAGE = 500

def get_index_tickers(index='IMOEX'):
    url = f'{MOEX_ISS}/statistics/engines/stock/markets/index/analytics/{index}.json'
    params = {'limit': 100, 'iss.meta': 'off'}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    cols = data['analytics']['columns']
    rows = data['analytics']['data']
    df = pd.DataFrame(rows, columns=cols)
    tickers = df['ticker'].tolist()
    return tickers

def get_board_tickers(board='TQBR', min_marketprice=None, sort_by_turnover=True, limit=None):
    url = f'{MOEX_ISS}/engines/stock/markets/shares/boards/{board}/securities.json'
    params = {'iss.meta': 'off', 'iss.only': 'securities,marketdata', 'securities.columns': 'SECID,SECNAME,SHORTNAME,ISIN,LOTSIZE', 'marketdata.columns': 'SECID,MARKETPRICE,VALTODAY,VOLTODAY', 'limit': 1000}
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    sec = pd.DataFrame(data['securities']['data'], columns=data['securities']['columns'])
    md = pd.DataFrame(data['marketdata']['data'], columns=data['marketdata']['columns'])
    df = sec.merge(md, on='SECID', how='left')
    if min_marketprice is not None and 'MARKETPRICE' in df:
        df['MARKETPRICE'] = pd.to_numeric(df['MARKETPRICE'], errors='coerce')
        df = df[df['MARKETPRICE'].fillna(0.0) >= min_marketprice]
    if sort_by_turnover and 'VALTODAY' in df:
        df['VALTODAY'] = pd.to_numeric(df['VALTODAY'], errors='coerce').fillna(0.0)
        df = df.sort_values('VALTODAY', ascending=False)
    else:
        df = df.sort_values('SECID')
    tickers = df['SECID'].dropna().astype(str).drop_duplicates().tolist()
    if limit is not None:
        tickers = tickers[:limit]
    return tickers

def _fetch_candles_page(ticker, start, end, start_idx, board):
    url = f'{MOEX_ISS}/engines/stock/markets/shares/boards/{board}/securities/{ticker}/candles.json'
    params = {'from': start, 'till': end, 'interval': 24, 'start': start_idx, 'iss.meta': 'off'}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return (data['candles']['columns'], data['candles']['data'])

def get_ohlcv(ticker, start='2020-01-01', end=None, board='TQBR'):
    if end is None:
        end = datetime.today().strftime('%Y-%m-%d')
    all_rows = []
    start_idx = 0
    cols = None
    while True:
        try:
            cols, rows = _fetch_candles_page(ticker, start, end, start_idx, board)
        except requests.HTTPError as e:
            break
        if not rows:
            break
        all_rows.extend(rows)
        start_idx += len(rows)
        if len(rows) < MAX_CANDLES_PER_PAGE:
            break
        time.sleep(SLEEP_BETWEEN_REQUESTS)
    if not all_rows or cols is None:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows, columns=cols)
    df['begin'] = pd.to_datetime(df['begin'])
    df = df.set_index('begin').sort_index().rename_axis('date')
    keep = [c for c in ['open', 'close', 'high', 'low', 'value', 'volume'] if c in df.columns]
    return df[keep]

def collect_prices(tickers, start='2020-01-01', end=None, min_days=100, max_nan_pct=0.3, stable_since=None, stable_start_tolerance=5, min_avg_value=None, max_tickers=None, return_volumes=False):
    prices = {}
    volumes = {}
    avg_values = {}
    skipped = []
    for i, ticker in enumerate(tickers, 1):
        try:
            df = get_ohlcv(ticker, start=start, end=end)
            if df.empty or len(df) < min_days:
                skipped.append(ticker)
                continue
            if 'value' in df.columns:
                avg_value = float(pd.to_numeric(df['value'], errors='coerce').tail(252).mean())
                avg_values[ticker] = avg_value
                if min_avg_value is not None and avg_value < min_avg_value:
                    skipped.append(ticker)
                    continue
            prices[ticker] = df['close']
            if 'volume' in df.columns:
                volumes[ticker] = df['volume']
        except Exception as e:
            skipped.append(ticker)
        time.sleep(SLEEP_BETWEEN_REQUESTS)
    price_df = pd.DataFrame(prices)
    price_df.index = pd.to_datetime(price_df.index)
    price_df = price_df.sort_index()
    volume_df = pd.DataFrame(volumes).reindex(price_df.index)
    if stable_since is not None:
        stable_date = pd.Timestamp(stable_since)
        price_df = price_df.loc[price_df.index >= stable_date]
        if price_df.empty:
            raise ValueError(f'No prices on or after stable_since={stable_since}')
        warmup = price_df.head(stable_start_tolerance)
        stable_cols = warmup.columns[warmup.notna().any(axis=0)]
        dropped = sorted(set(price_df.columns) - set(stable_cols))
        price_df = price_df.loc[:, stable_cols]
        volume_df = volume_df.loc[:, stable_cols]
    nan_pct = price_df.isna().mean()
    price_df = price_df.loc[:, nan_pct <= max_nan_pct]
    volume_df = volume_df.loc[:, price_df.columns]
    if max_tickers is not None and len(price_df.columns) > max_tickers:
        keep = sorted(price_df.columns, key=lambda c: avg_values.get(c, 0.0), reverse=True)[:max_tickers]
        price_df = price_df[keep]
        volume_df = volume_df[keep]
    price_df = price_df.ffill().dropna()
    volume_df = volume_df.reindex(price_df.index).ffill().fillna(0.0)
    if return_volumes:
        return (price_df, volume_df)
    return price_df

def get_cbr_key_rate():
    url = f'{CBR_BASE}/hd_base/KeyRate/?UniDbQuery.Posted=True&UniDbQuery.From=01.01.2019&UniDbQuery.To=01.01.2027'
    try:
        tables = pd.read_html(url, decimal=',', thousands=' ')
        df = tables[0].copy()
        df.columns = ['date', 'rate']
        df['date'] = pd.to_datetime(df['date'], dayfirst=True)
        df['rate'] = pd.to_numeric(df['rate'].astype(str).str.replace(',', '.'), errors='coerce')
        s = df.set_index('date')['rate'].sort_index()
        s.name = 'key_rate'
        return s
    except Exception as e:
        return pd.Series(name='key_rate', dtype=float)

def get_ofz_yield(maturity='10Y'):
    maturity_map = {'1Y': 1, '2Y': 2, '3Y': 3, '5Y': 5, '7Y': 7, '10Y': 10, '15Y': 15, '20Y': 20, '30Y': 30}
    years = maturity_map.get(maturity, 10)
    url = f'{MOEX_ISS}/statistics/engines/stock/markets/bonds/bondization.json'
    params = {'from': '2019-01-01', 'till': datetime.today().strftime('%Y-%m-%d'), 'term': years, 'limit': 100, 'iss.meta': 'off'}
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        cols = data['bezk']['columns']
        rows = data['bezk']['data']
        df = pd.DataFrame(rows, columns=cols)
        df['tradedate'] = pd.to_datetime(df['tradedate'])
        s = df.set_index('tradedate')['value'].sort_index().astype(float)
        s.name = f'ofz_{maturity}'
        return s
    except Exception as e:
        return pd.Series(name=f'ofz_{maturity}', dtype=float)

def load_or_download(start='2020-01-01', end=None, index='IMOEX', universe='index', board='TQBR', force_reload=False, stable_since=None, min_avg_value=None, max_tickers=None, prefilter_tickers=None):
    default_cache = start == '2020-01-01' and end is None and (index == 'IMOEX') and (universe == 'index') and (stable_since is None) and (min_avg_value is None) and (max_tickers is None) and (prefilter_tickers is None)
    if default_cache:
        prices_path = DATA_DIR / 'prices.parquet'
        macro_path = DATA_DIR / 'macro.parquet'
        volumes_path = DATA_DIR / 'volumes_raw.parquet'
    else:
        tag = '_'.join([index, universe, board, start, end or 'latest', stable_since or 'floating', f'liq{int(min_avg_value)}' if min_avg_value else 'allliq', f'top{max_tickers}' if max_tickers else 'alln', f'pre{prefilter_tickers}' if prefilter_tickers else 'preall'])
        tag = tag.replace('-', '').replace('/', '')
        prices_path = DATA_DIR / f'prices_{tag}.parquet'
        macro_path = DATA_DIR / f'macro_{tag}.parquet'
        volumes_path = DATA_DIR / f'volumes_{tag}.parquet'
    if not force_reload and prices_path.exists() and macro_path.exists():
        prices = pd.read_parquet(prices_path)
        macro = pd.read_parquet(macro_path)
        volumes = pd.read_parquet(volumes_path) if volumes_path.exists() else None
        return {'prices': prices, 'volumes': volumes, 'key_rate': macro['key_rate'], 'ofz_10y': macro['ofz_10y']}
    if universe == 'index':
        tickers = get_index_tickers(index)
    elif universe == 'board':
        tickers = get_board_tickers(board, limit=prefilter_tickers)
    else:
        raise ValueError("universe must be 'index' or 'board'")
    prices, volumes = collect_prices(tickers, start=start, end=end, stable_since=stable_since, min_avg_value=min_avg_value, max_tickers=max_tickers, return_volumes=True)
    prices.to_parquet(prices_path)
    volumes.to_parquet(volumes_path)
    key_rate = get_cbr_key_rate()
    ofz_10y = get_ofz_yield('10Y')
    macro = pd.DataFrame({'key_rate': key_rate, 'ofz_10y': ofz_10y})
    macro = macro.reindex(prices.index, method='ffill')
    macro.to_parquet(macro_path)
    return {'prices': prices, 'volumes': volumes, 'key_rate': macro['key_rate'], 'ofz_10y': macro['ofz_10y']}
if __name__ == '__main__':
    load_or_download(start='2020-01-01')
