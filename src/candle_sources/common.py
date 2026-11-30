"""Small reproducible I/O and timing helpers for the notebook sequence."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

START = pd.Timestamp('2018-01-01', tz='UTC')
END = pd.Timestamp('2026-06-15 16:00:00', tz='UTC')
DEV_END = pd.Timestamp('2025-01-01', tz='UTC')
BAR = pd.Timedelta(hours=4)
NUMERIC = ['open','high','low','close','volume','quote_volume','trades','taker_buy_base','taker_buy_quote','ignore']
RENAME = {'Open time':'open_time','Open':'open','High':'high','Low':'low','Close':'close','Volume':'volume','Close time':'close_time','Quote asset volume':'quote_volume','Number of trades':'trades','Taker buy base asset volume':'taker_buy_base','Taker buy quote asset volume':'taker_buy_quote','Ignore':'ignore'}

def read_bars(path):
    frame = pd.read_csv(path).rename(columns=RENAME)
    for c in ['open_time','close_time','bar_end','available_at']:
        if c in frame:
            frame[c] = pd.to_datetime(frame[c].astype('string').str.strip(), format='mixed', utc=True, errors='coerce')
    for c in NUMERIC:
        if c in frame:
            frame[c] = pd.to_numeric(frame[c], errors='coerce')
    return frame.set_index('open_time').sort_index()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def fallback(x):
        if isinstance(x, (pd.Timestamp, pd.Timedelta, Path)): return str(x)
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value, indent=2, default=fallback, allow_nan=False)+'\n')

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run_ids(index):
    return pd.Series(index, index=index).diff().ne(BAR).cumsum()

def gap_table(index):
    s = pd.Series(index, index=index)
    delta = s.diff()
    bad = delta.notna() & delta.ne(BAR)
    result = pd.DataFrame({'previous_open':s.shift(1)[bad], 'next_open':s[bad], 'elapsed_hours':delta[bad].dt.total_seconds()/3600})
    result['absent_bars'] = (result['elapsed_hours']/4-1).astype(int)
    return result.reset_index(drop=True)

def log_returns(frame):
    return np.log(frame['close']).diff().where(pd.Series(frame.index,index=frame.index).diff().eq(BAR))

def validate_bars(frame, symbol):
    if not isinstance(frame.index, pd.DatetimeIndex) or str(frame.index.tz) != 'UTC':
        raise ValueError(f'{symbol}: UTC DatetimeIndex required')
    assert frame.index.notna().all(), f'{symbol}: missing open timestamp'
    assert frame.index.is_unique, f'{symbol}: duplicated opens'
    assert frame.index.is_monotonic_increasing, f'{symbol}: unsorted opens'
    assert (frame.index.minute == 0).all() and (frame.index.second == 0).all() and (frame.index.hour % 4 == 0).all(), f'{symbol}: misaligned opens'
    fields = ['open','high','low','close','volume','quote_volume','trades','taker_buy_base','taker_buy_quote']
    assert np.isfinite(frame[fields].to_numpy()).all(), f'{symbol}: nonfinite numerical data'
    assert (frame[['open','high','low','close']] > 0).all().all(), f'{symbol}: nonpositive prices'
    assert (frame['high'] >= frame[['open','low','close']].max(axis=1)).all(), f'{symbol}: invalid high'
    assert (frame['low'] <= frame[['open','high','close']].min(axis=1)).all(), f'{symbol}: invalid low'
    assert (frame[['volume','quote_volume','trades','taker_buy_base','taker_buy_quote']] >= 0).all().all(), f'{symbol}: negative activity'
    assert (frame['taker_buy_base'] <= frame['volume']+1e-8).all(), f'{symbol}: taker volume exceeds total'
    assert (frame['taker_buy_quote'] <= frame['quote_volume']+1e-4).all(), f'{symbol}: taker quote exceeds total'
    gaps = gap_table(frame.index)
    return {'symbol':symbol,'rows':len(frame),'start':str(frame.index.min()),'end':str(frame.index.max()),'gaps':len(gaps),'absent_bars':int(gaps.absent_bars.sum()),'duplicate_opens':0,'numeric_validation':'passed'}
