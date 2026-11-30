"""Chronological market-regime transforms shared by the direction and price studies."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

WORK = Path(__file__).resolve().parents[1]/'work'
OUT = WORK/'results'
STEP = pd.Timedelta(hours=4)
SEED = 4719
bars = pd.read_csv(WORK/'data/candles.csv',index_col='open_time',parse_dates=True)
timeline = bars.index
selected = pd.read_csv(OUT/'models.csv')
panel = selected.query("method=='W2' and window==18 and n_features==10").iloc[0]
names = panel.features.split('|')
raw = pd.read_csv(WORK/'data/features.csv.gz',index_col=0,parse_dates=True)[names].reindex(timeline+STEP)
raw.index = timeline
following = bars.close.shift(-1)
continuous = timeline.to_series().shift(-1).sub(timeline).eq(STEP)
up = following.gt(bars.close).astype(int)
direction_ok = continuous & following.ne(bars.close)
log_return = 100*np.log(following/bars.close)
def utc(date):
    return pd.Timestamp(date,tz='UTC')

def inputs(cutoff, frozen=False):
    earlier = timeline < cutoff
    history = raw.loc[earlier]
    if frozen:
        assert cutoff == utc('2026-08-01')
        scaling = pd.read_csv(OUT/'scaling.csv',index_col='feature').loc[names]
        median, iqr = scaling['median'], scaling['iqr']
    else:
        median, iqr = history.median(), history.quantile(.75)-history.quantile(.25)
    scaled = ((raw-median)/iqr).fillna(0).to_numpy(dtype='float32')
    row = np.arange(len(raw))
    segment_start = np.maximum.accumulate(np.where(timeline.to_series().diff().ne(STEP),row,0))
    indices = row[:,None] + np.arange(-17,1)
    blocks = scaled[np.maximum(indices,segment_start[:,None])].transpose(0,2,1).copy()
    blocks *= (indices>=segment_start[:,None])[:,None,:]
    blocks.sort(axis=2)
    windows = np.ascontiguousarray(blocks.reshape(len(row),-1))
    if frozen:
        with np.load(OUT/'centers.npz',allow_pickle=False) as store:
            centers = store[panel.id]
    else:
        with threadpool_limits(1):
            km = KMeans(n_clusters=3,n_init=6,max_iter=300,tol=1e-6,random_state=SEED).fit(windows[earlier])
        order = np.argsort([history.btc_r42.iloc[km.labels_==i].mean() for i in range(3)])
        centers = km.cluster_centers_[order]
    dist = cdist(windows,centers)/np.sqrt(windows.shape[1])
    state = dist.argmin(axis=1)
    return np.column_stack([scaled,dist,np.eye(3)[state]]),state

def train_mask(start, classification=False):
    eligible = direction_ok if classification else continuous
    mask = eligible & (timeline+2*STEP<=start)
    assert (timeline[mask]+2*STEP).max()<=start
    return mask
