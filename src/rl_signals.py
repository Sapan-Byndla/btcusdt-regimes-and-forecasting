"""Past-only Wasserstein features and supervised forecasts for the spot policy."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, Booster
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

STEP = pd.Timedelta(hours=4)
SEED = 4719
PANEL = ['btc_r6','btc_r42','adx_14','body_pct','slope_180','vol_ratio_6_42',
         'volume_trend_42','range_vol_42','trade_size_z42','illiquidity_z42']
REGIMES = ['red','gray','blue']
BASE = PANEL + ['distance_'+s for s in REGIMES] + ['regime_'+s for s in REGIMES]
STATE = BASE + ['lasso_bp','lightgbm_bp']


def utc(value):
    return pd.Timestamp(value, tz='UTC')


def raw_features(table, bars):
    """Keep the full exchange clock. A valid state needs 18 consecutive complete rows."""
    grid = pd.date_range(bars.index.min()+STEP, bars.index.max()+STEP, freq=STEP)
    return table[PANEL].reindex(grid)


def windows(raw, median, scale):
    scaled = ((raw.to_numpy()-median)/scale).astype('float32')
    blocks = np.lib.stride_tricks.sliding_window_view(scaled,18,axis=0)
    ok = np.isfinite(blocks).all(axis=(1,2))
    index = raw.index[17:][ok]
    quantiles = np.sort(blocks[ok],axis=2).reshape(len(index),-1)
    return index,scaled[17:][ok],quantiles


def base_frame(index, scaled, quantiles, centers):
    distances = cdist(quantiles,centers)/np.sqrt(quantiles.shape[1])
    flags = np.eye(3)[distances.argmin(axis=1)]
    return pd.DataFrame(np.column_stack([scaled,distances,flags]),index=index,columns=BASE)


def fit_stack(raw, bars, cutoff):
    history = raw.loc[raw.index<cutoff].dropna()
    median = history.median().to_numpy()
    scale = (history.quantile(.75)-history.quantile(.25)).to_numpy()
    assert (scale>0).all()
    index,scaled,quantiles = windows(raw,median,scale)
    before = index<cutoff
    with threadpool_limits(1):
        km = KMeans(n_clusters=3,n_init=6,max_iter=300,tol=1e-6,random_state=SEED).fit(quantiles[before])
    past_returns = raw.loc[index[before],'btc_r42'].to_numpy()
    order = np.argsort([past_returns[km.labels_==i].mean() for i in range(3)])
    centers = km.cluster_centers_[order]
    frame = base_frame(index,scaled,quantiles,centers)
    closes = bars.close.copy()
    closes.index = closes.index+STEP
    close_now = closes.reindex(index).to_numpy()
    close_next = closes.reindex(index+STEP).to_numpy()
    target = 100*np.log(close_next/close_now)
    train = (index+STEP<cutoff) & np.isfinite(target)
    x = frame.to_numpy()
    scaler = StandardScaler().fit(x[train])
    xs = scaler.transform(x)
    lasso = Lasso(alpha=.01).fit(xs[train],target[train])
    tree = LGBMRegressor(objective='regression_l1',max_depth=2,num_leaves=4,n_estimators=100,
                         learning_rate=.035,min_child_samples=100,colsample_bytree=.7,reg_lambda=25,
                         random_state=SEED,n_jobs=1,verbosity=-1).fit(xs[train],target[train])
    stack = dict(panel=PANEL,median=median.tolist(),iqr=scale.tolist(),centers=centers.tolist(),
                 mean=scaler.mean_.tolist(),std=scaler.scale_.tolist(),coef=lasso.coef_.tolist(),
                 intercept=float(lasso.intercept_),cutoff=cutoff.isoformat(),
                 last_feature_fit=index[before].max().isoformat(),last_supervised_label=(index[train]+STEP).max().isoformat(),
                 n_regime=int(before.sum()),n_supervised=int(train.sum()))
    return stack,tree.booster_


def score_stack(raw, stack, booster):
    index,scaled,quantiles = windows(raw,np.array(stack['median']),np.array(stack['iqr']))
    frame = base_frame(index,scaled,quantiles,np.array(stack['centers']))
    xs = (frame.to_numpy()-np.array(stack['mean']))/np.array(stack['std'])
    frame['lasso_bp'] = 100*(xs@stack['coef']+stack['intercept'])
    frame['lightgbm_bp'] = 100*booster.predict(xs,num_threads=1)
    return frame


def write_stack(folder,stack,booster):
    (folder/'signal_models.json').write_text(json.dumps(stack,indent=2))
    booster.save_model(str(folder/'lightgbm.txt'))


def read_stack(folder):
    folder=Path(folder)
    return json.loads((folder/'signal_models.json').read_text()),Booster(model_file=str(folder/'lightgbm.txt'))
