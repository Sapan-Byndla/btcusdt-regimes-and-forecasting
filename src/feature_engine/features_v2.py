"""Expanded, causal candidates. Original 25 definitions are unchanged.

Slope_N uses N+1 closing observations (N exact four-hour transitions), giving
an N*4-hour span. Slope unit is log price/day, not dollars/day. All calculations
reset at timestamp/valid-price gaps. This module fits no learned transforms.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import linregress
from .features import (build_features, feature_dictionary, contiguous_run_ids,
                       _prepare, _valid_btc_prices, _external_returns)

NEW_FEATURES = ['slope_6','slope_42','slope_180','slope_r2_42',
                'slope_spread_42_180','vol_ratio_6_42','vol_ratio_42_180',
                'downside_vol_42','volume_trend_42','btc_synth_eth_corr180',
                'macdhist_12_26_9_norm']


def rolling_ols(series: pd.Series, intervals: int) -> tuple[pd.Series, pd.Series]:
    """Trailing OLS with intercept; use centered y for numerical stability.

    Flat path convention: slope=0 and R2=0 (not a claim of statistical fit).
    R2 is descriptive, not a trend significance probability.
    """
    n=intervals+1
    x=np.arange(n,dtype=float); x-=x.mean(); sxx=np.dot(x,x)
    values=series.to_numpy(dtype=float)
    slopes=np.full(len(values),np.nan); r2=np.full(len(values),np.nan)
    if len(values)>=n:
        windows=np.lib.stride_tricks.sliding_window_view(values,n)
        centered=windows-windows.mean(axis=1,keepdims=True)
        syy=np.sum(centered*centered,axis=1)
        xy=centered@x
        slopes[n-1:]=xy/sxx*6
        good=syy>1e-24
        scores=np.zeros(len(windows))
        scores[good]=(xy[good]**2)/(sxx*syy[good])
        scores[~np.isfinite(syy)]=np.nan
        r2[n-1:]=np.clip(scores,0,1)
    return pd.Series(slopes,index=series.index),pd.Series(r2,index=series.index)


def build_expanded(btc,ethbtc=None,bnb=None):
    btc=_prepare(btc,btc=True)
    out=build_features(btc,ethbtc,bnb)
    for c in NEW_FEATURES:out[c]=np.nan
    runs=contiguous_run_ids(btc.index,_valid_btc_prices(btc))
    for _,g in btc.groupby(runs,sort=False):
        ix=g.index; logc=np.log(g.close); r=logc.diff()
        for n in [6,42,180]:
            sl,r2=rolling_ols(logc,n);out.loc[ix,f'slope_{n}']=sl
            if n==42:out.loc[ix,'slope_r2_42']=r2
        out.loc[ix,'volume_trend_42']=rolling_ols(np.log1p(g.volume.where(g.volume.ge(0))),42)[0]
        out.loc[ix,'downside_vol_42']=np.sqrt(r.clip(upper=0).pow(2).rolling(42,min_periods=42).mean())
        e12=g.close.ewm(span=12,adjust=False,min_periods=12).mean()
        e26=g.close.ewm(span=26,adjust=False,min_periods=26).mean()
        macd=e12-e26;sig=macd.ewm(span=9,adjust=False,min_periods=9).mean()
        out.loc[ix,'macdhist_12_26_9_norm']=(macd-sig)/g.close
    out['slope_spread_42_180']=out.slope_42-out.slope_180
    out['vol_ratio_6_42']=out.rv_6/out.rv_42.where(out.rv_42.gt(0))
    out['vol_ratio_42_180']=out.rv_42/out.rv_180.where(out.rv_180.gt(0))
    if ethbtc is not None:
        eth=_prepare(ethbtc)
        re=_external_returns(eth)['r1'].reindex(out.index)
        pairs=pd.DataFrame({'btc':out.btc_r1,'eth_proxy':out.btc_r1+re})
        runs=contiguous_run_ids(out.index,pairs.notna().all(axis=1))
        for _,g in pairs.groupby(runs,sort=False):
            a=g.btc.rolling(180,min_periods=180)
            b=g.eth_proxy.rolling(180,min_periods=180)
            co=a.corr(g.eth_proxy).where(a.std().gt(0)&b.std().gt(0))
            out.loc[g.index,'btc_synth_eth_corr180']=co.clip(-1,1)
    out=out.replace([np.inf,-np.inf],np.nan)
    out.attrs.update(feature_spec_version='2.0',available_at='open_time + 4 hours',n_candidates=36)
    return out


def expanded_dictionary():
    rows=[]
    def add(n,f,formula,lookback,unit,notes='',source='BTCUSDT'):
        rows.append(dict(feature=n,family=f,source=source,formula=formula,lookback_bars=lookback,
                         warmup_bars=lookback,unit=unit,available_at='bar end',notes=notes))
    for n in [6,42,180]:
        add(f'slope_{n}','trend slope',f'6 * OLS slope of ln(C) on x=0..{n}; intercept included',n,'log price per day',
            f'{n+1} closes span exactly {n*4} hours; not raw-dollar slope; trailing window.')
    add('slope_r2_42','trend quality','OLS R2 of ln(C) on 0..42',42,'0 to 1',
        'Flat path=0 by convention; descriptive path linearity, not statistical significance.')
    add('slope_spread_42_180','trend change','slope_42 - slope_180',180,'log price per day',
        'Cross-horizon slope difference; NOT a temporal second derivative or forecast.')
    add('vol_ratio_6_42','relative risk','rv_6 / rv_42',42,'ratio','Zero denominator=missing.')
    add('vol_ratio_42_180','relative risk','rv_42 / rv_180',180,'ratio','Zero denominator=missing.')
    add('downside_vol_42','downside risk','sqrt(mean(min(r1,0)^2), last 42 returns)',42,'4h log-return RMS',
        'Zero target downside deviation; denominator includes all 42 returns, not just negative returns.')
    add('volume_trend_42','activity trend','6 * OLS slope of ln(1+base volume) on 0..42',42,'log1p volume per day')
    add('btc_synth_eth_corr180','cross crypto','corr(r_BTC, r_BTC + r_ETHBTC), trailing 180 contiguous pairs',180,'-1 to 1',
        'Synthetic ETHUSDT return proxy from BTCUSDT*ETHBTC, NOT separately downloaded ETHUSDT. Related source, not independent evidence.',
        'BTCUSDT + ETHBTC (synthetic ETHUSDT proxy)')
    add('macdhist_12_26_9_norm','momentum change','[EMA12(C)-EMA26(C)-EMA9(EMA12(C)-EMA26(C))] / C',33,'fraction',
        'First-close EMA seeds; min_periods 12/26/9; resets at gaps. Periods are 4h bars, not days.')
    return pd.concat([feature_dictionary(),pd.DataFrame(rows)],ignore_index=True)


def run_expanded_checks(btc,eth,bnb,full):
    tests=[]
    def check(name,condition,detail=''):
        tests.append({'test':name,'passed':bool(condition),'detail':detail})
        if not condition:raise AssertionError(name)
    old=build_features(btc,eth,bnb)
    check('original_25_definitions_unchanged',np.allclose(old,full[old.columns],equal_nan=True,atol=1e-11))
    n=1050;cut=btc.index[n-1]
    pref=build_expanded(btc.iloc[:n],eth.loc[:cut],bnb.loc[:cut])
    check('historical_prefix_invariance_all_36',np.allclose(pref,full.loc[pref.index],equal_nan=True,atol=1e-10))
    b=btc.iloc[:1500].copy();e=eth.loc[:b.index[-1]].copy();bn=bnb.loc[:b.index[-1]].copy()
    past=build_expanded(b,e,bn);boundary=b.index[1000]
    for x in (b,e,bn):
        hit=x.index>boundary
        for col in ['open','high','low','close']:x.loc[hit,col]*=3
        if 'volume' in x:x.loc[hit,'volume']*=5
    altered=build_expanded(b,e,bn)
    check('future_perturbation_leaves_history_unchanged',np.allclose(past.loc[:boundary],altered.loc[:boundary],equal_nan=True,atol=1e-10))
    last=btc.index[2500];segment=btc.loc[:last].iloc[-181:]
    # The source segment chosen must actually be uninterrupted.
    assert segment.index.to_series().diff().dropna().eq(pd.Timedelta('4h')).all()
    oracle=linregress(np.arange(181),np.log(segment.close))
    check('slope_180_matches_scipy_linregress',np.isclose(full.loc[last,'slope_180'],6*oracle.slope,atol=1e-12))
    xx=pd.Series(2+0.004*np.arange(240),index=pd.date_range('2020-01-01',periods=240,freq='4h',tz='UTC'))
    ss,rr=rolling_ols(xx,42)
    check('known_log_linear_slope',np.allclose(ss.dropna(),.024,atol=1e-12))
    check('known_log_linear_r2',np.allclose(rr.dropna(),1,atol=1e-12))
    fs,fr=rolling_ols(xx*0+3,42)
    check('flat_path_convention',np.allclose(fs.dropna(),0)&np.allclose(fr.dropna(),0))
    oracle_r=np.log(segment.close).diff().iloc[-42:]
    check('downside_RMS_formula',np.isclose(full.loc[last,'downside_vol_42'],np.sqrt(np.mean(np.minimum(oracle_r,0)**2))))
    check('volatility_ratio_formula',np.allclose(full.vol_ratio_6_42,full.rv_6/full.rv_42.where(full.rv_42.gt(0)),equal_nan=True))
    gap_btc=btc.iloc[:600].drop(btc.index[300]);gap=build_expanded(gap_btc,eth.loc[:gap_btc.index[-1]],bnb.loc[:gap_btc.index[-1]])
    after=gap.index>btc.index[300]
    for name,nwin in [('slope_6',6),('slope_42',42),('slope_180',180),('volume_trend_42',42)]:
        check('gap_reset_'+name,gap.loc[after,name].iloc[:nwin].isna().all())
    check('all_36_have_dictionary',list(expanded_dictionary().feature)==list(full.columns))
    check('no_infinite_candidates',not np.isinf(full.to_numpy()).any())
    check('r2_bounds',full.slope_r2_42.dropna().between(0,1).all())
    check('all_timestamps_UTC',str(full.index.tz)=='UTC')
    return tests
