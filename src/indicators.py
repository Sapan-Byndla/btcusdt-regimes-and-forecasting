"""Construct trailing BTC features on a regular 4h grid with timestamped gaps."""
from pathlib import Path
import numpy as np
import pandas as pd

from feature_engine.features_v2 import build_expanded

def engineer(bars, ethbtc=None, bnb=None):
    old=build_expanded(bars,ethbtc,bnb)
    b=bars.asfreq('4h')
    c,h,l,v=b.close,b.high,b.low,b.volume
    r=np.log(c).diff()
    new={}
    descriptions={}
    def add(name,values,description):
        new[name]=values
        descriptions[name]=description
    def z(x):
        history=x.shift().rolling(42)
        return (x-history.mean())/history.std().replace(0,np.nan)
    w=r.rolling(42)
    add('range_vol_42',np.sqrt(np.log(h/l).pow(2).rolling(42).mean()/(4*np.log(2))),'Parkinson volatility from high–low ranges over 42 bars')
    floor=l.rolling(42).min()
    add('range_position_42',(c-floor)/(h.rolling(42).max()-floor),'Close within the trailing 42-bar high–low range')
    add('return_q10_42',w.quantile(.1),'10th percentile of the last 42 BTC log returns')
    add('return_q90_42',w.quantile(.9),'90th percentile of the last 42 BTC log returns')
    add('up_share_42',r.gt(0).where(r.notna()).rolling(42).mean(),'Fraction of positive returns in the last 42 bars')
    add('return_skew_42',w.skew(),'Skewness of the last 42 returns')
    add('return_kurt_42',w.kurt(),'Excess kurtosis of the last 42 returns')
    add('return_acf1_42',w.corr(r.shift()),'Correlation of returns with the prior return over 42 pairs')
    add('down_variance_share_42',r.clip(upper=0).pow(2).rolling(42).sum()/r.pow(2).rolling(42).sum(),'Share of squared returns from negative bars over 42 bars')
    add('vol_of_vol_42',r.rolling(6).std().rolling(42).std(),'Dispersion of six-bar volatility over 42 bars')
    add('leverage_corr_42',r.abs().rolling(42).corr(r.shift()),'Correlation of absolute returns with prior signed returns over 42 pairs')
    add('trade_size_z42',z(np.log(b.quote_volume/b.trades)),'Log mean trade size in USDT versus its prior 42-bar distribution')
    add('volume_absret_corr42',np.log1p(v).rolling(42).corr(r.abs()),'42-bar correlation of log volume with absolute return')
    add('flow_balance_42',(2*b.taker_buy_base-v).rolling(42).sum()/v.rolling(42).sum(),'Net aggressive buy volume divided by total volume over 42 bars')
    add('illiquidity_z42',z(np.log1p(1e9*r.abs()/b.quote_volume)),'Standardized log price impact proxy from absolute return per USDT traded')
    add('range_ratio_6_42',np.log(h/l).rolling(6).mean()/np.log(h/l).rolling(42).mean(),'Mean log high–low range over 6 bars relative to 42 bars')
    result=old.join(pd.DataFrame(new,index=b.index)).replace([np.inf,-np.inf],np.nan)
    result.index=result.index.as_unit('ns')+pd.Timedelta(hours=4)
    result.index.name='close_utc'
    return result
