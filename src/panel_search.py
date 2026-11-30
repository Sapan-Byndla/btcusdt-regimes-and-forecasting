"""Full-history panel search for three BTCUSDT clusters. Run from any directory."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from itertools import combinations
import json
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from numpy.lib.stride_tricks import sliding_window_view
from joblib import Parallel, delayed

ROOT=Path(__file__).resolve().parents[1]/'work'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
SEED=4719
rng=np.random.default_rng(SEED)
bars=pd.read_csv(ROOT/'data/BTCUSDT_4H_extended.csv.gz',index_col='open_time',parse_dates=True)
raw=pd.read_csv(ROOT/'data/candidate_features.csv.gz',index_col=0,parse_dates=True)
raw=raw.reindex(bars.index+pd.Timedelta(hours=4))
raw.index=bars.index
names=list(raw.columns)
median=raw.median()
iqr=raw.quantile(.75)-raw.quantile(.25)
assert (iqr>0).all()
scaled=((raw-median)/iqr).to_numpy()
# Missing raw values have the historical median after standardization.
z=np.nan_to_num(scaled,nan=0.).astype('float32')
full=np.isfinite(scaled)
breaks=bars.index.to_series().diff().ne(pd.Timedelta('4h')).to_numpy()
segments=np.cumsum(breaks)
starts=np.maximum.accumulate(np.where(breaks,np.arange(len(bars)),0))
axes=['btc_r42','rv_42']
official=raw[axes].notna().all(axis=1).to_numpy()
chart=((raw[axes]-median[axes])/iqr[axes]).to_numpy()
chartrows=np.flatnonzero(official)
corr=raw.corr().abs()
C=corr.to_numpy()
n=len(bars)
def group(size):
    return '1–3' if size<4 else '4–9' if size<10 else '10' if size==10 else '11+'
def price_axes():
    """Short contiguous histories use available returns only on the chart."""
    x=raw.btc_r42.copy()
    v=raw.rv_42.copy()
    for _,g in bars.groupby(segments):
        ret=np.log(g.close).diff()
        ret.iloc[0]=np.log(g.close.iloc[0]/g.open.iloc[0])
        part=g.index[~official[bars.index.get_indexer(g.index)]]
        x.loc[part]=np.log(g.loc[part,'close']/g.open.iloc[0])
        shortvol=ret.expanding(2).std()
        shortvol.iloc[0]=np.log(g.high.iloc[0]/g.low.iloc[0])/np.sqrt(4*np.log(2))
        v.loc[part]=shortvol.loc[part]
    return x,v
def input_panel(rows,features,window,approx=False):
    ix=np.asarray([names.index(f) for f in features])
    rows=np.asarray(rows)
    if window==1:
        return np.ascontiguousarray(z[np.ix_(rows,ix)]),full[np.ix_(rows,ix)].all(axis=1)
    offsets=np.arange(-window+1,1)
    idx=rows[:,None]+offsets
    real=idx>=starts[rows,None]
    ix0=np.maximum(idx,starts[rows,None])
    # A missing pre-segment position gets the full-history feature median (scaled zero).
    buf=z[ix0[:,:,None],ix[None,None,:]].transpose(0,2,1).copy()
    buf*=real[:,None,:]
    complete=real.all(axis=1)&full[ix0[:,:,None],ix[None,None,:]].all(axis=(1,2))
    buf.sort(axis=2)
    if approx:
        q=np.unique(np.floor((np.arange(5)+.5)*window/5).astype(int))
        buf=buf[:,:,q]
    return np.ascontiguousarray(buf.reshape(len(rows),-1)),complete
def fit(x,m,quick=False):
    if m!='W1':
        model=KMeans(n_clusters=3,n_init=2 if quick else 6,random_state=SEED,
                     max_iter=35 if quick else 300,tol=1e-4 if quick else 1e-6).fit(x)
        return model.cluster_centers_
    # Multiple median-barycenter Lloyd starts. Retain minimum L1 loss.
    gen=np.random.default_rng(SEED)
    best=np.inf
    for rep in range(2 if quick else 4):
        centers=x[gen.choice(len(x),3,replace=False)].copy()
        previous=None
        for i in range(12 if quick else 150):
            dist=cdist(x,centers,'cityblock')
            y=dist.argmin(axis=1)
            if previous is not None and np.array_equal(y,previous):break
            if len(np.unique(y))!=3:break
            centers=np.stack([np.median(x[y==j],axis=0) for j in range(3)])
            previous=y
        dist=cdist(x,centers,'cityblock')
        if np.unique(dist.argmin(1)).size==3 and dist.min(axis=1).sum()<best:
            best=dist.min(axis=1).sum(); winner=centers.copy()
    if not np.isfinite(best): raise ValueError('Empty clusters in all starts')
    return winner
def assign(x,centers,m):
    return cdist(x,centers,'cityblock' if m=='W1' else 'sqeuclidean').argmin(axis=1)
def sil_sums(sums,labels,sizes):
    rows=np.arange(len(labels))
    a=sums[rows,labels]/np.maximum(sizes[labels]-1,1)
    b=sums/sizes
    b[rows,labels]=np.inf
    b=b.min(axis=1)
    out=np.divide(b-a,np.maximum(a,b),out=np.zeros_like(a),where=np.maximum(a,b)>0)
    out[sizes[labels]==1]=0
    return out
def screen_sil(D,y):
    if np.unique(y).size!=3: return -1.
    member=np.eye(3)[y]
    return sil_sums(D@member,y,member.sum(0)).mean()
def generate():
    pool=set()
    def add(f):
        a=tuple(sorted(f))
        if not a or (len(a)>1 and max(C[i,j] for i,j in combinations(a,2))>.50):return
        pool.add(a)
    for i in range(len(names)):add([i])
    for a in combinations(range(len(names)),2):add(a)
    strong=[('btc_r42','rv_42'),('btc_r42','range_vol_42'),('range_position_42','downside_vol_42'),
            ('slope_6','bbwidth_42'),('btc_r1',),('down_variance_share_42','bbwidth_42'),
            ('slope_42','range_vol_42'),('btc_r42','downside_vol_42'),('rv_42','range_position_42')]
    for size in [3,4,5,6,7,8,9,10,11,12,14,16]:
        for it in range(230 if size in [10,11,12] else 95):
            start=[] if it%3==0 else [names.index(f) for f in strong[it%len(strong)]]
            if len(start)>1 and C[start[0],start[1]]>.5:continue
            for j in rng.permutation(len(names)):
                if j not in start and all(C[j,h]<=.5 for h in start):start.append(int(j))
                if len(start)==size:break
            if len(start)==size:add(start)
    return [tuple(names[i] for i in a) for a in sorted(pool)]
def screen():
    corr.to_csv(OUT/'absolute_pearson.csv')
    panels=generate()
    fitrows=rng.choice(n,360,replace=False)
    evalrows=rng.choice(np.setdiff1d(chartrows,fitrows),420,replace=False)
    D=cdist(chart[evalrows],chart[evalrows])
    def one_window(window):
        methods=['KMeans'] if window==1 else ['W1','W2']
        X,_=input_panel(np.r_[fitrows,evalrows],names,window,True)
        arr=X.reshape(len(X),len(names),-1)
        rec=[]
        for fs in panels:
            ix=[names.index(k) for k in fs]
            x=np.ascontiguousarray(arr[:,ix,:].reshape(len(arr),-1))
            for m in methods:
                try:
                    centers=fit(x[:len(fitrows)],m,True)
                    ys=assign(x[len(fitrows):],centers,m)
                    s=screen_sil(D,ys)
                except ValueError:s=-1.
                rec.append((m,window,group(len(fs)),'|'.join(fs),s))
        return rec
    batches=Parallel(n_jobs=2)(delayed(one_window)(w) for w in [1,6,18,42])
    result=pd.DataFrame(sum(batches,[]),columns=['method','window','band','features','screen_score'])
    result.to_csv(OUT/'screen.csv.gz',index=False)
    print('Screened',len(result),'configurations',flush=True)
def fit_finalists():
    screen=pd.read_csv(OUT/'screen.csv.gz')
    best=screen.sort_values('screen_score',ascending=False).groupby(['method','band']).head(3)
    # Include return-only and prior winning panels as reference challengers.
    extra=[('W2',42,{'btc_r1'}),('KMeans',1,{'btc_r42','range_vol_42'}),
           ('KMeans',1,set(axes)),('W1',18,{'range_position_42','downside_vol_42'}),
           ('W2',18,{'bbwidth_42','slope_6'})]
    for m,w,fs in extra:
        hit=screen[(screen.method==m)&(screen.window==w)&screen.features.map(lambda x:set(x.split('|'))==fs)]
        best=pd.concat([best,hit])
    best=best.drop_duplicates(['method','window','features']).reset_index(drop=True)
    def one(r):
        fs=r.features.split('|'); x,ok=input_panel(np.arange(n),fs,r.window)
        centers=fit(x,r.method)
        y=assign(x,centers,r.method)
        assert np.unique(y).size==3
        order=np.argsort([chart[(y==j)&official,0].mean() for j in range(3)])
        centers=centers[order]; y=np.argsort(order)[y]
        return y,ok,centers
    fitted=Parallel(n_jobs=2)(delayed(one)(r) for r in best.itertuples())
    labels=np.column_stack([x[0] for x in fitted])
    # All-pairs exact chart silhouette. Reuse each distance block for all label sets.
    common=chart[chartrows]
    L=labels[chartrows]; M=np.eye(3)[L].reshape(len(L),-1)
    sizes=M.sum(0).reshape(-1,3)
    scores=np.zeros(len(best))
    for i in range(0,len(L),256):
        sl=slice(i,i+256)
        totals=(cdist(common[sl],common)@M).reshape(-1,len(best),3)
        for j in range(len(best)):
            scores[j]+=sil_sums(totals[:,j],L[sl,j],sizes[j]).sum()
    best['chart_silhouette']=scores/len(L)
    best['n_features']=best.features.str.count(r'\|')+1
    best['fit_candles']=n;best['chart_score_candles']=len(L)
    best.to_csv(OUT/'full_fit_finalists.csv',index=False)
    wins=best.sort_values('chart_silhouette',ascending=False).groupby(['method','band']).head(1).copy()
    wins['id']=['M%02d'%i for i in range(1,len(wins)+1)]
    xx,vv=price_axes()
    assignments=bars[['open','high','low','close','volume']].copy()
    assignments['close_utc']=bars.index+pd.Timedelta('4h')
    assignments['return_42_or_partial']=xx
    assignments['vol_42_or_partial']=vv
    assignments['full_chart_history']=official
    model_store={}; summary=[]
    for i,r in wins.iterrows():
        y,ok,centers=fitted[i]
        fs=r.features.split('|');x,_=input_panel(np.arange(n),fs,r.window)
        assignments[r.id]=np.array(['R','Gray','B'])[y]
        assignments[r.id+'_complete']=ok
        model_store[r.id]=centers
        wins.loc[i,'complete_inputs']=ok.sum()
        wins.loc[i,'max_abs_r']=max((corr.loc[a,b] for a,b in combinations(fs,2)),default=0.)
        wins.loc[i,'native_silhouette']=native_silhouette(x,y,r.method)
        for j,color in enumerate(['R','Gray','B']):
            mask=y==j
            vals=raw.loc[mask,fs].median()
            summary.append(dict(id=r.id,color=color,n=int(mask.sum()),full_inputs=int((mask&ok).sum()),
                                median_complete_7d_log_return=raw.loc[mask,'btc_r42'].median(),
                                median_complete_42bar_volatility=raw.loc[mask,'rv_42'].median(),
                                **{'median_'+f:v for f,v in vals.items()}))
        print(r.id,r.method,len(fs),r.window,round(r.chart_silhouette,4),round(wins.loc[i,'native_silhouette'],4),flush=True)
    pd.DataFrame(summary).to_csv(OUT/'cluster_medians.csv',index=False)
    np.savez_compressed(OUT/'centers.npz',**model_store)
    wins.to_csv(OUT/'models.csv',index=False)
    assignments.to_csv(OUT/'assignments.csv',index_label='open_utc')
    pd.DataFrame({'median':median,'iqr':iqr}).to_csv(OUT/'scaling.csv',index_label='feature')
    missing=pd.date_range(bars.index.min(),bars.index.max(),freq='4h').difference(bars.index)
    pd.DataFrame({'missing_open_utc':missing}).to_csv(OUT/'missing_timestamps.csv',index=False)
def native_silhouette(x,y,method):
    """Exact mean Euclidean (KMeans/W2) or L1 (W1) pointwise silhouette."""
    sizes=np.bincount(y,minlength=3)
    if method=='W1':
        # Sum |u-v| over each cluster by sorted coordinate and prefix sums.
        sums=np.zeros((len(y),3))
        for j in range(3):
            for d in range(x.shape[1]):
                v=x[:,d].astype(float); t=np.sort(v[y==j]); pre=np.r_[0.,np.cumsum(t)]
                k=np.searchsorted(t,v); sums[:,j]+=v*k-pre[k]+pre[-1]-pre[k]-v*(len(t)-k)
        return sil_sums(sums,y,sizes).mean()
    x=np.ascontiguousarray(x,dtype=float)
    norm=np.einsum('ij,ij->i',x,x)
    member=np.eye(3)[y]
    scores=0.
    for i in range(0,len(y),256):
        start=np.arange(i,min(len(y),i+256))
        d=norm[start,None]+norm[None,:]-2*(x[start]@x.T)
        np.maximum(d,0,out=d);np.sqrt(d,out=d)
        d[np.arange(len(start)),start]=0
        scores+=sil_sums(d@member,y[start],sizes).sum()
    return scores/len(y)
if __name__=='__main__':
    import sys
    if '--skip-screen' not in sys.argv:screen()
    fit_finalists()
