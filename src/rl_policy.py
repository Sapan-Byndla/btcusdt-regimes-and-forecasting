"""Binary spot/cash fitted Q-iteration with a known position-switching cost."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from rl_signals import STATE, STEP, SEED

FEE_BP=5.0
GAMMA=.90
ITERATIONS=8
RULES=['Fitted Q','Forecast entry/exit','Fixed forecast threshold','Buy and hold','Cash']


def penalty(cost_bp):
    return -10000*np.log1p(-cost_bp/10000)


def fit_policy(states, returns, cutoff, depth):
    # Each fill and following open must already be observed before the training cutoff.
    idx=states.index
    eligible=(idx+STEP<cutoff) & (idx+STEP).isin(idx) & returns.reindex(idx).notna().to_numpy()
    current=idx[eligible]
    x=states.loc[current,STATE].to_numpy()
    xn=states.loc[current+STEP,STATE].to_numpy()
    r=returns.loc[current].to_numpy()
    # H_a(x) excludes today's known fee. Q(x,p,a) = H_a(x) - fee*abs(a-p).
    # The difference of the two Bellman equations reduces exactly to this scalar target.
    # Both possible positions are covered on each price-taker transition.
    k=penalty(FEE_BP)
    future=np.zeros(len(current))
    for _ in range(ITERATIONS):
        target=r+GAMMA*np.clip(future,-k,k)
        estimator=ExtraTreesRegressor(n_estimators=48,max_depth=depth,min_samples_leaf=120,
                                     max_features=1.,n_jobs=1,random_state=SEED)
        estimator.fit(x,target)
        future=estimator.predict(xn)
    trees=[]
    for base in estimator.estimators_:
        t=base.tree_
        trees.append({'left':t.children_left.tolist(),'right':t.children_right.tolist(),
                      'feature':t.feature.tolist(),'cut':t.threshold.tolist(),'value':t.value[:,0,0].tolist()})
    policy=dict(depth=int(depth),gamma=GAMMA,iterations=ITERATIONS,one_way_bp=FEE_BP,trees=trees,
                state=STATE,train_transitions=len(current),cutoff=cutoff.isoformat(),
                last_training_payoff=(current+STEP).max().isoformat(),
                threshold_bp=float(states.loc[idx<cutoff,'lightgbm_bp'].abs().quantile(.90)))
    np.testing.assert_allclose(advantage(x[:128],policy),estimator.predict(x[:128]),atol=1e-8)
    return policy


def advantage(x, policy):
    """Evaluate the readable frozen tree ensemble using the same float precision as sklearn."""
    x=np.asarray(x,dtype=np.float32)
    output=np.zeros(len(x))
    for tree in policy['trees']:
        left,right,feature,cut,value=[np.asarray(tree[k]) for k in ['left','right','feature','cut','value']]
        nodes=np.zeros(len(x),dtype=int)
        for _ in range(policy['depth']):
            rows=np.flatnonzero(left[nodes]>=0)
            n=nodes[rows]
            nodes[rows]=np.where(x[rows,feature[n]].astype(float)<=cut[n],left[n],right[n])
        output+=value[nodes]
    return output/len(policy['trees'])


def recommendations(states,policy):
    a=advantage(states[STATE].to_numpy(),policy)
    f=states.lightgbm_bp.to_numpy()
    cost=penalty(policy['one_way_bp'])
    level=policy['threshold_bp']
    signals=pd.DataFrame(index=states.index)
    signals['advantage_bp']=a
    signals['forecast_bp']=f
    signals['entry_threshold_bp']=level
    for p in [0,1]:
        signals['Fitted Q'+str(p)]=a>cost if p==0 else a>=-cost
        signals['Forecast entry/exit'+str(p)]=f>=level if p==0 else f>0
        signals['Fixed forecast threshold'+str(p)]=f>=level
        signals['Buy and hold'+str(p)]=True
        signals['Cash'+str(p)]=False
    return signals


def replay(signals,returns,name,cost_bp=FEE_BP):
    if signals.empty or not signals.index.to_series().diff().iloc[1:].eq(STEP).all():
        raise ValueError('Scored portfolios require a contiguous interval.')
    options=signals[[name+'0',name+'1']].to_numpy(dtype=int)
    pos=np.empty(len(signals),dtype=int)
    held=0
    for i,row in enumerate(options):
        held=row[held]
        pos[i]=held
    previous=np.r_[0,pos[:-1]]
    changes=np.abs(pos-previous)
    # Charge terminal sale exactly once, including a final-interval entry and exit.
    changes[-1]+=pos[-1]
    gross=pos*returns.loc[signals.index].to_numpy()
    assert np.isfinite(gross).all()
    net=gross-penalty(cost_bp)*changes
    equity=np.exp(np.cumsum(net)/10000)
    dd=equity/np.maximum.accumulate(np.r_[1.,equity])[1:]-1
    ledger=pd.DataFrame(dict(position=pos,sides=changes,gross_log_bp=gross,net_log_bp=net,
                             equity=equity,drawdown=dd),index=signals.index)
    stats=dict(strategy=name,bars=len(net),net_return_pct=100*(equity[-1]-1),
               max_drawdown_pct=-100*dd.min(),exposure_pct=100*pos.mean(),
               turnover_x=int(changes.sum()),round_trips=int(changes.sum()//2))
    return ledger,stats
