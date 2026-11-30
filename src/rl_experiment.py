"""Chronological training, evaluation and final freeze for notebook 07."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from rl_signals import STATE, PANEL, STEP, utc, raw_features, fit_stack, score_stack, write_stack
from rl_policy import FEE_BP, RULES, fit_policy, recommendations, replay

PAPER_START=utc('2026-11-25')
FREEZE=utc('2026-11-24 04:00')
TEST_WINDOWS=[('2025',utc('2025'),utc('2026')),('Jan–Jul 2026',utc('2026'),utc('2026-08-01')),
              ('Aug–Nov 2026',utc('2026-08-01'),FREEZE)]


def read_market(root):
    bars=pd.read_csv(root/'work/data/candles.csv',index_col='open_time',parse_dates=True)
    features=pd.read_csv(root/'work/data/features.csv.gz',index_col=0,parse_dates=True)
    models=pd.read_csv(root/'work/results/models.csv')
    assert models.set_index('id').loc['M07','features'].split('|')==PANEL
    assert bars.index.max()+STEP==FREEZE
    raw=raw_features(features,bars)
    # At decision time t the just-finished bar is known. The fill is O[t] and
    # the new position earns the log return to O[t+4h]. No close substitutes.
    opens=bars.open.reindex(raw.index)
    returns=10000*np.log(opens.shift(-1)/opens)
    return bars,raw,returns


def historical_states(raw,bars):
    cutoffs=[utc(str(y)) for y in range(2019,2027)]+[utc('2026-08-01'),FREEZE]
    blocks=[]
    audits=[]
    for start,end in zip(cutoffs,cutoffs[1:]):
        history=raw.loc[raw.index<end]
        stack,booster=fit_stack(history,bars,start)
        states=score_stack(history,stack,booster)
        block=states.loc[(states.index>=start)&(states.index<end)].copy()
        block['stack_fit_utc']=start
        assert pd.Timestamp(stack['last_supervised_label'])<block.index.min()
        assert pd.Timestamp(stack['last_feature_fit'])<start
        blocks.append(block)
        audits.append({k:stack[k] for k in ['cutoff','last_feature_fit','last_supervised_label','n_regime','n_supervised']}
                      | {'first_decision':block.index.min(),'end_exclusive':end,'n_states':len(block)})
    return pd.concat(blocks).sort_index(),pd.DataFrame(audits)


def window_signals(states, returns, start, end, policy):
    ix=states.index
    part=states.loc[(ix>=start)&(ix+STEP<=end)&returns.reindex(ix).notna().to_numpy()]
    return recommendations(part,policy)


def validate(states,returns):
    results=[]
    for year in [2023,2024]:
        start,end=utc(str(year)),utc(str(year+1))
        for depth in [2,3]:
            policy=fit_policy(states,returns,start,depth)
            signals=window_signals(states,returns,start,end,policy)
            ledger,stats=replay(signals,returns,'Fitted Q')
            results.append(dict(year=year,depth=depth,net_log_bp=ledger.net_log_bp.sum(),**stats))
    grid=pd.DataFrame(results)
    ranking=grid.groupby('depth').net_log_bp.sum().sort_index().sort_values(ascending=False,kind='stable')
    return grid,int(ranking.index[0])


def historical_test(states,returns,depth):
    blocks=[]
    metrics=[]
    audits=[]
    for label,start,end in TEST_WINDOWS:
        policy=fit_policy(states,returns,start,depth)
        sig=window_signals(states,returns,start,end,policy)
        blocks.append(sig)
        audits.append(dict(period=label,policy_fit=start,first_fill=sig.index[0],
                           last_exit=sig.index[-1]+STEP,last_training_payoff=policy['last_training_payoff'],
                           transitions=policy['train_transitions'],threshold_bp=policy['threshold_bp']))
        for rule in RULES:
            _,stat=replay(sig,returns,rule)
            metrics.append(dict(period=label,**stat))
    all_signals=pd.concat(blocks)
    ledgers=[]
    sweep=[]
    for rule in RULES:
        ledger,stat=replay(all_signals,returns,rule)
        metrics.append(dict(period='Combined',**stat))
        ledgers.append(ledger.assign(strategy=rule))
        for cost in [0,2.5,5,10]:
            _,m=replay(all_signals,returns,rule,cost)
            sweep.append(dict(one_way_bp=cost,**m))
    combined=pd.concat(ledgers).rename_axis('fill_utc')
    return pd.DataFrame(metrics),combined,all_signals,pd.DataFrame(sweep),pd.DataFrame(audits)


def paired_interval(ledgers):
    data=ledgers.pivot(columns='strategy',values='net_log_bp')
    rng=np.random.default_rng(4719)
    result=[]
    n=len(data); block=42
    for rule in ['Forecast entry/exit','Fixed forecast threshold','Buy and hold','Cash']:
        delta=(data['Fitted Q']-data[rule]).to_numpy()
        indices=(rng.integers(n,size=(2000,(n+block-1)//block,1))+np.arange(block))%n
        sampled=delta[indices.reshape(2000,-1)[:,:n]].mean(axis=1)
        lo,hi=np.quantile(sampled,[.025,.975])
        result.append(dict(comparator=rule,mean_difference_bp_per_bar=delta.mean(),low_95=lo,high_95=hi))
    return pd.DataFrame(result)


def write_frozen(root,out,raw,bars,states,returns,depth):
    frozen=out/'frozen'
    frozen.mkdir(exist_ok=True)
    stack,booster=fit_stack(raw,bars,FREEZE)
    policy=fit_policy(states,returns,FREEZE,depth)
    write_stack(frozen,stack,booster)
    (frozen/'policy.json').write_text(json.dumps(policy,indent=1))
    spec=dict(symbol='BTCUSDT',interval='4h',snapshot_close_utc=FREEZE.isoformat(),
              prospective_first_fill_utc=PAPER_START.isoformat(),initial_position='cash',
              execution='Next open to following open',one_way_cost_bp=FEE_BP,
              fee_bp=4,slippage_bp=1,as_of_last_open_utc=bars.index[-1].isoformat(),
              state_columns=STATE+['prior_position'],validation_depth=depth,
              strict_before_training_payoff=policy['last_training_payoff'],
              frozen_model_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(frozen.iterdir()) if p.name in ['policy.json','lightgbm.txt','signal_models.json']})
    (frozen/'protocol.json').write_text(json.dumps(spec,indent=2))
    return spec
