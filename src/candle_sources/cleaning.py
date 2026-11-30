"""Reproduce the uploaded cleaning decisions and complete source validation."""
from pathlib import Path
import numpy as np
import pandas as pd
from .common import BAR, START, END, NUMERIC, RENAME, read_bars, validate_bars, gap_table, write_json, sha256

def clean_and_validate(root):
    root = Path(root)
    out = root/'work'/'results'/'01_cleaning'
    out.mkdir(parents=True, exist_ok=True)
    (root/'work'/'data'/'historical').mkdir(parents=True, exist_ok=True)
    raw_path = root/'data'/'raw'/'kaggle'/'btc_4h_data_2018_to_2025.csv'
    raw = pd.read_csv(raw_path).rename(columns=RENAME)
    raw['source_row'] = np.arange(len(raw))
    for c in ['open_time','close_time']:
        raw[c] = pd.to_datetime(raw[c].astype('string').str.strip(), format='mixed', utc=True, errors='coerce')
    for c in NUMERIC: raw[c] = pd.to_numeric(raw[c],errors='coerce')
    official = read_bars(root/'data'/'raw'/'binance'/'BTCUSDT_4h.csv')
    official = official.loc[START:END]
    validate_bars(official,'BTCUSDT official')

    # Reproduce the already documented narrow repair, with publisher confirmation.
    bad = raw['open_time'].dt.strftime('%Y-%m-%d').eq('2018-07-06') & raw['high'].gt(20000)
    removed = raw.loc[bad].copy()
    for _, row in removed.iterrows():
        peers = raw.loc[raw['open_time'].eq(row.open_time) & ~bad]
        assert len(peers)==1, 'Known corruption must have one retained timestamp peer'
        pub = official.loc[row.open_time]
        assert np.allclose(peers[['open','high','low','close']].iloc[0].to_numpy(float),pub[['open','high','low','close']].to_numpy(float),rtol=1e-10,atol=1e-8), 'Retained peer not supported by official archive'
    frame = raw.loc[~bad].copy()
    frame['timestamp_inferred'] = False
    missing = frame['open_time'].isna()
    if missing.sum():
        if missing.sum()!=1 or not missing.iloc[-1]:
            raise ValueError('Only the single documented final timestamp may be inferred')
        idx = frame.index[missing][0]
        timestamp = frame.loc[frame.index<idx,'open_time'].dropna().max()+BAR
        assert timestamp in official.index, 'Inferred bar missing from official reference'
        fields = ['open','high','low','close','volume']
        assert np.allclose(frame.loc[idx,fields].to_numpy(float),official.loc[timestamp,fields].to_numpy(float),rtol=1e-10,atol=1e-8), 'Inferred bar values differ from publisher'
        frame.loc[idx,'open_time'] = timestamp
        frame.loc[idx,'close_time'] = timestamp+BAR-pd.Timedelta(milliseconds=1)
        frame.loc[idx,'timestamp_inferred'] = True
    frame = frame.sort_values('open_time').set_index('open_time')
    if frame.index.min()<START or frame.index.max()>END:
        raise ValueError('Downloaded source coverage differs from the approved fixed cutoff')
    frame['bar_end'] = frame.index+BAR
    frame['available_at'] = frame['bar_end']
    frame['source_close_time'] = frame['close_time']
    frame['time_difference_hours'] = pd.Series(frame.index,index=frame.index).diff().dt.total_seconds()/3600
    summary = validate_bars(frame,'BTCUSDT cleaned')
    gaps = gap_table(frame.index)
    # Numeric tolerance protects against CSV representation noise, not market differences.
    overlap = frame.index.intersection(official.index)
    comparisons=[]; mismatch_rows=[]
    for c in NUMERIC:
        left=frame.loc[overlap,c].to_numpy(float); right=official.loc[overlap,c].to_numpy(float)
        close=np.isclose(left,right,rtol=1e-10,atol=1e-8,equal_nan=False)
        comparisons.append({'field':c,'compared_rows':len(overlap),'mismatched_rows':int((~close).sum()),'max_absolute_difference':float(np.max(np.abs(left-right)))})
        for i in np.flatnonzero(~close): mismatch_rows.append({'open_time':overlap[i],'field':c,'project_value':left[i],'official_value':right[i]})
    pd.DataFrame(comparisons).to_csv(out/'source_comparison.csv',index=False)
    pd.DataFrame(mismatch_rows,columns=['open_time','field','project_value','official_value']).to_csv(out/'source_mismatches.csv',index=False)
    # Preserve raw close timestamps; bar_end is normalized and conservative for availability.
    close_diff = frame.loc[overlap,'source_close_time'].ne(official.loc[overlap,'close_time'])
    close_report = pd.DataFrame({'project_close_time':frame.loc[overlap[close_diff],'source_close_time'],'official_close_time':official.loc[overlap[close_diff],'close_time']})
    close_report.to_csv(out/'close_timestamp_differences.csv')
    grid = pd.date_range(START,END,freq='4h')
    missing_project=grid.difference(frame.index)
    missing_reference=grid.difference(official.index)
    pd.DataFrame({'missing_open_time':missing_project,'present_in_official':missing_project.isin(official.index)}).to_csv(out/'missing_candles.csv',index=False)
    gaps.to_csv(out/'gap_report.csv',index=False)
    removed.to_csv(out/'removed_corrupt_records.csv',index=False)
    summary.update({'raw_rows':len(raw),'removed_corrupt_rows':len(removed),'inferred_timestamps':int(frame.timestamp_inferred.sum()),'raw_sha256':sha256(raw_path),'official_rows':len(official),'overlap_rows':len(overlap),'numeric_mismatch_cells_before_reconciliation':len(mismatch_rows),'project_only_rows':len(frame.index.difference(official.index)),'official_only_rows':len(official.index.difference(frame.index)),'missing_project_bars_found_in_official':int(missing_project.isin(official.index).sum()),'official_missing_bars':len(missing_reference),'close_timestamp_differences':int(close_diff.sum()),'timestamp_policy':'UTC bar opens; complete candle available at open + 4h; original close times preserved','source_policy':'Original Kaggle raw input and documented repairs preserved; explicitly reconcile activity fields to checksummed publisher reference. Historical cause of differences unknown.','comparison_tolerance':'rtol=1e-10; atol=1e-8 for all numeric fields'})
    write_json(out/'summary.json',summary)
    allowed={'volume','quote_volume','trades','taker_buy_base','taker_buy_quote'}
    if any(m['field'] not in allowed for m in mismatch_rows) or len(frame.index.difference(official.index)):
        raise ValueError('Unresolved price/timestamp discrepancy: inspect outputs/01_cleaning before continuing')
    # Preserve the exact documented cleaning reproduction before source reconciliation.
    frame.to_csv(root/'work'/'data'/'historical'/'BTCUSDT_4H_Cleaned_Reproduced.csv')
    frame['source_reconciled']=False
    for m in mismatch_rows:
        frame.at[m['open_time'],m['field']]=m['official_value']
        frame.at[m['open_time'],'source_reconciled']=True
    reconciliation=pd.DataFrame(mismatch_rows,columns=['open_time','field','project_value','official_value'])
    reconciliation['decision']='Use checksummed official Binance value; preserve original in reproduced CSV'
    reconciliation.to_csv(out/'source_reconciliation.csv',index=False)
    after=[]
    for c in NUMERIC:
        valid=np.isclose(frame.loc[overlap,c].to_numpy(float),official.loc[overlap,c].to_numpy(float),rtol=1e-10,atol=1e-8)
        after.append({'field':c,'compared_rows':len(overlap),'mismatched_rows':int((~valid).sum())})
    assert sum(x['mismatched_rows'] for x in after)==0
    validate_bars(frame,'BTCUSDT reconciled')
    pd.DataFrame(after).to_csv(out/'source_comparison_after_reconciliation.csv',index=False)
    summary['reconciled_activity_rows']=int(frame.source_reconciled.sum())
    summary['reconciled_activity_cells']=len(mismatch_rows)
    summary['numeric_mismatch_cells_after_reconciliation']=0
    write_json(out/'summary.json',summary)
    target=root/'work'/'data'/'historical'/'BTCUSDT_4H_Cleaned.csv'
    temp=target.with_suffix('.csv.tmp');frame.to_csv(temp);temp.replace(target)
    return frame, summary, pd.DataFrame(comparisons), gaps

def clean_external(root, symbol):
    """Preserve native-grid candles and audit genuine off-grid publisher rows.

    Do not snap off-grid timestamps or redistribute their activity into 4h bars.
    Their values remain in the raw source and exclusion ledger.
    """
    root=Path(root);out=root/'work'/'results'/'03_external_eda';out.mkdir(parents=True,exist_ok=True)
    raw=read_bars(root/'data'/'raw'/'binance'/f'{symbol}_4h.csv')
    assert raw.index.is_unique and raw.index.notna().all()
    on_grid=raw.index==raw.index.floor('4h')
    excluded=raw.loc[~on_grid].copy()
    excluded['exclusion_reason']='Publisher bar does not open on the native 00/04/08/12/16/20 UTC grid; no snapping or synthetic resampling'
    excluded.to_csv(out/f'{symbol}_off_grid_exclusions.csv')
    clean=raw.loc[on_grid].copy()
    clean['bar_end']=clean.index+BAR;clean['available_at']=clean['bar_end']
    summary=validate_bars(clean,symbol)
    summary.update({'raw_source_rows':len(raw),'off_grid_rows_excluded':len(excluded),'off_grid_zero_volume_rows':int(excluded.volume.eq(0).sum()),'policy':'Retain original raw source; exclude off-grid opens from native4h model; leave resulting gaps missing'})
    gap_table(clean.index).to_csv(out/f'{symbol}_gap_report.csv',index=False)
    write_json(out/f'{symbol}_cleaning_summary.json',summary)
    target=root/'work'/'data'/'historical'/f'{symbol}_4H_Cleaned.csv'
    temp=target.with_suffix('.csv.tmp');clean.to_csv(temp);temp.replace(target)
    return clean,summary
