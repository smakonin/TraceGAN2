"""Score the locked matched-guide study. Run after generate.py."""
from pathlib import Path
import json, sys, itertools
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
freeze=out/'freeze'
sys.path.insert(0,str(freeze))
import freeze_guides as reader
p=json.loads((freeze/'protocol.json').read_text())
channels=list(reader.APPLIANCES)
threshold=np.array([p['activity_threshold_W'][c] for c in channels])
tables={k:[] for k in ['case','hours','appliance','switch','ledger']}
def summarize_switches(frame,valid,meta):
    watts=frame[channels].to_numpy()
    active=watts>threshold
    edges=np.diff(active.astype(int),axis=0)
    dw=np.diff(watts,axis=0)
    switched=edges!=0
    count=switched.sum(axis=1)
    delta=np.where(switched,dw,0)
    mixed=(edges.max(axis=1)>0)&(edges.min(axis=1)<0)
    denominator=np.abs(delta).sum(axis=1)
    cancellation=1-np.abs(delta.sum(axis=1))/np.where(denominator,denominator,np.nan)
    near=np.zeros(len(count),bool)
    near_any=np.zeros(len(count),bool)
    for a,b in itertools.combinations(range(4),2):
        x,y=np.abs(dw[:,a]),np.abs(dw[:,b])
        near_any|=switched[:,a]&switched[:,b]&(abs(x-y)<=np.maximum(25,.2*np.maximum(x,y)))
        near|=(edges[:,a]*edges[:,b]<0)&(abs(x-y)<=np.maximum(25,.2*np.maximum(x,y)))
    pairs=valid[1:]&valid[:-1]
    boundary=np.arange(1,len(active))%60==0
    for label,mask in [('all',pairs),('boundary',pairs&boundary),('within',pairs&~boundary)]:
        any_switch=mask&(count>0)
        row=dict(meta,scope=label,pairs=mask.sum(),any_switch=any_switch.sum())
        for name,indicator in [('concurrent',active[1:].sum(axis=1)>=2),('coincident',count>=2),('all_on',((edges>0).sum(1)>=2)&~mixed),('all_off',((edges<0).sum(1)>=2)&~mixed),('mixed',mixed),('near_equal_any',near_any),('near_equal_opposite',near)]:
            row[name]=(mask&indicator).sum()
            row[name+'_rate']=indicator[mask].mean()
            row[name+'_given_switch']=indicator[any_switch].mean() if any_switch.any() else np.nan
        row['mean_mixed_cancellation']=np.mean(cancellation[mask&mixed]) if (mask&mixed).any() else np.nan
        tables['switch'].append(row)

for case in pd.read_csv(freeze/'test-cases.csv',dtype={'home':str}).itertuples():
    folder=freeze/case.case
    masks=pd.read_csv(folder/'minute-masks.csv')
    hours=pd.read_csv(folder/'hour-support.csv')
    guide=pd.read_csv(folder/'hourly-guide.csv')
    times=pd.to_datetime(masks.minute_start_unix_s,unit='s',utc=True)
    hourtime=pd.to_datetime(guide.timestamp,utc=True)
    assert np.array_equal(times.iloc[::60],hourtime)
    assert np.all(np.diff(masks.minute_start_unix_s)==60)
    site=masks.site.to_numpy(bool)
    ref=pd.DataFrame()
    for c in ['site',*channels]:
        cells=reader.observed_cells(Path(p['source_root']),case.home,c,pd.Timestamp(case.start_utc))
        counts=np.isfinite(cells).sum(1)
        ref['mains' if c=='site' else c]=np.nansum(cells,axis=1)/np.where(counts,counts,np.nan)
    flat=pd.DataFrame({'timestamp':times,'mains':np.repeat(guide.energy_kWh.to_numpy()*1000,60)})
    dest=out/case.case
    flat.to_csv(dest/'flat-guide.csv',index=False)
    runs=[('measured',0,ref),('flat_guide',0,flat)]
    for arm,seed in itertools.product(['hlst','measured_reuse'],[7,17,27]):
        path=dest/arm/str(seed)
        trace=pd.read_csv(path/'trace.csv')
        assert np.array_equal(pd.to_datetime(trace.timestamp,utc=True),times)
        events=pd.read_csv(path/'trace.events.csv')
        for (ch,status),grp in events.groupby(['channel','status']):
            tables['ledger'].append(dict(home=case.home,case=case.case,arm=arm,seed=seed,channel=ch,status=status,events=len(grp),proposed_kWh=grp.proposed_kWh.sum(),delivered_kWh=grp.delivered_kWh.sum(),lost_nonzero_seconds=grp.lost_nonzero_seconds.sum()))
        runs.append((arm,seed,trace))
    for arm,seed,frame in runs:
        meta=dict(home=case.home,case=case.case,arm=arm,seed=seed)
        w=frame.mains.to_numpy()
        reference=np.where(site,ref.mains,np.nan).reshape(-1,60)
        scored=np.where(site,w,np.nan).reshape(-1,60)
        maximum=np.nanmax(scored,axis=1)
        excess=maximum-guide.energy_kWh.to_numpy()*1000
        error=abs(maximum-np.nanmax(reference,axis=1))
        closure=w.reshape(-1,60).sum(1)/60000-guide.energy_kWh if arm!='measured' else np.full(168,np.nan)
        if arm!='measured':assert np.max(abs(closure))<=1e-8
        for i,h in hours.iterrows():
            tables['hours'].append(dict(meta,timestamp=h.timestamp,minutes=h.eligible_site_minutes,primary=h.primary_peak_hour,complete=h.complete_peak_hour,peak_W=maximum[i],peak_excess_W=excess[i],abs_error_W=error[i],closure_kWh=closure[i]))
        primary=hours.primary_peak_hour.to_numpy(bool)
        complete=hours.complete_peak_hour.to_numpy(bool)
        row=dict(meta,peak_mae_W=error[primary].mean(),complete_mae_W=error[complete].mean(),peak_excess_W=excess[primary].mean(),primary_hours=primary.sum(),complete_hours=complete.sum())
        for scope,b in [('boundary',True),('within',False)]:
            ok=site[:-1]&site[1:]&((np.arange(1,len(w))%60==0)==b)
            row[scope+'_pairs']=ok.sum()
            row[scope+'_mean_abs_ramp_W']=np.abs(np.diff(w)[ok]).mean()
        if 'background' in frame:row['residual_share']=frame.background.sum()/w.sum()
        tables['case'].append(row)
        if arm=='flat_guide':continue
        summarize_switches(frame,masks.all_four.to_numpy(bool),meta)
        for c,t in zip(channels,threshold):
            eligible=masks[c].to_numpy(bool)
            x=frame[c].to_numpy()
            assert np.isfinite(x[eligible]).all()
            active=x>t
            adjacent=eligible[1:]&eligible[:-1]
            starts=(adjacent&active[1:]&~active[:-1]).sum()
            tables['appliance'].append(dict(meta,channel=c,minutes=eligible.sum(),kWh=x[eligible].sum()/60000,active_minutes=active[eligible].sum(),adjacent_pairs=adjacent.sum(),starts=starts,starts_per_1000_pairs=1000*starts/adjacent.sum()))
for name,rows in tables.items():
    df=pd.DataFrame(rows)
    df.to_csv(out/(name+'.csv'),index=False)
    if name in ['hours','ledger']:continue
    keys=['arm']+(['scope'] if name=='switch' else ['channel'] if name=='appliance' else [])
    week=df.drop(columns='seed').groupby(keys+['home','case']).mean(numeric_only=True)
    home=week.groupby(keys+['home']).mean()
    for level,data in [('week',week),('home',home),('equal-home',home.groupby(keys).mean())]:
        data.to_csv(out/(name+'-'+level+'.csv'))
