"""Prepare, fit and score the frozen paired ordinary-fridge transfer study."""
import argparse
import os
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view as windows
paper=Path(__file__).resolve().parent
frozen=Path(os.environ["TRACEGAN_SOURCE"]).resolve()
sys.path.insert(0,str(frozen))
from tracegan.models.dae import DAE
out=Path(os.environ["TABLE_V_OUTPUT"]).resolve()
work=out/"field-v1"
work.mkdir(exist_ok=True,parents=True)
protocol=json.loads((paper/"scoring-protocol.json").read_text())
bank=Path(os.environ.get("TRACEGAN_WAVEFORM_BANK", paper.parent/"inputs"/"banks"/"revised-7.npz")).resolve()
spec={"bank":bank,"profile":paper/"profile.json"}
seeds=protocol["seeds"]
arms=["real","resampled","hlst"]
def digest(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def make_data(frame,length):
    valid=frame.valid.to_numpy() if "valid" in frame else np.ones(len(frame),bool)
    ids=np.flatnonzero(windows(valid,length).all(axis=1))
    x=windows(frame.mains.to_numpy(),length)[ids]
    y=windows(frame.fridge.to_numpy(),length)[ids]
    return x,y,ids
def xy(frame,length):
    x,y,idx=make_data(frame,length)
    if length==5:
        x=np.column_stack([x[:,-1],x[:,-1]-x[:,-2],x.mean(1)])
        y=y[:,-1]
    return x,y,idx
def inputs(length,role):
    xs=[]; ys=[]; names=[]
    for p in sorted(out.glob(role+"-*-minutes.csv.gz")):
        f=pd.read_csv(p)
        x,y,idx=xy(f,length)
        xs.append(x);ys.append(y)
        names.extend(p.name+"@"+t for t in f.timestamp_utc.iloc[idx])
    return np.concatenate(xs),np.concatenate(ys),np.array(names)
def verify_inputs():
    # New releases can carry the unchanged RC1 generator and DAE.
    for name,h in json.loads((paper/"implementation.json").read_text()).items():
        assert digest(frozen/name)==h,name
    for k in ["bank","profile"]: assert digest(spec[k])==protocol[k+"_sha256"]

def prepare():
    verify_inputs()
    for seed in seeds:
        dest=work/f"scenario-{seed}.csv"
        args=[sys.executable,"-I","-c","import sys;sys.path.insert(0,sys.argv.pop(1));from synth_gen_tool.household import main;main()",frozen,
              "--waveforms",Path(spec["bank"]).resolve(),"--profile",Path(spec["profile"]).resolve(),"--feeling-lucky","--appliances","fridge;washer;dryer;dishwasher","--seed",str(seed),"--duration-seconds",str(21*86400),"--start","2024-06-01T00:00:00","--utc-offset","-7","--step-seconds","60","--output",dest]
        subprocess.run(args,cwd=frozen,check=True,stdout=subprocess.DEVNULL)
    for length in [5,15]:
        x,y,ids=inputs(length,"train")
        np.save(work/f"base-{length}.npy",ids)
        np.save(work/f"validation-{length}.npy",inputs(length,"validation")[2])
        for seed in seeds:
            rng=np.random.default_rng(seed+length)
            n=len(x)
            np.savez(work/f"ids-{length}-{seed}.npz",real=rng.integers(n,size=n),hlst=rng.choice(30240-length+1,n,replace=False))
    output_files=list(work.glob("*.np*"))+list(work.glob("scenario-*.csv"))+list(work.glob("*.manifest.json"))+list(out.glob("*-minutes.csv.gz"))
    package_files=[paper/n for n in ["scoring-protocol.json","source-members.csv","test-cases.csv","audit_smartnial.py","study.py","prepare_inputs.py","enertalk-development-inputs.json","enertalk-members.json","profile.json","implementation.json"]]+list((paper/"masks").glob("*.csv"))
    hashes={"output/"+str(p.relative_to(out)):digest(p) for p in output_files}
    hashes.update({"package/"+str(p.relative_to(paper)):digest(p) for p in package_files})
    freeze=dict(protocol=protocol,source_sha256=hashes,K={str(l):len(inputs(l,"train")[0]) for l in [5,15]},training="All contiguous valid labelled contexts, stride 1. Base-only z scores, per-feature ridge or scalar DAE. Ridge alpha 1, nonnegative predictions. DAE 15-min topology, full-sequence MSE, Adam lr .001 batch 128, 400 updates per arm with replacement, paired initialization. Choose lowest centre-output clipped MAE on fixed real validation every 50 updates. Resample K real windows with replacement uniformly, synthetic K without replacement uniformly. No prevalence matching. Seed-specific 21-day guide-free RC1 scenario with four channels.",versions={"numpy":np.__version__,"torch":str(torch.__version__),"pandas":pd.__version__})
    (work/"training-freeze.json").write_text(json.dumps(freeze,indent=2))
def test_data():
    mod=importlib.util.spec_from_file_location("cohort",paper/"audit_smartnial.py")
    audit=importlib.util.module_from_spec(mod);mod.loader.exec_module(audit)
    raw=Path(os.environ["SMARTNIAL_ROOT"]).resolve()
    for row in pd.read_csv(paper/"source-members.csv",dtype={"crc32":str}).to_dict("records"):
        assert audit.verify_source(raw/row["archive_member"],row)["sha256"]==row["sha256"]
    for case in pd.read_csv(paper/"test-cases.csv",dtype={"home":str}).to_dict("records"):
        home=case["home"]; start=pd.Timestamp(case["start_utc"])
        paths=[raw/"raw"/f"building_{home}"/(n+".h5") for n in audit.CHANNELS]
        cells,masks,common_counts=audit.read_week(paths,home,start)
        saved=pd.DataFrame({k:v.astype(np.int8) for k,v in masks.items()})
        times=pd.date_range(start,periods=len(saved),freq="min")
        saved.insert(0,"minute_start_unix_s",times.as_unit("s").asi8)
        saved["all_four_observed_cells"]=common_counts
        regenerated=saved.to_csv(index=False,lineterminator="\n").encode()
        archived=(paper/"masks"/case["mask_file"]).read_bytes()
        assert hashlib.sha256(archived).hexdigest()==case["mask_sha256"], home
        assert regenerated==archived, home
        # Each meter minute averages its own observed cells; pair mask requires common support.
        def mean(a):
            n=np.isfinite(a).sum(1)
            return np.divide(np.nansum(a,axis=1),n,out=np.full(len(n),np.nan),where=n>0)
        site=mean(cells[0]);site[~masks["site"]]=np.nan
        target=mean(cells[1])
        for model,l,center in [("ridge",5,4),("dae",15,7)]:
            idx=np.flatnonzero(masks[model+"_fridge"])
            x=windows(site,l)[idx-center]
            assert np.isfinite(x).all() and len(x)==case[model+"_fridge"]
            if l==5:x=np.column_stack([x[:,-1],np.diff(x[:,-2:],axis=1)[:,0],x.mean(1)])
            yield model,home,x,target[idx],idx
def tensor(a):return torch.tensor(a,dtype=torch.float32)
def fit(l,x,y,vx,vy,real_x,real_y,seed):
    if l==5:
        mu=real_x.mean(0);sd=real_x.std(0).clip(1)
        z=(x-mu)/sd
        # Unpenalized intercept on the arm's training sample.
        zm=z.mean(0);ym=y.mean();cz=z-zm
        b=np.linalg.solve(cz.T@cz+np.eye(3),cz.T@(y-ym))
        return lambda a:np.maximum(0,((a-mu)/sd-zm)@b+ym),0
    mu,sd=real_x.mean(),max(1,real_x.std())
    ym,yd=real_y.mean(),max(1,real_y.std())
    torch.manual_seed(seed);net=DAE(15)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    rng=np.random.default_rng(seed)
    tx=tensor((x-mu)/sd)[:,:,None];ty=tensor((y-ym)/yd)[:,:,None]
    def predict(a):
        with torch.no_grad():
            return np.maximum(0,np.concatenate([net(chunk)[:,7,0].numpy() for chunk in tensor((a-mu)/sd)[:,:,None].split(512)])*yd+ym)
    best=np.inf
    for step in range(1,401):
        ids=rng.integers(len(tx),size=128)
        loss=(net(tx[ids])-ty[ids]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if step%50==0:
            mae=np.abs(predict(vx)-vy[:,7]).mean()
            if mae<best:
                best=mae; chosen=step; params={k:t.clone() for k,t in net.state_dict().items()}
    net.load_state_dict(params)
    return predict,chosen
def metrics(y,p):
    a=y>50;b=p>50
    tp=(a&b).sum();fp=(~a&b).sum();fn=(a&~b).sum()
    def ratio(n,d):return n/d if d else np.nan
    return dict(n=len(y),prevalence=a.mean(),tp=tp,fp=fp,fn=fn,mae=np.abs(p-y).mean(),precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),real_kWh=y.sum()/60000,pred_kWh=p.sum()/60000,error_kWh=(p-y).sum()/60000,abs_error_kWh=abs((p-y).sum())/60000)
def score():
    verify_inputs()
    freeze=json.loads((work/"training-freeze.json").read_text())
    roots={"output":out,"package":paper}
    for key,h in freeze["source_sha256"].items():
        location,p=key.split("/",1)
        assert digest(roots[location]/p)==h,key
    cases=list(test_data());rows=[];daily=[]
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for name,l in [("ridge",5),("dae",15)]:
        rx,ry,_=inputs(l,"train");vx,vy,_=inputs(l,"validation")
        for seed in seeds:
            sx,sy,_=xy(pd.read_csv(work/f"scenario-{seed}.csv"),l)
            ids=np.load(work/f"ids-{l}-{seed}.npz")
            for arm in arms+["median","51 W"]:
                x,y=rx,ry
                if arm!="real" and arm in arms:
                    ex,ey=(rx,ry) if arm=="resampled" else (sx,sy)
                    ii=ids["real" if arm=="resampled" else "hlst"]
                    x=np.concatenate([rx,ex[ii]]);y=np.concatenate([ry,ey[ii]])
                if arm in arms: pred,step=fit(l,x,y,vx,vy,rx,ry,seed)
                else:
                    value=np.median(ry if l==5 else ry[:,7]) if arm=="median" else 51
                    pred=lambda a:np.full(len(a),value);step=0
                for kind,home,xx,yy,idx in cases:
                    if kind!=name:continue
                    pp=pred(xx);key=dict(model=name,home=home,seed=seed,arm=arm,step=step)
                    rows.append(key|metrics(yy,pp))
                    for day in range(7):
                        mask=idx//1440==day
                        if mask.any():daily.append(key|dict(day=day)|metrics(yy[mask],pp[mask]))
    df=pd.DataFrame(rows);df.to_csv(work/"house-seed.csv",index=False)
    pd.DataFrame(daily).to_csv(work/"day-scores.csv",index=False)
    wide=df.pivot(index=["model","home","seed"],columns="arm",values=["mae","f1","error_kWh","abs_error_kWh"])
    paired=pd.concat({arm:wide.xs("hlst",level=1,axis=1)-wide.xs(arm,level=1,axis=1) for arm in ["resampled","real"]},axis=1)
    paired.to_csv(work/"paired.csv")
    print(paired.groupby(level=["model","home"]).mean().round(3))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["prepare","score"])
    {"prepare":prepare,"score":score}[parser.parse_args().stage]()
