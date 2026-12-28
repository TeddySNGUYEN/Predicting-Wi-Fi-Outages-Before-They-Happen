"""Whole-run manifest-verified I/O, causal features and retrospective evaluation episodes."""
import hashlib,json
from collections import Counter
from dataclasses import dataclass
import numpy as np
import pandas as pd
from config import *
from generate_runs_v4 import audit, sha, load, check_manifest

def inventory(splits, strict=True, deep=True):
    rows=load(ROOT/"run_manifest.csv"); pilots=load(ROOT/"pilot_manifest.csv")
    assert sha(ROOT/"run_manifest.csv")== (ROOT/"manifest.sha256").read_text().split()[0]
    check_manifest(rows,pilots)
    if SMOKE:
        # Pilot-only integration exercise; never real training or published metrics.
        assignment={"PILOT-1001":"train","PILOT-1002":"train","PILOT-1003":"validation","PILOT-1005":"validation","PILOT-1004":"test"}
        rows=[dict(r, analysis_split=assignment[r["run_id"]]) for r in pilots]
    else:
        rows=[dict(r, analysis_split=r["split"]) for r in rows]
    found=[]; missing=[]; versions=set()
    for r in rows:
        if r["analysis_split"] not in splits: continue
        p=DATA/r["split"]/(r["run_id"]+".csv")
        m=p.with_suffix(".receipt.json")
        if not p.exists() or not m.exists():
            missing.append(r["run_id"]); continue
        receipt=json.loads(m.read_text())
        expected={k:v for k,v in r.items() if k!="analysis_split"}
        if receipt["manifest_row"]!=expected or sha(p)!=receipt["csv_sha256"]:
            raise ValueError(f"Receipt mismatch: {p}")
        if deep and audit(p,expected)!=receipt["audit"]:
            raise ValueError(f"Audit mismatch: {p}")
        versions.add((receipt["source_sha256"],receipt["binary_sha256"]))
        found.append(dict(r,path=str(p),**receipt["audit"],csv_sha256=receipt["csv_sha256"],source_sha256=receipt["source_sha256"],binary_sha256=receipt["binary_sha256"]))
    if len(versions)>1: raise ValueError("Mixed source/binary versions")
    if strict and missing: raise RuntimeError(f"{len(missing)} required runs missing: {missing[:8]}")
    return found,missing

def fingerprint(rows):
    return hashlib.sha256(json.dumps(sorted([(r["run_id"],r["csv_sha256"],r["source_sha256"],r["binary_sha256"]) for r in rows]),sort_keys=True).encode()).hexdigest()

@dataclass
class Link:
    key:str
    run:str
    split:str
    mechanism:str
    layout:str
    o:np.ndarray
    c:np.ndarray
    ap:np.ndarray
    tod:np.ndarray
    raw:np.ndarray
    onsets:np.ndarray
    first_missed:np.ndarray
    elig:np.ndarray
    target:np.ndarray
    first_target:np.ndarray

def episodes(raw,missed):
    ix=np.flatnonzero(raw)
    merged=raw.copy()
    for q in np.flatnonzero((np.diff(ix)>1)&(np.diff(ix)<=MERGE)):
        merged[ix[q]+1:ix[q+1]]=True
    onset=np.flatnonzero(merged & ~np.r_[False,merged[:-1]])
    return onset,missed[onset]

def targets(raw,onsets):
    n=len(raw); t=np.arange(n)
    eligible=(t>=WINDOW-1)&(t+H<n)&~raw
    idx=np.searchsorted(onsets,t+L)
    jj=np.searchsorted(onsets,t+1)
    padded=np.r_[onsets,n+H+1]
    any_t=(padded[idx]<=t+H)&eligible
    first=(padded[jj]>=t+L)&(padded[jj]<=t+H)&eligible
    return eligible,any_t,first

def logit(v):
    v=np.clip(v,1e-3,1-1e-3);return np.log(v/(1-v))

def make_link(g,r,sta):
    raw=g.outage_observed.to_numpy(bool)
    onset,first=episodes(raw,g.first_missed_probe_s.to_numpy(float))
    eligible,y,yf=targets(raw,onset)
    loss=g.loss_ratio.to_numpy(float).copy();loss[g.probe_tx.to_numpy()==0]=np.nan
    rtt=g.rtt_mean_ms.to_numpy(float).copy();rtt[g.probe_rx.to_numpy()==0]=np.nan
    jitter=pd.Series(rtt).rolling(WINDOW,min_periods=3).std().to_numpy()
    arr=lambda k:g[k].to_numpy(float)
    o=np.column_stack([logit(loss),np.log1p(rtt),np.log1p(jitter),arr("downlink_rssi_dbm"),arr("downlink_sinr_db"),
        np.log1p(arr("ap_frames_rx")),logit(arr("retry_ratio")),arr("phy_rate_mbps"),
        np.log1p(arr("rate_downshifts")),logit(arr("busy_ratio"))])
    ap=np.column_stack([arr("ap_uplink_rssi_dbm"),arr("ap_uplink_sinr_db"),np.log1p(arr("ap_uplink_frames_rx"))])
    tod=arr("time_of_day_s"); q=np.floor(tod/60)*60
    c=np.column_stack([np.sin(2*np.pi*q/86400),np.cos(2*np.pi*q/86400)]+[arr(k) for k in CTX[2:]])
    assert np.isfinite(c).all() and not np.isinf(o).any() and not np.isinf(ap).any()
    return Link(f'{r["run_id"]}:{sta}',r["run_id"],r["analysis_split"],r["mechanism"],r["layout"],o.astype("float32"),c.astype("float32"),ap.astype("float32"),tod,raw,onset,first,eligible,y,yf)

def links(rows):
    out=[]
    for r in rows:
        df=pd.read_csv(r["path"],low_memory=False)
        for sta,g in df.groupby("station_id",sort=True):out.append(make_link(g,r,sta))
    return out

def summary(links):
    return pd.DataFrame([dict(run=x.run,link=x.key,split=x.split,mechanism=x.mechanism,layout=x.layout,rows=len(x.raw),
      episodes=len(x.onsets),eligible=int(x.elig.sum()),target_positive=int(x.target.sum()),first_passage_disagreement=int((x.target!=x.first_target).sum()),
      missing_dl=float(np.isnan(x.o[:,3]).mean()),missing_ul=float(np.isnan(x.ap[:,0]).mean())) for x in links])

def scale_pair(arrays):
    a=np.concatenate(arrays).astype(float)
    mu=np.nanmean(a,axis=0); sd=np.nanstd(a,axis=0)
    return np.nan_to_num(mu,nan=0.),np.where(np.isfinite(sd)&(sd>1e-8),sd,1.)

def fit_scale(train):
    return dict(o=scale_pair([x.o for x in train]),c=scale_pair([x.c for x in train]),ap=scale_pair([x.ap for x in train]))

def scaled(x,sc):
    return tuple((a-sc[k][0])/sc[k][1] for k,a in [("o",x.o),("c",x.c),("ap",x.ap)])

def window(z):
    # mean/min/current-minus-oldest/std; trailing windows only, all missingness explicitly handled.
    a=pd.DataFrame(z)
    return np.column_stack([a.rolling(WINDOW,min_periods=WINDOW).mean(),a.rolling(WINDOW,min_periods=WINDOW).min(),
        a-a.shift(WINDOW-1),a.rolling(WINDOW,min_periods=WINDOW).std(ddof=0)]).astype("float32")

def features(x,sc,mode="station"):
    o,c,ap=scaled(x,sc)
    if mode=="station": z=np.c_[np.nan_to_num(o,nan=0.),np.isnan(o[:,[3,1,6]])]
    elif mode=="ap": z=np.c_[np.nan_to_num(ap,nan=0.),np.isnan(ap)]
    else: raise ValueError(mode)
    return np.c_[window(z),c].astype("float32")

def rule_scores(x,sc):
    o,_,_=scaled(x,sc)
    # missing radio signal is a separate loss-of-observability cue, not fake dBm.
    inst=np.maximum(np.where(np.isnan(o[:,3]),2.,-o[:,3]),np.nan_to_num(o[:,0],nan=0.))
    thr=pd.Series(inst).rolling(3,min_periods=3).min().to_numpy()
    sinr=pd.Series(np.where(np.isnan(o[:,4]),-2.,o[:,4]))
    rt=pd.Series(o[:,6]).ffill().fillna(0)
    ew=-(sinr.ewm(alpha=.3,adjust=False).mean()-sinr.ewm(alpha=.03,adjust=False).mean())+(rt.ewm(alpha=.3,adjust=False).mean()-rt.ewm(alpha=.03,adjust=False).mean())
    return np.c_[thr,ew].astype("float32")
