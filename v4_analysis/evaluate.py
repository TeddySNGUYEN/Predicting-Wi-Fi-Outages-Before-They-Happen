"""Event matching, threshold calibration, paired cluster bootstrap; no model fitting."""
import numpy as np
import pandas as pd
from config import *
def alarms(score,th,elig):
    ix=np.flatnonzero(elig & np.isfinite(score) & (score>=th))
    out=[]; i=0
    while i<len(ix):
        t=ix[i];out.append(t);i=np.searchsorted(ix,t+H)
    return np.asarray(out,dtype=int)
def match(link,score,th):
    aa=alarms(score,th,link.elig)
    used=np.zeros(len(link.onsets),bool); leads=[];eff=[]
    for a in aa:
        lo=np.searchsorted(link.onsets,a+L);hi=np.searchsorted(link.onsets,a+H,side="right")
        for j in range(lo,hi):
            if not used[j]:
                used[j]=True;leads.append(link.onsets[j]-a)
                eff.append(link.first_missed[j]-(a+1.));break
    return dict(run=link.run,link=link.key,mechanism=link.mechanism,layout=link.layout,events=len(used),tp=sum(used),fp=len(aa)-sum(used),
      days=len(score)/86400,eligible_days=link.elig.sum()/86400,leads=leads,effective=eff)
def pooled(rows):
    tp=sum(r["tp"] for r in rows);fp=sum(r["fp"] for r in rows);ev=sum(r["events"] for r in rows)
    days=sum(r["days"] for r in rows); ed=sum(r["eligible_days"] for r in rows)
    med=lambda k: float(np.median([v for r in rows for v in r[k]])) if tp else np.nan
    return dict(tp=int(tp),fp=int(fp),events=int(ev),precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/ev if ev else np.nan,
      event_f1=2*tp/(tp+fp+ev) if ev else np.nan,fa_per_link_day=fp/days if days else np.nan,
      fa_per_eligible_link_day=fp/ed if ed else np.nan,link_days=days,eligible_link_days=ed,median_lead_s=med("leads"),median_effective_lead_s=med("effective"))
def assess(links,scores,th):
    assert len(links)==len(scores)
    return [match(x,s,th) for x,s in zip(links,scores)]
def select(links,scores,budget=None):
    vals=np.concatenate([s[x.elig & np.isfinite(s)] for x,s in zip(links,scores)])
    if not len(vals):raise ValueError("No finite validation scores")
    n=24 if SMOKE else 80
    ths=np.unique(np.r_[np.quantile(vals,np.r_[np.linspace(0,.98,n),1-np.logspace(-2,-5,n//2)]),np.linspace(vals.min(),vals.max(),n),np.inf])
    best=None;ties=[]
    for th in ths:
        m=pooled(assess(links,scores,th))
        if budget is not None and m["fa_per_link_day"]>budget:continue
        key=(m["event_f1"],-m["fa_per_link_day"],m["recall"]) if budget is None else (m["recall"],m["event_f1"],-m["fa_per_link_day"])
        if best is None or key>best:best=key;ties=[(float(th),m)]
        elif key==best:ties.append((float(th),m))
    return ties[len(ties)//2]
def bootstrap(allrows,n=N_BOOT,seed=SEED,reference="Hybrid"):
    names=list(allrows); ids=sorted({r["run"] for r in allrows[names[0]]})
    buckets={k:{i:[r for r in rows if r["run"]==i] for i in ids} for k,rows in allrows.items()}
    pos=[i for i in ids if sum(r["events"] for r in buckets[names[0]][i])>0]; neg=[i for i in ids if i not in pos]
    rng=np.random.default_rng(seed); out=[]
    for b in range(n):
        selected=list(rng.choice(pos,len(pos),replace=True)) if pos else []
        if neg:selected+=list(rng.choice(neg,len(neg),replace=True))
        for k in names:
            m=pooled([r for i in selected for r in buckets[k][i]])
            out.append(dict(replicate=b,model=k,**m))
    d=pd.DataFrame(out)
    ref=d[d.model==reference].set_index("replicate").event_f1
    d["delta_vs_hybrid"]=d.event_f1-d.replicate.map(ref)
    return d
