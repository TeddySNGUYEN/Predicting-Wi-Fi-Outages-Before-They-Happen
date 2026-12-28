"""Fixed lightweight configurations. Optional libraries required in full mode."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import *
from data import scaled,features,rule_scores
from hmm import CAHMM,HAVE_NUMBA

def sample(links):
    y=np.concatenate([x.target for x in links]); ok=np.concatenate([x.elig for x in links])
    p=np.flatnonzero(ok&y);n=np.flatnonzero(ok&~y)
    if not len(p) or not len(n):raise ValueError("Both classes required")
    rng=np.random.default_rng(SEED);n=rng.choice(n,min(len(n),2000 if SMOKE else NEG_CAP),replace=False)
    return rng.permutation(np.r_[p,n]),y
def sample_features(xs,ix,fn):
    # Build only selected training rows across links; avoid a full multi-GB matrix.
    bounds=np.r_[0,np.cumsum([len(x.raw) for x in xs])]
    out=None
    for i,x in enumerate(xs):
        pos=np.flatnonzero((ix>=bounds[i])&(ix<bounds[i+1]))
        if not len(pos):continue
        F=fn(i,x)
        if out is None:out=np.empty((len(ix),F.shape[1]),dtype=np.float32)
        out[pos]=F[ix[pos]-bounds[i]]
    if out is None:raise ValueError("No selected training rows")
    return out
def rf():
    return RandomForestClassifier(n_estimators=12 if SMOKE else RF_TREES,min_samples_leaf=5,class_weight="balanced_subsample",random_state=SEED,n_jobs=1)
def lr():
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced",random_state=SEED))
def fit_tab(train,sc):
    ix,y=sample(train); X=sample_features(train,ix,lambda i,x:features(x,sc))
    out={"Logistic regression":lr().fit(X,y[ix]),"Random forest":rf().fit(X,y[ix])}
    ap=sample_features(train,ix,lambda i,x:features(x,sc,"ap"))
    out["Uplink-only RF + context"]=rf().fit(ap,y[ix])
    try:
        from xgboost import XGBClassifier
    except ImportError:
        if not SMOKE: raise RuntimeError("Install xgboost before formal baseline fitting")
    else:
        out["XGBoost"]=XGBClassifier(n_estimators=15 if SMOKE else 150,max_depth=4,learning_rate=.08,subsample=.8,colsample_bytree=.8,
          scale_pos_weight=float((~y[ix]).sum()/y[ix].sum()),eval_metric="logloss",n_jobs=1,random_state=SEED).fit(X,y[ix])
    return out

def seqs(xs,sc):
    return [(o,c,x.raw.astype("int8")) for x in xs for o,c,_ in [scaled(x,sc)]]
def fit_hmms(xs,sc):
    if not SMOKE and not HAVE_NUMBA:raise RuntimeError("Install numba for full HMM fitting")
    sq=seqs(xs,sc); c=np.concatenate([s[1] for s in sq])
    cu,inv=np.unique(np.round(c,6),axis=0,return_inverse=True)
    ids=np.split(inv.reshape(-1),np.cumsum([len(s[0]) for s in sq])[:-1])
    variants={"HMM":(False,False,True),"CA-HMM-E":(False,True,True),
      "CA-HMM-T":(True,False,True),"CA-HMM":(True,True,True),"CA-HMM-U":(True,True,False)}
    out={}
    for k,(t,e,l) in variants.items():
        print("Fitting",k,flush=True)
        out[k]=CAHMM(K=4,ctx_trans=t,ctx_emis=e,use_labels=l,lam=10.,seed=SEED,name=k).fit(sq,ids,cu,max_iter=1 if SMOKE else 20,n_restarts=1)
    return out

def risk_features(x,sc,m):
    o,c,_=scaled(x,sc); b=m.filter(o,c);n=len(b)
    if not m.ctx_trans:
        A=m.transitions(c[:1])[0]; A[-1]=0;A[-1,-1]=1
        risk=b@(np.linalg.matrix_power(A,H)-np.linalg.matrix_power(A,L-1))[:,-1]
    else:
        mass=b.copy();prev=None
        # Construct time/task deterministically; never take future context rows.
        for k in range(1,H+1):
            tod=(x.tod+k)%86400; q=np.floor(tod/60)*60
            cm=c.copy()
            for i,raw in [(0,np.sin(2*np.pi*q/86400)),(1,np.cos(2*np.pi*q/86400)),(5,((tod>=3600)&(tod<10800)).astype(float))]:
                cm[:,i]=(raw-sc["c"][0][i])/sc["c"][1][i]
            A=m.transitions(cm);A[:,-1,:]=0;A[:,-1,-1]=1
            mass=np.einsum("tk,tkj->tj",mass,A)
            if k==L-1:prev=mass[:,-1].copy()
        risk=mass[:,-1]-prev
    risk=np.clip(risk,0.,1.)
    lag=b[np.maximum(np.arange(n)-10,0)]
    sev=b@np.arange(m.K);sl=lag@np.arange(m.K)
    last=np.maximum.accumulate(np.where(b[:,0]>.5,np.arange(n),-1))
    F=np.c_[np.log(np.clip(risk,1e-6,1)),b[:,:-1],b[:,:-1]-lag[:,:-1],sev,sev-sl,np.log1p(np.minimum(np.arange(n)-last,600))]
    return risk,F.astype("float32")
def predict(m,F,x):
    s=np.full(len(x.raw),np.nan); s[x.elig]=m.predict_proba(F[x.elig])[:,1];return s
def baseline_scores(xs,sc,tab):
    out={"Threshold rule":[],"EWMA":[]}
    out.update({k:[] for k in tab})
    for x in xs:
        r=rule_scores(x,sc);out["Threshold rule"].append(r[:,0]);out["EWMA"].append(r[:,1])
        f=features(x,sc)
        for k,m in tab.items():out[k].append(predict(m,features(x,sc,"ap") if k=="Uplink-only RF + context" else f,x))
    return out
def latent_arrays(xs,sc,m):
    return [risk_features(x,sc,m) for x in xs]
def fit_heads(train,sc,hmms):
    ix,y=sample(train);heads={};cache={}
    for k,m in hmms.items():
        a=latent_arrays(train,sc,m)
        heads[k]=lr().fit(sample_features(train,ix,lambda i,x:a[i][1]),y[ix]);cache[k]=a
    return heads,cache
def latent_scores(xs,sc,hmms,heads):
    out={};cache={}
    for k,m in hmms.items():
        a=latent_arrays(xs,sc,m);cache[k]=a
        out[k+" first passage"]=[r for r,_ in a]
        out[k+" risk head"]=[predict(heads[k],f,x) for x,(_,f) in zip(xs,a)]
    return out,cache
def fusion_features(x,sc,latent,variant):
    w=features(x,sc);r=rule_scores(x,sc); h=latent[1]
    if variant=="Hybrid":return np.c_[w,h,r]
    if variant=="RF + beliefs":return np.c_[w,h]
    if variant=="RF + rules":return np.c_[w,r]
    if variant=="RF without context":return w[:,:-len(CTX)]
    raise ValueError(variant)
def fit_fusion(train,sc,latent):
    ix,y=sample(train);out={}
    for k in ["Hybrid","RF + beliefs","RF + rules","RF without context"]:
        F=sample_features(train,ix,lambda i,x:fusion_features(x,sc,latent[i],k))
        out[k]=rf().fit(F,y[ix]);del F
    return out
def fusion_scores(xs,sc,latent,models):
    return {k:[predict(m,fusion_features(x,sc,z,k),x) for x,z in zip(xs,latent)] for k,m in models.items()}
