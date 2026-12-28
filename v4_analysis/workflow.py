"""Notebook stage entry points. Full test is inaccessible until explicit freeze."""
import hashlib,json,os,time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from config import *
from data import *
from models import *
from temporal import *
from evaluate import *

def save(obj,name):
    p=OUT/name
    tmp=p.with_suffix(".partial")
    joblib.dump(obj,tmp,compress=3);tmp.replace(p)
def read(name):return joblib.load(OUT/name)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def code_digest():
    return hashlib.sha256("".join(digest(ROOT/n) for n in ["config.py","data.py","evaluate.py","hmm.py","models.py","temporal.py","workflow.py","generate_runs_v4.py","run_manifest.csv"]).encode()).hexdigest()
def check_not_frozen():
    if (OUT/"freeze.json").exists():raise RuntimeError("Frozen output directory: do not refit. Preserve it and use a separate revision.")
def dev(strict=True,deep=False):
    r,missing=inventory(["train","validation"],strict=strict,deep=deep)
    if not r:raise RuntimeError("No verified development data")
    return r,missing
def stage1():
    r,missing=dev(strict=False,deep=True)
    df=pd.DataFrame(r);df.to_csv(OUT/"development_run_audit.csv",index=False)
    print(df.groupby(["analysis_split","mechanism"]).agg(runs=("run_id","count"),rows=("rows","sum"),raw_onsets=("onsets","sum")))
    print("Missing development runs:",len(missing));return df
def stage2():
    check_not_frozen();r,_=dev(strict=False,deep=False);xs=links(r)
    report=summary(xs);report.to_csv(OUT/"development_link_audit.csv",index=False)
    print(report.groupby("split")[["rows","episodes","eligible","target_positive","first_passage_disagreement"]].sum())
    print("Diagnostic only; fit requires complete development data.")
    return report
def load_dev():
    r,_=dev(strict=True,deep=True);xs=links(r)
    train=[x for x in xs if x.split=="train"];va=[x for x in xs if x.split=="validation"]
    if not train or not va or not sum(len(x.onsets) for x in va):raise RuntimeError("Need both partitions and validation events")
    return r,train,va
def checked(name,r):
    a=read(name)
    if a["data_hash"]!=fingerprint(r) or a["code_hash"]!=code_digest():raise RuntimeError("Stale development artifact")
    return a
def stage3():
    check_not_frozen();r,tr,va=load_dev();sc=fit_scale(tr)
    t=time.monotonic();tab=fit_tab(tr,sc);g=fit_gru(tr,sc)
    print("Baseline fit seconds",time.monotonic()-t)
    save(dict(data_hash=fingerprint(r),code_hash=code_digest(),scale=sc,tab=tab,gru=g),"baselines.joblib")
def stage4():
    check_not_frozen();r,tr,va=load_dev();a=checked("baselines.joblib",r);sc=a["scale"]
    hmms=fit_hmms(tr,sc);heads,tcache=fit_heads(tr,sc,hmms)
    vs,vcache=latent_scores(va,sc,hmms,heads)
    rows=[]
    for k in ["CA-HMM-E","CA-HMM-T","CA-HMM"]:
        th,m=select(va,vs[k+" risk head"]);rows.append(dict(variant=k,threshold=th,**m))
    sel=pd.DataFrame(rows).sort_values(["event_f1","fa_per_link_day","variant"],ascending=[False,True,True]);sel.to_csv(OUT/"latent_selection.csv",index=False)
    best=sel.iloc[0].variant
    f=fit_fusion(tr,sc,tcache[best]);print("Selected latent variant:",best)
    save(dict(data_hash=fingerprint(r),code_hash=code_digest(),hmms=hmms,heads=heads,selected=best,fusion=f),"latent.joblib")
    for k,h in hmms.items():print(k,"EM iterations",len(h.ll_history)-1,"parameters",h.n_params())
def scores(xs,a,b):
    sc=a["scale"];base=baseline_scores(xs,sc,a["tab"]);base.update(gru_scores(xs,sc,a["gru"]))
    latent,cache=latent_scores(xs,sc,b["hmms"],b["heads"]);base.update(latent)
    base.update(fusion_scores(xs,sc,cache[b["selected"]],b["fusion"]))
    return base
def stage5():
    check_not_frozen();r,tr,va=load_dev();a=checked("baselines.joblib",r);b=checked("latent.joblib",r)
    if not SMOKE and ("XGBoost" not in a["tab"] or a["gru"] is None):raise RuntimeError("Missing planned baselines")
    s=scores(va,a,b);rows=[];thrs={}
    for k,ss in s.items():
        thrs[k]={}
        for point,budget in [("max_f1",None),("budget10",FA_BUDGET)]:
            th,m=select(va,ss,budget);thrs[k][point]=th;rows.append(dict(model=k,operating_point=point,threshold=th,**m))
    df=pd.DataFrame(rows);df.to_csv(OUT/"validation_results.csv",index=False)
    save(dict(data_hash=fingerprint(r),code_hash=code_digest(),thresholds=thrs,baseline_hash=digest(OUT/"baselines.joblib"),latent_hash=digest(OUT/"latent.joblib")),"thresholds.joblib")
    print(df[df.operating_point=="max_f1"][["model","event_f1","fa_per_link_day"]].to_string(index=False))
    return df
def freeze():
    if os.environ.get("V4_FREEZE")!="YES":raise RuntimeError("Review validation first, then set V4_FREEZE=YES explicitly")
    check_not_frozen();r,_=dev(strict=True,deep=True);a=checked("baselines.joblib",r);b=checked("latent.joblib",r);t=checked("thresholds.joblib",r)
    if t["baseline_hash"]!=digest(OUT/"baselines.joblib") or t["latent_hash"]!=digest(OUT/"latent.joblib"):raise RuntimeError("Thresholds stale")
    files={n:digest(OUT/n) for n in ["baselines.joblib","latent.joblib","thresholds.joblib","validation_results.csv","latent_selection.csv"]}
    marker=dict(smoke=SMOKE,data_hash=fingerprint(r),code_hash=code_digest(),files=files,source_sha256=r[0]["source_sha256"],binary_sha256=r[0]["binary_sha256"],variant=b["selected"])
    (OUT/"freeze.json").write_text(json.dumps(marker,indent=2));print("FROZEN",OUT/"freeze.json")
def stage6():
    if os.environ.get("V4_TEST")!="YES":raise RuntimeError("Set V4_TEST=YES only after protocol/model freeze")
    m=json.loads((OUT/"freeze.json").read_text())
    r,_=dev(strict=True,deep=True)
    if m["smoke"]!=SMOKE or m["data_hash"]!=fingerprint(r) or m["code_hash"]!=code_digest():raise RuntimeError("Freeze mismatch")
    for n,h in m["files"].items():
        if digest(OUT/n)!=h:raise RuntimeError("Frozen artifact changed: "+n)
    test,_=inventory(["test"],strict=True,deep=True)
    if {(z["source_sha256"],z["binary_sha256"]) for z in test}!={(m["source_sha256"],m["binary_sha256"])}:raise RuntimeError("Test simulator mismatch")
    xs=links(test);a=read("baselines.joblib");b=read("latent.joblib");t=read("thresholds.joblib")["thresholds"]
    ss=scores(xs,a,b);rows=[];detail=[];boots=[]
    for point in ["max_f1","budget10"]:
        allrows={}
        for k,sc in ss.items():
            x=assess(xs,sc,t[k][point]);allrows[k]=x
            rows.append(dict(model=k,operating_point=point,threshold=t[k][point],**pooled(x)))
            detail.extend(dict(model=k,operating_point=point,**v) for v in x)
        boot=bootstrap(allrows,n=20 if SMOKE else N_BOOT);boot["operating_point"]=point;boots.append(boot)
    df=pd.DataFrame(rows);bt=pd.concat(boots,ignore_index=True)
    # Mechanism/layout diagnostics use frozen thresholds and never reselect models.
    group_rows=[]
    for point in ["max_f1","budget10"]:
        for k in ss:
            subset=[v for v in detail if v["model"]==k and v["operating_point"]==point]
            for group in ["mechanism","layout"]:
                for val in sorted({v[group] for v in subset}):
                    rr=[v for v in subset if v[group]==val]
                    group_rows.append(dict(model=k,operating_point=point,group=group,value=val,clusters=len({v["run"] for v in rr}),**pooled(rr)))
    pd.DataFrame(group_rows).to_csv(OUT/"test_subgroups.csv",index=False)
    delta=bt.groupby(["model","operating_point"]).delta_vs_hybrid.quantile([.025,.975]).unstack().rename(columns={.025:"delta_lo",.975:"delta_hi"}).reset_index()
    delta.to_csv(OUT/"paired_f1_difference_ci.csv",index=False)
    ci=bt.groupby(["model","operating_point"]).event_f1.quantile([.025,.975]).unstack().rename(columns={.025:"f1_lo",.975:"f1_hi"}).reset_index()
    df=df.merge(ci,on=["model","operating_point"]);df.to_csv(OUT/"test_results.csv",index=False)
    bt.to_csv(OUT/"paired_bootstrap.csv",index=False);pd.DataFrame(detail).to_json(OUT/"test_link_results.json",orient="records")
    summary(xs).to_csv(OUT/"test_link_audit.csv",index=False)
    print(df[df.operating_point=="max_f1"][["model","event_f1","f1_lo","f1_hi","fa_per_link_day"]].to_string(index=False))
    return df
def stage7():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    d=pd.read_csv(OUT/"test_results.csv");d=d[d.operating_point=="max_f1"].sort_values("event_f1",ascending=False)
    p=OUT/"figures";p.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],"font.size":9,"pdf.fonttype":42,"savefig.dpi":600,"figure.facecolor":"white","axes.facecolor":"white"})
    fig,ax=plt.subplots(figsize=(7.1,5.2));fig.subplots_adjust(left=.38,right=.97,top=.97,bottom=.11)
    for i,(_,r) in enumerate(d.iterrows()):
        color="#285D83" if r.model=="Hybrid" else "#75648C" if "HMM" in r.model else "#437D70" if r.model in ["Threshold rule","EWMA"] else "#A36A40"
        ax.hlines(i,r.f1_lo,r.f1_hi,color=color,lw=1.3);ax.plot(r.event_f1,i,"D" if r.model=="Hybrid" else "o",color=color,ms=4)
    ax.set_yticks(range(len(d)),d.model);ax.invert_yaxis();ax.set_xlim(0,1);ax.xaxis.set_major_locator(MultipleLocator(.2));ax.set_xlabel("Event F1");ax.grid(axis="x",alpha=.25);ax.set_axisbelow(True)
    for ext in ["pdf","png"]:fig.savefig(p/f"v4_event_f1.{ext}",dpi=600)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.2,3.5));fig.subplots_adjust(left=.14,right=.96,top=.96,bottom=.17)
    for f1 in [.2,.4,.6,.8]:
        r=np.linspace(f1/(2-f1),1,250);ax.plot(r,f1*r/(2*r-f1),":",color=".72",lw=.8)
    # Group identical coordinates and avoid overprinting dozens of labels.
    for (rec,prec),group in d.assign(id=np.arange(1,len(d)+1)).groupby(["recall","precision"]):
        ours="Hybrid" in group.model.values
        ax.scatter(rec,prec,c="#285D83" if ours else "#A36A40",s=24,marker="D" if ours else "o")
        ids=group.id.tolist()
        label=str(ids[0]) if len(ids)==1 else f"{len(ids)} models"
        ax.annotate(label,(rec,prec),xytext=(4,4),textcoords="offset points",fontsize=6)
    ax.set(xlim=(0,1.05),ylim=(0,1.05),xlabel="Event recall",ylabel="Event precision")
    pd.DataFrame({"id":range(1,len(d)+1),"model":d.model.to_list()}).to_csv(p/"v4_pr_key.csv",index=False)
    for ext in ["pdf","png"]:fig.savefig(p/f"v4_precision_recall.{ext}",dpi=600)
    plt.close(fig)
    print("Figures exported to",p)
