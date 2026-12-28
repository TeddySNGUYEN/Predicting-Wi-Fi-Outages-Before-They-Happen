"""V4 Stage 5B: explicitly post-initial-validation, pre-test refinement.
Additive extension: never edit or refit original stage 3/4 models.
"""
import json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import workflow as w

ROOT, OUT = w.ROOT, w.OUT
# Exact same sampling, RF and LR configuration as original V4.
SPECS = {
    "CA-HMM + LR": ("selected", True, "lr"),
    "CA-HMM + RF (indirect context only)": ("selected", False, "rf"),
    "HMM + RF (homogeneous latent)": ("HMM", True, "rf"),
}
ORIGINAL_FILES = ["baselines.joblib", "latent.joblib", "thresholds.joblib",
                  "validation_results.csv", "latent_selection.csv"]
EXTRA_FILES = ["refinement.joblib", "refinement_validation.csv",
               "validation_extended.csv", "refinement_protocol.json"]

def hashes(names):
    return {n:w.digest(OUT/n) for n in names}

def extra_code_hash():
    return w.digest(Path(__file__))

def check_pretest():
    w.check_not_frozen()
    if (OUT/"refinement_freeze.json").exists():
        raise RuntimeError("Refinement frozen. Do not modify it.")
    # Inspect existence of held-out files only, never read held-out data.
    if not w.SMOKE and any((w.DATA/"test").glob("V4-*")):
        raise RuntimeError("Test artifacts already exist. Do not refine after unlock.")

def verify_original(rows):
    a=w.checked("baselines.joblib",rows)
    b=w.checked("latent.joblib",rows)
    t=w.checked("thresholds.joblib",rows)
    if t["baseline_hash"]!=w.digest(OUT/"baselines.joblib") or t["latent_hash"]!=w.digest(OUT/"latent.joblib"):
        raise RuntimeError("Original threshold artifact stale")
    d=pd.read_csv(OUT/"validation_results.csv")
    expected={(k,p) for k,q in t["thresholds"].items() for p in q}
    if set(zip(d.model,d.operating_point))!=expected or len(d)!=len(expected):
        raise RuntimeError("Original validation table mismatch")
    for _,x in d.iterrows():
        if not np.isclose(x.threshold,t["thresholds"][x.model][x.operating_point],rtol=1e-10,atol=1e-12):
            raise RuntimeError("Original validation threshold mismatch")
    return a,b,t,d

def feature(x,sc,z,direct_context):
    # Original windows contain 52 telemetry-derived stats followed by the 7 context columns.
    window=w.features(x,sc)
    if not direct_context:
        window=window[:,:-len(w.CTX)]
    return np.c_[window,z[1],w.rule_scores(x,sc)]

def variant(spec,b):
    return b["selected"] if spec[0]=="selected" else spec[0]

def fit_refined(tr,sc,b):
    ix,y=w.sample(tr)
    out={}
    # Only two latent models are required; calculate each only once.
    for key in dict.fromkeys(variant(spec,b) for spec in SPECS.values()):
        print("Computing training causal belief features:",key,flush=True)
        z=w.latent_arrays(tr,sc,b["hmms"][key])
        for name,spec in SPECS.items():
            if variant(spec,b)!=key:continue
            F=w.sample_features(tr,ix,lambda i,x:feature(x,sc,z[i],spec[1]))
            if not np.isfinite(F).all():raise RuntimeError("Non-finite eligible fusion features")
            print("Fitting",name,F.shape,flush=True)
            model=w.lr() if spec[2]=="lr" else w.rf()
            out[name]=model.fit(F,y[ix])
            del F
        del z
    return out, len(ix), int(y[ix].sum())

def ref_scores(xs,sc,b,models,cache=None):
    out={}
    for key in dict.fromkeys(variant(spec,b) for spec in SPECS.values()):
        z=cache[key] if cache is not None else w.latent_arrays(xs,sc,b["hmms"][key])
        for name,spec in SPECS.items():
            if variant(spec,b)!=key:continue
            out[name]=[w.predict(models[name],feature(x,sc,zz,spec[1]),x) for x,zz in zip(xs,z)]
        if cache is None:del z
    return out

def refine():
    check_pretest()
    if any((OUT/n).exists() for n in EXTRA_FILES):
        raise RuntimeError("Refinement outputs already exist. Preserve this round; do not rerun to chase validation results.")
    start=time.monotonic()
    r,tr,va=w.load_dev();a,b,t,original=verify_original(r)
    initial=hashes(ORIGINAL_FILES)
    print("Selected original latent state:",b["selected"],flush=True)
    models,n,pos=fit_refined(tr,a["scale"],b)
    print("Scoring refinement on validation:",len(va),"links",flush=True)
    ss=ref_scores(va,a["scale"],b,models)
    rows=[];thresholds={}
    for name,s in ss.items():
        thresholds[name]={}
        for point,budget in [("max_f1",None),("budget10",w.FA_BUDGET)]:
            th,m=w.select(va,s,budget);thresholds[name][point]=th
            rows.append(dict(model=name,operating_point=point,threshold=th,**m))
    df=pd.DataFrame(rows)
    combined=pd.concat([original,df],ignore_index=True)
    if hashes(ORIGINAL_FILES)!=initial:raise RuntimeError("Original artifacts changed during refinement")
    # Fixed candidate set; among additions report best validation F1 descriptively only.
    # Original Hybrid remains the original primary comparator in held-out evaluation.
    best=df[df.operating_point=="max_f1"].sort_values(["event_f1","fa_per_link_day","model"],ascending=[False,True,True]).iloc[0].model
    meta=dict(data_hash=w.fingerprint(r),base_code_hash=w.code_digest(),extension_code_hash=extra_code_hash(),
        original_hashes=initial,selected_latent=b["selected"],specs=SPECS,sampled_rows=n,sampled_positives=pos,
        exploratory=True,primary="Hybrid",exploratory_best_validation=best,
        description="One post-initial-validation round, all three models retained; same training sampling, validation threshold rule; no test access.")
    w.save(dict(meta=meta,models=models,thresholds=thresholds),"refinement.joblib")
    df.to_csv(OUT/"refinement_validation.csv",index=False)
    combined.to_csv(OUT/"validation_extended.csv",index=False)
    (OUT/"refinement_protocol.json").write_text(json.dumps(meta,indent=2))
    print(df[["model","operating_point","event_f1","precision","recall","fa_per_link_day","median_effective_lead_s"]].to_string(index=False))
    print("Refinement time (s):",round(time.monotonic()-start,2))
    print("Original artifacts unchanged. Review results before freeze.")
    return df

def validate_refinement(rows):
    ex=w.read("refinement.joblib");m=ex["meta"]
    if m["data_hash"]!=w.fingerprint(rows) or m["base_code_hash"]!=w.code_digest() or m["extension_code_hash"]!=extra_code_hash():
        raise RuntimeError("Stale refinement")
    if m["original_hashes"]!=hashes(ORIGINAL_FILES):raise RuntimeError("Original artifacts changed")
    if set(ex["models"])!=set(SPECS) or set(ex["thresholds"])!=set(SPECS):
        raise RuntimeError("Incomplete refinement")
    return ex

def freeze_all():
    """Explicit review approval required. Creates original and extension freeze records."""
    if os.environ.get("V4_FREEZE")!="YES":raise RuntimeError("Review refinement and set V4_FREEZE=YES explicitly")
    check_pretest()
    r,_=w.dev(strict=True,deep=True);verify_original(r);ex=validate_refinement(r)
    # All required artifacts exist before original freeze.
    extra=hashes(EXTRA_FILES)
    w.freeze()
    m=dict(smoke=w.SMOKE,data_hash=w.fingerprint(r),base_freeze_hash=w.digest(OUT/"freeze.json"),
           extension_code_hash=extra_code_hash(),files=extra,primary="Hybrid",
           exploratory_best_validation=ex["meta"]["exploratory_best_validation"])
    p=OUT/"refinement_freeze.json";tmp=p.with_suffix(".partial");tmp.write_text(json.dumps(m,indent=2));tmp.replace(p)
    print("FROZEN EXTENSION:",p)

def test_extended():
    """Single locked test evaluation including original and all three exploratory candidates."""
    if os.environ.get("V4_TEST")!="YES":raise RuntimeError("Set V4_TEST=YES only after both freeze records exist and tests completed")
    if (OUT/"test_results.csv").exists():raise RuntimeError("Test results already exist; preserve them, do not overwrite.")
    m=json.loads((OUT/"freeze.json").read_text());e=json.loads((OUT/"refinement_freeze.json").read_text())
    if e["smoke"]!=w.SMOKE or e["base_freeze_hash"]!=w.digest(OUT/"freeze.json") or e["extension_code_hash"]!=extra_code_hash():
        raise RuntimeError("Refinement freeze mismatch")
    if m["smoke"]!=w.SMOKE or m["code_hash"]!=w.code_digest():raise RuntimeError("Original freeze mismatch")
    r,_=w.dev(strict=True,deep=True)
    if m["data_hash"]!=w.fingerprint(r) or e["data_hash"]!=m["data_hash"]:
        raise RuntimeError("Development dataset changed")
    if hashes(m["files"])!=m["files"] or hashes(e["files"])!=e["files"]:raise RuntimeError("Frozen artifacts changed")
    a,b,t,_=verify_original(r);ex=validate_refinement(r)
    # Only after all pre-test immutability checks.
    test,_=w.inventory(["test"],strict=True,deep=True)
    if {(x["source_sha256"],x["binary_sha256"]) for x in test}!={(m["source_sha256"],m["binary_sha256"])}:
        raise RuntimeError("Test simulator mismatch")
    xs=w.links(test)
    sc=a["scale"]
    ss=w.baseline_scores(xs,sc,a["tab"]);ss.update(w.gru_scores(xs,sc,a["gru"]))
    latent,cache=w.latent_scores(xs,sc,b["hmms"],b["heads"]);ss.update(latent)
    ss.update(w.fusion_scores(xs,sc,cache[b["selected"]],b["fusion"]))
    ss.update(ref_scores(xs,sc,b,ex["models"],cache=cache))
    thresholds={**t["thresholds"],**ex["thresholds"]}
    assert set(ss)==set(thresholds)
    rows=[];details=[];boots=[];groups=[]
    for point in ["max_f1","budget10"]:
        allrows={}
        for name,s in ss.items():
            th=thresholds[name][point];rr=w.assess(xs,s,th);allrows[name]=rr
            rows.append(dict(model=name,operating_point=point,threshold=th,**w.pooled(rr)))
            details.extend(dict(model=name,operating_point=point,**v) for v in rr)
            for group in ["mechanism","layout"]:
                for val in sorted({v[group] for v in rr}):
                    sub=[v for v in rr if v[group]==val]
                    groups.append(dict(model=name,operating_point=point,group=group,value=val,clusters=len({v["run"] for v in sub}),**w.pooled(sub)))
        bt=w.bootstrap(allrows,n=20 if w.SMOKE else w.N_BOOT);bt["operating_point"]=point;boots.append(bt)
    df=pd.DataFrame(rows);bt=pd.concat(boots,ignore_index=True)
    ci=bt.groupby(["model","operating_point"]).event_f1.quantile([.025,.975]).unstack().rename(columns={.025:"f1_lo",.975:"f1_hi"}).reset_index()
    df=df.merge(ci,on=["model","operating_point"])
    # Standard output names expected by existing Notebook 07; this is the combined table.
    # Do not change any frozen validation artifacts. Existing results from a prior test
    # execution are not silently replaced: require a fresh, never-evaluated test output.
    target=OUT/"test_results.csv"
    if target.exists():raise RuntimeError("Test results already exist; preserve them, do not overwrite.")
    df.to_csv(target,index=False)
    bt.to_csv(OUT/"paired_bootstrap.csv",index=False)
    delta=bt.groupby(["model","operating_point"]).delta_vs_hybrid.quantile([.025,.975]).unstack().rename(columns={.025:"delta_lo",.975:"delta_hi"}).reset_index()
    delta.to_csv(OUT/"paired_f1_difference_ci.csv",index=False)
    pd.DataFrame(details).to_json(OUT/"test_link_results.json",orient="records")
    pd.DataFrame(groups).to_csv(OUT/"test_subgroups.csv",index=False)
    w.summary(xs).to_csv(OUT/"test_link_audit.csv",index=False)
    print(df[df.operating_point=="max_f1"][["model","event_f1","f1_lo","f1_hi","fa_per_link_day"]].to_string(index=False))
    return df
