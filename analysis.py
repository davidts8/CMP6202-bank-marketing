"""CMP6202 study draft: pre-campaign term-deposit subscription prediction.
AI assistance: ChatGPT generated this draft implementation and comments. Review,
rerun and explain all steps before using it; disclose direct use in your report.
Data: Moro, Rita and Cortez (2014), UCI Bank Marketing, CC BY 4.0,
https://doi.org/10.24432/C5K306; exact file bank.zip/bank.csv.
Method adapted from CMP6202 Weeks 2, 3, 6 and 7 teaching patterns:
split, baseline, preprocessing pipeline, stratified CV, grid search, locked test.
"""
from pathlib import Path
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix,
    RocCurveDisplay, PrecisionRecallDisplay, make_scorer)
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate, GridSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "bank.csv"
if not DATA.is_file():
    DATA = ROOT / "bank.csv"  # GitHub browser-upload layout
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
SEED = 42
# Define prediction time before the current campaign. Last contact variables
# would not be known then; duration is only available after speaking to client.
EXCLUDED = ["contact", "day", "month", "duration", "campaign"]
NUM = ["age", "balance", "previous", "days_since_previous"]
CAT = ["job", "marital", "education", "default", "housing", "loan", "poutcome",
       "previously_contacted"]
SCORES = {"accuracy":"accuracy", "precision":make_scorer(precision_score,zero_division=0), "recall":"recall",
          "f1":"f1", "roc_auc":"roc_auc", "average_precision":"average_precision"}
COLORS = ["#6C8296", "#197A79", "#B76C35", "#5260A3", "#BB5755"]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.dpi":130,"savefig.dpi":220})


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close()


def features(df, leakage_demo=False):
    """Deterministic feature engineering; no data-distribution fitting."""
    x = df.drop(columns=["y"] + EXCLUDED).copy()
    # -1 means no previous campaign contact, not a negative elapsed time.
    x["previously_contacted"] = np.where(x["pdays"].eq(-1), "no", "yes")
    x["days_since_previous"] = x["pdays"].clip(lower=0)
    x = x.drop(columns="pdays")
    if leakage_demo:
        x["duration"] = df["duration"]
    return x


def pipeline(estimator, extra_numeric=(), scale=True):
    # All learned quantities (means, SDs and categories) are fitted inside
    # each CV fold; the untouched test set never influences these quantities.
    pre = ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUM + list(extra_numeric)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)
    ], remainder="drop")
    return Pipeline([("prep", pre), ("model", estimator)])


def score(model, x, y):
    pred = model.predict(x)
    proba = model.predict_proba(x)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"accuracy":accuracy_score(y,pred),
            "precision":precision_score(y,pred,zero_division=0),
            "recall":recall_score(y,pred,zero_division=0),
            "f1":f1_score(y,pred,zero_division=0),
            "roc_auc":roc_auc_score(y,proba),
            "average_precision":average_precision_score(y,proba),
            "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}


def eda(train):
    # Distributional and relationship analysis uses only training records.
    counts=train.y.value_counts().reindex(["no","yes"])
    fig, ax=plt.subplots(figsize=(5.5,3.0))
    ax.bar(["No subscription","Subscription"],counts,color=COLORS[:2])
    for i,v in enumerate(counts):
        ax.text(i,v+30,f"{v:,} ({v/len(train):.1%})",ha="center")
    ax.set_ylim(0,counts.max()*1.13); ax.set_ylabel("Training records")
    ax.set_title("Subscription imbalance"); savefig("01_class_balance.png")

    # No arbitrary outlier deletion: report IQR flags and inspect distribution.
    num=train[["age","balance","previous","duration"]].describe().T
    num["iqr_outliers"]=[int(((train[c]<num.loc[c,"25%"]-1.5*(num.loc[c,"75%"]-num.loc[c,"25%"]))|
                (train[c]>num.loc[c,"75%"]+1.5*(num.loc[c,"75%"]-num.loc[c,"25%"]))).sum()) for c in num.index]
    num.to_csv(OUT/"training_numeric_summary.csv")
    fig,ax=plt.subplots(1,2,figsize=(9,3.5))
    ax[0].hist(train.age,bins=20,color=COLORS[0]); ax[0].set(xlabel="Age (years)",ylabel="Records",title="Age distribution")
    ax[1].boxplot([train.loc[train.y==v,"balance"] for v in ["no","yes"]],tick_labels=["No","Yes"],showfliers=True)
    ax[1].set_yscale("symlog",linthresh=1000)
    ax[1].set(xlabel="Subscription",ylabel="Annual balance (€; symmetric log scale)",title="Balance by outcome")
    savefig("02_numeric.png")

    # Group counts accompany rates, avoiding overinterpretation of small groups.
    group=(train.assign(subscribed=train.y.eq("yes").astype(int))
           .groupby("poutcome").subscribed.agg(["size","sum","mean"]).sort_values("mean"))
    group.to_csv(OUT/"previous_outcomes.csv")
    fig,ax=plt.subplots(figsize=(7,3.2))
    ax.barh(group.index,group["mean"]*100,color=COLORS[1])
    for i,(_,r) in enumerate(group.iterrows()):
        ax.text(r["mean"]*100+1,i,f'{r["mean"]:.1%} (n={int(r["size"])})',va="center")
    ax.set_xlim(0,100);ax.set(xlabel="Subscribed (%)",title="Subscription rate by previous campaign outcome")
    savefig("03_prior_outcomes.png")

    train.assign(subscribed=train.y.eq("yes").astype(int)).groupby("housing").subscribed.agg(["size","sum","mean"]).to_csv(OUT/"housing_outcomes.csv")
    # Duration is highlighted as unavailable before the campaign, not a feature.
    train.groupby("y").duration.agg(["count","median","mean"]).to_csv(OUT/"duration_by_outcome.csv")
    fig,ax=plt.subplots(figsize=(5.6,3.1))
    ax.boxplot([train.loc[train.y==v,"duration"] for v in ["no","yes"]],tick_labels=["No","Yes"])
    ax.set(xlabel="Subscription",ylabel="Last contact duration (seconds)",title="Unavailable at prediction time: duration")
    savefig("04_duration_leakage.png")
    train.select_dtypes(include="number").corr().to_csv(OUT/"training_correlations.csv")
    pd.DataFrame({"nulls":train.isna().sum(),"unknown_category":[int(train[c].eq("unknown").sum()) for c in train]}).to_csv(OUT/"quality_by_column.csv")


def main():
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    df=pd.read_csv(DATA,sep=";")
    # Structural checks only before splitting; all EDA below is training-only.
    assert df.shape==(4521,17), f"Unexpected dataset shape: {df.shape}"
    assert set(df.y)=={"yes","no"} and df.isna().sum().sum()==0
    assert df.duplicated().sum()==0
    assert df.age.between(18,100).all() and df.balance.notna().all()
    assert df.pdays.ge(-1).all() and df.previous.ge(0).all()
    train,test=train_test_split(df,test_size=.2,random_state=SEED,stratify=df.y)
    assert not set(train.index).intersection(test.index)
    eda(train)
    train.index.to_series().to_csv(OUT/"train_indices.csv",index=False,header=["row_index"])
    test.index.to_series().to_csv(OUT/"test_indices.csv",index=False,header=["row_index"])
    xtr,xte=features(train),features(test)
    ytr,yte=train.y.eq("yes").astype(int),test.y.eq("yes").astype(int)
    assert not set(EXCLUDED).intersection(xtr.columns)
    assert set(xtr.columns)==set(NUM+CAT)
    folds=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    definitions={
        "Dummy":(DummyClassifier(strategy="most_frequent"),{},False),
        "Logistic regression":(LogisticRegression(max_iter=2000,random_state=SEED),
            {"model__C":[.1,1,10],"model__class_weight":[None,"balanced"]},True),
        "Decision tree":(DecisionTreeClassifier(random_state=SEED),
            {"model__max_depth":[3,5,8,None],"model__min_samples_leaf":[5,15],
             "model__class_weight":[None,"balanced"]},False),
        "Random forest":(RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=1),
            {"model__max_depth":[5,10,None],"model__min_samples_leaf":[2,8],
             "model__class_weight":[None,"balanced"]},False)}
    # Compare defaults on identical folds, plus tune each non-dummy model for
    # positive-class F1. Accuracy is misleading with the majority class.
    cvs=[]; fitted={}; params={}; tuning=[]
    for name,(est,grid,scale) in definitions.items():
        pipe=pipeline(est,scale=scale)
        result=cross_validate(pipe,xtr,ytr,cv=folds,scoring=SCORES,
                              return_train_score=True,n_jobs=2,error_score="raise")
        cvs.append({"model":name,"stage":"default",**{f"cv_{k}":float(result["test_"+k].mean()) for k in SCORES},
                    "cv_f1_sd":float(result["test_f1"].std(ddof=1)),
                    "cv_train_f1":float(result["train_f1"].mean())})
        fitted[(name,"default")]=clone(pipe).fit(xtr,ytr)
        if grid:
            search=GridSearchCV(pipe,grid,cv=folds,scoring=SCORES,refit="f1",
                                return_train_score=True,n_jobs=2,error_score="raise")
            search.fit(xtr,ytr)
            ix=search.best_index_; r=search.cv_results_
            cvs.append({"model":name,"stage":"tuned",**{f"cv_{k}":float(r["mean_test_"+k][ix]) for k in SCORES},
                        "cv_f1_sd":float(np.std([r[f"split{i}_test_f1"][ix] for i in range(5)],ddof=1)),
                        "cv_train_f1":float(r["mean_train_f1"][ix])})
            fitted[(name,"tuned")]=search.best_estimator_;params[name]=search.best_params_
            frame=pd.DataFrame(r)
            frame["model"]=name;tuning.append(frame[["model","params","rank_test_f1","mean_test_f1","std_test_f1","mean_train_f1","mean_test_roc_auc"]])
    cv=pd.DataFrame(cvs)
    cv.to_csv(OUT/"cross_validation.csv",index=False)
    pd.concat(tuning,ignore_index=True).to_csv(OUT/"grid_search.csv",index=False)
    (OUT/"best_parameters.json").write_text(json.dumps(params,indent=2))
    # Pre-specify winner solely from training CV; retain default candidates
    # in case tuning does not improve them. Test scores cannot choose winner.
    best=cv.loc[cv.cv_f1.idxmax()]
    winner=(best.model,best.stage)
    # Controlled demonstration: identical balanced logistic regression and folds,
    # with/without post-contact duration. Not included in candidate selection.
    leak=[]
    for use_duration in (False,True):
        feature_set=features(train,leakage_demo=use_duration)
        model=pipeline(LogisticRegression(max_iter=2000,class_weight="balanced",random_state=SEED),
                       extra_numeric=("duration",) if use_duration else ())
        c=cross_validate(model,feature_set,ytr,cv=folds,scoring=SCORES,n_jobs=2)
        leak.append({"duration_included":use_duration,**{k:float(c["test_"+k].mean()) for k in SCORES}})
    pd.DataFrame(leak).to_csv(OUT/"leakage_demonstration.csv",index=False)
    # Interpret feature importance from training only (not causal).
    wi=fitted[winner]
    importance=permutation_importance(wi,xtr,ytr,scoring="average_precision",n_repeats=8,random_state=SEED,n_jobs=2)
    pi=pd.DataFrame({"feature":xtr.columns,"importance_mean":importance.importances_mean,
                     "importance_sd":importance.importances_std}).sort_values("importance_mean",ascending=False)
    pi.to_csv(OUT/"training_permutation_importance.csv",index=False)
    fig,ax=plt.subplots(figsize=(7,4))
    p=pi.head(8).iloc[::-1]
    ax.barh(p.feature,p.importance_mean,xerr=p.importance_sd,color=COLORS[1],alpha=.85)
    ax.set(xlabel="Decrease in training average precision",title="Selected model: permutation importance (training only)")
    savefig("05_importance.png")
    # LOCKED TEST: no further model selection, tuning or EDA follows.
    rows=[]
    for (name,stage),fit in fitted.items():
        for split,x,y in [("train",xtr,ytr),("test",xte,yte)]:
            rows.append({"model":name,"stage":stage,"split":split,**score(fit,x,y)})
    results=pd.DataFrame(rows)
    results.to_csv(OUT/"metrics.csv",index=False)
    # Diagnose model capacity using the seen-data and CV scores (not test data).
    seen=results[results.split=="train"].merge(cv,on=["model","stage"])
    labels=[f"{r.model} ({r.stage})" for r in seen.itertuples()]
    fig,ax=plt.subplots(figsize=(9,4.5))
    ix=np.arange(len(seen))
    ax.bar(ix-.18,seen.f1,.36,label="Seen-data F1",color=COLORS[0])
    ax.bar(ix+.18,seen.cv_f1,.36,yerr=seen.cv_f1_sd,capsize=3,label="CV F1 (mean ± SD)",color=COLORS[1])
    ax.set_xticks(ix,labels,rotation=30,ha="right")
    ax.set_ylim(0,1.08)
    ax.set(ylabel="Positive-class F1",title="Seen-data performance versus cross-validation")
    ax.legend();savefig("09_seen_cv_comparison.png")
    test_scores=results[results.split=="test"].copy()
    test_scores["label"]=test_scores.model+" ("+test_scores.stage+")"
    fig,ax=plt.subplots(figsize=(9,4.5))
    ix=np.arange(len(test_scores));ax.bar(ix-.18,test_scores.f1,.36,label="F1",color=COLORS[1])
    ax.bar(ix+.18,test_scores.roc_auc,.36,label="ROC AUC",color=COLORS[0])
    ax.set_xticks(ix,test_scores.label,rotation=30,ha="right")
    ax.set_ylim(0,1);ax.set(ylabel="Held-out score",title="Held-out model comparison (fixed candidates)")
    ax.legend();savefig("06_test_comparison.png")
    fig,ax=plt.subplots(figsize=(4.0,3.4))
    cm=confusion_matrix(yte,wi.predict(xte),labels=[0,1])
    im=ax.imshow(cm,cmap="Blues")
    for (i,j),n in np.ndenumerate(cm): ax.text(j,i,str(n),ha="center",va="center",color="white" if n>cm.max()/2 else "black",fontsize=14)
    ax.set_xticks([0,1],["No","Yes"]);ax.set_yticks([0,1],["No","Yes"])
    ax.set(xlabel="Predicted",ylabel="Observed",title=f"Selected model: {winner[0]} ({winner[1]})")
    savefig("07_confusion_matrix.png")
    fig,ax=plt.subplots(1,2,figsize=(9,3.8))
    for name in ["Logistic regression","Decision tree","Random forest"]:
        model=fitted[(name,"tuned")]
        RocCurveDisplay.from_estimator(model,xte,yte,ax=ax[0],name=name)
        PrecisionRecallDisplay.from_estimator(model,xte,yte,ax=ax[1],name=name)
    ax[0].plot([0,1],[0,1],"--",color="grey",label="Random");ax[0].set_title("ROC curves")
    ax[1].axhline(yte.mean(),ls="--",color="grey");ax[1].set_title("Precision–recall curves")
    for a in ax: a.legend(fontsize=7,loc="best")
    savefig("08_curves.png")
    # Independent consistency checks from the confusion matrix.
    rr=score(wi,xte,yte); assert rr["tp"]+rr["fn"]==int(yte.sum())
    assert rr["tn"]+rr["fp"]==int((1-yte).sum())
    assert np.isclose(rr["f1"],2*rr["tp"]/(2*rr["tp"]+rr["fp"]+rr["fn"]))
    meta={"dataset_sha256":hashlib.sha256(DATA.read_bytes()).hexdigest(),"n":len(df),
          "train_n":len(train),"test_n":len(test),"train_positive":int(ytr.sum()),
          "test_positive":int(yte.sum()),"winner":list(winner),"winner_cv_f1":float(best.cv_f1),
          "python":platform.python_version(),"sklearn":sklearn_version,"pandas":pd.__version__,
          "numpy":np.__version__,"matplotlib":matplotlib.__version__,"random_seed":SEED,
          "excluded":EXCLUDED,"test_metrics":rr}
    (OUT/"run_metadata.json").write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2))

if __name__=="__main__":
    main()
