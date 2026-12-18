"""Post-hoc robustness and decision-support diagnostics for the frozen study.

AI-assisted draft. These analyses were added after the original test evaluation;
they do not select, retune, or replace the original winner. Training-based
diagnostics reuse training folds and are exploratory rather than nested CV.
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from analysis import (DATA, OUT, FIG, SEED, NUM, CAT, features, pipeline,
                      score, savefig, COLORS)

def wilson(successes, n, z=1.959963984540054):
    """Approximate 95% Wilson interval for a binomial rate; row independence assumed."""
    if n == 0:
        return np.nan, np.nan
    p = successes / n
    denom = 1 + z*z/n
    centre = (p + z*z/(2*n))/denom
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/denom
    return centre-half, centre+half

def build_forest(best, excluded=()):
    """Ablation changes only which predictors are passed to the identical estimator."""
    model = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)
    model.set_params(**{k.removeprefix("model__"):v for k,v in best.items()})
    numeric = [c for c in NUM if c not in excluded]
    categorical = [c for c in CAT if c not in excluded]
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)
        ], remainder="drop")),
        ("model", model)
    ])

def metrics(y, pred, prob):
    return {"f1":f1_score(y,pred,zero_division=0),
            "precision":precision_score(y,pred,zero_division=0),
            "recall":recall_score(y,pred,zero_division=0),
            "roc_auc":roc_auc_score(y,prob),
            "average_precision":average_precision_score(y,prob)}

def main():
    df=pd.read_csv(DATA,sep=";")
    train, test = train_test_split(df,test_size=.2,random_state=SEED,stratify=df.y)
    assert np.array_equal(train.index, pd.read_csv(OUT/"train_indices.csv").row_index)
    assert np.array_equal(test.index, pd.read_csv(OUT/"test_indices.csv").row_index)
    x,y=features(train),train.y.eq("yes").astype(int)
    yt=test.y.eq("yes").astype(int).to_numpy()
    best=json.loads((OUT/"best_parameters.json").read_text())["Random forest"]
    original=json.loads((OUT/"run_metadata.json").read_text())
    assert original["winner"]==["Random forest","tuned"]
    frozen=build_forest(best)
    folds=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    scenarios={"Full frozen model":(), "Remove prior campaign history":
               ("previous","days_since_previous","previously_contacted","poutcome"),
               "Remove demographic proxies":("age","job","marital","education")}
    rows=[]; importance=[]; oof=np.full(len(y),np.nan); oof_pred=np.full(len(y),-1); fold_no=np.zeros(len(y),int)
    shortlist=np.zeros(len(y),int)
    # No test records enter any ablation, threshold scenario or importance estimate.
    for i,(fit_idx,val_idx) in enumerate(folds.split(x,y),1):
        xt,xv=x.iloc[fit_idx],x.iloc[val_idx]
        ya,yv=y.iloc[fit_idx],y.iloc[val_idx]
        assert not set(xt.index).intersection(xv.index)
        for name,removed in scenarios.items():
            model=build_forest(best,removed).fit(xt,ya)
            pred=model.predict(xv)
            prob=model.predict_proba(xv)[:,1]
            rows.append({"scenario":name,"fold":i,**metrics(yv,pred,prob)})
            if name=="Full frozen model":
                oof[val_idx]=prob;ss=int(np.ceil(.2*len(val_idx)))
                # Stable ordering makes a tied boundary reproducible; not an optimised threshold.
                chosen=np.argsort(-prob,kind="stable")[:ss]
                shortlist[val_idx[chosen]]=1
                oof_pred[val_idx]=pred
                fold_no[val_idx]=i
                pi=permutation_importance(model,xv,yv,scoring="average_precision",
                                          n_repeats=5,random_state=SEED+i,n_jobs=2)
                for c,v in zip(x.columns,pi.importances_mean):
                    importance.append({"fold":i,"feature":c,"ap_drop":v})
    assert np.isfinite(oof).all() and np.isin(oof_pred,[0,1]).all() and np.all(fold_no>0)
    folds_table=pd.DataFrame(rows)
    folds_table.to_csv(OUT/"validation_ablations_by_fold.csv",index=False)
    summary=folds_table.groupby("scenario",sort=False).agg(
        f1_mean=("f1","mean"),f1_sd=("f1","std"),ap_mean=("average_precision","mean"),
        auc_mean=("roc_auc","mean")).reset_index()
    summary.to_csv(OUT/"validation_ablations_summary.csv",index=False)
    imp=pd.DataFrame(importance)
    imp.to_csv(OUT/"validation_permutation_by_fold.csv",index=False)
    imp_summary=imp.groupby("feature").ap_drop.agg(["mean","std"]).sort_values("mean",ascending=False)
    imp_summary.to_csv(OUT/"validation_permutation_importance.csv")
    fig,ax=plt.subplots(figsize=(7,3.8))
    q=imp_summary.head(8).iloc[::-1]
    ax.barh(q.index,q["mean"],xerr=q["std"],color=COLORS[1],alpha=.9,capsize=3)
    ax.axvline(0,color="gray",lw=.8)
    ax.set(xlabel="AP decrease on fold validation data (mean ± fold SD)",
           title="Permutation importance outside each model's fitting records")
    savefig("10_validation_importance.png")
    frame=pd.DataFrame({"row_index":x.index,"fold":fold_no,"y":y.values,"score":oof,
                        "default_prediction":oof_pred,"top_20_percent":shortlist})
    frame.to_csv(OUT/"oof_predictions.csv",index=False)
    yv=y.to_numpy()
    operating=[]
    for name,pred in [("Default decision rule",oof_pred),("Top 20% in each validation fold",shortlist)]:
        cm=confusion_matrix(yv,pred,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
        operating.append({"scenario":name,"selected":int(pred.sum()),"selected_share":float(pred.mean()),
                          "tp":int(tp),"fp":int(fp),"fn":int(fn),"tn":int(tn),
                          **metrics(yv,pred,oof)})
    pd.DataFrame(operating).to_csv(OUT/"validation_operating_points.csv",index=False)
    # Calibration checks: probabilities from a class-weighted model are not risk estimates.
    brier=brier_score_loss(yv,oof); noinfo=np.mean((yv-yv.mean())**2)
    (OUT/"validation_calibration.json").write_text(json.dumps({
        "brier":float(brier),"constant_prevalence_brier":float(noinfo),
        "mean_score":float(oof.mean()),"observed_prevalence":float(yv.mean())},indent=2))
    # Descriptive age audit on held-out-fold predictions. Not proof of fairness:
    # base rates differ, confounding is uncontrolled, and groups are coarse.
    age_groups=pd.cut(train.age,[17,34,54,100],labels=["18–34","35–54","55+"])
    group_rows=[]
    for g in age_groups.cat.categories:
        mask=age_groups.eq(g).to_numpy()
        tn,fp,fn,tp=confusion_matrix(yv[mask],oof_pred[mask],labels=[0,1]).ravel()
        lo,hi=wilson(tp,tp+fn)
        group_rows.append({"age_band":g,"n":int(mask.sum()),"positives":int(tp+fn),
                           "recall":tp/(tp+fn),"recall_ci_low":lo,"recall_ci_high":hi,
                           "false_positive_rate":fp/(fp+tn),"selection_rate":(tp+fp)/mask.sum()})
    pd.DataFrame(group_rows).to_csv(OUT/"validation_age_group_audit.csv",index=False)
    # Quantify group sampling uncertainty in EDA; assumes independent rows.
    group_rows=[]
    for outcome, block in train.groupby("poutcome"):
        count=int(block.y.eq("yes").sum()); n=len(block); low,high=wilson(count,n)
        group_rows.append({"previous_outcome":outcome,"n":n,"subscribed":count,
                           "rate":count/n,"wilson_low":low,"wilson_high":high})
    pd.DataFrame(group_rows).to_csv(OUT/"previous_outcomes_intervals.csv",index=False)
    # Reproduce frozen test predictions only; never choose a new model/threshold.
    # Bootstrap quantifies sampling uncertainty conditional on fixed trained model.
    model=frozen.fit(x,y)
    xte=features(test)
    pred=model.predict(xte); prob=model.predict_proba(xte)[:,1]
    assert all(np.isclose(score(model,xte,yt)[key],value)
               for key,value in original["test_metrics"].items())
    pd.DataFrame({"row_index":test.index,"y":yt,"prediction":pred,"score":prob}).to_csv(
        OUT/"frozen_test_predictions.csv",index=False)
    random=np.random.default_rng(SEED)
    replicates=[]
    for _ in range(1000):
        idx=random.integers(0,len(yt),len(yt))
        if len(np.unique(yt[idx]))<2: continue
        replicates.append(metrics(yt[idx],pred[idx],prob[idx]))
    boot=pd.DataFrame(replicates)
    values=metrics(yt,pred,prob)
    interval=pd.DataFrame({"metric":list(values),"estimate":list(values.values()),
                          "percentile_2_5":[boot[c].quantile(.025) for c in values],
                          "percentile_97_5":[boot[c].quantile(.975) for c in values]})
    interval.to_csv(OUT/"frozen_test_bootstrap_intervals.csv",index=False)
    print("Training-only diagnostics and frozen test uncertainty complete.")
    for name in ["validation_ablations_summary.csv","validation_operating_points.csv",
                 "validation_age_group_audit.csv","frozen_test_bootstrap_intervals.csv",
                 "previous_outcomes_intervals.csv","validation_permutation_importance.csv"]:
        print(name);print(pd.read_csv(OUT/name).round(4).to_string(index=False))
    print((OUT/"validation_calibration.json").read_text())

if __name__=="__main__":
    main()
