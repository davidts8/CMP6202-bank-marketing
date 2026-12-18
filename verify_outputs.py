"""AI-assisted independent arithmetic checks on saved outputs (not student attestation).
Run after analysis.py and diagnostics.py. No model is trained or tuned here.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
raw = ROOT / "data" / "bank.csv"
if not raw.is_file():
    raw = ROOT / "bank.csv"
metadata = json.loads((OUT / "run_metadata.json").read_text())
data = pd.read_csv(raw, sep=";")
train = pd.read_csv(OUT / "train_indices.csv").row_index
test = pd.read_csv(OUT / "test_indices.csv").row_index
assert hashlib.sha256(raw.read_bytes()).hexdigest() == metadata["dataset_sha256"]
assert (len(data), len(train), len(test)) == (4521, 3616, 905)
assert set(train).isdisjoint(test) and set(train) | set(test) == set(data.index)
assert data.loc[train, "y"].eq("yes").sum() == 417
assert data.loc[test, "y"].eq("yes").sum() == 104

def counts(y, pred):
    """Compute confusion counts directly from Boolean conditions."""
    return {k: int(((y == a) & (pred == b)).sum())
            for k, (a,b) in {"tn":(0,0),"fp":(0,1),"fn":(1,0),"tp":(1,1)}.items()}

def arithmetic(y, pred):
    c = counts(y, pred)
    tn,fp,fn,tp = (c[k] for k in ("tn","fp","fn","tp"))
    return dict(**c, accuracy=(tp+tn)/len(y), precision=tp/(tp+fp),
                recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn))

frozen = pd.read_csv(OUT / "frozen_test_predictions.csv")
assert frozen.row_index.tolist() == test.tolist()
assert np.array_equal(frozen.y, data.loc[test,"y"].eq("yes").astype(int))
m = arithmetic(frozen.y, frozen.prediction)
m["roc_auc"] = roc_auc_score(frozen.y, frozen.score)
m["average_precision"] = average_precision_score(frozen.y, frozen.score)
for k,v in m.items():
    assert np.isclose(v, metadata["test_metrics"][k]), k
assert (m["tn"],m["fp"],m["fn"],m["tp"]) == (687,114,57,47)

oof = pd.read_csv(OUT / "oof_predictions.csv")
assert oof.row_index.is_unique and set(oof.row_index) == set(train)
assert np.array_equal(oof.y, data.loc[oof.row_index,"y"].eq("yes").astype(int))
assert oof.fold.nunique() == 5 and oof.score.between(0,1).all()
assert oof.groupby("fold").size().between(723,724).all()
for _,g in oof.groupby("fold"):
    assert g["top_20_percent"].sum() == int(np.ceil(.2*len(g)))
    assert g[g["top_20_percent"]==1].score.min() >= g[g["top_20_percent"]==0].score.max()
ops = pd.read_csv(OUT / "validation_operating_points.csv")
for i,c in enumerate(["default_prediction","top_20_percent"]):
    a = arithmetic(oof.y, oof[c])
    for k,v in a.items():
        if k in ops.columns: assert np.isclose(v,ops.loc[i,k]), (i,k)
cal = json.loads((OUT / "validation_calibration.json").read_text())
assert np.isclose(np.mean((oof.y-oof.score)**2), cal["brier"])
assert np.isclose(np.mean((oof.y-oof.y.mean())**2), cal["constant_prevalence_brier"])
abl = pd.read_csv(OUT / "validation_ablations_by_fold.csv")
summary = pd.read_csv(OUT / "validation_ablations_summary.csv").set_index("scenario")
assert len(abl) == 15
for name,g in abl.groupby("scenario"):
    assert np.isclose(g.f1.mean(), summary.loc[name,"f1_mean"])
    assert np.isclose(g.f1.std(), summary.loc[name,"f1_sd"])
assert np.isclose(summary.loc["Full frozen model","f1_mean"], metadata["winner_cv_f1"])
assert np.isclose(oof.groupby("fold").apply(lambda g: arithmetic(g.y, g.default_prediction)["f1"], include_groups=False).mean(), metadata["winner_cv_f1"])
imp = pd.read_csv(OUT / "validation_permutation_by_fold.csv")
ims = pd.read_csv(OUT / "validation_permutation_importance.csv").set_index("feature")
for name,g in imp.groupby("feature"):
    assert np.isclose(g.ap_drop.mean(), ims.loc[name,"mean"])
    assert np.isclose(g.ap_drop.std(), ims.loc[name,"std"])
for _,r in pd.read_csv(OUT / "frozen_test_bootstrap_intervals.csv").iterrows():
    assert np.isclose(r.estimate,m[r.metric])
    assert 0<=r.percentile_2_5<=r.estimate<=r.percentile_97_5<=1
print("PASS: raw data and splits, fixed test metrics, out-of-fold predictions, shortlist, calibration, ablation, importance and bootstrap summaries.")
