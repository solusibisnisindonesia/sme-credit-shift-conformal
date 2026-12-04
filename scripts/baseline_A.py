#!/usr/bin/env python
# Baseline eksperimen A — prediksi risiko kredit perusahaan (Taiwanese Bankruptcy)
# Hasil nyata; tidak ada angka yang dikarang.
import os, json, time, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix

RNG = 42
base = os.path.join(os.path.dirname(__file__), "..", "data", "uci")
df = pd.read_csv(os.path.join(base, "taiwanese+bankruptcy+prediction", "data.csv"), encoding="utf-8-sig")
tgt = [c for c in df.columns if c.lower().startswith("bankrupt")][0]
X = df.drop(columns=[tgt]).astype(float).values
y = df[tgt].astype(int).values

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RNG)

def gmean(y, yhat):
    cm = confusion_matrix(y, yhat, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    sens = tp/(tp+fn) if (tp+fn) else 0.0
    spec = tn/(tn+fp) if (tn+fp) else 0.0
    return (sens*spec) ** 0.5

models = {
 "Logistic (scaled)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
 "Random Forest": RandomForestClassifier(n_estimators=400, n_jobs=-1, class_weight="balanced_subsample", random_state=RNG),
 "HistGradientBoosting": HistGradientBoostingClassifier(random_state=RNG),
}
rows = []
for name, m in models.items():
    t0 = time.time(); m.fit(Xtr, ytr); fit_s = time.time()-t0
    p = m.predict_proba(Xte)[:,1]
    yhat = (p >= 0.5).astype(int)
    rows.append({"model": name, "roc_auc": roc_auc_score(yte,p), "pr_auc": average_precision_score(yte,p),
                 "brier": brier_score_loss(yte,p), "gmean@0.5": gmean(yte,yhat), "fit_s": round(fit_s,2)})
res = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
os.makedirs(os.path.join(os.path.dirname(__file__),"..","hasil"), exist_ok=True)
out_csv = os.path.join(os.path.dirname(__file__),"..","hasil","baseline_A_taiwanese.csv")
res.to_csv(out_csv, index=False)
info = {"dataset":"Taiwanese Bankruptcy (UCI 572)","n_train":int(len(ytr)),"n_test":int(len(yte)),
        "pos_rate_test":float(yte.mean()),"seed":RNG,"test_size":0.30,
        "models":list(models.keys()),"timestamp":time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(info, open(os.path.join(os.path.dirname(__file__),"..","hasil","info-run_baseline_A.json"),"w"), indent=1)
pd.set_option("display.width", 140)
print("DATASET: Taiwanese Bankruptcy | n_train", len(ytr), "| n_test", len(yte), "| pos-rate test %.3f" % yte.mean())
print(res.to_string(index=False))
print("SAVED:", out_csv)
