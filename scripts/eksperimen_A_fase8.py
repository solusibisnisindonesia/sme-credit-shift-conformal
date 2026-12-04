#!/usr/bin/env python
# Fase 8: repeated stratified CV -> mean±std (memperkuat klaim generalisasi)
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb, xgboost as xgb

RNG=42; HERE=os.path.dirname(__file__); UCI=os.path.join(HERE,"..","data","uci")
POL=os.path.join(UCI,"polish+companies+bankruptcy+data"); OUT=os.path.join(HERE,"..","hasil")
def load_taiwan():
    d=pd.read_csv(os.path.join(UCI,"taiwanese+bankruptcy+prediction","data.csv"),encoding="utf-8-sig")
    t=[c for c in d.columns if c.lower().startswith("bankrupt")][0]
    return d.drop(columns=[t]).astype(float).values, d[t].astype(int).values
def load_pol(y):
    d=pd.DataFrame(arff.loadarff(os.path.join(POL,f"{y}year.arff"))[0]); t=d.columns[-1]; d[t]=d[t].astype(int)
    d=d.drop_duplicates(); X=d.drop(columns=[t]); X=X.fillna(X.median(numeric_only=True)); return X.values.astype(float), d[t].values

cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=RNG)
def mk(pw):
    return {
      "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000,class_weight="balanced")),
      "RandomForest": RandomForestClassifier(n_estimators=300,n_jobs=-1,class_weight="balanced_subsample",random_state=RNG),
      "HistGB": HistGradientBoostingClassifier(random_state=RNG),
      "LightGBM": lgb.LGBMClassifier(n_estimators=300,class_weight="balanced",random_state=RNG,verbose=-1,n_jobs=-1),
      "XGBoost": xgb.XGBClassifier(n_estimators=300,scale_pos_weight=pw,eval_metric="logloss",random_state=RNG,n_jobs=-1),
    }
rows=[]
for dsname,(X,y) in {"Taiwanese":load_taiwan(),"Polish-1yr":load_pol(1)}.items():
    pw=(y==0).sum()/(y==1).sum()
    for name,m in mk(pw).items():
        auc=cross_val_score(m,X,y,cv=cv,scoring="roc_auc",n_jobs=1)
        ap=cross_val_score(m,X,y,cv=cv,scoring="average_precision",n_jobs=1)
        rows.append({"dataset":dsname,"model":name,"roc_auc_mean":round(auc.mean(),4),"roc_auc_std":round(auc.std(),4),
                     "pr_auc_mean":round(ap.mean(),4),"pr_auc_std":round(ap.std(),4),"folds":len(auc)})
        print(f"{dsname:11} {name:13} ROC-AUC {auc.mean():.4f}±{auc.std():.4f} | PR-AUC {ap.mean():.4f}±{ap.std():.4f}")
df=pd.DataFrame(rows); df.to_csv(os.path.join(OUT,"repeated_cv_model.csv"),index=False)
json.dump({"cv":"RepeatedStratifiedKFold(5x3)","normalize":False,"seed":RNG,"ts":time.strftime("%Y-%m-%d %H:%M:%S")},
          open(os.path.join(OUT,"info-run_A_fase8.json"),"w"),indent=1)
print("\nSAVED repeated_cv_model.csv")
