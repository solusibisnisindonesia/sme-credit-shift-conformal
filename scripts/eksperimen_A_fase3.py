#!/usr/bin/env python
# Eksperimen A fase 3: Polish companies bankruptcy — bersihkan, baseline, transfer lintas-horizon
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split

RNG=42; HERE=os.path.dirname(__file__)
BASE=os.path.join(HERE,"..","data","uci","polish+companies+bankruptcy+data"); OUT=os.path.join(HERE,"..","hasil")

def load(y):
    d=pd.DataFrame(arff.loadarff(os.path.join(BASE,f"{y}year.arff"))[0])
    t=d.columns[-1]; d[t]=d[t].astype(int)
    n0=len(d); d=d.drop_duplicates(); nd=n0-len(d)
    X=d.drop(columns=[t]); miss=int(X.isna().sum().sum())
    X=X.fillna(X.median(numeric_only=True))           # imputasi median (didokumentasikan)
    return X.values.astype(float), d[t].values, nd, miss

rows=[]
for y in range(1,6):
    X,yy,nd,miss=load(y)
    # holdout 30% stratified (acak dalam horizon)
    Xtr,Xte,ytr,yte=train_test_split(X,yy,test_size=0.30,stratify=yy,random_state=RNG)
    m=HistGradientBoostingClassifier(random_state=RNG).fit(Xtr,ytr)
    p=m.predict_proba(Xte)[:,1]
    rows.append({"horizon":f"{y}year","n":len(yy),"dedup":nd,"missing_sebelum":miss,
                 "pos_rate":round(float(yy.mean()),4),"roc_auc":round(roc_auc_score(yte,p),4),
                 "pr_auc":round(average_precision_score(yte,p),4),"brier":round(brier_score_loss(yte,p),4)})
base=pd.DataFrame(rows); base.to_csv(os.path.join(OUT,"polish_baseline.csv"),index=False)

# --- Transfer lintas-horizon: latih di 1year, uji di 5year (fitur sama: 64) ---
X1,y1,_,_=load(1); X5,y5,_,_=load(5)
m=HistGradientBoostingClassifier(random_state=RNG).fit(X1,y1)
p=m.predict_proba(X5)[:,1]
trans=pd.DataFrame([{"setup":"train 1year -> test 5year","n_train":len(y1),"n_test":len(y5),
    "pos_rate_train":round(float(y1.mean()),4),"pos_rate_test":round(float(y5.mean()),4),
    "roc_auc":round(roc_auc_score(y5,p),4),"pr_auc":round(average_precision_score(y5,p),4),
    "brier":round(brier_score_loss(y5,p),4)}])
trans.to_csv(os.path.join(OUT,"cross_horizon_transfer.csv"),index=False)

# pembanding: model yang dilatih & diuji di 5year (dalam-dataset) sebagai referensi
X5tr,X5te,y5tr,y5te=train_test_split(X5,y5,test_size=0.30,stratify=y5,random_state=RNG)
m2=HistGradientBoostingClassifier(random_state=RNG).fit(X5tr,y5tr); p2=m2.predict_proba(X5te)[:,1]
inset={"setup":"dalam-dataset 5year","roc_auc":round(roc_auc_score(y5te,p2),4),
       "pr_auc":round(average_precision_score(y5te,p2),4),"brier":round(brier_score_loss(y5te,p2),4)}

json.dump({"seed":RNG,"imputasi":"median","dedup":"ya","ts":time.strftime("%Y-%m-%d %H:%M:%S"),
           "transfer":trans.to_dict("records")[0],"dalam_dataset_5year":inset},
          open(os.path.join(OUT,"info-run_A_fase3.json"),"w"),indent=1)

print("=== Polish: baseline per horizon (imputasi median + dedup) ===")
print(base.to_string(index=False))
print("\n=== Transfer lintas-horizon ===")
print(trans.to_string(index=False))
print("Referensi dalam-dataset 5year:", inset)
