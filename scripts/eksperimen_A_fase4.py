#!/usr/bin/env python
# Eksperimen A fase 4: konformal + abstensi pada setting transfer (Polish)
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

RNG=42; HERE=os.path.dirname(__file__)
BASE=os.path.join(HERE,"..","data","uci","polish+companies+bankruptcy+data"); OUT=os.path.join(HERE,"..","hasil")
def load(y):
    d=pd.DataFrame(arff.loadarff(os.path.join(BASE,f"{y}year.arff"))[0])
    t=d.columns[-1]; d[t]=d[t].astype(int); d=d.drop_duplicates()
    X=d.drop(columns=[t]); X=X.fillna(X.median(numeric_only=True))
    return X.values.astype(float), d[t].values

def conformal_metrics(Xtr,ytr,Xca,yca,Xte,yte,alpha=0.10):
    m=HistGradientBoostingClassifier(random_state=RNG).fit(Xtr,ytr)
    Pca=m.predict_proba(Xca); Pte=m.predict_proba(Xte)
    q={}
    for k in (0,1):
        s=1-Pca[yca==k,k]; n=len(s)
        q[k]=np.quantile(s, min(1.0, np.ceil((n+1)*(1-alpha))/n), method="higher")
    inc0=(1-Pte[:,0])<=q[0]; inc1=(1-Pte[:,1])<=q[1]
    covered=np.where(yte==0,inc0,inc1); abstain=inc0&inc1
    setsize=inc0.astype(int)+inc1.astype(int)
    return dict(coverage=float(covered.mean()), minority_coverage=float(covered[yte==1].mean()),
                abstain=float(abstain.mean()), avg_setsize=float(setsize.mean()))

alpha=0.10
rows=[]
# 1) In-distribution 1year: train75/calib25 dari 1year, uji 1year (bagian train-split terpisah)
X1,y1=load(1)
Xa,Xb,ya,yb=train_test_split(X1,y1,test_size=0.40,stratify=y1,random_state=RNG)   # Xa=train pool
Xtr,Xca,ytr,yca=train_test_split(Xa,ya,test_size=0.25,stratify=ya,random_state=RNG)
Xte1,Xte1b,yte1,yte1b=train_test_split(Xb,yb,test_size=0.5,stratify=yb,random_state=RNG)
r=conformal_metrics(Xtr,ytr,Xca,yca,Xte1,yte1,alpha); r["setup"]="in-distribusi (1year→1year)"; rows.append(r)
# 2) Transfer: train/calib dari 1year, uji 5year
X5,y5=load(5)
r=conformal_metrics(Xtr,ytr,Xca,yca,X5,y5,alpha); r["setup"]="transfer (1year→5year)"; rows.append(r)
# 3) Referensi in-dataset 5year
Xd,Xe,yd,ye=train_test_split(X5,y5,test_size=0.40,stratify=y5,random_state=RNG)
X5tr,X5ca,y5tr,y5ca=train_test_split(Xd,yd,test_size=0.25,stratify=yd,random_state=RNG)
r=conformal_metrics(X5tr,y5tr,X5ca,y5ca,Xe,ye,alpha); r["setup"]="in-dataset (5year→5year)"; rows.append(r)

res=pd.DataFrame(rows)[["setup","coverage","minority_coverage","abstain","avg_setsize"]]
res.to_csv(os.path.join(OUT,"conformal_transfer.csv"),index=False)
json.dump({"alpha":alpha,"target_coverage":1-alpha,"seed":RNG,"ts":time.strftime("%Y-%m-%d %H:%M:%S"),
           "rows":rows}, open(os.path.join(OUT,"info-run_A_fase4.json"),"w"),indent=1)
print("Target coverage = %.2f (konformal kelas-conditional, split)"%(1-alpha))
print(res.to_string(index=False))
