#!/usr/bin/env python
# Eksperimen A fase 7: pembanding model (LGBM/XGB) + ablation lengkap
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix
import lightgbm as lgb, xgboost as xgb

RNG=42; HERE=os.path.dirname(__file__)
UCI=os.path.join(HERE,"..","data","uci"); POL=os.path.join(UCI,"polish+companies+bankruptcy+data"); OUT=os.path.join(HERE,"..","hasil")

def load_taiwan():
    d=pd.read_csv(os.path.join(UCI,"taiwanese+bankruptcy+prediction","data.csv"),encoding="utf-8-sig")
    t=[c for c in d.columns if c.lower().startswith("bankrupt")][0]
    return d.drop(columns=[t]).astype(float).values, d[t].astype(int).values
def load_pol(y):
    d=pd.DataFrame(arff.loadarff(os.path.join(POL,f"{y}year.arff"))[0]); t=d.columns[-1]; d[t]=d[t].astype(int)
    d=d.drop_duplicates(); X=d.drop(columns=[t]); X=X.fillna(X.median(numeric_only=True)); return X.values.astype(float), d[t].values
def ece(y,p,b=10):
    e=np.linspace(0,1,b+1); n=len(y); s=0
    for i in range(b):
        m=(p>=e[i])&(p<e[i+1] if i<b-1 else p<=e[i+1])
        if m.sum(): s+=m.sum()/n*abs(y[m].mean()-p[m].mean())
    return s
def gmean(y,yh):
    tn,fp,fn,tp=confusion_matrix(y,yh,labels=[0,1]).ravel()
    se=tp/(tp+fn) if tp+fn else 0; sp=tn/(tn+fp) if tn+fp else 0
    return (se*sp)**0.5

def models_dict(pos_weight):
    return {
      "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000,class_weight="balanced")),
      "RandomForest": RandomForestClassifier(n_estimators=400,n_jobs=-1,class_weight="balanced_subsample",random_state=RNG),
      "HistGB": HistGradientBoostingClassifier(random_state=RNG),
      "LightGBM": lgb.LGBMClassifier(n_estimators=400,class_weight="balanced",random_state=RNG,verbose=-1,n_jobs=-1),
      "XGBoost": xgb.XGBClassifier(n_estimators=400,scale_pos_weight=pos_weight,eval_metric="logloss",random_state=RNG,n_jobs=-1),
    }

# ---------- BAGIAN A: pembanding model ----------
rowsA=[]
X,y=load_taiwan(); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.30,stratify=y,random_state=RNG)
pw=(ytr==0).sum()/(ytr==1).sum()
for name,m in models_dict(pw).items():
    t0=time.time(); m.fit(Xtr,ytr); p=m.predict_proba(Xte)[:,1]; ft=time.time()-t0
    rowsA.append({"dataset":"Taiwanese","model":name,"roc_auc":round(roc_auc_score(yte,p),4),
                  "pr_auc":round(average_precision_score(yte,p),4),"brier":round(brier_score_loss(yte,p),4),
                  "gmean@0.5":round(gmean(yte,(p>=0.5).astype(int)),4),"fit_s":round(ft,1)})
X,y=load_pol(1); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.30,stratify=y,random_state=RNG)
pw=(ytr==0).sum()/(ytr==1).sum()
for name,m in models_dict(pw).items():
    t0=time.time(); m.fit(Xtr,ytr); p=m.predict_proba(Xte)[:,1]; ft=time.time()-t0
    rowsA.append({"dataset":"Polish-1yr","model":name,"roc_auc":round(roc_auc_score(yte,p),4),
                  "pr_auc":round(average_precision_score(yte,p),4),"brier":round(brier_score_loss(yte,p),4),
                  "gmean@0.5":round(gmean(yte,(p>=0.5).astype(int)),4),"fit_s":round(ft,1)})
pd.DataFrame(rowsA).to_csv(os.path.join(OUT,"pembanding_model.csv"),index=False)

# ---------- BAGIAN B: ablation (Polish 1yr -> 5yr shift) ----------
X1,y1=load_pol(1); X5,y5=load_pol(5)
Xa,Xb,ya,yb=train_test_split(X1,y1,test_size=0.40,stratify=y1,random_state=RNG)
Xtr,Xca,ytr,yca=train_test_split(Xa,ya,test_size=0.25,stratify=ya,random_state=RNG)
Xind,_,yind,_=train_test_split(Xb,yb,test_size=0.5,stratify=yb,random_state=RNG)
alpha=0.10; C_FN,C_FP,C_REV=5.0,1.0,1.0
base=lgb.LGBMClassifier(n_estimators=400,class_weight="balanced",random_state=RNG,verbose=-1,n_jobs=-1).fit(Xtr,ytr)
def cost(p,y,thr):
    yh=(p>=thr).astype(int); return float((C_FP*((yh==1)&(y==0))+C_FN*((yh==0)&(y==1))).mean())
# dispersi via ensemble beragam
def ens_disp(X):
    idx=np.arange(len(ytr)); Ps=[]
    for k in range(15):
        bb=np.random.RandomState(RNG+k).choice(idx,len(idx),replace=True)
        fam=[lgb.LGBMClassifier(n_estimators=300,class_weight="balanced",random_state=RNG+k,verbose=-1),
             RandomForestClassifier(n_estimators=250,n_jobs=-1,class_weight="balanced_subsample",random_state=RNG+k),
             make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight="balanced"))][k%3]
        fam.fit(Xtr[bb],ytr[bb]); Ps.append(fam.predict_proba(X)[:,1])
    P=np.stack(Ps); return P.mean(0),P.std(0)
Pca,uca=ens_disp(Xca); P5,u5=ens_disp(X5); Pind,uind=ens_disp(Xind)
# kalibrasi isotonic (di calib) untuk LightGBM
iso=IsotonicRegression(out_of_bounds="clip").fit(base.predict_proba(Xca)[:,1],yca)
ab=[]
def add(tag,P,y,thr=0.5,conf=False,normalize=False,u=None):
    row={"konfigurasi":tag,"ECE":round(ece(y,P),4),"Brier":round(brier_score_loss(y,P),4),
         "exp_cost":round(cost(P,y,thr),4),"coverage":None,"minority":None,"abstain":None}
    if conf:
        q={}
        for k in (0,1):
            idx=yca==k; pkc=(Pca if k==1 else 1-Pca); den=(uca[idx]+1e-6) if normalize else 1.0
            s=(1-pkc[idx])/den; n=len(s)
            q[k]=np.quantile(s,min(1.0,np.ceil((n+1)*(1-alpha))/n),method="higher")
        denT=(u+1e-6) if normalize else 1.0
        i0=((1-(1-P))/denT)<=q[0]; i1=((1-P)/denT)<=q[1]
        cov=np.where(y==0,i0,i1)
        # keputusan: set tunggal -> kelas itu; set dua-kelas ATAU kosong -> dirujuk ke review manusia.
        # Kasus yang direview menanggung HANYA C_REV (review menyelesaikan kasus) -> tak ada biaya error ganda.
        yh=np.where(i1 & ~i0, 1, 0)
        ab_mask=i0 & i1; emp_mask=(~i0) & (~i1); rev=ab_mask | emp_mask
        c=(C_FP*((yh==1)&(y==0)&~rev) + C_FN*((yh==0)&(y==1)&~rev) + C_REV*rev).mean()
        row.update(coverage=round(float(cov.mean()),4),minority=round(float(cov[y==1].mean()),4),
                   abstain=round(float(ab_mask.mean()),4),empty=round(float(emp_mask.mean()),4),exp_cost=round(float(c),4))
    ab.append(row)
P5raw=base.predict_proba(X5)[:,1]; P5cal=np.clip(iso.predict(P5raw),0,1)
add("C0 base raw (thr .5)",P5raw,y5)
add("C1 + kalibrasi (thr .5)",P5cal,y5)
add("C1b + kalibrasi & ambang cost-optimal (1/6)",P5cal,y5,thr=C_FP/(C_FP+C_FN))
add("C2 + konformal standar",P5,y5,conf=True,normalize=False,u=np.ones_like(u5))
add("C3 + konformal berbobot (usulan)",P5,y5,conf=True,normalize=True,u=u5)
ab=pd.DataFrame(ab)
ab.to_csv(os.path.join(OUT,"ablation.csv"),index=False)
json.dump({"ablation_setup":"Polish 1yr->5yr (shift)","cost_FN:FP:REV":"5:1:1","alpha":alpha,"seed":RNG,
           "ts":time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(OUT,"info-run_A_fase7.json"),"w"),indent=1)

print("=== A. Pembanding model ===")
print(pd.DataFrame(rowsA).to_string(index=False))
print("\n=== B. Ablation (shift 1yr->5yr) ===")
print(ab.to_string(index=False))
