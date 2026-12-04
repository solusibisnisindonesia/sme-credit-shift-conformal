#!/usr/bin/env python
# Eksperimen A fase 6: ensemble beragam (bootstrap + multi-keluarga) -> sinyal ketidakpastian
# + cek apakah dispersi berguna (deteksi error) dan uji konformal-berbobot pada shift.
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

RNG=42; HERE=os.path.dirname(__file__)
BASE=os.path.join(HERE,"..","data","uci","polish+companies+bankruptcy+data"); OUT=os.path.join(HERE,"..","hasil")
def load(y):
    d=pd.DataFrame(arff.loadarff(os.path.join(BASE,f"{y}year.arff"))[0]); t=d.columns[-1]; d[t]=d[t].astype(int)
    d=d.drop_duplicates(); X=d.drop(columns=[t]); X=X.fillna(X.median(numeric_only=True)); return X.values.astype(float), d[t].values

X1,y1=load(1); X5,y5=load(5)
Xa,Xb,ya,yb=train_test_split(X1,y1,test_size=0.40,stratify=y1,random_state=RNG)
Xtr,Xca,ytr,yca=train_test_split(Xa,ya,test_size=0.25,stratify=ya,random_state=RNG)
Xind,Xind2,yind,yind2=train_test_split(Xb,yb,test_size=0.5,stratify=yb,random_state=RNG)

def fam(k,s):
    if k%3==0: return HistGradientBoostingClassifier(random_state=RNG+s)
    if k%3==1: return RandomForestClassifier(n_estimators=300,n_jobs=-1,class_weight="balanced_subsample",random_state=RNG+s)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,class_weight="balanced"))

def ensemble_preds(X, members=18):
    idxs=np.arange(len(ytr)); Ps=[]
    for k in range(members):
        b=np.random.RandomState(RNG+k).choice(idxs, size=len(idxs), replace=True)  # bootstrap
        m=fam(k, k).fit(Xtr[b], ytr[b])
        Ps.append(m.predict_proba(X)[:,1])
    P=np.stack(Ps)
    return P.mean(0), P.std(0)

for name,X in [("calib",Xca),("in-dist(1yr)",Xind),("shift(5yr)",X5)]:
    pm,u=ensemble_preds(X)
    globals()[f"u_{name.split('(')[0].strip()}"]=u; globals()[f"pm_{name.split('(')[0].strip()}"]=pm
    print(f"[{name:12}] dispersi u: mean={u.mean():.4f} std={u.std():.4f} min={u.min():.4f} max={u.max():.4f}")

# Apakah dispersi mendeteksi error? AUC(u -> salah klasifikasi)
for name,X,y in [("in-dist(1yr)",Xind,yind),("shift(5yr)",X5,y5)]:
    pm,u=ensemble_preds(X)
    err=((pm>=0.5).astype(int)!=y).astype(int)
    try: auc=roc_auc_score(err,u)
    except Exception: auc=float("nan")
    print(f"[{name:12}] AUC(dispersi -> deteksi error) = {auc:.3f} | base error-rate {err.mean():.3f}")

# --- Konformal standar vs berbobot (pakai dispersi) pada shift ---
def run(alpha, normalize):
    pca,uca=ensemble_preds(Xca); pte,ute=ensemble_preds(X5); pind,uind=ensemble_preds(Xind)
    def pk(P,k): return P if k==1 else (1-P)      # P = prob kelas-1 (positif)
    def q_of(P,uc):
        q={}
        for k in (0,1):
            idx=yca==k; den=(uc[idx]+1e-6) if normalize else 1.0
            s=(1-pk(P,k)[idx])/den; n=len(s)
            q[k]=np.quantile(s, min(1.0,np.ceil((n+1)*(1-alpha))/n), method="higher")
        return q
    q=q_of(pca,uca)
    def metrics(P,uc,y):
        den=(uc+1e-6) if normalize else 1.0
        i0=((1-pk(P,0))/den)<=q[0]; i1=((1-pk(P,1))/den)<=q[1]
        cov=np.where(y==0,i0,i1); ab=i0&i1
        return dict(coverage=float(cov.mean()),minority=float(cov[y==1].mean()),abstain=float(ab.mean()))
    return metrics(pind,uind,yind), metrics(pte,ute,y5)
res=[]
for norm in (False,True):
    ind,sh=run(0.10,norm); tag="berbobot-dispersi" if norm else "standar"
    res.append({"metode":tag,"setup":"in-dist(1yr)",**ind})
    res.append({"metode":tag,"setup":"shift(5yr)",**sh})
res=pd.DataFrame(res)
res.to_csv(os.path.join(OUT,"ensemble_beragam_dan_konformal_berbobot.csv"),index=False)
json.dump({"members":18,"bootstrap":True,"families":"HistGB/RF/LogReg","alpha":0.10,"seed":RNG,
           "ts":time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(OUT,"info-run_A_fase6.json"),"w"),indent=1)
print("\n=== Konformal: standar vs berbobot-dispersi (target coverage 0.90) ===")
print(res.to_string(index=False))
