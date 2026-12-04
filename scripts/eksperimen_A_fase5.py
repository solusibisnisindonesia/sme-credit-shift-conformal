#!/usr/bin/env python
# Eksperimen A fase 5: METODE USULAN — konformal ternormalisasi dispersi + abstensi
# Dibandingkan dengan konformal standar, pada setting in-distribusi vs transfer.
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

def ensemble_proba(Xtr,ytr,X,members=10):
    Ps=[]
    for s in range(members):
        m=HistGradientBoostingClassifier(random_state=RNG+s).fit(Xtr,ytr)
        Ps.append(m.predict_proba(X))
    P=np.stack(Ps)                 # (members, n, 2)
    return P.mean(0), P.std(0)[:,1]   # mean prob (n,2), dispersi kelas-1 (n,)

def conformal(alpha, Pca_c, u_ca, yca, Pte_c, u_te, yte, normalize):
    q={}
    for k in (0,1):
        idx=yca==k
        num=1-Pca_c[idx,k]; den=(u_ca[idx]+1e-6) if normalize else 1.0
        s=num/den; n=len(s)
        q[k]=np.quantile(s, min(1.0, np.ceil((n+1)*(1-alpha))/n), method="higher")
    def inc(Pc, u):
        den=(u+1e-6) if normalize else 1.0
        return ((1-Pc[:,0])/den)<=q[0], ((1-Pc[:,1])/den)<=q[1]
    i0,i1=inc(Pte_c,u_te); cov=np.where(yte==0,i0,i1); ab=i0&i1
    return dict(coverage=float(cov.mean()), minority_coverage=float(cov[yte==1].mean()),
                abstain=float(ab.mean()), avg_setsize=float((i0.astype(int)+i1.astype(int)).mean()))

alpha=0.10
X1,y1=load(1); X5,y5=load(5)
# train/calib dari 1year
Xa,Xb,ya,yb=train_test_split(X1,y1,test_size=0.40,stratify=y1,random_state=RNG)
Xtr,Xca,ytr,yca=train_test_split(Xa,ya,test_size=0.25,stratify=ya,random_state=RNG)
X1te,X1te2,y1te,y1te2=train_test_split(Xb,yb,test_size=0.5,stratify=yb,random_state=RNG)
Pca,uca=ensemble_proba(Xtr,ytr,Xca); P1te,u1te=ensemble_proba(Xtr,ytr,X1te); P5te,u5te=ensemble_proba(Xtr,ytr,X5)
rows=[]
for norm in (False,True):
    tag="proposed: dispersi-ternormalisasi" if norm else "standar (split kelas-conditional)"
    r=conformal(alpha,Pca,uca,yca,P1te,u1te,y1te,norm); r.update(setup="in-distribusi (1yr→1yr)",metode=tag); rows.append(r)
    r=conformal(alpha,Pca,uca,yca,P5te,u5te,y5,norm); r.update(setup="transfer (1yr→5yr)",metode=tag); rows.append(r)
# abstensi berbasis kepercayaan rendah (rata-rata ensemble), pada transfer
pmean5=P5te.max(1)
for tau in (0.5,0.6,0.7):
    rows.append(dict(setup="transfer (1yr→5yr)",metode=f"abstensi low-conf tau={tau}",coverage=None,
        minority_coverage=None,abstain=float((pmean5<tau).mean()),avg_setsize=None))
res=pd.DataFrame(rows)[["metode","setup","coverage","minority_coverage","abstain","avg_setsize"]]
res.to_csv(os.path.join(OUT,"metode_usulan_vs_standar.csv"),index=False)
json.dump({"alpha":alpha,"ensemble_members":10,"seed":RNG,"ts":time.strftime("%Y-%m-%d %H:%M:%S")},
          open(os.path.join(OUT,"info-run_A_fase5.json"),"w"),indent=1)
print("Target coverage %.2f\n"%(1-alpha))
print(res.to_string(index=False))
