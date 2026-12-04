#!/usr/bin/env python
# Fase 9: figur reliabilitas (raw vs isotonic) + kurva coverage vs alpha (konformal)
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
import lightgbm as lgb

RNG=42; HERE=os.path.dirname(__file__); UCI=os.path.join(HERE,"..","data","uci")
POL=os.path.join(UCI,"polish+companies+bankruptcy+data"); OUT=os.path.join(HERE,"..","hasil"); FIG=os.path.join(OUT,"figur")
os.makedirs(FIG,exist_ok=True)
def load_taiwan():
    d=pd.read_csv(os.path.join(UCI,"taiwanese+bankruptcy+prediction","data.csv"),encoding="utf-8-sig")
    t=[c for c in d.columns if c.lower().startswith("bankrupt")][0]
    return d.drop(columns=[t]).astype(float).values, d[t].astype(int).values
def load_pol(y):
    d=pd.DataFrame(arff.loadarff(os.path.join(POL,f"{y}year.arff"))[0]); t=d.columns[-1]; d[t]=d[t].astype(int)
    d=d.drop_duplicates(); X=d.drop(columns=[t]); X=X.fillna(X.median(numeric_only=True)); return X.values.astype(float), d[t].values

# --- Fig reliabilitas (Taiwanese) ---
X,y=load_taiwan(); Xtr,Xca,ytr,yca=train_test_split(X,y,test_size=0.4,stratify=y,random_state=RNG)
Xca,Xte,yca,yte=train_test_split(Xca,yca,test_size=0.5,stratify=yca,random_state=RNG)
m=HistGradientBoostingClassifier(random_state=RNG).fit(Xtr,ytr)
praw=m.predict_proba(Xte)[:,1]; iso=IsotonicRegression(out_of_bounds="clip").fit(m.predict_proba(Xca)[:,1],yca)
pcal=np.clip(iso.predict(praw),0,1)
def rel(p,y,b=10):
    e=np.linspace(0,1,b+1); xs=[];ys=[]
    for i in range(b):
        s=(p>=e[i])&(p<e[i+1] if i<b-1 else p<=e[i+1])
        if s.sum(): xs.append(p[s].mean()); ys.append(y[s].mean())
    return xs,ys
plt.figure(figsize=(5,5))
for p,lab,c in [(praw,"Raw","#e45756"),(pcal,"Isotonic","#4c78a8")]:
    xs,ys=rel(p,yte); plt.plot(xs,ys,"o-",label=lab,color=c)
plt.plot([0,1],[0,1],"--",color="gray"); plt.xlabel("Predicted probability"); plt.ylabel("Observed frequency")
plt.title("Reliability diagram (Taiwanese)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIG,"fig3_reliability.png"),dpi=140); plt.close()

# --- Fig coverage vs alpha (Polish shift) ---
X1,y1=load_pol(1); X5,y5=load_pol(5)
Xa,Xb,ya,yb=train_test_split(X1,y1,test_size=0.4,stratify=y1,random_state=RNG)
Xtr2,Xca2,ytr2,yca2=train_test_split(Xa,ya,test_size=0.25,stratify=ya,random_state=RNG)
def ens(X,members=9):
    idx=np.arange(len(ytr2)); Ps=[]
    for k in range(members):
        b=np.random.RandomState(RNG+k).choice(idx,len(idx),replace=True)
        f=[lgb.LGBMClassifier(n_estimators=300,class_weight="balanced",random_state=RNG+k,verbose=-1),
           RandomForestClassifier(n_estimators=250,n_jobs=-1,class_weight="balanced_subsample",random_state=RNG+k),
           make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight="balanced"))][k%3]
        f.fit(Xtr2[b],ytr2[b]); Ps.append(f.predict_proba(X)[:,1])
    P=np.stack(Ps); return P.mean(0),P.std(0)
Pca,uca=ens(Xca2); P5,u5=ens(X5)
def cov(alpha,normalize):
    q={}
    for k in (0,1):
        idx=yca2==k; pkc=Pca if k==1 else 1-Pca; den=(uca[idx]+1e-6) if normalize else 1.0
        s=(1-pkc[idx])/den; n=len(s); q[k]=np.quantile(s,min(1.0,np.ceil((n+1)*(1-alpha))/n),method="higher")
    denT=(u5+1e-6) if normalize else 1.0
    i0=((1-(1-P5))/denT)<=q[0]; i1=((1-P5)/denT)<=q[1]
    c=np.where(y5==0,i0,i1); return float(c.mean())
alphas=[0.05,0.1,0.15,0.2,0.25,0.3]
rows=[{"alpha":a,"target":1-a,"coverage_standar":cov(a,False),"coverage_berbobot":cov(a,True)} for a in alphas]
df=pd.DataFrame(rows); df.to_csv(os.path.join(OUT,"coverage_vs_alpha.csv"),index=False)
plt.figure(figsize=(6,5))
plt.plot(df.target, df.coverage_standar,"o-",label="Standard",color="#e45756")
plt.plot(df.target, df.coverage_berbobot,"s-",label="Dispersion-weighted",color="#4c78a8")
plt.plot([0.7,0.95],[0.7,0.95],"--",color="gray",label="Ideal")
plt.xlabel("Target coverage (1-alpha)"); plt.ylabel("Empirical coverage (shift)")
plt.title("Conformal coverage vs target (Polish 1yr→5yr)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIG,"fig4_coverage_vs_alpha.png"),dpi=140); plt.close()
json.dump({"ts":pd.Timestamp.now().isoformat(),"ensemble_members":9,"seed":RNG},open(os.path.join(OUT,"info-run_A_fase9.json"),"w"),indent=1)
print(df.to_string(index=False))
print("Figur: fig3_reliability.png, fig4_coverage_vs_alpha.png")
