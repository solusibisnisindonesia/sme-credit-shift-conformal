#!/usr/bin/env python
# Figur reliabilitas pada German Credit (30% default) -> kurva informatif
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.isotonic import IsotonicRegression

RNG=42; HERE=os.path.dirname(__file__); UCI=os.path.join(HERE,"..","data","uci")
OUT=os.path.join(HERE,"..","hasil"); FIG=os.path.join(OUT,"figur"); os.makedirs(FIG,exist_ok=True)
gd=pd.read_csv(os.path.join(UCI,"statlog+german+credit+data","german.data"),sep=" ",header=None,
               names=[f"A{i}" for i in range(1,21)]+["class"])
y=(gd["class"]==2).astype(int).values           # 1 = bad/default
X=gd.drop(columns=["class"]).copy()
cat=[c for c in X.columns if X[c].astype(str).str.startswith("A").any()]
for c in cat: X[c]=X[c].astype(str)
X[cat]=OrdinalEncoder().fit_transform(X[cat]); X=X.astype(float).values
Xtr,Xtmp,ytr,ytmp=train_test_split(X,y,test_size=0.4,stratify=y,random_state=RNG)
Xca,Xte,yca,yte=train_test_split(Xtmp,ytmp,test_size=0.5,stratify=ytmp,random_state=RNG)
m=HistGradientBoostingClassifier(random_state=RNG).fit(Xtr,ytr)
praw=m.predict_proba(Xte)[:,1]; iso=IsotonicRegression(out_of_bounds="clip").fit(m.predict_proba(Xca)[:,1],yca)
pcal=np.clip(iso.predict(praw),0,1)
def ece(p,y,b=10):
    e=np.linspace(0,1,b+1); n=len(y); s=0
    for i in range(b):
        msk=(p>=e[i])&(p<e[i+1] if i<b-1 else p<=e[i+1])
        if msk.sum(): s+=msk.sum()/n*abs(y[msk].mean()-p[msk].mean())
    return s
def rel(p,y,b=10):
    e=np.linspace(0,1,b+1); xs=[];ys=[];ns=[]
    for i in range(b):
        s=(p>=e[i])&(p<e[i+1] if i<b-1 else p<=e[i+1])
        if s.sum(): xs.append(p[s].mean()); ys.append(y[s].mean()); ns.append(int(s.sum()))
    return xs,ys,ns
plt.figure(figsize=(5.6,5.6))
for p,lab,c in [(praw,"Raw","#e45756"),(pcal,"Isotonic","#4c78a8")]:
    xs,ys,ns=rel(p,yte); plt.plot(xs,ys,"o-",label=lab,color=c,lw=1.6,ms=5)
plt.plot([0,1],[0,1],"--",color="gray",label="Perfect")
plt.xlabel("Mean predicted probability"); plt.ylabel("Observed default frequency")
plt.title("Reliability diagram — German Credit (10 bins)")
plt.legend(loc="upper left"); plt.grid(alpha=0.25); plt.tight_layout()
p3=os.path.join(FIG,"fig3_reliability.png"); plt.savefig(p3,dpi=150); plt.close()
rows=[]
for lab,p in [("Raw",praw),("Isotonic",pcal)]:
    xs,ys,ns=rel(p,yte)
    for a,b_,n in zip(xs,ys,ns): rows.append({"series":lab,"mean_pred":round(float(a),4),"obs_freq":round(float(b_),4),"n":n})
pd.DataFrame(rows).to_csv(os.path.join(OUT,"reliability_bins.csv"),index=False)
print("ECE German: raw %.4f | isotonic %.4f | Brier raw %.4f"%(ece(praw,yte),ece(pcal,yte),float(((praw-yte)**2).mean())))
print("Figur ->",p3)
print(pd.DataFrame(rows).to_string(index=False))
