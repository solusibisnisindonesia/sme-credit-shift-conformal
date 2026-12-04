#!/usr/bin/env python
# Figur reliabilitas dengan bin KUANTIL (equal-count) -> kurva lebih mulus
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

RNG=42; HERE=os.path.dirname(__file__); UCI=os.path.join(HERE,"..","data","uci")
OUT=os.path.join(HERE,"..","hasil"); FIG=os.path.join(OUT,"figur"); os.makedirs(FIG,exist_ok=True)
d=pd.read_csv(os.path.join(UCI,"taiwanese+bankruptcy+prediction","data.csv"),encoding="utf-8-sig")
t=[c for c in d.columns if c.lower().startswith("bankrupt")][0]
X=d.drop(columns=[t]).astype(float).values; y=d[t].astype(int).values
Xtr,Xtmp,ytr,ytmp=train_test_split(X,y,test_size=0.4,stratify=y,random_state=RNG)
Xca,Xte,yca,yte=train_test_split(Xtmp,ytmp,test_size=0.5,stratify=ytmp,random_state=RNG)
m=HistGradientBoostingClassifier(random_state=RNG).fit(Xtr,ytr)
praw=m.predict_proba(Xte)[:,1]; iso=IsotonicRegression(out_of_bounds="clip").fit(m.predict_proba(Xca)[:,1],yca)
pcal=np.clip(iso.predict(praw),0,1)

def rel_quantile(p,y,b=10):
    edges=np.quantile(p,np.linspace(0,1,b+1)); edges=np.unique(edges)
    xs=[];ys=[];ns=[]
    for i in range(len(edges)-1):
        lo,hi=edges[i],edges[i+1]
        s=(p>=lo)&(p<=hi) if i==len(edges)-2 else (p>=lo)&(p<hi)
        if s.sum(): xs.append(p[s].mean()); ys.append(y[s].mean()); ns.append(int(s.sum()))
    return xs,ys,ns

plt.figure(figsize=(5.6,5.6))
for p,lab,c in [(praw,"Raw","#e45756"),(pcal,"Isotonic","#4c78a8")]:
    xs,ys,ns=rel_quantile(p,yte,10); plt.plot(xs,ys,"o-",label=lab,color=c,lw=1.6,ms=5)
plt.plot([0,1],[0,1],"--",color="gray",label="Perfect")
xs,_,_=rel_quantile(pcal,yte,10); plt.xlabel("Predicted probability (quantile bins)"); plt.ylabel("Observed default frequency")
plt.title("Reliability diagram — Taiwanese (quantile bins)")
plt.legend(loc="upper left"); plt.grid(alpha=0.25); plt.tight_layout()
p3=os.path.join(FIG,"fig3_reliability.png"); plt.savefig(p3,dpi=150); plt.close()
# simpan data
rows=[]
for lab,p in [("Raw",praw),("Isotonic",pcal)]:
    xs,ys,ns=rel_quantile(p,yte,10)
    for a,b_,n in zip(xs,ys,ns): rows.append({"series":lab,"mean_pred":round(float(a),4),"obs_freq":round(float(b_),4),"n":n})
pd.DataFrame(rows).to_csv(os.path.join(OUT,"reliability_bins.csv"),index=False)
print("Figur ->",p3)
print(pd.DataFrame(rows).to_string(index=False))
