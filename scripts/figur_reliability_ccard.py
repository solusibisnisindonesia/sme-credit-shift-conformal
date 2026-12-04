#!/usr/bin/env python
# Figur reliabilitas pada Default of Credit Card Clients (30k, 22% default)
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

RNG=42; HERE=os.path.dirname(__file__); OUT=os.path.join(HERE,"..","hasil"); FIG=os.path.join(OUT,"figur"); os.makedirs(FIG,exist_ok=True)
d=pd.read_csv(os.path.join(HERE,"..","data","uci","ccard","credit_card_default.csv"))
tgt=d.columns[-1]
X=d.drop(columns=["ID",tgt]).astype(float).values; y=d[tgt].astype(int).values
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
fig,ax=plt.subplots(1,2,figsize=(11.5,5.2))
for p,lab,c in [(praw,"Raw","#e45756"),(pcal,"Isotonic","#4c78a8")]:
    xs,ys,ns=rel(p,yte); ax[0].plot(xs,ys,"o-",label=lab,color=c,lw=1.6,ms=5)
ax[0].plot([0,1],[0,1],"--",color="gray",label="Perfect")
ax[0].set_xlabel("Mean predicted probability"); ax[0].set_ylabel("Observed default frequency")
ax[0].set_title("Reliability diagram (Credit Card)"); ax[0].legend(loc="upper left"); ax[0].grid(alpha=0.25)
# histogram prediksi
ax[1].hist(praw,bins=30,color="#bbb",label="Raw")
ax[1].set_xlabel("Predicted probability"); ax[1].set_ylabel("Count"); ax[1].set_title("Prediction distribution"); ax[1].legend()
plt.tight_layout(); p3=os.path.join(FIG,"fig3_reliability.png"); plt.savefig(p3,dpi=150); plt.close()
rows=[]
for lab,p in [("Raw",praw),("Isotonic",pcal)]:
    xs,ys,ns=rel(p,yte)
    for a,b_,n in zip(xs,ys,ns): rows.append({"series":lab,"mean_pred":round(float(a),4),"obs_freq":round(float(b_),4),"n":n})
pd.DataFrame(rows).to_csv(os.path.join(OUT,"reliability_bins.csv"),index=False)
napm=yte.mean(); bauc=__import__("sklearn.metrics",fromlist=["roc_auc_score"]).roc_auc_score(yte,praw)
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
print(f"CreditCard: n_test={len(yte)} pos_rate={napm:.3f} | ROC-AUC {roc_auc_score(yte,praw):.4f} | PR-AUC {average_precision_score(yte,praw):.4f}")
print(f"Brier raw {brier_score_loss(yte,praw):.4f} -> isotonic {brier_score_loss(yte,pcal):.4f} | ECE raw {ece(praw,yte):.4f} -> isotonic {ece(pcal,yte):.4f}")
print("Figur ->",p3)
