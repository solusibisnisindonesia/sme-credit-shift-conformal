#!/usr/bin/env python
# Figur eksperimen A — dari CSV hasil nyata
import os, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=os.path.dirname(__file__); OUT=os.path.join(HERE,"..","hasil"); FIG=os.path.join(HERE,"..","hasil","figur"); os.makedirs(FIG,exist_ok=True)

# Fig 1: konformal standar vs berbobot (fase 6)
df=pd.read_csv(os.path.join(OUT,"ensemble_beragam_dan_konformal_berbobot.csv"))
labels=[f"{r.metode}\n{r.setup}" for r in df.itertuples()]
fig,ax=plt.subplots(1,3,figsize=(13,4))
x=np.arange(len(df)); w=0.6
ax[0].bar(x, df.coverage, w, color="#4c78a8"); ax[0].axhline(0.90,ls="--",c="red",lw=1); ax[0].set_ylim(0,1)
ax[0].set_title("Coverage (target 0.90)"); ax[0].set_xticks(x); ax[0].set_xticklabels(labels,fontsize=7,rotation=0)
ax[1].bar(x, df.minority, w, color="#f58518"); ax[1].axhline(0.90,ls="--",c="red",lw=1); ax[1].set_ylim(0,1)
ax[1].set_title("Coverage kelas minoritas"); ax[1].set_xticks(x); ax[1].set_xticklabels(labels,fontsize=7)
ax[2].bar(x, df.abstain, w, color="#54a24b"); ax[2].set_ylim(0,1)
ax[2].set_title("Tingkat abstensi"); ax[2].set_xticks(x); ax[2].set_xticklabels(labels,fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"fig1_konformal_standar_vs_berbobot.png"),dpi=140); plt.close()

# Fig 2: transfer lintas-horizon (fase 3) — ROC-AUC/PR-AUC
t=pd.read_csv(os.path.join(OUT,"cross_horizon_transfer.csv"))
b=pd.read_csv(os.path.join(OUT,"polish_baseline.csv"))
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].bar(b.horizon,b.pr_auc,color="#4c78a8"); ax[0].set_title("PR-AUC per horizon (Polish)"); ax[0].set_ylim(0,1)
for i,v in enumerate(b.pr_auc): ax[0].text(i,v+0.02,f"{v:.2f}",ha="center",fontsize=8)
names=["train 1yr→test 5yr","in-dataset 5yr"]
vals=[t.pr_auc[0], 0.7687]
ax[1].bar(names,vals,color=["#e45756","#54a24b"]); ax[1].set_title("PR-AUC: transfer vs in-dataset"); ax[1].set_ylim(0,1)
for i,v in enumerate(vals): ax[1].text(i,v+0.02,f"{v:.3f}",ha="center",fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"fig2_transfer_lintas_horizon.png"),dpi=140); plt.close()

print("Figur disimpan di", os.path.abspath(FIG))
for f in os.listdir(FIG): print(" -", f)
