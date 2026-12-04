#!/usr/bin/env python
# Eksperimen A fase 2: kalibrasi + konformal (Taiwanese) & keputusan cost-sensitive (German)
# Semua angka = keluaran eksekusi nyata.
import os, json, time, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

RNG = 42
HERE = os.path.dirname(__file__); base = os.path.join(HERE, "..", "data", "uci")
OUT = os.path.join(HERE, "..", "hasil"); os.makedirs(OUT, exist_ok=True)

def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins+1); n = len(y); tot = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i+1] if i < bins-1 else p <= edges[i+1])
        if m.sum() > 0:
            tot += m.sum()/n * abs(y[m].mean() - p[m].mean())
    return tot

def gmean(y, yhat):
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0,1]).ravel()
    sens = tp/(tp+fn) if (tp+fn) else 0.0; spec = tn/(tn+fp) if (tn+fp) else 0.0
    return (sens*spec)**0.5

# ---------- BAGIAN 1: Kalibrasi + Konformal (Taiwanese Bankruptcy) ----------
df = pd.read_csv(os.path.join(base, "taiwanese+bankruptcy+prediction", "data.csv"), encoding="utf-8-sig")
tgt = [c for c in df.columns if c.lower().startswith("bankrupt")][0]
X = df.drop(columns=[tgt]).astype(float).values; y = df[tgt].astype(int).values
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.40, stratify=y, random_state=RNG)
Xca, Xte, yca, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=RNG)
clf = HistGradientBoostingClassifier(random_state=RNG).fit(Xtr, ytr)
p_raw_te = clf.predict_proba(Xte)[:,1]
# kalibrasi isotonic (fit di set kalibrasi)
p_ca_raw = clf.predict_proba(Xca)[:,1]
iso = IsotonicRegression(out_of_bounds="clip").fit(p_ca_raw, yca)
p_cal_te = np.clip(iso.predict(p_raw_te), 0, 1)
# conformal split (skor nonkonformitas = 1 - p_kelas benar), kelas-conditional
alpha = 0.10
scores = {}
for k in (0,1):
    pc = clf.predict_proba(Xca)[:,k]; s = 1 - pc; scores[k] = s[yca==k]
q = {k: np.quantile(scores[k], min(1.0, np.ceil((len(scores[k])+1)*(1-alpha))/len(scores[k])), method="higher") for k in (0,1)}
P_te = clf.predict_proba(Xte)   # kolom 0,1
# set prediksi kelas-conditional
inc0 = (1 - P_te[:,0]) <= q[0]; inc1 = (1 - P_te[:,1]) <= q[1]
covered = np.where(yte==0, inc0, inc1)
abstain = inc0 & inc1
res1 = pd.DataFrame([
 {"metrik":"Brier (raw)","nilai":brier_score_loss(yte,p_raw_te)},
 {"metrik":"Brier (kalibrasi isotonic)","nilai":brier_score_loss(yte,p_cal_te)},
 {"metrik":"ECE (raw)","nilai":ece(yte,p_raw_te)},
 {"metrik":"ECE (kalibrasi isotonic)","nilai":ece(yte,p_cal_te)},
 {"metrik":"ROC-AUC (raw)","nilai":roc_auc_score(yte,p_raw_te)},
 {"metrik":"PR-AUC (raw)","nilai":average_precision_score(yte,p_raw_te)},
 {"metrik":"Konformal coverage (target 0.90)","nilai":float(covered.mean())},
 {"metrik":"Tingkat abstensi (set 2 kelas)","nilai":float(abstain.mean())},
 {"metrik":"Coverage kelas minoritas","nilai":float(covered[yte==1].mean())},
])
res1.to_csv(os.path.join(OUT,"kalibrasi_conformal_taiwanese.csv"), index=False)

# ---------- BAGIAN 2: Keputusan cost-sensitive (German Credit, biaya 1:5) ----------
gd = pd.read_csv(os.path.join(base,"statlog+german+credit+data","german.data"), sep=" ", header=None,
                 names=[f"A{i}" for i in range(1,21)]+["class"])
gd["y"] = (gd["class"]==2).astype(int)   # 1 = bad (default)
Xg = gd.drop(columns=["class","y"]).copy()
cat = [c for c in Xg.columns if Xg[c].astype(str).str.startswith("A").any()]
for c in cat: Xg[c] = Xg[c].astype(str)
Xg[cat] = OrdinalEncoder().fit_transform(Xg[cat])
Xg = Xg.astype(float).values; yg = gd["y"].values
Xgtr, Xgte, ygtr, ygte = train_test_split(Xg, yg, test_size=0.30, stratify=yg, random_state=RNG)
gm = HistGradientBoostingClassifier(random_state=RNG).fit(Xgtr, ygtr)
pg = gm.predict_proba(Xgte)[:,1]
C_FN, C_FP = 5.0, 1.0   # bad→good=5 ; good→bad=1 (matriks biaya resmi UCI German)
def exp_cost(p, y, thr, cfn=C_FN, cfp=C_FP):
    yh = (p >= thr).astype(int)
    return float((cfp*((yh==1)&(y==0)) + cfn*((yh==0)&(y==1))).mean())
thr_star = C_FP/(C_FP+C_FN)
costs = {}
for name, thr in [("threshold 0.5",0.5),("ROC-optimal (Youden)",None),("cost-optimal (1/6)",thr_star)]:
    if thr is None:
        from sklearn.metrics import roc_curve
        fpr,tpr,th = roc_curve(ygte,pg); thr = th[np.argmax(tpr-fpr)]
    costs[name] = exp_cost(pg, ygte, thr)
opt = min(costs.values())
res2 = pd.DataFrame([{"strategi":k,"threshold":(C_FP/(C_FP+C_FN) if "cost-optimal" in k else ""),
                      "expected_cost":v,"regret_vs_best":v-opt} for k,v in costs.items()])
res2.to_csv(os.path.join(OUT,"cost_sensitive_german.csv"), index=False)
# sensitivitas rasio biaya pada Taiwanese (asumsi, dinyatakan)
sens = []
for cfn,cfp in [(1,1),(5,1),(10,1),(20,1)]:
    t = cfp/(cfp+cfn)
    p_t = clf.predict_proba(Xte)[:,1]
    sens.append({"C_FN:C_FP":f"{cfn}:{cfp}","thr_opt":round(t,4),"thr_0.5_cost":round(exp_cost(p_t,yte,0.5,cfn,cfp),4),"thr_opt_cost":round(exp_cost(p_t,yte,t,cfn,cfp),4)})
pd.DataFrame(sens).to_csv(os.path.join(OUT,"sensitivitas_biaya_taiwanese.csv"), index=False)

json.dump({"bagian1_dataset":"Taiwanese (n_train %d/cal %d/test %d)"%(len(ytr),len(yca),len(yte)),
           "bagian2_dataset":"German (n_train %d/test %d)"%(len(ygtr),len(ygte)),
           "alpha_conformal":alpha,"C_FN":C_FN,"C_FP":C_FP,"seed":RNG,"ts":time.strftime("%Y-%m-%d %H:%M:%S")},
          open(os.path.join(OUT,"info-run_A_fase2.json"),"w"), indent=1)

print("=== BAGIAN 1: Kalibrasi + Konformal (Taiwanese) ===")
print(res1.to_string(index=False))
print("\n=== BAGIAN 2: Cost-sensitive (German, biaya FN:FP = 5:1) ===")
print(res2.to_string(index=False))
print("\n=== Sensitivitas rasio biaya (Taiwanese; asumsi) ===")
print(pd.DataFrame(sens).to_string(index=False))
