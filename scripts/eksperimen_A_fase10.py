#!/usr/bin/env python
# Fase 10 (v2) — MEMAKAI PROTOKOL FASE6 PERSIS agar konsisten dgn manuskrip.
# (A) titik operasi terkendali-anggaran pada shift
# (B) bootstrap CI untuk klaim kunci
# (C) pembanding skema konformal (standar / cost-sensitive / berbobot-dispersi)
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score

RNG = 42
HERE = os.path.dirname(os.path.abspath(__file__))
UCI  = os.path.join(HERE, "..", "data", "uci")
POL  = os.path.join(UCI, "polish+companies+bankruptcy+data")
OUT  = os.path.join(HERE, "..", "hasil")
C_FN, C_FP, C_REV = 5.0, 1.0, 1.0
TSTAR = C_FP / (C_FP + C_FN)
ALPHA = 0.10

def load_pol(y):
    d = pd.DataFrame(arff.loadarff(os.path.join(POL, f"{y}year.arff"))[0]); t = d.columns[-1]
    d[t] = d[t].astype(int); d = d.drop_duplicates()
    X = d.drop(columns=[t]); X = X.fillna(X.median(numeric_only=True))
    return X.values.astype(float), d[t].values

# ---- protokol split fase6 (identik) ----
X1, y1 = load_pol(1); X5, y5 = load_pol(5)
Xa, Xb, ya, yb = train_test_split(X1, y1, test_size=0.40, stratify=y1, random_state=RNG)
Xtr, Xca, ytr, yca = train_test_split(Xa, ya, test_size=0.25, stratify=ya, random_state=RNG)
Xind, _, yind, _ = train_test_split(Xb, yb, test_size=0.5, stratify=yb, random_state=RNG)

def fam(k, s):
    if k % 3 == 0: return HistGradientBoostingClassifier(random_state=RNG + s)
    if k % 3 == 1: return RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced_subsample", random_state=RNG + s)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))

def ens(X, members=18):
    idx = np.arange(len(ytr)); Ps = []
    for k in range(members):
        b = np.random.RandomState(RNG + k).choice(idx, len(idx), replace=True)
        Ps.append(fam(k, k).fit(Xtr[b], ytr[b]).predict_proba(X)[:, 1])
    P = np.stack(Ps); return P.mean(0), P.std(0)

pca, uca = ens(Xca); pind, uind = ens(Xind); pte, ute = ens(X5)

def pk(P, k): return P if k == 1 else (1 - P)
def q_of(normalize):
    q = {}
    for k in (0, 1):
        idx = yca == k; den = (uca[idx] + 1e-6) if normalize else 1.0
        s = (1 - pk(pca, k)[idx]) / den; n = len(s)
        q[k] = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher")
    return q
q_std = q_of(False); q_wgt = q_of(True)

def sets(P, u, q, normalize):
    den = (u + 1e-6) if normalize else 1.0
    i0 = ((1 - pk(P, 0)) / den) <= q[0]; i1 = ((1 - pk(P, 1)) / den) <= q[1]
    return i0, i1

def eval_sets(i0, i1, y, tag):
    cov = np.where(y == 0, i0, i1); both = i0 & i1; emp = (~i0) & (~i1); rev = both | emp
    yh = np.where(i1 & ~i0, 1, 0)
    c = C_FP * ((yh == 1) & (y == 0) & ~rev) + C_FN * ((yh == 0) & (y == 1) & ~rev) + C_REV * rev   # review menyelesaikan kasus
    return {"skema": tag, "coverage": round(float(cov.mean()), 4), "minority": round(float(cov[y == 1].mean()), 4),
            "abstain": round(float(both.mean()), 4), "empty": round(float(emp.mean()), 4), "exp_cost": round(float(c.mean()), 4)}

# ================= C. pembanding konformal (shift) =================
s0, s1 = sets(pte, ute, q_std, False)
w0, w1 = sets(pte, ute, q_wgt, True)
sc_ca = np.where(yca == 1, C_FN * (1 - pca), C_FP * pca)
q_cs = np.quantile(sc_ca, min(1.0, np.ceil((len(sc_ca) + 1) * (1 - ALPHA)) / len(sc_ca)), method="higher")
cs0 = (C_FP * pte) <= q_cs; cs1 = (C_FN * (1 - pte)) <= q_cs
rowsC = [eval_sets(s0, s1, y5, "konformal standar (class-conditional)"),
         eval_sets(cs0, cs1, y5, "konformal cost-sensitive (Singh-style)"),
         eval_sets(w0, w1, y5, "konformal berbobot-dispersi (usulan)")]
pd.DataFrame(rowsC).to_csv(os.path.join(OUT, "fase10_conformal_pembanding.csv"), index=False)

# ================= A. titik operasi terkendali-anggaran =================
iso = IsotonicRegression(out_of_bounds="clip").fit(pca, yca)
p5cal = np.clip(iso.predict(pte), 0, 1)
def ec(p, y, thr, rev=None):
    yh = (p >= thr).astype(int)
    c = C_FP * ((yh == 1) & (y == 0)) + C_FN * ((yh == 0) & (y == 1))
    if rev is not None: c = np.where(rev, C_REV, c)
    return float(np.asarray(c, float).mean())
conf_ambiguity = (q_std[0] - pte) + (q_std[1] - (1 - pte))   # makin besar = makin dekat region "dua kelas"
rngA = np.random.RandomState(RNG)
pol = {"acak (random)": rngA.random(len(y5)), "margin (1-|2p-1|)": 1 - np.abs(2 * p5cal - 1),
       "dispersi ensemble (u)": ute, "ambigu konformal": conf_ambiguity}
rowsA = [{"policy": "— tanpa abstensi", "budget": 0.0, "exp_cost": round(ec(p5cal, y5, TSTAR), 4), "note": "kalibrasi+ambang cost-optimal"},
         {"policy": "— tanpa abstensi", "budget": 0.0, "exp_cost": round(ec(p5cal, y5, 0.5), 4), "note": "threshold 0.5"}]
for name, sc in pol.items():
    order = np.argsort(-sc)
    for B in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]:
        k = int(round(B * len(y5))); rev = np.zeros(len(y5), bool); rev[order[:k]] = True
        rowsA.append({"policy": name, "budget": B, "exp_cost": round(ec(p5cal, y5, TSTAR, rev), 4), "note": "review menyelesaikan kasus"})
pd.DataFrame(rowsA).to_csv(os.path.join(OUT, "fase10_budget_tradeoff.csv"), index=False)

# ================= B. bootstrap CI =================
def boot(fn, n, B=1000, seed=RNG):
    rng = np.random.RandomState(seed); v = np.array([fn(rng.randint(0, n, n)) for _ in range(B)])
    return round(float(np.mean(v)), 4), round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)

gd = pd.read_csv(os.path.join(UCI, "statlog+german+credit+data", "german.data"), sep=" ", header=None,
                 names=[f"A{i}" for i in range(1, 21)] + ["class"])
gd["y"] = (gd["class"] == 2).astype(int)
Xg = gd.drop(columns=["class", "y"]).copy()
cat = [c for c in Xg.columns if Xg[c].astype(str).str.startswith("A").any()]
for c in cat: Xg[c] = Xg[c].astype(str)
Xg[cat] = OrdinalEncoder().fit_transform(Xg[cat]); Xg = Xg.astype(float).values; yg = gd["y"].values
Xgtr, Xgte, ygtr, ygte = train_test_split(Xg, yg, test_size=0.30, stratify=yg, random_state=RNG)
pg = HistGradientBoostingClassifier(random_state=RNG).fit(Xgtr, ygtr).predict_proba(Xgte)[:, 1]
ec50, ecopt = ec(pg, ygte, 0.5), ec(pg, ygte, TSTAR)
d_g = boot(lambda ix: ec(pg[ix], ygte[ix], 0.5) - ec(pg[ix], ygte[ix], TSTAR), len(ygte))
cov_std = np.where(y5 == 0, s0, s1); cov_wgt = np.where(y5 == 0, w0, w1); n5 = len(y5)
d_cs = boot(lambda ix: cov_std[ix].mean(), n5)
d_cw = boot(lambda ix: cov_wgt[ix].mean(), n5)
# PR-AUC: pakai PROTOKOL FASE3 agar identik dgn manuskrip (HistGB)
m_tr = HistGradientBoostingClassifier(random_state=RNG).fit(X1, y1)
p_tr = m_tr.predict_proba(X5)[:, 1]                                   # transfer: expect 0.4502
X5tr, X5te, y5tr, y5te = train_test_split(X5, y5, test_size=0.30, stratify=y5, random_state=RNG)
p_in = HistGradientBoostingClassifier(random_state=RNG).fit(X5tr, y5tr).predict_proba(X5te)[:, 1]  # expect 0.7687
d_pr = boot(lambda ix: average_precision_score(y5[ix], p_tr[ix]), n5)
rowsB = [
 {"klaim": "German: EC(0.5)-EC(cost-optimal)", "titik": round(ec50 - ecopt, 4), "ci_low": d_g[1], "ci_high": d_g[2]},
 {"klaim": "Coverage standar (shift)", "titik": d_cs[0], "ci_low": d_cs[1], "ci_high": d_cs[2]},
 {"klaim": "Coverage berbobot-dispersi (shift)", "titik": d_cw[0], "ci_low": d_cw[1], "ci_high": d_cw[2]},
 {"klaim": "PR-AUC transfer 1yr->5yr (HistGB)", "titik": round(average_precision_score(y5, p_tr), 4), "ci_low": d_pr[1], "ci_high": d_pr[2]},
 {"klaim": "PR-AUC in-dataset 5yr (HistGB, referensi)", "titik": round(average_precision_score(y5te, p_in), 4), "ci_low": None, "ci_high": None},
]
pd.DataFrame(rowsB).to_csv(os.path.join(OUT, "fase10_bootstrap_ci.csv"), index=False)

json.dump({"protokol": "identik fase6 (ensemble raw HistGB/RF/LogReg, Xind/Xca/X5)", "biaya": "FN:FP:REV=5:1:1",
           "alpha": ALPHA, "members": 18, "bootstrap_B": 1000, "seed": RNG, "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(os.path.join(OUT, "info-run_A_fase10.json"), "w"), indent=1)

print("=== CHECK konsistensi dgn manuskrip ===")
print("konformal standar shift : %.4f (manuskrip 0.8896)" % cov_std.mean())
print("konformal berbobot shift: %.4f (manuskrip 0.9149)" % cov_wgt.mean())
print("German EC(0.5)=%.4f EC(opt)=%.4f diff=%.4f (manuskrip 0.9567/0.6100/0.3467)" % (ec50, ecopt, ec50 - ecopt))
print("PR-AUC in-dataset 5yr=%.4f | transfer=%.4f (manuskrip 0.7687/0.4502)" % (average_precision_score(y5te, p_in), average_precision_score(y5, p_tr)))
print("\n=== A. Trade-off anggaran ==="); print(pd.DataFrame(rowsA).to_string(index=False))
print("\n=== B. Bootstrap CI ==="); print(pd.DataFrame(rowsB).to_string(index=False))
print("\n=== C. Pembanding konformal ==="); print(pd.DataFrame(rowsC).to_string(index=False))
