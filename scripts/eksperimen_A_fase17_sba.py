#!/usr/bin/env python
# Fase 17: setelan shift KEDUA = SBA 7(a) FOIA, shift temporal (tahun persetujuan). Protokol ditetapkan sebelum dijalankan
# (lit/dataset-shift-kedua-SBA.md): sumber FY2000-2004; uji A = FY2006-2008; uji B = FY2009; FY2005 = penyangga (hanya deskriptif).
# Logika model/konformal/biaya identik dengan protokol P3 (fase6/16) agar sebanding.
import os, json, time, warnings, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")

RNG = 42; ALPHA = 0.10; M = 18; N_SRC = 30000; N_A = 60000; N_BUF = 30000; NBOOT = 1000
C_FN, C_FP, C_REV = 5.0, 1.0, 1.0
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "hasil"); CSV = os.path.join(ROOT, "data", "sba", "FOIA_7a_FY2000_FY2009_asof_260930.csv")
t0 = time.time()
def log(*a): print("[%5.0fs]" % (time.time() - t0), *a, flush=True)

# ---------- data (tanpa kolom identitas / bocoran) ----------
use = ["ApprovalFY","LoanStatus","GrossApproval","SBAGuaranteedApproval","TermInMonths","NaicsCode","BusinessType","BusinessAge",
       "JobsSupported","CollateralInd","ProcessingMethod","RevolverStatus","BorrState"]
d = pd.read_csv(CSV, usecols=use, dtype=str, low_memory=False)
for c in d.columns: d[c] = d[c].str.strip()
d["LoanStatus"] = d["LoanStatus"].str.replace(" ", "", regex=False)           # data mentah: 'P I F'
d = d[d.LoanStatus.isin(["PIF", "CHGOFF"])].reset_index(drop=True)
d["y"] = (d.LoanStatus == "CHGOFF").astype(int); d["FY"] = d.ApprovalFY.astype(int)
for c in ["GrossApproval","SBAGuaranteedApproval","TermInMonths","JobsSupported"]: d[c] = pd.to_numeric(d[c], errors="coerce")
d["naics2"] = d.NaicsCode.str[:2]
CAT = ["naics2","BusinessType","BusinessAge","CollateralInd","ProcessingMethod","RevolverStatus","BorrState"]
for c in CAT: d[c] = d[c].fillna("NA")
src = d[d.FY.between(2000, 2004)]; log("sumber FY2000-04: %d | default %.4f" % (len(src), src.y.mean()))

rs = np.random.RandomState(RNG)
i_tr, i_rest = train_test_split(src.index.values, train_size=N_SRC, stratify=src.y, random_state=RNG)
i_ca, i_rest = train_test_split(i_rest, train_size=N_SRC, stratify=d.loc[i_rest, "y"], random_state=RNG)
i_in, _ = train_test_split(i_rest, train_size=N_SRC, stratify=d.loc[i_rest, "y"], random_state=RNG)
poolA = d[d.FY.between(2006, 2008)].index.values; i_A = rs.choice(poolA, N_A, replace=False)
i_B = d[d.FY == 2009].index.values
i_buf = rs.choice(d[d.FY == 2005].index.values, N_BUF, replace=False)

med = d.loc[i_tr, ["GrossApproval","SBAGuaranteedApproval","TermInMonths","JobsSupported"]].median()
enc = OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False).fit(d.loc[i_tr, CAT])
def design(idx):
    x = d.loc[idx]; g = x.GrossApproval.fillna(med.GrossApproval); s = x.SBAGuaranteedApproval.fillna(med.SBAGuaranteedApproval)
    num = np.c_[np.log1p(g), (s / g.clip(lower=1)).clip(0, 1), x.TermInMonths.fillna(med.TermInMonths), np.log1p(x.JobsSupported.fillna(med.JobsSupported).clip(lower=0))]
    return np.c_[num, enc.transform(x[CAT])].astype(float)
SETS = {"cal": i_ca, "ind": i_in, "A": i_A, "B": i_B, "buf2005": i_buf}
X = {k: design(v) for k, v in SETS.items()}; Y = {k: d.loc[v, "y"].values for k, v in SETS.items()}; FYs = {k: d.loc[v, "FY"].values for k, v in SETS.items()}
Xtr, ytr = design(i_tr), d.loc[i_tr, "y"].values
log("design", Xtr.shape, {k: (len(v), round(float(Y[k].mean()), 4)) for k, v in SETS.items()})

# ---------- modelkan (cache prediksi) ----------
def fam(k, s):
    if k % 3 == 0: return HistGradientBoostingClassifier(random_state=RNG + s)
    if k % 3 == 1: return RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced_subsample", random_state=RNG + s)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
cache = os.path.join(ROOT, "data", "sba", "fase17_preds.npz")
if os.path.exists(cache):
    z = np.load(cache); PE = {k: z["E_" + k] for k in SETS}; PS = {k: z["S_" + k] for k in SETS}; log("cache prediksi dipakai")
else:
    idx = np.arange(len(ytr)); ms = []
    for k in range(M):
        b = np.random.RandomState(RNG + k).choice(idx, len(idx), replace=True); ms.append(fam(k, k).fit(Xtr[b], ytr[b])); log("anggota", k + 1, "/", M)
    single = HistGradientBoostingClassifier(random_state=RNG).fit(Xtr, ytr)
    PE = {k: np.stack([m.predict_proba(X[k])[:, 1] for m in ms]) for k in SETS}; PS = {k: single.predict_proba(X[k])[:, 1] for k in SETS}
    np.savez_compressed(cache, **{"E_" + k: PE[k] for k in SETS}, **{"S_" + k: PS[k] for k in SETS}); log("prediksi disimpan")
pm = {k: PE[k].mean(0) for k in SETS}; pu = {k: PE[k].std(0) for k in SETS}

# ---------- util ----------
def ece(p, y, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1); e = 0.0
    for i in range(nb):
        m = b == i
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)
def pk(P, k): return P if k == 1 else (1 - P)
def qhat(pc, zc, yc, alpha):
    q = {}
    for k in (0, 1):
        i = yc == k; s = (1 - pk(pc, k)[i]) / (zc[i] + 1e-6); n = len(s)
        q[k] = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
    return q
def conf(pc, zc, yc, pt, zt, yt, alpha=ALPHA):
    q = qhat(pc, zc, yc, alpha)
    i0 = ((1 - pk(pt, 0)) / (zt + 1e-6)) <= q[0]; i1 = ((1 - pk(pt, 1)) / (zt + 1e-6)) <= q[1]
    cov = np.where(yt == 0, i0, i1); rev = (i0 & i1) | (~i0 & ~i1); yh = np.where(i1 & ~i0, 1, 0)
    cost = (C_FP * ((yh == 1) & (yt == 0) & ~rev) + C_FN * ((yh == 0) & (yt == 1) & ~rev) + C_REV * rev).mean()
    return dict(cov=cov, rev=rev, abst=(i0 & i1), cost=float(cost))
def summ(r, yt):
    return dict(coverage=float(r["cov"].mean()), cov_default=float(r["cov"][yt == 1].mean()), cov_repaid=float(r["cov"][yt == 0].mean()),
                review=float(r["rev"].mean()), abstain=float(r["abst"].mean()), exp_cost=r["cost"])
def boot_ci(v, n=NBOOT, seed=RNG):
    r = np.random.RandomState(seed); m = len(v); b = np.array([v[r.randint(0, m, m)].mean() for _ in range(n)]); return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

TEST = ["ind", "A", "B"]; LAB = {"ind": "in-distribution (FY2000-04)", "A": "shift A (FY2006-08)", "B": "shift B (FY2009)", "buf2005": "buffer FY2005 (deskriptif)"}
# ===== T1: diskriminasi & prior =====
rows = []
for k in ["ind", "A", "B", "buf2005"]:
    y = Y[k]; rows.append(dict(set=LAB[k], n=len(y), default_rate=round(float(y.mean()), 4),
        roc_single=round(roc_auc_score(y, PS[k]), 4), pr_single=round(average_precision_score(y, PS[k]), 4),
        roc_ens=round(roc_auc_score(y, pm[k]), 4), pr_ens=round(average_precision_score(y, pm[k]), 4), brier_single=round(brier_score_loss(y, PS[k]), 4)))
T1 = pd.DataFrame(rows); T1.to_csv(os.path.join(OUT, "fase17_T1_diskriminasi.csv"), index=False); log("T1\n" + T1.to_string(index=False))
# PR-AUC bootstrap CI pada shift A/B (single)
prci = {}
for k in ["A", "B"]:
    r = np.random.RandomState(RNG); y = Y[k]; s = PS[k]; b = []
    for _ in range(NBOOT):
        j = r.randint(0, len(y), len(y)); b.append(average_precision_score(y[j], s[j]))
    prci[k] = (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
log("PR-AUC single CI", prci)
# kontrol prevalensi: subsampling uji ke prevalensi sumber
ctrl = {}
for k in ["A", "B"]:
    y = Y[k]; p_src = float(Y["cal"].mean()); pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]; r = np.random.RandomState(RNG); v = []
    for _ in range(100):
        npos = int(round(p_src / (1 - p_src) * len(neg))); j = np.r_[r.choice(pos, min(npos, len(pos)), replace=False), neg]
        v.append(average_precision_score(y[j], PS[k][j]))
    ctrl[k] = (float(np.mean(v)), float(average_precision_score(y, PS[k])))
log("kontrol prevalensi (PR-AUC pada prevalensi-sumber vs native):", ctrl)

# ===== T2: kalibrasi (isotonik dari split kalibrasi) =====
iso = IsotonicRegression(out_of_bounds="clip").fit(PS["cal"], Y["cal"]); PC = {k: iso.predict(PS[k]) for k in SETS}
rows = []
for k in TEST:
    y = Y[k]; rows.append(dict(set=LAB[k], brier_raw=round(brier_score_loss(y, PS[k]), 4), brier_iso=round(brier_score_loss(y, PC[k]), 4),
        ece_raw=round(ece(PS[k], y), 4), ece_iso=round(ece(PC[k], y), 4), mean_pred_iso=round(float(PC[k].mean()), 4), default_rate=round(float(y.mean()), 4)))
T2 = pd.DataFrame(rows); T2.to_csv(os.path.join(OUT, "fase17_T2_kalibrasi.csv"), index=False); log("T2\n" + T2.to_string(index=False))

# ===== T3: biaya keputusan (FN:FP = 5:1) =====
def ec(p, y, t): yh = (p >= t).astype(int); return float((C_FP * ((yh == 1) & (y == 0)) + C_FN * ((yh == 0) & (y == 1))).mean())
rows = []; ts = np.round(np.arange(0.02, 0.98, 0.01), 2)
for k in TEST:
    y = Y[k]; best = min(ts, key=lambda t: ec(PC[k], y, t))
    rows.append(dict(set=LAB[k], ec_t05_raw=round(ec(PS[k], y, 0.5), 4), ec_t05_cal=round(ec(PC[k], y, 0.5), 4), ec_tstar_cal=round(ec(PC[k], y, 1 / 6), 4),
                     oracle_t=float(best), ec_oracle=round(ec(PC[k], y, best), 4), ec_all_approve=round(float((C_FN * y).mean()), 4)))
T3 = pd.DataFrame(rows); T3.to_csv(os.path.join(OUT, "fase17_T3_biaya.csv"), index=False); log("T3\n" + T3.to_string(index=False))

# ===== T4: konformal =====
ones = lambda a: np.ones_like(a); prm = np.random.RandomState(RNG)
schemes = {"single, standard": (PS, {k: ones(PS[k]) for k in SETS}), "ensemble, standard": (pm, {k: ones(pm[k]) for k in SETS}),
           "ensemble, dispersion-weighted": (pm, pu), "ensemble, u permuted": (pm, {k: prm.permutation(pu[k]) for k in SETS})}
rows = []; CIs = {}
for name, (P, Z) in schemes.items():
    for k in TEST:
        r = conf(P["cal"], Z["cal"], Y["cal"], P[k], Z[k], Y[k]); s = summ(r, Y[k]); lo, hi = boot_ci(r["cov"].astype(float)); CIs[(name, k)] = (lo, hi)
        rows.append(dict(scheme=name, set=LAB[k], **{a: round(b, 4) for a, b in s.items()}, cov_lo=round(lo, 4), cov_hi=round(hi, 4)))
T4 = pd.DataFrame(rows); T4.to_csv(os.path.join(OUT, "fase17_T4_konformal.csv"), index=False); log("T4\n" + T4.to_string(index=False))

# ===== T5: deteksi error (dispersi vs margin) =====
rows = []
for k in TEST:
    err = ((pm[k] >= 0.5).astype(int) != Y[k]).astype(int); marg = 1 - np.abs(pm[k] - 0.5) * 2
    rows.append(dict(set=LAB[k], err_rate=round(float(err.mean()), 4), auc_u=round(roc_auc_score(err, pu[k]), 4), auc_margin=round(roc_auc_score(err, marg), 4),
                     spearman_u_margin=round(float(spearmanr(pu[k], marg)[0]), 4)))
T5 = pd.DataFrame(rows); T5.to_csv(os.path.join(OUT, "fase17_T5_deteksi_error.csv"), index=False); log("T5\n" + T5.to_string(index=False))

# ===== T6: frontier coverage-review (alpha oracle) pada A dan B =====
rows = []
for name, (P, Z) in schemes.items():
    for k in ["A", "B"]:
        for a in np.round(np.arange(0.01, 0.61, 0.01), 2):
            s = summ(conf(P["cal"], Z["cal"], Y["cal"], P[k], Z[k], Y[k], a), Y[k]); rows.append(dict(scheme=name, set=LAB[k], alpha=a, **{x: round(y_, 4) for x, y_ in s.items()}))
FR = pd.DataFrame(rows); FR.to_csv(os.path.join(OUT, "fase17_T6_frontier_lengkap.csv"), index=False)
rows = []
for (name, st), g in FR.groupby(["scheme", "set"]):
    ok = g[g.coverage >= 0.90]
    if len(ok): b = ok.sort_values("review").iloc[0]; rows.append(dict(scheme=name, set=st, alpha=b.alpha, coverage=b.coverage, cov_default=b.cov_default, review=b.review, exp_cost=b.exp_cost))
    else: rows.append(dict(scheme=name, set=st, alpha=None, coverage=float(g.coverage.max()), cov_default=None, review=None, exp_cost=None))
T6 = pd.DataFrame(rows); T6.to_csv(os.path.join(OUT, "fase17_T6_frontier_ringkas.csv"), index=False); log("T6\n" + T6.to_string(index=False))

# ===== T7: deskriptif per tahun (eksploratori; FY2005 di luar protokol) =====
rows = []
r_std = {k: conf(pm["cal"], ones(pm["cal"]), Y["cal"], pm[k], ones(pm[k]), Y[k]) for k in ["A", "B", "buf2005"]}
r_sgl = {k: conf(PS["cal"], ones(PS["cal"]), Y["cal"], PS[k], ones(PS[k]), Y[k]) for k in ["A", "B", "buf2005"]}
for k in ["buf2005", "A", "B"]:
    for fy in sorted(set(FYs[k])):
        m = FYs[k] == fy; y = Y[k][m]
        rows.append(dict(FY=int(fy), n=int(m.sum()), default_rate=round(float(y.mean()), 4), pr_auc_single=round(average_precision_score(y, PS[k][m]), 4),
                         cov_single=round(float(r_sgl[k]["cov"][m].mean()), 4), cov_ensemble=round(float(r_std[k]["cov"][m].mean()), 4),
                         cov_default_single=round(float(r_sgl[k]["cov"][m][y == 1].mean()), 4)))
T7 = pd.DataFrame(rows); T7.to_csv(os.path.join(OUT, "fase17_T7_per_tahun.csv"), index=False); log("T7\n" + T7.to_string(index=False))

# ===== T8: robustnes terhadap undian sampel latih/kalibrasi (model tunggal, 10 seed) =====
rows = []
for sd in range(10):
    a, rest = train_test_split(src.index.values, train_size=N_SRC, stratify=src.y, random_state=100 + sd)
    c, _ = train_test_split(rest, train_size=N_SRC, stratify=d.loc[rest, "y"], random_state=100 + sd)
    mdl = HistGradientBoostingClassifier(random_state=100 + sd).fit(design(a), d.loc[a, "y"].values)
    pc_ = mdl.predict_proba(design(c))[:, 1]; yc_ = d.loc[c, "y"].values
    for k in ["A", "B"]:
        pt_ = mdl.predict_proba(X[k])[:, 1]; r = conf(pc_, ones(pc_), yc_, pt_, ones(pt_), Y[k]); rows.append(dict(seed=sd, set=LAB[k], coverage=float(r["cov"].mean()), cov_default=float(r["cov"][Y[k] == 1].mean()), review=float(r["rev"].mean())))
R8 = pd.DataFrame(rows); R8.to_csv(os.path.join(OUT, "fase17_T8_undian_seed.csv"), index=False)
T8 = R8.groupby("set").agg(coverage_mean=("coverage", "mean"), coverage_sd=("coverage", "std"), cov_default_mean=("cov_default", "mean"), cov_default_sd=("cov_default", "std"),
                           review_mean=("review", "mean"), n_ge_090=("coverage", lambda s: int((s >= 0.90).sum()))).round(4).reset_index()
T8.to_csv(os.path.join(OUT, "fase17_T8_ringkas.csv"), index=False); log("T8\n" + T8.to_string(index=False))

json.dump({"tujuan": "setelan shift kedua SBA 7(a) temporal", "seed": RNG, "alpha": ALPHA, "members": M, "n_src_each": N_SRC, "n_A": N_A, "n_buf": N_BUF,
           "n_B": int(len(i_B)), "boot": NBOOT, "costs": [C_FN, C_FP, C_REV], "pr_auc_single_ci": prci, "prevalence_control": ctrl,
           "csv": os.path.basename(CSV), "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "detik": round(time.time() - t0)},
          open(os.path.join(OUT, "info-run_A_fase17.json"), "w"), indent=1)
log("SELESAI")
