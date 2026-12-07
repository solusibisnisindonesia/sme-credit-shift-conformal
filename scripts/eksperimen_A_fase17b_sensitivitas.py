#!/usr/bin/env python
# Fase 17b: uji sensitivitas SBA — buang JobsSupported (potensi pembaruan pasca-persetujuan) dan ulangi model tunggal + konformal standar.
import os, json, warnings, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")
RNG = 42; ALPHA = 0.10; N_SRC = 30000; N_A = 60000
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); OUT = os.path.join(ROOT, "hasil")
CSV = os.path.join(ROOT, "data", "sba", "FOIA_7a_FY2000_FY2009_asof_260930.csv")
use = ["ApprovalFY","LoanStatus","GrossApproval","SBAGuaranteedApproval","TermInMonths","NaicsCode","BusinessType","BusinessAge","JobsSupported","CollateralInd","ProcessingMethod","RevolverStatus","BorrState"]
d = pd.read_csv(CSV, usecols=use, dtype=str, low_memory=False)
for c in d.columns: d[c] = d[c].str.strip()
d["LoanStatus"] = d["LoanStatus"].str.replace(" ", "", regex=False); d = d[d.LoanStatus.isin(["PIF", "CHGOFF"])].reset_index(drop=True)
d["y"] = (d.LoanStatus == "CHGOFF").astype(int); d["FY"] = d.ApprovalFY.astype(int)
for c in ["GrossApproval","SBAGuaranteedApproval","TermInMonths","JobsSupported"]: d[c] = pd.to_numeric(d[c], errors="coerce")
d["naics2"] = d.NaicsCode.str[:2]
CAT = ["naics2","BusinessType","BusinessAge","CollateralInd","ProcessingMethod","RevolverStatus","BorrState"]
for c in CAT: d[c] = d[c].fillna("NA")
src = d[d.FY.between(2000, 2004)]; rs = np.random.RandomState(RNG)
i_tr, i_rest = train_test_split(src.index.values, train_size=N_SRC, stratify=src.y, random_state=RNG)
i_ca, _ = train_test_split(i_rest, train_size=N_SRC, stratify=d.loc[i_rest, "y"], random_state=RNG)
i_A = rs.choice(d[d.FY.between(2006, 2008)].index.values, N_A, replace=False)   # sama urutan RNG dengan fase17? pakai undian terpisah di bawah
# Samakan undian uji A dengan fase17: ulangi urutan rs persis
rs = np.random.RandomState(RNG); _ = None
i_tr, i_rest = train_test_split(src.index.values, train_size=N_SRC, stratify=src.y, random_state=RNG)
i_ca, i_rest = train_test_split(i_rest, train_size=N_SRC, stratify=d.loc[i_rest, "y"], random_state=RNG)
i_in, _ = train_test_split(i_rest, train_size=N_SRC, stratify=d.loc[i_rest, "y"], random_state=RNG)
i_A = rs.choice(d[d.FY.between(2006, 2008)].index.values, N_A, replace=False); i_B = d[d.FY == 2009].index.values
med = d.loc[i_tr, ["GrossApproval","SBAGuaranteedApproval","TermInMonths","JobsSupported"]].median()
enc = OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False).fit(d.loc[i_tr, CAT])
def design(idx, jobs):
    x = d.loc[idx]; g = x.GrossApproval.fillna(med.GrossApproval); s = x.SBAGuaranteedApproval.fillna(med.SBAGuaranteedApproval)
    cols = [np.log1p(g), (s / g.clip(lower=1)).clip(0, 1), x.TermInMonths.fillna(med.TermInMonths)]
    if jobs: cols.append(np.log1p(x.JobsSupported.fillna(med.JobsSupported).clip(lower=0)))
    return np.c_[np.column_stack(cols), enc.transform(x[CAT])].astype(float)
def pk(P, k): return P if k == 1 else (1 - P)
rows = []
for jobs in (True, False):
    m = HistGradientBoostingClassifier(random_state=RNG).fit(design(i_tr, jobs), d.loc[i_tr, "y"].values)
    pc = m.predict_proba(design(i_ca, jobs))[:, 1]; yc = d.loc[i_ca, "y"].values; q = {}
    for k in (0, 1):
        s = (1 - pk(pc, k)[yc == k]); n = len(s); q[k] = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher")
    for name, idx in [("in-distribution", i_in), ("shift A", i_A), ("shift B", i_B)]:
        y = d.loc[idx, "y"].values; p = m.predict_proba(design(idx, jobs))[:, 1]
        i0 = (1 - pk(p, 0)) <= q[0]; i1 = (1 - pk(p, 1)) <= q[1]; cov = np.where(y == 0, i0, i1); rev = (i0 & i1) | (~i0 & ~i1)
        rows.append(dict(with_JobsSupported=jobs, set=name, roc_auc=round(roc_auc_score(y, p), 4), pr_auc=round(average_precision_score(y, p), 4),
                         coverage=round(float(cov.mean()), 4), cov_default=round(float(cov[y == 1].mean()), 4), cov_repaid=round(float(cov[y == 0].mean()), 4), review=round(float(rev.mean()), 4)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "fase17b_sensitivitas_jobs.csv"), index=False); print(R.to_string(index=False))
