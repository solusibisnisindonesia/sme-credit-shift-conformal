#!/usr/bin/env python
# Uji kelayakan data SBA 7(a) FOIA (FY2000-2009): label, sebaran per tahun, kelengkapan fitur. Tanpa membaca nama/alamat peminjam.
import pandas as pd, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
cols = ["ApprovalFY","ApprovalDate","LoanStatus","GrossApproval","SBAGuaranteedApproval","TermInMonths","NaicsCode","BusinessType","BusinessAge",
        "JobsSupported","CollateralInd","FixedorVariableInterestInd","InitialInterestRate","ProcessingMethod","FranchiseCode","BorrState","RevolverStatus"]
d = pd.read_csv(os.path.join(ROOT, "data", "sba", "FOIA_7a_FY2000_FY2009_asof_260930.csv"), usecols=cols, dtype=str, low_memory=False)
d["LoanStatus"] = d["LoanStatus"].str.replace(" ", "", regex=False)      # data mentah menulis 'P I F'
print("baris:", len(d)); print(d.LoanStatus.value_counts(dropna=False).to_string())
c = d[d.LoanStatus.isin(["PIF", "CHGOFF"])].copy(); c["y"] = (c.LoanStatus == "CHGOFF").astype(int)
t = c.groupby("ApprovalFY").y.agg(["size", "mean"]); t.columns = ["n_resolved", "default_rate"]; print(t.round(4).to_string())
print("\nmissing % (baris resolved):"); print((c[cols[3:]].isna().mean() * 100).round(1).to_string())
print("\nBusinessAge:", c.BusinessAge.value_counts().head(6).to_dict())
