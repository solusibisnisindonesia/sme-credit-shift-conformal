#!/usr/bin/env python
# Audit kualitas dataset UCI untuk eksperimen A (SME/company credit risk)
import os, sys, pandas as pd, numpy as np
from scipy.io import arff
base = os.path.join(os.path.dirname(__file__), "..", "data", "uci")
rep = []
def line(s=""): rep.append(s); print(s)

line("# Audit Dataset — Eksperimen A (UCI)\n")
line(f"Tanggal audit: dijalankan lokal | pandas {pd.__version__}, numpy {np.__version__}\n")

# --- 1. Taiwanese Bankruptcy ---
p = os.path.join(base, "taiwanese+bankruptcy+prediction", "data.csv")
df = pd.read_csv(p, encoding="utf-8-sig")
tgt = [c for c in df.columns if c.lower().startswith("bankrupt")][0]
line(f"## 1. Taiwanese Bankruptcy Prediction (UCI 572) — level perusahaan")
line(f"- Bentuk: {df.shape[0]} baris × {df.shape[1]} kolom")
line(f"- Target `{tgt}`: {dict(df[tgt].value_counts().sort_index())}  (rasio minoritas {df[tgt].mean():.3%})")
line(f"- Missing: {int(df.isna().sum().sum())} | Duplikat baris: {int(df.duplicated().sum())}")
line(f"- Fitur numerik: {df.drop(columns=[tgt]).select_dtypes('number').shape[1]} | non-numerik: {df.drop(columns=[tgt]).select_dtypes(exclude='number').shape[1]}")
line(f"- Rentang nilai fitur (min/max sampel): {df.drop(columns=[tgt]).min().min():.2f} / {df.drop(columns=[tgt]).max().max():.2f}\n")

# --- 2. German Credit ---
g = os.path.join(base, "statlog+german+credit+data", "german.data")
cols = [f"A{i}" for i in range(1, 21)] + ["class"]
gd = pd.read_csv(g, sep=" ", header=None, names=cols)
line(f"## 2. Statlog German Credit (UCI 144) — kredit individu + MATRIKS BIAYA resmi")
line(f"- Bentuk: {gd.shape[0]} baris × {gd.shape[1]} kolom")
line(f"- Target `class`: {dict(gd['class'].value_counts().sort_index())}  (1=good, 2=bad)")
line(f"- Missing: {int(gd.isna().sum().sum())} | Duplikat: {int(gd.duplicated().sum())}")
line(f"- Atribut kategorik (A-prefix): {sum(1 for c in gd.columns[:-1] if gd[c].astype(str).str.startswith('A').all())} | numerik: {sum(1 for c in gd.columns[:-1] if pd.api.types.is_numeric_dtype(gd[c]))}")
line("- Matriks biaya resmi (dari dokumentasi UCI): salah klasifikasi bad-sebagai-good = 5× lebih mahal (1:5)\n")

# --- 3. Polish Companies Bankruptcy ---
line(f"## 3. Polish Companies Bankruptcy (UCI 365) — level perusahaan (5 horizon)")
for y in range(1, 6):
    fp = os.path.join(base, "polish+companies+bankruptcy+data", f"{y}year.arff")
    data, meta = arff.loadarff(fp)
    d = pd.DataFrame(data)
    tcol = d.columns[-1]
    d[tcol] = d[tcol].astype(int)
    line(f"- **{y}year**: {d.shape[0]} baris × {d.shape[1]} kolom | target `{tcol}`: {dict(d[tcol].value_counts().sort_index())} (minoritas {d[tcol].mean():.2%}) | missing: {int(d.isna().sum().sum())} | duplikat: {int(d.duplicated().sum())}")

line("\n## Kesesuaian dengan klaim (Opsi A: SME/perusahaan)")
line("- Taiwanese & Polish = **level perusahaan** → cocok untuk 'SME/company credit risk'.")
line("- German = kredit **individu** + **matriks biaya resmi** → dipakai untuk kalibrasi fungsi biaya asimetris (dinyatakan sebagai basis biaya, bukan UMKM).")
line("- Tidak ada dataset publik benar-benar 'UMKM' → klaim dibatasi pada SME/perusahaan.")
line("- Lisensi: ketiganya **CC BY 4.0** (DOI UCI 572/144/365).")

out = os.path.join(base, "AUDIT.md")
open(out, "w", encoding="utf-8").write("\n".join(rep))
print("\nSAVED:", os.path.abspath(out))
