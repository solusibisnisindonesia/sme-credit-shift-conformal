#!/usr/bin/env python
# Gambar 5: cakupan konformal dan tingkat gagal-bayar per tahun persetujuan (SBA 7(a)); sumber angka: hasil/fase17_T7_per_tahun.csv & fase17_T1.
import os, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
t7 = pd.read_csv(os.path.join(ROOT, "hasil", "fase17_T7_per_tahun.csv")); t1 = pd.read_csv(os.path.join(ROOT, "hasil", "fase17_T1_diskriminasi.csv"))
src_rate = float(t1.iloc[0].default_rate)
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5), dpi=200)
ax[0].plot(t7.FY, t7.cov_single, "o-", color="#1f4e79", label="Single model"); ax[0].plot(t7.FY, t7.cov_ensemble, "s--", color="#c55a11", label="Ensemble")
ax[0].axhline(0.90, color="grey", lw=1, ls=":"); ax[0].text(2005.02, 0.905, "target 0.90", fontsize=8, color="grey")
ax[0].set_xlabel("Approval fiscal year"); ax[0].set_ylabel("Conformal coverage"); ax[0].set_xticks(t7.FY); ax[0].set_ylim(0.45, 0.95); ax[0].legend(frameon=False, fontsize=8, loc="lower left"); ax[0].set_title("(a) Coverage vs temporal distance", fontsize=9)
ax[1].bar(t7.FY, t7.default_rate, color="#7f7f7f", width=0.6); ax[1].axhline(src_rate, color="#1f4e79", lw=1.2, ls="--", label="source rate (FY2000–04): %.3f" % src_rate)
ax[1].set_ylim(0, 0.50); ax[1].legend(frameon=False, fontsize=8, loc="upper left")
ax[1].set_xlabel("Approval fiscal year"); ax[1].set_ylabel("Default (charge-off) rate"); ax[1].set_xticks(t7.FY); ax[1].set_title("(b) Default rate", fontsize=9)
for a in ax: a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8)
plt.tight_layout(); out = os.path.join(ROOT, "hasil", "figur", "fig5_sba_cakupan_per_tahun.png"); plt.savefig(out); print(out)
