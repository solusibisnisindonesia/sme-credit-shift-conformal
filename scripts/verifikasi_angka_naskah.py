#!/usr/bin/env python
# Verifikasi independen: setiap angka kunci di naskah harus cocok dengan berkas/log hasil eksekusi.
import os, re, csv, json, glob
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
H = os.path.join(ROOT, "hasil"); MD = open(os.path.join(ROOT, "manuskrip", "manuskrip-lengkap.md"), encoding="utf-8").read()

def csvv(f, col, **where):
    with open(os.path.join(H, f), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if all(str(r.get(k, "")).strip() == str(v) for k, v in where.items()):
                return float(r[col])
    raise KeyError((f, col, where))
def logv(f, pat, grp=1):
    t = open(os.path.join(H, "logs", f), encoding="utf-8", errors="ignore").read()
    m = re.search(pat, t)
    return None if not m else float(m.group(grp))

CH = []
def chk(label, in_md, src, val, tol=5e-4):
    ok_md = (in_md in MD) if isinstance(in_md, str) else all(s in MD for s in in_md)
    ok_src = (val is not None) and abs(val - float(src)) <= tol
    CH.append((label, "OK" if (ok_md and ok_src) else "CEK", in_md if isinstance(in_md, str) else " & ".join(in_md), src, val))

# T1 model
chk("T1 LightGBM Taiwanese ROC-AUC", "0.9560", csvv("pembanding_model.csv", "roc_auc", dataset="Taiwanese", model="LightGBM"), 0.9560)
chk("T1 LightGBM Taiwanese PR-AUC", "0.5449", csvv("pembanding_model.csv", "pr_auc", dataset="Taiwanese", model="LightGBM"), 0.5449)
chk("T1 LightGBM Polish PR-AUC", "0.7315", csvv("pembanding_model.csv", "pr_auc", dataset="Polish-1yr", model="LightGBM"), 0.7315)
# T2 repeated CV
chk("T2 Taiwanese LightGBM ROC", ["0.935 ± 0.017", "0.514 ± 0.078"], csvv("repeated_cv_model.csv", "roc_auc_mean", dataset="Taiwanese", model="LightGBM"), 0.9346)
chk("T2 Polish LightGBM ROC", "0.957 ± 0.015", csvv("repeated_cv_model.csv", "roc_auc_mean", dataset="Polish-1yr", model="LightGBM"), 0.9570)
# T3 calibration
chk("T3 ECE raw->isotonic", ["0.02545", "0.01184"], csvv("kalibrasi_conformal_taiwanese.csv", "nilai", metrik="ECE (kalibrasi isotonic)"), 0.011844)
chk("T3 ccard Brier", ["0.1330", "0.1334"], logv("figur_reliability_ccard.log", r"Brier raw ([\d.]+)"), 0.1330)
chk("T3 ccard ECE", ["0.0102", "0.0085"], logv("figur_reliability_ccard.log", r"ECE raw [\d.]+ -> isotonic ([\d.]+)"), 0.0085)
# T4 cost
chk("T4 threshold 0.5", "0.9567", csvv("cost_sensitive_german.csv", "expected_cost", strategi="threshold 0.5"), 0.9567)
chk("T4 cost-optimal", "0.6100", csvv("cost_sensitive_german.csv", "expected_cost", strategi="cost-optimal (1/6)"), 0.6100)
# T5 shift
chk("T5 transfer PR-AUC", "0.450", csvv("cross_horizon_transfer.csv", "pr_auc"), 0.4502)
chk("T5 in-dataset 5yr PR-AUC", "0.769", csvv("polish_baseline.csv", "pr_auc", horizon="5year"), 0.7687)
# T6 prior
chk("T6 prior source/target", ["0.0393", "0.0697"], csvv("fase11_prior_shift.csv", "nilai", uji="prior positif (test/target)"), 0.0697)
chk("T6 odds ratio", "1.83", csvv("fase11_prior_shift.csv", "nilai", uji="rasio odds target/sumber"), 1.8304)
chk("T6 coverage label-shift", "0.8862", csvv("fase11_prior_shift.csv", "nilai", uji="coverage konformal label-shift"), 0.8862)
chk("T6 PR-AUC kontrol prior", ["0.4682", "0.4684"], csvv("fase11_prior_shift.csv", "nilai", uji="PR-AUC transfer (prevalensi sumber, kontrol prior)"), 0.4684)
# T7 conformal
chk("T7 single model shift", ["0.876", "0.733"], csvv("conformal_transfer.csv", "coverage", setup="transfer (1year→5year)"), 0.8764)
chk("T7 ensemble standard", "0.890", csvv("ensemble_beragam_dan_konformal_berbobot.csv", "coverage", metode="standar", setup="shift(5yr)"), 0.8896)
chk("T7 ensemble weighted", "0.915", csvv("ensemble_beragam_dan_konformal_berbobot.csv", "coverage", metode="berbobot-dispersi", setup="shift(5yr)"), 0.9149)
chk("T7 single model CI", ["0.876", "[0.868, 0.884]"], csvv("fase15_model_tunggal_ci.csv", "ci_high", skema="model tunggal HistGB, konformal standar"), 0.8841)
# T8 coverage vs alpha
chk("T8 alpha .10 standar/berbobot", ["0.880", "0.909"], csvv("coverage_vs_alpha.csv", "coverage_standar", alpha="0.1"), 0.88)
# T9 controls
chk("T9 permuted coverage", "0.898", csvv("fase15_kontrol_normalisasi.csv", "coverage", normalisasi="u diacak (kontrol)"), 0.8978)
chk("T9 permuted review rate", ["0.898", "0.914"], csvv("fase15_kontrol_normalisasi.csv", "abstain", normalisasi="u diacak (kontrol)"), 0.8614)
chk("T9 weighted review rate", "0.566", csvv("fase15_kontrol_normalisasi.csv", "abstain", normalisasi="dispersi u (usulan)"), 0.5511)
chk("T9 repeated CV standard", "0.879 ± 0.013", csvv("fase15_repeatedcv_ringkasan.csv", "coverage_mean", normalisasi="constante (standar)"), 0.8792)
chk("T9 folds >=0.90", ["6/15", "0/15"], csvv("fase15_repeatedcv_ringkasan.csv", "frac_fold_cov>=0.90", normalisasi="dispersi u (usulan)"), 0.4)
# T10 error detection
chk("T10 dispersion AUC", ["0.679", "0.813"], csvv("fase14_error_detection.csv", "AUC_deteksi_error", setup="shift (5yr)", sinyal="dispersi ensemble (u)"), 0.8128)
chk("T10 margin AUC shift", "0.856", csvv("fase14_error_detection.csv", "AUC_deteksi_error", setup="shift (5yr)", sinyal="margin ensemble (1-|2p-1|)"), 0.8559)
chk("T10 single margin in-dist", "0.932", csvv("fase14_error_detection.csv", "AUC_deteksi_error", setup="in-dist (1yr)", sinyal="margin model tunggal (1-|2p-1|)"), 0.9320)
# T11 frontier
chk("T11 single model review", ["0.919", "0.392"], csvv("fase16_ringkasan.csv", "review_rate_minimum", skema="model tunggal, standar"), 0.3916)
chk("T11 weighted review", "0.560", csvv("fase16_ringkasan.csv", "review_rate_minimum", skema="ensemble, berbobot-u"), 0.56)
# T12 ablation
chk("T12 C2 cost", "0.6007", csvv("ablation.csv", "exp_cost", konfigurasi="C2 + konformal standar"), 0.6007)
chk("T12 C3 cost", "0.6832", csvv("ablation.csv", "exp_cost", konfigurasi="C3 + konformal berbobot (usulan)"), 0.6832)
# T13 budget
chk("T13 margin B=0.10", "0.2509", csvv("fase10_budget_tradeoff.csv", "exp_cost", policy="margin (1-|2p-1|)", budget="0.1"), 0.2509)
chk("T13 dispersion B=0.10", "0.2648", csvv("fase10_budget_tradeoff.csv", "exp_cost", policy="dispersi ensemble (u)", budget="0.1"), 0.2648)
# T14 bootstrap
chk("T14 German CI", ["0.3467", "[0.180, 0.533]"], csvv("fase10_bootstrap_ci.csv", "ci_high", klaim="German: EC(0.5)-EC(cost-optimal)"), 0.5334)
chk("T14 coverage CI std", "[0.881, 0.898]", csvv("fase10_bootstrap_ci.csv", "ci_low", klaim="Coverage standar (shift)"), 0.8814)
# T15 repeated CV calibration
chk("T15 ECE 0.121->0.007", ["0.121 ± 0.006", "0.007 ± 0.003"], csvv("fase12_ringkasan.csv", "mean", metrik="ECE_cal_indist"), 0.0072)
chk("T15 EC shift", ["0.284 ± 0.019", "0.256 ± 0.022"], csvv("fase12_ringkasan.csv", "mean", metrik="EC_costopt_shift"), 0.2561)
# klaim abstrak
chk("ABSTRAK permuted review rate (total)", ["0.898", "91% of cases to review"], csvv("fase15_kontrol_normalisasi.csv", "abstain", normalisasi="u diacak (kontrol)") + csvv("fase15_kontrol_normalisasi.csv", "empty", normalisasi="u diacak (kontrol)"), 0.9139)
chk("ABSTRAK Spearman 0.975", "0.975", csvv("fase14_error_detection.csv", "AUC_deteksi_error", setup="shift (5yr)", sinyal="Spearman(u, margin ensemble)"), 0.9758)
chk("ABSTRAK minority single model 0.733", "0.733", csvv("fase15_model_tunggal_ci.csv", "minority", skema="model tunggal HistGB, konformal standar"), 0.7328)

bad = [c for c in CH if c[1] != "OK"]
print("diperiksa: %d | OK: %d | perlu dicek: %d\n" % (len(CH), len(CH) - len(bad), len(bad)))
for c in bad:
    print("CEK  %-42s | di naskah: %-28s | sumber: %s" % (c[0], str(c[2])[:28], c[4]))
with open(os.path.join(H, "verifikasi_angka.md"), "w", encoding="utf-8") as f:
    f.write("# Verifikasi angka naskah vs sumber eksekusi\n\n| Pemeriksaan | Hasil | Nilai di naskah | Nilai sumber |\n|---|---|---|---|\n")
    for c in CH:
        f.write("| %s | %s | `%s` | %s |\n" % (c[0], c[1], str(c[2])[:40], c[4]))
print("\nlaporan: hasil/verifikasi_angka.md")
