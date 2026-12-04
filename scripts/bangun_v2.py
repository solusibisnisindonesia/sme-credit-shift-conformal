#!/usr/bin/env python
# Bangun manuskrip v2 dari manuskrip-lengkap.md (bagian lama dipakai ulang) + teks baru (klaim dikoreksi oleh audit).
import re, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
M = os.path.join(ROOT, "manuskrip")
old = open(os.path.join(M, "manuskrip-lengkap.md"), encoding="utf-8").read()
if not os.path.exists(os.path.join(M, "manuskrip-v1-pra-audit.md")):
    open(os.path.join(M, "manuskrip-v1-pra-audit.md"), "w", encoding="utf-8").write(old)
old = open(os.path.join(M, "manuskrip-v1-pra-audit.md"), encoding="utf-8").read()

def sect(a, b=None):
    i = old.index(a); j = old.index(b, i + 1) if b else len(old); return old[i:j]
def tbl(cap):                       # ambil baris tabel setelah baris keterangan
    i = old.index(cap); lines = old[i:].split("\n")[1:]; out = []
    for l in lines:
        if l.startswith("|"): out.append(l)
        elif out: break
    return "\n".join(out)
def rep(s, a, b):
    assert a in s, "TIDAK DITEMUKAN: " + a[:70]; return s.replace(a, b)

TITLE = "Cost-Sensitive Credit Risk Prediction for SMEs under Distribution Shift: When Do Calibration and Conformal Guarantees Hold?"
front = '''---
title: "%s"
author:
  - "Muhammad Noor Hasan Siregar, S.T., M.Kom."
  - "Program Studi Bisnis Digital, Fakultas Ekonomi, Universitas Graha Nusantara, Padangsidimpuan, North Sumatra, Indonesia"
  - "ORCID: 0000-0001-5160-1656 · Scopus Author ID: 57202305959 · SINTA ID: 6028724 · noor.siregar@gmail.com"
lang: en
---

''' % TITLE

abstract = '''## Abstract
Credit-risk models are usually judged by discrimination, yet lending decisions involve asymmetric costs and populations that change. Using four public CC BY datasets — firm-level Taiwanese and Polish bankruptcy data, German Credit with its official 1:5 cost matrix, and Default of Credit Card Clients — we evaluate five learners, isotonic calibration, a cost-optimal threshold and class-conditional conformal prediction, using cross-horizon transfer in the Polish data as a distribution-shift proxy. Gradient boosting ranked best (ROC-AUC ≈ 0.95). A cost-optimal threshold cut expected cost by 36% on the German data (bootstrap 95% CI of the cost difference 0.18–0.53), and isotonic calibration roughly halved the expected calibration error on the Taiwanese data. Transfer reduced PR-AUC by 41% (0.769 → 0.450). Under this shift, conformal coverage fell below the 0.90 target: 0.876 for a single model (95% CI 0.868–0.884; minority-class coverage 0.733) and 0.890 for a heterogeneous ensemble (0.881–0.898); repeated cross-validation gave 0.879 ± 0.013. Correcting for the change in class prior did not repair coverage. A dispersion-weighted variant reached 0.915, but a permuted-dispersion control reached 0.898 while sending 86% of cases to review, and ensemble dispersion was largely redundant with the confidence margin (Spearman 0.975; margin detected errors better, AUC 0.856 vs 0.813). On the coverage–review frontier, simply tightening the nominal error level for a single model reached 0.90 coverage with the fewest reviews (39%). Nominal conformal guarantees should therefore be validated on shifted data, and review capacity sized explicitly. Claims are scoped to SME/company data and a cross-horizon shift proxy.

**Keywords:** credit risk; SME; cost-sensitive learning; calibration; conformal prediction; distribution shift; selective prediction.

'''

intro_a = sect("## 1. Introduction", "### 1.3 Research gap")
gap = '''### 1.3 Research gap
We screened the 2021–2026 journal literature on ML for credit-risk prediction (PRISMA 2020 reporting; Page et al., 2021). From 207 records identified through OpenAlex and SciSpace, an **automated rule-based (keyword/regex) procedure applied to titles and abstracts** retained 150 at screening and 115 at the quantitative-eligibility stage; it was **not** verified manually or by a second reviewer. Within this corpus we found no study combining (a) an SME/company target, (b) asymmetric-cost decisions and (c) calibrated or conformal uncertainty (the SME × cost and SME × uncertainty intersections were empty), but this is a limited-scope observation, not an exhaustive claim: recent work already couples uncertainty with selective action for SME default (Terada et al., 2025, a conference paper outside the journal-only corpus) and studies cost-sensitive conformal prediction with abstention (Singh et al., 2026, a preprint). What remains under-examined is **whether nominal conformal guarantees survive a population shift in firm-level credit data, and whether a more elaborate uncertainty signal is needed to repair them**. Review limitations: journal articles only, abstract-level screening, no full-text assessment, and open aggregators rather than subscription databases.

'''
rqs = '''### 1.4 Objectives and research questions
- **RQ1** — How do five established learners compare on SME/company default prediction?
- **RQ2** — Does probability calibration improve reliability?
- **RQ3** — Does a cost-optimal threshold reduce expected cost relative to the default 0.5 rule?
- **RQ4** — Do class-conditional conformal guarantees hold under cross-horizon shift, and is a change in class prior the explanation?
- **RQ5** — Does an ensemble-dispersion signal add value over simple confidence-based baselines, and what is the coverage–review frontier?

### 1.5 Contributions
1. **Cost and calibration evidence with uncertainty quantification:** a cost-optimal threshold lowers expected cost by 36% on German Credit (bootstrap CI reported), and calibration benefit is dataset-dependent.
2. **A documented failure of nominal conformal coverage under shift,** with confidence intervals, repeated cross-validation and a prior-shift diagnosis showing that the class prior does not explain it.
3. **A negative result on a plausible remedy:** dispersion-weighted conformal prediction raises coverage, but a permuted-dispersion control achieves a similar gain by inflating review, and dispersion is redundant with the confidence margin.
4. **A coverage–review frontier** showing that, in this setting, tightening the nominal error level of a simple model is the most review-efficient way to reach target coverage, together with the cost of review at a given budget.
5. **A reproducible protocol** on four CC BY datasets (UCI DOIs 10.24432/C55S3H, 10.24432/C5NC77, 10.24432/C5004D, 10.24432/C5F600).

These are empirical contributions. We do not claim state-of-the-art discrimination, and we scope conclusions to *SME/company* credit risk, because no public dataset supports an “MSME” claim.

### 1.6 Paper structure
Section 2 reviews related work; Section 3 describes data, learners, calibration, conformal schemes and the cost model; Section 4 reports results; Section 5 discusses implications and limitations; Section 6 concludes.

'''
related = sect("## 2. Related Work", "## 3. Methodology")
related = rep(related, "further illustrate the breadth.", "further illustrate the breadth; MSME-oriented credit-decision systems combining neural networks with nonlinear programming have also been proposed (Zhang et al., 2022).")
i = related.index("### 2.5 Positioning of this work")
related = related[:i] + '''### 2.5 Positioning of this work
The generic combination of uncertainty and selective action for credit is not new (Terada et al., 2025; Singh et al., 2026; Khalili et al., 2026). Our contribution is therefore diagnostic rather than a new wrapper: we ask whether nominal conformal coverage holds when the population shifts, whether the class prior explains a failure, whether an ensemble-dispersion signal beats simple confidence baselines, and what coverage costs in review effort. The accompanying review follows PRISMA reporting practice (Page et al., 2021; Rethlefsen et al., 2021), and the study is framed in a design-science orientation (Hevner et al., 2004).

'''
meth = sect("## 3. Methodology", "## 4. Results")
meth = rep(meth, "(Taiwanese Bankruptcy Prediction; Polish Companies Bankruptcy)", "(Taiwanese Bankruptcy Prediction, UCI, 2020; Polish Companies Bankruptcy, Tomczak, 2016)")
meth = rep(meth, "(Yeh & Lien, 2009)", "(Yeh, 2009)")
meth = rep(meth, " Dataset characteristics were verified by direct audit (`data/uci/AUDIT.md`):", " Dataset characteristics were verified by direct audit of the downloaded files:")
meth = rep(meth, "three model families (LightGBM / Random Forest / Logistic Regression)", "three model families (histogram gradient boosting / Random Forest / Logistic Regression; LightGBM replaces the first family in the ablation of Section 4.7)")
meth = rep(meth, "(routed to review).", "(routed to review); an empty set is likewise routed to review.")
meth = re.sub(r"\$\\text\{EC\}=.*?\$\.", r"$\\text{EC}=\\frac{1}{n}\\sum\\Big((1-a)\\big(C_{\\text{FP}}\\mathbb 1[\\hat y{=}1,y{=}0]+C_{\\text{FN}}\\mathbb 1[\\hat y{=}0,y{=}1]\\big)+a\\,C_{\\text{rev}}\\Big)$, where $a\\in\\{0,1\\}$ indicates that the case is routed to review. Reviewed cases incur only $C_{\\text{rev}}$ (review is assumed to resolve the case).", meth, flags=re.S)
meth = rep(meth, "(`hasil/info-run_A_*.json`)", "")
meth = rep(meth, "All experiments run on a fixed seed (42) in a Python 3.12 environment.", "All experiments run on a fixed seed (42) in Python 3.12.16 (scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, NumPy 2.5.5, pandas 3.1.2). Re-running every script from scratch reproduced all result tables bit-for-bit, except for the cost columns corrected during audit and wall-clock timings.")
meth = rep(meth, "Each run stores configuration, seeds, versions and outputs ;", "Each run stores configuration, seeds and outputs;")
meth += '''### 3.9 Experimental protocols
Different questions use different splits; we state them explicitly. **P1** (Tables 1, 3, 4): stratified 70/30 hold-out. **P2** (Table 2): repeated stratified 5×3 cross-validation. **P3** (Tables 5–11, 13–14): Polish 1-year data split 60/40 into a training pool and an in-distribution pool; the pool is split 75/25 into training and calibration sets; the shift test set is the full Polish 5-year data; the ensemble has 18 members. **P4** (Table 12, ablation): as P3 but with a LightGBM base model and a 15-member LightGBM/Random Forest/Logistic ensemble. **P5** (Table 15): repeated stratified 3×5 cross-validation on the 1-year data with a 9-member ensemble. Minority-class calibration sets are small (about 40 positives in P3), which makes class-conditional quantiles noisy; this is one reason we report intervals.

'''

t2 = old[old.index("| Dataset | Model | ROC-AUC (mean ± sd)"):]
t2 = "\n".join(t2.split("\n")[:12])
results = '''## 4. Results

### 4.1 Model comparison and ranking stability (RQ1)
Table 1. Discrimination of five learners (P1, 30% stratified hold-out).

''' + tbl("Table 1. Discrimination/quality") + '''

Gradient-boosted trees lead, and LightGBM attains the best PR-AUC on both datasets. At the default threshold 0.5 the G-mean of the strongest tree models is modest (0.49–0.71) despite high ROC-AUC, so a fixed threshold is misaligned with the imbalanced classes. Table 2 repeats the comparison under repeated cross-validation (P2); the ranking is stable.

Table 2. Repeated stratified 5×3 cross-validation (mean ± sd over 15 folds).

''' + t2 + '''

### 4.2 Calibration (RQ2)
Table 3. Isotonic calibration on a held-out split (P1).

| Dataset | Brier (raw) | Brier (isotonic) | ECE (raw) | ECE (isotonic) |
|---|---|---|---|---|
| Taiwanese Bankruptcy | 0.02663 | **0.02347** | 0.02545 | **0.01184** |
| Default of Credit Card | 0.1330 | 0.1334 | 0.0102 | 0.0085 |

The gain is dataset-dependent: on the Taiwanese data isotonic calibration roughly halved ECE (0.0255 → 0.0118), whereas on the credit-card data the booster was already close to calibrated and the gain was marginal. Calibration is therefore a diagnostic step, not a universal improvement (Figure 1).

![Figure 1. Reliability diagram on the Default of Credit Card Clients data (10 bins), raw versus isotonic calibration.](hasil/figur/fig3_reliability.png)

### 4.3 Cost-sensitive thresholds (RQ3)
Table 4. Expected cost on the German data (FN:FP = 5:1; P1).

| Decision rule | Expected cost | Regret vs best |
|---|---|---|
| Threshold 0.5 | 0.9567 | +0.3467 |
| ROC-optimal (Youden) | 0.6967 | +0.0867 |
| **Cost-optimal (1/6)** | **0.6100** | 0 |

The cost-optimal threshold lowers expected cost by 36% relative to 0.5. The bootstrap 95% CI of the difference is [0.180, 0.533] (1,000 resamples, n = 300 test cases): the effect is clearly positive but imprecise. On the Taiwanese data with assumed ratios the gap widens with asymmetry (20:1: 0.504 at threshold 0.5 versus 0.338 cost-optimal).

### 4.4 Performance under shift and its diagnosis (RQ4)
Table 5. Polish: train 1-year → test 5-year versus in-dataset 5-year.

| Setup | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| train 1yr → test 5yr | 0.894 | **0.450** [0.402, 0.498] | 0.058 |
| in-dataset 5yr | 0.954 | **0.769** | 0.030 |

PR-AUC drops by 41% and the Brier score nearly doubles (Figure 2). Because the proxy mixes a change in class prior with a change in the conditional distribution, we separate them (Table 6).

Table 6. Prior-shift diagnostics.

| Diagnostic | Value |
|---|---|
| Positive rate, source (1-year calibration) / target (5-year) | 0.0393 / 0.0697 |
| Target/source odds ratio | 1.83 |
| Conformal coverage, standard / label-shift-weighted | 0.8896 / 0.8862 |
| PR-AUC, native prevalence / source-prevalence control | 0.4682 / 0.4684 |

Re-weighting the calibration scores by the prior ratio does not repair coverage, and re-sampling the target to the source prevalence leaves PR-AUC unchanged. The degradation is therefore attributed to conditional (covariate) shift. Company overlap across horizons cannot be measured, because the public data carry no firm identifiers; overlap is likely, so the protocol is a cross-population proxy, not a company-disjoint test.

![Figure 2. PR-AUC per horizon for the Polish data and the drop from in-dataset 5-year to cross-horizon transfer.](hasil/figur/fig2_transfer_lintas_horizon.png)

### 4.5 Conformal validity under shift (RQ4)
Table 7. Class-conditional conformal prediction, target coverage 0.90 (P3).

| Backbone | Setup | Coverage [95% CI] | Minority coverage | Abstention |
|---|---|---|---|---|
| Single model (HistGB) | in-distribution | 0.916 | 0.889 | 0.000 |
| Single model (HistGB) | **shift** | **0.876** [0.868, 0.884] | **0.733** | 0.000 |
| Single model (HistGB) | in-dataset 5yr | 0.897 | 0.896 | 0.082 |
| Heterogeneous ensemble | in-distribution | 0.911 | 0.852 | 0.376 |
| Heterogeneous ensemble | **shift** | **0.890** [0.881, 0.898] | 0.912 | 0.359 |
| Ensemble, dispersion-weighted | in-distribution | 0.903 | 0.889 | 0.528 |
| Ensemble, dispersion-weighted | shift | 0.915 [0.908, 0.922] | 0.936 | 0.551 (+0.015 empty sets) |

With a single model, coverage falls below target under shift, minority-class coverage drops to 0.733, and no case is abstained (set size is almost always one). The ensemble's standard intervals also lie wholly below 0.90. Table 8 shows that the shortfall is not specific to α = 0.1, and Table 15 shows it persists across 15 repeated folds (0.879 ± 0.013).

Table 8. Coverage across nominal levels under shift (ensemble backbone).

| α | Target | Standard | Dispersion-weighted |
|---|---|---|---|
| 0.05 | 0.95 | 0.935 | 0.956 |
| 0.10 | 0.90 | 0.880 | 0.909 |
| 0.15 | 0.85 | 0.842 | 0.862 |
| 0.20 | 0.80 | 0.807 | 0.813 |
| 0.25 | 0.75 | 0.762 | 0.772 |
| 0.30 | 0.70 | 0.718 | 0.728 |

(Table 8 and Figure 4 use a 9-member ensemble, hence the small differences from the 18-member ensemble of Table 7.) A cost-scaled *marginal* score collapsed minority coverage to zero in a supplementary check (coverage 0.854, minority 0.000, no abstention), whereas class-conditional variants kept minority coverage at 0.912; this corroborates the benchmark of Singh et al. (2026), although our variants are constructed from first principles and are not line-by-line reproductions.

![Figure 3. Conformal coverage (target 0.90) for the standard and dispersion-weighted schemes, in-distribution and under shift.](hasil/figur/fig1_konformal_standar_vs_berbobot.png)

![Figure 4. Conformal coverage versus target under shift (Polish 1yr → 5yr).](hasil/figur/fig4_coverage_vs_alpha.png)

### 4.6 Does ensemble dispersion help? (RQ5)
Table 9. Normalising the conformal score by different signals (shift; P3 with bootstrap CI; P5 repeated CV).

| Normaliser | Coverage [95% CI] | Minority | Review rate | Repeated-CV coverage (mean ± sd) | Folds ≥ 0.90 |
|---|---|---|---|---|---|
| None (standard) | 0.890 [0.881, 0.898] | 0.912 | 0.359 | 0.879 ± 0.013 | 0/15 |
| Dispersion u | 0.915 [0.908, 0.922] | 0.936 | 0.566 | 0.893 ± 0.016 | 6/15 |
| u **permuted** (information destroyed) | 0.898 [0.890, 0.906] | 0.936 | 0.914 | 0.897 ± 0.014 | 6/15 |

Review rate here counts two-class and empty sets. Permuting u across cases removes any information it carries, yet coverage rises to 0.898 because dividing by a noisy positive quantity widens sets and inflates review (91% of cases). Part of the apparent benefit of dispersion weighting is therefore mechanical. (Normalising by margin or entropy is degenerate for a binary score and reproduced the standard scheme exactly, so it is not a valid control.) Table 10 compares error-detection quality.

Table 10. AUC for detecting the ensemble's own errors (P3).

| Signal | In-distribution | Shift |
|---|---|---|
| Ensemble dispersion u | 0.679 | 0.813 |
| Ensemble confidence margin | 0.754 | 0.856 |
| Single-model margin (its own errors) | 0.932 | 0.887 |

The margin detects errors better than dispersion (difference u − margin: −0.075 [−0.100, −0.051] in-distribution; −0.043 [−0.051, −0.035] under shift), and the two are almost perfectly rank-correlated (Spearman 0.975 and 0.976). A single model's confidence margin is itself informative, so the absence of abstention in Table 7 reflects the sharpness of its probabilities and the set construction, not an uninformative signal.

Table 11. Frontier: smallest review rate for which coverage ≥ 0.90 under shift (α chosen on the shifted data, hence an oracle).

| Scheme | α | Coverage | Minority | Review rate | Expected cost |
|---|---|---|---|---|---|
| Ensemble, standard | 0.08 | 0.909 | 0.951 | 0.548 | 0.653 |
| Ensemble, dispersion-weighted | 0.11 | 0.907 | 0.936 | 0.560 | 0.652 |
| Ensemble, u permuted | 0.09 | 0.911 | 0.963 | 0.922 | 0.981 |
| **Single model, standard** | **0.07** | **0.919** | 0.946 | **0.392** | **0.488** |

Tightening α for a plain standard conformal scheme reaches the target with no more review than the dispersion-weighted scheme, and the single model needs the fewest reviews (39%). The oracle choice of α is a caveat: in practice it requires a labelled sample from the shifted population.

### 4.7 Ablation and review budget
Table 12. Ablation under shift (P4: LightGBM base; costs FN:FP:review = 5:1:1; reviewed cases cost 1 and carry no error cost).

| Configuration | ECE | Brier | Expected cost | Coverage | Minority | Abstention |
|---|---|---|---|---|---|---|
| C0 raw, threshold 0.5 | 0.0634 | 0.0631 | 0.3248 | — | — | — |
| C1 + calibration, 0.5 | 0.0348 | 0.0493 | 0.2525 | — | — | — |
| **C1b + calibration & cost-optimal threshold** | 0.0348 | 0.0493 | **0.2099** | — | — | — |
| C2 + conformal (standard) | 0.0943 | 0.0590 | 0.6007 | 0.8848 | 0.9363 | 0.468 |
| C3 + conformal (dispersion-weighted) | 0.0943 | 0.0590 | 0.6832 | 0.9135 | 0.9412 | 0.585 (+0.015 empty) |

Calibration plus the cost-optimal threshold gives the lowest cost (−35% versus raw). Conformal configurations deliver coverage but cost more, because reviewing 47–59% of cases at unit cost already exceeds 0.21. (An earlier analysis double-counted error cost for reviewed cases; the figures above are the corrected ones.)

Table 13. Expected cost versus review budget B (ensemble backbone under shift; reviewed cases cost 1; no-review cost 0.257).

| B | Random | Confidence margin | Ensemble dispersion |
|---|---|---|---|
| 0.05 | 0.2904 | **0.2496** | 0.2651 |
| 0.10 | 0.3304 | **0.2509** | 0.2648 |
| 0.20 | 0.4041 | 0.3099 | 0.3171 |

At equal budget, uncertainty-guided review beats random review, and the simple margin is at least as good as dispersion; yet the best budgeted cost (0.250) barely improves on no review (0.257). With a review cost of one-fifth of a false-negative cost, review pays little in this data.

### 4.8 Statistical robustness
Table 14. Bootstrap 95% confidence intervals (1,000 resamples).

| Quantity | Point | 95% CI |
|---|---|---|
| German: cost(0.5) − cost(cost-optimal) | 0.3467 | [0.180, 0.533] |
| Coverage, single model (shift) | 0.8764 | [0.868, 0.884] |
| Coverage, ensemble standard (shift) | 0.8896 | [0.881, 0.898] |
| Coverage, ensemble dispersion-weighted (shift) | 0.9150 | [0.908, 0.922] |
| PR-AUC transfer | 0.4502 | [0.402, 0.498] |

Table 15. Repeated cross-validation, 15 folds, 9-member ensemble (P5).

| Metric | Mean ± sd |
|---|---|
| ECE, raw → calibrated (in-distribution) | 0.121 ± 0.006 → 0.007 ± 0.003 |
| Coverage, standard (shift) | 0.879 ± 0.013 |
| Coverage, dispersion-weighted (shift) | 0.893 ± 0.016 |
| PR-AUC (shift) | 0.415 ± 0.033 |
| Expected cost, threshold 0.5 → cost-optimal (shift) | 0.284 ± 0.019 → 0.256 ± 0.022 |

Calibration is robust across folds. The standard scheme never reached 0.90 in any fold, while the dispersion-weighted scheme did in 6 of 15; both stay close to the nominal level.

'''
discussion = '''## 5. Discussion

### 5.1 Fixed thresholds are an expensive default
Strong discrimination did not imply good decisions: tree ensembles reached ROC-AUC ≈ 0.95 while their G-mean at 0.5 was only 0.39–0.60 on the Taiwanese data (Section 4.1), and on German Credit the cost-optimal threshold lowered expected cost by 36% (Section 4.3). This echoes the profit- and cost-sensitive tradition in credit scoring (Ariza-Garzón et al., 2024; Ammar & Rubaidi, 2026). The effect size is imprecise (CI 0.18–0.53) because the German test set is small.

### 5.2 Calibration is a diagnostic step
Raw scores were over-confident on the Taiwanese data and nearly calibrated on the credit-card data (Section 4.2); supervised learners are often miscalibrated (Niculescu-Mizil & Caruana, 2005; Guo et al., 2017), and proper scoring rules (Gneiting & Raftery, 2007) provide the yardstick. Because cost thresholds and conformal sets are built on probabilities, calibration should be checked before they are used.

### 5.3 Nominal conformal coverage did not survive shift
Under cross-horizon transfer, class-conditional conformal prediction under-covered: 0.876 (single model) and 0.890 (ensemble), both with intervals below 0.90, and 0.879 ± 0.013 across repeated folds. This is expected in principle, since split conformal prediction assumes exchangeability that transfer violates, but its size and the collapse of minority coverage for the single model (0.733) matter for practice. A change in class prior did not explain it (Section 4.4), which points to conditional shift; this is consistent with the domain-adaptation literature (Suryanto et al., 2022; Zhang et al., 2025).

### 5.4 A more elaborate uncertainty signal was not what repaired coverage
Dispersion weighting raised coverage to 0.915, but three results temper this. A permuted-dispersion control reached 0.898 with 91% review. Ensemble dispersion was rank-correlated 0.975 with the confidence margin, which detected errors better. And on the coverage–review frontier, tightening α for a single model reached 0.90 with 39% review versus 55–56% for the ensemble schemes. We therefore do not claim that dispersion is the missing ingredient; earlier explanations of the type “the source of uncertainty determines robustness” are not supported by these controls. Dispersion remains a reasonable signal (AUC 0.81 under shift), just not a superior one.

### 5.5 Review is not free
Conformal abstention increased expected cost relative to calibration plus a cost-optimal threshold (0.60–0.68 versus 0.21; Section 4.7), and at a realistic budget the gain of uncertainty-guided review over no review was small (0.250 versus 0.257). Review rate, review cost and capacity must be set deliberately; this agrees with the break-even framing of Singh et al. (2026).

### 5.6 Implications
For SME lending, calibrated probabilities with a cost-derived threshold are a strong default. Conformal sets should be treated as claims to be validated: monitor realised coverage on recent labelled data and, if it falls short, tighten the nominal level (at a known review cost) rather than trusting the nominal guarantee. Report expected cost, calibration and coverage together, and state cost ratios, because conclusions are ratio-dependent.

### 5.7 Limitations
(1) No public MSME data exist; scope is SME/company credit risk, and consumer datasets are used only where they supply a cost matrix or calibration evidence. (2) Cross-horizon transfer is a proxy: company overlap is likely and unmeasurable without identifiers, and splits are random because no timestamps exist. (3) Only the German matrix is official; other cost ratios and the review cost are assumptions. (4) The frontier uses an oracle α chosen on the shifted data. (5) Class-conditional calibration sets are small for the minority class (about 40 positives). (6) The shift proxy is a single dataset family; results may differ for other shifts. (7) The literature screening was automated and unverified manually. (8) Our cost-sensitive conformal variants are not reproductions of published methods.

'''
conclusion = '''## 6. Conclusion
We examined SME/company credit-risk prediction as a decision problem under shift. Gradient boosting ranked best; a cost-optimal threshold cut expected cost by 36% on German Credit; calibration helped where raw scores were miscalibrated. Under cross-horizon shift, PR-AUC fell by 41% and class-conditional conformal coverage fell below the 0.90 target (0.876–0.890; 0.879 ± 0.013 over repeated folds), with minority-class coverage collapsing for a single model; a change in class prior did not explain this. A dispersion-weighted remedy raised coverage, but controls showed that the gain is partly mechanical and that dispersion is largely redundant with the confidence margin; tightening the nominal level of a simple model reached the target with the fewest reviews. Practitioners should validate conformal coverage on shifted data and size review capacity explicitly.

Future work: (i) prospective, consented MSME loan data from Indonesia; (ii) company-disjoint and temporal shift protocols and prior-shift-robust conformal methods; (iii) a faithful reproduction of published cost-sensitive conformal methods with review-budget control; (iv) selecting α without access to shifted labels.

'''
decl = sect("## Declarations", "## Figures")
decl = rep(decl, "Experiment scripts, configuration (seed, splits, model parameters) and run metadata are maintained in the study repository (`scripts/`, `hasil/info-run_A_*.json`); the pipeline uses open-source Python libraries only (scikit-learn, LightGBM, XGBoost, matplotlib).", "Experiment scripts, configuration (seeds, splits, model parameters), result tables and execution logs are provided as supplementary material; the pipeline uses open-source Python libraries only. **[Repository URL and archive DOI to be inserted before submission.]**")
decl = rep(decl, "Yeh & Lien", "Yeh") if "Yeh & Lien" in decl else decl
decl = re.sub(r"\*\*Use of AI tools\.\*\*.*", "**Use of AI tools.** AI-based assistants were used for code development, rule-based literature screening and language drafting. The author is responsible for the study design, for checking every cited source and every reported number against execution logs, and for the content. No AI tool is listed as an author.", decl, flags=re.S)
refs = old[old.index("## References"):]
refs = re.sub(r"Disaring dari.*?\n\n", "", refs, flags=re.S)
refs = open(os.path.join(ROOT, "lit", "daftar_pustaka_final.md"), encoding="utf-8").read().split("\n", 1)[1].strip()
body = abstract + intro_a.split("### 1.3 Research gap")[0] + gap + rqs + related + meth + results + discussion + conclusion + decl + "## References\n\n" + refs + "\n"
out = front + re.sub(r"\n---\n", "\n", body)
open(os.path.join(M, "manuskrip-lengkap.md"), "w", encoding="utf-8").write(out)
print("ok", len(out), "karakter")
