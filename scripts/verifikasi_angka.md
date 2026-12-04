# Verifikasi angka naskah vs sumber eksekusi

| Pemeriksaan | Hasil | Nilai di naskah | Nilai sumber |
|---|---|---|---|
| T1 LightGBM Taiwanese ROC-AUC | OK | `0.9560` | 0.956 |
| T1 LightGBM Taiwanese PR-AUC | OK | `0.5449` | 0.5449 |
| T1 LightGBM Polish PR-AUC | OK | `0.7315` | 0.7315 |
| T2 Taiwanese LightGBM ROC | OK | `0.935 ± 0.017 & 0.514 ± 0.078` | 0.9346 |
| T2 Polish LightGBM ROC | OK | `0.957 ± 0.015` | 0.957 |
| T3 ECE raw->isotonic | OK | `0.02545 & 0.01184` | 0.011844 |
| T3 ccard Brier | OK | `0.1330 & 0.1334` | 0.133 |
| T3 ccard ECE | OK | `0.0102 & 0.0085` | 0.0085 |
| T4 threshold 0.5 | OK | `0.9567` | 0.9567 |
| T4 cost-optimal | OK | `0.6100` | 0.61 |
| T5 transfer PR-AUC | OK | `0.450` | 0.4502 |
| T5 in-dataset 5yr PR-AUC | OK | `0.769` | 0.7687 |
| T6 prior source/target | OK | `0.0393 & 0.0697` | 0.0697 |
| T6 odds ratio | OK | `1.83` | 1.8304 |
| T6 coverage label-shift | OK | `0.8862` | 0.8862 |
| T6 PR-AUC kontrol prior | OK | `0.4682 & 0.4684` | 0.4684 |
| T7 single model shift | OK | `0.876 & 0.733` | 0.8764 |
| T7 ensemble standard | OK | `0.890` | 0.8896 |
| T7 ensemble weighted | OK | `0.915` | 0.9149 |
| T7 single model CI | OK | `0.876 & [0.868, 0.884]` | 0.8841 |
| T8 alpha .10 standar/berbobot | OK | `0.880 & 0.909` | 0.88 |
| T9 permuted coverage | OK | `0.898` | 0.8978 |
| T9 permuted review rate | OK | `0.898 & 0.914` | 0.8614 |
| T9 weighted review rate | OK | `0.566` | 0.5511 |
| T9 repeated CV standard | OK | `0.879 ± 0.013` | 0.8792 |
| T9 folds >=0.90 | OK | `6/15 & 0/15` | 0.4 |
| T10 dispersion AUC | OK | `0.679 & 0.813` | 0.8128 |
| T10 margin AUC shift | OK | `0.856` | 0.8559 |
| T10 single margin in-dist | OK | `0.932` | 0.932 |
| T11 single model review | OK | `0.919 & 0.392` | 0.3916 |
| T11 weighted review | OK | `0.560` | 0.56 |
| T12 C2 cost | OK | `0.6007` | 0.6007 |
| T12 C3 cost | OK | `0.6832` | 0.6832 |
| T13 margin B=0.10 | OK | `0.2509` | 0.2509 |
| T13 dispersion B=0.10 | OK | `0.2648` | 0.2648 |
| T14 German CI | OK | `0.3467 & [0.180, 0.533]` | 0.5334 |
| T14 coverage CI std | OK | `[0.881, 0.898]` | 0.8814 |
| T15 ECE 0.121->0.007 | OK | `0.121 ± 0.006 & 0.007 ± 0.003` | 0.0072 |
| T15 EC shift | OK | `0.284 ± 0.019 & 0.256 ± 0.022` | 0.2561 |
| ABSTRAK permuted review rate (total) | OK | `0.898 & 91% of cases to review` | 0.9139 |
| ABSTRAK Spearman 0.975 | OK | `0.975` | 0.9758 |
| ABSTRAK minority single model 0.733 | OK | `0.733` | 0.7328 |
