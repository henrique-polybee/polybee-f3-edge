# F3-Edge (Hypothesis H3) — Publication Benchmark Tables

- **Generated (UTC)**: `2026-11-29T22:32:00+00:00` | **Mode**: `full-benchmark` | **Seeds**: `[42, 137, 2027]` (`mean ± std`, ddof=1) | **Eval Steps**: `98,080` | **Peak RSS**: `211.06 MB` (< 800 MB)
- **Purged Chronological Split (Embargo $H=6$)**: Calibration (`30%`, `2025-11-01 00:30:00` → `2026-02-18 08:00:00`, `41,976` steps) | Purged Embargo (`48` steps) | Blind Eval (`70%`, `2026-02-18 11:00:00` → `2026-10-31 20:30:00`, `98,080` steps)
- **Frozen Calibrated `F3-Metabolic-Optim` Hyperparameters** (tuned strictly on Purged Calibration Split): `eta=0.003`, `tau_gate=1.15`, `lambda_anchor=0.25`, `lambda_damp=0.25`, `anchor_top_quantile=0.8`
- **Frozen Calibrated Baseline Hyperparameters** (equivalent grid search on Purged Calibration Split): `{"Online-Linear-Ridge": {"lr": 0.0015, "weight_decay": 0.0001}, "Static-Holdout": {"lr": 0.0006}, "Periodic-Retrain": {"lr": 0.0012}, "Online-Adam": {"lr": 0.0006}, "Online-EWC": {"lr": 0.0006, "ewc_lambda": 2.0}, "Experience-Replay-500": {"lr": 0.0003}}`
- **Energy Proxy Source (TDP-scaled CPU-time proxy)**: `tdp_scaled_cpu_time_proxy_35.0W` | **Predefined Falsifiable H3 Gate Decision**: **`NO-GO`**

## Table 1: Comparative Continual-Learning and Classical Baselines on ONS Constrained-off Stream

| Method | Replay | Active MAE | Shock MAE | Pinball q50 | Pinball q90 | PICP q50/q90 (%) | H(1..6) MAE | RRF+ (%) | U_avoid (%) | M1 (L1) | ms/step | E_proxy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive-Persistence | 0 | 0.0523 ± 0.0000 | 0.0399 ± 0.0000 | 0.0311 ± 0.0000 | 0.0311 ± 0.0000 | 60.0/60.0 | 0.0688 ± 0.0000 | 0.00 ± 0.00% | 100.0 ± 0.0% | 0.0 ± 0.0 | 0.0798 ± 0.0039 | 274.90 ± 13.40 |
| Seasonal-Persistence-24h | 0 | 0.1718 ± 0.0000 | 0.1193 ± 0.0000 | 0.0484 ± 0.0000 | 0.0484 ± 0.0000 | 52.3/52.3 | 0.0988 ± 0.0000 | 0.00 ± 0.00% | 100.0 ± 0.0% | 0.0 ± 0.0 | 0.0786 ± 0.0070 | 269.79 ± 21.93 |
| Online-Linear-Ridge | 0 | 0.0861 ± 0.0017 | 0.0756 ± 0.0015 | 0.0478 ± 0.0003 | 0.0286 ± 0.0001 | 55.3/88.2 | 0.1029 ± 0.0004 | 18.69 ± 2.12% | 0.0 ± 0.0% | 5106.6 ± 11.9 | 0.1734 ± 0.0286 | 593.36 ± 96.40 |
| Static-Holdout | 0 | 0.0812 ± 0.0021 | 0.0561 ± 0.0019 | 0.0362 ± 0.0003 | 0.0305 ± 0.0014 | 40.7/71.2 | 0.0782 ± 0.0011 | 0.00 ± 0.00% | 80.0 ± 0.0% | 1290.1 ± 34.5 | 0.1274 ± 0.0425 | 440.23 ± 143.73 |
| Periodic-Retrain | 336 | 0.0554 ± 0.0003 | 0.0422 ± 0.0003 | 0.0315 ± 0.0000 | 0.0221 ± 0.0001 | 54.0/79.3 | 0.0690 ± 0.0001 | 18.29 ± 3.40% | 99.7 ± 0.0% | 12786.5 ± 62.2 | 0.2088 ± 0.0308 | 709.84 ± 113.64 |
| Online-Adam | 0 | 0.0610 ± 0.0003 | 0.0508 ± 0.0004 | 0.0355 ± 0.0001 | 0.0226 ± 0.0001 | 54.0/87.1 | 0.0773 ± 0.0002 | 28.25 ± 0.71% | 0.0 ± 0.0% | 6910.0 ± 29.8 | 0.2614 ± 0.0124 | 893.05 ± 42.62 |
| Online-EWC | 0 | 0.0605 ± 0.0003 | 0.0504 ± 0.0006 | 0.0353 ± 0.0001 | 0.0226 ± 0.0001 | 54.0/87.1 | 0.0770 ± 0.0002 | 28.10 ± 5.02% | 0.0 ± 0.0% | 6863.2 ± 43.7 | 0.2665 ± 0.0200 | 907.81 ± 71.72 |
| Experience-Replay-500 | 500 | 0.0503 ± 0.0001 | 0.0397 ± 0.0003 | 0.0288 ± 0.0001 | 0.0207 ± 0.0002 | 53.3/86.4 | 0.0631 ± 0.0004 | 2.08 ± 0.95% | 0.0 ± 0.0% | 2956.0 ± 7.8 | 0.3276 ± 0.0208 | 1115.99 ± 77.93 |
| **F3-Metabolic-Optim** | 0 | 0.0788 ± 0.0036 | 0.0555 ± 0.0034 | 0.0350 ± 0.0004 | 0.0279 ± 0.0006 | 53.7/75.8 | 0.0752 ± 0.0013 | 8.44 ± 1.91% | 81.1 ± 0.3% | 199.0 ± 5.3 | 0.1871 ± 0.0055 | 641.12 ± 19.54 |

### Table 1 (LaTeX)
```latex
\begin{table*}[t]
\centering
\caption{Prequential continual-learning and classical baseline comparison on the Brazilian ONS Constrained-off stream (30-min intervals, global chronological cohorts, delayed causal 6-step feedback, TDP-scaled CPU-time energy proxy $E_{\text{proxy}} = t_{\text{CPU}} \times 35\,\text{W}$). Mean $\pm$ std across 3 seeds (42, 137, 2027) on the blind 70\% chronological evaluation split.}
\label{tab:h3_baselines}
\begin{tabular}{lrrrrrrrrrr}
\toprule
Method & Replay & Active MAE & Shock MAE & $L_{q50}$ & $L_{q90}$ & $H_{1..6}$ MAE & $\text{RRF}_+$ (\%) & $U_{\text{avoid}}$ (\%) & $M_1$ & $E_{\text{proxy}}$ (J) \\
\midrule
Naive-Persistence & 0 & $0.0523 \pm 0.0000$ & $0.0399 \pm 0.0000$ & $0.0311 \pm 0.0000$ & $0.0311 \pm 0.0000$ & $0.0688 \pm 0.0000$ & $0.00 \pm 0.00$ & $100.0 \pm 0.0$ & $0.0 \pm 0.0$ & $274.90 \pm 13.40$ \\
Seasonal-Persistence-24h & 0 & $0.1718 \pm 0.0000$ & $0.1193 \pm 0.0000$ & $0.0484 \pm 0.0000$ & $0.0484 \pm 0.0000$ & $0.0988 \pm 0.0000$ & $0.00 \pm 0.00$ & $100.0 \pm 0.0$ & $0.0 \pm 0.0$ & $269.79 \pm 21.93$ \\
Online-Linear-Ridge & 0 & $0.0861 \pm 0.0017$ & $0.0756 \pm 0.0015$ & $0.0478 \pm 0.0003$ & $0.0286 \pm 0.0001$ & $0.1029 \pm 0.0004$ & $18.69 \pm 2.12$ & $0.0 \pm 0.0$ & $5106.6 \pm 11.9$ & $593.36 \pm 96.40$ \\
Static-Holdout & 0 & $0.0812 \pm 0.0021$ & $0.0561 \pm 0.0019$ & $0.0362 \pm 0.0003$ & $0.0305 \pm 0.0014$ & $0.0782 \pm 0.0011$ & $0.00 \pm 0.00$ & $80.0 \pm 0.0$ & $1290.1 \pm 34.5$ & $440.23 \pm 143.73$ \\
Periodic-Retrain & 336 & $0.0554 \pm 0.0003$ & $0.0422 \pm 0.0003$ & $0.0315 \pm 0.0000$ & $0.0221 \pm 0.0001$ & $0.0690 \pm 0.0001$ & $18.29 \pm 3.40$ & $99.7 \pm 0.0$ & $12786.5 \pm 62.2$ & $709.84 \pm 113.64$ \\
Online-Adam & 0 & $0.0610 \pm 0.0003$ & $0.0508 \pm 0.0004$ & $0.0355 \pm 0.0001$ & $0.0226 \pm 0.0001$ & $0.0773 \pm 0.0002$ & $28.25 \pm 0.71$ & $0.0 \pm 0.0$ & $6910.0 \pm 29.8$ & $893.05 \pm 42.62$ \\
Online-EWC & 0 & $0.0605 \pm 0.0003$ & $0.0504 \pm 0.0006$ & $0.0353 \pm 0.0001$ & $0.0226 \pm 0.0001$ & $0.0770 \pm 0.0002$ & $28.10 \pm 5.02$ & $0.0 \pm 0.0$ & $6863.2 \pm 43.7$ & $907.81 \pm 71.72$ \\
Experience-Replay-500 & 500 & $0.0503 \pm 0.0001$ & $0.0397 \pm 0.0003$ & $0.0288 \pm 0.0001$ & $0.0207 \pm 0.0002$ & $0.0631 \pm 0.0004$ & $2.08 \pm 0.95$ & $0.0 \pm 0.0$ & $2956.0 \pm 7.8$ & $1115.99 \pm 77.93$ \\
\textbf{F3-Metabolic-Optim} & 0 & $0.0788 \pm 0.0036$ & $0.0555 \pm 0.0034$ & $0.0350 \pm 0.0004$ & $0.0279 \pm 0.0006$ & $0.0752 \pm 0.0013$ & $8.44 \pm 1.91$ & $81.1 \pm 0.3$ & $199.0 \pm 5.3$ & $641.12 \pm 19.54$ \\
\bottomrule
\end{tabular}
\end{table*}
```

## Table 2: Ablation Study of `F3-Metabolic-Optim` Components

| Variant | Active MAE | Shock MAE | Pinball q50 | Pinball q90 | RRF+ (%) | BWT_signed (%) | U_avoid (%) | M1 (L1) | E_proxy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **F3-Metabolic-Optim** | 0.0788 ± 0.0036 | 0.0555 ± 0.0034 | 0.0350 ± 0.0004 | 0.0279 ± 0.0006 | 8.44 ± 1.91% | 3.77 ± 1.40% | 81.1 ± 0.3% | 199.0 ± 5.3 | 641.12 ± 19.54 |
| F3-No-Gating | 0.0583 ± 0.0034 | 0.0440 ± 0.0024 | 0.0297 ± 0.0003 | 0.0230 ± 0.0004 | 8.09 ± 1.62% | 4.82 ± 1.53% | 0.0 ± 0.0% | 423.9 ± 8.4 | 1033.96 ± 28.33 |
| F3-No-ATP | 0.0788 ± 0.0036 | 0.0555 ± 0.0034 | 0.0350 ± 0.0004 | 0.0279 ± 0.0006 | 8.37 ± 1.91% | 3.71 ± 1.37% | 81.0 ± 0.3% | 199.8 ± 5.2 | 647.32 ± 14.10 |
| F3-Random-Gating | 0.0920 ± 0.0121 | 0.0630 ± 0.0081 | 0.0356 ± 0.0014 | 0.0328 ± 0.0010 | 4.59 ± 1.57% | -1.45 ± 2.30% | 81.0 ± 0.4% | 150.2 ± 4.3 | 641.85 ± 12.00 |
| F3-Periodic-Gating | 0.0928 ± 0.0125 | 0.0635 ± 0.0082 | 0.0356 ± 0.0015 | 0.0328 ± 0.0010 | 4.93 ± 1.57% | 0.04 ± 2.44% | 81.1 ± 0.3% | 158.0 ± 3.0 | 663.91 ± 8.26 |
| F3-No-Fisher-Precond | 0.0632 ± 0.0032 | 0.0458 ± 0.0017 | 0.0336 ± 0.0002 | 0.0262 ± 0.0003 | 8.19 ± 1.02% | 5.80 ± 1.01% | 84.4 ± 0.4% | 263.4 ± 6.4 | 604.48 ± 17.44 |
| F3-No-Anchors | 0.0766 ± 0.0031 | 0.0541 ± 0.0029 | 0.0348 ± 0.0004 | 0.0279 ± 0.0006 | 13.89 ± 2.01% | 10.47 ± 2.04% | 81.2 ± 0.4% | 193.8 ± 5.2 | 571.67 ± 4.25 |
| F3-Naive-Global-Threshold | 0.0958 ± 0.0042 | 0.0663 ± 0.0037 | 0.0447 ± 0.0007 | 0.0415 ± 0.0013 | 0.27 ± 0.47% | -5.31 ± 1.75% | 97.0 ± 0.1% | 52.2 ± 0.6 | 507.86 ± 6.52 |

### Table 2 (LaTeX)
```latex
\begin{table}[t]
\centering
\caption{Ablation of Dual-EMA homeostatic surprisal gating, Virtual ATP reservoir (\texttt{F3-No-ATP}), retrospective matched-rate mechanistic controls (\texttt{F3-Random-Gating}, \texttt{F3-Periodic-Gating}, parameterized by F3's observed evaluation update rate), mean-normalized Fisher-EMA preconditioning, and sparse top-quantile synaptic anchors in \texttt{F3-Metabolic-Optim}. Mean $\pm$ std across 3 seeds (42, 137, 2027) on the blind 70\% chronological evaluation split.}
\label{tab:h3_ablations}
\begin{tabular}{lrrrrrrrr}
\toprule
Variant & Active MAE & Shock MAE & $L_{q50}$ & $L_{q90}$ & $\text{RRF}_+$ (\%) & $U_{\text{avoid}}$ (\%) & $M_1$ & $E_{\text{proxy}}$ (J) \\
\midrule
\textbf{F3-Metabolic-Optim} & $0.0788 \pm 0.0036$ & $0.0555 \pm 0.0034$ & $0.0350 \pm 0.0004$ & $0.0279 \pm 0.0006$ & $8.44 \pm 1.91$ & $81.1 \pm 0.3$ & $199.0 \pm 5.3$ & $641.12 \pm 19.54$ \\
F3-No-Gating & $0.0583 \pm 0.0034$ & $0.0440 \pm 0.0024$ & $0.0297 \pm 0.0003$ & $0.0230 \pm 0.0004$ & $8.09 \pm 1.62$ & $0.0 \pm 0.0$ & $423.9 \pm 8.4$ & $1033.96 \pm 28.33$ \\
F3-No-ATP & $0.0788 \pm 0.0036$ & $0.0555 \pm 0.0034$ & $0.0350 \pm 0.0004$ & $0.0279 \pm 0.0006$ & $8.37 \pm 1.91$ & $81.0 \pm 0.3$ & $199.8 \pm 5.2$ & $647.32 \pm 14.10$ \\
F3-Random-Gating & $0.0920 \pm 0.0121$ & $0.0630 \pm 0.0081$ & $0.0356 \pm 0.0014$ & $0.0328 \pm 0.0010$ & $4.59 \pm 1.57$ & $81.0 \pm 0.4$ & $150.2 \pm 4.3$ & $641.85 \pm 12.00$ \\
F3-Periodic-Gating & $0.0928 \pm 0.0125$ & $0.0635 \pm 0.0082$ & $0.0356 \pm 0.0015$ & $0.0328 \pm 0.0010$ & $4.93 \pm 1.57$ & $81.1 \pm 0.3$ & $158.0 \pm 3.0$ & $663.91 \pm 8.26$ \\
F3-No-Fisher-Precond & $0.0632 \pm 0.0032$ & $0.0458 \pm 0.0017$ & $0.0336 \pm 0.0002$ & $0.0262 \pm 0.0003$ & $8.19 \pm 1.02$ & $84.4 \pm 0.4$ & $263.4 \pm 6.4$ & $604.48 \pm 17.44$ \\
F3-No-Anchors & $0.0766 \pm 0.0031$ & $0.0541 \pm 0.0029$ & $0.0348 \pm 0.0004$ & $0.0279 \pm 0.0006$ & $13.89 \pm 2.01$ & $81.2 \pm 0.4$ & $193.8 \pm 5.2$ & $571.67 \pm 4.25$ \\
F3-Naive-Global-Threshold & $0.0958 \pm 0.0042$ & $0.0663 \pm 0.0037$ & $0.0447 \pm 0.0007$ & $0.0415 \pm 0.0013$ & $0.27 \pm 0.47$ & $97.0 \pm 0.1$ & $52.2 \pm 0.6$ & $507.86 \pm 6.52$ \\
\bottomrule
\end{tabular}
\end{table}
```

## Table 3: Illustrative Economic Evaluation of Flexible Compute Dispatch (REDATA Context, Law 15.504/2026)

Illustrative Scenario Parameters (not statutory tariffs): Co-located Flexible Load = `10.0 MW/complex` (`8 x 10 MW = 80 MW` fleet aggregate), Slot = `0.5 h` (`5.0 MWh/slot/complex`), Baseline Captured Value = `R$ 180/MWh`, Baseline False-Dispatch Penalty = `R$ 240/MWh`, Accounting = `true_realized_gnra_t_plus_1`.

| Controller | Dispatched Slots | Fleet Captured (MWh) | Fleet Penalty (MWh) | Fleet Net Value (BRL) | Per-Complex 10 MW Net (BRL) | Oracle Eff. (%) |
|---|---:|---:|---:|---:|---:|---:|
| *Perfect-Foresight-Oracle* | 36,112 | 179,535.49 | 1,024.51 | R$ 32,070,506.22 | R$ 4,008,813.28 | 100.00% |
| Naive-Persistence | 23,215 ± 0 | 110,210.79 ± 0.00 | 5,864.21 ± 0.00 | R$ 18,430,533.48 ± 0.00 | R$ 2,303,816.69 ± 0.00 | 57.47 ± 0.00% |
| Seasonal-Persistence-24h | 23,202 ± 0 | 93,070.03 ± 0.00 | 22,939.97 ± 0.00 | R$ 11,247,011.34 ± 0.00 | R$ 1,405,876.42 ± 0.00 | 35.07 ± 0.00% |
| Online-Linear-Ridge | 33,018 ± 83 | 110,310.71 ± 65.97 | 54,780.95 ± 379.94 | R$ 6,708,500.58 ± 86,643.28 | R$ 838,562.57 ± 10,830.41 | 20.92 ± 0.27% |
| Static-Holdout | 15,393 ± 583 | 72,012.53 ± 2,651.30 | 4,954.14 ± 579.05 | R$ 11,773,262.04 ± 445,683.44 | R$ 1,471,657.76 ± 55,710.43 | 36.71 ± 1.39% |
| Periodic-Retrain | 24,749 ± 85 | 105,388.07 ± 135.29 | 18,355.26 ± 461.22 | R$ 14,564,590.66 ± 122,785.31 | R$ 1,820,573.83 ± 15,348.16 | 45.41 ± 0.38% |
| Online-Adam | 24,902 ± 222 | 106,201.48 ± 320.52 | 18,308.52 ± 836.76 | R$ 14,722,220.34 ± 158,674.55 | R$ 1,840,277.54 ± 19,834.32 | 45.90 ± 0.50% |
| Online-EWC | 24,872 ± 224 | 106,250.90 ± 549.11 | 18,110.76 ± 751.91 | R$ 14,778,578.70 ± 159,963.34 | R$ 1,847,322.34 ± 19,995.42 | 46.08 ± 0.50% |
| Experience-Replay-500 | 22,195 ± 166 | 104,187.73 ± 543.08 | 6,788.94 ± 314.87 | R$ 17,124,444.29 ± 50,275.72 | R$ 2,140,555.54 ± 6,284.47 | 53.40 ± 0.15% |
| **F3-Metabolic-Optim** | 23,397 ± 1,098 | 110,620.79 ± 4,518.28 | 6,364.21 ± 1,168.98 | R$ 18,384,332.92 ± 615,918.96 | R$ 2,298,041.62 ± 76,989.87 | 57.32 ± 1.92% |

### Table 3 (LaTeX)
```latex
\begin{table}[t]
\centering
\caption{Illustrative economic evaluation of flexible compute dispatch (REDATA context, Law 15.504/2026) for 8 co-located 10\,MW complexes (80\,MW fleet aggregate; illustrative rates R\$ 180/MWh captured vs.\ R\$ 240/MWh penalty; retrospective realized GNRa$_{t+1}$). Mean $\pm$ std across 3 seeds (42, 137, 2027) on the blind 70\% chronological evaluation split.}
\label{tab:h3_redata_oracle}
\begin{tabular}{lrrrrrr}
\toprule
Controller & Slots & Captured (MWh) & Penalty (MWh) & Fleet Net (BRL) & Per-Complex Net (BRL) & Oracle Eff. (\%) \\
\midrule
\textit{Perfect-Foresight-Oracle} & 36112 & 179535.49 & 1024.51 & 32070506.22 & 4008813.28 & 100.00 \\
Naive-Persistence & $23215 \pm 0$ & $110210.79 \pm 0.00$ & $5864.21 \pm 0.00$ & $18430533.48 \pm 0.00$ & $2303816.69 \pm 0.00$ & $57.47 \pm 0.00$ \\
Seasonal-Persistence-24h & $23202 \pm 0$ & $93070.03 \pm 0.00$ & $22939.97 \pm 0.00$ & $11247011.34 \pm 0.00$ & $1405876.42 \pm 0.00$ & $35.07 \pm 0.00$ \\
Online-Linear-Ridge & $33018 \pm 83$ & $110310.71 \pm 65.97$ & $54780.95 \pm 379.94$ & $6708500.58 \pm 86643.28$ & $838562.57 \pm 10830.41$ & $20.92 \pm 0.27$ \\
Static-Holdout & $15393 \pm 583$ & $72012.53 \pm 2651.30$ & $4954.14 \pm 579.05$ & $11773262.04 \pm 445683.44$ & $1471657.76 \pm 55710.43$ & $36.71 \pm 1.39$ \\
Periodic-Retrain & $24749 \pm 85$ & $105388.07 \pm 135.29$ & $18355.26 \pm 461.22$ & $14564590.66 \pm 122785.31$ & $1820573.83 \pm 15348.16$ & $45.41 \pm 0.38$ \\
Online-Adam & $24902 \pm 222$ & $106201.48 \pm 320.52$ & $18308.52 \pm 836.76$ & $14722220.34 \pm 158674.55$ & $1840277.54 \pm 19834.32$ & $45.90 \pm 0.50$ \\
Online-EWC & $24872 \pm 224$ & $106250.90 \pm 549.11$ & $18110.76 \pm 751.91$ & $14778578.70 \pm 159963.34$ & $1847322.34 \pm 19995.42$ & $46.08 \pm 0.50$ \\
Experience-Replay-500 & $22195 \pm 166$ & $104187.73 \pm 543.08$ & $6788.94 \pm 314.87$ & $17124444.29 \pm 50275.72$ & $2140555.54 \pm 6284.47$ & $53.40 \pm 0.15$ \\
\textbf{F3-Metabolic-Optim} & $23397 \pm 1098$ & $110620.79 \pm 4518.28$ & $6364.21 \pm 1168.98$ & $18384332.92 \pm 615918.96$ & $2298041.62 \pm 76989.87$ & $57.32 \pm 1.92$ \\
\bottomrule
\end{tabular}
\end{table}
```

## Table 4: Spatial Generalization — Plant-Level vs. State-Level Granularity

- **Primary (Plant-Level)**: `data\processed\ons_features_plant.parquet` (`98,080` blind eval steps) | **Secondary (State-Level)**: `data\processed\ons_features_state.parquet` (`145,397` blind eval steps)

| Method | Plant-Level Active MAE | State-Level Active MAE | Plant-Level BWT (%) | State-Level BWT (%) | Plant-Level U_avoid (%) | State-Level U_avoid (%) | Plant-Level Oracle Eff. (%) | State-Level Oracle Eff. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive-Persistence | 0.0523 ± 0.0000 | 0.0395 ± 0.0000 | 0.00 ± 0.00% | 0.00 ± 0.00% | 100.0 ± 0.0% | 100.0 ± 0.0% | 57.47 ± 0.00% | 56.70 ± 0.00% |
| Seasonal-Persistence-24h | 0.1718 ± 0.0000 | 0.1381 ± 0.0000 | 0.00 ± 0.00% | 0.00 ± 0.00% | 100.0 ± 0.0% | 100.0 ± 0.0% | 35.07 ± 0.00% | 45.30 ± 0.00% |
| Online-Linear-Ridge | 0.0861 ± 0.0017 | 0.0932 ± 0.0031 | 18.69 ± 2.12% | 13.31 ± 2.73% | 0.0 ± 0.0% | 0.0 ± 0.0% | 20.92 ± 0.27% | 32.27 ± 0.28% |
| Static-Holdout | 0.0812 ± 0.0021 | 0.1014 ± 0.0251 | 0.00 ± 0.00% | 0.00 ± 0.00% | 80.0 ± 0.0% | 80.0 ± 0.0% | 36.71 ± 1.39% | 36.54 ± 2.52% |
| Periodic-Retrain | 0.0554 ± 0.0003 | 0.0421 ± 0.0006 | 18.29 ± 3.40% | 1.82 ± 0.81% | 99.7 ± 0.0% | 99.7 ± 0.0% | 45.41 ± 0.38% | 47.68 ± 0.19% |
| Online-Adam | 0.0610 ± 0.0003 | 0.0547 ± 0.0016 | 28.25 ± 0.71% | 26.22 ± 0.80% | 0.0 ± 0.0% | 0.0 ± 0.0% | 45.90 ± 0.50% | 47.02 ± 0.31% |
| Online-EWC | 0.0605 ± 0.0003 | 0.0481 ± 0.0002 | 28.10 ± 5.02% | 15.97 ± 1.12% | 0.0 ± 0.0% | 0.0 ± 0.0% | 46.08 ± 0.50% | 18.72 ± 0.54% |
| Experience-Replay-500 | 0.0503 ± 0.0001 | 0.0347 ± 0.0004 | 2.08 ± 0.95% | 12.85 ± 2.63% | 0.0 ± 0.0% | 0.0 ± 0.0% | 53.40 ± 0.15% | 53.65 ± 1.31% |
| **F3-Metabolic-Optim** | 0.0788 ± 0.0036 | 0.0551 ± 0.0081 | 8.44 ± 1.91% | 9.94 ± 3.35% | 81.1 ± 0.3% | 81.9 ± 0.3% | 57.32 ± 1.92% | 55.94 ± 0.87% |

### Table 4 (LaTeX)
```latex
\begin{table*}[t]
\centering
\caption{Cross-granularity generalization comparing Plant-Level (micro plant complexes) and State-Level (macro subsystem/state aggregates) on real ONS Constrained-off streams. Mean $\pm$ std across 3 seeds (42, 137, 2027) on the blind 70\% chronological evaluation split.}
\label{tab:h3_plant_vs_state}
\begin{tabular}{lrrrrrrrr}
\toprule
Method & Plant MAE & State MAE & Plant BWT (\%) & State BWT (\%) & Plant $U_{\text{avoid}}$ & State $U_{\text{avoid}}$ & Plant Eff. (\%) & State Eff. (\%) \\
\midrule
Naive-Persistence & $0.0523 \pm 0.0000$ & $0.0395 \pm 0.0000$ & $0.00 \pm 0.00$ & $0.00 \pm 0.00$ & $100.0 \pm 0.0$ & $100.0 \pm 0.0$ & $57.47 \pm 0.00$ & $56.70 \pm 0.00$ \\
Seasonal-Persistence-24h & $0.1718 \pm 0.0000$ & $0.1381 \pm 0.0000$ & $0.00 \pm 0.00$ & $0.00 \pm 0.00$ & $100.0 \pm 0.0$ & $100.0 \pm 0.0$ & $35.07 \pm 0.00$ & $45.30 \pm 0.00$ \\
Online-Linear-Ridge & $0.0861 \pm 0.0017$ & $0.0932 \pm 0.0031$ & $18.69 \pm 2.12$ & $13.31 \pm 2.73$ & $0.0 \pm 0.0$ & $0.0 \pm 0.0$ & $20.92 \pm 0.27$ & $32.27 \pm 0.28$ \\
Static-Holdout & $0.0812 \pm 0.0021$ & $0.1014 \pm 0.0251$ & $0.00 \pm 0.00$ & $0.00 \pm 0.00$ & $80.0 \pm 0.0$ & $80.0 \pm 0.0$ & $36.71 \pm 1.39$ & $36.54 \pm 2.52$ \\
Periodic-Retrain & $0.0554 \pm 0.0003$ & $0.0421 \pm 0.0006$ & $18.29 \pm 3.40$ & $1.82 \pm 0.81$ & $99.7 \pm 0.0$ & $99.7 \pm 0.0$ & $45.41 \pm 0.38$ & $47.68 \pm 0.19$ \\
Online-Adam & $0.0610 \pm 0.0003$ & $0.0547 \pm 0.0016$ & $28.25 \pm 0.71$ & $26.22 \pm 0.80$ & $0.0 \pm 0.0$ & $0.0 \pm 0.0$ & $45.90 \pm 0.50$ & $47.02 \pm 0.31$ \\
Online-EWC & $0.0605 \pm 0.0003$ & $0.0481 \pm 0.0002$ & $28.10 \pm 5.02$ & $15.97 \pm 1.12$ & $0.0 \pm 0.0$ & $0.0 \pm 0.0$ & $46.08 \pm 0.50$ & $18.72 \pm 0.54$ \\
Experience-Replay-500 & $0.0503 \pm 0.0001$ & $0.0347 \pm 0.0004$ & $2.08 \pm 0.95$ & $12.85 \pm 2.63$ & $0.0 \pm 0.0$ & $0.0 \pm 0.0$ & $53.40 \pm 0.15$ & $53.65 \pm 1.31$ \\
\textbf{F3-Metabolic-Optim} & $0.0788 \pm 0.0036$ & $0.0551 \pm 0.0081$ & $8.44 \pm 1.91$ & $9.94 \pm 3.35$ & $81.1 \pm 0.3$ & $81.9 \pm 0.3$ & $57.32 \pm 1.92$ & $55.94 \pm 0.87$ \\
\bottomrule
\end{tabular}
\end{table*}
```

## Week 8 Go/No-Go Gate Summary (Hypothesis H3)

- **Gate 1 (Frugality)**: `PASS_HARD=True`, `PASS_TARGET_50%=True` — $U_{\text{avoid}} = 81.08\%$, $M_1$ reduction vs Online-Adam = `97.12%`, vs Online-EWC = `97.1%`
- **Gate 2 (Regime Stability, 0-Replay)**: `PASS=True` — $\text{BWT} = 8.440\%$ ($\le 10\%$), Replay slots = `0`
- **Gate 3 (Predictive & Commercial Parity)**: `PASS=False` — Within 2% of ER-500 = `False`, >= 15% better than Static-Holdout = `False`
- **Overall Decision**: **`NO-GO`**

## Table 5: Supplementary Synthetic Urban Mobility Stress Test (SPTrans/CET-SP Parameterized Corridors)

- **Data Provenance (Synthetic Stress Test, NOT Live API)**: `cet_sptrans_calibrated_corridor_twin` | **Architectural Reuse**: Exact 3,632-param model trained from scratch | **Corridors**: `8` parameterized corridors (`15-min` cadence, `60` days = `46,080` causal steps) | **Seeds**: `[42, 137, 2027]` (`mean ± std`, ddof=1) | **Peak RSS**: `178.50 MB` (< 400 MB)
- **Purged Chronological Split (Embargo $H=6$, 90 min)**: Calibration (`30%`, `13,768` steps) | Purged (`48` steps) | Blind Eval (`70%`, `32,264` steps) | **Frozen `F3-Metabolic-Optim` Params**: `eta=0.012`, `tau_gate=1.15`, `lambda_anchor=0.15`, `lambda_damp=0.25` | **H3 Gate Decision**: **`NO-GO`**

| Method | Replay | Active MAE | Shock MAE | Pinball q50 | Pinball q90 | H(1..6) MAE | RRF+ (%) | U_avoid (%) | M1 (L1) | ms/step | E_proxy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive-Persistence | 0 | 0.0462 ± 0.0000 | 0.0702 ± 0.0000 | 0.0386 ± 0.0000 | 0.0386 ± 0.0000 | 0.0861 ± 0.0000 | 0.00 ± 0.00% | 100.0 ± 0.0% | 0.0 ± 0.0 | 0.0356 ± 0.0002 | 40.10 ± 0.32 |
| Seasonal-Persistence-24h | 0 | 0.1363 ± 0.0000 | 0.0970 ± 0.0000 | 0.0530 ± 0.0000 | 0.0536 ± 0.0000 | 0.1113 ± 0.0000 | 0.00 ± 0.00% | 100.0 ± 0.0% | 0.0 ± 0.0 | 0.0357 ± 0.0002 | 40.29 ± 0.32 |
| Online-Linear-Ridge | 0 | 0.1689 ± 0.0015 | 0.1864 ± 0.0019 | 0.0707 ± 0.0006 | 0.0379 ± 0.0003 | 0.1484 ± 0.0014 | 24.06 ± 5.13% | 0.0 ± 0.0% | 1743.1 ± 6.1 | 0.0810 ± 0.0007 | 90.60 ± 1.14 |
| Static-Holdout | 0 | 0.1558 ± 0.0184 | 0.1205 ± 0.0126 | 0.0462 ± 0.0016 | 0.0329 ± 0.0014 | 0.0937 ± 0.0024 | 0.00 ± 0.00% | 80.0 ± 0.0% | 495.9 ± 5.8 | 0.0711 ± 0.0008 | 80.39 ± 1.09 |
| Periodic-Retrain | 336 | 0.0612 ± 0.0020 | 0.0687 ± 0.0002 | 0.0367 ± 0.0004 | 0.0257 ± 0.0005 | 0.0801 ± 0.0008 | 16.13 ± 2.09% | 99.7 ± 0.0% | 1462.3 ± 12.6 | 0.1095 ± 0.0045 | 123.41 ± 4.96 |
| Online-Adam | 0 | 0.0756 ± 0.0048 | 0.0949 ± 0.0034 | 0.0375 ± 0.0005 | 0.0247 ± 0.0001 | 0.0806 ± 0.0010 | 21.86 ± 5.04% | 0.0 ± 0.0% | 1172.7 ± 6.4 | 0.1285 ± 0.0002 | 144.38 ± 0.95 |
| Online-EWC | 0 | 0.0630 ± 0.0032 | 0.0877 ± 0.0014 | 0.0403 ± 0.0002 | 0.0263 ± 0.0002 | 0.0880 ± 0.0005 | 40.79 ± 5.39% | 0.0 ± 0.0% | 2084.7 ± 6.3 | 0.1364 ± 0.0090 | 152.94 ± 9.66 |
| Experience-Replay-500 | 500 | 0.0443 ± 0.0006 | 0.0695 ± 0.0012 | 0.0349 ± 0.0002 | 0.0224 ± 0.0002 | 0.0768 ± 0.0005 | 11.29 ± 7.88% | 0.0 ± 0.0% | 1917.3 ± 5.4 | 0.1648 ± 0.0050 | 187.94 ± 9.66 |
| **F3-Metabolic-Optim** | 0 | 0.0825 ± 0.0152 | 0.0739 ± 0.0033 | 0.0403 ± 0.0012 | 0.0295 ± 0.0014 | 0.0866 ± 0.0019 | 6.01 ± 1.25% | 86.0 ± 0.1% | 203.5 ± 3.1 | 0.0824 ± 0.0003 | 92.60 ± 0.32 |
| F3-No-Anchors | 0 | 0.0818 ± 0.0135 | 0.0735 ± 0.0031 | 0.0402 ± 0.0012 | 0.0293 ± 0.0014 | 0.0865 ± 0.0019 | 6.05 ± 1.37% | 86.0 ± 0.1% | 201.3 ± 3.7 | 0.0755 ± 0.0026 | 84.58 ± 3.01 |

### Table 5 (LaTeX)
```latex
\begin{table*}[t]
\centering
\caption{Supplementary synthetic urban mobility stress test parameterized by S\~{a}o Paulo (SPTrans/CET-SP) bus-corridor operational characteristics (8 synthetic corridors, 15-min intervals, 60 days, 6-step delayed causal feedback; provenance: \texttt{cet\_sptrans\_calibrated\_corridor\_twin}, NOT live empirical telemetry). Mean $\pm$ std across 3 seeds (42, 137, 2027) on the blind 70\% chronological evaluation split (32,264 steps) via architectural reuse from scratch of the 3,632-parameter model, including \texttt{F3-No-Anchors}.}
\label{tab:h3_mobility_generalization}
\begin{tabular}{lrrrrrrrrrr}
\toprule
Method & Replay & Active MAE & Shock MAE & $L_{q50}$ & $L_{q90}$ & $H_{1..6}$ MAE & $\text{RRF}_+$ (\%) & $U_{\text{avoid}}$ (\%) & $M_1$ & $E_{\text{proxy}}$ (J) \\
\midrule
Naive-Persistence & 0 & $0.0462 \pm 0.0000$ & $0.0702 \pm 0.0000$ & $0.0386 \pm 0.0000$ & $0.0386 \pm 0.0000$ & $0.0861 \pm 0.0000$ & $0.00 \pm 0.00$ & $100.0 \pm 0.0$ & $0.0 \pm 0.0$ & $40.10 \pm 0.32$ \\
Seasonal-Persistence-24h & 0 & $0.1363 \pm 0.0000$ & $0.0970 \pm 0.0000$ & $0.0530 \pm 0.0000$ & $0.0536 \pm 0.0000$ & $0.1113 \pm 0.0000$ & $0.00 \pm 0.00$ & $100.0 \pm 0.0$ & $0.0 \pm 0.0$ & $40.29 \pm 0.32$ \\
Online-Linear-Ridge & 0 & $0.1689 \pm 0.0015$ & $0.1864 \pm 0.0019$ & $0.0707 \pm 0.0006$ & $0.0379 \pm 0.0003$ & $0.1484 \pm 0.0014$ & $24.06 \pm 5.13$ & $0.0 \pm 0.0$ & $1743.1 \pm 6.1$ & $90.60 \pm 1.14$ \\
Static-Holdout & 0 & $0.1558 \pm 0.0184$ & $0.1205 \pm 0.0126$ & $0.0462 \pm 0.0016$ & $0.0329 \pm 0.0014$ & $0.0937 \pm 0.0024$ & $0.00 \pm 0.00$ & $80.0 \pm 0.0$ & $495.9 \pm 5.8$ & $80.39 \pm 1.09$ \\
Periodic-Retrain & 336 & $0.0612 \pm 0.0020$ & $0.0687 \pm 0.0002$ & $0.0367 \pm 0.0004$ & $0.0257 \pm 0.0005$ & $0.0801 \pm 0.0008$ & $16.13 \pm 2.09$ & $99.7 \pm 0.0$ & $1462.3 \pm 12.6$ & $123.41 \pm 4.96$ \\
Online-Adam & 0 & $0.0756 \pm 0.0048$ & $0.0949 \pm 0.0034$ & $0.0375 \pm 0.0005$ & $0.0247 \pm 0.0001$ & $0.0806 \pm 0.0010$ & $21.86 \pm 5.04$ & $0.0 \pm 0.0$ & $1172.7 \pm 6.4$ & $144.38 \pm 0.95$ \\
Online-EWC & 0 & $0.0630 \pm 0.0032$ & $0.0877 \pm 0.0014$ & $0.0403 \pm 0.0002$ & $0.0263 \pm 0.0002$ & $0.0880 \pm 0.0005$ & $40.79 \pm 5.39$ & $0.0 \pm 0.0$ & $2084.7 \pm 6.3$ & $152.94 \pm 9.66$ \\
Experience-Replay-500 & 500 & $0.0443 \pm 0.0006$ & $0.0695 \pm 0.0012$ & $0.0349 \pm 0.0002$ & $0.0224 \pm 0.0002$ & $0.0768 \pm 0.0005$ & $11.29 \pm 7.88$ & $0.0 \pm 0.0$ & $1917.3 \pm 5.4$ & $187.94 \pm 9.66$ \\
\textbf{F3-Metabolic-Optim} & 0 & $0.0825 \pm 0.0152$ & $0.0739 \pm 0.0033$ & $0.0403 \pm 0.0012$ & $0.0295 \pm 0.0014$ & $0.0866 \pm 0.0019$ & $6.01 \pm 1.25$ & $86.0 \pm 0.1$ & $203.5 \pm 3.1$ & $92.60 \pm 0.32$ \\
F3-No-Anchors & 0 & $0.0818 \pm 0.0135$ & $0.0735 \pm 0.0031$ & $0.0402 \pm 0.0012$ & $0.0293 \pm 0.0014$ & $0.0865 \pm 0.0019$ & $6.05 \pm 1.37$ & $86.0 \pm 0.1$ & $201.3 \pm 3.7$ & $84.58 \pm 3.01$ \\
\bottomrule
\end{tabular}
\end{table*}
```
