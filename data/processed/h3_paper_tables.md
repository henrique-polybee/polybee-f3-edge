# F3-Edge (Hypothesis H3) — Publication Benchmark Tables

- **Generated (UTC)**: `2026-11-29T14:39:26+00:00` | **Mode**: `smoke-benchmark` | **Steps**: `34,504` | **Peak RSS**: `135.71 MB` (< 800 MB)
- **Energy Telemetry Source**: `cpu_process_time_tdp_calibrated_35.0W` | **Week 8 Go/No-Go Gate**: **`GO`**

## Table 1: Comparative Continual-Learning Baselines on ONS Constrained-off Stream

| Method | Replay | Active MAE | Shock MAE | Pinball q50 | Pinball q90 | H(1..6) MAE | BWT (%) | U_avoid (%) | M1 (L1) | ms/step | Energy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static-Holdout | 0 | 0.3031 | 0.1807 | 0.0772 | 0.0604 | 0.1622 | 3.40% | 80.0% | 5486.7 | 0.0749 | 89.14 |
| Periodic-Retrain | 336 | 0.1734 | 0.1208 | 0.0508 | 0.0372 | 0.1079 | 0.03% | 99.7% | 4024.7 | 0.2125 | 253.20 |
| Online-Adam | 0 | 0.2133 | 0.1661 | 0.0778 | 0.0463 | 0.1639 | 6.26% | 0.0% | 27938.8 | 0.3440 | 412.89 |
| Online-EWC | 0 | 0.1819 | 0.1366 | 0.0681 | 0.0438 | 0.1460 | 16.56% | 0.0% | 27762.3 | 0.3420 | 406.88 |
| Experience-Replay-500 | 500 | 0.1749 | 0.1373 | 0.0607 | 0.0390 | 0.1283 | 0.24% | 0.0% | 29009.2 | 0.8250 | 973.44 |
| **F3-Metabolic-Optim** | 0 | 0.1753 | 0.1297 | 0.0513 | 0.0383 | 0.1082 | 0.89% | 59.8% | 2785.1 | 0.1245 | 148.75 |

### Table 1 (LaTeX)
```latex
\begin{table*}[t]
\centering
\caption{Prequential continual-learning comparison on the Brazilian ONS Constrained-off stream (30-min intervals, delayed causal 6-step horizon feedback).}
\label{tab:h3_baselines}
\begin{tabular}{lrrrrrrrrrr}
\toprule
Method & Replay & Active MAE & Shock MAE & $L_{q50}$ & $L_{q90}$ & $H_{1..6}$ MAE & BWT (\%) & $U_{\text{avoid}}$ (\%) & $M_1$ & Energy (J) \\
\midrule
Static-Holdout & 0 & 0.3031 & 0.1807 & 0.0772 & 0.0604 & 0.1622 & 3.40 & 80.0 & 5486.7 & 89.14 \\
Periodic-Retrain & 336 & 0.1734 & 0.1208 & 0.0508 & 0.0372 & 0.1079 & 0.03 & 99.7 & 4024.7 & 253.20 \\
Online-Adam & 0 & 0.2133 & 0.1661 & 0.0778 & 0.0463 & 0.1639 & 6.26 & 0.0 & 27938.8 & 412.89 \\
Online-EWC & 0 & 0.1819 & 0.1366 & 0.0681 & 0.0438 & 0.1460 & 16.56 & 0.0 & 27762.3 & 406.88 \\
Experience-Replay-500 & 500 & 0.1749 & 0.1373 & 0.0607 & 0.0390 & 0.1283 & 0.24 & 0.0 & 29009.2 & 973.44 \\
\textbf{F3-Metabolic-Optim} & 0 & 0.1753 & 0.1297 & 0.0513 & 0.0383 & 0.1082 & 0.89 & 59.8 & 2785.1 & 148.75 \\
\bottomrule
\end{tabular}
\end{table*}
```

## Table 2: Ablation Study of `F3-Metabolic-Optim` Components

| Variant | Active MAE | Shock MAE | Pinball q50 | Pinball q90 | BWT (%) | U_avoid (%) | M1 (L1) | Energy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **F3-Metabolic-Optim** | 0.1753 | 0.1297 | 0.0513 | 0.0383 | 0.89% | 59.8% | 2785.1 | 148.75 |
| F3-No-Gating | 0.1766 | 0.1246 | 0.0497 | 0.0347 | 1.87% | 0.0% | 6320.6 | 193.59 |
| F3-No-Fisher-Precond | 0.1749 | 0.1299 | 0.0506 | 0.0391 | 0.66% | 60.0% | 1811.7 | 130.16 |
| F3-No-Anchors | 0.1737 | 0.1289 | 0.0513 | 0.0385 | 0.70% | 59.3% | 2795.5 | 177.73 |
| F3-Naive-Global-Threshold | 0.1794 | 0.2260 | 0.0734 | 0.0573 | 0.02% | 98.8% | 123.1 | 213.28 |

### Table 2 (LaTeX)
```latex
\begin{table}[t]
\centering
\caption{Ablation of homeostatic surprisal gating, Fisher-EMA preconditioning, and multi-regime synaptic anchors in \texttt{F3-Metabolic-Optim}.}
\label{tab:h3_ablations}
\begin{tabular}{lrrrrrrrr}
\toprule
Variant & Active MAE & Shock MAE & $L_{q50}$ & $L_{q90}$ & BWT (\%) & $U_{\text{avoid}}$ (\%) & $M_1$ & Energy (J) \\
\midrule
\textbf{F3-Metabolic-Optim} & 0.1753 & 0.1297 & 0.0513 & 0.0383 & 0.89 & 59.8 & 2785.1 & 148.75 \\
F3-No-Gating & 0.1766 & 0.1246 & 0.0497 & 0.0347 & 1.87 & 0.0 & 6320.6 & 193.59 \\
F3-No-Fisher-Precond & 0.1749 & 0.1299 & 0.0506 & 0.0391 & 0.66 & 60.0 & 1811.7 & 130.16 \\
F3-No-Anchors & 0.1737 & 0.1289 & 0.0513 & 0.0385 & 0.70 & 59.3 & 2795.5 & 177.73 \\
F3-Naive-Global-Threshold & 0.1794 & 0.2260 & 0.0734 & 0.0573 & 0.02 & 98.8 & 123.1 & 213.28 \\
\bottomrule
\end{tabular}
\end{table}
```

## Table 3: REDATA Economic Dispatch Oracle (10 MW Flexible Data Center / BESS, Law 15.504/2026)

Reference Parameters: Flexible Load = `10.0 MW`, Slot = `0.5 h`, Captured Value = `R$ 180/MWh`, False-Dispatch Penalty = `R$ 240/MWh`.

| Controller | Dispatched Slots | Captured (MWh) | False Penalty (MWh) | Net Value (BRL) | Oracle Capture Eff. (%) |
|---|---:|---:|---:|---:|---:|
| *Perfect-Foresight-Oracle* | 9,217 | 45,974.07 | 110.93 | R$ 8,248,709.96 | 100.00% |
| Static-Holdout | 11,667 | 20,400.63 | 37,934.37 | R$ -5,432,137.16 | -65.85% |
| Periodic-Retrain | 7,159 | 22,296.73 | 13,498.27 | R$ 773,826.19 | 9.38% |
| Online-Adam | 14,345 | 24,745.44 | 46,979.56 | R$ -6,820,916.14 | -82.69% |
| Online-EWC | 12,723 | 23,543.37 | 40,071.63 | R$ -5,379,383.03 | -65.21% |
| Experience-Replay-500 | 12,153 | 28,241.63 | 32,523.37 | R$ -2,722,114.15 | -33.00% |
| **F3-Metabolic-Optim** | 6,079 | 21,737.62 | 8,657.38 | R$ 1,835,002.05 | 22.25% |

### Table 3 (LaTeX)
```latex
\begin{table}[t]
\centering
\caption{REDATA economic dispatch simulation for a co-located 10\,MW flexible data center / BESS under Law 15.504/2026 (R\$ 180/MWh captured vs.\ R\$ 240/MWh penalty).}
\label{tab:h3_redata_oracle}
\begin{tabular}{lrrrrr}
\toprule
Controller & Slots & Captured (MWh) & Penalty (MWh) & Net Value (BRL) & Oracle Eff. (\%) \\
\midrule
\textit{Perfect-Foresight-Oracle} & 9217 & 45974.07 & 110.93 & 8248709.96 & 100.00 \\
Static-Holdout & 11667 & 20400.63 & 37934.37 & -5432137.16 & -65.85 \\
Periodic-Retrain & 7159 & 22296.73 & 13498.27 & 773826.19 & 9.38 \\
Online-Adam & 14345 & 24745.44 & 46979.56 & -6820916.14 & -82.69 \\
Online-EWC & 12723 & 23543.37 & 40071.63 & -5379383.03 & -65.21 \\
Experience-Replay-500 & 12153 & 28241.63 & 32523.37 & -2722114.15 & -33.00 \\
\textbf{F3-Metabolic-Optim} & 6079 & 21737.62 & 8657.38 & 1835002.05 & 22.25 \\
\bottomrule
\end{tabular}
\end{table}
```

## Week 8 Go/No-Go Gate Summary (Hypothesis H3)

- **Gate 1 (Frugality)**: `PASS_HARD=True`, `PASS_TARGET_50%=True` — $U_{\text{avoid}} = 59.84\%$, $M_1$ reduction vs Online-Adam = `90.03%`, vs Online-EWC = `89.97%`
- **Gate 2 (Regime Stability, 0-Replay)**: `PASS=True` — $\text{BWT} = 0.890\%$ ($\le 10\%$), Replay slots = `0`
- **Gate 3 (Predictive & Commercial Parity)**: `PASS=True` — Within 2% of ER-500 = `True`, >= 15% better than Static-Holdout = `True`
- **Overall Decision**: **`GO`**
