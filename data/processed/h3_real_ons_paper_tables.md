# F3-Edge (Hypothesis H3) — Publication Benchmark Tables

- **Generated (UTC)**: `2026-11-29T15:37:21+00:00` | **Mode**: `full-benchmark` | **Seeds**: `[42, 137, 2027]` (`mean ± std`, ddof=1) | **Eval Steps**: `98,080` | **Peak RSS**: `212.18 MB` (< 800 MB)
- **Chronological Split**: Calibration (`30%`, `2025-11-01 00:30:00` → `2026-02-18 11:00:00`, `42,024` steps) | Blind Eval (`70%`, `2026-02-18 11:00:00` → `2026-10-31 20:30:00`, `98,080` steps)
- **Frozen Calibrated `F3-Metabolic-Optim` Hyperparameters** (tuned strictly on Calibration Split): `eta=0.0045`, `tau_gate=0.85`, `lambda_anchor=0.05`, `lambda_damp=0.25`, `anchor_top_quantile=0.8`
- **Energy Telemetry Source**: `cpu_process_time_tdp_calibrated_35.0W` | **Week 8 Go/No-Go Gate**: **`GO`**

## Table 1: Comparative Continual-Learning Baselines on ONS Constrained-off Stream

| Method | Replay | Active MAE | Shock MAE | Pinball q50 | Pinball q90 | H(1..6) MAE | BWT (%) | U_avoid (%) | M1 (L1) | ms/step | Energy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static-Holdout | 0 | 0.2513 ± 0.0741 | 0.1811 ± 0.0744 | 0.1295 ± 0.0075 | 0.0887 ± 0.0112 | 0.2725 ± 0.0173 | 0.00 ± 0.00% | 80.0 ± 0.0% | 18596.8 ± 284.2 | 0.1438 ± 0.0057 | 491.64 ± 21.90 |
| Periodic-Retrain | 336 | 0.0563 ± 0.0006 | 0.0416 ± 0.0003 | 0.0363 ± 0.0002 | 0.0226 ± 0.0001 | 0.0793 ± 0.0005 | 7.73 ± 3.97% | 99.7 ± 0.0% | 11524.5 ± 35.7 | 0.2009 ± 0.0133 | 688.33 ± 54.32 |
| Online-Adam | 0 | 0.1299 ± 0.0011 | 0.1181 ± 0.0010 | 0.0746 ± 0.0001 | 0.0363 ± 0.0001 | 0.1586 ± 0.0003 | 11.51 ± 0.95% | 0.0 ± 0.0% | 98948.9 ± 1325.9 | 0.2775 ± 0.0843 | 949.56 ± 293.00 |
| Online-EWC | 0 | 0.0758 ± 0.0010 | 0.0657 ± 0.0003 | 0.0623 ± 0.0007 | 0.0328 ± 0.0001 | 0.1374 ± 0.0015 | 10.15 ± 15.78% | 0.0 ± 0.0% | 91776.5 ± 711.5 | 0.3402 ± 0.0112 | 1159.56 ± 47.79 |
| Experience-Replay-500 | 500 | 0.0580 ± 0.0003 | 0.0457 ± 0.0003 | 0.0423 ± 0.0001 | 0.0237 ± 0.0002 | 0.0928 ± 0.0001 | 4.54 ± 2.38% | 0.0 ± 0.0% | 81541.1 ± 132.0 | 0.7192 ± 0.1585 | 2437.42 ± 529.99 |
| **F3-Metabolic-Optim** | 0 | 0.0551 ± 0.0009 | 0.0427 ± 0.0012 | 0.0345 ± 0.0001 | 0.0217 ± 0.0002 | 0.0753 ± 0.0004 | 2.74 ± 1.00% | 72.2 ± 0.4% | 2950.3 ± 50.2 | 0.1646 ± 0.0474 | 558.54 ± 159.29 |

### Table 1 (LaTeX)
```latex
\begin{table*}[t]
\centering
\caption{Prequential continual-learning comparison on the Brazilian ONS Constrained-off stream (30-min intervals, delayed causal 6-step horizon feedback). Mean $\pm$ std across 3 seeds (42, 137, 2027) on the blind 70\% chronological evaluation split.}
\label{tab:h3_baselines}
\begin{tabular}{lrrrrrrrrrr}
\toprule
Method & Replay & Active MAE & Shock MAE & $L_{q50}$ & $L_{q90}$ & $H_{1..6}$ MAE & BWT (\%) & $U_{\text{avoid}}$ (\%) & $M_1$ & Energy (J) \\
\midrule
Static-Holdout & 0 & $0.2513 \pm 0.0741$ & $0.1811 \pm 0.0744$ & $0.1295 \pm 0.0075$ & $0.0887 \pm 0.0112$ & $0.2725 \pm 0.0173$ & $0.00 \pm 0.00$ & $80.0 \pm 0.0$ & $18596.8 \pm 284.2$ & $491.64 \pm 21.90$ \\
Periodic-Retrain & 336 & $0.0563 \pm 0.0006$ & $0.0416 \pm 0.0003$ & $0.0363 \pm 0.0002$ & $0.0226 \pm 0.0001$ & $0.0793 \pm 0.0005$ & $7.73 \pm 3.97$ & $99.7 \pm 0.0$ & $11524.5 \pm 35.7$ & $688.33 \pm 54.32$ \\
Online-Adam & 0 & $0.1299 \pm 0.0011$ & $0.1181 \pm 0.0010$ & $0.0746 \pm 0.0001$ & $0.0363 \pm 0.0001$ & $0.1586 \pm 0.0003$ & $11.51 \pm 0.95$ & $0.0 \pm 0.0$ & $98948.9 \pm 1325.9$ & $949.56 \pm 293.00$ \\
Online-EWC & 0 & $0.0758 \pm 0.0010$ & $0.0657 \pm 0.0003$ & $0.0623 \pm 0.0007$ & $0.0328 \pm 0.0001$ & $0.1374 \pm 0.0015$ & $10.15 \pm 15.78$ & $0.0 \pm 0.0$ & $91776.5 \pm 711.5$ & $1159.56 \pm 47.79$ \\
Experience-Replay-500 & 500 & $0.0580 \pm 0.0003$ & $0.0457 \pm 0.0003$ & $0.0423 \pm 0.0001$ & $0.0237 \pm 0.0002$ & $0.0928 \pm 0.0001$ & $4.54 \pm 2.38$ & $0.0 \pm 0.0$ & $81541.1 \pm 132.0$ & $2437.42 \pm 529.99$ \\
\textbf{F3-Metabolic-Optim} & 0 & $0.0551 \pm 0.0009$ & $0.0427 \pm 0.0012$ & $0.0345 \pm 0.0001$ & $0.0217 \pm 0.0002$ & $0.0753 \pm 0.0004$ & $2.74 \pm 1.00$ & $72.2 \pm 0.4$ & $2950.3 \pm 50.2$ & $558.54 \pm 159.29$ \\
\bottomrule
\end{tabular}
\end{table*}
```

## Table 2: Ablation Study of `F3-Metabolic-Optim` Components

| Variant | Active MAE | Shock MAE | Pinball q50 | Pinball q90 | BWT (%) | U_avoid (%) | M1 (L1) | Energy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **F3-Metabolic-Optim** | 0.0551 ± 0.0009 | 0.0427 ± 0.0012 | 0.0345 ± 0.0001 | 0.0217 ± 0.0002 | 2.74 ± 1.00% | 72.2 ± 0.4% | 2950.3 ± 50.2 | 558.54 ± 159.29 |
| F3-No-Gating | 0.0508 ± 0.0003 | 0.0392 ± 0.0005 | 0.0331 ± 0.0001 | 0.0203 ± 0.0001 | 8.38 ± 1.17% | 0.0 ± 0.0% | 9708.8 ± 31.0 | 1063.85 ± 339.42 |
| F3-No-Fisher-Precond | 0.0579 ± 0.0001 | 0.0476 ± 0.0005 | 0.0355 ± 0.0001 | 0.0213 ± 0.0000 | 7.90 ± 1.78% | 71.9 ± 0.1% | 5272.3 ± 36.8 | 535.94 ± 95.41 |
| F3-No-Anchors | 0.0549 ± 0.0009 | 0.0425 ± 0.0012 | 0.0344 ± 0.0001 | 0.0217 ± 0.0002 | 2.79 ± 0.69% | 72.0 ± 0.4% | 2940.9 ± 46.8 | 573.12 ± 54.79 |
| F3-Naive-Global-Threshold | 0.1107 ± 0.0058 | 0.0857 ± 0.0047 | 0.0494 ± 0.0022 | 0.0318 ± 0.0020 | 0.25 ± 0.43% | 99.1 ± 0.1% | 153.9 ± 18.4 | 430.76 ± 20.71 |

### Table 2 (LaTeX)
```latex
\begin{table}[t]
\centering
\caption{Ablation of forward-only homeostatic surprisal gating, mean-normalized Fisher-EMA preconditioning, and sparse top-quantile synaptic anchors in \texttt{F3-Metabolic-Optim}. Mean $\pm$ std across 3 seeds (42, 137, 2027) on the blind 70\% chronological evaluation split.}
\label{tab:h3_ablations}
\begin{tabular}{lrrrrrrrr}
\toprule
Variant & Active MAE & Shock MAE & $L_{q50}$ & $L_{q90}$ & BWT (\%) & $U_{\text{avoid}}$ (\%) & $M_1$ & Energy (J) \\
\midrule
\textbf{F3-Metabolic-Optim} & $0.0551 \pm 0.0009$ & $0.0427 \pm 0.0012$ & $0.0345 \pm 0.0001$ & $0.0217 \pm 0.0002$ & $2.74 \pm 1.00$ & $72.2 \pm 0.4$ & $2950.3 \pm 50.2$ & $558.54 \pm 159.29$ \\
F3-No-Gating & $0.0508 \pm 0.0003$ & $0.0392 \pm 0.0005$ & $0.0331 \pm 0.0001$ & $0.0203 \pm 0.0001$ & $8.38 \pm 1.17$ & $0.0 \pm 0.0$ & $9708.8 \pm 31.0$ & $1063.85 \pm 339.42$ \\
F3-No-Fisher-Precond & $0.0579 \pm 0.0001$ & $0.0476 \pm 0.0005$ & $0.0355 \pm 0.0001$ & $0.0213 \pm 0.0000$ & $7.90 \pm 1.78$ & $71.9 \pm 0.1$ & $5272.3 \pm 36.8$ & $535.94 \pm 95.41$ \\
F3-No-Anchors & $0.0549 \pm 0.0009$ & $0.0425 \pm 0.0012$ & $0.0344 \pm 0.0001$ & $0.0217 \pm 0.0002$ & $2.79 \pm 0.69$ & $72.0 \pm 0.4$ & $2940.9 \pm 46.8$ & $573.12 \pm 54.79$ \\
F3-Naive-Global-Threshold & $0.1107 \pm 0.0058$ & $0.0857 \pm 0.0047$ & $0.0494 \pm 0.0022$ & $0.0318 \pm 0.0020$ & $0.25 \pm 0.43$ & $99.1 \pm 0.1$ & $153.9 \pm 18.4$ & $430.76 \pm 20.71$ \\
\bottomrule
\end{tabular}
\end{table}
```

## Table 3: REDATA Economic Dispatch Oracle (10 MW Flexible Data Center / BESS, Law 15.504/2026)

Reference Parameters: Flexible Load = `10.0 MW`, Slot = `0.5 h`, Captured Value = `R$ 180/MWh`, False-Dispatch Penalty = `R$ 240/MWh`.

| Controller | Dispatched Slots | Captured (MWh) | False Penalty (MWh) | Net Value (BRL) | Oracle Capture Eff. (%) |
|---|---:|---:|---:|---:|---:|
| *Perfect-Foresight-Oracle* | 43,664 | 217,319.36 | 1,000.64 | R$ 38,877,330.65 | 100.00% |
| Static-Holdout | 56,437 ± 6,559 | 132,277.04 ± 28,605.55 | 149,909.62 ± 4,390.59 | R$ -12,168,442.12 ± 4,163,683.68 | -31.30 ± 10.71% |
| Periodic-Retrain | 35,706 ± 282 | 161,924.16 ± 730.84 | 16,607.50 ± 718.30 | R$ 25,160,548.76 ± 81,256.06 | 64.72 ± 0.21% |
| Online-Adam | 50,091 ± 327 | 163,033.80 ± 919.04 | 87,422.86 ± 754.94 | R$ 8,364,597.62 ± 77,266.68 | 21.51 ± 0.20% |
| Online-EWC | 45,897 ± 316 | 160,889.85 ± 1,242.86 | 68,596.82 ± 836.71 | R$ 12,496,937.20 ± 282,088.93 | 32.14 ± 0.73% |
| Experience-Replay-500 | 39,227 ± 162 | 167,757.49 ± 560.84 | 28,375.85 ± 335.55 | R$ 23,386,144.81 ± 81,762.46 | 60.15 ± 0.21% |
| **F3-Metabolic-Optim** | 35,772 ± 41 | 171,612.54 ± 192.04 | 7,247.46 ± 15.04 | R$ 29,150,866.26 ± 31,922.84 | 74.98 ± 0.08% |

### Table 3 (LaTeX)
```latex
\begin{table}[t]
\centering
\caption{REDATA economic dispatch simulation for a co-located 10\,MW flexible data center / BESS under Law 15.504/2026 (R\$ 180/MWh captured vs.\ R\$ 240/MWh penalty). Mean $\pm$ std across 3 seeds (42, 137, 2027) on the blind 70\% chronological evaluation split.}
\label{tab:h3_redata_oracle}
\begin{tabular}{lrrrrr}
\toprule
Controller & Slots & Captured (MWh) & Penalty (MWh) & Net Value (BRL) & Oracle Eff. (\%) \\
\midrule
\textit{Perfect-Foresight-Oracle} & 43664 & 217319.36 & 1000.64 & 38877330.65 & 100.00 \\
Static-Holdout & $56437 \pm 6559$ & $132277.04 \pm 28605.55$ & $149909.62 \pm 4390.59$ & $-12168442.12 \pm 4163683.68$ & $-31.30 \pm 10.71$ \\
Periodic-Retrain & $35706 \pm 282$ & $161924.16 \pm 730.84$ & $16607.50 \pm 718.30$ & $25160548.76 \pm 81256.06$ & $64.72 \pm 0.21$ \\
Online-Adam & $50091 \pm 327$ & $163033.80 \pm 919.04$ & $87422.86 \pm 754.94$ & $8364597.62 \pm 77266.68$ & $21.51 \pm 0.20$ \\
Online-EWC & $45897 \pm 316$ & $160889.85 \pm 1242.86$ & $68596.82 \pm 836.71$ & $12496937.20 \pm 282088.93$ & $32.14 \pm 0.73$ \\
Experience-Replay-500 & $39227 \pm 162$ & $167757.49 \pm 560.84$ & $28375.85 \pm 335.55$ & $23386144.81 \pm 81762.46$ & $60.15 \pm 0.21$ \\
\textbf{F3-Metabolic-Optim} & $35772 \pm 41$ & $171612.54 \pm 192.04$ & $7247.46 \pm 15.04$ & $29150866.26 \pm 31922.84$ & $74.98 \pm 0.08$ \\
\bottomrule
\end{tabular}
\end{table}
```

## Table 4: Spatial Generalization — Plant-Level vs. State-Level Granularity

- **Primary (Plant-Level)**: `data\processed\ons_features_plant.parquet` (`98,080` blind eval steps) | **Secondary (State-Level)**: `data\processed\ons_features_state.parquet` (`145,397` blind eval steps)

| Method | Plant-Level Active MAE | State-Level Active MAE | Plant-Level BWT (%) | State-Level BWT (%) | Plant-Level U_avoid (%) | State-Level U_avoid (%) | Plant-Level Oracle Eff. (%) | State-Level Oracle Eff. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Static-Holdout | 0.2513 ± 0.0741 | 0.2124 ± 0.0206 | 0.00 ± 0.00% | 1.32 ± 1.36% | 80.0 ± 0.0% | 80.0 ± 0.0% | -31.30 ± 10.71% | -6.03 ± 10.78% |
| Periodic-Retrain | 0.0563 ± 0.0006 | 0.0367 ± 0.0001 | 7.73 ± 3.97% | 65.19 ± 40.22% | 99.7 ± 0.0% | 99.7 ± 0.0% | 64.72 ± 0.21% | 51.35 ± 0.45% |
| Online-Adam | 0.1299 ± 0.0011 | 0.1412 ± 0.0009 | 11.51 ± 0.95% | 58.18 ± 3.96% | 0.0 ± 0.0% | 0.0 ± 0.0% | 21.51 ± 0.20% | 2.51 ± 0.25% |
| Online-EWC | 0.0758 ± 0.0010 | 0.0689 ± 0.0015 | 10.15 ± 15.78% | 78.07 ± 5.78% | 0.0 ± 0.0% | 0.0 ± 0.0% | 32.14 ± 0.73% | 16.50 ± 2.41% |
| Experience-Replay-500 | 0.0580 ± 0.0003 | 0.0409 ± 0.0004 | 4.54 ± 2.38% | 1.12 ± 1.94% | 0.0 ± 0.0% | 0.0 ± 0.0% | 60.15 ± 0.21% | 47.78 ± 0.17% |
| **F3-Metabolic-Optim** | 0.0551 ± 0.0009 | 0.0371 ± 0.0010 | 2.74 ± 1.00% | 4.15 ± 0.88% | 72.2 ± 0.4% | 78.8 ± 0.5% | 74.98 ± 0.08% | 59.87 ± 0.23% |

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
Static-Holdout & $0.2513 \pm 0.0741$ & $0.2124 \pm 0.0206$ & $0.00 \pm 0.00$ & $1.32 \pm 1.36$ & $80.0 \pm 0.0$ & $80.0 \pm 0.0$ & $-31.30 \pm 10.71$ & $-6.03 \pm 10.78$ \\
Periodic-Retrain & $0.0563 \pm 0.0006$ & $0.0367 \pm 0.0001$ & $7.73 \pm 3.97$ & $65.19 \pm 40.22$ & $99.7 \pm 0.0$ & $99.7 \pm 0.0$ & $64.72 \pm 0.21$ & $51.35 \pm 0.45$ \\
Online-Adam & $0.1299 \pm 0.0011$ & $0.1412 \pm 0.0009$ & $11.51 \pm 0.95$ & $58.18 \pm 3.96$ & $0.0 \pm 0.0$ & $0.0 \pm 0.0$ & $21.51 \pm 0.20$ & $2.51 \pm 0.25$ \\
Online-EWC & $0.0758 \pm 0.0010$ & $0.0689 \pm 0.0015$ & $10.15 \pm 15.78$ & $78.07 \pm 5.78$ & $0.0 \pm 0.0$ & $0.0 \pm 0.0$ & $32.14 \pm 0.73$ & $16.50 \pm 2.41$ \\
Experience-Replay-500 & $0.0580 \pm 0.0003$ & $0.0409 \pm 0.0004$ & $4.54 \pm 2.38$ & $1.12 \pm 1.94$ & $0.0 \pm 0.0$ & $0.0 \pm 0.0$ & $60.15 \pm 0.21$ & $47.78 \pm 0.17$ \\
\textbf{F3-Metabolic-Optim} & $0.0551 \pm 0.0009$ & $0.0371 \pm 0.0010$ & $2.74 \pm 1.00$ & $4.15 \pm 0.88$ & $72.2 \pm 0.4$ & $78.8 \pm 0.5$ & $74.98 \pm 0.08$ & $59.87 \pm 0.23$ \\
\bottomrule
\end{tabular}
\end{table*}
```

## Week 8 Go/No-Go Gate Summary (Hypothesis H3)

- **Gate 1 (Frugality)**: `PASS_HARD=True`, `PASS_TARGET_50%=True` — $U_{\text{avoid}} = 72.23\%$, $M_1$ reduction vs Online-Adam = `97.02%`, vs Online-EWC = `96.79%`
- **Gate 2 (Regime Stability, 0-Replay)**: `PASS=True` — $\text{BWT} = 2.739\%$ ($\le 10\%$), Replay slots = `0`
- **Gate 3 (Predictive & Commercial Parity)**: `PASS=True` — Within 2% of ER-500 = `True`, >= 15% better than Static-Holdout = `True`
- **Overall Decision**: **`GO`**

## Table 5: Cross-Domain Generalization — São Paulo Urban Mobility (SPTrans Corridors)

- **Data Provenance**: `cet_sptrans_calibrated_corridor_twin` | **Corridors**: `8` São Paulo structural corridors (`15-min` cadence, `60` days = `46,080` causal steps) | **Seeds**: `[42, 137, 2027]` (`mean ± std`, ddof=1) | **Peak RSS**: `179.10 MB` (< 400 MB)
- **Chronological Split**: Calibration (`30%`, `13,824` steps) | Blind Eval (`70%`, `32,256` steps) | **Frozen `F3-Metabolic-Optim` Params**: `eta=0.003`, `tau_gate=0.85`, `lambda_anchor=0.45`, `lambda_damp=0.25` | **H3 Gate Decision**: **`NO-GO`**

| Method | Replay | Active MAE | Shock MAE | Pinball q50 | Pinball q90 | H(1..6) MAE | BWT (%) | U_avoid (%) | M1 (L1) | ms/step | Energy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static-Holdout | 0 | 0.2494 ± 0.0076 | 0.3326 ± 0.0089 | 0.0648 ± 0.0017 | 0.0437 ± 0.0048 | 0.1223 ± 0.0028 | 23.70 ± 11.05% | 80.0 ± 0.0% | 3986.0 ± 58.0 | 0.0691 ± 0.0005 | 77.84 ± 0.84 |
| Periodic-Retrain | 336 | 0.0716 ± 0.0033 | 0.0799 ± 0.0002 | 0.0407 ± 0.0006 | 0.0266 ± 0.0006 | 0.0885 ± 0.0015 | 17.04 ± 3.95% | 99.7 ± 0.0% | 3934.2 ± 59.0 | 0.0975 ± 0.0010 | 111.74 ± 2.70 |
| Online-Adam | 0 | 0.0754 ± 0.0012 | 0.0969 ± 0.0022 | 0.0486 ± 0.0005 | 0.0328 ± 0.0005 | 0.1059 ± 0.0011 | 74.33 ± 36.63% | 0.0 ± 0.0% | 21012.8 ± 125.3 | 0.1550 ± 0.0004 | 175.55 ± 0.55 |
| Online-EWC | 0 | 0.0573 ± 0.0013 | 0.0738 ± 0.0025 | 0.0420 ± 0.0002 | 0.0287 ± 0.0001 | 0.0925 ± 0.0004 | 53.26 ± 22.45% | 0.0 ± 0.0% | 19831.3 ± 79.0 | 0.1697 ± 0.0016 | 191.41 ± 1.97 |
| Experience-Replay-500 | 500 | 0.0482 ± 0.0001 | 0.0654 ± 0.0012 | 0.0335 ± 0.0003 | 0.0208 ± 0.0001 | 0.0734 ± 0.0006 | 9.85 ± 10.28% | 0.0 ± 0.0% | 21291.8 ± 78.8 | 0.3945 ± 0.0007 | 444.24 ± 0.63 |
| **F3-Metabolic-Optim** | 0 | 0.0546 ± 0.0057 | 0.0728 ± 0.0019 | 0.0366 ± 0.0006 | 0.0250 ± 0.0006 | 0.0804 ± 0.0009 | 2.15 ± 3.73% | 75.9 ± 0.9% | 636.9 ± 16.3 | 0.0906 ± 0.0018 | 102.08 ± 2.07 |

### Table 5 (LaTeX)
```latex
\begin{table*}[t]
\centering
\caption{Cross-domain generalization on São Paulo urban bus corridor telemetry (8 SPTrans/CET-SP calibrated corridors, 15-min intervals, 60 days, 6-step delayed causal feedback; provenance: \texttt{cet\_sptrans\_calibrated\_corridor\_twin}). Mean $\pm$ std across 3 seeds (42, 137, 2027) on the blind 70\% chronological evaluation split (32,256 steps) using the exact unmodified 3,632-parameter architecture.}
\label{tab:h3_mobility_generalization}
\begin{tabular}{lrrrrrrrrrr}
\toprule
Method & Replay & Active MAE & Shock MAE & $L_{q50}$ & $L_{q90}$ & $H_{1..6}$ MAE & BWT (\%) & $U_{\text{avoid}}$ (\%) & $M_1$ & Energy (J) \\
\midrule
Static-Holdout & 0 & $0.2494 \pm 0.0076$ & $0.3326 \pm 0.0089$ & $0.0648 \pm 0.0017$ & $0.0437 \pm 0.0048$ & $0.1223 \pm 0.0028$ & $23.70 \pm 11.05$ & $80.0 \pm 0.0$ & $3986.0 \pm 58.0$ & $77.84 \pm 0.84$ \\
Periodic-Retrain & 336 & $0.0716 \pm 0.0033$ & $0.0799 \pm 0.0002$ & $0.0407 \pm 0.0006$ & $0.0266 \pm 0.0006$ & $0.0885 \pm 0.0015$ & $17.04 \pm 3.95$ & $99.7 \pm 0.0$ & $3934.2 \pm 59.0$ & $111.74 \pm 2.70$ \\
Online-Adam & 0 & $0.0754 \pm 0.0012$ & $0.0969 \pm 0.0022$ & $0.0486 \pm 0.0005$ & $0.0328 \pm 0.0005$ & $0.1059 \pm 0.0011$ & $74.33 \pm 36.63$ & $0.0 \pm 0.0$ & $21012.8 \pm 125.3$ & $175.55 \pm 0.55$ \\
Online-EWC & 0 & $0.0573 \pm 0.0013$ & $0.0738 \pm 0.0025$ & $0.0420 \pm 0.0002$ & $0.0287 \pm 0.0001$ & $0.0925 \pm 0.0004$ & $53.26 \pm 22.45$ & $0.0 \pm 0.0$ & $19831.3 \pm 79.0$ & $191.41 \pm 1.97$ \\
Experience-Replay-500 & 500 & $0.0482 \pm 0.0001$ & $0.0654 \pm 0.0012$ & $0.0335 \pm 0.0003$ & $0.0208 \pm 0.0001$ & $0.0734 \pm 0.0006$ & $9.85 \pm 10.28$ & $0.0 \pm 0.0$ & $21291.8 \pm 78.8$ & $444.24 \pm 0.63$ \\
\textbf{F3-Metabolic-Optim} & 0 & $0.0546 \pm 0.0057$ & $0.0728 \pm 0.0019$ & $0.0366 \pm 0.0006$ & $0.0250 \pm 0.0006$ & $0.0804 \pm 0.0009$ & $2.15 \pm 3.73$ & $75.9 \pm 0.9$ & $636.9 \pm 16.3$ & $102.08 \pm 2.07$ \\
\bottomrule
\end{tabular}
\end{table*}
```
