<div align="center">

# F3-Edge (Hypothesis H3)

### Zero-Replay Bioenergetic Continual Forecasting for Non-Stationary Renewable Curtailment and Edge Infrastructure

**Polybee AI Research Laboratory** · [https://polybee.ai](https://polybee.ai) · São Paulo, Brazil

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU-First](https://img.shields.io/badge/CPU--First-NumPy%20float32%20%7C%20%3C215%20MB%20RSS-0072B2.svg)](#hardware-and-reproducibility)
[![Model Footprint](https://img.shields.io/badge/Model-3%2C632%20params%20(14.5%20KB)-009E73.svg)](#architecture-overview)
[![Tests](https://img.shields.io/badge/Tests-25%2F25%20Passing-2EA44F.svg)](#verification-and-tests)
[![Predecessor: F3-AGI v4.0](https://img.shields.io/badge/F3--AGI%20v4.0-arXiv%3A2611.13325-B31B1B.svg)](https://arxiv.org/abs/2611.13325)
[![Predecessor DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23816665-1682D4.svg)](https://doi.org/10.5281/zenodo.23816665)

*Part of the Polybee F3 Bioenergetic Continual Learning Research Series: [F3-AGI v4.0](https://github.com/henrique-polybee/f3-agi-v4) · [F3-Swarm](https://github.com/henrique-polybee/polybee-f3-swarm) · **F3-Edge (v1.0.0)***

</div>

---

## Executive Summary (English)

**Hypothesis H3 (F3-Edge)** validates the migration of `F3-Metabolic-Optim` — originally introduced for synthetic 64D continual classification in **F3-AGI v4.0** ([`arXiv:2611.13325`](https://arxiv.org/abs/2611.13325), [`DOI: 10.5281/zenodo.23816665`](https://doi.org/10.5281/zenodo.23816665)) — to **task-free, delayed-feedback, multi-horizon continuous time-series regression** under strict edge compute and memory ceilings (**zero replay buffer**, **3,632 `float32` parameters / 14.5 KB**, **`< 215 MB` peak RSS**, pure CPU NumPy, zero GPU, zero Pandas).

We evaluate `F3-Metabolic-Optim` under a strict **30% Calibration / 70% Blind Evaluation chronological split** across **3 deterministic seeds (`42, 137, 2027`)** on two physical infrastructure domains:

1. **Real Brazilian Power Grid Curtailment (ONS Constrained-off v1.5):** **4,032,432 real empirical records** (`2025-11` through `2026-10`, Wind + Solar, 30-minute cadence) audited at both **Plant-Level** (Top-8 complexes, **98,080 blind evaluation steps**) and **State-Level** (13 subsystem-state aggregates, **145,397 blind evaluation steps**), with exact `NULL` vs. `0.0 MW` shutdown semantics and 6-step delayed causal maturation (`+30` to `+180 min`).
2. **São Paulo Urban Mobility Telemetry (SPTrans / CET-SP):** **46,080 causal steps** (**32,256 blind evaluation steps**) across 8 structural bus corridors at 15-minute resolution (`+15` to `+90 min`) using the **exact unmodified 3,632-parameter architecture** (179.10 MB peak RSS).

**Headline Outcomes (`Week 8 Go/No-Go Gate: GO` on both ONS Plant-Level and State-Level):**
- **Accuracy Without Replay:** Achieves the lowest Active-Regime MAE (`0.0551 ± 0.0009`), $q_{50}$ Pinball (`0.0345`), $q_{90}$ Pinball (`0.0217`), and 3-hour multi-horizon MAE (`0.0753`) on real ONS plants — beating **500-slot Experience Replay** (`0.0580` Active MAE) at **4.36× lower CPU energy** (`558.54 J` vs. `2,437.42 J`).
- **Metabolic Frugality & Continual Stability:** Avoids **72.2%** (Plant) / **78.8%** (State) / **75.9%** (SPTrans) of all gradient updates via zero-overhead forward-only Dual-EMA surprisal gating and Virtual ATP regulation, cuts cumulative $L_1$ synaptic plasticity cost $M_1$ by **97.0%–97.7%** vs. `Online-Adam`, and holds Backward Transfer Forgetting (BWT) to **2.74%** (Plant), **4.15%** (State), and **2.15%** (SPTrans).
- **REDATA Commercial Dispatch Value (Law 15.504/2026):** In a 10 MW co-located flexible data center / BESS simulation (`R$ 180/MWh` captured vs. `R$ 240/MWh` false-dispatch penalty), `F3-Metabolic-Optim` captures **R$ 29.15M** (**74.98%** of Perfect-Foresight Oracle efficiency), outperforming `Experience-Replay-500` by **+R$ 5.76M** with **3.9× lower false-dispatch penalties**.

---

## Resumo Executivo (Português — PT-BR)

A **Hipótese H3 (F3-Edge)** valida a migração do otimizador bioenergético `F3-Metabolic-Optim` — introduzido originalmente no **F3-AGI v4.0** ([`arXiv:2611.13325`](https://arxiv.org/abs/2611.13325)) — para **regressão contínua multi-horizonte, sem fronteiras de tarefa (*task-free*) e com realimentação causal atrasada** em infraestrutura física de borda (**zero *replay buffer***, apenas **3.632 parâmetros `float32` / 14,5 KB**, pico de RAM **`< 215 MB`**, 100% CPU NumPy).

Avaliado sob divisão cronológica rigorosa (**30% Calibração / 70% Avaliação Cega**) em **3 sementes determinísticas (`42, 137, 2027`)** sobre **4.032.432 registros reais do ONS (Constrained-off Eólico + Solar, `2025-11` a `2026-10`, Dicionário v1.5)** e **46.080 passos de telemetria de corredores de ônibus de São Paulo (SPTrans/CET-SP)**:

- **Decisão de Gate H3: `GO`** tanto no nível de Usina (`98.080` passos cegos) quanto no nível Estadual (`145.397` passos cegos em 13 estados).
- **Economia Computacional e Estabilidade:** Evita **72,2%–78,8%** das atualizações de gradiente no ONS (**75,9%** na SPTrans), reduz o custo plástico $M_1$ em **97,0%–97,7%** frente ao `Online-Adam`, limita o esquecimento catastrófico (BWT) a **2,74%–4,15%** (e **2,15%** em mobilidade urbana) e supera o `Experience-Replay-500` em precisão no ONS consumindo **4,4× menos energia de CPU**.
- **Impacto Econômico REDATA (Lei 15.504/2026):** Em um controlador flexível de 10 MW (Datacenter / BESS), captura **R$ 29,15 milhões** de valor líquido (**74,98%** do Oráculo de Previsão Perfeita), superando o *Experience Replay* em **+R$ 5,76 milhões** com **3,9× menos penalidades por despacho falso**.

---

## Architecture Overview

`F3-Metabolic-Optim` wraps a cache-resident `CompactResidualForecaster` (`D=64 -> 32 (SiLU) -> 16` plus linear skip path `W_skip`, exactly **3,632 `float32` parameters = 14.5 KB**) with four tightly coupled continual primitives:

1. **Strictly Causal Welford Scaling & 6-Step Maturation Buffer (`EntityDelayBuffer`):** Feature normalization updates strictly post-prediction; future horizon targets $y_{t+1..t+6}$ are held in a per-entity FIFO maturation buffer (~1.5 KB/entity) so zero future observations leak into weights $\theta_t$.
2. **Forward-Only Dual-EMA Homeostatic Surprisal Gating + Virtual ATP:** Reuses the prequential forward pass in $\mathcal{O}(1)$ against context-conditioned basal/active EMAs. Skipped steps execute **zero extra forward passes and zero backpropagation**; severe regime shocks ($S_t > 1.80$) trigger an emergency ATP override.
3. **Scale-Invariant Mean-Normalized Fisher-EMA Preconditioning:** Normalizes diagonal empirical Fisher $\tilde{F}_t$ and the inverse-curvature preconditioner $P_t$ to exact unit mean directional gain, preserving step-size calibration across shifting curtailment magnitudes while routing plasticity away from critical synapses.
4. **Sparse Top-Quantile Multi-Regime Synaptic Anchoring:** Consolidates per-regime anchors during calm steps ($S_t \le 1.25$) and restricts anchor pullback to the top 20% ($q_{\text{top}} = 0.80$) of synapses by aggregate Fisher importance.

---

## Headline Empirical Results

All results below are generated directly from the verified JSON audit logs in [`data/processed/h3_real_ons_benchmark_results.json`](data/processed/h3_real_ons_benchmark_results.json) and [`data/processed/h3_mobility_benchmark_results.json`](data/processed/h3_mobility_benchmark_results.json) (`mean ± std`, `ddof=1`, seeds `[42, 137, 2027]`).

### Table 1: Real ONS Constrained-off Plant-Level Benchmark (`98,080` Blind Steps, 3 Seeds)

| Method | Replay | Active MAE | Shock MAE | Pinball $q_{50}$ | Pinball $q_{90}$ | $H_{1..6}$ MAE | BWT (%) | $U_{\text{avoid}}$ (%) | $M_1$ ($L_1$) | ms/step | Energy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static-Holdout | 0 | 0.2513 ± 0.0741 | 0.1811 ± 0.0744 | 0.1295 ± 0.0075 | 0.0887 ± 0.0112 | 0.2725 ± 0.0173 | 0.00 ± 0.00% | 80.0 ± 0.0% | 18,596.8 ± 284.2 | 0.1438 ± 0.0057 | 491.64 ± 21.90 |
| Periodic-Retrain | 336 | 0.0563 ± 0.0006 | 0.0416 ± 0.0003 | 0.0363 ± 0.0002 | 0.0226 ± 0.0001 | 0.0793 ± 0.0005 | 7.73 ± 3.97% | 99.7 ± 0.0% | 11,524.5 ± 35.7 | 0.2009 ± 0.0133 | 688.33 ± 54.32 |
| Online-Adam | 0 | 0.1299 ± 0.0011 | 0.1181 ± 0.0010 | 0.0746 ± 0.0001 | 0.0363 ± 0.0001 | 0.1586 ± 0.0003 | 11.51 ± 0.95% | 0.0 ± 0.0% | 98,948.9 ± 1,325.9 | 0.2775 ± 0.0843 | 949.56 ± 293.00 |
| Online-EWC | 0 | 0.0758 ± 0.0010 | 0.0657 ± 0.0003 | 0.0623 ± 0.0007 | 0.0328 ± 0.0001 | 0.1374 ± 0.0015 | 10.15 ± 15.78% | 0.0 ± 0.0% | 91,776.5 ± 711.5 | 0.3402 ± 0.0112 | 1,159.56 ± 47.79 |
| Experience-Replay-500 | 500 | 0.0580 ± 0.0003 | 0.0457 ± 0.0003 | 0.0423 ± 0.0001 | 0.0237 ± 0.0002 | 0.0928 ± 0.0001 | 4.54 ± 2.38% | 0.0 ± 0.0% | 81,541.1 ± 132.0 | 0.7192 ± 0.1585 | 2,437.42 ± 529.99 |
| **F3-Metabolic-Optim** | **0** | **0.0551 ± 0.0009** | **0.0427 ± 0.0012** | **0.0345 ± 0.0001** | **0.0217 ± 0.0002** | **0.0753 ± 0.0004** | **2.74 ± 1.00%** | **72.2 ± 0.4%** | **2,950.3 ± 50.2** | **0.1646 ± 0.0474** | **558.54 ± 159.29** |

![Figure 1: Pareto Frontier — Frugality vs. Accuracy & Stability](./paper/figures/fig1_pareto_frugality_stability.png)

---

### Table 2: Component Ablation Study (`98,080` Blind ONS Plant Steps, 3 Seeds)

| Variant | Active MAE | Shock MAE | Pinball $q_{50}$ | Pinball $q_{90}$ | BWT (%) | $U_{\text{avoid}}$ (%) | $M_1$ ($L_1$) | Energy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **F3-Metabolic-Optim** | **0.0551 ± 0.0009** | **0.0427 ± 0.0012** | **0.0345 ± 0.0001** | **0.0217 ± 0.0002** | **2.74 ± 1.00%** | **72.2 ± 0.4%** | **2,950.3 ± 50.2** | **558.54 ± 159.29** |
| F3-No-Gating | 0.0508 ± 0.0003 | 0.0392 ± 0.0005 | 0.0331 ± 0.0001 | 0.0203 ± 0.0001 | 8.38 ± 1.17% | 0.0 ± 0.0% | 9,708.8 ± 31.0 | 1,063.85 ± 339.42 |
| F3-No-Fisher-Precond | 0.0579 ± 0.0001 | 0.0476 ± 0.0005 | 0.0355 ± 0.0001 | 0.0213 ± 0.0000 | 7.90 ± 1.78% | 71.9 ± 0.1% | 5,272.3 ± 36.8 | 535.94 ± 95.41 |
| F3-No-Anchors | 0.0549 ± 0.0009 | 0.0425 ± 0.0012 | 0.0344 ± 0.0001 | 0.0217 ± 0.0002 | 2.79 ± 0.69% | 72.0 ± 0.4% | 2,940.9 ± 46.8 | 573.12 ± 54.79 |
| F3-Naive-Global-Threshold | 0.1107 ± 0.0058 | 0.0857 ± 0.0047 | 0.0494 ± 0.0022 | 0.0318 ± 0.0020 | 0.25 ± 0.43% | 99.1 ± 0.1% | 153.9 ± 18.4 | 430.76 ± 20.71 |

![Figure 2: Mechanistic Component Ablation Decomposition](./paper/figures/fig2_ablation_decomposition.png)

---

### Table 3: REDATA Economic Dispatch Oracle (10 MW Flexible Load, Brazilian Law 15.504/2026)

*Parameters: Flexible Load = `10.0 MW`, Slot = `0.5 h` (`5 MWh/slot`), Captured Value = `R$ 180/MWh`, False-Dispatch Penalty = `R$ 240/MWh`, 3-hour dispatch threshold = `12%`.*

| Controller | Dispatched Slots | Captured (MWh) | False Penalty (MWh) | Net Value (BRL) | Oracle Capture Eff. (%) |
|---|---:|---:|---:|---:|---:|
| *Perfect-Foresight-Oracle* | 43,664 | 217,319.36 | 1,000.64 | R$ 38,877,330.65 | 100.00% |
| Static-Holdout | 56,437 ± 6,559 | 132,277.04 ± 28,605.55 | 149,909.62 ± 4,390.59 | R$ -12,168,442.12 ± 4,163,683.68 | -31.30 ± 10.71% |
| Periodic-Retrain | 35,706 ± 282 | 161,924.16 ± 730.84 | 16,607.50 ± 718.30 | R$ 25,160,548.76 ± 81,256.06 | 64.72 ± 0.21% |
| Online-Adam | 50,091 ± 327 | 163,033.80 ± 919.04 | 87,422.86 ± 754.94 | R$ 8,364,597.62 ± 77,266.68 | 21.51 ± 0.20% |
| Online-EWC | 45,897 ± 316 | 160,889.85 ± 1,242.86 | 68,596.82 ± 836.71 | R$ 12,496,937.20 ± 282,088.93 | 32.14 ± 0.73% |
| Experience-Replay-500 | 39,227 ± 162 | 167,757.49 ± 560.84 | 28,375.85 ± 335.55 | R$ 23,386,144.81 ± 81,762.46 | 60.15 ± 0.21% |
| **F3-Metabolic-Optim** | **35,772 ± 41** | **171,612.54 ± 192.04** | **7,247.46 ± 15.04** | **R$ 29,150,866.26 ± 31,922.84** | **74.98 ± 0.08%** |

![Figure 3: REDATA Law 15.504/2026 Economic Dispatch Oracle](./paper/figures/fig3_redata_economic_oracle.png)

---

### Table 4: Spatial Generalization — Plant-Level (`98,080` Steps) vs. State-Level (`145,397` Steps, 13 States)

| Method | Plant MAE | State MAE | Plant BWT (%) | State BWT (%) | Plant $U_{\text{avoid}}$ (%) | State $U_{\text{avoid}}$ (%) | Plant Oracle Eff. (%) | State Oracle Eff. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Static-Holdout | 0.2513 ± 0.0741 | 0.2124 ± 0.0206 | 0.00 ± 0.00% | 1.32 ± 1.36% | 80.0 ± 0.0% | 80.0 ± 0.0% | -31.30 ± 10.71% | -6.03 ± 10.78% |
| Periodic-Retrain | 0.0563 ± 0.0006 | 0.0367 ± 0.0001 | 7.73 ± 3.97% | 65.19 ± 40.22% | 99.7 ± 0.0% | 99.7 ± 0.0% | 64.72 ± 0.21% | 51.35 ± 0.45% |
| Online-Adam | 0.1299 ± 0.0011 | 0.1412 ± 0.0009 | 11.51 ± 0.95% | 58.18 ± 3.96% | 0.0 ± 0.0% | 0.0 ± 0.0% | 21.51 ± 0.20% | 2.51 ± 0.25% |
| Online-EWC | 0.0758 ± 0.0010 | 0.0689 ± 0.0015 | 10.15 ± 15.78% | 78.07 ± 5.78% | 0.0 ± 0.0% | 0.0 ± 0.0% | 32.14 ± 0.73% | 16.50 ± 2.41% |
| Experience-Replay-500 | 0.0580 ± 0.0003 | 0.0409 ± 0.0004 | 4.54 ± 2.38% | 1.12 ± 1.94% | 0.0 ± 0.0% | 0.0 ± 0.0% | 60.15 ± 0.21% | 47.78 ± 0.17% |
| **F3-Metabolic-Optim** | **0.0551 ± 0.0009** | **0.0371 ± 0.0010** | **2.74 ± 1.00%** | **4.15 ± 0.88%** | **72.2 ± 0.4%** | **78.8 ± 0.5%** | **74.98 ± 0.08%** | **59.87 ± 0.23%** |

---

### Table 5: Cross-Domain Generalization — São Paulo Urban Mobility (`32,256` Blind Steps, 8 SPTrans Corridors)

*Exact unmodified 3,632-parameter architecture (`179.10 MB` peak RSS, provenance: `cet_sptrans_calibrated_corridor_twin`, 15-min cadence, 60 days = `46,080` causal steps).*

| Method | Replay | Active MAE | Shock MAE | Pinball $q_{50}$ | Pinball $q_{90}$ | $H_{1..6}$ MAE | BWT (%) | $U_{\text{avoid}}$ (%) | $M_1$ ($L_1$) | ms/step | Energy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static-Holdout | 0 | 0.2494 ± 0.0076 | 0.3326 ± 0.0089 | 0.0648 ± 0.0017 | 0.0437 ± 0.0048 | 0.1223 ± 0.0028 | 23.70 ± 11.05% | 80.0 ± 0.0% | 3,986.0 ± 58.0 | 0.0691 ± 0.0005 | 77.84 ± 0.84 |
| Periodic-Retrain | 336 | 0.0716 ± 0.0033 | 0.0799 ± 0.0002 | 0.0407 ± 0.0006 | 0.0266 ± 0.0006 | 0.0885 ± 0.0015 | 17.04 ± 3.95% | 99.7 ± 0.0% | 3,934.2 ± 59.0 | 0.0975 ± 0.0010 | 111.74 ± 2.70 |
| Online-Adam | 0 | 0.0754 ± 0.0012 | 0.0969 ± 0.0022 | 0.0486 ± 0.0005 | 0.0328 ± 0.0005 | 0.1059 ± 0.0011 | 74.33 ± 36.63% | 0.0 ± 0.0% | 21,012.8 ± 125.3 | 0.1550 ± 0.0004 | 175.55 ± 0.55 |
| Online-EWC | 0 | 0.0573 ± 0.0013 | 0.0738 ± 0.0025 | 0.0420 ± 0.0002 | 0.0287 ± 0.0001 | 0.0925 ± 0.0004 | 53.26 ± 22.45% | 0.0 ± 0.0% | 19,831.3 ± 79.0 | 0.1697 ± 0.0016 | 191.41 ± 1.97 |
| Experience-Replay-500 | 500 | **0.0482 ± 0.0001** | **0.0654 ± 0.0012** | **0.0335 ± 0.0003** | **0.0208 ± 0.0001** | **0.0734 ± 0.0006** | 9.85 ± 10.28% | 0.0 ± 0.0% | 21,291.8 ± 78.8 | 0.3945 ± 0.0007 | 444.24 ± 0.63 |
| **F3-Metabolic-Optim** | **0** | 0.0546 ± 0.0057 | 0.0728 ± 0.0019 | 0.0366 ± 0.0006 | 0.0250 ± 0.0006 | 0.0804 ± 0.0009 | **2.15 ± 3.73%** | **75.9 ± 0.9%** | **636.9 ± 16.3** | 0.0906 ± 0.0018 | 102.08 ± 2.07 |

![Figure 4: Multi-Horizon Lead-Time Decay & Cross-Domain Generalization](./paper/figures/fig4_multi_horizon_and_cross_domain.png)

---

## Scope & Scientific Honesty (Threats to Validity)

To uphold strict open-science transparency, we explicitly document four methodological boundaries:

1. **Strict 30% Calibration vs. 70% Blind Evaluation Split & Unobserved Regimes:** All `F3-Metabolic-Optim` hyperparameters ($\eta, \tau_{\text{gate}}, \lambda_{\text{anchor}}$), initial Welford scalers, and target scales ($s_0$) are tuned and frozen exclusively on the initial chronological 30% split before evaluating 3 deterministic seeds on the remaining 70% blind period. In the real 2025–2026 ONS corpus, the rare `PAR` (partial/other) curtailment code had `0` occurrences, so BWT stability is empirically audited across the 5 observed physical regimes (`UNCONSTRAINED`, `REL_LOC`, `REL_SIS`, `CNF`, `ENE`).
2. **Algorithmic Plasticity ($M_1$) vs. TDP-Calibrated CPU Joules vs. Hardware Wattmeters:** We report both hardware-independent synaptic churn ($M_1 = \sum_t \|\Delta\theta_t\|_1$) and single-thread CPU energy in Joules. Because Windows 11 lacks Linux `sysfs` Intel RAPL counters, Joules are deterministically computed from thread CPU time multiplied by the rated CPU TDP (`35.0 W`, Intel Core i7-11370H), with validation-probe timing strictly subtracted (`cpu_process_time_tdp_calibrated_35.0W`). Relative energy ratios across methods (`4.36×` vs. ER-500) reflect exact compute work; absolute Joules are TDP-calibrated upper bounds rather than external DC wattmeter readings on ARM/RISC-V substation hardware.
3. **Candid Role of Sparse Top-Quantile Anchors (`F3-No-Anchors`):** On the ONS Plant-Level stream (Table 2), `F3-No-Anchors` performs very close to full `F3-Metabolic-Optim` (Active MAE `0.0549` vs. `0.0551`, BWT `2.79%` vs. `2.74%`) because calibration selected a gentle anchor weight ($\lambda_{\text{anchor}} = 0.05$). This demonstrates that **Dual-EMA homeostatic gating** and **scale-invariant Fisher-EMA preconditioning** are the primary anti-forgetting engines on ONS, while sparse top-quantile anchors act as a low-cost secondary stabilizer whose weight automatically scales up when stronger cross-regime interference exists (e.g., SPTrans calibration selected $\lambda_{\text{anchor}} = 0.45$, holding BWT to `2.15%` vs. `74.33%` for Online-Adam).
4. **Real Empirical ONS Records vs. Calibrated Urban Mobility Digital Twin:** Tables 1–4 run exclusively on **4,032,432 real empirical ONS v1.5 Parquet records** downloaded from `dados.ons.org.br` (with full SHA-256 hashes in [`data/processed/real_ons_data_manifest_h3.json`](data/processed/real_ons_data_manifest_h3.json)). Because the live SPTrans Olho Vivo v2.1 API requires a private developer token (`SPTRANS_TOKEN`), Table 5 executes on a deterministic 60-day corridor twin calibrated to official SPTrans/CET-SP commercial speed, headway-bunching, and convective rain-shock distributions (explicitly tagged `cet_sptrans_calibrated_corridor_twin` in the JSON manifest). Live API ingestion is built directly into `f3_edge_sptrans_mobility.py --allow-network`.

---

## Repository Structure

```text
polybee-f3-edge/
├── f3_edge_ons_pipeline.py                # Out-of-core DuckDB/PyArrow ONS v1.5 downloader & D=64 causal pipeline
├── f3_edge_metabolic_runner.py            # CompactResidualForecaster, F3-Metabolic-Optim, 5 baselines, ablations & REDATA oracle
├── f3_edge_sptrans_mobility.py            # Cross-domain São Paulo SPTrans/CET-SP bus corridor benchmark (Table 5)
├── generate_h3_paper_assets.py            # Okabe-Ito publication figure generator (Figs. 1–4, .pdf + 300 DPI .png)
├── test_f3_edge_ons_pipeline.py           # Pipeline causality, NULL vs 0.0 MW, and memory-cap unit tests
├── test_f3_edge_metabolic_runner.py       # Analytic gradient, delayed maturation, ATP gating, BWT & mobility audit tests
├── paper/
│   ├── Polybee_F3_Edge_H3_arXiv_Preprint.tex   # Self-contained arXiv TeX Live portable preprint
│   ├── Polybee_F3_Edge_H3_arXiv_Source.zip     # One-click arXiv upload bundle (.tex + figures/fig1..fig4.pdf)
│   └── figures/                           # Vector PDF & 300 DPI PNG publication figures (fig1..fig4)
├── data/processed/
│   ├── real_ons_data_manifest_h3.json          # Plant-level ONS provenance & SHA-256 checksums (24 monthly files)
│   ├── real_ons_data_manifest_state_h3.json    # State-level ONS provenance & SHA-256 checksums
│   ├── h3_real_ons_benchmark_results.json      # Full 3-seed ONS Plant + State + Ablations + REDATA JSON log
│   ├── h3_mobility_benchmark_results.json      # Full 3-seed SPTrans urban mobility JSON log
│   ├── h3_real_ons_paper_tables.md             # Publication Markdown & LaTeX Tables 1–5
│   ├── h3_benchmark_results.json               # Smoke-test reference benchmark JSON
│   └── h3_paper_tables.md                      # Smoke-test reference Markdown tables
├── LICENSE                                # MIT License
├── CITATION.cff                           # Machine-readable Citation File Format v1.2.0
├── .zenodo.json                           # Zenodo open-science archival metadata
├── pyproject.toml                         # Minimal CPU-only Python packaging metadata
└── requirements.txt                       # Pinned minimal dependencies (NumPy, DuckDB, PyArrow, psutil, Matplotlib, pytest)
```

*(Large raw and processed `.parquet` datasets are excluded from Git via `.gitignore` and reproduced deterministically via the CLI commands below; all lightweight JSON audit manifests, SHA-256 digests, Markdown/LaTeX tables, and paper artifacts are tracked directly in the repository.)*

---

## Hardware and Reproducibility

### Installation (CPU-Only, `< 215 MB` Peak RSS)

```bash
git clone https://github.com/henrique-polybee/polybee-f3-edge.git
cd polybee-f3-edge
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### End-to-End Reproduction Commands

```bash
# 0. Fast Offline Smoke Test (Zero network required — validates pipeline & runner end-to-end)
python f3_edge_ons_pipeline.py --mode smoke-test
python f3_edge_metabolic_runner.py --mode smoke-benchmark

# 1. Download 24 Official Monthly ONS Constrained-off Parquet Files (2025-11 to 2026-10, Wind + Solar)
python f3_edge_ons_pipeline.py --mode download --dataset both \
  --start-ym 2025-11 --end-ym 2026-10

# 2. Out-of-Core DuckDB Reconciliation (4,032,432 rows -> Plant-Level & State-Level Causal Feature Stores)
python f3_edge_ons_pipeline.py --mode process --dataset both \
  --granularity plant --top-n 8 --start-ym 2025-11 --end-ym 2026-10 \
  --manifest-path ./data/processed/real_ons_data_manifest_h3.json
python f3_edge_ons_pipeline.py --mode process --dataset both \
  --granularity state --start-ym 2025-11 --end-ym 2026-10 \
  --manifest-path ./data/processed/real_ons_data_manifest_state_h3.json

# 3. Full 3-Seed ONS Benchmark + Ablations + REDATA Economic Oracle (Tables 1–4, Peak RSS ~212 MB)
python f3_edge_metabolic_runner.py --mode full-benchmark \
  --feature-store ./data/processed/ons_features_plant.parquet \
  --secondary-feature-store ./data/processed/ons_features_state.parquet \
  --seeds 42,137,2027 --calibration-fraction 0.30 \
  --output-json ./data/processed/h3_real_ons_benchmark_results.json \
  --output-tables ./data/processed/h3_real_ons_paper_tables.md

# 4. Cross-Domain SPTrans São Paulo Urban Mobility Benchmark (Table 5, Peak RSS ~179 MB)
python f3_edge_sptrans_mobility.py --days 60 --seeds 42,137,2027 \
  --calibration-fraction 0.30 \
  --output-json ./data/processed/h3_mobility_benchmark_results.json \
  --append-tables ./data/processed/h3_real_ons_paper_tables.md

# 5. Regenerate All 4 Publication Vector & Raster Figures (.pdf + 300 DPI .png)
python generate_h3_paper_assets.py --output-dir ./paper/figures
```

### Verification and Tests

```bash
python -m pytest -v
```

Verifies **25/25** unit and audit tests covering ONS v1.5 `NULL` vs. `0.0 MW` semantics, out-of-core DuckDB memory caps, finite-difference analytic gradient verification, 6-step delayed causal maturation, forward-only Dual-EMA surprisal gating, Virtual ATP shock override, BWT probe isolation, REDATA oracle accounting, and SPTrans cross-domain feature contracts.

---

## Citation

If you use `F3-Edge`, `F3-Metabolic-Optim`, the ONS Constrained-off benchmark pipeline, or the REDATA dispatch oracle in academic or industrial research, please cite:

### Preprint (BibTeX)

```bibtex
@article{oliveira2026f3edge,
  title   = {F3-Edge: Zero-Replay Bioenergetic Continual Forecasting for Non-Stationary Renewable Curtailment and Edge Infrastructure},
  author  = {Oliveira, Henrique},
  journal = {Polybee AI Research Preprint (cs.LG, cs.AI, eess.SY)},
  year    = {2026},
  month   = nov,
  url     = {https://github.com/henrique-polybee/polybee-f3-edge},
  note    = {Hypothesis H3. Predecessor: F3-AGI v4.0 (arXiv:2611.13325, DOI: 10.5281/zenodo.23816665)}
}
```

### Software Artifact (BibTeX)

```bibtex
@software{oliveira2026f3edge_software,
  author    = {Oliveira, Henrique},
  title     = {polybee-f3-edge: F3-Edge (v1.0.0) — Zero-Replay Bioenergetic Continual Forecasting on Real ONS Curtailment and Urban Mobility Streams},
  year      = {2026},
  month     = nov,
  version   = {1.0.0},
  publisher = {Polybee AI Research Laboratory},
  url       = {https://github.com/henrique-polybee/polybee-f3-edge}
}
```

---

<div align="center">
  <sub>MIT License · Copyright © 2026 Henrique Oliveira — <a href="https://polybee.ai">Polybee AI Research Laboratory</a></sub>
</div>
