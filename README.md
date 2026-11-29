<div align="center">

# F3-Edge (Hypothesis H3) — `v1.1.0-rc1`

### Zero-Replay Bioenergetic Continual Forecasting for Non-Stationary Renewable Curtailment with a Synthetic Urban Mobility Stress Test

**Polybee AI Research Laboratory** · [https://polybee.ai](https://polybee.ai) · São Paulo, Brazil

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU-First](https://img.shields.io/badge/CPU--First-NumPy%20float32%20%7C%20211%20MB%20RSS-0072B2.svg)](#hardware-and-reproducibility)
[![Model Footprint](https://img.shields.io/badge/Model-3%2C632%20params%20(212.9%20KB%20state)-009E73.svg)](#architecture-overview)
[![Tests](https://img.shields.io/badge/Tests-37%2F37%20Passing-2EA44F.svg)](#verification-and-tests)
[![Predecessor: F3-AGI v4.0](https://img.shields.io/badge/F3--AGI%20v4.0-arXiv%3A2611.13325-B31B1B.svg)](https://arxiv.org/abs/2611.13325)
[![Predecessor DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23816665-1682D4.svg)](https://doi.org/10.5281/zenodo.23816665)

*Part of the Polybee F3 Bioenergetic Continual Learning Research Series: [F3-AGI v4.0](https://github.com/henrique-polybee/f3-agi-v4) · [F3-Swarm](https://github.com/henrique-polybee/polybee-f3-swarm) · **F3-Edge (`v1.1.0-rc1`, branch `scientific-revision-v1.1`)***

</div>

---

## Scientific Revision Note (`v1.1.0-rc1`)

Following an independent pre-submission scientific peer review of `v1.0.0`, branch `scientific-revision-v1.1` (`v1.1.0-rc1`) resolves all critical methodological findings (`CR-01`–`CR-05`) and rigor upgrades (`MA-01`–`MA-09`) — eliminating cross-entity temporal leakage via global chronological synchronous-cohort processing, restricting Top-8 plant selection strictly to the 30% calibration window, adding a 6-step purged temporal embargo, running fair hyperparameter grid searches for all tunable baselines alongside classical time-series baselines (`Naive-Persistence`, `Seasonal-Persistence-24h`, `Online-Linear-Ridge`), evaluating calibration-only frozen-scaler forgetting probes ($\text{RRF}_+$ and $\text{BWT}_{\text{signed}}$), adding equal-budget random/periodic gating and `F3-No-ATP` ablations, correcting REDATA accounting to realized physical $\text{GNRa}_{t+1}$ with explicit $8 \times 10\,\text{MW} = 80\,\text{MW}$ fleet and $10\,\text{MW}$ per-complex views plus 3-scenario tariff sensitivity, and explicitly labeling the urban mobility stress test as synthetic. See [`SCIENTIFIC_REVISION_REPORT.md`](SCIENTIFIC_REVISION_REPORT.md) for the complete `v1.0.0` vs. `v1.1.0-rc1` audit trail.

---

## Executive Summary (English)

**Hypothesis H3 (F3-Edge)** evaluates `F3-Metabolic-Optim` — adapted from **F3-AGI v4.0: Bioenergetically-Gated Active Inference, Metaplastic Preconditioning, and Residual Program Synthesis for Sample-Efficient Abstract Reasoning** ([`arXiv:2611.13325`](https://arxiv.org/abs/2611.13325), [`DOI: 10.5281/zenodo.23816665`](https://doi.org/10.5281/zenodo.23816665)) — on **task-free, delayed-feedback, multi-horizon continuous time-series regression** under strict edge compute and memory ceilings (**zero replay buffer**, **3,632 `float32` parameters / 14.5 KB**, **212.86 KB total $\mathcal{O}(KP + EHD)$ learner state**, **211.06 MB peak RSS**, pure CPU NumPy, zero GPU, zero Pandas).

We evaluate 9 controllers under a leak-free **30% Calibration / 6-Step Purged Embargo / 70% Blind Evaluation chronological split** with **synchronous global-timestamp cohorts** across **3 deterministic seeds (`42, 137, 2027`)**:

1. **Real Brazilian Power Grid Curtailment (ONS Constrained-off v1.5):** **4,032,432 real empirical records** (`2025-11` through `2026-10`, Wind + Solar, 30-minute cadence) audited at both **Plant-Level** (Top-8 calibration-selected complexes, **98,080 blind evaluation steps**) and **State-Level** (13 subsystem-state aggregates, **145,397 blind evaluation steps**), with exact `NULL` vs. `0.0 MW` shutdown semantics and 6-step delayed physical maturation (`+30` to `+180 min`).
2. **Supplementary Synthetic Urban Mobility Stress Test (SPTrans/CET-SP Parameterized Corridors — NOT live empirical telemetry):** **46,080 causal steps** (**32,256 blind evaluation steps**, provenance `cet_sptrans_calibrated_corridor_twin`) across 8 synthetic corridors parameterized by published São Paulo bus-corridor operational distributions (`15-min` cadence, `+15` to `+90 min`), evaluating **architectural reuse trained from scratch** (171.69 MB peak RSS).

**Honest Predefined Falsifiable Gate Outcomes (ONS Plant-Level & State-Level):**
- **Gate 1 (Frugality) — `PASS`:** Avoids **81.1%** (Plant) / **81.9%** (State) / **86.4%** (Synthetic Mobility) of gradient updates, slashes cumulative $L_1$ plasticity cost $M_1$ by **97.12%** (Plant) and **97.38%** (State) vs. calibrated `Online-Adam`, and runs at **1.74× lower TDP-scaled CPU-time energy proxy** ($E_{\text{proxy}} = t_{\text{CPU}} \times 35\,\text{W}$) than `Experience-Replay-500` (`641.12 J` vs. `1,115.99 J`).
- **Gate 2 (Zero-Replay Stability) — `PASS`:** Holds calibration-probe Regime-Revisit Forgetting ($\text{RRF}_+$) to **8.44%** (Plant), **9.94%** (State), and **5.10%** (Synthetic Mobility) with 0 replay slots — vs. **28.25%** (`Online-Adam`) and **28.10%** (`Online-EWC`) on Plant-Level ONS.
- **Gate 3 (Predictive Parity) — `FAIL` (Overall Verdict: `NO-GO`):** Under leak-free execution and fair baseline calibration, enforcing $\text{RRF}_+ \le 10\%$ on the calibration split selects conservative plasticity (`eta=0.003, tau_gate=1.15, lambda_anchor=0.25`), yielding Active MAE `0.0788 ± 0.0036` vs. `0.0503` for fairly tuned `Experience-Replay-500` and `0.0523` for `Naive-Persistence`.
- **Illustrative REDATA Flexible Compute Dispatch (Law 15.504/2026 Context, 8×10 MW = 80 MW Fleet):** Despite higher raw MAE, `F3-Metabolic-Optim` achieves the **highest net economic value among all learned models** — **R$ 18.38M ± 0.62M fleet** (**R$ 2.30M ± 0.08M per 10 MW complex**, **57.32 ± 1.92%** of Perfect-Foresight Oracle), outperforming `Experience-Replay-500` (`53.40%`), `Online-EWC` (`46.08%`), and `Online-Adam` (`45.90%`) across Conservative (`150/300`), Baseline (`180/240`), and Favorable (`200/200` BRL/MWh) illustrative tariff scenarios, and matching `Naive-Persistence` (`57.47%`).
- **Key Mechanistic Ablation Insights:** Dual-EMA homeostatic surprisal beats equal-budget random and periodic gating by **14.3%–15.1% Active MAE** (`0.0788` vs. `0.0920`–`0.0928`); sparse top-quantile anchors cut forgetting by **39.2%** (`8.44%` vs. `13.89%` for `F3-No-Anchors`); and `F3-No-ATP` demonstrates transparently that Virtual ATP rarely binds under steady-state 81% update skipping.

---

## Resumo Executivo (Português — PT-BR)

A **Hipótese H3 (F3-Edge, `v1.1.0-rc1`)** avalia o otimizador bioenergético `F3-Metabolic-Optim` — adaptado do **F3-AGI v4.0** ([`arXiv:2611.13325`](https://arxiv.org/abs/2611.13325)) — em **regressão contínua multi-horizonte *task-free* com realimentação causal atrasada** sob estrita ordenação cronológica global (coortes síncronas por *timestamp*), seleção de usinas exclusivamente na janela de calibração (30%), embargo temporal purgado de 6 passos e calibração justa de hiperparâmetros para todos os *baselines* (**zero *replay buffer***, **3.632 parâmetros `float32`**, **212,86 KB de estado total**, pico de RAM **211,06 MB**, 100% CPU NumPy).

Avaliado em **3 sementes determinísticas (`42, 137, 2027`)** sobre **4.032.432 registros reais do ONS (Constrained-off Eólico + Solar, `2025-11` a `2026-10`, Dicionário v1.5)** e um **teste de estresse sintético suplementar de mobilidade urbana parametrizado por corredores SPTrans/CET-SP** (reuso arquitetural treinado do zero, não telemetria empírica ao vivo):

- **Gates Predefinidos (ONS Usinas e Estados):** **Gate 1 (Frugalidade) = `PASS`** (**81,1%–81,9%** de atualizações evitadas; redução de **97,1%–97,4%** em $M_1$ vs. `Online-Adam`), **Gate 2 (Estabilidade Zero-Replay) = `PASS`** ($\text{RRF}_+ = 8,44\%$ Usinas / $9,94\%$ Estados vs. $28,25\%$ `Online-Adam`), **Gate 3 (Paridade Preditiva vs. ER-500) = `FAIL`** -> Decisão geral honesta **`NO-GO`** (Active MAE `0,0788` vs. `0,0503` do `Experience-Replay-500` calibrado e `0,0523` da `Naive-Persistence`).
- **Avaliação Econômica Ilustrativa REDATA (Contexto Lei 15.504/2026, frota 8×10 MW = 80 MW, contabilidade $\text{GNRa}_{t+1}$ realizada):** `F3-Metabolic-Optim` obtém o **maior valor líquido entre todos os modelos treinados** — **R$ 18,38M na frota** (**R$ 2,30M por complexo de 10 MW**, **57,32%** do Oráculo), superando `Experience-Replay-500` (`53,40%`), `Online-EWC` (`46,08%`) e `Online-Adam` (`45,90%`).

---

## Architecture Overview

`F3-Metabolic-Optim` wraps a cache-resident `CompactResidualForecaster` (`D=64 -> 32 (SiLU) -> 16` plus linear skip path `W_skip`, exactly **3,632 `float32` parameters = 14.5 KB**; **212.86 KB** complete $\mathcal{O}(KP + EHD)$ learner state):

1. **Synchronous Global-Timestamp Cohorts & 6-Step Physical Maturation (`EntityDelayBuffer`):** All entities at timestamp $t_{\text{global}}$ are predicted using frozen $(\theta_t, \text{scaler}_{t-1})$ before any gradient or Welford update executes; horizon targets $y_{t+1..t+6}$ are popped only when elapsed wall-clock time satisfies $\Delta t \ge H \cdot \Delta_{\text{slot}}$.
2. **Forward-Only Dual-EMA Homeostatic Surprisal Gating + Virtual ATP:** Reuses the prequential forward pass in $\mathcal{O}(1)$ against basal/active context EMAs. Skipped entity steps execute **zero extra forward passes and zero backpropagation**; severe regime shocks ($S_{t,e} > 1.80$) override ATP.
3. **Scale-Invariant Mean-Normalized Fisher-EMA Preconditioning:** Normalizes diagonal empirical Fisher $\tilde{F}_t$ and the inverse-curvature preconditioner $P_t$ to exact unit mean directional gain.
4. **Sparse Top-Quantile Multi-Regime Synaptic Anchoring:** Consolidates per-regime anchors during calm steps ($S_{t,e} \le 1.25$) and applies pullback strictly to the top 20% ($q_{\text{top}} = 0.80$) of parameters by aggregate Fisher importance before Fisher preconditioning and element-wise clipping (`[-0.08, 0.08]`).

---

## Headline Empirical Results (`v1.1.0-rc1`)

All tables below come verbatim from [`data/processed/h3_real_ons_benchmark_results.json`](data/processed/h3_real_ons_benchmark_results.json), [`data/processed/h3_mobility_benchmark_results.json`](data/processed/h3_mobility_benchmark_results.json), and [`data/processed/h3_real_ons_paper_tables.md`](data/processed/h3_real_ons_paper_tables.md) (`mean ± std`, `ddof=1`, seeds `[42, 137, 2027]`).

### Table 1: Real ONS Constrained-off Plant-Level Benchmark (`98,080` Blind Steps, 3 Seeds)

| Method | Replay | Active MAE | Shock MAE | Pinball $q_{50}$ | Pinball $q_{90}$ | PICP $q_{50}/q_{90}$ (%) | $H_{1..6}$ MAE | $\text{RRF}_+$ (%) | $U_{\text{avoid}}$ (%) | $M_1$ ($L_1$) | ms/step | $E_{\text{proxy}}$ (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive-Persistence | 0 | 0.0523 ± 0.0000 | 0.0399 ± 0.0000 | 0.0311 ± 0.0000 | 0.0311 ± 0.0000 | 60.0/60.0 | 0.0688 ± 0.0000 | 0.00 ± 0.00% | 100.0 ± 0.0% | 0.0 ± 0.0 | 0.0798 ± 0.0039 | 274.90 ± 13.40 |
| Seasonal-Persistence-24h | 0 | 0.1718 ± 0.0000 | 0.1193 ± 0.0000 | 0.0484 ± 0.0000 | 0.0484 ± 0.0000 | 52.3/52.3 | 0.0988 ± 0.0000 | 0.00 ± 0.00% | 100.0 ± 0.0% | 0.0 ± 0.0 | 0.0786 ± 0.0070 | 269.79 ± 21.93 |
| Online-Linear-Ridge | 0 | 0.0861 ± 0.0017 | 0.0756 ± 0.0015 | 0.0478 ± 0.0003 | 0.0286 ± 0.0001 | 55.3/88.2 | 0.1029 ± 0.0004 | 18.69 ± 2.12% | 0.0 ± 0.0% | 5,106.6 ± 11.9 | 0.1734 ± 0.0286 | 593.36 ± 96.40 |
| Static-Holdout | 0 | 0.0812 ± 0.0021 | 0.0561 ± 0.0019 | 0.0362 ± 0.0003 | 0.0305 ± 0.0014 | 40.7/71.2 | 0.0782 ± 0.0011 | 0.00 ± 0.00% | 80.0 ± 0.0% | 1,290.1 ± 34.5 | 0.1274 ± 0.0425 | 440.23 ± 143.73 |
| Periodic-Retrain | 336 | 0.0554 ± 0.0003 | 0.0422 ± 0.0003 | 0.0315 ± 0.0000 | 0.0221 ± 0.0001 | 54.0/79.3 | 0.0690 ± 0.0001 | 18.29 ± 3.40% | 99.7 ± 0.0% | 12,786.5 ± 62.2 | 0.2088 ± 0.0308 | 709.84 ± 113.64 |
| Online-Adam | 0 | 0.0610 ± 0.0003 | 0.0508 ± 0.0004 | 0.0355 ± 0.0001 | 0.0226 ± 0.0001 | 54.0/87.1 | 0.0773 ± 0.0002 | 28.25 ± 0.71% | 0.0 ± 0.0% | 6,910.0 ± 29.8 | 0.2614 ± 0.0124 | 893.05 ± 42.62 |
| Online-EWC | 0 | 0.0605 ± 0.0003 | 0.0504 ± 0.0006 | 0.0353 ± 0.0001 | 0.0226 ± 0.0001 | 54.0/87.1 | 0.0770 ± 0.0002 | 28.10 ± 5.02% | 0.0 ± 0.0% | 6,863.2 ± 43.7 | 0.2665 ± 0.0200 | 907.81 ± 71.72 |
| Experience-Replay-500 | 500 | **0.0503 ± 0.0001** | **0.0397 ± 0.0003** | **0.0288 ± 0.0001** | **0.0207 ± 0.0002** | 53.3/86.4 | **0.0631 ± 0.0004** | **2.08 ± 0.95%** | 0.0 ± 0.0% | 2,956.0 ± 7.8 | 0.3276 ± 0.0208 | 1,115.99 ± 77.93 |
| **F3-Metabolic-Optim** | **0** | 0.0788 ± 0.0036 | 0.0555 ± 0.0034 | 0.0350 ± 0.0004 | 0.0279 ± 0.0006 | 53.7/75.8 | 0.0752 ± 0.0013 | 8.44 ± 1.91% | **81.1 ± 0.3%** | **199.0 ± 5.3** | 0.1871 ± 0.0055 | 641.12 ± 19.54 |

![Figure 1: Frugality, Accuracy, and Stability Trade-Offs](./paper/figures/fig1_pareto_frugality_stability.png)

---

### Table 2: Eight-Variant Mechanistic Ablation Study (`98,080` Blind ONS Plant Steps, 3 Seeds)

| Variant | Active MAE | Shock MAE | Pinball $q_{50}$ | Pinball $q_{90}$ | $\text{RRF}_+$ (%) | $\text{BWT}_{\text{signed}}$ (%) | $U_{\text{avoid}}$ (%) | $M_1$ ($L_1$) | $E_{\text{proxy}}$ (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **F3-Metabolic-Optim** | **0.0788 ± 0.0036** | **0.0555 ± 0.0034** | **0.0350 ± 0.0004** | **0.0279 ± 0.0006** | **8.44 ± 1.91%** | **3.77 ± 1.40%** | **81.1 ± 0.3%** | **199.0 ± 5.3** | **641.12 ± 19.54** |
| F3-No-Gating | 0.0583 ± 0.0034 | 0.0440 ± 0.0024 | 0.0297 ± 0.0003 | 0.0230 ± 0.0004 | 8.09 ± 1.62% | 4.82 ± 1.53% | 0.0 ± 0.0% | 423.9 ± 8.4 | 1,033.96 ± 28.33 |
| F3-No-ATP | 0.0788 ± 0.0036 | 0.0555 ± 0.0034 | 0.0350 ± 0.0004 | 0.0279 ± 0.0006 | 8.37 ± 1.91% | 3.71 ± 1.37% | 81.0 ± 0.3% | 199.8 ± 5.2 | 647.32 ± 14.10 |
| F3-Random-Gating | 0.0920 ± 0.0121 | 0.0630 ± 0.0081 | 0.0356 ± 0.0014 | 0.0328 ± 0.0010 | 4.59 ± 1.57% | -1.45 ± 2.30% | 81.0 ± 0.4% | 150.2 ± 4.3 | 641.85 ± 12.00 |
| F3-Periodic-Gating | 0.0928 ± 0.0125 | 0.0635 ± 0.0082 | 0.0356 ± 0.0015 | 0.0328 ± 0.0010 | 4.93 ± 1.57% | 0.04 ± 2.44% | 81.1 ± 0.3% | 158.0 ± 3.0 | 663.91 ± 8.26 |
| F3-No-Fisher-Precond | 0.0632 ± 0.0032 | 0.0458 ± 0.0017 | 0.0336 ± 0.0002 | 0.0262 ± 0.0003 | 8.19 ± 1.02% | 5.80 ± 1.01% | 84.4 ± 0.4% | 263.4 ± 6.4 | 604.48 ± 17.44 |
| F3-No-Anchors | 0.0766 ± 0.0031 | 0.0541 ± 0.0029 | 0.0348 ± 0.0004 | 0.0279 ± 0.0006 | 13.89 ± 2.01% | 10.47 ± 2.04% | 81.2 ± 0.4% | 193.8 ± 5.2 | 571.67 ± 4.25 |
| F3-Naive-Global-Threshold | 0.0958 ± 0.0042 | 0.0663 ± 0.0037 | 0.0447 ± 0.0007 | 0.0415 ± 0.0013 | 0.27 ± 0.47% | -5.31 ± 1.75% | 97.0 ± 0.1% | 52.2 ± 0.6 | 507.86 ± 6.52 |

![Figure 2: Eight-Variant Mechanistic Ablation Decomposition](./paper/figures/fig2_ablation_decomposition.png)

---

### Table 3: Illustrative Economic Evaluation of Flexible Compute Dispatch (REDATA Context, Law 15.504/2026)

*Illustrative scenario parameters (not statutory tariffs): 8 co-located 10 MW complexes (`8 × 10 MW = 80 MW` fleet aggregate, max `5.0 MWh/slot/complex`), Baseline `R$ 180/MWh` captured vs. `R$ 240/MWh` false-dispatch penalty, retrospective realized physical $\text{GNRa}_{t+1}$ accounting.*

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
| **F3-Metabolic-Optim** | **23,397 ± 1,098** | **110,620.79 ± 4,518.28** | **6,364.21 ± 1,168.98** | **R$ 18,384,332.92 ± 615,918.96** | **R$ 2,298,041.62 ± 76,989.87** | **57.32 ± 1.92%** |

![Figure 3: Illustrative REDATA Flexible Compute Dispatch Evaluation](./paper/figures/fig3_redata_economic_oracle.png)

---

### Table 4: Cross-Granularity Real ONS Generalization — Plant-Level (`98,080` Steps) vs. State-Level (`145,397` Steps, 13 States)

| Method | Plant MAE | State MAE | Plant $\text{RRF}_+$ (%) | State $\text{RRF}_+$ (%) | Plant $U_{\text{avoid}}$ (%) | State $U_{\text{avoid}}$ (%) | Plant Oracle Eff. (%) | State Oracle Eff. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive-Persistence | 0.0523 ± 0.0000 | 0.0395 ± 0.0000 | 0.00 ± 0.00% | 0.00 ± 0.00% | 100.0 ± 0.0% | 100.0 ± 0.0% | 57.47 ± 0.00% | 56.70 ± 0.00% |
| Seasonal-Persistence-24h | 0.1718 ± 0.0000 | 0.1381 ± 0.0000 | 0.00 ± 0.00% | 0.00 ± 0.00% | 100.0 ± 0.0% | 100.0 ± 0.0% | 35.07 ± 0.00% | 45.30 ± 0.00% |
| Online-Linear-Ridge | 0.0861 ± 0.0017 | 0.0932 ± 0.0031 | 18.69 ± 2.12% | 13.31 ± 2.73% | 0.0 ± 0.0% | 0.0 ± 0.0% | 20.92 ± 0.27% | 32.27 ± 0.28% |
| Static-Holdout | 0.0812 ± 0.0021 | 0.1014 ± 0.0251 | 0.00 ± 0.00% | 0.00 ± 0.00% | 80.0 ± 0.0% | 80.0 ± 0.0% | 36.71 ± 1.39% | 36.54 ± 2.52% |
| Periodic-Retrain | 0.0554 ± 0.0003 | 0.0421 ± 0.0006 | 18.29 ± 3.40% | 1.82 ± 0.81% | 99.7 ± 0.0% | 99.7 ± 0.0% | 45.41 ± 0.38% | 47.68 ± 0.19% |
| Online-Adam | 0.0610 ± 0.0003 | 0.0547 ± 0.0016 | 28.25 ± 0.71% | 26.22 ± 0.80% | 0.0 ± 0.0% | 0.0 ± 0.0% | 45.90 ± 0.50% | 47.02 ± 0.31% |
| Online-EWC | 0.0605 ± 0.0003 | 0.0481 ± 0.0002 | 28.10 ± 5.02% | 15.97 ± 1.12% | 0.0 ± 0.0% | 0.0 ± 0.0% | 46.08 ± 0.50% | 18.72 ± 0.54% |
| Experience-Replay-500 | **0.0503 ± 0.0001** | **0.0347 ± 0.0004** | **2.08 ± 0.95%** | 12.85 ± 2.63% | 0.0 ± 0.0% | 0.0 ± 0.0% | 53.40 ± 0.15% | 53.65 ± 1.31% |
| **F3-Metabolic-Optim** | 0.0788 ± 0.0036 | 0.0551 ± 0.0081 | 8.44 ± 1.91% | 9.94 ± 3.35% | **81.1 ± 0.3%** | **81.9 ± 0.3%** | **57.32 ± 1.92%** | **55.94 ± 0.87%** |

---

### Table 5: Supplementary Synthetic Urban Mobility Stress Test (`32,256` Blind Steps, SPTrans/CET-SP Parameterized Corridors)

*Provenance: `cet_sptrans_calibrated_corridor_twin` (deterministic synthetic stress test parameterized by published SPTrans/CET-SP operational distributions — NOT live empirical API telemetry). Architectural reuse trained from scratch (`171.69 MB` peak RSS, 60 days = `46,080` steps, 90-min purged embargo).*

| Method | Replay | Active MAE | Shock MAE | Pinball $q_{50}$ | Pinball $q_{90}$ | $H_{1..6}$ MAE | $\text{RRF}_+$ (%) | $U_{\text{avoid}}$ (%) | $M_1$ ($L_1$) | ms/step | $E_{\text{proxy}}$ (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive-Persistence | 0 | 0.0462 ± 0.0000 | **0.0702 ± 0.0000** | 0.0386 ± 0.0000 | 0.0386 ± 0.0000 | 0.0861 ± 0.0000 | 0.00 ± 0.00% | 100.0 ± 0.0% | 0.0 ± 0.0 | 0.0895 ± 0.0031 | 100.81 ± 3.88 |
| Seasonal-Persistence-24h | 0 | 0.2924 ± 0.0000 | 0.2235 ± 0.0000 | 0.0903 ± 0.0000 | 0.0907 ± 0.0000 | 0.1812 ± 0.0000 | 0.00 ± 0.00% | 100.0 ± 0.0% | 0.0 ± 0.0 | 0.0894 ± 0.0036 | 100.81 ± 5.17 |
| Online-Linear-Ridge | 0 | 0.1723 ± 0.0178 | 0.1965 ± 0.0149 | 0.0745 ± 0.0006 | 0.0393 ± 0.0001 | 0.1562 ± 0.0013 | 23.48 ± 3.14% | 0.0 ± 0.0% | 1,775.6 ± 5.6 | 0.2014 ± 0.0071 | 227.32 ± 7.12 |
| Static-Holdout | 0 | 0.1573 ± 0.0055 | 0.1357 ± 0.0037 | 0.0462 ± 0.0017 | 0.0304 ± 0.0010 | 0.0959 ± 0.0040 | 0.00 ± 0.00% | 80.0 ± 0.0% | 505.6 ± 5.7 | 0.1798 ± 0.0064 | 202.89 ± 6.63 |
| Periodic-Retrain | 336 | 0.0584 ± 0.0022 | 0.0707 ± 0.0008 | 0.0349 ± 0.0003 | 0.0242 ± 0.0001 | 0.0763 ± 0.0005 | 16.34 ± 1.44% | 99.7 ± 0.0% | 1,418.7 ± 6.5 | 0.2646 ± 0.0052 | 297.32 ± 4.93 |
| Online-Adam | 0 | 0.0759 ± 0.0105 | 0.0963 ± 0.0063 | 0.0372 ± 0.0008 | 0.0243 ± 0.0001 | 0.0797 ± 0.0012 | 35.76 ± 4.50% | 0.0 ± 0.0% | 1,177.8 ± 11.1 | 0.3273 ± 0.0030 | 366.95 ± 4.67 |
| Online-EWC | 0 | 0.0633 ± 0.0041 | 0.0887 ± 0.0026 | 0.0394 ± 0.0003 | 0.0260 ± 0.0001 | 0.0860 ± 0.0005 | 52.71 ± 2.45% | 0.0 ± 0.0% | 2,081.1 ± 17.7 | 0.3187 ± 0.0071 | 358.57 ± 8.86 |
| Experience-Replay-500 | 500 | **0.0452 ± 0.0009** | 0.0705 ± 0.0005 | **0.0343 ± 0.0004** | **0.0224 ± 0.0003** | **0.0754 ± 0.0010** | 11.32 ± 2.38% | 0.0 ± 0.0% | 1,917.2 ± 8.2 | 0.4023 ± 0.0057 | 451.90 ± 7.47 |
| **F3-Metabolic-Optim** | **0** | 0.0844 ± 0.0174 | 0.0742 ± 0.0022 | 0.0410 ± 0.0015 | 0.0299 ± 0.0017 | 0.0879 ± 0.0016 | **5.10 ± 0.91%** | **86.4 ± 0.5%** | 199.2 ± 2.1 | 0.2071 ± 0.0163 | 234.06 ± 19.57 |
| F3-No-Anchors | 0 | 0.0839 ± 0.0167 | 0.0741 ± 0.0020 | 0.0410 ± 0.0015 | 0.0298 ± 0.0017 | 0.0879 ± 0.0015 | 5.27 ± 1.13% | 86.4 ± 0.5% | **198.6 ± 1.8** | 0.1919 ± 0.0047 | 215.10 ± 5.85 |

![Figure 4: Multi-Horizon Lead-Time Decay & Cross-Granularity / Synthetic Stress Test](./paper/figures/fig4_multi_horizon_and_cross_domain.png)

---

## Hardware and Reproducibility

### Installation (CPU-Only, `211 MB` Peak RSS)

```bash
git clone https://github.com/henrique-polybee/polybee-f3-edge.git
cd polybee-f3-edge
git checkout scientific-revision-v1.1
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### End-to-End Reproduction Commands

```bash
# 0. Fast Offline Smoke Test (Zero network required)
python f3_edge_ons_pipeline.py --mode smoke-test
python f3_edge_metabolic_runner.py --mode smoke-benchmark

# 1. Download 24 Official Monthly ONS Constrained-off Parquet Files (2025-11 to 2026-10)
python f3_edge_ons_pipeline.py --mode download --dataset both \
  --start-ym 2025-11 --end-ym 2026-10

# 2. Out-of-Core DuckDB Reconciliation -> Global-Sorted Feature Stores (Calibration-Only Top-8)
python f3_edge_ons_pipeline.py --mode process --dataset both \
  --granularity plant --top-n 8 --calibration-fraction 0.30 \
  --start-ym 2025-11 --end-ym 2026-10 \
  --manifest-path ./data/processed/real_ons_data_manifest_h3.json
python f3_edge_ons_pipeline.py --mode process --dataset both \
  --granularity state --calibration-fraction 0.30 \
  --start-ym 2025-11 --end-ym 2026-10 \
  --manifest-path ./data/processed/real_ons_data_manifest_state_h3.json

# 3. Full 3-Seed ONS Benchmark + Fair Baseline Calibration + 8 Ablations + REDATA (Tables 1-4)
python f3_edge_metabolic_runner.py --mode full-benchmark \
  --feature-store ./data/processed/ons_features_plant.parquet \
  --secondary-feature-store ./data/processed/ons_features_state.parquet \
  --seeds 42,137,2027 --calibration-fraction 0.30 \
  --output-json ./data/processed/h3_real_ons_benchmark_results.json \
  --output-tables ./data/processed/h3_real_ons_paper_tables.md

# 4. Supplementary Synthetic SPTrans/CET-SP Mobility Stress Test (Table 5)
python f3_edge_sptrans_mobility.py --days 60 --seeds 42,137,2027 \
  --calibration-fraction 0.30 \
  --output-json ./data/processed/h3_mobility_benchmark_results.json \
  --append-tables ./data/processed/h3_real_ons_paper_tables.md

# 5. Regenerate All 4 Publication Figures (.pdf + 300 DPI .png)
python generate_h3_paper_assets.py --output-dir ./paper/figures
```

### Verification and Tests

```bash
python -m pytest -v
```

Verifies **37/37** automated tests covering ONS v1.5 `NULL` vs. `0.0 MW` semantics, calibration-only Top-N cohort selection (zero blind-eval leakage), strict global timestamp monotonicity, bit-exact same-timestamp entity permutation invariance, zero cross-entity future leakage, 6-step physical maturation delay, 6-step purged temporal embargo, capacity-conserving realized-$\text{GNRa}_{t+1}$ REDATA accounting + tariff sensitivity, finite-difference analytic gradients, and strict LaTeX arXiv audit compliance.

---

## Citation

```bibtex
@article{oliveira2026f3edge,
  title   = {F3-Edge: Zero-Replay Bioenergetic Continual Forecasting for Non-Stationary Renewable Curtailment with a Synthetic Urban Mobility Stress Test},
  author  = {Oliveira, Henrique},
  journal = {Polybee AI Research Preprint (cs.LG, cs.AI, eess.SY)},
  year    = {2026},
  month   = nov,
  url     = {https://github.com/henrique-polybee/polybee-f3-edge},
  note    = {Hypothesis H3 (v1.1.0-rc1). Predecessor: F3-AGI v4.0 (arXiv:2611.13325, DOI: 10.5281/zenodo.23816665)}
}
```

---

<div align="center">
  <sub>MIT License · Copyright © 2026 Henrique Oliveira — <a href="https://polybee.ai">Polybee AI Research Laboratory</a></sub>
</div>
