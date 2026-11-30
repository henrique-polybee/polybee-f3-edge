<div align="center">

# F3-Edge (Hypothesis H3) — `v1.1.0`

### Zero-Replay Bioenergetic Continual Forecasting for Non-Stationary Renewable Curtailment with a Synthetic Urban Mobility Stress Test

**Polybee AI Research Laboratory** · [https://polybee.ai](https://polybee.ai) · São Paulo, Brazil

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU-First](https://img.shields.io/badge/CPU--First-NumPy%20float32%20%7C%20211%20MB%20RSS-0072B2.svg)](#hardware-and-reproducibility)
[![Model Footprint](https://img.shields.io/badge/Model-3%2C632%20params%20(14.53%20KB%20%7C%20276.4%20KB%20state)-009E73.svg)](#architecture-overview)
[![Tests](https://img.shields.io/badge/Tests-41%2F41%20Passing-2EA44F.svg)](#verification-and-tests)
[![Predecessor: F3-AGI v4.0](https://img.shields.io/badge/F3--AGI%20v4.0-arXiv%3A2611.13325-B31B1B.svg)](https://arxiv.org/abs/2611.13325)
[![F3-Edge software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24668743.svg)](https://doi.org/10.5281/zenodo.24668743)
[![Predecessor DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23816665-1682D4.svg)](https://doi.org/10.5281/zenodo.23816665)

*Part of the Polybee F3 Bioenergetic Continual Learning Research Series: [F3-AGI v4.0](https://github.com/henrique-polybee/f3-agi-v4) · [F3-Swarm](https://github.com/henrique-polybee/polybee-f3-swarm) · **[F3-Edge (`v1.1.0`)](https://github.com/henrique-polybee/polybee-f3-edge/releases/tag/v1.1.0)***

</div>

---

## Final Scientific Acceptance Gate (`v1.1.0-rc2`)

Following two rounds of internal AI-assisted pre-submission scientific auditing on branch `scientific-revision-v1.1`, **`v1.1.0-rc2`** resolves every critical (`CR-01`–`CR-05`), major (`MA-01`–`MA-09`), and final acceptance-gate (`RC-01`–`RC-06`) verification item:
- **`RC-01` Temporal cutoffs:** The ONS plant-level cohort selection query includes the 08:00 UTC slot on 18 February 2026. Model calibration uses timestamps before 08:00 UTC (last slot 07:30 UTC), the embargo covers 08:00–10:30 UTC, and blind evaluation starts at 11:00 UTC. A follow-up audit using SHA-256-verified ONS inputs found identical Top-8 membership and Top-12 ordering at the 07:30 and 08:00 cutoffs.
- **`RC-02` Physical Horizon Spacing Audit:** DuckDB `LEAD(din_instante, h)` gap protection and auditing confirm `0` misaligned physical horizon rows across all `140,104` plant rows and `207,701` state rows (`0` across `46,032` inner mobility rows).
- **`RC-03` Statistical Rigor & Seed-137 Disclosure:** Reports descriptive per-seed 95% daily-block bootstrap ranges ($B_{\text{days}} = 256$ calendar-day blocks of 1 day each, $1{,}000$ resamples), avoids claiming formal equivalence from overlapping intervals, and transparently discloses that ONS State-Level Gate 2 passes on the 3-seed mean ($\text{RRF}_+ = 9.94 \pm 3.35\% \le 10\%$) while individual Seed 137 recorded $13.81\%$ (Seed 42: $7.92\%$, Seed 2027: $8.10\%$).
- **`RC-04` Complete 5-Tier Live `.nbytes` Memory Accounting:** Separates trainable model parameters (**14,528 B / 14.53 KB / 14.19 KiB**) from complete persistent numeric learner state (**276,406 B / 276.41 KB / 269.93 KiB** for $E=8$; **285,196 B / 285.20 KB / 278.51 KiB** for $E=13$ states), temporary cohort working buffers (`~128 KiB`), Python overhead, and measured process Peak RSS (`211.06 MB` ONS / `178.50 MB` Mobility).
- **`RC-05` True 24-Hour Mobility Lag (`lag=96`), Strict Unreferenced-Regime `N/A`, & Retrospective Gating Framing:** Fixes `Seasonal-Persistence-24h` on 15-min mobility streams to use true 96-slot (24-hour) diurnal lag (`0.1363` Active MAE vs. prior `0.2924` at 12h), enforces strict `None` (`"N/A"`) exclusion for unreferenced regimes in `ContinualEvaluationEngine.finalize_bwt()`, and frames `F3-Random-Gating` / `F3-Periodic-Gating` explicitly as **retrospective matched-rate mechanistic controls**.
- **`RC-06` Editorial, Table Readability, Reproducibility & AI Assistance Disclosure:** Polishes manuscript tables, Algorithm 1 float numbering (Figures 1–4), synthetic corridor parameterization, end-to-end CLI reproduction, and arXiv-compliant AI tooling disclosure.

See [`FINAL_SCIENTIFIC_ACCEPTANCE_REPORT.md`](FINAL_SCIENTIFIC_ACCEPTANCE_REPORT.md) and [`SCIENTIFIC_REVISION_REPORT.md`](SCIENTIFIC_REVISION_REPORT.md) for the complete audit trail.

---

## Executive Summary (English)

**Hypothesis H3 (F3-Edge)** evaluates `F3-Metabolic-Optim` — adapted from **F3-AGI v4.0: Bioenergetically-Gated Active Inference, Metaplastic Preconditioning, and Residual Program Synthesis for Sample-Efficient Abstract Reasoning** ([`arXiv:2611.13325`](https://arxiv.org/abs/2611.13325), [`DOI: 10.5281/zenodo.23816665`](https://doi.org/10.5281/zenodo.23816665)) — on **task-free, delayed-feedback, multi-horizon continuous time-series regression** under strict edge compute and memory ceilings (**zero replay buffer**, **3,632 `float32` parameters / 14.53 KB (14.19 KiB)**, **276.41 KB (269.93 KiB) complete persistent numeric learner state** for $E=8$, **211.06 MB process peak RSS**, pure CPU NumPy, zero GPU, zero Pandas).

We evaluate 9 controllers under a leak-free **30% Calibration / 6-Step Purged Embargo / 70% Blind Evaluation chronological split** with **synchronous global-timestamp cohorts** across **3 deterministic seeds (`42, 137, 2027`)**:

1. **Real Brazilian Power Grid Curtailment (ONS Constrained-off v1.5):** **4,032,432 real empirical records** (`2025-11` through `2026-10`, Wind + Solar, 30-minute cadence) audited at both **Plant-Level** (Top-8 calibration-selected complexes up to `2026-02-18 08:00:00 UTC`, **98,080 blind evaluation steps**) and **State-Level** (13 subsystem-state aggregates, **145,397 blind evaluation steps**), with exact `NULL` vs. `0.0 MW` shutdown semantics, verified 0-gap physical horizon spacing, and 6-step delayed physical maturation (`+30` to `+180 min`).
2. **Supplementary Synthetic Urban Mobility Stress Test (SPTrans/CET-SP Parameterized Corridors — NOT live empirical telemetry):** **46,080 causal steps** (**32,264 blind evaluation steps**, provenance `cet_sptrans_calibrated_corridor_twin`) across 8 synthetic corridors parameterized by published São Paulo bus-corridor operational distributions (`15-min` cadence, true 96-slot 24-hour diurnal lag, `+15` to `+90 min`), evaluating **architectural reuse trained from scratch** (`178.50 MB` peak RSS).

### Scientific Findings and Research Contributions

The study met the predefined frugality and three-seed mean stability criteria without historical experience replay. Predictive parity was not achieved on the ONS plant-level benchmark. The results characterize the stability–plasticity trade-off and provide a reproducible basis for improving forecast accuracy within the same resource and stability constraints. The [technical report](FINAL_SCIENTIFIC_ACCEPTANCE_REPORT.md) documents the original H3 evaluation.
- **Computational frugality.** The architecture avoids **81.1%** (Plant) / **81.9%** (State) / **86.0%** (Synthetic Mobility) of gradient updates, reduces cumulative $L_1$ plasticity cost $M_1$ by **97.12%** (Plant) and **97.38%** (State) vs. calibrated `Online-Adam`, and runs at **1.74× lower TDP-scaled CPU-time energy proxy** ($E_{\text{proxy}} = t_{\text{CPU}} \times 35\,\text{W}$) than `Experience-Replay-500` (`641.12 J` vs. `1,115.99 J`).
- **Stability without historical replay.** The method holds calibration-probe Regime-Revisit Forgetting ($\text{RRF}_+$) to **8.44 ± 1.91%** (Plant), **9.94 ± 3.35%** (State 3-seed mean; note Seed 137 recorded **13.81%** vs. Seed 42 **7.92%** and Seed 2027 **8.10%**), and **6.01 ± 1.25%** (Synthetic Mobility) with 0 replay slots — vs. **28.25%** (`Online-Adam`) and **28.10%** (`Online-EWC`) on Plant-Level ONS.
- **Predictive performance.** Under leak-free execution and fair baseline calibration, enforcing $\text{RRF}_+ \le 10\%$ on the calibration split selects conservative plasticity (`eta=0.003, tau_gate=1.15, lambda_anchor=0.25`), yielding Active MAE `0.0788 ± 0.0036` vs. `0.0503` for fairly tuned `Experience-Replay-500` and `0.0523` for the zero-training-update `Naive-Persistence` baseline.
- **Illustrative REDATA Flexible Compute Dispatch (Law 15.504/2026 Context, 8×10 MW = 80 MW Fleet):** Despite higher raw MAE, `F3-Metabolic-Optim` achieves the **highest net economic value among the primary learned baseline controllers in Table 1** — **R\$ 18.38M ± 0.62M fleet** (**R\$ 2.30M ± 0.08M per 10 MW complex**, **57.32 ± 1.92%** of Perfect-Foresight Oracle), outperforming `Experience-Replay-500` (`53.40%`), `Online-EWC` (`46.08%`), and `Online-Adam` (`45.90%`) across Conservative (`150/300`), Baseline (`180/240`), and Favorable (`200/200` BRL/MWh) illustrative tariff scenarios. Zero-training-update `Naive-Persistence` achieves comparable cumulative net value (**R\$ 18.43M**, `57.47%`) with overlapping descriptive per-seed daily-block bootstrap ranges ($B_{\text{days}} = 256$ calendar-day blocks of 1 day each, $1{,}000$ resamples), and within the Table 2 mechanistic ablations `F3-No-Fisher-Precond` (`R$ 19.11M`, `59.58%`), `F3-No-Anchors` (`R$ 18.44M`, `57.50%`), and `F3-No-ATP` (`R$ 18.41M`, `57.40%`) reach slightly higher retrospective dispatch value.
- **Key Mechanistic Ablation Insights:** Dual-EMA homeostatic surprisal beats retrospective matched-rate random and periodic gating controls ($p_{\text{upd}} \approx 18.9\%$) by **14.3%–15.1% Active MAE** (`0.0788` vs. `0.0920`–`0.0928`); sparse top-quantile anchors cut forgetting by **39.2%** (`8.44%` vs. `13.89%` for `F3-No-Anchors`); and `F3-No-ATP` demonstrates transparently that Virtual ATP rarely binds under steady-state 81% update skipping.

---

## Resumo Executivo (Português — PT-BR)

A **Hipótese H3 (F3-Edge, `v1.1.0-rc2`)** avalia o otimizador bioenergético `F3-Metabolic-Optim` — adaptado do **F3-AGI v4.0** ([`arXiv:2611.13325`](https://arxiv.org/abs/2611.13325)) — em **regressão contínua multi-horizonte *task-free* com realimentação causal atrasada** sob estrita ordenação cronológica global (coortes síncronas por *timestamp*), corte temporal unificado de seleção de usinas (`2026-02-18 08:00:00 UTC`), verificação de espaçamento físico dos horizontes `t+1..t+6` (`0` linhas desalinhadas), embargo temporal purgado de 6 passos e calibração justa de hiperparâmetros para todos os *baselines* (**zero *replay buffer***, **3.632 parâmetros `float32` / 14,53 KB**, **276,41 KB / 269,93 KiB de estado numérico persistente completo**, pico de RAM **211,06 MB**, 100% CPU NumPy).

Avaliado em **3 sementes determinísticas (`42, 137, 2027`)** sobre **4.032.432 registros reais do ONS (Constrained-off Eólico + Solar, `2025-11` a `2026-10`, Dicionário v1.5)** e um **teste de estresse sintético suplementar de mobilidade urbana parametrizado por corredores SPTrans/CET-SP** (reuso arquitetural treinado do zero com lag diurno real de 96 passos / 24h, não telemetria empírica ao vivo):

- **Resultados e contribuições.** O estudo atingiu os critérios predefinidos de frugalidade (**81,1%–81,9%** de atualizações evitadas e redução de **97,1%–97,4%** em $M_1$ frente ao `Online-Adam`) e de estabilidade sem replay histórico na média das três sementes ($\text{RRF}_+ = 8,44\%$ em usinas e $9,94\%$ em estados, com $13,81\%$ para a semente 137 no nível estadual). O critério de paridade preditiva não foi atingido. O Active MAE em usinas foi `0,0788`, ante `0,0503` do `Experience-Replay-500` calibrado e `0,0523` da `Naive-Persistence`. As ablações indicam contribuições do controle de atualizações por surpresa e das âncoras sinápticas esparsas, com impacto limitado do ATP virtual nas configurações avaliadas. Os resultados mostram o compromisso entre estabilidade e plasticidade e oferecem uma base reprodutível para melhorar a precisão sob as mesmas restrições de recursos.
- **Avaliação Econômica Ilustrativa REDATA (Contexto Lei 15.504/2026, frota 8×10 MW = 80 MW, contabilidade $\text{GNRa}_{t+1}$ realizada):** `F3-Metabolic-Optim` obtém o **maior valor líquido entre os modelos primários treinados da Tabela 1** — **R\$ 18,38M na frota** (**R\$ 2,30M por complexo de 10 MW**, **57,32%** do Oráculo), superando `Experience-Replay-500` (`53,40%`), `Online-EWC` (`46,08%`) e `Online-Adam` (`45,90%`), em patamar comparável à `Naive-Persistence` (`57,47%`).

---

## Architecture Overview

`F3-Metabolic-Optim` wraps a cache-resident `CompactResidualForecaster` (`D=64 -> 32 (SiLU) -> 16` plus linear skip path `W_skip`, exactly **3,632 `float32` parameters = 14,528 B (14.53 KB / 14.19 KiB)**; **276,406 B (276.41 KB / 269.93 KiB)** complete persistent numeric learner state for $E=8$ entities and **285,196 B (285.20 KB / 278.51 KiB)** for $E=13$ states, measured live via `.nbytes`):

1. **Synchronous Global-Timestamp Cohorts & 6-Step Physical Maturation (`EntityDelayBuffer`):** All entities at timestamp $t_{\text{global}}$ are predicted using frozen $(\theta_t, \text{scaler}_{t-1})$ before any gradient or Welford update executes; horizon targets $y_{t+1..t+6}$ are popped only when elapsed wall-clock time satisfies $\Delta t \ge H \cdot \Delta_{\text{slot}}$.
2. **Low-Overhead Forward-Only Dual-EMA Homeostatic Surprisal Gating + Virtual ATP:** Reuses the Step-A prequential forward pass in $\mathcal{O}(1)$ against basal/active context EMAs. Skipped entity steps execute **zero extra forward passes and zero backpropagation**; severe regime shocks ($S_{t,e} > 1.80$) override ATP.
3. **Scale-Invariant Mean-Normalized Fisher-EMA Preconditioning:** Normalizes diagonal empirical Fisher $\tilde{F}_t$ and the inverse-curvature preconditioner $P_t$ to approximately unit mean directional gain (up to numerical stabilization $\epsilon = 10^{-8}$).
4. **Sparse Top-Quantile Multi-Regime Synaptic Anchoring:** Consolidates per-regime anchors during calm steps ($S_{t,e} \le 1.25$) and applies pullback strictly to the top 20% ($q_{\text{top}} = 0.80$) of parameters by aggregate Fisher importance before Fisher preconditioning and element-wise clipping (`[-0.08, 0.08]`).

---

## Headline Empirical Results (`v1.1.0-rc2`)

All tables below come verbatim from [`data/processed/h3_real_ons_benchmark_results.json`](data/processed/h3_real_ons_benchmark_results.json), [`data/processed/h3_mobility_benchmark_results.json`](data/processed/h3_mobility_benchmark_results.json), and [`data/processed/h3_real_ons_paper_tables.md`](data/processed/h3_real_ons_paper_tables.md) (`mean ± std`, `ddof=1`, seeds `[42, 137, 2027]`). Interval uncertainty is audited via daily-block bootstrap ($B_{\text{days}} = 256$ calendar-day blocks of 1 day each, $1{,}000$ resamples; reported as descriptive per-seed 95% interval ranges).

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

*Note: `F3-Random-Gating` and `F3-Periodic-Gating` are retrospective matched-rate mechanistic controls parameterized by F3's observed evaluation update probability ($p_{\text{upd}} \approx 18.9\%$, matching update budget approximately via Bernoulli sampling or deterministic stride rounding rather than blind prospective controllers).*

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

| Controller | Dispatched Slots | Fleet Captured (MWh) | Fleet Penalty (MWh) | Fleet Net Value (R\$ M) | Per-Complex 10 MW Net (R\$ M) | Oracle Eff. (%) |
|---|---:|---:|---:|---:|---:|---:|
| *Perfect-Foresight-Oracle* | 36,112 | 179,535.49 | 1,024.51 | 32.07 | 4.01 | 100.00% |
| Naive-Persistence | 23,215 ± 0 | 110,210.79 ± 0.00 | 5,864.21 ± 0.00 | 18.43 ± 0.00 | 2.30 ± 0.00 | 57.47 ± 0.00% |
| Seasonal-Persistence-24h | 23,202 ± 0 | 93,070.03 ± 0.00 | 22,939.97 ± 0.00 | 11.25 ± 0.00 | 1.41 ± 0.00 | 35.07 ± 0.00% |
| Online-Linear-Ridge | 33,018 ± 83 | 110,310.71 ± 65.97 | 54,780.95 ± 379.94 | 6.71 ± 0.09 | 0.84 ± 0.01 | 20.92 ± 0.27% |
| Static-Holdout | 15,393 ± 583 | 72,012.53 ± 2,651.30 | 4,954.14 ± 579.05 | 11.77 ± 0.45 | 1.47 ± 0.06 | 36.71 ± 1.39% |
| Periodic-Retrain | 24,749 ± 85 | 105,388.07 ± 135.29 | 18,355.26 ± 461.22 | 14.56 ± 0.12 | 1.82 ± 0.02 | 45.41 ± 0.38% |
| Online-Adam | 24,902 ± 222 | 106,201.48 ± 320.52 | 18,308.52 ± 836.76 | 14.72 ± 0.16 | 1.84 ± 0.02 | 45.90 ± 0.50% |
| Online-EWC | 24,872 ± 224 | 106,250.90 ± 549.11 | 18,110.76 ± 751.91 | 14.78 ± 0.16 | 1.85 ± 0.02 | 46.08 ± 0.50% |
| Experience-Replay-500 | 22,195 ± 166 | 104,187.73 ± 543.08 | 6,788.94 ± 314.87 | 17.12 ± 0.05 | 2.14 ± 0.01 | 53.40 ± 0.15% |
| **F3-Metabolic-Optim** | **23,397 ± 1,098** | **110,620.79 ± 4,518.28** | **6,364.21 ± 1,168.98** | **18.38 ± 0.62** | **2.30 ± 0.08** | **57.32 ± 1.92%** |

![Figure 3: Illustrative REDATA Flexible Compute Dispatch Evaluation](./paper/figures/fig3_redata_economic_oracle.png)

---

### Table 4: Cross-Granularity Real ONS Generalization — Plant-Level (`98,080` Steps) vs. State-Level (`145,397` Steps, 13 States)

*State-Level Gate 2 Disclosure: `F3-Metabolic-Optim` passes Gate 2 on the predefined 3-seed mean ($\text{RRF}_+ = 9.94 \pm 3.35\% \le 10\%$), but individual Seed 137 recorded $13.81\%$ (Seed 42: $7.92\%$, Seed 2027: $8.10\%$).*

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

### Table 5: Supplementary Synthetic Urban Mobility Stress Test (`32,264` Blind Steps, SPTrans/CET-SP Parameterized Corridors)

*Provenance: `cet_sptrans_calibrated_corridor_twin` (deterministic synthetic stress test parameterized by published SPTrans/CET-SP operational distributions — NOT live empirical API telemetry). Architectural reuse trained from scratch (`178.50 MB` peak RSS, 60 days = `46,080` steps, 90-min purged embargo, true 96-slot / 24-hour diurnal lag).*

| Method | Replay | Active MAE | Shock MAE | Pinball $q_{50}$ | Pinball $q_{90}$ | $H_{1..6}$ MAE | $\text{RRF}_+$ (%) | $U_{\text{avoid}}$ (%) | $M_1$ ($L_1$) | ms/step | $E_{\text{proxy}}$ (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive-Persistence | 0 | 0.0462 ± 0.0000 | 0.0702 ± 0.0000 | 0.0386 ± 0.0000 | 0.0386 ± 0.0000 | 0.0861 ± 0.0000 | 0.00 ± 0.00% | 100.0 ± 0.0% | 0.0 ± 0.0 | 0.0356 ± 0.0002 | 40.10 ± 0.32 |
| Seasonal-Persistence-24h | 0 | 0.1363 ± 0.0000 | 0.0970 ± 0.0000 | 0.0530 ± 0.0000 | 0.0536 ± 0.0000 | 0.1113 ± 0.0000 | 0.00 ± 0.00% | 100.0 ± 0.0% | 0.0 ± 0.0 | 0.0357 ± 0.0002 | 40.29 ± 0.32 |
| Online-Linear-Ridge | 0 | 0.1689 ± 0.0015 | 0.1864 ± 0.0019 | 0.0707 ± 0.0006 | 0.0379 ± 0.0003 | 0.1484 ± 0.0014 | 24.06 ± 5.13% | 0.0 ± 0.0% | 1,743.1 ± 6.1 | 0.0810 ± 0.0007 | 90.60 ± 1.14 |
| Static-Holdout | 0 | 0.1558 ± 0.0184 | 0.1205 ± 0.0126 | 0.0462 ± 0.0016 | 0.0329 ± 0.0014 | 0.0937 ± 0.0024 | 0.00 ± 0.00% | 80.0 ± 0.0% | 495.9 ± 5.8 | 0.0711 ± 0.0008 | 80.39 ± 1.09 |
| Periodic-Retrain | 336 | 0.0612 ± 0.0020 | **0.0687 ± 0.0002** | 0.0367 ± 0.0004 | 0.0257 ± 0.0005 | 0.0801 ± 0.0008 | 16.13 ± 2.09% | 99.7 ± 0.0% | 1,462.3 ± 12.6 | 0.1095 ± 0.0045 | 123.41 ± 4.96 |
| Online-Adam | 0 | 0.0756 ± 0.0048 | 0.0949 ± 0.0034 | 0.0375 ± 0.0005 | 0.0247 ± 0.0001 | 0.0806 ± 0.0010 | 21.86 ± 5.04% | 0.0 ± 0.0% | 1,172.7 ± 6.4 | 0.1285 ± 0.0002 | 144.38 ± 0.95 |
| Online-EWC | 0 | 0.0630 ± 0.0032 | 0.0877 ± 0.0014 | 0.0403 ± 0.0002 | 0.0263 ± 0.0002 | 0.0880 ± 0.0005 | 40.79 ± 5.39% | 0.0 ± 0.0% | 2,084.7 ± 6.3 | 0.1364 ± 0.0090 | 152.94 ± 9.66 |
| Experience-Replay-500 | 500 | **0.0443 ± 0.0006** | 0.0695 ± 0.0012 | **0.0349 ± 0.0002** | **0.0224 ± 0.0002** | **0.0768 ± 0.0005** | 11.29 ± 7.88% | 0.0 ± 0.0% | 1,917.3 ± 5.4 | 0.1648 ± 0.0050 | 187.94 ± 9.66 |
| **F3-Metabolic-Optim** | **0** | 0.0825 ± 0.0152 | 0.0739 ± 0.0033 | 0.0403 ± 0.0012 | 0.0295 ± 0.0014 | 0.0866 ± 0.0019 | **6.01 ± 1.25%** | **86.0 ± 0.1%** | 203.5 ± 3.1 | 0.0824 ± 0.0003 | 92.60 ± 0.32 |
| F3-No-Anchors | 0 | 0.0818 ± 0.0135 | 0.0735 ± 0.0031 | 0.0402 ± 0.0012 | 0.0293 ± 0.0014 | 0.0865 ± 0.0019 | 6.05 ± 1.37% | 86.0 ± 0.1% | **201.3 ± 3.7** | 0.0755 ± 0.0026 | 84.58 ± 3.01 |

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
python -m pip install numpy duckdb pyarrow psutil matplotlib pytest
```

### End-to-End Reproduction Commands

```bash
# 0. Fast Offline Smoke Test (Zero network required)
python f3_edge_ons_pipeline.py --mode smoke-test
python f3_edge_metabolic_runner.py --mode smoke-benchmark

# 1. Download 24 Official Monthly ONS Constrained-off Parquet Files (2025-11 to 2026-10)
python f3_edge_ons_pipeline.py --mode download --dataset both \
  --start-ym 2025-11 --end-ym 2026-10

# 2. Out-of-Core DuckDB Reconciliation -> Global-Sorted Feature Stores (Unified 08:00 UTC Cutoff)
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

# 4. Supplementary Synthetic SPTrans/CET-SP Mobility Stress Test (lag=96, Table 5)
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

Verifies **41/41** automated tests covering ONS v1.5 `NULL` vs. `0.0 MW` semantics, unified calibration-only Top-N cohort selection (`RC-01`), physical horizon timestamp gap rejection (`RC-02`), live `.nbytes` 5-tier memory accounting (`RC-04`), unreferenced-regime `None` (`N/A`) BWT exclusion (`RC-05`), strict global timestamp monotonicity, bit-exact same-timestamp entity permutation invariance, zero cross-entity future leakage, 6-step physical maturation delay, 6-step purged temporal embargo, capacity-conserving realized-$\text{GNRa}_{t+1}$ REDATA accounting + tariff sensitivity, finite-difference analytic gradients, and strict LaTeX arXiv audit compliance.

---

## Declaration of AI-Assisted Research and Engineering Tooling

In accordance with arXiv moderation and scientific transparency policies, the author explicitly discloses that AI coding, orchestration, and scientific auditing assistants (Google Gemini, Antigravity App v2, and OpenAI ChatGPT deep-review auditing) were used under the author's direct supervision for pipeline implementation, automated causal regression testing, methodological auditing, and manuscript preparation. Henrique Oliveira takes responsibility for the content of this work.

---

## Citation

Cite [the versioned F3-Edge software on Zenodo](https://doi.org/10.5281/zenodo.24668743). The [concept DOI](https://doi.org/10.5281/zenodo.24668742) covers all versions. The F3-AGI [preprint](https://doi.org/10.48550/arXiv.2611.13325) and [software](https://doi.org/10.5281/zenodo.23816665) are predecessor works.

This citation update was made on main after the [v1.1.0 release](https://github.com/henrique-polybee/polybee-f3-edge/releases/tag/v1.1.0). The frozen archive includes files labeled `1.1.0-rc2` from the internal audit.

```bibtex
@software{oliveira2026f3edge,
  title     = {F3-Edge: Zero-Replay Bioenergetic Continual Forecasting for Non-Stationary Renewable Curtailment with a Synthetic Urban Mobility Stress Test},
  author    = {Oliveira, Henrique},
  publisher = {Zenodo},
  year      = {2026},
  version   = {1.1.0},
  doi       = {10.5281/zenodo.24668743},
  url       = {https://doi.org/10.5281/zenodo.24668743}
}
```

---

<div align="center">
  <sub>MIT License · Copyright © 2026 Henrique Oliveira — <a href="https://polybee.ai">Polybee AI Research Laboratory</a></sub>
</div>
