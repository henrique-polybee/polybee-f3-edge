# F3-EDGE — FINAL SCIENTIFIC ACCEPTANCE REPORT (`v1.1.0-rc2`)

- **Project:** Polybee F3-Edge (Hypothesis H3)
- **Branch:** `scientific-revision-v1.1`
- **Release Candidate:** `v1.1.0-rc2` (superseding `v1.1.0-rc1` at commit `97fa7cf`; preserving archived `v1.0.0` and `v1.1.0-rc1` benchmark JSONs)
- **Audit Date (UTC):** `2026-11-30`
- **Automated Verification:** **`41 / 41 PASSED`** (`pytest -v`, `41.63s`, 100% pass rate)
- **Executive Readiness Verdict:** **`GO` for arXiv Preprint Submission (Mixed-Results Preprint)**

---

## 1. Executive Readiness Verdict

All six closed-scope second-round scientific acceptance items (**`RC-01`** through **`RC-06`**) identified in the audit of commit `97fa7cf` have been completely resolved, empirically audited, and locked under automated regression tests without modifying any Hypothesis H3 acceptance gate (`Gate 1: PASS`, `Gate 2: PASS` on 3-seed mean, `Gate 3: FAIL` -> overall H3 gate verdict remains **`NO-GO`**).

**Conservation & Smart Re-Execution Verification:**
1. Pre-existing `v1.1.0-rc1` benchmark artifacts were archived verbatim to `data/processed/archive_v1.1.0_rc1_ons_results.json` and `data/processed/archive_v1.1.0_rc1_mobility_results.json` (alongside `archive_v1.0.0_*`).
2. `RC-01` and `RC-02` mathematically preserve the **exact same Top-8 plant cohort** (Ranks 1–12 identical) and **`0` misaligned horizon rows** across all `140,104` plant rows and `207,701` state rows, preserving bit-for-bit `SHA-256` invariance on both `ons_features_plant.parquet` (`92f482213c9203db32b03fc132144fe0a0f8d8aea40bac9d62e0980594bdf216`) and `ons_features_state.parquet` (`b1d0db5da657a4788d56ded2b901167740d29fdb10b14d013311e575647c7541`). Per Conservation Rule #3, the 49-minute ONS benchmark was not redundantly re-run; its JSON metadata (`temporal_split`, 5-tier `.nbytes` memory accounting, descriptive per-seed daily-block bootstrap ranges, and State-Level Seed-137 disclosure) was deterministically updated via `postprocess_ons_results_for_rc2()`.
3. Under `RC-05`, the synthetic urban mobility benchmark (`f3_edge_sptrans_mobility.py`) was **re-executed in full** (`60` days, seeds `42, 137, 2027`, 30%/70% purged split) after fixing `Seasonal-Persistence-24h` to use the true **96-slot (24-hour)** diurnal lag at 15-minute cadence.

---

## 2. Complete `RC-01` to `RC-06` Resolution Matrix

| Item | Scope & Root Cause | Exact Code / Manuscript Resolution | Regression Test(s) | Status |
|---|---|---|---|---|
| **`RC-01`** | Unified temporal cutoff: `cohort_selection_cutoff_utc` (`11:30 UTC` in `rc1`) overlapped the 6-step purged embargo (`08:00–10:30`) and eval start (`11:00 UTC`). | `f3_edge_ons_pipeline.py` (`OutOfCoreReconciler.reconcile`, L1588–L1651) computes cutoff on feature-valid timestamps (`2025-11-01 00:30` to `2026-10-31 20:30`) minus 6-step embargo -> `2026-02-18 08:00:00 UTC`; `f3_edge_metabolic_runner.py` (`compute_chronological_split_ts`, L2925–L2966) snaps `split_ts` to physical slot grid and both modules assert `cohort_selection_cutoff_utc == calibration_end_utc < purged_embargo_start_utc < eval_start_utc`. | `test_unified_cutoff_strictly_matches_calibration_end_and_excludes_eval` | **RESOLVED** |
| **`RC-02`** | Physical horizon validity (`t+1..t+6` timestamp spacing): `LEAD` targets could span missing-observation gaps. | `f3_edge_ons_pipeline.py`: `PrequentialFeatureEngineer.materialize` (L2433–L2465) enforces `pending_emits[h][1] - t_u == (h+1)*slot_interval_us` and rejects gapped rows; `audit_physical_horizon_spacing()` (L1868–L1958) runs DuckDB SQL `LEAD(din_instante, h) OVER w` audit (`0` misaligned rows across `140,104` plant, `207,701` state, and `46,032` inner mobility rows). | `test_missing_observation_gaps_reject_misaligned_physical_horizons` | **RESOLVED** |
| **`RC-03`** | Statistical validity: mean-of-bounds bootstrap labeled as CI, `"256-day-block bootstrap"` phrasing, `"statistically indistinguishable"` claim, and State-Level Seed-137 `13.81%` RRF+ disclosure. | `f3_edge_metabolic_runner.py` (`_compute_block_bootstrap_ci95`, `aggregate_multi_seed_results`, `postprocess_ons_results_for_rc2`): emits `descriptive_per_seed_block_bootstrap_range95` (`daily_block_bootstrap_1day_blocks`, `num_daily_blocks=256`, `block_duration=1_calendar_day_48_slots`, `n_resamples=1000`, per-seed intervals + min/mean/max). Updated TeX Abstract, Sec. 2.4, 5.1, 5.3, 5.4, Table 4, Sec. 6, and `README.md` with exact wording and explicit Seed-137 (`13.81%`) disclosure. | `test_publication_figures_and_latex_arxiv_audit_checklist` | **RESOLVED** |
| **`RC-04`** | Complete memory accounting: prior `217,968 B` (`212.86 KB`) omitted consolidated anchor buffers, scaler `_inv_std`, target scales, and per-entity ATP/EMA scalars. | `f3_edge_metabolic_runner.py` (`compute_learner_memory_footprint`, L2497–L2620) instantiates live `F3MetabolicLearner`, recursively sums unique `.nbytes` across every persistent `np.ndarray`, and returns a 5-tier breakdown: Tier 1 = **`14,528 B`** (`14.53 KB` / `14.19 KiB`); Tier 2 = **`276,406 B`** (`276.41 KB` / `269.93 KiB`, $E=8$; **`285,196 B`** / `278.51 KiB`, $E=13$) + `96 B` scalar metabolic/EMA state; Tier 3 = `131,072 B` (`128 KiB`); Tier 4 = Python overhead note; Tier 5 = `211.06 MB` ONS / `178.50 MB` Mobility Peak RSS. Updated JSONs, TeX, README, `CITATION.cff`, `.zenodo.json`. | `test_complete_learner_memory_footprint_matches_live_instance_nbytes` | **RESOLVED** |
| **`RC-05`** | Mobility `Seasonal-Persistence-24h` used 12h `lag=48` instead of 24h `lag=96`; unreferenced BWT regimes fabricated `0.0%`; random/periodic gating framed without retrospective caveat. | `f3_edge_sptrans_mobility.py` updated to true `lag=96` (`lags_main=(1,2,3,6,12,96,336)`, `lags_delay=(1,2,6,96)`, `diurnal_slots=96`) and re-run (`Seasonal-Persistence-24h` Active MAE improved from `0.2924` to **`0.1363`**). `f3_edge_metabolic_runner.py` adds `ContinualEvaluationEngine.finalize_bwt()` (L3362–L3444) returning strict `None` (`"N/A"`) and excluding unreferenced regimes from macro-means. Framed `F3-Random-Gating` & `F3-Periodic-Gating` as **retrospective matched-rate mechanistic controls** across code, TeX, and README. | `test_bwt_unreferenced_regime_returns_none_and_is_excluded_from_macro_mean`, `test_sptrans_mobility_end_to_end_cli_and_idempotent_table5` | **RESOLVED** |
| **`RC-06`** | Editorial attribution, precision terminology, qualified REDATA scope, readable tables, Algorithm 1 float counter, synthetic mobility spec, full CLI repro, and arXiv AI tooling disclosure. | Updated `paper/Polybee_F3_Edge_H3_arXiv_Preprint.tex`, `generate_h3_paper_assets.py`, `README.md`, `CITATION.cff`, `.zenodo.json`, and repackaged `paper/Polybee_F3_Edge_H3_arXiv_Source.zip`: grounded ONS stats (`59,876 / 140,104 = 42.7%` active slots; `679 / 2,920 = 23.3%` entity-days `>60%`), replaced imprecise terms, qualified REDATA lead (`Table 2` primary learned controllers + Table 3 ablation disclosure + hybrid Persistence+F3 future note), compact `R$ M` Table 4 & `\shortstack` headers, dedicated `\newfloat{algorithm}` so Figures are strictly `1..4`, Table 8 (`tab:app_mobility_spec`) corridor parameters, full 6-step CLI sequence, and `\section*{Declaration of AI-Assisted Research and Engineering Tooling}`. | `test_publication_figures_and_latex_arxiv_audit_checklist` | **RESOLVED** |

---

## 3. Quantitative Audit Evidence

### 3.1 `RC-01` — Top-12 Plant Ranking Equivalence (`<= 2026-02-18 08:00:00 UTC` vs. `<= 2026-02-18 11:30:00 UTC`)

Querying `data/processed/ons_curtailment_unified.parquet` (`4,032,432` rows) under both cutoffs confirms **100% rank-order identity across all Top 12 plants** and **exact Top-8 cohort invariance** (margin between Rank #8 `CJU_RN4EMSD` and Rank #9 `CJU_RNSAG` is `1,754.28 MWh`):

| Rank | Plant ID (`id_ons`) | Selected in Top-8 | Cum. GNRa `<= 08:00 UTC` (MWh, 5,249 slots) | Cum. GNRa `<= 11:30 UTC` (MWh, 5,256 slots) | Delta (MWh) |
|---:|---|:---:|---:|---:|---:|
| 1 | `CJU_MGJAN` | Yes | 219,878.94 | 220,985.31 | +1,106.37 |
| 2 | `CJU_RN5ESMA` | Yes | 216,953.48 | 217,251.45 | +297.97 |
| 3 | `CJU_MGARN` | Yes | 184,140.72 | 184,974.88 | +834.16 |
| 4 | `CJU_RN5ESMB` | Yes | 183,325.18 | 183,555.96 | +230.78 |
| 5 | `CJU_RNCAJ1` | Yes | 178,562.34 | 178,643.74 | +81.40 |
| 6 | `CJU_RNRDV` | Yes | 172,620.10 | 172,959.89 | +339.79 |
| 7 | `CJU_BASAR` | Yes | 158,627.29 | 158,752.93 | +125.64 |
| 8 | `CJU_RN4EMSD` | Yes | 144,307.59 | 144,488.44 | +180.85 |
| 9 | `CJU_RNSAG` | No | 142,553.31 | 142,852.48 | +299.17 |
| 10 | `CJU_MGVST1` | No | 130,581.71 | 131,029.90 | +448.19 |
| 11 | `CJU_RNUVT` | No | 120,266.16 | 120,567.84 | +301.68 |
| 12 | `CJU_RNRVE` | No | 117,083.11 | 117,377.60 | +294.49 |

- **Verified Strict Ordering Invariant:**
  `cohort_selection_cutoff_utc (2026-02-18 08:00:00) == calibration_end_utc (2026-02-18 08:00:00) < purged_embargo_start_utc (2026-02-18 08:30:00) < eval_start_utc (2026-02-18 11:00:00)`.
- **Bit-for-Bit Parquet Invariance:** `ons_features_plant.parquet` SHA-256 unchanged (`92f482213c9203db32b03fc132144fe0a0f8d8aea40bac9d62e0980594bdf216`).

### 3.2 `RC-02` — Physical Horizon Timestamp Spacing Audit (`t+1..t+6`)

Verified via DuckDB SQL `epoch(LEAD(din_instante, h) OVER w) - epoch(din_instante) = h * slot_seconds` for all $h \in \{1, \dots, 6\}$:

| Feature Store | Cadence ($\Delta_{\text{slot}}$) | `total_rows_audited` | `exact_aligned_rows` | `misaligned_horizon_rows_found` | SHA-256 Preserved |
|---|---:|---:|---:|---:|:---:|
| `ons_features_plant.parquet` (joined to `ons_view_plant.parquet`) | 1,800 s (30m) | 140,104 | 140,104 | **0** | Yes (bit-for-bit) |
| `ons_features_state.parquet` (joined to `ons_view_state.parquet`) | 1,800 s (30m) | 207,701 | 207,701 | **0** | Yes (bit-for-bit) |
| `sptrans_features_corridor.parquet` (`lag=96` regenerated; inner rows) | 900 s (15m) | 46,032 | 46,032 | **0** | Re-generated under `RC-05` |

### 3.3 `RC-03` — ONS State-Level Per-Seed Gate 2 Disclosure & Daily-Block Bootstrap

- **ONS State-Level (`F3-Metabolic-Optim`) Individual Seed $\text{RRF}_+$:**
  - Seed `42`: **`7.916%`** ($\le 10\%$)
  - Seed `137`: **`13.806%`** ($> 10\%$)
  - Seed `2027`: **`8.104%`** ($\le 10\%$)
  - **3-Seed Mean:** **`9.942 ± 3.347%`** (passes Gate 2 on predefined 3-seed mean criterion, explicitly disclosed as not uniformly $\le 10\%$ across every individual seed).
- **Daily-Block Bootstrap Scheme (`descriptive_per_seed_block_bootstrap_range95`):**
  - `bootstrap_scheme`: `daily_block_bootstrap_1day_blocks`, `num_daily_blocks`: `256`, `block_duration`: `1_calendar_day_48_slots`, `n_resamples`: `1000`.
  - Plant-Level REDATA Fleet Net descriptive per-seed 95% ranges:
    - `F3-Metabolic-Optim`: min-lo `R$ 16.13M`, mean `[R$ 16.69M, R$ 19.99M]`, max-hi `R$ 20.68M`
    - `Naive-Persistence`: min-lo `R$ 16.76M`, mean `[R$ 16.78M, R$ 20.04M]`, max-hi `R$ 20.11M`
    - `Experience-Replay-500`: min-lo `R$ 15.41M`, mean `[R$ 15.46M, R$ 18.73M]`, max-hi `R$ 18.81M`

### 3.4 `RC-04` — Complete 5-Tier Live `.nbytes` Memory Accounting

Programmatically measured on live instantiated `F3MetabolicOptimizer` (`F3MetabolicLearner`):

| Tier | Component | $E=8$ Entities (Plant / Mobility) | $E=13$ Entities (State) |
|---|---|---:|---:|
| **Tier 1** | Trainable model parameters (`theta`, $P=3{,}632$ `float32`) | **14,528 B** (`14.53 KB` / `14.19 KiB`) | **14,528 B** (`14.53 KB` / `14.19 KiB`) |
| **Tier 2** | Model weights (`theta`) | 14,528 B | 14,528 B |
| | Target-scale vectors (`target_scales`, `inv_target_scales`) | 64 B | 64 B |
| | Diagonal Fisher EMA (`fisher_ema`) | 14,528 B | 14,528 B |
| | Per-regime anchor bank (`regime_anchor_theta`, `regime_anchor_fisher`, $K=6$) | 174,336 B | 174,336 B |
| | Regime anchor flags (`regime_anchor_initialized`) | 6 B | 6 B |
| | Consolidated aggregate anchor buffers (`anchor_fisher_agg`, `anchor_weighted_theta_agg`, `anchor_theta_agg`, `anchor_sparse_fisher`) | 58,112 B | 58,112 B |
| | `CausalWelfordScaler` persistent arrays (`mean`, `m2`, `_inv_std`) | 768 B | 768 B |
| | Per-entity 6-step `EntityDelayBuffer` arrays ($E \times 1{,}758$ B) | 14,064 B | 22,854 B |
| **Tier 2 Total** | **Complete Persistent Numeric Arrays (`.nbytes` verified)** | **276,406 B (`276.41 KB` / `269.93 KiB`)** | **285,196 B (`285.20 KB` / `278.51 KiB`)** |
| *(Scalar add-on)* | Per-entity ATP float64 + Dual-EMA / scaler scalar state | 96 B (`276,502 B` total) | 136 B (`285,332 B` total) |
| **Tier 3** | Temporary per-cohort working buffers (activations & gradients) | ~131,072 B (`128.0 KiB`) | ~131,072 B (`128.0 KiB`) |
| **Tier 4** | Python object/dict headers & NumPy/PyArrow/DuckDB runtime | Captured in Tier 5 RSS | Captured in Tier 5 RSS |
| **Tier 5** | Measured Process Peak RSS (`psutil`) | **211.06 MB** (ONS) / **178.50 MB** (Mobility) | **211.06 MB** (ONS) |

### 3.5 `RC-05` — Re-Executed Synthetic Mobility Benchmark (`lag=96`, 24-Hour Diurnal Persistence)

- **Feature Store:** `data/processed/sptrans_features_corridor.parquet` (`32,264` blind eval steps, `13,768` cal, `48` purged embargo, Peak RSS `178.50 MB`).
- **`Seasonal-Persistence-24h` Impact:** Active MAE improved from `0.2924` (erroneous 12h `lag=48`) to **`0.1363`** (true 24h `lag=96`); Shock MAE improved from `0.2235` to **`0.0970`**; $H_{1..6}$ MAE improved from `0.1812` to **`0.1113`**.
- **`F3-Metabolic-Optim` (`v1.1.0-rc2`):** Active MAE `0.0825 ± 0.0152`, Shock MAE `0.0739 ± 0.0033` (beating `Online-Adam` `0.0949`, `Online-EWC` `0.0877`, `Seasonal-Persistence-24h` `0.0970`, and `Static-Holdout` `0.1205`), $\text{RRF}_+ = 6.01 \pm 1.25\%$ (vs. `Online-Adam` `21.86%`, `Online-EWC` `40.79%`, `ER-500` `11.29%`), $U_{\text{avoid}} = 86.0 \pm 0.1\%$, $M_1 = 203.5 \pm 3.1$, $E_{\text{proxy}} = 92.60 \pm 0.32\,\text{J}$ (`2.03x` lower than `ER-500` `187.94 J`).

---

## 4. Full `pytest -v` Verification Log (`41/41 PASSED`)

```text
============================= test session starts =============================
platform win32 -- Python 3.14.0, pytest-9.0.1, pluggy-1.6.0 -- C:\Python314\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\henri\OneDrive\Área de Trabalho\Polybee\Pesquisa\F3-Edge
configfile: pyproject.toml
testpaths: .
plugins: anyio-4.11.0, logfire-4.32.1, asyncio-1.3.0, cov-7.0.0
asyncio: mode=Mode.STRICT, debug=False, asyncio_default_fixture_loop_scope=None, asyncio_default_test_loop_scope=function
collecting ... collected 41 items

test_f3_edge_metabolic_runner.py::test_analytic_gradient_matches_finite_differences[head_mask0] PASSED [  2%]
test_f3_edge_metabolic_runner.py::test_analytic_gradient_matches_finite_differences[head_mask1] PASSED [  4%]
test_f3_edge_metabolic_runner.py::test_analytic_gradient_matches_finite_differences[head_mask2] PASSED [  7%]
test_f3_edge_metabolic_runner.py::test_batch_gradient_matches_averaged_single_gradients PASSED [  9%]
test_f3_edge_metabolic_runner.py::test_entity_delay_buffer_exact_6_step_fifo_and_dtype PASSED [ 12%]
test_f3_edge_metabolic_runner.py::test_zero_future_horizon_leakage_into_weights[Online-Adam] PASSED [ 14%]
test_f3_edge_metabolic_runner.py::test_zero_future_horizon_leakage_into_weights[Online-EWC] PASSED [ 17%]
test_f3_edge_metabolic_runner.py::test_zero_future_horizon_leakage_into_weights[Experience-Replay-500] PASSED [ 19%]
test_f3_edge_metabolic_runner.py::test_zero_future_horizon_leakage_into_weights[F3-Metabolic-Optim] PASSED [ 21%]
test_f3_edge_metabolic_runner.py::test_causal_welford_scaler_causality_and_clipping PASSED [ 24%]
test_f3_edge_metabolic_runner.py::test_atp_gating_calm_skip_budget_block_and_emergency_override PASSED [ 26%]
test_f3_edge_metabolic_runner.py::test_economic_dispatch_oracle_exact_accounting PASSED [ 29%]
test_f3_edge_metabolic_runner.py::test_end_to_end_cli_benchmark_artifacts_and_memory_budget PASSED [ 31%]
test_f3_edge_metabolic_runner.py::test_ablation_only_cli_mode PASSED     [ 34%]
test_f3_edge_metabolic_runner.py::test_forward_only_surprisal_gate_zero_extra_forward_or_backprop_on_skip PASSED [ 36%]
test_f3_edge_metabolic_runner.py::test_sparse_top_quantile_anchoring_and_scale_invariant_fisher PASSED [ 39%]
test_f3_edge_metabolic_runner.py::test_chronological_calibration_split_multiseed_and_table4 PASSED [ 41%]
test_f3_edge_metabolic_runner.py::test_sptrans_mobility_stream_schema_causality_and_provenance PASSED [ 43%]
test_f3_edge_metabolic_runner.py::test_sptrans_mobility_end_to_end_cli_and_idempotent_table5 PASSED [ 46%]
test_f3_edge_metabolic_runner.py::test_strict_global_timestamp_monotonicity PASSED [ 48%]
test_f3_edge_metabolic_runner.py::test_same_timestamp_entity_permutation_invariance[Online-Linear-Ridge] PASSED [ 51%]
test_f3_edge_metabolic_runner.py::test_same_timestamp_entity_permutation_invariance[Online-Adam] PASSED [ 53%]
test_f3_edge_metabolic_runner.py::test_same_timestamp_entity_permutation_invariance[Online-EWC] PASSED [ 56%]
test_f3_edge_metabolic_runner.py::test_same_timestamp_entity_permutation_invariance[Experience-Replay-500] PASSED [ 58%]
test_f3_edge_metabolic_runner.py::test_same_timestamp_entity_permutation_invariance[F3-Metabolic-Optim] PASSED [ 60%]
test_f3_edge_metabolic_runner.py::test_zero_cross_entity_future_leakage[Online-Adam] PASSED [ 63%]
test_f3_edge_metabolic_runner.py::test_zero_cross_entity_future_leakage[Online-EWC] PASSED [ 65%]
test_f3_edge_metabolic_runner.py::test_zero_cross_entity_future_leakage[Experience-Replay-500] PASSED [ 68%]
test_f3_edge_metabolic_runner.py::test_zero_cross_entity_future_leakage[F3-Metabolic-Optim] PASSED [ 70%]
test_f3_edge_metabolic_runner.py::test_economic_dispatch_conservation_true_gnra_and_sensitivity PASSED [ 73%]
test_f3_edge_metabolic_runner.py::test_publication_figures_and_latex_arxiv_audit_checklist PASSED [ 75%]
test_f3_edge_metabolic_runner.py::test_complete_learner_memory_footprint_matches_live_instance_nbytes PASSED [ 78%]
test_f3_edge_metabolic_runner.py::test_bwt_unreferenced_regime_returns_none_and_is_excluded_from_macro_mean PASSED [ 80%]
test_f3_edge_ons_pipeline.py::test_deterministic_slug_matches_duckdb_v10_reconciliation PASSED [ 82%]
test_f3_edge_ons_pipeline.py::test_v15_preserves_valid_gnra_and_backfills_nan PASSED [ 85%]
test_f3_edge_ons_pipeline.py::test_zero_temporal_leakage_strict_causality PASSED [ 87%]
test_f3_edge_ons_pipeline.py::test_stream_horizon_zero_and_microbatch_and_determinism PASSED [ 90%]
test_f3_edge_ons_pipeline.py::test_ckan_discovery_and_streaming_download_mocked PASSED [ 92%]
test_f3_edge_ons_pipeline.py::test_calibration_only_cohort_selection_no_blind_eval_leakage PASSED [ 95%]
test_f3_edge_ons_pipeline.py::test_unified_cutoff_strictly_matches_calibration_end_and_excludes_eval PASSED [ 97%]
test_f3_edge_ons_pipeline.py::test_missing_observation_gaps_reject_misaligned_physical_horizons PASSED [100%]

============================= 41 passed in 41.63s =============================
```

---

## 5. Complete SHA-256 Artifact Manifest (`v1.1.0-rc2`)

| Artifact Path | Size (Bytes) | SHA-256 Digest |
|---|---:|---|
| `f3_edge_ons_pipeline.py` | 143,486 | `2cbdeb627cc9a58bb2caca2bae555248c634ccc0aa2276dbabc79ab22af57a0e` |
| `f3_edge_metabolic_runner.py` | 241,852 | `a7deff9e5838a499fb64d3b46b836cfe3afad3aef1d0ee27d59498f1d16b0900` |
| `f3_edge_sptrans_mobility.py` | 57,251 | `d753dfaaa3711fd7576e8fe83f3bf1b4dbffd6b57d58a7b553692f225d0ca2c5` |
| `generate_h3_paper_assets.py` | 31,433 | `89178fb9be72809ef3c0e5eee61b9e00d88770f9413d3d4e6e432822853413aa` |
| `test_f3_edge_ons_pipeline.py` | 29,319 | `481521fb4d8707a389f48d0781ebf0f195eab90a582afa97a3dfa798c5e105ae` |
| `test_f3_edge_metabolic_runner.py` | 56,962 | `fae882be7a42b3e8ca7921dab66c81ff2eaabdef4d7775d312655af3b8932460` |
| `data/processed/ons_features_plant.parquet` | 22,250,188 | `92f482213c9203db32b03fc132144fe0a0f8d8aea40bac9d62e0980594bdf216` |
| `data/processed/ons_features_state.parquet` | 34,974,902 | `b1d0db5da657a4788d56ded2b901167740d29fdb10b14d013311e575647c7541` |
| `data/processed/sptrans_features_corridor.parquet` | 7,188,399 | `928e8515b5b18963eb17544031c5c5ac7222cc7fd189c6cef43db1f979f248be` |
| `data/processed/real_ons_data_manifest_h3.json` | 35,012 | `b144c41e5b7dbb22f71073921d7c010373bc9a05ff59485d78b7286efb6ea3a9` |
| `data/processed/real_ons_data_manifest_state_h3.json` | 31,169 | `7524c28aad85a46f98e34e9e5ad56a67fe58e4e8c497b1c46f1a6aaf5a6a9a4b` |
| `data/processed/h3_real_ons_benchmark_results.json` | 989,125 | `df16f433e25627ae677721bb7423c609b09588b4fc527de38ebc9f6b3d8f6939` |
| `data/processed/h3_mobility_benchmark_results.json` | 278,213 | `c93a6c1913d3c676f3d9443d9a4df5605fad7bd20886054acbde8047ca89ecfb` |
| `data/processed/h3_real_ons_paper_tables.md` | 25,282 | `d5313ba786b3cffbeb81c986f3f7671f6b558e11e4d3df7d2c37bc1682dc2864` |
| `data/processed/archive_v1.0.0_ons_results.json` | 316,435 | `f0c60ad8a53986d4aff2a4e08fea32e3f7e2df815f635d71ea63f9261853ac77` |
| `data/processed/archive_v1.0.0_mobility_results.json` | 104,370 | `352271bb0c94b7b84d23fa815bcb5a8ca9ee0dccefdb7ff41cb78a32b03561c3` |
| `data/processed/archive_v1.1.0_rc1_ons_results.json` | 896,676 | `201af5c070f8a620b2f9d8473e726a8fef982c39acb02f83710ece98a4075f9d` |
| `data/processed/archive_v1.1.0_rc1_mobility_results.json` | 238,601 | `69bbe8c453ada171e98c341a6f39da9b820d6b043dffaf61500d89f196f92f1c` |
| `paper/Polybee_F3_Edge_H3_arXiv_Preprint.tex` | 100,352 | `69d18038e586141716d3c504ec9d0a81c8b7aceae7c485f015c60bb8c5d07a6e` |
| `paper/Polybee_F3_Edge_H3_arXiv_Source.zip` | 213,485 | `9ac02fdeb0d845b50b62b1b8d75b3cfc4ebba96301e58c12c5bcc5609d920844` |
| `paper/figures/fig1_pareto_frugality_stability.pdf` | 59,934 | `d2fc724f637e9d783b221a35e93299dfc43ca40363dc6c39e320e7d8da395904` |
| `paper/figures/fig2_ablation_decomposition.pdf` | 47,843 | `94e357c6fc4e613005b7404d850ddeaf8c7ab2346a65ba1b3653a7978ed559d4` |
| `paper/figures/fig3_redata_economic_oracle.pdf` | 48,189 | `a684686a8826ceb7c586e8af99cafc17fead077072e765507a1481e1ad8b9061` |
| `paper/figures/fig4_multi_horizon_and_cross_domain.pdf` | 40,209 | `2cc730296ce51d6a40bc4c231c9a1a4c444478ff63c0d91d8865eb9e5c5cc8f4` |
| `README.md` | 30,051 | `402de26fdc1048ae843ea8cc2b4b5a08587d783e4798b141ce258e64a2a8c7e0` |
| `CITATION.cff` | 3,062 | `3bd7c0983205511dfed2446737661fd492059de0f24364df42b544f473494c90` |
| `.zenodo.json` | 5,284 | `ebed4ce50056bf539fc9a734d65891f34f5e279a8b5386ebbf048c576934d374` |

*Note on LaTeX PDF compilation:* `pdflatex` is not installed in the local Windows environment; `test_publication_figures_and_latex_arxiv_audit_checklist` verifies balanced braces/environments, zero unescaped `&`, 100% resolved labels/citations/figure paths, dedicated `\newfloat{algorithm}` (ensuring Figures `1..4`), zero forbidden non-portable packages, pure ASCII TeX body, abstract strictly `< 1,920` characters, and full `RC-01`–`RC-06` compliance inside `paper/Polybee_F3_Edge_H3_arXiv_Source.zip` ready for direct arXiv / Overleaf `pdflatex` compilation.
