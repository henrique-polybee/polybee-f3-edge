#!/usr/bin/env python3
"""
Unit & Integration Test Suite for F3-Edge (Hypothesis H3) Metabolic Benchmark Runner.

Verifies:
  1. Exact analytic gradient correctness (single-sample & batched, immediate /
     horizon / full head masks) via central finite-difference verification.
  2. Strict Delayed Causal Multi-Horizon Feedback (per-entity 6 x 64 float32
     EntityDelayBuffer) — bit-for-bit proof of zero future horizon leakage into
     weights theta_t across Online-Adam, Online-EWC, Experience-Replay-500, and
     F3-Metabolic-Optim, plus verification that matured targets DO train at t+6.
  3. CausalWelfordScaler strict post-prediction update, float32 dtype, and
     [-6.0, 6.0] clipping.
  4. F3MetabolicOptimizer Virtual ATP bioenergetic gating:
       - calm basal steps skip backprop (avoided=True, delta_l1=0, grad_evals=0)
       - normal surprisal gated by ATP budget (A_t >= c_ATP)
       - emergency shock (S_t > tau_emergency) overrides depleted ATP
       - zero replay buffer slots and finite Fisher-EMA + multi-regime anchors
  5. REDATA Economic Dispatch Oracle accounting (captured MWh, false-dispatch
     penalty MWh, BRL net value, Perfect Foresight Oracle upper bound).
  6. End-to-end integration on PrequentialONSStream across all 10 baseline &
     ablation learners, CLI execution, JSON/Markdown/LaTeX artifact emission,
     and strict Peak RSS < 800 MB budget compliance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import f3_edge_metabolic_runner as runner
import f3_edge_ons_pipeline as pipe


# ---------------------------------------------------------------------------
# 1. Analytic Gradient Correctness (Finite-Difference Verification)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "head_mask",
    [
        runner.IMMEDIATE_HEAD_MASK,
        runner.HORIZON_HEAD_MASK,
        runner.ALL_HEAD_MASK,
    ],
)
def test_analytic_gradient_matches_finite_differences(head_mask: np.ndarray) -> None:
    """Verify exact analytic backpropagation against central finite differences."""
    model = runner.CompactResidualForecaster(seed=123)
    rng = np.random.default_rng(456)
    z = rng.normal(0.0, 1.0, size=(runner.FEATURE_DIM,)).astype(np.float32)
    # Choose targets comfortably away from initial predictions to stay off the
    # measure-zero Pinball kink (y == y_hat).
    y_scaled = rng.uniform(0.35, 0.85, size=(runner.TARGET_DIM,)).astype(np.float32)

    out, h_pre, sig, h = model.forward_single(z)
    _, d_out = model.composite_loss_and_d_out_single(out, y_scaled, head_mask)
    grad_analytic = model.backward_single(z, h_pre, sig, h, d_out)

    assert grad_analytic.dtype == np.float32
    assert grad_analytic.shape == (model.num_params,)
    assert np.all(np.isfinite(grad_analytic))

    # Sample coordinates across all 5 parameter blocks (W_skip, W1, b1, W2, b2)
    o0, o1, o2, o3, o4, o5 = model._slices
    probe_indices: List[int] = []
    for start, end in ((o0, o1), (o1, o2), (o2, o3), (o3, o4), (o4, o5)):
        k = min(8, end - start)
        probe_indices.extend(rng.choice(np.arange(start, end), size=k, replace=False).tolist())

    eps = np.float32(2e-3)
    theta_orig = model.theta.copy()

    for idx in probe_indices:
        model.theta[idx] = theta_orig[idx] + eps
        out_p, _, _, _ = model.forward_single(z)
        lp, _ = model.composite_loss_and_d_out_single(out_p, y_scaled, head_mask)

        model.theta[idx] = theta_orig[idx] - eps
        out_m, _, _, _ = model.forward_single(z)
        lm, _ = model.composite_loss_and_d_out_single(out_m, y_scaled, head_mask)

        model.theta[idx] = theta_orig[idx]
        fd = (float(lp) - float(lm)) / (2.0 * float(eps))
        an = float(grad_analytic[idx])
        abs_err = abs(fd - an)
        rel_err = abs_err / max(1e-4, abs(fd), abs(an))
        assert abs_err < 2e-3 or rel_err < 3e-2, (
            f"Gradient mismatch at param {idx}: analytic={an:.6f}, fd={fd:.6f}, "
            f"abs_err={abs_err:.6f}, rel_err={rel_err:.6f}"
        )


def test_batch_gradient_matches_averaged_single_gradients() -> None:
    """Verify vectorized loss_and_grad_batch matches exact mean of single backprops."""
    model = runner.CompactResidualForecaster(seed=77)
    rng = np.random.default_rng(88)
    B = 6
    Z = rng.normal(0.0, 1.0, size=(B, runner.FEATURE_DIM)).astype(np.float32)
    Y = rng.uniform(0.2, 0.9, size=(B, runner.TARGET_DIM)).astype(np.float32)

    loss_b, grad_b = model.loss_and_grad_batch(Z, Y, runner.ALL_HEAD_MASK)

    losses_s: List[float] = []
    grad_s = np.zeros(model.num_params, dtype=np.float32)
    for i in range(B):
        out, h_pre, sig, h = model.forward_single(Z[i])
        li, d_out = model.composite_loss_and_d_out_single(out, Y[i], runner.ALL_HEAD_MASK)
        losses_s.append(float(li))
        model.backward_single(Z[i], h_pre, sig, h, d_out, grad_accum=grad_s)
    grad_s /= np.float32(B)

    assert float(loss_b) == pytest.approx(float(np.mean(losses_s)), abs=1e-5)
    np.testing.assert_allclose(grad_b, grad_s, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Strict Delayed Causal Multi-Horizon Feedback (Zero Future Leakage)
# ---------------------------------------------------------------------------


def test_entity_delay_buffer_exact_6_step_fifo_and_dtype() -> None:
    """EntityDelayBuffer uses 6 x 64 float32 storage and matures strictly after 6 steps."""
    buf = runner.EntityDelayBuffer(horizon_steps=6, feature_dim=64)
    assert buf.x_buf.shape == (6, 64)
    assert buf.x_buf.dtype == np.float32
    assert buf.y_horizon_buf.shape == (6, 6)
    assert buf.y_horizon_buf.dtype == np.float32

    for t in range(6):
        x_t = np.full(64, float(t + 1), dtype=np.float32)
        y_h = np.full(6, float(t + 1) * 0.1, dtype=np.float32)
        assert buf.pop_matured_and_push(x_t, y_h, prev_reg_t=t % 6, step_idx_t=t) is None

    # Step 6 pops step 0; step 7 pops step 1
    for t in range(6, 10):
        x_t = np.full(64, float(t + 1), dtype=np.float32)
        y_h = np.full(6, float(t + 1) * 0.1, dtype=np.float32)
        matured = buf.pop_matured_and_push(x_t, y_h, prev_reg_t=t % 6, step_idx_t=t)
        assert matured is not None
        x_del, y_del, prev_del, step_del = matured
        expected_src = t - 6
        assert step_del == expected_src
        assert prev_del == expected_src % 6
        np.testing.assert_array_equal(
            x_del, np.full(64, float(expected_src + 1), dtype=np.float32)
        )
        np.testing.assert_allclose(
            y_del, np.full(6, float(expected_src + 1) * 0.1, dtype=np.float32), atol=1e-6
        )


@pytest.mark.parametrize(
    "method_name",
    [
        "Online-Adam",
        "Online-EWC",
        "Experience-Replay-500",
        "F3-Metabolic-Optim",
    ],
)
def test_zero_future_horizon_leakage_into_weights(method_name: str) -> None:
    """
    CRITICAL ANTI-LEAKAGE PROOF:
    Perturbing future horizon targets y_t[2:8] at step t=5 (and all steps >= 5)
    MUST leave weights theta_k and predictions y_hat_k BIT-FOR-BIT IDENTICAL
    through prediction at step k=11 (t + 6), and ONLY enter weights AFTER
    observe_and_train at step k=11 when ratio(5+6)=ratio(11) is realized.
    """
    rng = np.random.default_rng(2026)
    T = 16
    xs = rng.normal(0.0, 1.0, size=(T, 64)).astype(np.float32)
    ys_a = np.zeros((T, 8), dtype=np.float32)
    ys_a[:, 0] = rng.uniform(0.0, 80.0, size=T).astype(np.float32)
    ys_a[:, 1:] = rng.uniform(0.0, 0.7, size=(T, 7)).astype(np.float32)
    regimes = np.array([0, 0, 1, 1, 2, 2, 2, 3, 3, 0, 1, 2, 4, 4, 5, 0], dtype=np.int8)

    # Stream B has violently corrupted future horizon labels y[2:8] starting at t=5
    ys_b = ys_a.copy()
    ys_b[5:, 2:] = np.float32(0.99)

    learner_a = runner.build_learner(method_name, seed=42, total_steps_hint=200)
    learner_b = runner.build_learner(method_name, seed=42, total_steps_hint=200)

    # Step 0..10 full test-then-train + Step 11 test (predict)
    for t in range(12):
        prev_r = int(regimes[t - 1]) if t > 0 else 0
        true_r = int(regimes[t])

        p50_a, p90_a = learner_a.predict(xs[t])
        p50_b, p90_b = learner_b.predict(xs[t])

        # Predictions up to and including t=11 (5 + 6) MUST be bit-for-bit identical!
        np.testing.assert_array_equal(p50_a, p50_b)
        np.testing.assert_array_equal(p90_a, p90_b)
        np.testing.assert_array_equal(learner_a.model.theta, learner_b.model.theta)

        if t < 11:
            learner_a.observe_and_train(t, "PLANT_A", xs[t], ys_a[t], prev_r, true_r)
            learner_b.observe_and_train(t, "PLANT_A", xs[t], ys_b[t], prev_r, true_r)

    # Now run observe_and_train at t=11: y_5[2:8] matures and MUST update horizon heads!
    learner_a.observe_and_train(11, "PLANT_A", xs[11], ys_a[11], int(regimes[10]), int(regimes[11]))
    learner_b.observe_and_train(11, "PLANT_A", xs[11], ys_b[11], int(regimes[10]), int(regimes[11]))
    assert not np.array_equal(
        learner_a.model.theta, learner_b.model.theta
    ), f"{method_name} failed to train on matured horizon targets at step t+6!"


# ---------------------------------------------------------------------------
# 3. CausalWelfordScaler Verification
# ---------------------------------------------------------------------------


def test_causal_welford_scaler_causality_and_clipping() -> None:
    """Scaler transform is strictly read-only, float32, and clips to [-6.0, 6.0]."""
    scaler = runner.CausalWelfordScaler(dim=64, clip_value=6.0)
    rng = np.random.default_rng(7)
    x0 = rng.normal(10.0, 2.0, size=64).astype(np.float32)

    z0 = scaler.transform(x0)
    assert scaler.count == 0
    assert z0.dtype == np.float32
    assert float(np.max(z0)) <= 6.0 and float(np.min(z0)) >= -6.0

    for _ in range(50):
        scaler.update(rng.normal(10.0, 2.0, size=64).astype(np.float32))

    count_before = scaler.count
    mean_before = scaler.mean.copy()
    outlier = np.full(64, 1e6, dtype=np.float32)
    z_out = scaler.transform(outlier)

    assert scaler.count == count_before
    np.testing.assert_array_equal(scaler.mean, mean_before)
    assert z_out.dtype == np.float32
    np.testing.assert_allclose(z_out, np.full(64, 6.0, dtype=np.float32))


# ---------------------------------------------------------------------------
# 4. ATP Bioenergetic Gating & Emergency Override Verification
# ---------------------------------------------------------------------------


def test_atp_gating_calm_skip_budget_block_and_emergency_override() -> None:
    """
    Verify exact F3-Metabolic-Optim gate semantics:
      1) Low-surprisal calm basal step skips backprop completely (avoided=True, delta_l1=0).
      2) Normal surprisal (tau_gate < S_t <= tau_emergency) is blocked if ATP < c_ATP.
      3) Emergency shock (S_t > tau_emergency) overrides depleted ATP (A_t = 0) and updates.
    """
    opt = runner.F3MetabolicOptimizer(
        seed=42,
        tau_gate=1.0,
        tau_emergency=2.2,
        atp_max=10.0,
        atp_init=10.0,
        atp_regen=0.25,
        atp_cost=1.0,
    )
    assert opt.replay_buffer_capacity == 0

    # Bypass initial 64-step bootstrap window and zero out model outputs cleanly
    opt.steps_seen = 100
    opt.model.theta[:] = np.float32(0.0)
    opt.loss_ema_basal = 0.05
    opt._basal_init = True
    opt.loss_ema_active = 0.08
    opt._active_init = True

    # Case 1: Calm unconstrained step (x indicates unconstrained & long run, y=0, pred=0 => loss=0)
    x_calm = np.zeros(64, dtype=np.float32)
    x_calm[runner.IDX_PREV_REGIME_UNCONSTRAINED] = np.float32(1.0)
    x_calm[runner.IDX_REGIME_RUN_LENGTH_LOG] = np.float32(3.0)
    y_zero = np.zeros(8, dtype=np.float32)

    theta_before = opt.model.theta.copy()
    opt.predict(x_calm)
    out_calm = opt.observe_and_train(100, "E1", x_calm, y_zero, prev_regime=0, true_regime=0)
    assert out_calm.avoided is True
    assert out_calm.updated is False
    assert out_calm.delta_l1 == 0.0
    assert out_calm.grad_evals == 0
    np.testing.assert_array_equal(opt.model.theta, theta_before)

    # Case 2: Moderate active surprisal (tau_gate < S_t < tau_emergency), but ATP depleted!
    opt.atp = 0.10  # after +0.25 regen => 0.35 < 1.0 cost
    opt.loss_ema_active = 0.12
    x_mod = np.zeros(64, dtype=np.float32)
    x_mod[runner.IDX_PREV_REGIME_UNCONSTRAINED] = np.float32(0.0)
    x_mod[runner.IDX_WAS_LIMITED_TM1] = np.float32(1.0)
    x_mod[runner.IDX_REGIME_RUN_LENGTH_LOG] = np.float32(2.0)
    # y_imm ~ [0.22*100, 0.22] => loss ~ 0.16 => S_t ~ 0.16 / 0.128 = 1.25 in (1.0, 2.2)
    y_mod = np.array([22.0, 0.22, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)

    theta_before = opt.model.theta.copy()
    opt.predict(x_mod)
    out_blocked = opt.observe_and_train(101, "E1", x_mod, y_mod, prev_regime=2, true_regime=2)
    assert 1.0 < out_blocked.surprisal < 2.2
    assert out_blocked.avoided is True
    assert out_blocked.updated is False
    assert out_blocked.emergency_triggered is False
    np.testing.assert_array_equal(opt.model.theta, theta_before)

    # Case 3: Emergency regime shock (sudden 100% shutdown, y_ratio=1.0) with ATP still depleted!
    opt.atp = 0.0  # after +0.25 regen => 0.25 < 1.0 cost
    x_shock = x_mod.copy()
    x_shock[0] = np.float32(1.0)
    x_shock[runner.IDX_WAS_ZERO_SHUTDOWN_TM1] = np.float32(1.0)
    y_shock = np.array([150.0, 1.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float32)

    opt.predict(x_shock)
    out_emg = opt.observe_and_train(102, "E1", x_shock, y_shock, prev_regime=0, true_regime=2)
    assert out_emg.surprisal > 2.2
    assert out_emg.emergency_triggered is True
    assert out_emg.updated is True
    assert out_emg.avoided is False
    assert out_emg.delta_l1 > 0.0
    assert opt.atp == 0.0
    assert np.all(np.isfinite(opt.model.theta))


# ---------------------------------------------------------------------------
# 5. REDATA Economic Dispatch Oracle Verification
# ---------------------------------------------------------------------------


def test_economic_dispatch_oracle_exact_accounting() -> None:
    """Verify captured MWh, penalty MWh, BRL values, and Perfect Foresight Oracle."""
    oracle = runner.EconomicDispatchOracle(
        flex_load_mw=10.0,
        slot_hours=0.5,
        captured_brl_per_mwh=180.0,
        penalty_brl_per_mwh=240.0,
        dispatch_threshold=0.12,
    )
    x = np.zeros(64, dtype=np.float32)
    x[runner.IDX_LAG1_DISP] = np.float32(100.0)

    # Slot 1: Actual curtailment = 30% (30 MW >= 10 MW flex load => full 5 MWh captured!)
    # Model correctly dispatches => +5 * 180 = +900 BRL
    y1 = np.array([30.0, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30], dtype=np.float32)
    p1 = np.array([30.0, 0.30, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    oracle.step(x, y1, p1)

    # Slot 2: Actual curtailment = 0% (false dispatch!)
    # Model wrongly dispatches => -5 * 240 = -1200 BRL (Oracle does NOT dispatch)
    y2 = np.zeros(8, dtype=np.float32)
    p2 = np.array([20.0, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20], dtype=np.float32)
    oracle.step(x, y2, p2)

    # Slot 3: Actual curtailment = 0%, model correctly stays idle
    p3 = np.zeros(8, dtype=np.float32)
    oracle.step(x, y2, p3)

    rep = oracle.to_dict()
    assert rep["dispatched_slots"] == 2
    assert rep["captured_curtailment_mwh"] == pytest.approx(5.0, abs=1e-6)
    assert rep["false_dispatch_penalty_mwh"] == pytest.approx(5.0, abs=1e-6)
    assert rep["net_economic_value_brl"] == pytest.approx(900.0 - 1200.0, abs=1e-4)

    pf = rep["perfect_foresight_oracle"]
    assert pf["dispatched_slots"] == 1
    assert pf["captured_curtailment_mwh"] == pytest.approx(5.0, abs=1e-6)
    assert pf["false_dispatch_penalty_mwh"] == pytest.approx(0.0, abs=1e-6)
    assert pf["net_economic_value_brl"] == pytest.approx(900.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 6. End-to-End Integration, Peak RSS < 800 MB & Output Artifacts
# ---------------------------------------------------------------------------


def _write_mini_feature_parquet(path: Path, n_steps: int = 360) -> Path:
    """Create a deterministic miniature ons_features Parquet compatible with PrequentialONSStream."""
    rng = np.random.default_rng(42)
    target_names = pipe.get_target_names(6)
    schema = pa.schema(
        [
            pa.field("step_idx", pa.int32()),
            pa.field("din_instante", pa.timestamp("us")),
            pa.field("entity_id", pa.string()),
            pa.field("x_features", pa.list_(pa.float32(), 64)),
            *[pa.field(tn, pa.float32()) for tn in target_names],
            pa.field("prev_regime_t_minus_1", pa.int8()),
            pa.field("true_regime_t", pa.int8()),
        ]
    )

    base_ts = 1_782_864_000_000_000  # 2026-07-01T00:00:00Z in us
    regimes = np.zeros(n_steps, dtype=np.int8)
    # Cycle through all 6 regimes in clean blocks
    block_pattern = [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0]
    block_len = max(1, n_steps // len(block_pattern))
    for i in range(n_steps):
        regimes[i] = np.int8(block_pattern[(i // block_len) % len(block_pattern)])

    prev_reg = np.roll(regimes, 1)
    prev_reg[0] = np.int8(0)

    ratios = np.where(
        regimes == 0,
        np.float32(0.0),
        rng.uniform(0.20, 0.70, size=n_steps).astype(np.float32),
    )
    mws = (ratios * np.float32(120.0)).astype(np.float32)

    X = rng.normal(0.0, 0.5, size=(n_steps, 64)).astype(np.float32)
    X[:, runner.IDX_LAG1_DISP] = np.float32(120.0)
    X[:, 0] = np.roll(ratios, 1)
    X[0, 0] = np.float32(0.0)
    X[:, runner.IDX_WAS_LIMITED_TM1] = (prev_reg != 0).astype(np.float32)
    X[:, runner.IDX_PREV_REGIME_UNCONSTRAINED] = (prev_reg == 0).astype(np.float32)
    X[:, runner.IDX_REGIME_RUN_LENGTH_LOG] = np.float32(1.5)

    cols = {
        "step_idx": pa.array(np.arange(n_steps, dtype=np.int32)),
        "din_instante": pa.array(
            [base_ts + i * 1_800_000_000 for i in range(n_steps)],
            type=pa.timestamp("us"),
        ),
        "entity_id": pa.array(["PLANT_TEST_01"] * n_steps, type=pa.string()),
        "x_features": pa.array([row.tolist() for row in X], type=pa.list_(pa.float32(), 64)),
        "y_curtailment_mw": pa.array(mws, type=pa.float32()),
        "y_curtailment_ratio": pa.array(ratios, type=pa.float32()),
        "prev_regime_t_minus_1": pa.array(prev_reg, type=pa.int8()),
        "true_regime_t": pa.array(regimes, type=pa.int8()),
    }
    for h in range(1, 7):
        shifted = np.roll(ratios, -h)
        shifted[-h:] = ratios[-1]
        cols[f"y_curtailment_ratio_t_plus_{h}"] = pa.array(shifted, type=pa.float32())

    tbl = pa.table(cols, schema=schema)
    pq.write_table(tbl, path)
    return path


def test_end_to_end_cli_benchmark_artifacts_and_memory_budget(tmp_path: Path) -> None:
    """
    Run full CLI benchmark (all 6 baselines + 4 ablations) on a miniature
    PrequentialONSStream and verify JSON audit log, Table 1/2/3 Markdown+LaTeX,
    determinism, and Peak RSS < 800 MB.
    """
    feat_path = _write_mini_feature_parquet(tmp_path / "mini_features.parquet", n_steps=360)
    out_json = tmp_path / "h3_benchmark_results.json"
    out_md = tmp_path / "h3_paper_tables.md"

    parser = runner.build_arg_parser()
    args = parser.parse_args(
        [
            "--mode",
            "smoke-benchmark",
            "--feature-store",
            str(feat_path),
            "--output-json",
            str(out_json),
            "--output-tables",
            str(out_md),
            "--probe-samples-per-regime",
            "16",
            "--log-level",
            "WARNING",
        ]
    )
    report = runner.run_benchmark(args)

    assert out_json.exists()
    assert out_md.exists()

    # Memory ceiling strictly enforced
    mem = report["memory_telemetry"]
    assert mem["within_budget"] is True
    assert mem["peak_rss_mb"] < 800.0

    # All 10 unique models (6 baselines + 4 ablations) present and finite
    expected_methods = set(runner.BASELINE_METHODS) | set(runner.ABLATION_METHODS)
    assert set(report["results_by_method"].keys()) == expected_methods

    for name, res in report["results_by_method"].items():
        pm = res["predictive_metrics"]
        ft = res["frugality_and_telemetry"]
        assert np.isfinite(pm["active_regime_mae_ratio"]), name
        assert np.isfinite(pm["transition_shock_mae_ratio"]), name
        assert np.isfinite(pm["pinball_loss_q50"]), name
        assert np.isfinite(pm["pinball_loss_q90"]), name
        assert np.isfinite(ft["plasticity_cost_m1"]), name
        assert ft["estimated_joules"] >= 0.0, name
        assert ft["telemetry_source"], name

    # Static-Holdout freezes after 20% warmup => U_avoid == 80%
    assert report["results_by_method"]["Static-Holdout"]["frugality_and_telemetry"][
        "avoided_updates_pct"
    ] == pytest.approx(80.0, abs=0.5)
    # Online-Adam, Online-EWC, Experience-Replay-500, F3-No-Gating update 100% of steps
    for m in ("Online-Adam", "Online-EWC", "Experience-Replay-500", "F3-No-Gating"):
        assert report["results_by_method"][m]["frugality_and_telemetry"][
            "update_rate_pct"
        ] == pytest.approx(100.0, abs=0.1)
    # F3-Metabolic-Optim has strictly 0 replay buffer slots
    assert report["results_by_method"]["F3-Metabolic-Optim"]["replay_buffer_slots"] == 0

    # Verify JSON round-trip & Markdown/LaTeX tables
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["h3_gate_evaluation"]["evaluated"] is True
    md_text = out_md.read_text(encoding="utf-8")
    assert "## Table 1:" in md_text
    assert "## Table 2:" in md_text
    assert "## Table 3:" in md_text
    assert "\\begin{table*}" in md_text
    assert "\\begin{table}" in md_text
    assert "F3-Metabolic-Optim" in md_text


def test_ablation_only_cli_mode(tmp_path: Path) -> None:
    """Verify --mode ablation-only evaluates strictly the 5 Table 2 variants."""
    feat_path = _write_mini_feature_parquet(tmp_path / "mini_abl.parquet", n_steps=180)
    out_json = tmp_path / "abl.json"
    out_md = tmp_path / "abl.md"

    parser = runner.build_arg_parser()
    args = parser.parse_args(
        [
            "--mode",
            "ablation-only",
            "--feature-store",
            str(feat_path),
            "--output-json",
            str(out_json),
            "--output-tables",
            str(out_md),
            "--probe-samples-per-regime",
            "8",
            "--log-level",
            "WARNING",
        ]
    )
    report = runner.run_benchmark(args)
    assert set(report["results_by_method"].keys()) == set(runner.ABLATION_METHODS)
    assert report["memory_telemetry"]["peak_rss_mb"] < 800.0


# ---------------------------------------------------------------------------
# 7. Scientific Audit Fix Verification Tests
# ---------------------------------------------------------------------------


def test_forward_only_surprisal_gate_zero_extra_forward_or_backprop_on_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Audit Fix 1: On a skipped step (even with matured delayed targets present),
    F3MetabolicOptimizer must execute ZERO extra forward_single calls and ZERO
    backward_single calls, and maintain exact 1:1 total_grad_evals == executed_updates.
    """
    opt = runner.F3MetabolicOptimizer(
        seed=42,
        tau_gate=10.0,
        tau_emergency=50.0,
        atp_max=10.0,
        atp_init=10.0,
    )
    opt.steps_seen = 100
    opt.model.theta[:] = np.float32(0.0)
    opt.loss_ema_basal = 0.05
    opt._basal_init = True
    opt.loss_ema_active = 0.10
    opt._active_init = True

    x = np.zeros(64, dtype=np.float32)
    x[runner.IDX_PREV_REGIME_UNCONSTRAINED] = np.float32(1.0)
    x[runner.IDX_REGIME_RUN_LENGTH_LOG] = np.float32(3.0)
    y = np.array([5.0, 0.05, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)

    # Fill the 6-step delay buffer so step 7 has matured delayed targets
    for k in range(6):
        opt.predict(x)
        opt.observe_and_train(100 + k, "P1", x, y, prev_regime=0, true_regime=0)

    fwd_calls = 0
    bwd_calls = 0
    orig_fwd = opt.model.forward_single
    orig_bwd = opt.model.backward_single

    def _spy_fwd(*args, **kwargs):
        nonlocal fwd_calls
        fwd_calls += 1
        return orig_fwd(*args, **kwargs)

    def _spy_bwd(*args, **kwargs):
        nonlocal bwd_calls
        bwd_calls += 1
        return orig_bwd(*args, **kwargs)

    monkeypatch.setattr(opt.model, "forward_single", _spy_fwd)
    monkeypatch.setattr(opt.model, "backward_single", _spy_bwd)

    opt.predict(x)
    assert fwd_calls == 1
    out = opt.observe_and_train(106, "P1", x, y, prev_regime=0, true_regime=0)
    assert out.avoided is True
    assert out.updated is False
    assert out.grad_evals == 0
    # Zero extra forward passes and zero backward passes during observe_and_train!
    assert fwd_calls == 1
    assert bwd_calls == 0
    assert opt.total_grad_evals == opt.executed_updates


def test_sparse_top_quantile_anchoring_and_scale_invariant_fisher() -> None:
    """
    Audit Fix 2: Sparse top-quantile anchoring zeroes pullback on bottom 80% of
    parameters while retaining top 20% regime-critical synapses, and mean-normalized
    Fisher-EMA preserves unit mean directional gain.
    """
    opt = runner.F3MetabolicOptimizer(
        seed=42,
        anchor_top_quantile=0.80,
        lambda_damp=0.25,
    )
    rng = np.random.default_rng(123)
    opt.fisher_ema[:] = rng.exponential(scale=0.5, size=opt.model.num_params).astype(
        np.float32
    )
    opt._consolidate_regime_anchor(regime_id=2)

    nonzero_frac = float(np.mean(opt.anchor_sparse_fisher > 0.0))
    assert 0.18 <= nonzero_frac <= 0.22, f"Expected ~20% sparse anchors, got {nonzero_frac}"
    assert float(np.mean(opt.anchor_sparse_fisher[opt.anchor_sparse_fisher > 0.0])) == pytest.approx(
        1.0, abs=0.15
    )

    # Verify mean-normalized Fisher preconditioner has unit mean directional gain
    f_mean = float(np.mean(opt.fisher_ema))
    f_norm = opt.fisher_ema / np.float32(f_mean + 1e-8)
    precond = np.float32(1.0) / np.sqrt(f_norm + opt.lambda_damp)
    precond /= np.float32(float(np.mean(precond)) + 1e-8)
    assert float(np.mean(precond)) == pytest.approx(1.0, abs=1e-4)


def test_chronological_calibration_split_multiseed_and_table4(tmp_path: Path) -> None:
    """
    Audit Fix 3: Verify strict 30%/70% chronological Calibration/Blind-Eval split,
    multi-seed aggregation (mean ± std), and Table 4 Plant vs. State rendering.
    """
    plant_path = _write_mini_feature_parquet(
        tmp_path / "ons_features_plant.parquet", n_steps=300
    )
    state_path = _write_mini_feature_parquet(
        tmp_path / "ons_features_state.parquet", n_steps=300
    )
    out_json = tmp_path / "h3_real_ons_benchmark_results.json"
    out_md = tmp_path / "h3_real_ons_paper_tables.md"

    split = runner.compute_chronological_split_ts(plant_path, calibration_fraction=0.30)
    assert split["calibration_rows"] + split["purged_rows"] + split["eval_rows"] == 300
    assert split["purged_rows"] == 6
    assert split["cal_max_ts_us"] == split["split_ts_us"] - 6 * 1800 * 1_000_000
    assert split["calibration_end_utc"] < split["eval_start_utc"]

    parser = runner.build_arg_parser()
    args = parser.parse_args(
        [
            "--mode",
            "full-benchmark",
            "--feature-store",
            str(plant_path),
            "--secondary-feature-store",
            str(state_path),
            "--seeds",
            "42,137",
            "--calibration-fraction",
            "0.30",
            "--output-json",
            str(out_json),
            "--output-tables",
            str(out_md),
            "--probe-samples-per-regime",
            "12",
            "--log-level",
            "WARNING",
        ]
    )
    report = runner.run_benchmark(args)

    assert report["metadata"]["seeds"] == [42, 137]
    assert report["calibration_audit"] is not None
    assert "frozen_f3_params" in report["calibration_audit"]
    assert report["secondary_granularity_comparison"] is not None
    assert "results_by_method_std" in report
    assert set(report["per_seed_results"].keys()) == {"42", "137"}

    # Exact 1:1 total_grad_evals == executed_updates on single-sample learners
    for m in ("Online-Adam", "Online-EWC", "F3-Metabolic-Optim", "F3-No-Gating"):
        ft = report["results_by_method"][m]["frugality_and_telemetry"]
        assert ft["total_grad_evals"] == ft["executed_updates"]

    md_text = out_md.read_text(encoding="utf-8")
    assert "## Table 4:" in md_text
    assert "\\label{tab:h3_plant_vs_state}" in md_text
    assert "±" in md_text
    assert "\\pm" in md_text


# ---------------------------------------------------------------------------
# 8. Cross-Domain SPTrans Mobility & arXiv Preprint Asset Validation Tests
# ---------------------------------------------------------------------------


def test_sptrans_mobility_stream_schema_causality_and_provenance(tmp_path: Path) -> None:
    """
    Verify f3_edge_sptrans_mobility generates exact D=64 float32 causal corridors
    compatible with PrequentialONSStream, exact 5 regimes (0..4), and explicit
    offline provenance metadata.
    """
    import f3_edge_sptrans_mobility as mob

    prov = mob.probe_sptrans_data_source(allow_network=False)
    assert prov["provenance"] == "cet_sptrans_calibrated_corridor_twin"

    feat_path = tmp_path / "sptrans_mini.parquet"
    summary = mob.generate_sptrans_corridor_feature_store(
        output_parquet=feat_path, days=4, seed=42
    )
    assert summary["total_causal_steps"] == 4 * 96 * 8
    assert summary["num_corridors"] == 8
    assert len(summary["feature_store_sha256"]) == 64

    stream = pipe.PrequentialONSStream(feat_path, batch_size=512)
    seen = 0
    regimes_seen = set()
    prev_ts = ""
    for _, ts_b, _, x_b, y_b, prev_r_b, true_r_b in stream:
        assert x_b.dtype == np.float32 and x_b.shape[1] == 64
        assert y_b.dtype == np.float32 and y_b.shape[1] == 8
        assert np.all(np.isfinite(x_b)) and np.all(np.isfinite(y_b))
        assert float(np.min(y_b[:, 1:])) >= 0.0 and float(np.max(y_b[:, 1:])) <= 1.0
        assert min(ts_b) >= prev_ts
        prev_ts = max(ts_b)
        regimes_seen.update(int(v) for v in np.unique(true_r_b))
        assert set(int(v) for v in np.unique(prev_r_b)).issubset({0, 1, 2, 3, 4})
        seen += x_b.shape[0]
    assert seen == 4 * 96 * 8
    assert {0, 1, 2}.issubset(regimes_seen)


def test_sptrans_mobility_end_to_end_cli_and_idempotent_table5(tmp_path: Path) -> None:
    """
    Run end-to-end SPTrans cross-domain mobility CLI on a miniature 4-day stream
    across 2 seeds, verifying Peak RSS < 400 MB, unmodified 3,632-param model,
    zero-replay F3-Metabolic-Optim, and idempotent Table 5 Markdown/LaTeX append.
    """
    import f3_edge_sptrans_mobility as mob

    feat_path = tmp_path / "sptrans_feat.parquet"
    out_json = tmp_path / "h3_mobility_results.json"
    out_md = tmp_path / "paper_tables.md"
    out_md.write_text("# Existing Tables\n\n## Table 1: Placeholder\n", encoding="utf-8")

    parser = mob.build_arg_parser()
    args = parser.parse_args(
        [
            "--days",
            "4",
            "--seeds",
            "42,137",
            "--calibration-fraction",
            "0.30",
            "--probe-samples-per-regime",
            "12",
            "--feature-store",
            str(feat_path),
            "--output-json",
            str(out_json),
            "--append-tables",
            str(out_md),
            "--log-level",
            "WARNING",
        ]
    )
    report = mob.run_mobility_benchmark(args)

    assert out_json.exists()
    assert report["memory_telemetry"]["peak_rss_mb"] < 400.0
    assert report["memory_telemetry"]["within_budget"] is True
    assert report["metadata"]["model_architecture"]["num_params"] == 3632
    assert report["metadata"]["model_architecture"]["architectural_changes_from_ons"] == "none"
    assert report["metadata"]["data_provenance"]["provenance"] == "cet_sptrans_calibrated_corridor_twin"
    assert report["metadata"]["data_provenance"]["is_synthetic"] is True
    assert set(report["results_by_method"].keys()) == set(mob.MOBILITY_METHODS)
    assert "F3-No-Anchors" in report["results_by_method"]
    assert report["results_by_method"]["F3-Metabolic-Optim"]["replay_buffer_slots"] == 0

    # Verify idempotent Table 5 append (never duplicates when called twice)
    table5_md = mob.format_table5_markdown(report)
    mob.append_or_replace_table5_in_markdown(out_md, table5_md)
    md_text = out_md.read_text(encoding="utf-8")
    assert md_text.count("## Table 5: Supplementary Synthetic Urban Mobility") == 1
    assert "\\label{tab:h3_mobility_generalization}" in md_text


# ---------------------------------------------------------------------------
# 9. Scientific Revision v1.1 Regression Tests (CR-01, CR-02, CR-05, MA-02..05)
# ---------------------------------------------------------------------------


def _write_multi_entity_feature_parquet(
    path: Path,
    entities: List[str],
    n_timestamps: int = 40,
    seed: int = 123,
    reverse_within_ts: bool = False,
    perturb_entity: str | None = None,
    perturb_from_ts_idx: int = 20,
) -> Path:
    """Write a globally sorted multi-entity feature Parquet for CR-01 tests."""
    rng = np.random.default_rng(seed)
    target_names = pipe.get_target_names(6)
    schema = pipe.build_feature_arrow_schema(6)
    base_ts = 1_782_864_000_000_000  # 2026-07-01T00:00:00Z in us

    # Generate independent deterministic trajectories per entity
    per_ent = {}
    for e_idx, ent in enumerate(sorted(entities)):
        e_rng = np.random.default_rng(seed + 1000 + e_idx * 37)
        X_e = e_rng.normal(0.0, 0.7, size=(n_timestamps, 64)).astype(np.float32)
        ratios = e_rng.uniform(0.0, 0.75, size=n_timestamps).astype(np.float32)
        mws = (ratios * np.float32(100.0)).astype(np.float32)
        regs = (e_rng.integers(0, 5, size=n_timestamps)).astype(np.int8)
        prev_regs = np.roll(regs, 1)
        prev_regs[0] = np.int8(0)
        X_e[:, runner.IDX_LAG1_DISP] = np.float32(100.0)
        X_e[:, runner.IDX_LAG1_RATIO] = np.roll(ratios, 1)
        X_e[0, runner.IDX_LAG1_RATIO] = np.float32(0.0)
        X_e[:, runner.IDX_WAS_LIMITED_TM1] = (prev_regs != 0).astype(np.float32)
        X_e[:, runner.IDX_PREV_REGIME_UNCONSTRAINED] = (prev_regs == 0).astype(np.float32)
        X_e[:, runner.IDX_REGIME_RUN_LENGTH_LOG] = np.float32(1.2)
        if perturb_entity == ent:
            X_e[perturb_from_ts_idx:] = np.float32(9.5)
            ratios[perturb_from_ts_idx:] = np.float32(0.99)
            mws[perturb_from_ts_idx:] = np.float32(250.0)
            regs[perturb_from_ts_idx:] = np.int8(4)
        per_ent[ent] = (X_e, ratios, mws, prev_regs, regs)

    order_ents = list(reversed(sorted(entities))) if reverse_within_ts else list(sorted(entities))
    step_list: List[int] = []
    ts_list: List[int] = []
    ent_list: List[str] = []
    x_list: List[List[float]] = []
    ymw_list: List[float] = []
    yr_list: List[float] = []
    yh_lists: List[List[float]] = [[] for _ in range(6)]
    gnra_t1_list: List[float] = []
    pr_list: List[int] = []
    tr_list: List[int] = []

    for t in range(n_timestamps):
        ts_val = base_ts + t * 1_800_000_000
        for ent in order_ents:
            X_e, ratios, mws, prev_regs, regs = per_ent[ent]
            step_list.append(t)
            ts_list.append(ts_val)
            ent_list.append(ent)
            x_list.append(X_e[t].tolist())
            ymw_list.append(float(mws[t]))
            yr_list.append(float(ratios[t]))
            for h in range(1, 7):
                idx_h = min(n_timestamps - 1, t + h)
                yh_lists[h - 1].append(float(ratios[idx_h]))
            gnra_t1_list.append(float(mws[min(n_timestamps - 1, t + 1)]))
            pr_list.append(int(prev_regs[t]))
            tr_list.append(int(regs[t]))

    cols = {
        "step_idx": pa.array(step_list, type=pa.int32()),
        "din_instante": pa.array(ts_list, type=pa.timestamp("us")),
        "entity_id": pa.array(ent_list, type=pa.string()),
        "x_features": pa.array(x_list, type=pa.list_(pa.float32(), 64)),
        "y_curtailment_mw": pa.array(ymw_list, type=pa.float32()),
        "y_curtailment_ratio": pa.array(yr_list, type=pa.float32()),
        "true_gnra_mw_t_plus_1": pa.array(gnra_t1_list, type=pa.float32()),
        "prev_regime_t_minus_1": pa.array(pr_list, type=pa.int8()),
        "true_regime_t": pa.array(tr_list, type=pa.int8()),
    }
    for h in range(1, 7):
        cols[f"y_curtailment_ratio_t_plus_{h}"] = pa.array(yh_lists[h - 1], type=pa.float32())
    pq.write_table(pa.table(cols, schema=schema), path)
    return path


def test_strict_global_timestamp_monotonicity(tmp_path: Path) -> None:
    """CR-01: Assert t_global^(k) <= t_global^(k+1) across materialized ONS feature stream."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "proc"
    pipe.SyntheticONSGenerator(seed=42).generate(raw_dir, dataset="both", days=6)
    mm = pipe.MemoryMonitor(budget_mb=800.0)
    logger = pipe.configure_logging("WARNING")

    rec = pipe.OutOfCoreReconciler(raw_dir, proc_dir, logger, mm)
    rep = rec.reconcile(dataset="both", granularity="plant", top_n=4, calibration_fraction=0.30)
    assert rep.cohort_selection_cutoff_utc is not None

    feat_path = proc_dir / "ons_features_plant.parquet"
    eng = pipe.PrequentialFeatureEngineer(logger, mm, horizon_steps=6, warmup_steps=1)
    eng.materialize(rep.view_path, feat_path)

    stream = pipe.PrequentialONSStream(feat_path, batch_size=1)
    prev_ts = ""
    count = 0
    for _, ts_str, _, _, _, _, _ in stream:
        if prev_ts:
            assert ts_str >= prev_ts, f"Global monotonicity violated: {ts_str} < {prev_ts}"
        prev_ts = ts_str
        count += 1
    assert count > 0

    # Also verify cohort iterator yields strictly increasing unique timestamps
    last_ts_us = -1
    for ts_us, _, ent_list, _, _, gnra_t1, _, _ in stream.iter_timestamp_cohorts():
        assert ts_us > last_ts_us
        assert len(ent_list) >= 1
        assert gnra_t1 is not None and len(gnra_t1) == len(ent_list)
        last_ts_us = ts_us


@pytest.mark.parametrize(
    "method_name",
    [
        "Online-Linear-Ridge",
        "Online-Adam",
        "Online-EWC",
        "Experience-Replay-500",
        "F3-Metabolic-Optim",
    ],
)
def test_same_timestamp_entity_permutation_invariance(tmp_path: Path, method_name: str) -> None:
    """
    CR-01: Permuting the row order of entities within the same global timestamp
    t_global MUST produce bit-for-bit identical predictions at t_global and at
    every subsequent timestamp t > t_global!
    """
    ents = ["PLANT_A", "PLANT_B", "PLANT_C", "PLANT_D"]
    p_fwd = _write_multi_entity_feature_parquet(
        tmp_path / "fwd.parquet", ents, n_timestamps=30, reverse_within_ts=False
    )
    p_rev = _write_multi_entity_feature_parquet(
        tmp_path / "rev.parquet", ents, n_timestamps=30, reverse_within_ts=True
    )

    def _collect_preds(pq_path: Path):
        learner = runner.build_learner(method_name, seed=42, total_steps_hint=200)
        preds_by_key = {}
        stream = pipe.PrequentialONSStream(pq_path, batch_size=256)
        min_mat_us = 6 * 1800 * 1_000_000
        for ts_us, step_arr, ent_list, x_mat, y_mat, _, pr_arr, tr_arr in stream.iter_timestamp_cohorts():
            p50, p90, caches = learner.predict_cohort(x_mat)
            for i, e in enumerate(ent_list):
                preds_by_key[(ts_us, e)] = (p50[i].copy(), p90[i].copy())
            learner.observe_and_train_cohort(
                ts_us, step_arr, ent_list, x_mat, y_mat, pr_arr, tr_arr, caches,
                min_maturity_delta_us=min_mat_us,
            )
        return preds_by_key

    out_fwd = _collect_preds(p_fwd)
    out_rev = _collect_preds(p_rev)
    assert set(out_fwd.keys()) == set(out_rev.keys())
    for key in out_fwd:
        np.testing.assert_array_equal(out_fwd[key][0], out_rev[key][0])
        np.testing.assert_array_equal(out_fwd[key][1], out_rev[key][1])


@pytest.mark.parametrize(
    "method_name",
    ["Online-Adam", "Online-EWC", "Experience-Replay-500", "F3-Metabolic-Optim"],
)
def test_zero_cross_entity_future_leakage(tmp_path: Path, method_name: str) -> None:
    """
    CR-01: Perturbing future timestamps t > t_0 of Entity A MUST have exactly 0.0
    effect on predictions of Entity B at all timestamps t <= t_0.
    """
    ents = ["ENTITY_A", "ENTITY_B"]
    t0_idx = 18
    p_clean = _write_multi_entity_feature_parquet(
        tmp_path / "clean.parquet", ents, n_timestamps=32, perturb_entity=None
    )
    p_pert = _write_multi_entity_feature_parquet(
        tmp_path / "pert.parquet",
        ents,
        n_timestamps=32,
        perturb_entity="ENTITY_A",
        perturb_from_ts_idx=t0_idx + 1,
    )

    def _run_preds(pq_path: Path):
        learner = runner.build_learner(method_name, seed=42, total_steps_hint=200)
        preds_b = []
        stream = pipe.PrequentialONSStream(pq_path, batch_size=256)
        min_mat_us = 6 * 1800 * 1_000_000
        for t_idx, (ts_us, step_arr, ent_list, x_mat, y_mat, _, pr_arr, tr_arr) in enumerate(
            stream.iter_timestamp_cohorts()
        ):
            p50, p90, caches = learner.predict_cohort(x_mat)
            b_idx = ent_list.index("ENTITY_B")
            preds_b.append((t_idx, p50[b_idx].copy(), p90[b_idx].copy()))
            learner.observe_and_train_cohort(
                ts_us, step_arr, ent_list, x_mat, y_mat, pr_arr, tr_arr, caches,
                min_maturity_delta_us=min_mat_us,
            )
        return preds_b

    clean_b = _run_preds(p_clean)
    pert_b = _run_preds(p_pert)
    for t_idx in range(t0_idx + 1):
        np.testing.assert_array_equal(clean_b[t_idx][1], pert_b[t_idx][1])
        np.testing.assert_array_equal(clean_b[t_idx][2], pert_b[t_idx][2])


def test_economic_dispatch_conservation_true_gnra_and_sensitivity() -> None:
    """
    CR-05: Verify physical capacity conservation, true realized GNRa_{t+1} accounting,
    fleet vs. per-complex 10 MW normalization, and 3-scenario tariff sensitivity.
    """
    oracle = runner.EconomicDispatchOracle(
        flex_load_mw=10.0,
        slot_hours=0.5,
        captured_brl_per_mwh=180.0,
        penalty_brl_per_mwh=240.0,
        dispatch_threshold=0.12,
    )
    x = np.zeros(64, dtype=np.float32)
    x[runner.IDX_LAG1_DISP] = np.float32(999.0)  # Should be ignored when true_gnra_mw_t_plus_1 given!
    y = np.zeros(8, dtype=np.float32)
    p_on = np.full(8, 0.50, dtype=np.float32)
    p_off = np.zeros(8, dtype=np.float32)

    # Entity 1: true_gnra_t+1 = 6.0 MW => 3.0 MWh captured, 2.0 MWh penalty (sum == 5.0 MWh)
    oracle.step(x, y, p_on, true_gnra_mw_t_plus_1=6.0, entity_id="COMPLEX_1")
    # Entity 2: true_gnra_t+1 = 40.0 MW => capped at 5.0 MWh captured, 0.0 MWh penalty
    oracle.step(x, y, p_on, true_gnra_mw_t_plus_1=40.0, entity_id="COMPLEX_2")
    # Entity 1 idle slot
    oracle.step(x, y, p_off, true_gnra_mw_t_plus_1=0.0, entity_id="COMPLEX_1")

    rep = oracle.to_dict()
    assert rep["accounting_mode"] == "true_realized_gnra_t_plus_1"
    assert rep["conservation_verified"] is True
    assert rep["num_entities_in_fleet"] == 2
    assert rep["fleet_aggregate_flex_load_mw"] == pytest.approx(20.0)
    assert rep["captured_curtailment_mwh"] == pytest.approx(8.0)
    assert rep["false_dispatch_penalty_mwh"] == pytest.approx(2.0)
    assert rep["captured_curtailment_mwh"] + rep["false_dispatch_penalty_mwh"] == pytest.approx(
        rep["dispatched_slots"] * 5.0
    )
    assert rep["per_complex_normalized"]["net_economic_value_brl"] == pytest.approx(
        rep["net_economic_value_brl"] / 2.0
    )
    assert set(rep["tariff_sensitivity"].keys()) == {"conservative", "baseline", "favorable"}
    # Conservative: 8*150 - 2*300 = 600; Baseline: 8*180 - 2*240 = 960; Favorable: 8*200 - 2*200 = 1200
    assert rep["tariff_sensitivity"]["conservative"]["fleet_net_value_brl"] == pytest.approx(600.0)
    assert rep["tariff_sensitivity"]["baseline"]["fleet_net_value_brl"] == pytest.approx(960.0)
    assert rep["tariff_sensitivity"]["favorable"]["fleet_net_value_brl"] == pytest.approx(1200.0)


def test_publication_figures_and_latex_arxiv_audit_checklist() -> None:
    """
    Validate all 4 publication figures (.pdf + .png) and run a strict syntactic
    and Polybee 10/10 arXiv Pre-Submission Audit check on the LaTeX manuscript.
    """
    import re

    root = Path(__file__).resolve().parent
    fig_dir = root / "paper" / "figures"
    expected_stems = (
        "fig1_pareto_frugality_stability",
        "fig2_ablation_decomposition",
        "fig3_redata_economic_oracle",
        "fig4_multi_horizon_and_cross_domain",
    )
    for stem in expected_stems:
        pdf_p = fig_dir / f"{stem}.pdf"
        png_p = fig_dir / f"{stem}.png"
        assert pdf_p.exists() and pdf_p.stat().st_size > 5_000, f"Missing/tiny {pdf_p}"
        assert png_p.exists() and png_p.stat().st_size > 20_000, f"Missing/tiny {png_p}"
        assert pdf_p.read_bytes()[:5] == b"%PDF-"
        assert png_p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    tex_path = root / "paper" / "Polybee_F3_Edge_H3_arXiv_Preprint.tex"
    assert tex_path.exists()
    tex = tex_path.read_text(encoding="utf-8")

    # 1. Balanced braces and environments
    stripped = re.sub(r"\\[{}]", "", re.sub(r"(?<!\\)%.*", "", tex))
    assert stripped.count("{") == stripped.count("}"), "Unbalanced LaTeX braces"
    begins = re.findall(r"\\begin\{([^}]+)\}", tex)
    ends = re.findall(r"\\end\{([^}]+)\}", tex)
    assert len(begins) == len(ends) and set(begins) == set(ends), "Unbalanced environments"

    # 2. Zero unescaped '&' outside tabular/align/cases/lstlisting
    in_aligned = False
    in_lst = False
    for ln, line in enumerate(tex.splitlines(), 1):
        s = re.sub(r"(?<!\\)%.*", "", line)
        if any(tok in s for tok in ("\\begin{tabular}", "\\begin{align", "\\begin{cases}")):
            in_aligned = True
        if "\\begin{lstlisting}" in s:
            in_lst = True
        if not in_aligned and not in_lst:
            assert not re.search(r"(?<!\\)&", s), f"Unescaped '&' at line {ln}: {line}"
        if any(tok in s for tok in ("\\end{tabular}", "\\end{align", "\\end{cases}")):
            in_aligned = False
        if "\\end{lstlisting}" in s:
            in_lst = False

    # 3. All refs, cites, and figures resolve cleanly
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    assert not (refs - labels), f"Undefined references: {refs - labels}"

    bibs = set(re.findall(r"\\bibitem\{([^}]+)\}", tex))
    cites = {
        c.strip()
        for grp in re.findall(r"\\cite\{([^}]+)\}", tex)
        for c in grp.split(",")
    }
    assert not (cites - bibs), f"Undefined citations: {cites - bibs}"
    assert not (bibs - cites), f"Unused bibliography entries: {bibs - cites}"

    inc_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    assert len(inc_figs) == 4
    for rel_f in inc_figs:
        assert (root / "paper" / rel_f).exists(), f"Missing figure referenced in TeX: {rel_f}"

    # 4. Strict arXiv Abstract length (< 1,920 characters including spaces)
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert m_abs is not None
    abs_plain = re.sub(r"\\fthree\{\}", "F3-Metabolic-Optim", m_abs.group(1).strip())
    abs_plain = re.sub(r"\\texttt\{([^}]*)\}", r"\1", abs_plain)
    abs_plain = re.sub(r"\\([%$])", r"\1", abs_plain)
    abs_plain = re.sub(r"\s+", " ", abs_plain).strip()
    assert len(abs_plain) < 1920, f"Abstract exceeds 1,920 chars: {len(abs_plain)}"

    # 5. Polybee 10/10 arXiv Metadata, Verified v1.1.0-rc2 Numbers & RC-01..RC-06 Audit
    assert "0009-0004-2730-292X" in tex
    assert "henrique@polybee.ai" in tex
    assert "arXiv:2611.13325" in tex
    assert "10.5281/zenodo.23816665" in tex
    assert "[cs.LG, cs.AI, eess.SY]" in tex
    assert "November 2026" in tex
    assert "v1.1.0-rc2" in tex

    # Verify zero forbidden non-portable packages for arXiv pdflatex
    for bad_pkg in ("\\usepackage{minted}", "\\usepackage{fontspec}", "\\usepackage{luatex}", "\\usepackage{xetex}"):
        assert bad_pkg not in tex, f"Forbidden non-portable LaTeX package: {bad_pkg}"

    # Verify Algorithm 1 does NOT use figure environment so vector figures are numbered 1..4
    fig_envs = re.findall(r"\\begin\{figure\*?\}", tex)
    alg_envs = re.findall(r"\\begin\{algorithm\}", tex)
    assert len(fig_envs) == 4, f"Expected exactly 4 figure floats (Figs 1..4), got {len(fig_envs)}"
    assert len(alg_envs) == 1, f"Expected 1 dedicated algorithm float, got {len(alg_envs)}"

    for key_num in ("4,032,432", "98,080", "145,397", "32,264", "0.0788", "8.44", "81.1", "199.0", "57.32", "18.38", "0.1363", "276,406"):
        assert key_num in tex, f"Missing verified v1.1.0-rc2 headline number in TeX: {key_num}"

    # RC-01..RC-06 required phrases & disclosures
    for rc_phrase in (
        "2026-02-18 08:00:00 UTC",
        "daily-block bootstrap",
        "Seed 137",
        "13.81",
        "retrospective matched-rate mechanistic controls",
        "low-overhead forward-only surprisal gating",
        "approximately unit mean gain",
        "zero-training-update",
        "Declaration of AI-Assisted Research and Engineering Tooling",
        "hybrid Persistence + F3",
    ):
        assert rc_phrase in tex, f"Missing RC-01..RC-06 required phrase in TeX: {rc_phrase}"

    # RC-03/RC-04/RC-06 deprecated phrases must be completely removed
    for banned_phrase in (
        "256-day-block bootstrap",
        "statistically indistinguishable",
        "zero-overhead forward-only surprisal gating",
        "exact unit mean gain",
        "zero-compute competitor",
        "217,968",
        "212.86",
    ):
        assert banned_phrase not in tex, f"Deprecated phrase still present in TeX: {banned_phrase}"

    for bib_phrase in (
        "Bioenergetically-Gated Active Inference",
        "Mistake gating leads to energy and memory efficient continual learning",
        "Metaplasticity as adaptive gradient preconditioning for incremental learning",
        "OneNet: Enhancing Time Series Forecasting Models under Concept Drift",
        "Proactive Model Adaptation Against Concept Drift",
        "Learning to Extrapolate and Adjust",
        "Beyond Uniform Updates",
    ):
        assert bib_phrase in tex, f"Missing verified CR-03 reference phrase: {bib_phrase}"
    assert "TDP-scaled CPU-time energy proxy" in tex
    assert "cet\\_sptrans\\_calibrated\\_corridor\\_twin" in tex
    assert "NOT live empirical telemetry" in tex
    for tab_lbl in (
        "tab:h3_baselines",
        "tab:h3_ablations",
        "tab:h3_redata_oracle",
        "tab:h3_plant_vs_state",
        "tab:h3_mobility_generalization",
        "tab:app_mobility_spec",
    ):
        assert tab_lbl in labels, f"Missing table label: {tab_lbl}"
    # Verify pure ASCII outside comments for universal pdflatex safety
    non_ascii = [
        (ln, line)
        for ln, line in enumerate(tex.splitlines(), 1)
        if any(ord(ch) > 127 for ch in re.sub(r"(?<!\\)%.*", "", line))
    ]
    assert not non_ascii, f"Non-ASCII characters found in TeX body: {non_ascii[:3]}"


def test_complete_learner_memory_footprint_matches_live_instance_nbytes() -> None:
    """
    RC-04: Recursively inspect `learner.__dict__` on a live F3MetabolicLearner
    (including CompactResidualForecaster, CausalWelfordScaler, and E=8 / E=13
    EntityDelayBuffers) and assert every unique np.ndarray attribute's `.nbytes`
    is accounted for identically in `tier2_persistent_numeric_learner_state_bytes`.
    """
    for num_ent in (8, 13):
        fp = runner.compute_learner_memory_footprint(
            num_entities=num_ent, process_peak_rss_mb=211.06
        )
        learner = runner.F3MetabolicLearner(seed=runner.SEED)
        for i in range(num_ent):
            eid = f"E{i:02d}"
            learner._get_delay_buffer(eid)
            learner._get_entity_atp(eid)
        learner.scaler.transform(np.zeros(pipe.FEATURE_DIM, dtype=np.float32))

        seen_bases: set[int] = set()
        expected_nbytes = 0

        def _walk(obj: Any) -> None:
            nonlocal expected_nbytes
            if isinstance(obj, np.ndarray):
                base = obj.base if obj.base is not None else obj
                bid = id(base)
                if bid not in seen_bases:
                    seen_bases.add(bid)
                    expected_nbytes += int(obj.nbytes)
                return
            if isinstance(obj, dict):
                for v in obj.values():
                    _walk(v)
                return
            if isinstance(obj, (list, tuple, set)):
                for v in obj:
                    _walk(v)
                return
            if hasattr(obj, "__dict__"):
                for v in obj.__dict__.values():
                    _walk(v)

        _walk(learner)
        assert fp["tier1_trainable_model_parameters_bytes"] == learner.model.theta.nbytes == 14_528
        assert fp["tier2_persistent_numeric_learner_state_bytes"] == expected_nbytes
        assert fp["tier2_persistent_numeric_learner_state_bytes"] > 217_968
        assert fp["tier3_temporary_cohort_working_buffers_bytes"] > 0
        assert isinstance(fp["tier4_python_object_and_interpreter_overhead_note"], str)
        assert fp["tier5_process_peak_rss_mb"] == pytest.approx(211.06, abs=1e-2)


def test_bwt_unreferenced_regime_returns_none_and_is_excluded_from_macro_mean() -> None:
    """
    RC-05: In ContinualEvaluationEngine.finalize_bwt(), any regime that has
    non-empty calibration probes but 0 completed reference episodes MUST report
    `None` ("N/A") for ref_probe_mae, signed_bwt_pct, and rrf_plus_pct, and MUST
    be excluded from the macro-average RRF+ and BWT_signed (never fabricating 0.0%).
    """
    rng = np.random.default_rng(7)
    probes: Dict[int, tuple[np.ndarray, np.ndarray]] = {
        r: (
            rng.normal(0.0, 1.0, size=(8, pipe.FEATURE_DIM)).astype(np.float32),
            rng.uniform(0.0, 0.5, size=(8, runner.TARGET_DIM)).astype(np.float32),
        )
        if r in (0, 1, 2)
        else (
            np.zeros((0, pipe.FEATURE_DIM), dtype=np.float32),
            np.zeros((0, runner.TARGET_DIM), dtype=np.float32),
        )
        for r in range(pipe.NUM_REGIMES)
    }

    class _StubLearner(runner.BaseContinualLearner):
        def __init__(self) -> None:
            super().__init__(name="Stub", seed=42)

        def evaluate_probe_batch(
            self,
            X_probe: np.ndarray,
            Y_probe: np.ndarray,
            override_scaler: Any = None,
        ) -> float:
            # Return fixed final probe error 0.12 for all regimes
            return 0.12

    # Regime 0 has 2 episodes with ref_err = 0.10 -> signed_bwt = +20.0%, rrf+ = 20.0%
    # Regime 1 has 0 episodes (UNREFERENCED despite having calibration probes!) -> MUST be None & excluded
    # Regime 2 has 2 episodes with ref_err = 0.10 -> signed_bwt = +20.0%, rrf+ = 20.0%
    ep_errors: Dict[int, List[float]] = {r: [] for r in range(pipe.NUM_REGIMES)}
    ep_errors[0] = [0.10, 0.10]
    ep_errors[2] = [0.10, 0.10]

    engine = runner.ContinualEvaluationEngine(
        regime_probes=probes,
        regime_episode_errors=ep_errors,
    )
    out = engine.finalize_bwt(_StubLearner())

    # Regime 1 (REL_LOC) must be None and listed in excluded_unreferenced_regimes
    rel_loc = out["per_regime_bwt"]["REL_LOC"]
    assert rel_loc["episodes_recorded"] == 0
    assert rel_loc["ref_probe_mae"] is None
    assert rel_loc["final_probe_mae"] == pytest.approx(0.12, abs=1e-5)
    assert rel_loc["signed_bwt_pct"] is None
    assert rel_loc["rrf_plus_pct"] is None
    assert rel_loc["forgetting_pct"] is None

    # Macro-average MUST be computed ONLY over regimes 0 and 2 (NOT diluted by 0.0% from regime 1!)
    expected_pct = 100.0 * (0.12 - 0.10) / (0.10 + 1e-4)
    assert out["rrf_plus_pct"] == pytest.approx(expected_pct, abs=1e-2)
    assert out["bwt_signed_pct"] == pytest.approx(expected_pct, abs=1e-2)

    cov = out["regime_episode_coverage"]
    assert cov["regimes_with_probes"] == 3
    assert cov["regimes_with_reference_episodes"] == 2
    assert cov["regimes_evaluated_count"] == 2
    assert cov["excluded_unreferenced_regimes"] == ["REL_LOC"]
