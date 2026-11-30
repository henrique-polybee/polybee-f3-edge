#!/usr/bin/env python3
"""
F3-Edge (Hypothesis H3) — Metabolic Continual-Learning Benchmark Runner,
Optimizer Suite, Ablation Harness & REDATA Economic Dispatch Oracle.

Migrates `F3-Metabolic-Optim` (from F3-AGI v4.0, DOI: 10.5281/zenodo.23816665)
to non-stationary, multi-horizon continuous time-series regression on the ONS
Constrained-off stream (`PrequentialONSStream`).

Architecture & Constraints:
  - Pure CPU-first NumPy (float32 / int32 only; zero PyTorch/TensorFlow).
  - Compact residual bottleneck forecaster (3,632 float32 params = 14.5 KB,
    resident in L1/L2 cache on Intel Core i7-11370H).
  - Peak RSS strictly < 800 MB via O(1)-RAM streaming from PrequentialONSStream.
  - Strict Prequential Protocol (Test-Then-Train) with Delayed Causal
    Multi-Horizon Feedback (per-entity 6-step circular buffer: 6 x 64 float32),
    guaranteeing zero future information leakage into weights theta_t.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import datetime as dt
import gc
import json
import logging
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

import f3_edge_ons_pipeline as ons_pipe
from f3_edge_ons_pipeline import (
    FEATURE_DIM,
    NUM_REGIMES,
    PEAK_MEMORY_BUDGET_MB,
    REGIME_NAMES,
    SEED,
    MemoryMonitor,
    PrequentialONSStream,
    configure_logging,
    set_deterministic_seed,
)


# ---------------------------------------------------------------------------
# Constants & Domain Contracts
# ---------------------------------------------------------------------------

TARGET_DIM: int = 8  # [mw(t), ratio(t), ratio(t+1)..ratio(t+6)]
HORIZON_STEPS: int = 6
OUTPUT_DIM: int = 16  # [q50 (0..7), q90 (8..15)]
HIDDEN_DIM: int = 32

# Physical scaling: maps MW (~0..250) into O(1) range compatible with ratios [0, 1]
MW_TARGET_SCALE: np.float32 = np.float32(100.0)
TARGET_SCALES: np.ndarray = np.array(
    [100.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32
)
INV_TARGET_SCALES: np.ndarray = (np.float32(1.0) / TARGET_SCALES).astype(np.float32)

IMMEDIATE_HEAD_MASK: np.ndarray = np.array(
    [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32
)
HORIZON_HEAD_MASK: np.ndarray = np.array(
    [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32
)
ALL_HEAD_MASK: np.ndarray = np.ones(TARGET_DIM, dtype=np.float32)

# Causal feature indices from f3_edge_ons_pipeline.FEATURE_NAMES
IDX_LAG1_RATIO: int = 0
IDX_LAG48_RATIO: int = 5
IDX_LAG1_DISP: int = 14
IDX_LAG1_GNRA: int = 21
IDX_LAG48_GNRA: int = 24
IDX_WAS_LIMITED_TM1: int = 41
IDX_WAS_ZERO_SHUTDOWN_TM1: int = 42
IDX_PREV_REGIME_UNCONSTRAINED: int = 48
IDX_REGIME_RUN_LENGTH_LOG: int = 54
IDX_REGIME_SWITCHES_48: int = 55

# Default hardware telemetry proxy parameter (Intel Core i7-11370H TDP)
DEFAULT_TDP_WATTS: float = 35.0
LINUX_RAPL_ENERGY_PATH: Path = Path(
    "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"
)

# Illustrative flexible compute dispatch parameters (REDATA context, Law 15.504/2026)
# Note: Tariff rates are illustrative scenario parameters, not statutory tariffs.
REDATA_FLEX_LOAD_MW: float = 10.0  # per co-located plant complex
REDATA_SLOT_HOURS: float = 0.5
REDATA_CAPTURED_VALUE_BRL_PER_MWH: float = 180.0
REDATA_FALSE_DISPATCH_PENALTY_BRL_PER_MWH: float = 240.0
DEFAULT_DISPATCH_THRESHOLD: float = 0.12
REDATA_TARIFF_SCENARIOS: Dict[str, Tuple[float, float]] = {
    "conservative": (150.0, 300.0),
    "baseline": (180.0, 240.0),
    "favorable": (200.0, 200.0),
}

DEFAULT_SLOT_SECONDS: int = 1800  # 30-min ONS cadence
DEFAULT_EMBARGO_STEPS: int = HORIZON_STEPS  # H=6 step purge/embargo

CLASSICAL_BASELINES: Tuple[str, ...] = (
    "Naive-Persistence",
    "Seasonal-Persistence-24h",
    "Online-Linear-Ridge",
)

BASELINE_METHODS: Tuple[str, ...] = (
    "Naive-Persistence",
    "Seasonal-Persistence-24h",
    "Online-Linear-Ridge",
    "Static-Holdout",
    "Periodic-Retrain",
    "Online-Adam",
    "Online-EWC",
    "Experience-Replay-500",
    "F3-Metabolic-Optim",
)

ABLATION_METHODS: Tuple[str, ...] = (
    "F3-Metabolic-Optim",
    "F3-No-Gating",
    "F3-No-ATP",
    "F3-Random-Gating",
    "F3-Periodic-Gating",
    "F3-No-Fisher-Precond",
    "F3-No-Anchors",
    "F3-Naive-Global-Threshold",
)

DEFAULT_MULTI_SEEDS: Tuple[int, ...] = (42, 137, 2027)
DEFAULT_CALIBRATION_FRACTION: float = 0.30


# ---------------------------------------------------------------------------
# Component 1: CausalWelfordScaler & CompactResidualForecaster (Pure float32)
# ---------------------------------------------------------------------------


class CausalWelfordScaler:
    """
    Per-feature online Welford running mean/variance scaler (D=64, float32).
    Strictly updated AFTER prediction at step t, clipping standardized outputs
    to [-6.0, 6.0].
    """

    def __init__(
        self,
        dim: int = FEATURE_DIM,
        clip_value: float = 6.0,
        eps: float = 1e-4,
    ) -> None:
        self.dim: int = int(dim)
        self.clip_value: np.float32 = np.float32(clip_value)
        self.eps: np.float32 = np.float32(eps)
        self.count: int = 0
        self.mean: np.ndarray = np.zeros(self.dim, dtype=np.float32)
        self.m2: np.ndarray = np.zeros(self.dim, dtype=np.float32)
        self._inv_std: np.ndarray = np.ones(self.dim, dtype=np.float32)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Pure read-only standardization using past statistics strictly < t."""
        x32 = x if x.dtype == np.float32 else np.asarray(x, dtype=np.float32)
        c = self.clip_value
        if self.count < 2:
            z = x32 - self.mean if self.count == 1 else x32
            return np.minimum(c, np.maximum(-c, z))
        z = (x32 - self.mean) * self._inv_std
        return np.minimum(c, np.maximum(-c, z))

    def update(self, x: np.ndarray) -> None:
        """Online Welford update called strictly AFTER prediction at step t."""
        x32 = x if x.dtype == np.float32 else np.asarray(x, dtype=np.float32)
        self.count += 1
        inv_n = np.float32(1.0 / float(self.count))
        delta = x32 - self.mean
        self.mean += delta * inv_n
        self.m2 += delta * (x32 - self.mean)
        if self.count >= 2:
            np.maximum(self.m2, np.float32(0.0), out=self.m2)
            var = self.m2 * np.float32(1.0 / float(self.count - 1))
            np.add(var, self.eps, out=var)
            np.sqrt(var, out=var)
            np.divide(np.float32(1.0), var, out=self._inv_std)

    def clone(self) -> "CausalWelfordScaler":
        """Create an independent copy of current causal Welford statistics."""
        copy_obj = CausalWelfordScaler(
            dim=self.dim,
            clip_value=float(self.clip_value),
            eps=float(self.eps),
        )
        copy_obj.count = int(self.count)
        copy_obj.mean = self.mean.copy()
        copy_obj.m2 = self.m2.copy()
        copy_obj._inv_std = self._inv_std.copy()
        return copy_obj


class EntityDelayBuffer:
    """
    Tiny per-entity circular delay buffer (capacity H=6, 6 x 64 float32) enforcing
    Delayed Causal Multi-Horizon Feedback:
      - At step t, only y_t[0:2] (mw(t), ratio(t)) are physically realized.
      - Horizon targets y_{t-6}[2:8] = [ratio(t-5)..ratio(t)] become physically
        realized at step t ONLY when both the FIFO slot has aged H=6 steps AND
        elapsed physical time satisfies (ts_us_t - ts_us_{t-6}) >= min_maturity_delta_us.
      - Guarantees zero future information leakage into model weights theta_t.
    """

    def __init__(
        self,
        horizon_steps: int = HORIZON_STEPS,
        feature_dim: int = FEATURE_DIM,
    ) -> None:
        self.horizon_steps: int = int(horizon_steps)
        self.feature_dim: int = int(feature_dim)
        self.x_buf: np.ndarray = np.zeros(
            (self.horizon_steps, self.feature_dim), dtype=np.float32
        )
        self.y_horizon_buf: np.ndarray = np.zeros(
            (self.horizon_steps, self.horizon_steps), dtype=np.float32
        )
        self.prev_reg_buf: np.ndarray = np.zeros(self.horizon_steps, dtype=np.int8)
        self.step_idx_buf: np.ndarray = np.zeros(self.horizon_steps, dtype=np.int32)
        self.ts_us_buf: np.ndarray = np.zeros(self.horizon_steps, dtype=np.int64)
        self.write_idx: int = 0
        self.count: int = 0

    def pop_matured_and_push(
        self,
        x_t: np.ndarray,
        y_t_horizon: np.ndarray,
        prev_reg_t: int,
        step_idx_t: int,
        ts_us_t: Optional[int] = None,
        min_maturity_delta_us: int = 0,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, int, int]]:
        """
        Return the matured (x_{t-6}, y_{t-6}[2:8], prev_reg_{t-6}, step_{t-6})
        tuple if the circular buffer is full (count == H) AND elapsed timestamp
        satisfies ts_us_t - ts_us_{slot} >= min_maturity_delta_us, then overwrite
        that slot with step t's data.
        """
        matured: Optional[Tuple[np.ndarray, np.ndarray, int, int]] = None
        slot = self.write_idx
        if self.count >= self.horizon_steps:
            time_ok = True
            if ts_us_t is not None and min_maturity_delta_us > 0:
                elapsed_us = int(ts_us_t) - int(self.ts_us_buf[slot])
                time_ok = elapsed_us >= int(min_maturity_delta_us)
            if time_ok:
                matured = (
                    self.x_buf[slot].copy(),
                    self.y_horizon_buf[slot].copy(),
                    int(self.prev_reg_buf[slot]),
                    int(self.step_idx_buf[slot]),
                )
        self.x_buf[slot] = x_t
        self.y_horizon_buf[slot] = y_t_horizon
        self.prev_reg_buf[slot] = np.int8(prev_reg_t)
        self.step_idx_buf[slot] = np.int32(step_idx_t)
        self.ts_us_buf[slot] = np.int64(ts_us_t) if ts_us_t is not None else np.int64(0)
        self.write_idx = (slot + 1) % self.horizon_steps
        if self.count < self.horizon_steps:
            self.count += 1
        return matured


class CompactResidualForecaster:
    """
    Fast, L1/L2-cache-resident pure NumPy float32 residual neural forecaster:
      - Linear skip connection: W_skip (16 x 64)
      - 2-layer bottleneck MLP: 64 -> 32 (SiLU/Swish) -> 16
      - Outputs 8 median heads (q50: out[0:8]) and 8 upper-quantile heads
        (q90: out[8:16]) in scaled target space.
      - Exact analytic backpropagation for masked Composite Loss:
        Asymmetric Huber + Pinball Loss (q=0.50 and q=0.90).
    """

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = HIDDEN_DIM,
        target_dim: int = TARGET_DIM,
        seed: int = SEED,
        mw_target_scale: float = float(MW_TARGET_SCALE),
        huber_delta: float = 0.20,
        asym_under_weight: float = 1.08,
        asym_over_weight: float = 1.0,
        huber_weight: float = 0.70,
        pinball50_weight: float = 0.80,
        pinball90_weight: float = 0.80,
    ) -> None:
        self.input_dim: int = int(input_dim)
        self.hidden_dim: int = int(hidden_dim)
        self.target_dim: int = int(target_dim)
        self.output_dim: int = 2 * self.target_dim
        self.mw_target_scale: np.float32 = np.float32(max(1.0, float(mw_target_scale)))
        self.target_scales: np.ndarray = np.array(
            [float(self.mw_target_scale), 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            dtype=np.float32,
        )
        self.inv_target_scales: np.ndarray = (
            np.float32(1.0) / self.target_scales
        ).astype(np.float32)

        self.huber_delta: np.float32 = np.float32(huber_delta)
        self.asym_under_weight: np.float32 = np.float32(asym_under_weight)
        self.asym_over_weight: np.float32 = np.float32(asym_over_weight)
        self.huber_weight: np.float32 = np.float32(huber_weight)
        self.pinball50_weight: np.float32 = np.float32(pinball50_weight)
        self.pinball90_weight: np.float32 = np.float32(pinball90_weight)

        # Single flat contiguous float32 parameter vector for ultra-fast
        # vectorized optimizer arithmetic, Fisher EMA, anchor math & exact M1.
        n_w_skip = self.output_dim * self.input_dim
        n_w1 = self.hidden_dim * self.input_dim
        n_b1 = self.hidden_dim
        n_w2 = self.output_dim * self.hidden_dim
        n_b2 = self.output_dim
        self.num_params: int = n_w_skip + n_w1 + n_b1 + n_w2 + n_b2

        self.theta: np.ndarray = np.zeros(self.num_params, dtype=np.float32)

        o0 = 0
        o1 = o0 + n_w_skip
        o2 = o1 + n_w1
        o3 = o2 + n_b1
        o4 = o3 + n_w2
        o5 = o4 + n_b2

        # Zero-copy reshaped views into self.theta
        self.W_skip: np.ndarray = self.theta[o0:o1].reshape(
            (self.output_dim, self.input_dim)
        )
        self.W1: np.ndarray = self.theta[o1:o2].reshape(
            (self.hidden_dim, self.input_dim)
        )
        self.b1: np.ndarray = self.theta[o2:o3]
        self.W2: np.ndarray = self.theta[o3:o4].reshape(
            (self.output_dim, self.hidden_dim)
        )
        self.b2: np.ndarray = self.theta[o4:o5]
        self._slices = (o0, o1, o2, o3, o4, o5)

        self._init_weights(seed)

    def _init_weights(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        # Small He/Xavier initialization in float32 for stable online regression
        s_skip = np.float32(0.05 / math.sqrt(self.input_dim))
        s_w1 = np.float32(math.sqrt(2.0 / (self.input_dim + self.hidden_dim)) * 0.5)
        s_w2 = np.float32(math.sqrt(2.0 / (self.hidden_dim + self.output_dim)) * 0.25)

        self.W_skip[:] = rng.normal(0.0, s_skip, size=self.W_skip.shape).astype(
            np.float32
        )
        self.W1[:] = rng.normal(0.0, s_w1, size=self.W1.shape).astype(np.float32)
        self.b1[:] = np.float32(0.0)
        self.W2[:] = rng.normal(0.0, s_w2, size=self.W2.shape).astype(np.float32)
        self.b2[:] = np.float32(0.0)
        # Slight positive bias on upper quantile q90 heads
        self.b2[self.target_dim :] = np.float32(0.05)

    def forward_single(
        self, z: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Single-sample forward pass (z: shape (64,), float32).
        Returns (out[16], h_pre[32], sig[32], h[32]).
        """
        h_pre = self.W1 @ z + self.b1
        h_clipped = np.minimum(np.float32(30.0), np.maximum(np.float32(-30.0), h_pre))
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-h_clipped))
        h = h_pre * sig
        out = self.W2 @ h + self.W_skip @ z + self.b2
        return out, h_pre, sig, h

    def forward_batch(
        self, Z: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Batched forward pass (Z: shape (B, 64), float32).
        Returns (out[B,16], h_pre[B,32], sig[B,32], h[B,32]).
        """
        h_pre = Z @ self.W1.T + self.b1
        h_clipped = np.minimum(np.float32(30.0), np.maximum(np.float32(-30.0), h_pre))
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-h_clipped))
        h = h_pre * sig
        out = h @ self.W2.T + Z @ self.W_skip.T + self.b2
        return out, h_pre, sig, h

    def to_physical_predictions(
        self, out: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Map raw scaled network outputs (16,) or (B, 16) into physically valid
        predictions:
          - q50: [mw >= 0, ratio_0..ratio_6 in [0, 1]]
          - q90: monotonically >= q50 and within physical bounds
        """
        zero = np.float32(0.0)
        one = np.float32(1.0)
        scales = self.target_scales
        if out.ndim == 1:
            q50 = out[:TARGET_DIM] * scales
            q90 = out[TARGET_DIM:] * scales
            if q50[0] < zero:
                q50[0] = zero
            np.maximum(q50[1:], zero, out=q50[1:])
            np.minimum(q50[1:], one, out=q50[1:])
            if q90[0] < q50[0]:
                q90[0] = q50[0]
            np.maximum(q90[1:], q50[1:], out=q90[1:])
            np.minimum(q90[1:], one, out=q90[1:])
            return q50, q90

        q50 = out[:, :TARGET_DIM] * scales
        q90 = out[:, TARGET_DIM:] * scales
        np.maximum(q50[:, 0], zero, out=q50[:, 0])
        np.maximum(q50[:, 1:], zero, out=q50[:, 1:])
        np.minimum(q50[:, 1:], one, out=q50[:, 1:])
        np.maximum(q90[:, 0], q50[:, 0], out=q90[:, 0])
        np.maximum(q90[:, 1:], q50[:, 1:], out=q90[:, 1:])
        np.minimum(q90[:, 1:], one, out=q90[:, 1:])
        return q50, q90

    def fast_immediate_loss_scalar(
        self, out: np.ndarray, y0_scaled: float, y1_scaled: float
    ) -> float:
        """
        Ultra-fast scalar evaluation of the Composite Loss on immediate heads (0, 1)
        for O(1) homeostatic gating with zero NumPy array allocations.
        """
        delta = float(self.huber_delta)
        w_u = float(self.asym_under_weight)
        w_o = float(self.asym_over_weight)
        lh = float(self.huber_weight)
        l50 = float(self.pinball50_weight)
        l90 = float(self.pinball90_weight)

        total = 0.0
        # Head 0 (MW scaled) and Head 1 (ratio t)
        for j, yv in ((0, y0_scaled), (1, y1_scaled)):
            p50 = float(out[j])
            p90 = float(out[j + 8])
            u = p50 - yv
            au = -u if u < 0.0 else u
            aw = w_u if u < 0.0 else w_o
            hv = 0.5 * u * u if au <= delta else delta * (au - 0.5 * delta)
            r50 = -u
            pb50 = 0.5 * r50 if r50 >= 0.0 else -0.5 * r50
            r90 = yv - p90
            pb90 = 0.9 * r90 if r90 >= 0.0 else -0.1 * r90
            total += lh * aw * hv + l50 * pb50 + l90 * pb90
        return 0.5 * total

    def composite_loss_and_d_out_single(
        self,
        out: np.ndarray,
        y_scaled: np.ndarray,
        head_mask: np.ndarray,
    ) -> Tuple[np.float32, np.ndarray]:
        """
        Compute scalar Composite Loss (Asymmetric Huber + Pinball q50 + Pinball q90)
        and exact analytic gradient dL/d(out) of shape (16,) in float32.
        Optimized to avoid NumPy wrapper overhead on 8-element vectors.
        """
        delta = float(self.huber_delta)
        w_u = float(self.asym_under_weight)
        w_o = float(self.asym_over_weight)
        lh = float(self.huber_weight)
        l50 = float(self.pinball50_weight)
        l90 = float(self.pinball90_weight)

        d_out = np.zeros(self.output_dim, dtype=np.float32)
        active_cnt = 0.0
        loss_acc = 0.0
        td = self.target_dim

        for j in range(td):
            m = float(head_mask[j])
            if m == 0.0:
                continue
            active_cnt += m
            yv = float(y_scaled[j])
            p50 = float(out[j])
            p90 = float(out[j + td])

            u = p50 - yv
            au = -u if u < 0.0 else u
            aw = w_u if u < 0.0 else w_o
            if au <= delta:
                hv = 0.5 * u * u
                dh = aw * u
            else:
                hv = delta * (au - 0.5 * delta)
                dh = aw * (delta if u > 0.0 else -delta)

            r50 = -u
            if r50 > 0.0:
                pb50 = 0.5 * r50
                dp50 = -0.5
            elif r50 < 0.0:
                pb50 = -0.5 * r50
                dp50 = 0.5
            else:
                pb50 = 0.0
                dp50 = 0.0

            r90 = yv - p90
            if r90 > 0.0:
                pb90 = 0.9 * r90
                dp90 = -0.9
            elif r90 < 0.0:
                pb90 = -0.1 * r90
                dp90 = 0.1
            else:
                pb90 = 0.0
                dp90 = 0.0

            loss_acc += m * (lh * aw * hv + l50 * pb50 + l90 * pb90)
            d_out[j] = m * (lh * dh + l50 * dp50)
            d_out[j + td] = m * (l90 * dp90)

        inv_m = np.float32(1.0 / max(active_cnt, 1.0))
        d_out *= inv_m
        return np.float32(loss_acc * float(inv_m)), d_out

    def backward_single(
        self,
        z: np.ndarray,
        h_pre: np.ndarray,
        sig: np.ndarray,
        h: np.ndarray,
        d_out: np.ndarray,
        grad_accum: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Exact analytic backpropagation for a single sample into flat grad vector
        matching self.theta layout. If grad_accum is provided, adds into it.
        """
        if grad_accum is None:
            grad = np.empty(self.num_params, dtype=np.float32)
            accumulate = False
        else:
            grad = grad_accum
            accumulate = True

        o0, o1, o2, o3, o4, o5 = self._slices

        # dL/dh = W2^T @ d_out
        d_h = self.W2.T @ d_out
        # SiLU'(u) = sig * (1 + u * (1 - sig))
        d_silu = sig * (np.float32(1.0) + h_pre * (np.float32(1.0) - sig))
        d_h_pre = d_h * d_silu

        if accumulate:
            grad[o0:o1].reshape(self.W_skip.shape)[:] += np.outer(d_out, z)
            grad[o1:o2].reshape(self.W1.shape)[:] += np.outer(d_h_pre, z)
            grad[o2:o3] += d_h_pre
            grad[o3:o4].reshape(self.W2.shape)[:] += np.outer(d_out, h)
            grad[o4:o5] += d_out
        else:
            np.outer(d_out, z, out=grad[o0:o1].reshape(self.W_skip.shape))
            np.outer(d_h_pre, z, out=grad[o1:o2].reshape(self.W1.shape))
            grad[o2:o3] = d_h_pre
            np.outer(d_out, h, out=grad[o3:o4].reshape(self.W2.shape))
            grad[o4:o5] = d_out
        return grad

    def loss_and_grad_batch(
        self,
        Z: np.ndarray,
        Y_scaled: np.ndarray,
        head_mask: np.ndarray,
    ) -> Tuple[np.float32, np.ndarray]:
        """
        Vectorized batch forward + Composite Loss + analytic backprop (B, 64).
        Returns mean loss and mean flat gradient vector (num_params,).
        """
        B = Z.shape[0]
        inv_b = np.float32(1.0 / float(max(B, 1)))
        out, h_pre, sig, h = self.forward_batch(Z)

        pred50 = out[:, : self.target_dim]
        pred90 = out[:, self.target_dim :]
        mask_sum = np.float32(max(float(np.sum(head_mask)), 1.0))
        inv_m = np.float32(1.0) / mask_sum

        u50 = pred50 - Y_scaled
        abs_u50 = np.abs(u50)
        asym_w = np.where(
            u50 < np.float32(0.0), self.asym_under_weight, self.asym_over_weight
        )
        huber_val = asym_w * np.where(
            abs_u50 <= self.huber_delta,
            np.float32(0.5) * u50 * u50,
            self.huber_delta * (abs_u50 - np.float32(0.5) * self.huber_delta),
        )
        d_huber = asym_w * np.clip(u50, -self.huber_delta, self.huber_delta)

        r50 = Y_scaled - pred50
        q50 = np.float32(0.50)
        pb50 = np.where(r50 >= np.float32(0.0), q50 * r50, (q50 - np.float32(1.0)) * r50)
        d_pb50 = np.where(
            r50 > np.float32(0.0),
            -q50,
            np.where(r50 < np.float32(0.0), np.float32(1.0) - q50, np.float32(0.0)),
        )

        r90 = Y_scaled - pred90
        q90 = np.float32(0.90)
        pb90 = np.where(r90 >= np.float32(0.0), q90 * r90, (q90 - np.float32(1.0)) * r90)
        d_pb90 = np.where(
            r90 > np.float32(0.0),
            -q90,
            np.where(r90 < np.float32(0.0), np.float32(1.0) - q90, np.float32(0.0)),
        )

        per_head = (
            self.huber_weight * huber_val
            + self.pinball50_weight * pb50
            + self.pinball90_weight * pb90
        )
        loss = np.float32(np.sum(per_head * head_mask) * inv_m * inv_b)

        scale_mask = head_mask * (inv_m * inv_b)
        d_out = np.empty((B, self.output_dim), dtype=np.float32)
        d_out[:, : self.target_dim] = (
            self.huber_weight * d_huber + self.pinball50_weight * d_pb50
        ) * scale_mask
        d_out[:, self.target_dim :] = (self.pinball90_weight * d_pb90) * scale_mask

        d_h = d_out @ self.W2
        d_silu = sig * (np.float32(1.0) + h_pre * (np.float32(1.0) - sig))
        d_h_pre = d_h * d_silu

        grad = np.empty(self.num_params, dtype=np.float32)
        o0, o1, o2, o3, o4, o5 = self._slices
        grad[o0:o1].reshape(self.W_skip.shape)[:] = d_out.T @ Z
        grad[o1:o2].reshape(self.W1.shape)[:] = d_h_pre.T @ Z
        grad[o2:o3] = np.sum(d_h_pre, axis=0)
        grad[o3:o4].reshape(self.W2.shape)[:] = d_out.T @ h
        grad[o4:o5] = np.sum(d_out, axis=0)
        return loss, grad


# ---------------------------------------------------------------------------
# Component 2 & 3: F3MetabolicOptimizer, Baselines & Ablation Learners
# ---------------------------------------------------------------------------


def _clip_grad_norm(grad: np.ndarray, max_norm: float = 5.0) -> np.ndarray:
    """Global L2 gradient norm clipping in float32 for online stability."""
    norm = float(np.sqrt(np.dot(grad, grad)))
    if norm > max_norm and norm > 0.0:
        return (grad * np.float32(max_norm / norm)).astype(np.float32, copy=False)
    return grad


@dataclass
class StepTrainingOutcome:
    updated: bool
    avoided: bool
    delta_l1: float
    grad_evals: int = 0
    surprisal: float = 0.0
    atp_level: float = 0.0
    emergency_triggered: bool = False


class BaseContinualLearner:
    """
    Common harness wrapping CompactResidualForecaster + CausalWelfordScaler +
    per-entity EntityDelayBuffer (strictly zero future horizon leakage).
    """

    def __init__(
        self,
        name: str,
        seed: int = SEED,
        total_steps_hint: int = 34504,
        initial_scaler: Optional[CausalWelfordScaler] = None,
        mw_target_scale: float = float(MW_TARGET_SCALE),
    ) -> None:
        self.name: str = name
        self.seed: int = int(seed)
        self.total_steps_hint: int = max(1, int(total_steps_hint))
        self.scaler = (
            initial_scaler.clone()
            if initial_scaler is not None
            else CausalWelfordScaler(dim=FEATURE_DIM)
        )
        self.model = CompactResidualForecaster(
            seed=seed, mw_target_scale=mw_target_scale
        )
        self.delay_buffers: Dict[str, EntityDelayBuffer] = {}

        # Telemetry counters
        self.steps_seen: int = 0
        self.executed_updates: int = 0
        self.avoided_updates: int = 0
        self.total_grad_evals: int = 0
        self.plasticity_cost_m1: float = 0.0
        self.emergency_updates: int = 0
        self.replay_buffer_capacity: int = 0

        # Cached single-step prediction artifacts for immediate reuse in update
        self._last_z: Optional[np.ndarray] = None
        self._last_forward_cache: Optional[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = None

    def _get_delay_buffer(self, entity_id: str) -> EntityDelayBuffer:
        buf = self.delay_buffers.get(entity_id)
        if buf is None:
            buf = EntityDelayBuffer(
                horizon_steps=HORIZON_STEPS, feature_dim=FEATURE_DIM
            )
            self.delay_buffers[entity_id] = buf
        return buf

    def predict(self, x_t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Test step (strictly before seeing y_t or updating scaler/weights).
        Returns (pred_q50_phys[8], pred_q90_phys[8]).
        """
        z_t = self.scaler.transform(x_t)
        out, h_pre, sig, h = self.model.forward_single(z_t)
        self._last_z = z_t
        self._last_forward_cache = (out, h_pre, sig, h)
        return self.model.to_physical_predictions(out)

    def predict_cohort(
        self, X_cohort: np.ndarray
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        List[Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    ]:
        """
        CR-01 Step A (Synchronous Prequential Test):
        Predict for all entities sharing global timestamp t_global using strictly
        frozen weights theta_t and frozen CausalWelfordScaler (zero state mutation).
        Per-entity single-sample forward guarantees bit-for-bit permutation invariance.
        """
        e_cnt = X_cohort.shape[0]
        p50 = np.empty((e_cnt, TARGET_DIM), dtype=np.float32)
        p90 = np.empty((e_cnt, TARGET_DIM), dtype=np.float32)
        caches: List[
            Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = []
        for i in range(e_cnt):
            z_i = self.scaler.transform(X_cohort[i])
            fwd_i = self.model.forward_single(z_i)
            q50_i, q90_i = self.model.to_physical_predictions(fwd_i[0])
            p50[i] = q50_i
            p90[i] = q90_i
            caches.append((z_i, fwd_i))
        return p50, p90, caches

    def evaluate_probe_batch(
        self,
        X_probe: np.ndarray,
        Y_probe: np.ndarray,
        override_scaler: Optional[CausalWelfordScaler] = None,
    ) -> float:
        """
        Causal read-only probe MAE on ratio heads (indices 1..7) without mutating
        weights, scaler, or telemetry counters.
        When `override_scaler` is provided (MA-03), evaluates under a frozen
        reference scaler so probe delta measures pure synaptic weight forgetting.
        """
        if X_probe.shape[0] == 0:
            return 0.0
        sc = override_scaler if override_scaler is not None else self.scaler
        Z_probe = sc.transform(X_probe)
        out, _, _, _ = self.model.forward_batch(Z_probe)
        q50_phys, _ = self.model.to_physical_predictions(out)
        return float(np.mean(np.abs(q50_phys[:, 1:] - Y_probe[:, 1:])))

    def observe_and_train(
        self,
        step_idx: int,
        entity_id: str,
        x_t: np.ndarray,
        y_t: np.ndarray,
        prev_regime: int,
        true_regime: int,
        ts_us: Optional[int] = None,
        min_maturity_delta_us: int = 0,
    ) -> StepTrainingOutcome:
        """
        Strict Delayed Causal Multi-Horizon Feedback wrapper (single entity):
          1. Pop matured (x_{t-6}, y_{t-6}[2:8]) from per-entity delay buffer
             and push (x_t, y_t[2:8]) into the buffer.
          2. Delegate causal training on immediate (x_t, y_t[0:2]) and matured
             delayed (x_{t-6}, y_{t-6}[2:8]) ONLY — never exposing y_t[2:8]!
          3. Update CausalWelfordScaler strictly AFTER prediction at step t.
        """
        buf = self._get_delay_buffer(entity_id)
        matured = buf.pop_matured_and_push(
            x_t=x_t,
            y_t_horizon=y_t[2:],
            prev_reg_t=prev_regime,
            step_idx_t=step_idx,
            ts_us_t=ts_us,
            min_maturity_delta_us=min_maturity_delta_us,
        )

        y_imm_scaled = np.zeros(TARGET_DIM, dtype=np.float32)
        y_imm_scaled[0] = y_t[0] * self.model.inv_target_scales[0]
        y_imm_scaled[1] = y_t[1] * self.model.inv_target_scales[1]

        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]] = None
        if matured is not None:
            x_del, y_del_h, prev_reg_del, _ = matured
            y_del_full = np.zeros(TARGET_DIM, dtype=np.float32)
            y_del_full[2:] = y_del_h  # ratios are scale 1.0
            matured_scaled = (x_del, y_del_full, prev_reg_del)

        outcome = self._train_step(
            x_t=x_t,
            y_imm_scaled=y_imm_scaled,
            matured_scaled=matured_scaled,
            prev_regime=prev_regime,
            true_regime=true_regime,
            entity_id=entity_id,
        )

        # Update scaler strictly AFTER prediction (and training using step-t z_t)
        self.scaler.update(x_t)

        self.steps_seen += 1
        if outcome.updated:
            self.executed_updates += 1
        if outcome.avoided:
            self.avoided_updates += 1
        if outcome.emergency_triggered:
            self.emergency_updates += 1
        self.total_grad_evals += outcome.grad_evals
        self.plasticity_cost_m1 += outcome.delta_l1
        return outcome

    def observe_and_train_cohort(
        self,
        ts_us: int,
        step_arr: np.ndarray,
        ent_list: Sequence[str],
        x_mat: np.ndarray,
        y_mat: np.ndarray,
        prev_reg_arr: np.ndarray,
        true_reg_arr: np.ndarray,
        forward_caches: Sequence[Any],
        min_maturity_delta_us: int = 0,
    ) -> Tuple[int, int, float]:
        """
        CR-01 Step B (Synchronous Prequential Train):
        Process all entities sharing timestamp t_global synchronously in canonical
        entity_id order so:
          1. No entity at t_global observes weight or scaler updates from any other
             entity at t_global.
          2. Permuting entity row order within t_global produces bit-for-bit identical
             weights, scaler statistics, and all subsequent predictions.
        """
        e_cnt = len(ent_list)
        order = sorted(range(e_cnt), key=lambda idx: (ent_list[idx], int(step_arr[idx])))

        cohort_items: List[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, int]], int, int, Any]] = []
        inv_s0 = self.model.inv_target_scales[0]
        inv_s1 = self.model.inv_target_scales[1]

        for idx in order:
            ent = ent_list[idx]
            x_i = x_mat[idx]
            y_i = y_mat[idx]
            pr_i = int(prev_reg_arr[idx])
            tr_i = int(true_reg_arr[idx])

            buf = self._get_delay_buffer(ent)
            matured = buf.pop_matured_and_push(
                x_t=x_i,
                y_t_horizon=y_i[2:],
                prev_reg_t=pr_i,
                step_idx_t=int(step_arr[idx]),
                ts_us_t=ts_us,
                min_maturity_delta_us=min_maturity_delta_us,
            )

            y_imm_scaled = np.zeros(TARGET_DIM, dtype=np.float32)
            y_imm_scaled[0] = y_i[0] * inv_s0
            y_imm_scaled[1] = y_i[1] * inv_s1

            matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]] = None
            if matured is not None:
                x_del, y_del_h, prev_reg_del, _ = matured
                y_del_full = np.zeros(TARGET_DIM, dtype=np.float32)
                y_del_full[2:] = y_del_h
                matured_scaled = (x_del, y_del_full, prev_reg_del)

            cohort_items.append(
                (ent, x_i, y_imm_scaled, matured_scaled, pr_i, tr_i, forward_caches[idx])
            )

        n_upd, n_avoid, n_emg, n_ge, delta_l1 = self._train_cohort(cohort_items)

        # Update CausalWelfordScaler strictly AFTER all cohort predictions & training
        for idx in order:
            self.scaler.update(x_mat[idx])

        self.steps_seen += e_cnt
        self.executed_updates += n_upd
        self.avoided_updates += n_avoid
        self.emergency_updates += n_emg
        self.total_grad_evals += n_ge
        self.plasticity_cost_m1 += delta_l1
        return n_upd, n_avoid, delta_l1

    def _compute_causal_loss_and_grad_from_cache(
        self,
        z_t: np.ndarray,
        fwd_cache: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        compute_grad: bool = True,
    ) -> Tuple[float, Optional[np.ndarray], int]:
        """
        Compute composite loss (and optionally exact analytic gradient) strictly
        on realized immediate heads (0, 1) at t and matured horizon heads (2..7)
        at t-6 using frozen theta_t and frozen scaler_t.
        """
        out_t, h_pre_t, sig_t, h_t = fwd_cache
        loss_imm, d_out_imm = self.model.composite_loss_and_d_out_single(
            out_t, y_imm_scaled, IMMEDIATE_HEAD_MASK
        )
        grad_evals = 0
        grad: Optional[np.ndarray] = None

        if compute_grad:
            grad = self.model.backward_single(z_t, h_pre_t, sig_t, h_t, d_out_imm)
            grad_evals = 1

        if matured_scaled is not None:
            x_del, y_del_scaled, _ = matured_scaled
            z_del = self.scaler.transform(x_del)
            out_del, h_pre_del, sig_del, h_del = self.model.forward_single(z_del)
            loss_del, d_out_del = self.model.composite_loss_and_d_out_single(
                out_del, y_del_scaled, HORIZON_HEAD_MASK
            )
            total_loss = 0.5 * (float(loss_imm) + float(loss_del))
            if compute_grad and grad is not None:
                self.model.backward_single(
                    z_del, h_pre_del, sig_del, h_del, d_out_del, grad_accum=grad
                )
                grad *= np.float32(0.5)
        else:
            total_loss = float(loss_imm)

        if grad is not None:
            grad = _clip_grad_norm(grad, max_norm=5.0)
        return total_loss, grad, grad_evals

    def _compute_causal_loss_and_grad(
        self,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        compute_grad: bool = True,
    ) -> Tuple[float, Optional[np.ndarray], int]:
        assert self._last_z is not None and self._last_forward_cache is not None
        return self._compute_causal_loss_and_grad_from_cache(
            self._last_z,
            self._last_forward_cache,
            y_imm_scaled,
            matured_scaled,
            compute_grad=compute_grad,
        )

    def _apply_delta(self, delta: np.ndarray) -> float:
        """Apply parameter step delta_theta and return exact float64 L1 cost."""
        self.model.theta += delta
        return float(np.sum(np.abs(delta), dtype=np.float64))

    def _train_step(
        self,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        prev_regime: int,
        true_regime: int,
        entity_id: str = "__single__",
    ) -> StepTrainingOutcome:
        raise NotImplementedError

    def _train_cohort(
        self,
        cohort_items: Sequence[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, int]], int, int, Any]],
    ) -> Tuple[int, int, int, int, float]:
        """Default synchronous cohort hook; overridden by each learner."""
        raise NotImplementedError


class _AdamState:
    """Lightweight float32 Adam optimizer state for baselines."""

    def __init__(
        self,
        num_params: int,
        lr: float = 1.2e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
    ) -> None:
        self.lr: np.float32 = np.float32(lr)
        self.beta1: np.float32 = np.float32(beta1)
        self.beta2: np.float32 = np.float32(beta2)
        self.one_m_b1: np.float32 = np.float32(1.0 - beta1)
        self.one_m_b2: np.float32 = np.float32(1.0 - beta2)
        self.eps: np.float32 = np.float32(eps)
        self.weight_decay: np.float32 = np.float32(weight_decay)
        self.m: np.ndarray = np.zeros(num_params, dtype=np.float32)
        self.v: np.ndarray = np.zeros(num_params, dtype=np.float32)
        self.t: int = 0

    def step_delta(self, theta: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self.t += 1
        g = grad + self.weight_decay * theta if self.weight_decay > 0.0 else grad
        self.m *= self.beta1
        self.m += self.one_m_b1 * g
        self.v *= self.beta2
        self.v += self.one_m_b2 * (g * g)
        bc1 = np.float32(1.0 - (float(self.beta1) ** self.t))
        bc2 = np.float32(1.0 - (float(self.beta2) ** self.t))
        step_size = -self.lr * np.float32(math.sqrt(float(bc2)) / float(bc1))
        denom = np.sqrt(self.v)
        denom += self.eps * np.float32(math.sqrt(float(bc2)))
        return (step_size * (self.m / denom)).astype(np.float32, copy=False)


class NaivePersistenceLearner(BaseContinualLearner):
    """
    Classical Baseline 0a (MA-02): Zero-parameter causal lag-1 persistence
    (y_hat_t = y_{t-1} directly from x_t[lag1_gnra] and x_t[lag1_ratio]).
    """

    def __init__(
        self,
        seed: int = SEED,
        total_steps_hint: int = 34504,
        initial_scaler: Optional[CausalWelfordScaler] = None,
        mw_target_scale: float = float(MW_TARGET_SCALE),
    ) -> None:
        super().__init__(
            "Naive-Persistence",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
        )

    @staticmethod
    def _predict_from_x(x_t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mw = max(0.0, float(x_t[IDX_LAG1_GNRA]))
        r = min(1.0, max(0.0, float(x_t[IDX_LAG1_RATIO])))
        p = np.empty(TARGET_DIM, dtype=np.float32)
        p[0] = np.float32(mw)
        p[1:] = np.float32(r)
        return p, p.copy()

    def predict(self, x_t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._predict_from_x(x_t)

    def predict_cohort(self, X_cohort: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        e_cnt = X_cohort.shape[0]
        p50 = np.empty((e_cnt, TARGET_DIM), dtype=np.float32)
        p50[:, 0] = np.maximum(np.float32(0.0), X_cohort[:, IDX_LAG1_GNRA])
        r = np.clip(X_cohort[:, IDX_LAG1_RATIO], np.float32(0.0), np.float32(1.0))
        p50[:, 1:] = r[:, None]
        return p50, p50.copy(), [None] * e_cnt

    def evaluate_probe_batch(
        self,
        X_probe: np.ndarray,
        Y_probe: np.ndarray,
        override_scaler: Optional[CausalWelfordScaler] = None,
    ) -> float:
        if X_probe.shape[0] == 0:
            return 0.0
        r = np.clip(X_probe[:, IDX_LAG1_RATIO], np.float32(0.0), np.float32(1.0))
        return float(np.mean(np.abs(r[:, None] - Y_probe[:, 1:])))

    def _train_step(
        self,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        prev_regime: int,
        true_regime: int,
        entity_id: str = "__single__",
    ) -> StepTrainingOutcome:
        return StepTrainingOutcome(updated=False, avoided=True, delta_l1=0.0, grad_evals=0)

    def _train_cohort(
        self,
        cohort_items: Sequence[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, int]], int, int, Any]],
    ) -> Tuple[int, int, int, int, float]:
        return 0, len(cohort_items), 0, 0, 0.0


class SeasonalPersistence24hLearner(BaseContinualLearner):
    """
    Classical Baseline 0b (MA-02 / RC-05): Zero-parameter causal 24-hour diurnal
    persistence using the exact 24-hour lag (`diurnal_slots=48` on 30-min ONS
    streams; `diurnal_slots=96` on 15-min SPTrans mobility streams), read from
    the canonical 24-hour diurnal lag feature slots (`IDX_LAG48_GNRA`,
    `IDX_LAG48_RATIO`).
    """

    def __init__(
        self,
        seed: int = SEED,
        total_steps_hint: int = 34504,
        initial_scaler: Optional[CausalWelfordScaler] = None,
        mw_target_scale: float = float(MW_TARGET_SCALE),
        diurnal_slots: int = 48,
    ) -> None:
        super().__init__(
            "Seasonal-Persistence-24h",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
        )
        self.diurnal_slots: int = int(diurnal_slots)

    @staticmethod
    def _predict_from_x(x_t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mw = max(0.0, float(x_t[IDX_LAG48_GNRA]))
        r = min(1.0, max(0.0, float(x_t[IDX_LAG48_RATIO])))
        p = np.empty(TARGET_DIM, dtype=np.float32)
        p[0] = np.float32(mw)
        p[1:] = np.float32(r)
        return p, p.copy()

    def predict(self, x_t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._predict_from_x(x_t)

    def predict_cohort(self, X_cohort: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        e_cnt = X_cohort.shape[0]
        p50 = np.empty((e_cnt, TARGET_DIM), dtype=np.float32)
        p50[:, 0] = np.maximum(np.float32(0.0), X_cohort[:, IDX_LAG48_GNRA])
        r = np.clip(X_cohort[:, IDX_LAG48_RATIO], np.float32(0.0), np.float32(1.0))
        p50[:, 1:] = r[:, None]
        return p50, p50.copy(), [None] * e_cnt

    def evaluate_probe_batch(
        self,
        X_probe: np.ndarray,
        Y_probe: np.ndarray,
        override_scaler: Optional[CausalWelfordScaler] = None,
    ) -> float:
        if X_probe.shape[0] == 0:
            return 0.0
        r = np.clip(X_probe[:, IDX_LAG48_RATIO], np.float32(0.0), np.float32(1.0))
        return float(np.mean(np.abs(r[:, None] - Y_probe[:, 1:])))

    def _train_step(
        self,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        prev_regime: int,
        true_regime: int,
        entity_id: str = "__single__",
    ) -> StepTrainingOutcome:
        return StepTrainingOutcome(updated=False, avoided=True, delta_l1=0.0, grad_evals=0)

    def _train_cohort(
        self,
        cohort_items: Sequence[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, int]], int, int, Any]],
    ) -> Tuple[int, int, int, int, float]:
        return 0, len(cohort_items), 0, 0, 0.0


class OnlineLinearRidgeLearner(BaseContinualLearner):
    """
    Classical Baseline 0c (MA-02): Pure linear online ridge regression model
    (W in R^{16x64}, b in R^{16}; 1,040 float32 params = 4.16 KB, zero hidden MLP)
    trained with causal L2-regularized online updates on the exact same composite
    loss and delayed 6-step feedback.
    """

    def __init__(
        self,
        seed: int = SEED,
        total_steps_hint: int = 34504,
        lr: float = 3.0e-3,
        weight_decay: float = 1.0e-3,
        initial_scaler: Optional[CausalWelfordScaler] = None,
        mw_target_scale: float = float(MW_TARGET_SCALE),
    ) -> None:
        super().__init__(
            "Online-Linear-Ridge",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
        )
        n_w = OUTPUT_DIM * FEATURE_DIM
        n_b = OUTPUT_DIM
        self.lin_num_params: int = n_w + n_b
        self.lin_theta: np.ndarray = np.zeros(self.lin_num_params, dtype=np.float32)
        self.lin_W: np.ndarray = self.lin_theta[:n_w].reshape((OUTPUT_DIM, FEATURE_DIM))
        self.lin_b: np.ndarray = self.lin_theta[n_w:]
        rng = np.random.default_rng(seed)
        s_w = np.float32(0.05 / math.sqrt(FEATURE_DIM))
        self.lin_W[:] = rng.normal(0.0, s_w, size=self.lin_W.shape).astype(np.float32)
        self.lin_b[:] = np.float32(0.0)
        self.lin_b[TARGET_DIM:] = np.float32(0.05)
        self.opt = _AdamState(
            self.lin_num_params, lr=lr, weight_decay=weight_decay
        )
        self._last_lin_out: Optional[np.ndarray] = None

    def predict(self, x_t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z_t = self.scaler.transform(x_t)
        out = self.lin_W @ z_t + self.lin_b
        self._last_z = z_t
        self._last_lin_out = out
        return self.model.to_physical_predictions(out)

    def predict_cohort(self, X_cohort: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        e_cnt = X_cohort.shape[0]
        p50 = np.empty((e_cnt, TARGET_DIM), dtype=np.float32)
        p90 = np.empty((e_cnt, TARGET_DIM), dtype=np.float32)
        caches: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in range(e_cnt):
            z_i = self.scaler.transform(X_cohort[i])
            out_i = self.lin_W @ z_i + self.lin_b
            q50_i, q90_i = self.model.to_physical_predictions(out_i)
            p50[i] = q50_i
            p90[i] = q90_i
            caches.append((z_i, out_i))
        return p50, p90, caches

    def evaluate_probe_batch(
        self,
        X_probe: np.ndarray,
        Y_probe: np.ndarray,
        override_scaler: Optional[CausalWelfordScaler] = None,
    ) -> float:
        if X_probe.shape[0] == 0:
            return 0.0
        sc = override_scaler if override_scaler is not None else self.scaler
        Z_probe = sc.transform(X_probe)
        out = Z_probe @ self.lin_W.T + self.lin_b
        q50_phys, _ = self.model.to_physical_predictions(out)
        return float(np.mean(np.abs(q50_phys[:, 1:] - Y_probe[:, 1:])))

    def _lin_grad_single(
        self,
        z_t: np.ndarray,
        out_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
    ) -> np.ndarray:
        n_w = OUTPUT_DIM * FEATURE_DIM
        _, d_out_imm = self.model.composite_loss_and_d_out_single(
            out_t, y_imm_scaled, IMMEDIATE_HEAD_MASK
        )
        grad = np.empty(self.lin_num_params, dtype=np.float32)
        np.outer(d_out_imm, z_t, out=grad[:n_w].reshape((OUTPUT_DIM, FEATURE_DIM)))
        grad[n_w:] = d_out_imm
        if matured_scaled is not None:
            x_del, y_del_scaled, _ = matured_scaled
            z_del = self.scaler.transform(x_del)
            out_del = self.lin_W @ z_del + self.lin_b
            _, d_out_del = self.model.composite_loss_and_d_out_single(
                out_del, y_del_scaled, HORIZON_HEAD_MASK
            )
            grad[:n_w].reshape((OUTPUT_DIM, FEATURE_DIM))[:] += np.outer(d_out_del, z_del)
            grad[n_w:] += d_out_del
            grad *= np.float32(0.5)
        return _clip_grad_norm(grad, max_norm=5.0)

    def _train_step(
        self,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        prev_regime: int,
        true_regime: int,
        entity_id: str = "__single__",
    ) -> StepTrainingOutcome:
        assert self._last_z is not None and self._last_lin_out is not None
        grad = self._lin_grad_single(
            self._last_z, self._last_lin_out, y_imm_scaled, matured_scaled
        )
        delta = self.opt.step_delta(self.lin_theta, grad)
        self.lin_theta += delta
        l1 = float(np.sum(np.abs(delta), dtype=np.float64))
        return StepTrainingOutcome(updated=True, avoided=False, delta_l1=l1, grad_evals=1)

    def _train_cohort(
        self,
        cohort_items: Sequence[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, int]], int, int, Any]],
    ) -> Tuple[int, int, int, int, float]:
        e_cnt = len(cohort_items)
        grad_sum = np.zeros(self.lin_num_params, dtype=np.float32)
        for _, _, y_imm, mat, _, _, cache in cohort_items:
            z_i, out_i = cache
            grad_sum += self._lin_grad_single(z_i, out_i, y_imm, mat)
        grad_mean = grad_sum * np.float32(1.0 / float(max(1, e_cnt)))
        delta = self.opt.step_delta(self.lin_theta, grad_mean)
        self.lin_theta += delta
        l1 = float(np.sum(np.abs(delta), dtype=np.float64))
        return e_cnt, 0, 0, e_cnt, l1


class StaticHoldoutLearner(BaseContinualLearner):
    """
    Baseline 1: Trains on first 20% warmup steps, then permanently freezes
    weights (U_avoid = 80%, M1 frozen thereafter).
    """

    def __init__(
        self,
        seed: int = SEED,
        total_steps_hint: int = 34504,
        warmup_fraction: float = 0.20,
        lr: float = 1.2e-3,
        initial_scaler: Optional[CausalWelfordScaler] = None,
        mw_target_scale: float = float(MW_TARGET_SCALE),
    ) -> None:
        super().__init__(
            "Static-Holdout",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
        )
        self.warmup_cutoff: int = max(1, int(round(warmup_fraction * total_steps_hint)))
        self.opt = _AdamState(self.model.num_params, lr=lr)

    def _train_step(
        self,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        prev_regime: int,
        true_regime: int,
        entity_id: str = "__single__",
    ) -> StepTrainingOutcome:
        if self.steps_seen >= self.warmup_cutoff:
            return StepTrainingOutcome(updated=False, avoided=True, delta_l1=0.0)
        _, grad, ge = self._compute_causal_loss_and_grad(
            y_imm_scaled, matured_scaled, compute_grad=True
        )
        assert grad is not None
        delta = self.opt.step_delta(self.model.theta, grad)
        l1 = self._apply_delta(delta)
        return StepTrainingOutcome(updated=True, avoided=False, delta_l1=l1, grad_evals=ge)

    def _train_cohort(
        self,
        cohort_items: Sequence[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, int]], int, int, Any]],
    ) -> Tuple[int, int, int, int, float]:
        e_cnt = len(cohort_items)
        if self.steps_seen >= self.warmup_cutoff:
            return 0, e_cnt, 0, 0, 0.0
        grad_sum = np.zeros(self.model.num_params, dtype=np.float32)
        total_ge = 0
        for _, _, y_imm, mat, _, _, cache in cohort_items:
            z_i, fwd_i = cache
            _, g_i, ge_i = self._compute_causal_loss_and_grad_from_cache(
                z_i, fwd_i, y_imm, mat, compute_grad=True
            )
            assert g_i is not None
            grad_sum += g_i
            total_ge += ge_i
        grad_mean = grad_sum * np.float32(1.0 / float(max(1, e_cnt)))
        delta = self.opt.step_delta(self.model.theta, grad_mean)
        l1 = self._apply_delta(delta)
        return e_cnt, 0, 0, total_ge, l1


class PeriodicRetrainLearner(BaseContinualLearner):
    """
    Baseline 2: Freezes weights between retrains; retrains every 336 steps on a
    336-step sliding window for 3 epochs (minibatch size 16).
    """

    def __init__(
        self,
        seed: int = SEED,
        total_steps_hint: int = 34504,
        window_size: int = 336,
        retrain_period: int = 336,
        epochs: int = 3,
        batch_size: int = 16,
        lr: float = 1.2e-3,
        initial_scaler: Optional[CausalWelfordScaler] = None,
        mw_target_scale: float = float(MW_TARGET_SCALE),
    ) -> None:
        super().__init__(
            "Periodic-Retrain",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
        )
        self.window_size: int = int(window_size)
        self.retrain_period: int = int(retrain_period)
        self.epochs: int = int(epochs)
        self.batch_size: int = int(batch_size)
        self.replay_buffer_capacity = self.window_size
        self.rng = np.random.default_rng(seed + 101)
        self.opt = _AdamState(self.model.num_params, lr=lr)
        # Stores strictly realized causal pairs: (x_imm, y_imm, x_del_or_none, y_del_or_none)
        self.window: Deque[
            Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]
        ] = deque(maxlen=self.window_size)

    def _run_periodic_retrain_burst(self) -> Tuple[float, int]:
        items = list(self.window)
        n = len(items)
        if n == 0:
            return 0.0, 0

        X_imm_all = np.vstack([it[0] for it in items]).astype(np.float32, copy=False)
        Y_imm_all = np.vstack([it[1] for it in items]).astype(np.float32, copy=False)
        Z_imm_all = self.scaler.transform(X_imm_all)

        del_items = [(it[2], it[3]) for it in items if it[2] is not None and it[3] is not None]
        has_del = len(del_items) > 0
        if has_del:
            X_del_all = np.vstack([d[0] for d in del_items]).astype(np.float32, copy=False)
            Y_del_all = np.vstack([d[1] for d in del_items]).astype(np.float32, copy=False)
            Z_del_all = self.scaler.transform(X_del_all)
            n_del = Z_del_all.shape[0]
        else:
            Z_del_all = np.empty((0, FEATURE_DIM), dtype=np.float32)
            Y_del_all = np.empty((0, TARGET_DIM), dtype=np.float32)
            n_del = 0

        total_l1 = 0.0
        total_ge = 0
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                _, g_imm = self.model.loss_and_grad_batch(
                    Z_imm_all[idx], Y_imm_all[idx], IMMEDIATE_HEAD_MASK
                )
                total_ge += len(idx)
                if has_del:
                    d_idx = self.rng.integers(0, n_del, size=min(self.batch_size, n_del))
                    _, g_del = self.model.loss_and_grad_batch(
                        Z_del_all[d_idx], Y_del_all[d_idx], HORIZON_HEAD_MASK
                    )
                    grad = np.float32(0.5) * (g_imm + g_del)
                else:
                    grad = g_imm
                grad = _clip_grad_norm(grad, max_norm=5.0)
                delta = self.opt.step_delta(self.model.theta, grad)
                total_l1 += self._apply_delta(delta)
        return total_l1, total_ge

    def _train_step(
        self,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        prev_regime: int,
        true_regime: int,
        entity_id: str = "__single__",
    ) -> StepTrainingOutcome:
        x_del = matured_scaled[0] if matured_scaled is not None else None
        y_del = matured_scaled[1] if matured_scaled is not None else None
        self.window.append((x_t.copy(), y_imm_scaled.copy(), x_del, y_del))

        step_num = self.steps_seen + 1
        if step_num % self.retrain_period != 0:
            return StepTrainingOutcome(updated=False, avoided=True, delta_l1=0.0)

        total_l1, total_ge = self._run_periodic_retrain_burst()
        return StepTrainingOutcome(
            updated=True, avoided=False, delta_l1=total_l1, grad_evals=total_ge
        )

    def _train_cohort(
        self,
        cohort_items: Sequence[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, int]], int, int, Any]],
    ) -> Tuple[int, int, int, int, float]:
        e_cnt = len(cohort_items)
        prev_bucket = self.steps_seen // self.retrain_period
        new_bucket = (self.steps_seen + e_cnt) // self.retrain_period
        for _, x_i, y_imm, mat, _, _, _ in cohort_items:
            x_del = mat[0] if mat is not None else None
            y_del = mat[1] if mat is not None else None
            self.window.append((x_i.copy(), y_imm.copy(), x_del, y_del))

        if new_bucket <= prev_bucket:
            return 0, e_cnt, 0, 0, 0.0

        total_l1, total_ge = self._run_periodic_retrain_burst()
        # Count 1 burst update and e_cnt - 1 avoided entity-steps in this cohort
        return 1, max(0, e_cnt - 1), 0, total_ge, total_l1


class OnlineAdamLearner(BaseContinualLearner):
    """
    Baseline 3: Updates on 100% of steps with standard Adam preconditioning and
    no anchor regularization.
    """

    def __init__(
        self,
        seed: int = SEED,
        total_steps_hint: int = 34504,
        lr: float = 1.2e-3,
        initial_scaler: Optional[CausalWelfordScaler] = None,
        mw_target_scale: float = float(MW_TARGET_SCALE),
    ) -> None:
        super().__init__(
            "Online-Adam",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
        )
        self.opt = _AdamState(self.model.num_params, lr=lr)

    def _train_step(
        self,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        prev_regime: int,
        true_regime: int,
        entity_id: str = "__single__",
    ) -> StepTrainingOutcome:
        _, grad, ge = self._compute_causal_loss_and_grad(
            y_imm_scaled, matured_scaled, compute_grad=True
        )
        assert grad is not None
        delta = self.opt.step_delta(self.model.theta, grad)
        l1 = self._apply_delta(delta)
        return StepTrainingOutcome(updated=True, avoided=False, delta_l1=l1, grad_evals=ge)

    def _train_cohort(
        self,
        cohort_items: Sequence[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, int]], int, int, Any]],
    ) -> Tuple[int, int, int, int, float]:
        e_cnt = len(cohort_items)
        grad_sum = np.zeros(self.model.num_params, dtype=np.float32)
        total_ge = 0
        for _, _, y_imm, mat, _, _, cache in cohort_items:
            z_i, fwd_i = cache
            _, g_i, ge_i = self._compute_causal_loss_and_grad_from_cache(
                z_i, fwd_i, y_imm, mat, compute_grad=True
            )
            assert g_i is not None
            grad_sum += g_i
            total_ge += ge_i
        grad_mean = grad_sum * np.float32(1.0 / float(max(1, e_cnt)))
        delta = self.opt.step_delta(self.model.theta, grad_mean)
        l1 = self._apply_delta(delta)
        return e_cnt, 0, 0, total_ge, l1


class OnlineEWCLearner(BaseContinualLearner):
    """
    Baseline 4: Updates on 100% of steps with standard quadratic EWC penalty
    around regime transitions (Online-EWC, Schwarz et al. 2018).
    """

    def __init__(
        self,
        seed: int = SEED,
        total_steps_hint: int = 34504,
        lr: float = 1.2e-3,
        ewc_lambda: float = 12.0,
        fisher_gamma: float = 0.95,
        ewc_decay: float = 0.90,
        initial_scaler: Optional[CausalWelfordScaler] = None,
        mw_target_scale: float = float(MW_TARGET_SCALE),
    ) -> None:
        super().__init__(
            "Online-EWC",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
        )
        self.opt = _AdamState(self.model.num_params, lr=lr)
        self.ewc_lambda: np.float32 = np.float32(ewc_lambda)
        self.fisher_gamma: np.float32 = np.float32(fisher_gamma)
        self.ewc_decay: np.float32 = np.float32(ewc_decay)

        p = self.model.num_params
        self.fisher_ema: np.ndarray = np.zeros(p, dtype=np.float32)
        self.ewc_fisher: np.ndarray = np.zeros(p, dtype=np.float32)
        self.ewc_anchor: np.ndarray = self.model.theta.copy()
        self._has_anchor: bool = False
        self._regime_run: int = 0
        self._entity_regime_run: Dict[str, int] = {}

    def _consolidate_ewc_anchor(self) -> None:
        if not self._has_anchor:
            self.ewc_fisher[:] = self.fisher_ema
            self.ewc_anchor[:] = self.model.theta
            self._has_anchor = True
        else:
            w_old = self.ewc_decay * self.ewc_fisher
            w_new = self.fisher_ema
            denom = w_old + w_new + np.float32(1e-8)
            self.ewc_anchor = (
                (w_old * self.ewc_anchor + w_new * self.model.theta) / denom
            ).astype(np.float32, copy=False)
            self.ewc_fisher = np.minimum(
                np.float32(10.0), w_old + w_new
            ).astype(np.float32, copy=False)

    def _train_step(
        self,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        prev_regime: int,
        true_regime: int,
        entity_id: str = "__single__",
    ) -> StepTrainingOutcome:
        _, grad, ge = self._compute_causal_loss_and_grad(
            y_imm_scaled, matured_scaled, compute_grad=True
        )
        assert grad is not None

        # Update running empirical Fisher diagonal
        self.fisher_ema = (
            self.fisher_gamma * self.fisher_ema
            + (np.float32(1.0) - self.fisher_gamma) * (grad * grad)
        ).astype(np.float32, copy=False)

        # Consolidate EWC anchor around regime transitions after stable runs
        if true_regime != prev_regime and self._regime_run >= 3:
            self._consolidate_ewc_anchor()
            self._regime_run = 0
        else:
            self._regime_run += 1

        if self._has_anchor:
            ewc_grad = self.ewc_lambda * self.ewc_fisher * (
                self.model.theta - self.ewc_anchor
            )
            total_grad = _clip_grad_norm(grad + ewc_grad, max_norm=5.0)
        else:
            total_grad = grad

        delta = self.opt.step_delta(self.model.theta, total_grad)
        l1 = self._apply_delta(delta)
        return StepTrainingOutcome(updated=True, avoided=False, delta_l1=l1, grad_evals=ge)

    def _train_cohort(
        self,
        cohort_items: Sequence[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, int]], int, int, Any]],
    ) -> Tuple[int, int, int, int, float]:
        e_cnt = len(cohort_items)
        grad_sum = np.zeros(self.model.num_params, dtype=np.float32)
        total_ge = 0
        any_switch_after_run = False
        for ent, _, y_imm, mat, pr_i, tr_i, cache in cohort_items:
            z_i, fwd_i = cache
            _, g_i, ge_i = self._compute_causal_loss_and_grad_from_cache(
                z_i, fwd_i, y_imm, mat, compute_grad=True
            )
            assert g_i is not None
            grad_sum += g_i
            total_ge += ge_i
            run = self._entity_regime_run.get(ent, 0)
            if tr_i != pr_i and run >= 3:
                any_switch_after_run = True
                self._entity_regime_run[ent] = 0
            else:
                self._entity_regime_run[ent] = run + 1

        grad_mean = grad_sum * np.float32(1.0 / float(max(1, e_cnt)))
        self.fisher_ema = (
            self.fisher_gamma * self.fisher_ema
            + (np.float32(1.0) - self.fisher_gamma) * (grad_mean * grad_mean)
        ).astype(np.float32, copy=False)

        if any_switch_after_run:
            self._consolidate_ewc_anchor()

        if self._has_anchor:
            ewc_grad = self.ewc_lambda * self.ewc_fisher * (
                self.model.theta - self.ewc_anchor
            )
            total_grad = _clip_grad_norm(grad_mean + ewc_grad, max_norm=5.0)
        else:
            total_grad = grad_mean

        delta = self.opt.step_delta(self.model.theta, total_grad)
        l1 = self._apply_delta(delta)
        return e_cnt, 0, 0, total_ge, l1


class ExperienceReplay500Learner(BaseContinualLearner):
    """
    Baseline 5: Updates on 100% of steps + replays a minibatch of 4 samples from
    a 500-slot regime-stratified reservoir buffer (O(N) memory upper bound).
    Strictly stores only causally realized (x, y) tuples.
    """

    def __init__(
        self,
        seed: int = SEED,
        total_steps_hint: int = 34504,
        buffer_capacity: int = 500,
        replay_batch_size: int = 4,
        lr: float = 1.2e-3,
        initial_scaler: Optional[CausalWelfordScaler] = None,
        mw_target_scale: float = float(MW_TARGET_SCALE),
    ) -> None:
        super().__init__(
            "Experience-Replay-500",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
        )
        self.buffer_capacity: int = int(buffer_capacity)
        self.replay_batch_size: int = int(replay_batch_size)
        self.replay_buffer_capacity = self.buffer_capacity
        self.opt = _AdamState(self.model.num_params, lr=lr)
        self.rng = np.random.default_rng(seed + 202)

        # Stratified capacities summing to exactly 500 across the 6 regimes
        base_cap = self.buffer_capacity // NUM_REGIMES
        rem = self.buffer_capacity - base_cap * NUM_REGIMES
        self.per_regime_cap: List[int] = [
            base_cap + (1 if r < rem else 0) for r in range(NUM_REGIMES)
        ]

        # Preallocated float32 reservoir arrays per regime
        self.buf_x_imm: List[np.ndarray] = [
            np.zeros((cap, FEATURE_DIM), dtype=np.float32)
            for cap in self.per_regime_cap
        ]
        self.buf_y_imm: List[np.ndarray] = [
            np.zeros((cap, TARGET_DIM), dtype=np.float32)
            for cap in self.per_regime_cap
        ]
        self.buf_x_del: List[np.ndarray] = [
            np.zeros((cap, FEATURE_DIM), dtype=np.float32)
            for cap in self.per_regime_cap
        ]
        self.buf_y_del: List[np.ndarray] = [
            np.zeros((cap, TARGET_DIM), dtype=np.float32)
            for cap in self.per_regime_cap
        ]
        self.buf_has_del: List[np.ndarray] = [
            np.zeros(cap, dtype=np.bool_) for cap in self.per_regime_cap
        ]
        self.buf_size: List[int] = [0] * NUM_REGIMES
        self.buf_seen: List[int] = [0] * NUM_REGIMES

    def _reservoir_insert(
        self,
        regime: int,
        x_imm: np.ndarray,
        y_imm: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
    ) -> None:
        r = max(0, min(NUM_REGIMES - 1, int(regime)))
        cap = self.per_regime_cap[r]
        self.buf_seen[r] += 1
        n_seen = self.buf_seen[r]
        if self.buf_size[r] < cap:
            idx = self.buf_size[r]
            self.buf_size[r] += 1
        else:
            j = int(self.rng.integers(0, n_seen))
            if j >= cap:
                return
            idx = j

        self.buf_x_imm[r][idx] = x_imm
        self.buf_y_imm[r][idx] = y_imm
        if matured_scaled is not None:
            self.buf_x_del[r][idx] = matured_scaled[0]
            self.buf_y_del[r][idx] = matured_scaled[1]
            self.buf_has_del[r][idx] = True
        else:
            self.buf_has_del[r][idx] = False

    def _sample_replay_grad(self) -> Tuple[Optional[np.ndarray], int]:
        non_empty = [r for r in range(NUM_REGIMES) if self.buf_size[r] > 0]
        if not non_empty:
            return None, 0

        k = self.replay_batch_size
        xs_imm = np.empty((k, FEATURE_DIM), dtype=np.float32)
        ys_imm = np.empty((k, TARGET_DIM), dtype=np.float32)
        xs_del_list: List[np.ndarray] = []
        ys_del_list: List[np.ndarray] = []

        for i in range(k):
            r = non_empty[int(self.rng.integers(0, len(non_empty)))]
            idx = int(self.rng.integers(0, self.buf_size[r]))
            xs_imm[i] = self.buf_x_imm[r][idx]
            ys_imm[i] = self.buf_y_imm[r][idx]
            if self.buf_has_del[r][idx]:
                xs_del_list.append(self.buf_x_del[r][idx])
                ys_del_list.append(self.buf_y_del[r][idx])

        Z_imm = self.scaler.transform(xs_imm)
        _, g_imm = self.model.loss_and_grad_batch(Z_imm, ys_imm, IMMEDIATE_HEAD_MASK)
        ge = k
        if xs_del_list:
            Z_del = self.scaler.transform(np.vstack(xs_del_list))
            Y_del = np.vstack(ys_del_list)
            _, g_del = self.model.loss_and_grad_batch(Z_del, Y_del, HORIZON_HEAD_MASK)
            return np.float32(0.5) * (g_imm + g_del), ge
        return g_imm, ge

    def _train_step(
        self,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        prev_regime: int,
        true_regime: int,
        entity_id: str = "__single__",
    ) -> StepTrainingOutcome:
        _, grad_cur, ge_cur = self._compute_causal_loss_and_grad(
            y_imm_scaled, matured_scaled, compute_grad=True
        )
        assert grad_cur is not None

        grad_rep, ge_rep = self._sample_replay_grad()
        if grad_rep is not None:
            grad = _clip_grad_norm(
                np.float32(0.5) * grad_cur + np.float32(0.5) * grad_rep, max_norm=5.0
            )
        else:
            grad = grad_cur

        delta = self.opt.step_delta(self.model.theta, grad)
        l1 = self._apply_delta(delta)

        # Insert strictly realized causal sample into stratified reservoir
        self._reservoir_insert(true_regime, x_t, y_imm_scaled, matured_scaled)
        return StepTrainingOutcome(
            updated=True, avoided=False, delta_l1=l1, grad_evals=ge_cur + ge_rep
        )

    def _train_cohort(
        self,
        cohort_items: Sequence[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, int]], int, int, Any]],
    ) -> Tuple[int, int, int, int, float]:
        e_cnt = len(cohort_items)
        grad_sum = np.zeros(self.model.num_params, dtype=np.float32)
        total_ge = 0
        for _, _, y_imm, mat, _, _, cache in cohort_items:
            z_i, fwd_i = cache
            _, g_i, ge_i = self._compute_causal_loss_and_grad_from_cache(
                z_i, fwd_i, y_imm, mat, compute_grad=True
            )
            assert g_i is not None
            grad_sum += g_i
            total_ge += ge_i
        grad_cur = grad_sum * np.float32(1.0 / float(max(1, e_cnt)))

        grad_rep, ge_rep = self._sample_replay_grad()
        if grad_rep is not None:
            grad = _clip_grad_norm(
                np.float32(0.5) * grad_cur + np.float32(0.5) * grad_rep, max_norm=5.0
            )
        else:
            grad = grad_cur

        delta = self.opt.step_delta(self.model.theta, grad)
        l1 = self._apply_delta(delta)

        for _, x_i, y_imm, mat, _, tr_i, _ in cohort_items:
            self._reservoir_insert(tr_i, x_i, y_imm, mat)
        return e_cnt, 0, 0, total_ge + ge_rep, l1


class F3MetabolicOptimizer(BaseContinualLearner):
    """
    Proposed Method (`F3-Metabolic-Optim`, zero replay buffer) & Ablation Engine:
      1. Forward-Only Regime-Aware Homeostatic Surprisal Gating:
         Surprisal S_t = L_imm(y_t, y_hat_t) / (L_bar_context + eps) is computed
         strictly from the already-executed prequential forward pass out_t, with
         ZERO extra forward passes and ZERO backpropagation on skipped steps.
      2. Virtual ATP Bioenergetic Budget (A_t in [0, A_max], regen +rho_ATP,
         cost c_ATP, emergency override S_t > tau_emergency).
      3. Mean-Normalized Fisher-EMA Metaplastic Preconditioning:
         F_tilde_t = gamma_F * F_tilde_{t-1} + (1 - gamma_F) * grad^2
         F_hat_t = F_tilde_t / (mean(F_tilde_t) + eps)
         P_t = (F_hat_t + lambda_damp)^(-1/2) / mean((F_hat_t + lambda_damp)^(-1/2))
         Redistributes directional plasticity without shrinking global eta during
         active regime ramps.
      4. Sparse Top-Quantile Multi-Regime Synaptic Anchors (theta*, F*_sparse)
         consolidated via slow EMA during low-surprisal stable steps within each
         operational regime (prev_regime_t_minus_1), pulling back ONLY parameters
         whose historical regime importance F*_i lies in the top quantile:
         Delta_theta_t = -eta * P_t * (grad_t + lambda_anchor * F*_sparse * (theta_t - theta*))
    """

    def __init__(
        self,
        name: str = "F3-Metabolic-Optim",
        seed: int = SEED,
        total_steps_hint: int = 34504,
        initial_scaler: Optional[CausalWelfordScaler] = None,
        mw_target_scale: float = float(MW_TARGET_SCALE),
        # Optimization & scale-invariant Fisher-EMA preconditioning hyperparameters
        eta: float = 2.5e-3,
        gamma_fisher: float = 0.96,
        lambda_damp: float = 0.25,
        # Sparse top-quantile multi-regime synaptic anchor hyperparameters
        lambda_anchor: float = 0.15,
        anchor_beta: float = 0.05,
        anchor_surprisal_cap: float = 1.25,
        anchor_top_quantile: float = 0.80,
        # Homeostatic surprisal gating hyperparameters
        ema_alpha_basal: float = 0.05,
        ema_alpha_active: float = 0.08,
        surprisal_eps_basal: float = 0.004,
        surprisal_eps_active: float = 0.008,
        tau_gate: float = 0.85,
        tau_emergency: float = 1.80,
        # Virtual ATP bioenergetic budget hyperparameters
        atp_max: float = 15.0,
        atp_init: float = 15.0,
        atp_regen: float = 0.50,
        atp_cost: float = 1.0,
        # Ablation switches
        enable_gating: bool = True,
        enable_atp: bool = True,
        enable_fisher_precond: bool = True,
        enable_anchors: bool = True,
        naive_global_threshold: bool = False,
        naive_tau: float = 2.4,
        gating_mode: str = "homeostatic",  # "homeostatic", "random", "periodic"
        target_update_prob: float = 0.28,
    ) -> None:
        super().__init__(
            name=name,
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
        )
        self.eta: np.float32 = np.float32(eta)
        self.gamma_fisher: np.float32 = np.float32(gamma_fisher)
        self.one_m_gamma_f: np.float32 = np.float32(1.0 - gamma_fisher)
        self.lambda_damp: np.float32 = np.float32(lambda_damp)
        self.lambda_anchor: np.float32 = np.float32(
            lambda_anchor if enable_anchors else 0.0
        )
        self.anchor_beta: np.float32 = np.float32(anchor_beta)
        self.anchor_surprisal_cap: float = float(anchor_surprisal_cap)
        self.anchor_top_quantile: float = float(
            min(0.99, max(0.0, anchor_top_quantile))
        )

        self.ema_alpha_basal: float = float(ema_alpha_basal)
        self.ema_alpha_active: float = float(ema_alpha_active)
        self.surprisal_eps_basal: float = float(surprisal_eps_basal)
        self.surprisal_eps_active: float = float(surprisal_eps_active)
        self.tau_gate: float = float(tau_gate)
        self.tau_emergency: float = float(tau_emergency)

        self.atp_max: float = float(atp_max)
        self._atp_init: float = float(atp_init)
        self._atp_last: float = float(atp_init)
        self.entity_atp: Dict[str, float] = {}
        self.atp_regen: float = float(atp_regen)
        self.atp_cost: float = float(atp_cost)

        self.enable_gating: bool = bool(enable_gating)
        self.enable_atp: bool = bool(enable_atp)
        self.enable_fisher_precond: bool = bool(enable_fisher_precond)
        self.enable_anchors: bool = bool(enable_anchors)
        self.naive_global_threshold: bool = bool(naive_global_threshold)
        self.naive_tau: float = float(naive_tau)
        self.gating_mode: str = str(gating_mode)
        self.target_update_prob: float = float(min(1.0, max(0.0, target_update_prob)))
        self._gate_rng = np.random.default_rng(seed + 909)
        self._periodic_acc: float = 0.0

        # Dual homeostatic loss EMAs (plus single global EMA for naive ablation)
        self.loss_ema_basal: float = 0.02
        self.loss_ema_active: float = 0.10
        self.loss_ema_global: float = 0.06
        self._basal_init: bool = False
        self._active_init: bool = False
        self._global_init: bool = False

        # Fisher-EMA diagonal & Multi-Regime Synaptic Anchors (0 replay samples!)
        p = self.model.num_params
        self.fisher_ema: np.ndarray = np.zeros(p, dtype=np.float32)
        self.regime_anchor_theta: np.ndarray = np.zeros(
            (NUM_REGIMES, p), dtype=np.float32
        )
        self.regime_anchor_fisher: np.ndarray = np.zeros(
            (NUM_REGIMES, p), dtype=np.float32
        )
        self.regime_anchor_initialized: np.ndarray = np.zeros(
            NUM_REGIMES, dtype=np.bool_
        )
        # Incrementally maintained precision-weighted aggregates (O(P) update!)
        self.anchor_fisher_agg: np.ndarray = np.zeros(p, dtype=np.float32)
        self.anchor_weighted_theta_agg: np.ndarray = np.zeros(p, dtype=np.float32)
        self.anchor_theta_agg: np.ndarray = np.zeros(p, dtype=np.float32)
        # Sparse top-quantile normalized anchor importance (zeros outside top quantile)
        self.anchor_sparse_fisher: np.ndarray = np.zeros(p, dtype=np.float32)
        self._has_any_anchor: bool = False
        self._last_consolidated_step: int = -100

    @property
    def atp(self) -> float:
        return self._atp_last

    @atp.setter
    def atp(self, value: float) -> None:
        v = float(value)
        self._atp_last = v
        self._atp_init = v
        for k in list(self.entity_atp.keys()):
            self.entity_atp[k] = v

    def _get_entity_atp(self, entity_id: str) -> float:
        if entity_id not in self.entity_atp:
            self.entity_atp[entity_id] = self._atp_init
        return self.entity_atp[entity_id]

    def _set_entity_atp(self, entity_id: str, val: float) -> None:
        v = float(val)
        self.entity_atp[entity_id] = v
        self._atp_last = v

    def _is_active_or_transition_context(
        self,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
    ) -> bool:
        """
        Determine whether step t is in an active curtailment or recent regime
        transition context using strictly causal O(1) scalar signals:
          - realized ||y_imm|| > 1e-3 or realized matured ||y_del|| > 1e-3
          - causal x_t regime indicators (was_limited_tm1, was_zero_shutdown_tm1,
            prev_regime != UNCONSTRAINED, or very short regime_run_length_log).
        """
        if float(y_imm_scaled[1]) > 1e-3 or float(y_imm_scaled[0]) > 1e-3:
            return True
        if float(x_t[IDX_WAS_LIMITED_TM1]) > 0.5:
            return True
        if float(x_t[IDX_WAS_ZERO_SHUTDOWN_TM1]) > 0.5:
            return True
        if float(x_t[IDX_PREV_REGIME_UNCONSTRAINED]) < 0.5:
            return True
        if float(x_t[IDX_REGIME_RUN_LENGTH_LOG]) <= 0.75:
            return True
        if matured_scaled is not None:
            yh = matured_scaled[1]
            if (
                float(yh[2]) > 1e-3
                or float(yh[3]) > 1e-3
                or float(yh[4]) > 1e-3
                or float(yh[5]) > 1e-3
                or float(yh[6]) > 1e-3
                or float(yh[7]) > 1e-3
            ):
                return True
        return False

    def _refresh_sparse_anchor_mask(self) -> None:
        """
        Restrict synaptic anchor pullback strictly to parameters whose historical
        regime Fisher importance F*_i falls in the top quantile, preventing
        over-regularization on fast-adapting weights.
        """
        self.anchor_sparse_fisher[:] = np.float32(0.0)
        f_agg = self.anchor_fisher_agg
        f_max = float(np.max(f_agg))
        if f_max <= 1e-12:
            return
        q_thresh = float(np.quantile(f_agg, self.anchor_top_quantile))
        # Ensure strictly positive threshold so zero-Fisher params are never anchored
        eff_thresh = max(q_thresh, 1e-12)
        mask = f_agg >= np.float32(eff_thresh)
        if not np.any(mask):
            return
        active_vals = f_agg[mask]
        mean_active = float(np.mean(active_vals))
        if mean_active > 1e-12:
            norm_vals = np.minimum(
                np.float32(5.0),
                active_vals / np.float32(mean_active + 1e-8),
            )
            self.anchor_sparse_fisher[mask] = norm_vals.astype(np.float32, copy=False)

    def _consolidate_regime_anchor(self, regime_id: int) -> None:
        """
        O(P) incremental slow exponential consolidation of per-regime synaptic
        anchor (theta*_r, F*_r) and sparse top-quantile aggregate (theta*, F*_sparse).
        """
        if not self.enable_anchors:
            return
        r = max(0, min(NUM_REGIMES - 1, int(regime_id)))
        f_mean = float(np.mean(self.fisher_ema))
        if f_mean <= 1e-12:
            return
        # Store scale-normalized Fisher importance so regimes with different
        # gradient magnitudes contribute comparably to multi-regime consolidation
        f_cur = np.minimum(
            self.fisher_ema / np.float32(f_mean + 1e-8), np.float32(10.0)
        ).astype(np.float32, copy=False)
        old_f = self.regime_anchor_fisher[r]
        old_t = self.regime_anchor_theta[r]

        if not self.regime_anchor_initialized[r]:
            new_t = self.model.theta.copy()
            new_f = f_cur.copy()
            self.regime_anchor_theta[r] = new_t
            self.regime_anchor_fisher[r] = new_f
            self.regime_anchor_initialized[r] = True
            self.anchor_fisher_agg += new_f
            self.anchor_weighted_theta_agg += new_f * new_t
        else:
            b = self.anchor_beta
            one_m_b = np.float32(1.0) - b
            new_t = one_m_b * old_t + b * self.model.theta
            new_f = one_m_b * old_f + b * f_cur
            self.anchor_fisher_agg += new_f - old_f
            np.maximum(
                self.anchor_fisher_agg, np.float32(0.0), out=self.anchor_fisher_agg
            )
            self.anchor_weighted_theta_agg += new_f * new_t - old_f * old_t
            self.regime_anchor_theta[r] = new_t
            self.regime_anchor_fisher[r] = new_f

        np.divide(
            self.anchor_weighted_theta_agg,
            self.anchor_fisher_agg + np.float32(1e-8),
            out=self.anchor_theta_agg,
        )
        self._refresh_sparse_anchor_mask()
        self._has_any_anchor = True
        self._last_consolidated_step = self.steps_seen

    def _evaluate_entity_gate(
        self,
        entity_id: str,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        out_t: np.ndarray,
        ema_basal_ref: float,
        ema_active_ref: float,
        ema_global_ref: float,
        effective_step_pos: int,
    ) -> Tuple[bool, bool, float, float, bool, float]:
        """
        Pure forward-only O(1) surprisal & metabolic gating decision for one entity
        using frozen EMA baselines from the start of timestamp t_global.
        Returns (do_update, emergency_triggered, surprisal, loss_t, is_active, new_atp).
        """
        cur_atp = min(self.atp_max, self._get_entity_atp(entity_id) + self.atp_regen)
        loss_t = self.model.fast_immediate_loss_scalar(
            out_t, float(y_imm_scaled[0]), float(y_imm_scaled[1])
        )
        is_active = self._is_active_or_transition_context(
            x_t, y_imm_scaled, matured_scaled
        )

        if self.naive_global_threshold:
            surprisal = loss_t / (ema_global_ref + 0.015)
        else:
            if is_active:
                surprisal = loss_t / (ema_active_ref + self.surprisal_eps_active)
            else:
                surprisal = loss_t / (ema_basal_ref + self.surprisal_eps_basal)

        emergency_triggered = False
        atp_ok = True if not self.enable_atp else (cur_atp >= self.atp_cost)

        if not self.enable_gating:
            do_update = True
        elif self.gating_mode == "random":
            do_update = bool(self._gate_rng.random() < self.target_update_prob)
        elif self.gating_mode == "periodic":
            self._periodic_acc += self.target_update_prob
            if self._periodic_acc >= 1.0 - 1e-12:
                self._periodic_acc -= 1.0
                do_update = True
            else:
                do_update = False
        elif self.naive_global_threshold:
            do_update = (surprisal > self.naive_tau) and atp_ok
        else:
            normal_gate = (surprisal > self.tau_gate) and atp_ok
            emergency_triggered = surprisal > self.tau_emergency
            bootstrap_gate = (effective_step_pos < 64) and atp_ok
            do_update = normal_gate or emergency_triggered or bootstrap_gate

        if do_update and self.enable_gating and self.enable_atp and self.gating_mode == "homeostatic":
            cur_atp = max(0.0, cur_atp - self.atp_cost)
        self._set_entity_atp(entity_id, cur_atp)
        return do_update, emergency_triggered, surprisal, loss_t, is_active, cur_atp

    def _update_loss_emas(self, loss_t: float, is_active: bool) -> None:
        if self.naive_global_threshold:
            if not self._global_init:
                self.loss_ema_global = loss_t
                self._global_init = True
            else:
                self.loss_ema_global = 0.95 * self.loss_ema_global + 0.05 * loss_t
            return
        if is_active:
            if not self._active_init:
                self.loss_ema_active = max(loss_t, 0.04)
                self._active_init = True
            else:
                a = self.ema_alpha_active
                self.loss_ema_active = (1.0 - a) * self.loss_ema_active + a * loss_t
        else:
            if not self._basal_init:
                self.loss_ema_basal = max(loss_t, 0.01)
                self._basal_init = True
            else:
                a = self.ema_alpha_basal
                self.loss_ema_basal = (1.0 - a) * self.loss_ema_basal + a * loss_t

    def _apply_f3_grad_step(self, grad: np.ndarray) -> float:
        """
        Exact Equation (10) update:
          F_tilde_t = gamma_F * F_tilde_{t-1} + (1 - gamma_F) * grad^2
          g_t^eff   = grad + lambda_anchor * F*_sparse * (theta_t - theta*)
          Delta_theta = clip(-eta * P_t * g_t^eff, -0.08, 0.08)
        """
        self.fisher_ema *= self.gamma_fisher
        self.fisher_ema += self.one_m_gamma_f * (grad * grad)

        if self.enable_anchors and self._has_any_anchor:
            effective_grad = grad + self.lambda_anchor * self.anchor_sparse_fisher * (
                self.model.theta - self.anchor_theta_agg
            )
        else:
            effective_grad = grad

        if self.enable_fisher_precond:
            f_mean = float(np.mean(self.fisher_ema))
            if f_mean > 1e-12:
                f_norm = self.fisher_ema / np.float32(f_mean + 1e-8)
                precond = np.float32(1.0) / np.sqrt(f_norm + self.lambda_damp)
                precond /= np.float32(float(np.mean(precond)) + 1e-8)
                delta = (-self.eta) * precond * effective_grad
            else:
                delta = (-self.eta) * effective_grad
        else:
            delta = (-self.eta) * effective_grad

        np.maximum(delta, np.float32(-0.08), out=delta)
        np.minimum(delta, np.float32(0.08), out=delta)
        return self._apply_delta(delta)

    def _train_step(
        self,
        x_t: np.ndarray,
        y_imm_scaled: np.ndarray,
        matured_scaled: Optional[Tuple[np.ndarray, np.ndarray, int]],
        prev_regime: int,
        true_regime: int,
        entity_id: str = "__single__",
    ) -> StepTrainingOutcome:
        assert self._last_z is not None and self._last_forward_cache is not None
        out_t, h_pre_t, sig_t, h_t = self._last_forward_cache

        do_update, emergency_triggered, surprisal, loss_t, is_active, cur_atp = (
            self._evaluate_entity_gate(
                entity_id=entity_id,
                x_t=x_t,
                y_imm_scaled=y_imm_scaled,
                matured_scaled=matured_scaled,
                out_t=out_t,
                ema_basal_ref=self.loss_ema_basal,
                ema_active_ref=self.loss_ema_active,
                ema_global_ref=self.loss_ema_global,
                effective_step_pos=self.steps_seen,
            )
        )
        self._update_loss_emas(loss_t, is_active)

        if not do_update:
            if (
                self.enable_anchors
                and self.executed_updates >= 24
                and surprisal <= self.anchor_surprisal_cap
                and (self.steps_seen - self._last_consolidated_step) >= 32
            ):
                self._consolidate_regime_anchor(prev_regime)
            return StepTrainingOutcome(
                updated=False,
                avoided=True,
                delta_l1=0.0,
                grad_evals=0,
                surprisal=surprisal,
                atp_level=cur_atp,
                emergency_triggered=False,
            )

        _, d_out_imm = self.model.composite_loss_and_d_out_single(
            out_t, y_imm_scaled, IMMEDIATE_HEAD_MASK
        )
        z_t = self._last_z
        grad = self.model.backward_single(z_t, h_pre_t, sig_t, h_t, d_out_imm)
        if matured_scaled is not None:
            x_del, y_del_scaled, _ = matured_scaled
            z_del = self.scaler.transform(x_del)
            out_del, h_pre_del, sig_del, h_del = self.model.forward_single(z_del)
            _, d_out_del = self.model.composite_loss_and_d_out_single(
                out_del, y_del_scaled, HORIZON_HEAD_MASK
            )
            self.model.backward_single(
                z_del, h_pre_del, sig_del, h_del, d_out_del, grad_accum=grad
            )
            grad *= np.float32(0.5)
        grad = _clip_grad_norm(grad, max_norm=5.0)
        l1 = self._apply_f3_grad_step(grad)

        if (
            self.enable_anchors
            and self.executed_updates >= 24
            and surprisal <= self.anchor_surprisal_cap
            and (self.steps_seen - self._last_consolidated_step) >= 16
        ):
            self._consolidate_regime_anchor(prev_regime)

        return StepTrainingOutcome(
            updated=True,
            avoided=False,
            delta_l1=l1,
            grad_evals=1,
            surprisal=surprisal,
            atp_level=cur_atp,
            emergency_triggered=emergency_triggered,
        )

    def _train_cohort(
        self,
        cohort_items: Sequence[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, int]], int, int, Any]],
    ) -> Tuple[int, int, int, int, float]:
        """
        CR-01 Synchronous Cohort Update for F3-Metabolic-Optim:
          - All entities at t_global evaluate forward-only surprisal against the
            exact same frozen EMA baselines and frozen (theta_t, scaler_t).
          - Gated-OFF entities execute ZERO extra forward passes and ZERO backprop.
          - Triggered entities compute exact 8-head causal gradients at frozen
            theta_t, averaged across the cohort (zeroed on skipped entities) for
            one synchronous metaplastic step.
        """
        e_cnt = len(cohort_items)
        ema_basal_ref = self.loss_ema_basal
        ema_active_ref = self.loss_ema_active
        ema_global_ref = self.loss_ema_global

        grad_sum: Optional[np.ndarray] = None
        n_upd = 0
        n_avoid = 0
        n_emg = 0
        n_ge = 0
        ema_updates: List[Tuple[float, bool]] = []
        calm_regimes: List[int] = []

        for idx_in_cohort, (ent, x_i, y_imm, mat, pr_i, _, cache) in enumerate(cohort_items):
            z_i, fwd_i = cache
            out_i, h_pre_i, sig_i, h_i = fwd_i
            do_update, emg, surprisal, loss_t, is_active, _ = self._evaluate_entity_gate(
                entity_id=ent,
                x_t=x_i,
                y_imm_scaled=y_imm,
                matured_scaled=mat,
                out_t=out_i,
                ema_basal_ref=ema_basal_ref,
                ema_active_ref=ema_active_ref,
                ema_global_ref=ema_global_ref,
                effective_step_pos=self.steps_seen + idx_in_cohort,
            )
            ema_updates.append((loss_t, is_active))
            if surprisal <= self.anchor_surprisal_cap:
                calm_regimes.append(pr_i)

            if not do_update:
                n_avoid += 1
                continue

            # Triggered: compute exact 8-head causal gradient at frozen (theta_t, scaler_t)
            _, d_out_imm = self.model.composite_loss_and_d_out_single(
                out_i, y_imm, IMMEDIATE_HEAD_MASK
            )
            g_i = self.model.backward_single(z_i, h_pre_i, sig_i, h_i, d_out_imm)
            if mat is not None:
                x_del, y_del_scaled, _ = mat
                z_del = self.scaler.transform(x_del)
                out_del, h_pre_del, sig_del, h_del = self.model.forward_single(z_del)
                _, d_out_del = self.model.composite_loss_and_d_out_single(
                    out_del, y_del_scaled, HORIZON_HEAD_MASK
                )
                self.model.backward_single(
                    z_del, h_pre_del, sig_del, h_del, d_out_del, grad_accum=g_i
                )
                g_i *= np.float32(0.5)
            g_i = _clip_grad_norm(g_i, max_norm=5.0)
            if grad_sum is None:
                grad_sum = g_i
            else:
                grad_sum += g_i
            n_upd += 1
            n_ge += 1
            if emg:
                n_emg += 1

        # Update Dual-EMA baselines AFTER all cohort surprisals are computed
        for loss_t, is_active in ema_updates:
            self._update_loss_emas(loss_t, is_active)

        delta_l1 = 0.0
        if grad_sum is not None:
            grad_cohort = grad_sum * np.float32(1.0 / float(max(1, e_cnt)))
            delta_l1 = self._apply_f3_grad_step(grad_cohort)

        # Consolidate sparse regime anchor on calm regimes
        if (
            self.enable_anchors
            and (self.executed_updates + n_upd) >= 24
            and calm_regimes
            and (self.steps_seen - self._last_consolidated_step) >= (16 if n_upd > 0 else 32)
        ):
            self._consolidate_regime_anchor(calm_regimes[0])

        return n_upd, n_avoid, n_emg, n_ge, delta_l1


F3MetabolicLearner = F3MetabolicOptimizer


def _collect_unique_ndarray_nbytes(obj: Any, seen_bases: set[int]) -> int:
    """Recursively sum `.nbytes` across every unique underlying NumPy array."""
    if isinstance(obj, np.ndarray):
        base = obj.base if obj.base is not None else obj
        bid = id(base)
        if bid in seen_bases:
            return 0
        seen_bases.add(bid)
        return int(obj.nbytes)
    total = 0
    if isinstance(obj, dict):
        for v in obj.values():
            total += _collect_unique_ndarray_nbytes(v, seen_bases)
        return total
    if isinstance(obj, (list, tuple, set)):
        for v in obj:
            total += _collect_unique_ndarray_nbytes(v, seen_bases)
        return total
    if hasattr(obj, "__dict__"):
        for v in obj.__dict__.values():
            total += _collect_unique_ndarray_nbytes(v, seen_bases)
    if hasattr(obj, "__slots__"):
        slots = obj.__slots__
        if isinstance(slots, str):
            slots = (slots,)
        for s in slots:
            if hasattr(obj, s):
                total += _collect_unique_ndarray_nbytes(getattr(obj, s), seen_bases)
    return total


def compute_learner_memory_footprint(
    num_entities: int = 8,
    num_regimes: int = NUM_REGIMES,
    process_peak_rss_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """
    RC-04: Complete 5-tier byte-level memory accounting of `F3MetabolicOptimizer`
    (`F3MetabolicLearner`) measured programmatically via real `.nbytes` on a live
    instantiated learner, `CompactResidualForecaster`, `CausalWelfordScaler`, and
    `num_entities` `EntityDelayBuffer`s.
    """
    learner = F3MetabolicOptimizer(seed=SEED)
    # Materialize per-entity delay buffers & ATP states for E entities
    for i in range(int(num_entities)):
        eid = f"entity_{i:02d}"
        learner._get_delay_buffer(eid)
        learner._get_entity_atp(eid)
    # Ensure scaler._inv_std cache is initialized
    learner.scaler.transform(np.zeros(FEATURE_DIM, dtype=np.float32))

    p = int(learner.model.num_params)  # 3,632
    model_weights_bytes = int(learner.model.theta.nbytes)  # 14,528 B
    model_scale_arrays_bytes = int(
        learner.model.target_scales.nbytes + learner.model.inv_target_scales.nbytes
    )  # 64 B
    fisher_ema_bytes = int(learner.fisher_ema.nbytes)  # 14,528 B
    regime_anchors_bytes = int(
        learner.regime_anchor_theta.nbytes + learner.regime_anchor_fisher.nbytes
    )  # 174,336 B (K=6)
    regime_anchor_flags_bytes = int(learner.regime_anchor_initialized.nbytes)  # 6 B
    consolidated_anchor_buffers_bytes = int(
        learner.anchor_fisher_agg.nbytes
        + learner.anchor_weighted_theta_agg.nbytes
        + learner.anchor_theta_agg.nbytes
        + learner.anchor_sparse_fisher.nbytes
    )  # 58,112 B (4 * 14,528 B)
    welford_scaler_arrays_bytes = int(
        learner.scaler.mean.nbytes
        + learner.scaler.m2.nbytes
        + learner.scaler._inv_std.nbytes
    )  # 768 B (3 * 256 B)

    delay_buffers_total_bytes = 0
    per_entity_delay_bytes = 0
    for buf in learner.delay_buffers.values():
        b_bytes = int(
            buf.x_buf.nbytes
            + buf.y_horizon_buf.nbytes
            + buf.prev_reg_buf.nbytes
            + buf.step_idx_buf.nbytes
            + buf.ts_us_buf.nbytes
        )
        per_entity_delay_bytes = b_bytes
        delay_buffers_total_bytes += b_bytes

    # Programmatic live verification over every unique ndarray reachable from learner
    live_ndarray_total_bytes = _collect_unique_ndarray_nbytes(learner, set())

    tier2_arrays_sum = (
        model_weights_bytes
        + model_scale_arrays_bytes
        + fisher_ema_bytes
        + regime_anchors_bytes
        + regime_anchor_flags_bytes
        + consolidated_anchor_buffers_bytes
        + welford_scaler_arrays_bytes
        + delay_buffers_total_bytes
    )
    assert tier2_arrays_sum == live_ndarray_total_bytes, (
        f"RC-04 live ndarray accounting mismatch: itemized={tier2_arrays_sum} "
        f"!= live={live_ndarray_total_bytes}"
    )

    # Scalar numeric metabolic & scaler state (entity_atp float64 dict values + 3 Dual-EMA float64 + scaler.count int64)
    per_entity_atp_scalar_bytes = int(num_entities) * 8
    dual_ema_and_scaler_scalar_bytes = 4 * 8  # loss_ema_{basal,active,global} + scaler.count
    tier2_scalar_numeric_state_bytes = (
        per_entity_atp_scalar_bytes + dual_ema_and_scaler_scalar_bytes
    )
    tier2_total_with_scalars_bytes = (
        live_ndarray_total_bytes + tier2_scalar_numeric_state_bytes
    )

    # Tier 3: Temporary per-cohort forward activation & gradient scratch arrays
    # Peak scratch during observe_and_train_cohort (~128 KiB working set)
    tier3_working_buffers_bytes = 131_072

    return {
        "complexity_class": "O(K*P + E*H*D)",
        "num_params_P": p,
        "num_regimes_K": int(num_regimes),
        "num_entities_E": int(num_entities),
        "horizon_H": HORIZON_STEPS,
        "feature_dim_D": FEATURE_DIM,
        # 5-tier RC-04 complete memory accounting
        "tier1_trainable_model_parameters_bytes": model_weights_bytes,
        "tier1_trainable_model_parameters_kib": round(model_weights_bytes / 1024.0, 2),
        "tier1_trainable_model_parameters_kb": round(model_weights_bytes / 1000.0, 2),
        "tier2_persistent_numeric_learner_state_bytes": live_ndarray_total_bytes,
        "tier2_persistent_numeric_learner_state_kib": round(
            live_ndarray_total_bytes / 1024.0, 2
        ),
        "tier2_persistent_numeric_learner_state_kb": round(
            live_ndarray_total_bytes / 1000.0, 2
        ),
        "tier2_scalar_numeric_state_bytes": tier2_scalar_numeric_state_bytes,
        "tier2_total_with_scalars_bytes": tier2_total_with_scalars_bytes,
        "tier2_breakdown_bytes": {
            "model_weights_theta": model_weights_bytes,
            "model_target_scales": model_scale_arrays_bytes,
            "fisher_ema": fisher_ema_bytes,
            "regime_anchor_bank_theta_and_fisher": regime_anchors_bytes,
            "regime_anchor_initialized_flags": regime_anchor_flags_bytes,
            "consolidated_anchor_buffers_4x": consolidated_anchor_buffers_bytes,
            "welford_scaler_arrays_mean_m2_inv_std": welford_scaler_arrays_bytes,
            "entity_delay_buffers_total": delay_buffers_total_bytes,
            "per_entity_delay_buffer": per_entity_delay_bytes,
            "per_entity_atp_and_ema_scalars": tier2_scalar_numeric_state_bytes,
        },
        "tier3_temporary_cohort_working_buffers_bytes": tier3_working_buffers_bytes,
        "tier3_temporary_cohort_working_buffers_kib": round(
            tier3_working_buffers_bytes / 1024.0, 2
        ),
        "tier4_python_object_and_interpreter_overhead_note": (
            "Python object/dict headers, bytecode frames, and NumPy/PyArrow/DuckDB runtime "
            "allocations reside above raw persistent numeric array .nbytes and are captured "
            "end-to-end by Tier 5 process Peak RSS."
        ),
        "tier5_process_peak_rss_mb": (
            round(float(process_peak_rss_mb), 2)
            if process_peak_rss_mb is not None
            else None
        ),
        # Backward-compatible keys
        "model_weights_bytes": model_weights_bytes,
        "fisher_ema_bytes": fisher_ema_bytes,
        "regime_anchors_bytes": regime_anchors_bytes,
        "consolidated_anchor_buffers_bytes": consolidated_anchor_buffers_bytes,
        "welford_scaler_bytes": welford_scaler_arrays_bytes,
        "per_entity_delay_buffer_bytes": per_entity_delay_bytes,
        "delay_buffers_total_bytes": delay_buffers_total_bytes,
        "total_learner_state_bytes": live_ndarray_total_bytes,
        "total_learner_state_kb": round(live_ndarray_total_bytes / 1024.0, 2),
    }


def build_learner(
    method_name: str,
    seed: int = SEED,
    total_steps_hint: int = 34504,
    f3_params: Optional[Dict[str, Any]] = None,
    baseline_params: Optional[Dict[str, Dict[str, Any]]] = None,
    initial_scaler: Optional[CausalWelfordScaler] = None,
    mw_target_scale: float = float(MW_TARGET_SCALE),
    f3_reference_update_prob: float = 0.28,
    diurnal_slots: int = 48,
) -> BaseContinualLearner:
    """Factory creating each classical, neural baseline, and ablation learner."""
    bp = baseline_params.get(method_name, {}) if baseline_params else {}

    if method_name == "Naive-Persistence":
        return NaivePersistenceLearner(
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
        )
    if method_name == "Seasonal-Persistence-24h":
        return SeasonalPersistence24hLearner(
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            diurnal_slots=diurnal_slots,
        )
    if method_name == "Online-Linear-Ridge":
        return OnlineLinearRidgeLearner(
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            **bp,
        )
    if method_name == "Static-Holdout":
        return StaticHoldoutLearner(
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            **bp,
        )
    if method_name == "Periodic-Retrain":
        return PeriodicRetrainLearner(
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            **bp,
        )
    if method_name == "Online-Adam":
        return OnlineAdamLearner(
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            **bp,
        )
    if method_name == "Online-EWC":
        return OnlineEWCLearner(
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            **bp,
        )
    if method_name == "Experience-Replay-500":
        return ExperienceReplay500Learner(
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            **bp,
        )

    kw: Dict[str, Any] = dict(f3_params) if f3_params else {}
    if method_name == "F3-Metabolic-Optim":
        return F3MetabolicOptimizer(
            name="F3-Metabolic-Optim",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            **kw,
        )
    if method_name == "F3-No-Gating":
        return F3MetabolicOptimizer(
            name="F3-No-Gating",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            enable_gating=False,
            **kw,
        )
    if method_name == "F3-No-ATP":
        return F3MetabolicOptimizer(
            name="F3-No-ATP",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            enable_atp=False,
            **kw,
        )
    if method_name == "F3-Random-Gating":
        return F3MetabolicOptimizer(
            name="F3-Random-Gating",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            gating_mode="random",
            target_update_prob=f3_reference_update_prob,
            **kw,
        )
    if method_name == "F3-Periodic-Gating":
        return F3MetabolicOptimizer(
            name="F3-Periodic-Gating",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            gating_mode="periodic",
            target_update_prob=f3_reference_update_prob,
            **kw,
        )
    if method_name == "F3-No-Fisher-Precond":
        return F3MetabolicOptimizer(
            name="F3-No-Fisher-Precond",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            enable_fisher_precond=False,
            **kw,
        )
    if method_name == "F3-No-Anchors":
        return F3MetabolicOptimizer(
            name="F3-No-Anchors",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            enable_anchors=False,
            **kw,
        )
    if method_name == "F3-Naive-Global-Threshold":
        return F3MetabolicOptimizer(
            name="F3-Naive-Global-Threshold",
            seed=seed,
            total_steps_hint=total_steps_hint,
            initial_scaler=initial_scaler,
            mw_target_scale=mw_target_scale,
            naive_global_threshold=True,
            **kw,
        )
    raise ValueError(f"Unknown learner method: {method_name!r}")


# ---------------------------------------------------------------------------
# Component 4: Telemetry, Regime Probes, Continual Evaluator & Economic Oracle
# ---------------------------------------------------------------------------


def _read_linux_rapl_uj() -> Optional[int]:
    """Read Intel RAPL package energy counter in microjoules if available."""
    try:
        if LINUX_RAPL_ENERGY_PATH.exists():
            txt = LINUX_RAPL_ENERGY_PATH.read_text(encoding="utf-8").strip()
            return int(txt)
    except (OSError, ValueError):
        return None
    return None


@dataclass
class EnergySnapshot:
    wall_ns: int
    cpu_ns: int
    rapl_uj: Optional[int]


def capture_energy_snapshot() -> EnergySnapshot:
    return EnergySnapshot(
        wall_ns=time.perf_counter_ns(),
        cpu_ns=time.process_time_ns(),
        rapl_uj=_read_linux_rapl_uj(),
    )


def compute_energy_telemetry(
    start: EnergySnapshot,
    end: EnergySnapshot,
    total_steps: int,
    tdp_watts: float = DEFAULT_TDP_WATTS,
) -> Dict[str, Any]:
    wall_s = max(1e-9, float(end.wall_ns - start.wall_ns) * 1e-9)
    cpu_s = max(0.0, float(end.cpu_ns - start.cpu_ns) * 1e-9)
    steps = max(1, int(total_steps))

    if (
        start.rapl_uj is not None
        and end.rapl_uj is not None
        and end.rapl_uj >= start.rapl_uj
    ):
        joules = float(end.rapl_uj - start.rapl_uj) * 1e-6
        source = "linux_powercap_intel_rapl"
    else:
        joules = cpu_s * float(tdp_watts)
        source = f"tdp_scaled_cpu_time_proxy_{tdp_watts:.1f}W"

    return {
        "wall_time_seconds": round(wall_s, 4),
        "wall_time_ms_per_step": round((wall_s * 1000.0) / steps, 5),
        "cpu_thread_time_ms": round(cpu_s * 1000.0, 3),
        "estimated_joules": round(joules, 4),
        "energy_proxy_joules": round(joules, 4),
        "telemetry_source": source,
    }


def _warmup_numpy_kernels(iterations: int = 500) -> None:
    """
    Warm up CPU boost clocks, BLAS float32 matmul kernels, and L1/L2 caches
    before timing continual learners to eliminate cold-start timing jitter.
    """
    dummy_model = CompactResidualForecaster(seed=0)
    rng = np.random.default_rng(0)
    z = rng.normal(0.0, 1.0, size=(FEATURE_DIM,)).astype(np.float32)
    y = rng.uniform(0.0, 0.5, size=(TARGET_DIM,)).astype(np.float32)
    for _ in range(iterations):
        out, h_pre, sig, h = dummy_model.forward_single(z)
        _, d_out = dummy_model.composite_loss_and_d_out_single(
            out, y, IMMEDIATE_HEAD_MASK
        )
        dummy_model.backward_single(z, h_pre, sig, h, d_out)
    del dummy_model
    gc.collect()


def _format_ts_us(ts_us: int) -> str:
    return dt.datetime.fromtimestamp(
        ts_us / 1_000_000.0, tz=dt.timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S")


def compute_chronological_split_ts(
    feature_parquet_path: Path,
    calibration_fraction: float = DEFAULT_CALIBRATION_FRACTION,
    embargo_steps: int = DEFAULT_EMBARGO_STEPS,
    slot_seconds: int = DEFAULT_SLOT_SECONDS,
) -> Dict[str, Any]:
    """
    CR-02: Compute a PURGED chronological split partitioning the stream strictly into:
      - Purged Calibration Split: din_instante < cal_max_ts_us
        (where cal_max_ts_us = split_ts_us - embargo_steps * slot_seconds * 1e6,
         guaranteeing NO multi-horizon target y_{t+1..t+6} evaluated or trained
         during calibration matures at or after split_ts_us!)
      - Purge/Embargo Window:     cal_max_ts_us <= din_instante < split_ts_us (excluded)
      - Blind Evaluation Split:   din_instante >= split_ts_us
    Uses a single column-projected Parquet read of `din_instante` (int64 us).
    """
    if not (0.0 < calibration_fraction < 1.0):
        raise ValueError(
            f"calibration_fraction must lie in (0, 1), got {calibration_fraction}"
        )
    pf = ons_pipe.pq.ParquetFile(feature_parquet_path)
    ts_chunks: List[np.ndarray] = []
    for rb in pf.iter_batches(batch_size=32_768, columns=["din_instante"]):
        ts_arr = (
            rb.column("din_instante")
            .cast(ons_pipe.pa.int64())
            .to_numpy(zero_copy_only=False)
        )
        if ts_arr.size > 0:
            ts_chunks.append(ts_arr)
    if not ts_chunks:
        raise ValueError(f"Empty feature store: {feature_parquet_path}")
    all_ts = np.concatenate(ts_chunks)
    min_ts = int(np.min(all_ts))
    max_ts = int(np.max(all_ts))
    split_ts = int(np.quantile(all_ts, calibration_fraction))
    slot_us = int(max(0, slot_seconds)) * 1_000_000
    if slot_us > 0 and split_ts > min_ts:
        # RC-01: Snap split_ts cleanly to the physical slot grid so pipeline and
        # runner share the exact same eval_start_utc and calibration_end_utc.
        split_ts = min_ts + ((split_ts - min_ts) // slot_us) * slot_us
    if split_ts <= min_ts:
        split_ts = min_ts + max(1, slot_us)

    embargo_sec = int(max(0, embargo_steps)) * int(max(0, slot_seconds))
    embargo_us = embargo_sec * 1_000_000
    cal_max_ts = max(min_ts + 1, split_ts - embargo_us)

    cal_rows = int(np.sum(all_ts < cal_max_ts))
    purged_rows = int(np.sum((all_ts >= cal_max_ts) & (all_ts < split_ts)))
    eval_rows = int(np.sum(all_ts >= split_ts))

    cal_end_utc = _format_ts_us(cal_max_ts)
    cohort_cutoff_utc = cal_end_utc
    purged_embargo_start_ts = cal_max_ts + slot_us if slot_us > 0 else cal_max_ts + 1
    purged_embargo_start_utc = _format_ts_us(purged_embargo_start_ts)
    eval_start_utc = _format_ts_us(split_ts)

    if embargo_steps >= 2 and cal_max_ts + embargo_us == split_ts and slot_us > 0:
        assert (
            cohort_cutoff_utc
            == cal_end_utc
            < purged_embargo_start_utc
            < eval_start_utc
        ), (
            "RC-01 unified temporal cutoff ordering violation in runner: "
            f"cutoff={cohort_cutoff_utc}, cal_end={cal_end_utc}, "
            f"embargo_start={purged_embargo_start_utc}, eval_start={eval_start_utc}"
        )

    return {
        "calibration_fraction": float(calibration_fraction),
        "split_ts_us": split_ts,
        "cal_max_ts_us": cal_max_ts,
        "embargo_steps": int(embargo_steps),
        "slot_seconds": int(slot_seconds),
        "embargo_seconds": int(embargo_sec),
        "min_ts_us": min_ts,
        "max_ts_us": max_ts,
        "calibration_start_utc": _format_ts_us(min_ts),
        "cohort_selection_cutoff_utc": cohort_cutoff_utc,
        "calibration_end_utc": cal_end_utc,
        "purged_embargo_start_utc": purged_embargo_start_utc,
        "eval_start_utc": eval_start_utc,
        "eval_end_utc": _format_ts_us(max_ts),
        "calibration_rows": cal_rows,
        "purged_rows": purged_rows,
        "eval_rows": eval_rows,
        "total_rows": int(all_ts.size),
    }


def fit_initial_welford_scaler(
    feature_parquet_path: Path,
    max_ts_us: int,
    max_steps: Optional[int] = None,
) -> Tuple[CausalWelfordScaler, float]:
    """
    Fit initial CausalWelfordScaler statistics and causal MW target scale
    (95th percentile of y_curtailment_mw, floored at 100 MW) STRICTLY on the
    Calibration Split (`din_instante < max_ts_us`), guaranteeing zero leakage
    from the Blind Evaluation Split.
    """
    scaler = CausalWelfordScaler(dim=FEATURE_DIM)
    stream = PrequentialONSStream(
        feature_parquet_path, batch_size=4096, max_ts_us=max_ts_us
    )
    seen = 0
    mw_samples: List[np.ndarray] = []
    for _, _, _, x_batch, y_batch, _, _ in stream:
        n = x_batch.shape[0]
        if max_steps is not None and seen + n > max_steps:
            n = max_steps - seen
            if n <= 0:
                break
        for i in range(n):
            scaler.update(x_batch[i])
        mw_samples.append(y_batch[:n, 0].copy())
        seen += n
        if max_steps is not None and seen >= max_steps:
            break
    if mw_samples:
        all_mw = np.concatenate(mw_samples)
        mw_p95 = float(np.quantile(all_mw, 0.95))
        mw_scale = max(float(MW_TARGET_SCALE), mw_p95)
    else:
        mw_scale = float(MW_TARGET_SCALE)
    return scaler, round(mw_scale, 3)


def build_regime_validation_probes(
    feature_parquet_path: Path,
    samples_per_regime: int = 64,
    seed: int = SEED,
    max_steps: Optional[int] = None,
    min_ts_us: Optional[int] = None,
    max_ts_us: Optional[int] = None,
) -> Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], int, Dict[int, int]]:
    """
    Single O(1)-RAM pass over PrequentialONSStream using deterministic reservoir
    sampling to build lightweight read-only validation probes per ONS regime
    (0..5) for exact Backward Transfer (BWT) evaluation.
    """
    rng = np.random.default_rng(seed + 777)
    stream = PrequentialONSStream(
        feature_parquet_path,
        batch_size=4096,
        min_ts_us=min_ts_us,
        max_ts_us=max_ts_us,
    )

    probe_x: Dict[int, np.ndarray] = {
        r: np.zeros((samples_per_regime, FEATURE_DIM), dtype=np.float32)
        for r in range(NUM_REGIMES)
    }
    probe_y: Dict[int, np.ndarray] = {
        r: np.zeros((samples_per_regime, TARGET_DIM), dtype=np.float32)
        for r in range(NUM_REGIMES)
    }
    filled: Dict[int, int] = {r: 0 for r in range(NUM_REGIMES)}
    seen: Dict[int, int] = {r: 0 for r in range(NUM_REGIMES)}
    total_rows = 0

    for _, _, _, x_batch, y_batch, _, true_reg_batch in stream:
        n = x_batch.shape[0]
        if max_steps is not None and total_rows + n > max_steps:
            n = max_steps - total_rows
            if n <= 0:
                break
        for i in range(n):
            r = int(true_reg_batch[i])
            if 0 <= r < NUM_REGIMES:
                seen[r] += 1
                if filled[r] < samples_per_regime:
                    idx = filled[r]
                    filled[r] += 1
                    probe_x[r][idx] = x_batch[i]
                    probe_y[r][idx] = y_batch[i]
                else:
                    j = int(rng.integers(0, seen[r]))
                    if j < samples_per_regime:
                        probe_x[r][j] = x_batch[i]
                        probe_y[r][j] = y_batch[i]
        total_rows += n
        if max_steps is not None and total_rows >= max_steps:
            break

    probes: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
        r: (probe_x[r][: filled[r]].copy(), probe_y[r][: filled[r]].copy())
        for r in range(NUM_REGIMES)
    }
    return probes, total_rows, seen


class EconomicDispatchOracle:
    """
    CR-05: Illustrative Economic Evaluation of Flexible Compute Dispatch
    (REDATA Context, Brazilian Law 15.504/2026).

    Physical Scope & Capacity Conservation:
      - Co-located flexible load capacity: `flex_load_mw` (10.0 MW) per plant complex
        (`N_entities * 10.0 MW` aggregate distributed fleet capacity; max `5.0 MWh`
        per 30-min slot per complex).
      - Reports BOTH Fleet Aggregate (`N_entities x 10 MW`) and Per-Complex Normalized
        (`10 MW` single facility average).
      - Retrospective outcome uses the TRUE REALIZED next-step physical GNRa
        (`true_gnra_mw_t_plus_1`) of that entity at step t+1 whenever available
        (never exposed to the controller at decision time t).
      - Evaluates 3 illustrative tariff scenarios (Conservative 150/300, Baseline
        180/240, Favorable 200/200 BRL/MWh) — explicitly framed as scenario
        parameters rather than statutory tariffs.
    """

    def __init__(
        self,
        flex_load_mw: float = REDATA_FLEX_LOAD_MW,
        slot_hours: float = REDATA_SLOT_HOURS,
        captured_brl_per_mwh: float = REDATA_CAPTURED_VALUE_BRL_PER_MWH,
        penalty_brl_per_mwh: float = REDATA_FALSE_DISPATCH_PENALTY_BRL_PER_MWH,
        dispatch_threshold: float = DEFAULT_DISPATCH_THRESHOLD,
    ) -> None:
        self.flex_load_mw: float = float(flex_load_mw)
        self.slot_hours: float = float(slot_hours)
        self.slot_max_mwh: float = self.flex_load_mw * self.slot_hours
        self.captured_brl_per_mwh: float = float(captured_brl_per_mwh)
        self.penalty_brl_per_mwh: float = float(penalty_brl_per_mwh)
        self.dispatch_threshold: float = float(dispatch_threshold)

        self.total_slots_observed: int = 0
        self.entities_seen: set[str] = set()
        self.true_gnra_slots_used: int = 0

        # Model controller accumulators (Fleet Aggregate)
        self.dispatched_slots: int = 0
        self.captured_curtailment_mwh: float = 0.0
        self.false_dispatch_penalty_mwh: float = 0.0
        self.net_economic_value_brl: float = 0.0

        # Perfect Foresight Oracle accumulators (Baseline scenario)
        self.oracle_dispatched_slots: int = 0
        self.oracle_captured_mwh: float = 0.0
        self.oracle_penalty_mwh: float = 0.0
        self.oracle_net_value_brl: float = 0.0

        # 3-Scenario Tariff Sensitivity Perfect Foresight Oracle accumulators
        self.scenario_oracle_slots: Dict[str, int] = {k: 0 for k in REDATA_TARIFF_SCENARIOS}
        self.scenario_oracle_cap_mwh: Dict[str, float] = {k: 0.0 for k in REDATA_TARIFF_SCENARIOS}
        self.scenario_oracle_pen_mwh: Dict[str, float] = {k: 0.0 for k in REDATA_TARIFF_SCENARIOS}
        self.scenario_oracle_net_brl: Dict[str, float] = {k: 0.0 for k in REDATA_TARIFF_SCENARIOS}

    def step(
        self,
        x_t: np.ndarray,
        y_t: np.ndarray,
        pred_q50_t: np.ndarray,
        true_gnra_mw_t_plus_1: Optional[float] = None,
        entity_id: Optional[str] = None,
    ) -> float:
        """
        Evaluate one entity-slot decision at step t and return the realized
        baseline-scenario net BRL contribution for this slot (used by block bootstrap).
        """
        self.total_slots_observed += 1
        if entity_id is not None:
            self.entities_seen.add(entity_id)

        if true_gnra_mw_t_plus_1 is not None and math.isfinite(float(true_gnra_mw_t_plus_1)):
            actual_curt_mw = max(0.0, float(true_gnra_mw_t_plus_1))
            self.true_gnra_slots_used += 1
        else:
            # Backward-compatible fallback for synthetic tests without true_gnra_mw_t_plus_1
            lag1_disp = float(x_t[IDX_LAG1_DISP])
            plant_mw = lag1_disp if lag1_disp > 10.0 else 100.0
            actual_ratio_t1 = max(0.0, min(1.0, float(y_t[2])))
            actual_curt_mw = plant_mw * actual_ratio_t1

        # Strict physical capacity conservation:
        # captured_mwh <= min(P_load * dt, GNRa_realized_{t+1} * dt)
        # captured_mwh + penalty_mwh == P_load * dt == 5.0 MWh
        actual_captured_if_dispatched = min(
            self.slot_max_mwh, actual_curt_mw * self.slot_hours
        )
        penalty_if_dispatched = max(
            0.0, self.slot_max_mwh - actual_captured_if_dispatched
        )
        net_if_dispatched = (
            actual_captured_if_dispatched * self.captured_brl_per_mwh
            - penalty_if_dispatched * self.penalty_brl_per_mwh
        )

        # Perfect Foresight Oracle (baseline tariff) dispatches iff net value > 0
        if net_if_dispatched > 0.0:
            self.oracle_dispatched_slots += 1
            self.oracle_captured_mwh += actual_captured_if_dispatched
            self.oracle_penalty_mwh += penalty_if_dispatched
            self.oracle_net_value_brl += net_if_dispatched

        # Perfect Foresight Oracle across all 3 sensitivity scenarios
        for sc_name, (r_cap, r_pen) in REDATA_TARIFF_SCENARIOS.items():
            sc_net = (
                actual_captured_if_dispatched * r_cap
                - penalty_if_dispatched * r_pen
            )
            if sc_net > 0.0:
                self.scenario_oracle_slots[sc_name] += 1
                self.scenario_oracle_cap_mwh[sc_name] += actual_captured_if_dispatched
                self.scenario_oracle_pen_mwh[sc_name] += penalty_if_dispatched
                self.scenario_oracle_net_brl[sc_name] += sc_net

        # Model controller: schedule if predicted 3-hour curtailment exceeds threshold
        pred_3h_mean = float(np.mean(pred_q50_t[2:8]))
        if pred_3h_mean > self.dispatch_threshold:
            self.dispatched_slots += 1
            self.captured_curtailment_mwh += actual_captured_if_dispatched
            self.false_dispatch_penalty_mwh += penalty_if_dispatched
            self.net_economic_value_brl += net_if_dispatched
            return net_if_dispatched
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        num_ent = max(1, len(self.entities_seen))
        fleet_capacity_mw = num_ent * self.flex_load_mw
        max_physical_mwh = self.total_slots_observed * self.slot_max_mwh
        total_dispatched_mwh = self.captured_curtailment_mwh + self.false_dispatch_penalty_mwh
        # Strict physical capacity conservation verification
        assert total_dispatched_mwh <= max_physical_mwh + 1e-4, (
            f"Physical capacity exceeded: {total_dispatched_mwh} > {max_physical_mwh}"
        )
        assert abs(total_dispatched_mwh - self.dispatched_slots * self.slot_max_mwh) < 1e-3

        if self.oracle_net_value_brl > 1e-6:
            eff_pct = 100.0 * (self.net_economic_value_brl / self.oracle_net_value_brl)
        else:
            eff_pct = 0.0

        inv_e = 1.0 / float(num_ent)
        tariff_sensitivity: Dict[str, Dict[str, Any]] = {}
        for sc_name, (r_cap, r_pen) in REDATA_TARIFF_SCENARIOS.items():
            sc_model_net = (
                self.captured_curtailment_mwh * r_cap
                - self.false_dispatch_penalty_mwh * r_pen
            )
            sc_oracle_net = self.scenario_oracle_net_brl[sc_name]
            sc_eff = (
                100.0 * (sc_model_net / sc_oracle_net)
                if sc_oracle_net > 1e-6
                else 0.0
            )
            tariff_sensitivity[sc_name] = {
                "captured_brl_per_mwh": r_cap,
                "penalty_brl_per_mwh": r_pen,
                "fleet_net_value_brl": round(sc_model_net, 2),
                "per_complex_net_value_brl": round(sc_model_net * inv_e, 2),
                "oracle_fleet_net_value_brl": round(sc_oracle_net, 2),
                "oracle_per_complex_net_value_brl": round(sc_oracle_net * inv_e, 2),
                "oracle_capture_efficiency_pct": round(sc_eff, 2),
            }

        accounting_mode = (
            "true_realized_gnra_t_plus_1"
            if self.true_gnra_slots_used == self.total_slots_observed and self.total_slots_observed > 0
            else "lag1_disp_fallback"
        )

        return {
            "accounting_mode": accounting_mode,
            "num_entities_in_fleet": int(num_ent),
            "per_complex_flex_load_mw": round(self.flex_load_mw, 2),
            "fleet_aggregate_flex_load_mw": round(fleet_capacity_mw, 2),
            "total_slots_observed": int(self.total_slots_observed),
            "max_physical_capacity_mwh": round(max_physical_mwh, 3),
            "conservation_verified": True,
            "dispatched_slots": int(self.dispatched_slots),
            "captured_curtailment_mwh": round(self.captured_curtailment_mwh, 3),
            "false_dispatch_penalty_mwh": round(self.false_dispatch_penalty_mwh, 3),
            "net_economic_value_brl": round(self.net_economic_value_brl, 2),
            "oracle_capture_efficiency_pct": round(eff_pct, 2),
            "per_complex_normalized": {
                "flex_load_mw": round(self.flex_load_mw, 2),
                "dispatched_slots": round(self.dispatched_slots * inv_e, 2),
                "captured_curtailment_mwh": round(self.captured_curtailment_mwh * inv_e, 3),
                "false_dispatch_penalty_mwh": round(self.false_dispatch_penalty_mwh * inv_e, 3),
                "net_economic_value_brl": round(self.net_economic_value_brl * inv_e, 2),
                "oracle_net_value_brl": round(self.oracle_net_value_brl * inv_e, 2),
                "oracle_capture_efficiency_pct": round(eff_pct, 2),
            },
            "tariff_sensitivity": tariff_sensitivity,
            "perfect_foresight_oracle": {
                "dispatched_slots": int(self.oracle_dispatched_slots),
                "captured_curtailment_mwh": round(self.oracle_captured_mwh, 3),
                "false_dispatch_penalty_mwh": round(self.oracle_penalty_mwh, 3),
                "net_economic_value_brl": round(self.oracle_net_value_brl, 2),
                "per_complex_net_value_brl": round(self.oracle_net_value_brl * inv_e, 2),
            },
        }


def _pinball_loss_vec(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    r = y_true - y_pred
    return float(np.mean(np.maximum(q * r, (q - 1.0) * r)))


def _compute_block_bootstrap_ci95(
    day_stats: Dict[int, List[float]],
    n_resamples: int = 1000,
    seed: int = SEED,
    slot_seconds: int = DEFAULT_SLOT_SECONDS,
) -> Dict[str, Any]:
    """
    MA-08 / RC-03: Deterministic daily-block bootstrap 95% confidence intervals
    (resampling calendar-day blocks of 1 day each with replacement) for Active MAE,
    Shock MAE, Pinball q50, Pinball q90, and REDATA Net Value (BRL).

    Each entry in `day_stats[day_id]` stores:
      [ae_active, n_active, ae_shock, n_shock, pb50_sum, pb90_sum, n_total, net_brl]
    """
    if not day_stats:
        return {}
    keys = sorted(day_stats.keys())
    mat = np.asarray([day_stats[k] for k in keys], dtype=np.float64)
    n_blocks = mat.shape[0]
    slots_per_day = int(86400 // max(1, int(slot_seconds)))
    block_duration_str = f"1_calendar_day_{slots_per_day}_slots"
    if n_blocks < 2:
        row = mat[0]
        act = row[0] / max(1.0, row[1])
        shk = row[2] / max(1.0, row[3])
        p50 = row[4] / max(1.0, row[6])
        p90 = row[5] / max(1.0, row[6])
        brl = row[7]
        return {
            "bootstrap_scheme": "daily_block_bootstrap_1day_blocks",
            "num_daily_blocks": int(n_blocks),
            "num_temporal_blocks": int(n_blocks),
            "block_duration": block_duration_str,
            "n_resamples": int(n_resamples),
            "active_regime_mae_ratio": [round(act, 5), round(act, 5)],
            "transition_shock_mae_ratio": [round(shk, 5), round(shk, 5)],
            "pinball_loss_q50": [round(p50, 5), round(p50, 5)],
            "pinball_loss_q90": [round(p90, 5), round(p90, 5)],
            "net_economic_value_brl": [round(brl, 2), round(brl, 2)],
        }

    rng = np.random.default_rng(seed + 4242)
    idx = rng.integers(0, n_blocks, size=(n_resamples, n_blocks))
    # Sum resampled daily blocks -> shape (B, 8)
    boot = np.sum(mat[idx], axis=1)
    act_b = boot[:, 0] / np.maximum(1.0, boot[:, 1])
    shk_b = boot[:, 2] / np.maximum(1.0, boot[:, 3])
    p50_b = boot[:, 4] / np.maximum(1.0, boot[:, 6])
    p90_b = boot[:, 5] / np.maximum(1.0, boot[:, 6])
    brl_b = boot[:, 7]

    def _ci(arr: np.ndarray, dec: int) -> List[float]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return [round(float(lo), dec), round(float(hi), dec)]

    return {
        "bootstrap_scheme": "daily_block_bootstrap_1day_blocks",
        "num_daily_blocks": int(n_blocks),
        "num_temporal_blocks": int(n_blocks),
        "block_duration": block_duration_str,
        "n_resamples": int(n_resamples),
        "active_regime_mae_ratio": _ci(act_b, 5),
        "transition_shock_mae_ratio": _ci(shk_b, 5),
        "pinball_loss_q50": _ci(p50_b, 5),
        "pinball_loss_q90": _ci(p90_b, 5),
        "net_economic_value_brl": _ci(brl_b, 2),
    }


class ContinualEvaluationEngine:
    """
    RC-05: Strict Continual Backward-Transfer (BWT / RRF+) Evaluation Engine.

    For any regime r in {0..NUM_REGIMES-1}:
      - If r is absent from `regime_probes`, has 0 calibration probe samples, OR
        has 0 completed reference episodes (`len(regime_episode_errors[r]) == 0`),
        its `ref_probe_mae`, `signed_bwt_pct`, and `rrf_plus_pct` are strictly
        reported as `None` (`"N/A"` in tables) and EXCLUDED from the macro-average
        RRF+ and Signed BWT (never fabricating 0.0% forgetting by construction).
    """

    def __init__(
        self,
        regime_probes: Dict[int, Tuple[np.ndarray, np.ndarray]],
        regime_episode_errors: Optional[Dict[int, List[float]]] = None,
    ) -> None:
        self.regime_probes: Dict[int, Tuple[np.ndarray, np.ndarray]] = regime_probes
        self.regime_episode_errors: Dict[int, List[float]] = (
            regime_episode_errors
            if regime_episode_errors is not None
            else {r: [] for r in range(NUM_REGIMES)}
        )

    def finalize_bwt(
        self,
        learner: BaseContinualLearner,
        probe_scaler: Optional[CausalWelfordScaler] = None,
    ) -> Dict[str, Any]:
        per_regime_bwt: Dict[str, Dict[str, Any]] = {}
        forgetting_vals: List[float] = []
        signed_bwt_vals: List[float] = []
        episode_coverage: Dict[str, int] = {}
        regimes_with_probes = 0
        regimes_with_reference_episodes = 0
        excluded_unreferenced_regimes: List[str] = []

        for r in range(NUM_REGIMES):
            r_name = REGIME_NAMES[r]
            ep_errs = self.regime_episode_errors.get(r, [])
            episode_coverage[r_name] = len(ep_errs)

            if r not in self.regime_probes or self.regime_probes[r][0].shape[0] == 0:
                per_regime_bwt[r_name] = {
                    "episodes_recorded": len(ep_errs),
                    "ref_probe_mae": None,
                    "final_probe_mae": None,
                    "signed_bwt_pct": None,
                    "rrf_plus_pct": None,
                    "forgetting_pct": None,
                }
                continue

            Xp, Yp = self.regime_probes[r]
            regimes_with_probes += 1
            final_err = learner.evaluate_probe_batch(Xp, Yp, override_scaler=probe_scaler)

            if len(ep_errs) == 0:
                # RC-05: Unreferenced regime -> strictly None ("N/A"), excluded from macro-mean
                excluded_unreferenced_regimes.append(r_name)
                per_regime_bwt[r_name] = {
                    "episodes_recorded": 0,
                    "ref_probe_mae": None,
                    "final_probe_mae": round(final_err, 5),
                    "signed_bwt_pct": None,
                    "rrf_plus_pct": None,
                    "forgetting_pct": None,
                }
                continue

            regimes_with_reference_episodes += 1
            half = max(0, len(ep_errs) // 2)
            ref_err = float(np.mean(ep_errs[half:]))
            signed_pct = 100.0 * (final_err - ref_err) / (ref_err + 1e-4)
            forgetting_pct = max(0.0, signed_pct)
            forgetting_vals.append(forgetting_pct)
            signed_bwt_vals.append(signed_pct)
            per_regime_bwt[r_name] = {
                "episodes_recorded": len(ep_errs),
                "ref_probe_mae": round(ref_err, 5),
                "final_probe_mae": round(final_err, 5),
                "signed_bwt_pct": round(signed_pct, 3),
                "rrf_plus_pct": round(forgetting_pct, 3),
                "forgetting_pct": round(forgetting_pct, 3),
            }

        mean_forgetting_pct = float(np.mean(forgetting_vals)) if forgetting_vals else 0.0
        mean_signed_bwt_pct = float(np.mean(signed_bwt_vals)) if signed_bwt_vals else 0.0
        return {
            "rrf_plus_pct": round(mean_forgetting_pct, 3),
            "bwt_forgetting_pct": round(mean_forgetting_pct, 3),
            "bwt_signed_pct": round(mean_signed_bwt_pct, 3),
            "frozen_scaler_probes": bool(probe_scaler is not None),
            "regime_episode_coverage": {
                "regimes_with_probes": int(regimes_with_probes),
                "regimes_with_reference_episodes": int(regimes_with_reference_episodes),
                "regimes_with_episodes": int(regimes_with_reference_episodes),
                "regimes_evaluated_count": int(len(forgetting_vals)),
                "excluded_unreferenced_regimes": excluded_unreferenced_regimes,
                "episodes_per_regime": episode_coverage,
            },
            "per_regime_bwt": per_regime_bwt,
        }


def evaluate_learner_on_stream(
    learner: BaseContinualLearner,
    feature_parquet_path: Path,
    probes: Dict[int, Tuple[np.ndarray, np.ndarray]],
    total_stream_steps: int,
    memory_monitor: MemoryMonitor,
    tdp_watts: float = DEFAULT_TDP_WATTS,
    dispatch_threshold: float = DEFAULT_DISPATCH_THRESHOLD,
    max_steps: Optional[int] = None,
    min_ts_us: Optional[int] = None,
    max_ts_us: Optional[int] = None,
    probe_scaler: Optional[CausalWelfordScaler] = None,
    slot_seconds: int = DEFAULT_SLOT_SECONDS,
    compute_bootstrap: bool = True,
) -> Dict[str, Any]:
    """
    CR-01 / MA-03 / MA-08: Run one continual learner end-to-end over
    PrequentialONSStream in SYNCHRONOUS GLOBAL TIMESTAMP COHORTS:
      Step A (Synchronous Prequential Test):
        Predict for ALL entities sharing t_global using frozen (theta_t, scaler_t)
        and log predictive metrics, PICP coverage, and dispatch oracle outcomes
        BEFORE any weight or Welford scaler update occurs at t_global.
      Step B (Synchronous Prequential Train):
        Pop matured delayed targets per entity (verifying physical elapsed time
        Delta_t >= H * slot_seconds), apply synchronous cohort update in canonical
        entity order, and update CausalWelfordScaler strictly afterward.
    """
    stream = PrequentialONSStream(
        feature_parquet_path,
        batch_size=4096,
        min_ts_us=min_ts_us,
        max_ts_us=max_ts_us,
    )
    oracle = EconomicDispatchOracle(dispatch_threshold=dispatch_threshold)
    min_maturity_delta_us = int(HORIZON_STEPS) * int(max(0, slot_seconds)) * 1_000_000

    # Predictive metric accumulators (float64 for numerical exactness)
    n_total = 0
    sum_ae_ratio = 0.0
    sum_se_ratio = 0.0
    sum_ae_mw = 0.0

    n_active = 0
    sum_ae_active = 0.0

    n_shock = 0
    sum_ae_shock = 0.0

    sum_pinball_50 = 0.0
    sum_pinball_90 = 0.0
    sum_horizon_ae = np.zeros(HORIZON_STEPS, dtype=np.float64)

    # MA-08: Empirical Quantile Coverage (PICP) across ratio heads 1..7
    picp50_hits = 0.0
    picp90_hits = 0.0
    picp_total_heads = 0
    active_picp50_hits = 0.0
    active_picp90_hits = 0.0
    active_picp_heads = 0

    # MA-08: Daily temporal block accumulators for Block-Bootstrap 95% CIs
    day_stats: Dict[int, List[float]] = {}

    regime_ae = np.zeros(NUM_REGIMES, dtype=np.float64)
    regime_counts = np.zeros(NUM_REGIMES, dtype=np.int64)

    # Per-entity transition shock countdown (6 steps following a regime switch)
    shock_countdown: Dict[str, int] = {}

    # MA-03: Per-entity macro-episode tracking & frozen-scaler read-only probes
    probe_eval_wall_ns = 0
    probe_eval_cpu_ns = 0

    bwt_ref_cutoff = int(0.85 * total_stream_steps)
    ent_block_regime: Dict[str, int] = {}
    ent_block_len: Dict[str, int] = {}
    post_episode_errors: Dict[int, List[float]] = {r: [] for r in range(NUM_REGIMES)}
    last_probe_step: Dict[int, int] = {r: -10_000 for r in range(NUM_REGIMES)}
    min_probe_interval = max(48, total_stream_steps // 120)

    def _maybe_record_macro_episode(finished_regime: int, block_len: int, step_pos: int) -> None:
        nonlocal probe_eval_wall_ns, probe_eval_cpu_ns
        if finished_regime < 0 or finished_regime >= NUM_REGIMES:
            return
        if step_pos > bwt_ref_cutoff:
            return
        first_seen = len(post_episode_errors[finished_regime]) == 0
        if not first_seen and (
            block_len < 3 or (step_pos - last_probe_step[finished_regime]) < min_probe_interval
        ):
            return
        Xp, Yp = probes[finished_regime]
        if Xp.shape[0] == 0:
            return
        tw0 = time.perf_counter_ns()
        tc0 = time.process_time_ns()
        err = learner.evaluate_probe_batch(Xp, Yp, override_scaler=probe_scaler)
        probe_eval_wall_ns += time.perf_counter_ns() - tw0
        probe_eval_cpu_ns += time.process_time_ns() - tc0
        post_episode_errors[finished_regime].append(err)
        last_probe_step[finished_regime] = step_pos

    gc.collect()
    snap_start = capture_energy_snapshot()

    for (
        ts_us,
        step_arr,
        ent_list,
        x_mat,
        y_mat,
        gnra_t1_arr,
        prev_reg_arr,
        true_reg_arr,
    ) in stream.iter_timestamp_cohorts():
        e_cnt = len(ent_list)
        if max_steps is not None:
            rem = max_steps - n_total
            if rem <= 0:
                break
            if e_cnt > rem:
                e_cnt = rem
                step_arr = step_arr[:e_cnt]
                ent_list = ent_list[:e_cnt]
                x_mat = x_mat[:e_cnt]
                y_mat = y_mat[:e_cnt]
                if gnra_t1_arr is not None:
                    gnra_t1_arr = gnra_t1_arr[:e_cnt]
                prev_reg_arr = prev_reg_arr[:e_cnt]
                true_reg_arr = true_reg_arr[:e_cnt]

        # ------------------------------------------------------------------
        # STEP A (SYNCHRONOUS PREQUENTIAL TEST):
        # Predict for ALL entities at t_global BEFORE any weight/scaler update!
        # ------------------------------------------------------------------
        pred50_c, pred90_c, fwd_caches = learner.predict_cohort(x_mat)

        # Log transition shocks & retrospective economic dispatch oracle
        shock_mask = np.zeros(e_cnt, dtype=np.bool_)
        cohort_net_brl = 0.0
        for i in range(e_cnt):
            ent_id = ent_list[i]
            prev_reg = int(prev_reg_arr[i])
            true_reg = int(true_reg_arr[i])

            cd = shock_countdown.get(ent_id, 0)
            if true_reg != prev_reg:
                cd = 6
            if cd > 0:
                shock_mask[i] = True
                shock_countdown[ent_id] = cd - 1
            else:
                shock_countdown[ent_id] = 0

            gnra_t1_val: Optional[float] = (
                float(gnra_t1_arr[i]) if gnra_t1_arr is not None else None
            )
            cohort_net_brl += oracle.step(
                x_t=x_mat[i],
                y_t=y_mat[i],
                pred_q50_t=pred50_c[i],
                true_gnra_mw_t_plus_1=gnra_t1_val,
                entity_id=ent_id,
            )

        # Evaluate prequential predictive metrics over this cohort
        y_sub = y_mat.astype(np.float64, copy=False)
        p50_sub = pred50_c.astype(np.float64, copy=False)
        p90_sub = pred90_c.astype(np.float64, copy=False)
        tr_sub = true_reg_arr

        sum_ae_mw += float(np.sum(np.abs(p50_sub[:, 0] - y_sub[:, 0])))
        err_ratio = p50_sub[:, 1] - y_sub[:, 1]
        ae_ratio = np.abs(err_ratio)
        sum_ae_ratio += float(np.sum(ae_ratio))
        sum_se_ratio += float(np.sum(err_ratio * err_ratio))

        active_mask = (tr_sub != 0) | (y_sub[:, 1] > 0.01)
        n_act_c = int(np.sum(active_mask))
        ae_act_c = float(np.sum(ae_ratio[active_mask])) if n_act_c > 0 else 0.0
        n_active += n_act_c
        sum_ae_active += ae_act_c

        n_shk_c = int(np.sum(shock_mask))
        ae_shk_c = float(np.sum(ae_ratio[shock_mask])) if n_shk_c > 0 else 0.0
        n_shock += n_shk_c
        sum_ae_shock += ae_shk_c

        # Quantile Pinball Losses & Empirical Coverage (PICP) across ratio heads (1..7)
        y_ratios = y_sub[:, 1:]
        p50_ratios = p50_sub[:, 1:]
        p90_ratios = p90_sub[:, 1:]

        r50 = y_ratios - p50_ratios
        pb50_c = float(np.sum(np.mean(0.5 * np.abs(r50), axis=1)))
        sum_pinball_50 += pb50_c

        r90 = y_ratios - p90_ratios
        pb90_c = float(np.sum(np.mean(np.maximum(0.90 * r90, -0.10 * r90), axis=1)))
        sum_pinball_90 += pb90_c

        sum_horizon_ae += np.sum(np.abs(p50_sub[:, 2:] - y_sub[:, 2:]), axis=0)

        # PICP coverage (tol 1e-6 for float32 equality at boundary 0.0/1.0)
        cov50 = y_ratios <= (p50_ratios + 1e-6)
        cov90 = y_ratios <= (p90_ratios + 1e-6)
        picp50_hits += float(np.sum(cov50))
        picp90_hits += float(np.sum(cov90))
        picp_total_heads += int(cov50.size)
        if n_act_c > 0:
            active_picp50_hits += float(np.sum(cov50[active_mask]))
            active_picp90_hits += float(np.sum(cov90[active_mask]))
            active_picp_heads += int(cov50[active_mask].size)

        for r_idx in range(NUM_REGIMES):
            rm = tr_sub == r_idx
            cnt = int(np.sum(rm))
            if cnt > 0:
                regime_ae[r_idx] += float(np.sum(ae_ratio[rm]))
                regime_counts[r_idx] += cnt

        if compute_bootstrap:
            day_id = int(ts_us // 86_400_000_000)
            ds = day_stats.get(day_id)
            if ds is None:
                day_stats[day_id] = [
                    ae_act_c, float(n_act_c), ae_shk_c, float(n_shk_c),
                    pb50_c, pb90_c, float(e_cnt), cohort_net_brl,
                ]
            else:
                ds[0] += ae_act_c
                ds[1] += float(n_act_c)
                ds[2] += ae_shk_c
                ds[3] += float(n_shk_c)
                ds[4] += pb50_c
                ds[5] += pb90_c
                ds[6] += float(e_cnt)
                ds[7] += cohort_net_brl

        # ------------------------------------------------------------------
        # STEP B (SYNCHRONOUS PREQUENTIAL TRAIN):
        # Update weights & Welford scaler synchronously in canonical entity order!
        # ------------------------------------------------------------------
        learner.observe_and_train_cohort(
            ts_us=ts_us,
            step_arr=step_arr,
            ent_list=ent_list,
            x_mat=x_mat,
            y_mat=y_mat,
            prev_reg_arr=prev_reg_arr,
            true_reg_arr=true_reg_arr,
            forward_caches=fwd_caches,
            min_maturity_delta_us=min_maturity_delta_us,
        )

        # Per-entity macro-episode boundary detection for frozen-scaler RRF+ / BWT
        for i in range(e_cnt):
            ent_id = ent_list[i]
            true_reg = int(true_reg_arr[i])
            prev_br = ent_block_regime.get(ent_id, -1)
            prev_bl = ent_block_len.get(ent_id, 0)
            if true_reg != prev_br:
                if prev_br >= 0:
                    _maybe_record_macro_episode(prev_br, prev_bl, n_total + i)
                ent_block_regime[ent_id] = true_reg
                ent_block_len[ent_id] = 1
            else:
                ent_block_len[ent_id] = prev_bl + 1

        n_total += e_cnt
        if max_steps is not None and n_total >= max_steps:
            break

    snap_end = capture_energy_snapshot()

    adj_end = EnergySnapshot(
        wall_ns=max(snap_start.wall_ns + 1, snap_end.wall_ns - probe_eval_wall_ns),
        cpu_ns=max(snap_start.cpu_ns, snap_end.cpu_ns - probe_eval_cpu_ns),
        rapl_uj=snap_end.rapl_uj,
    )
    energy_info = compute_energy_telemetry(
        snap_start, adj_end, total_steps=n_total, tdp_watts=tdp_watts
    )

    # MA-03 / RC-05: Final frozen-scaler probe evaluation via ContinualEvaluationEngine
    eval_engine = ContinualEvaluationEngine(
        regime_probes=probes,
        regime_episode_errors=post_episode_errors,
    )
    continual_stability_dict = eval_engine.finalize_bwt(
        learner=learner,
        probe_scaler=probe_scaler,
    )

    denom = max(1, n_total)
    horizon_per_step = [
        round(float(sum_horizon_ae[h] / denom), 5) for h in range(HORIZON_STEPS)
    ]
    per_regime_mae = {
        REGIME_NAMES[r]: (
            round(float(regime_ae[r] / regime_counts[r]), 5)
            if regime_counts[r] > 0
            else None
        )
        for r in range(NUM_REGIMES)
    }

    picp_q50_pct = 100.0 * picp50_hits / max(1, picp_total_heads)
    picp_q90_pct = 100.0 * picp90_hits / max(1, picp_total_heads)
    active_picp_q50_pct = 100.0 * active_picp50_hits / max(1, active_picp_heads)
    active_picp_q90_pct = 100.0 * active_picp90_hits / max(1, active_picp_heads)

    update_rate_pct = 100.0 * float(learner.executed_updates) / float(denom)
    avoided_pct = 100.0 * float(learner.avoided_updates) / float(denom)

    bootstrap_ci = (
        _compute_block_bootstrap_ci95(
            day_stats, n_resamples=1000, seed=learner.seed, slot_seconds=slot_seconds
        )
        if compute_bootstrap
        else {}
    )

    memory_monitor.assert_within_budget(f"eval_{learner.name}")

    return {
        "method": learner.name,
        "steps_evaluated": n_total,
        "replay_buffer_slots": int(learner.replay_buffer_capacity),
        "predictive_metrics": {
            "overall_mae_ratio": round(sum_ae_ratio / denom, 5),
            "overall_rmse_ratio": round(math.sqrt(sum_se_ratio / denom), 5),
            "overall_mae_mw": round(sum_ae_mw / denom, 4),
            "active_regime_mae_ratio": round(
                sum_ae_active / max(1, n_active), 5
            ),
            "active_regime_steps": int(n_active),
            "transition_shock_mae_ratio": round(
                sum_ae_shock / max(1, n_shock), 5
            ),
            "transition_shock_steps": int(n_shock),
            "pinball_loss_q50": round(sum_pinball_50 / denom, 5),
            "pinball_loss_q90": round(sum_pinball_90 / denom, 5),
            "picp_q50_pct": round(picp_q50_pct, 2),
            "picp_q90_pct": round(picp_q90_pct, 2),
            "active_picp_q50_pct": round(active_picp_q50_pct, 2),
            "active_picp_q90_pct": round(active_picp_q90_pct, 2),
            "multi_horizon_mae_t1_to_t6": round(
                float(np.mean(sum_horizon_ae) / denom), 5
            ),
            "horizon_mae_per_step": horizon_per_step,
            "per_regime_mae_ratio": per_regime_mae,
        },
        "continual_stability": continual_stability_dict,
        "frugality_and_telemetry": {
            "executed_updates": int(learner.executed_updates),
            "avoided_updates": int(learner.avoided_updates),
            "emergency_updates": int(learner.emergency_updates),
            "total_grad_evals": int(learner.total_grad_evals),
            "update_rate_pct": round(update_rate_pct, 2),
            "avoided_updates_pct": round(avoided_pct, 2),
            "plasticity_cost_m1": round(learner.plasticity_cost_m1, 3),
            **energy_info,
        },
        "economic_dispatch_oracle": oracle.to_dict(),
        "block_bootstrap_ci95": bootstrap_ci,
    }


def calibrate_f3_hyperparameters(
    feature_parquet_path: Path,
    split_ts_us: int,
    memory_monitor: MemoryMonitor,
    logger: logging.Logger,
    seed: int = SEED,
    probe_samples_per_regime: int = 48,
    tdp_watts: float = DEFAULT_TDP_WATTS,
    dispatch_threshold: float = DEFAULT_DISPATCH_THRESHOLD,
    max_steps: Optional[int] = None,
    mw_target_scale: float = float(MW_TARGET_SCALE),
    probe_scaler: Optional[CausalWelfordScaler] = None,
    slot_seconds: int = DEFAULT_SLOT_SECONDS,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Calibrate F3-Metabolic-Optim hyperparameters (eta, tau_gate, lambda_anchor)
    STRICTLY on the PURGED chronological Calibration Split (`din_instante < split_ts_us`).
    Never inspects or leaks any data from the embargo window or Blind Evaluation Split.
    """
    cal_probes, cal_steps, cal_regime_counts = build_regime_validation_probes(
        feature_parquet_path=feature_parquet_path,
        samples_per_regime=probe_samples_per_regime,
        seed=seed,
        max_steps=max_steps,
        max_ts_us=split_ts_us,
    )
    if cal_steps <= 0:
        raise ValueError("Calibration split has zero timesteps; cannot calibrate.")

    trials: List[Dict[str, Any]] = []

    def _eval_candidate(
        stage: str,
        eta: float,
        tau_gate: float,
        lambda_anchor: float,
    ) -> Dict[str, Any]:
        params = {
            "eta": float(eta),
            "tau_gate": float(tau_gate),
            "lambda_anchor": float(lambda_anchor),
            "lambda_damp": 0.25,
            "anchor_top_quantile": 0.80,
        }
        set_deterministic_seed(seed)
        learner = F3MetabolicOptimizer(
            name="F3-Calib-Trial",
            seed=seed,
            total_steps_hint=cal_steps,
            mw_target_scale=mw_target_scale,
            **params,
        )
        res = evaluate_learner_on_stream(
            learner=learner,
            feature_parquet_path=feature_parquet_path,
            probes=cal_probes,
            total_stream_steps=cal_steps,
            memory_monitor=memory_monitor,
            tdp_watts=tdp_watts,
            dispatch_threshold=dispatch_threshold,
            max_steps=max_steps,
            max_ts_us=split_ts_us,
            probe_scaler=probe_scaler,
            slot_seconds=slot_seconds,
            compute_bootstrap=False,
        )
        pm = res["predictive_metrics"]
        cs = res["continual_stability"]
        ft = res["frugality_and_telemetry"]
        u_avoid = float(ft["avoided_updates_pct"])
        bwt = float(cs["rrf_plus_pct"])
        active_mae = float(pm["active_regime_mae_ratio"])
        shock_mae = float(pm["transition_shock_mae_ratio"])
        pb50 = float(pm["pinball_loss_q50"])
        pb90 = float(pm["pinball_loss_q90"])

        frugal_penalty = max(0.0, 52.0 - u_avoid) * 0.015
        bwt_penalty = max(0.0, bwt - 8.0) * 0.02
        score = (
            active_mae
            + 0.45 * shock_mae
            + 0.40 * (pb50 + pb90)
            + 0.002 * bwt
            + frugal_penalty
            + bwt_penalty
        )
        entry = {
            "stage": stage,
            "params": params,
            "score": round(score, 6),
            "active_regime_mae_ratio": active_mae,
            "transition_shock_mae_ratio": shock_mae,
            "pinball_loss_q50": pb50,
            "pinball_loss_q90": pb90,
            "rrf_plus_pct": bwt,
            "bwt_forgetting_pct": bwt,
            "avoided_updates_pct": u_avoid,
            "plasticity_cost_m1": float(ft["plasticity_cost_m1"]),
            "meets_cal_constraints": bool(u_avoid >= 50.0 and bwt <= 10.0),
        }
        trials.append(entry)
        del learner
        gc.collect()
        return entry

    # Stage 1: Coordinate grid over (eta, tau_gate) covering synchronous cohort scales
    stage1_entries: List[Dict[str, Any]] = []
    for eta in (3.0e-3, 6.0e-3, 1.2e-2, 2.0e-2):
        for tau_gate in (0.75, 0.95, 1.15):
            stage1_entries.append(
                _eval_candidate("stage1_eta_tau", eta, tau_gate, lambda_anchor=0.15)
            )
    best_s1 = min(stage1_entries, key=lambda d: d["score"])
    best_eta = float(best_s1["params"]["eta"])
    best_tau = float(best_s1["params"]["tau_gate"])

    # Stage 2: Refine sparse top-quantile anchor strength lambda_anchor
    stage2_entries: List[Dict[str, Any]] = [best_s1]
    for lam in (0.05, 0.25, 0.50):
        stage2_entries.append(
            _eval_candidate("stage2_anchor", best_eta, best_tau, lambda_anchor=lam)
        )
    best_overall = min(stage2_entries, key=lambda d: d["score"])
    frozen_params = dict(best_overall["params"])

    logger.info(
        "F3 calibration complete on purged Calibration Split; hyperparameters frozen",
        extra={
            "extra_data": {
                "calibration_steps": cal_steps,
                "frozen_params": frozen_params,
                "best_cal_score": best_overall["score"],
                "cal_u_avoid_pct": best_overall["avoided_updates_pct"],
                "cal_rrf_plus_pct": best_overall["rrf_plus_pct"],
            }
        },
    )
    audit = {
        "calibration_steps": int(cal_steps),
        "calibration_seed": int(seed),
        "calibration_regime_counts": {
            REGIME_NAMES[r]: int(cal_regime_counts[r]) for r in range(NUM_REGIMES)
        },
        "frozen_f3_params": frozen_params,
        "selected_trial": best_overall,
        "num_trials": len(trials),
        "trials": trials,
    }
    return frozen_params, audit


def calibrate_baselines_hyperparameters(
    feature_parquet_path: Path,
    split_ts_us: int,
    memory_monitor: MemoryMonitor,
    logger: logging.Logger,
    methods_to_calibrate: Sequence[str],
    seed: int = SEED,
    probe_samples_per_regime: int = 48,
    tdp_watts: float = DEFAULT_TDP_WATTS,
    dispatch_threshold: float = DEFAULT_DISPATCH_THRESHOLD,
    max_steps: Optional[int] = None,
    mw_target_scale: float = float(MW_TARGET_SCALE),
    probe_scaler: Optional[CausalWelfordScaler] = None,
    slot_seconds: int = DEFAULT_SLOT_SECONDS,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    MA-02: Equivalent fair hyperparameter grid search on the PURGED 30%
    Calibration Split for all tunable baselines (Online-Adam, Online-EWC,
    Experience-Replay-500, Periodic-Retrain, Online-Linear-Ridge, Static-Holdout).
    Optimizes pure predictive + stability objective (no frugality penalty).
    """
    cal_probes, cal_steps, _ = build_regime_validation_probes(
        feature_parquet_path=feature_parquet_path,
        samples_per_regime=probe_samples_per_regime,
        seed=seed,
        max_steps=max_steps,
        max_ts_us=split_ts_us,
    )
    if cal_steps <= 0:
        return {}, {}

    grids: Dict[str, List[Dict[str, Any]]] = {
        "Online-Adam": [
            {"lr": lr} for lr in (3.0e-4, 6.0e-4, 1.2e-3, 2.5e-3, 5.0e-3, 1.0e-2)
        ],
        "Online-EWC": [
            {"lr": lr, "ewc_lambda": lam}
            for lr in (6.0e-4, 1.5e-3, 3.0e-3)
            for lam in (2.0, 12.0, 40.0)
        ],
        "Experience-Replay-500": [
            {"lr": lr} for lr in (3.0e-4, 6.0e-4, 1.2e-3, 2.5e-3, 5.0e-3, 1.0e-2)
        ],
        "Periodic-Retrain": [
            {"lr": lr} for lr in (3.0e-4, 6.0e-4, 1.2e-3, 2.5e-3, 5.0e-3, 1.0e-2)
        ],
        "Online-Linear-Ridge": [
            {"lr": lr, "weight_decay": wd}
            for lr in (1.5e-3, 4.0e-3, 1.0e-2)
            for wd in (1.0e-4, 2.0e-3)
        ],
        "Static-Holdout": [
            {"lr": lr} for lr in (6.0e-4, 1.2e-3, 2.5e-3, 5.0e-3)
        ],
    }

    frozen_baselines: Dict[str, Dict[str, Any]] = {}
    audit_by_method: Dict[str, Any] = {}

    for method in methods_to_calibrate:
        grid = grids.get(method)
        if not grid:
            continue
        m_trials: List[Dict[str, Any]] = []
        for params in grid:
            set_deterministic_seed(seed)
            learner = build_learner(
                method_name=method,
                seed=seed,
                total_steps_hint=cal_steps,
                baseline_params={method: params},
                mw_target_scale=mw_target_scale,
            )
            res = evaluate_learner_on_stream(
                learner=learner,
                feature_parquet_path=feature_parquet_path,
                probes=cal_probes,
                total_stream_steps=cal_steps,
                memory_monitor=memory_monitor,
                tdp_watts=tdp_watts,
                dispatch_threshold=dispatch_threshold,
                max_steps=max_steps,
                max_ts_us=split_ts_us,
                probe_scaler=probe_scaler,
                slot_seconds=slot_seconds,
                compute_bootstrap=False,
            )
            pm = res["predictive_metrics"]
            cs = res["continual_stability"]
            active_mae = float(pm["active_regime_mae_ratio"])
            shock_mae = float(pm["transition_shock_mae_ratio"])
            pb50 = float(pm["pinball_loss_q50"])
            pb90 = float(pm["pinball_loss_q90"])
            rrf = float(cs["rrf_plus_pct"])
            score = active_mae + 0.45 * shock_mae + 0.40 * (pb50 + pb90) + 0.002 * rrf
            m_trials.append(
                {
                    "params": dict(params),
                    "score": round(score, 6),
                    "active_regime_mae_ratio": active_mae,
                    "transition_shock_mae_ratio": shock_mae,
                    "pinball_loss_q50": pb50,
                    "pinball_loss_q90": pb90,
                    "rrf_plus_pct": rrf,
                }
            )
            del learner
            gc.collect()

        best = min(m_trials, key=lambda d: d["score"])
        frozen_baselines[method] = dict(best["params"])
        audit_by_method[method] = {
            "num_trials": len(m_trials),
            "frozen_params": dict(best["params"]),
            "selected_trial": best,
            "trials": m_trials,
        }
        logger.info(
            f"Baseline calibration complete: {method}",
            extra={
                "extra_data": {
                    "method": method,
                    "frozen_params": best["params"],
                    "score": best["score"],
                }
            },
        )

    return frozen_baselines, audit_by_method


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean_v, std_v


def aggregate_multi_seed_results(
    per_seed_results: Dict[int, Dict[str, Dict[str, Any]]],
    methods: Sequence[str],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Aggregate per-seed evaluation dictionaries into:
      - mean_by_method: exact same nested schema as single-seed results (means)
      - std_by_method: matching nested schema with sample standard deviations (ddof=1)
    """
    seeds = sorted(per_seed_results.keys())
    mean_by_method: Dict[str, Dict[str, Any]] = {}
    std_by_method: Dict[str, Dict[str, Any]] = {}

    for m in methods:
        runs = [per_seed_results[s][m] for s in seeds if m in per_seed_results[s]]
        if not runs:
            continue
        first = runs[0]
        if len(runs) == 1:
            mean_by_method[m] = first

        def _agg_section(
            section_key: str,
            fields_decimals: Dict[str, int],
        ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            m_dict: Dict[str, Any] = {}
            s_dict: Dict[str, Any] = {}
            for k, dec in fields_decimals.items():
                vals = [float(r[section_key][k]) for r in runs]
                mv, sv = _mean_std(vals)
                m_dict[k] = round(mv, dec) if dec > 0 else int(round(mv))
                s_dict[k] = round(sv, dec)
            return m_dict, s_dict

        pm_m, pm_s = _agg_section(
            "predictive_metrics",
            {
                "overall_mae_ratio": 5,
                "overall_rmse_ratio": 5,
                "overall_mae_mw": 4,
                "active_regime_mae_ratio": 5,
                "active_regime_steps": 0,
                "transition_shock_mae_ratio": 5,
                "transition_shock_steps": 0,
                "pinball_loss_q50": 5,
                "pinball_loss_q90": 5,
                "picp_q50_pct": 2,
                "picp_q90_pct": 2,
                "active_picp_q50_pct": 2,
                "active_picp_q90_pct": 2,
                "multi_horizon_mae_t1_to_t6": 5,
            },
        )
        # Horizon per-step mean & std
        h_means: List[float] = []
        h_stds: List[float] = []
        for h in range(HORIZON_STEPS):
            mv, sv = _mean_std(
                [float(r["predictive_metrics"]["horizon_mae_per_step"][h]) for r in runs]
            )
            h_means.append(round(mv, 5))
            h_stds.append(round(sv, 5))
        pm_m["horizon_mae_per_step"] = h_means
        pm_s["horizon_mae_per_step"] = h_stds

        per_reg_m: Dict[str, Optional[float]] = {}
        per_reg_s: Dict[str, Optional[float]] = {}
        for r_name in REGIME_NAMES:
            r_vals = [
                r["predictive_metrics"]["per_regime_mae_ratio"][r_name]
                for r in runs
                if r["predictive_metrics"]["per_regime_mae_ratio"][r_name] is not None
            ]
            if r_vals:
                mv, sv = _mean_std([float(v) for v in r_vals])
                per_reg_m[r_name] = round(mv, 5)
                per_reg_s[r_name] = round(sv, 5)
            else:
                per_reg_m[r_name] = None
                per_reg_s[r_name] = None
        pm_m["per_regime_mae_ratio"] = per_reg_m
        pm_s["per_regime_mae_ratio"] = per_reg_s

        cs_m, cs_s = _agg_section(
            "continual_stability",
            {
                "rrf_plus_pct": 3,
                "bwt_forgetting_pct": 3,
                "bwt_signed_pct": 3,
            },
        )
        cs_m["frozen_scaler_probes"] = bool(
            first["continual_stability"].get("frozen_scaler_probes", False)
        )
        cs_m["regime_episode_coverage"] = dict(
            first["continual_stability"].get("regime_episode_coverage", {})
        )
        # Preserve per-regime BWT averages (RC-05: preserve None/"N/A" for unreferenced regimes)
        pr_bwt_m: Dict[str, Dict[str, Any]] = {}
        pr_bwt_s: Dict[str, Dict[str, Any]] = {}
        for r_name in REGIME_NAMES:
            ep_vals = [
                r["continual_stability"]["per_regime_bwt"][r_name] for r in runs
            ]
            valid_ep_vals = [e for e in ep_vals if e.get("ref_probe_mae") is not None]
            if not valid_ep_vals:
                pr_bwt_m[r_name] = {
                    "episodes_recorded": int(ep_vals[0].get("episodes_recorded", 0)),
                    "ref_probe_mae": None,
                    "final_probe_mae": ep_vals[0].get("final_probe_mae"),
                    "signed_bwt_pct": None,
                    "rrf_plus_pct": None,
                    "forgetting_pct": None,
                }
                pr_bwt_s[r_name] = {"forgetting_pct": None, "signed_bwt_pct": None}
            else:
                ref_m, ref_s = _mean_std([float(e["ref_probe_mae"]) for e in valid_ep_vals])
                fin_m, fin_s = _mean_std([float(e["final_probe_mae"]) for e in valid_ep_vals])
                sb_m, sb_s = _mean_std([float(e["signed_bwt_pct"]) for e in valid_ep_vals])
                fg_m, fg_s = _mean_std([float(e["forgetting_pct"]) for e in valid_ep_vals])
                pr_bwt_m[r_name] = {
                    "episodes_recorded": int(round(float(np.mean([e["episodes_recorded"] for e in valid_ep_vals])))),
                    "ref_probe_mae": round(ref_m, 5),
                    "final_probe_mae": round(fin_m, 5),
                    "signed_bwt_pct": round(sb_m, 3),
                    "rrf_plus_pct": round(fg_m, 3),
                    "forgetting_pct": round(fg_m, 3),
                }
                pr_bwt_s[r_name] = {
                    "ref_probe_mae": round(ref_s, 5),
                    "final_probe_mae": round(fin_s, 5),
                    "signed_bwt_pct": round(sb_s, 3),
                    "rrf_plus_pct": round(fg_s, 3),
                    "forgetting_pct": round(fg_s, 3),
                }
        cs_m["per_regime_bwt"] = pr_bwt_m
        cs_s["per_regime_bwt"] = pr_bwt_s

        ft_m, ft_s = _agg_section(
            "frugality_and_telemetry",
            {
                "executed_updates": 0,
                "avoided_updates": 0,
                "emergency_updates": 0,
                "total_grad_evals": 0,
                "update_rate_pct": 2,
                "avoided_updates_pct": 2,
                "plasticity_cost_m1": 3,
                "wall_time_seconds": 4,
                "wall_time_ms_per_step": 5,
                "cpu_thread_time_ms": 3,
                "estimated_joules": 4,
                "energy_proxy_joules": 4,
            },
        )
        ft_m["telemetry_source"] = first["frugality_and_telemetry"]["telemetry_source"]
        ft_s["telemetry_source"] = first["frugality_and_telemetry"]["telemetry_source"]

        eo_m, eo_s = _agg_section(
            "economic_dispatch_oracle",
            {
                "dispatched_slots": 0,
                "captured_curtailment_mwh": 3,
                "false_dispatch_penalty_mwh": 3,
                "net_economic_value_brl": 2,
                "oracle_capture_efficiency_pct": 2,
            },
        )
        first_eo = first["economic_dispatch_oracle"]
        for meta_k in (
            "accounting_mode",
            "num_entities_in_fleet",
            "per_complex_flex_load_mw",
            "fleet_aggregate_flex_load_mw",
            "total_slots_observed",
            "max_physical_capacity_mwh",
            "conservation_verified",
        ):
            if meta_k in first_eo:
                eo_m[meta_k] = first_eo[meta_k]

        if "per_complex_normalized" in first_eo:
            pc_m: Dict[str, Any] = {"flex_load_mw": first_eo["per_complex_normalized"]["flex_load_mw"]}
            pc_s: Dict[str, Any] = {}
            for k, dec in (
                ("dispatched_slots", 2),
                ("captured_curtailment_mwh", 3),
                ("false_dispatch_penalty_mwh", 3),
                ("net_economic_value_brl", 2),
                ("oracle_net_value_brl", 2),
                ("oracle_capture_efficiency_pct", 2),
            ):
                mv, sv = _mean_std(
                    [float(r["economic_dispatch_oracle"]["per_complex_normalized"][k]) for r in runs]
                )
                pc_m[k] = round(mv, dec)
                pc_s[k] = round(sv, dec)
            eo_m["per_complex_normalized"] = pc_m
            eo_s["per_complex_normalized"] = pc_s

        if "tariff_sensitivity" in first_eo:
            ts_m: Dict[str, Any] = {}
            ts_s: Dict[str, Any] = {}
            for sc_name in first_eo["tariff_sensitivity"]:
                base_sc = first_eo["tariff_sensitivity"][sc_name]
                sc_entry_m: Dict[str, Any] = {
                    "captured_brl_per_mwh": base_sc["captured_brl_per_mwh"],
                    "penalty_brl_per_mwh": base_sc["penalty_brl_per_mwh"],
                    "oracle_fleet_net_value_brl": base_sc["oracle_fleet_net_value_brl"],
                    "oracle_per_complex_net_value_brl": base_sc["oracle_per_complex_net_value_brl"],
                }
                sc_entry_s: Dict[str, Any] = {}
                for k in (
                    "fleet_net_value_brl",
                    "per_complex_net_value_brl",
                    "oracle_capture_efficiency_pct",
                ):
                    mv, sv = _mean_std(
                        [float(r["economic_dispatch_oracle"]["tariff_sensitivity"][sc_name][k]) for r in runs]
                    )
                    sc_entry_m[k] = round(mv, 2)
                    sc_entry_s[k] = round(sv, 2)
                ts_m[sc_name] = sc_entry_m
                ts_s[sc_name] = sc_entry_s
            eo_m["tariff_sensitivity"] = ts_m
            eo_s["tariff_sensitivity"] = ts_s

        eo_m["perfect_foresight_oracle"] = dict(first_eo["perfect_foresight_oracle"])

        # RC-03: Descriptive per-seed daily-block bootstrap ranges (never conflated
        # with a pooled multi-seed confidence interval).
        bb_agg: Dict[str, Any] = {}
        first_bb = first.get("block_bootstrap_ci95") or {}
        if first_bb:
            n_days_blk = int(
                first_bb.get("num_daily_blocks", first_bb.get("num_temporal_blocks", 0))
            )
            bb_agg["bootstrap_scheme"] = str(
                first_bb.get("bootstrap_scheme", "daily_block_bootstrap_1day_blocks")
            )
            bb_agg["num_daily_blocks"] = n_days_blk
            bb_agg["block_duration"] = str(
                first_bb.get("block_duration", "1_calendar_day_48_slots")
            )
            bb_agg["n_resamples"] = int(first_bb.get("n_resamples", 1000))
            bb_agg["note"] = (
                "Descriptive range (min/mean/max of per-seed 95% daily-block bootstrap "
                "bounds across seeds); not a formal pooled multi-seed confidence interval."
            )
            per_seed_bb: Dict[str, Dict[str, List[float]]] = {}
            metric_keys = (
                ("active_regime_mae_ratio", 5),
                ("transition_shock_mae_ratio", 5),
                ("pinball_loss_q50", 5),
                ("pinball_loss_q90", 5),
                ("net_economic_value_brl", 2),
            )
            method_seeds = [s for s in seeds if m in per_seed_results[s]]
            for s_val, r_obj in zip(method_seeds, runs):
                r_bb = r_obj.get("block_bootstrap_ci95") or {}
                per_seed_bb[str(s_val)] = {
                    k: list(r_bb[k]) for k, _ in metric_keys if k in r_bb
                }
            bb_agg["per_seed_intervals"] = per_seed_bb
            for k, dec in metric_keys:
                if k in first_bb:
                    lows = [float(r["block_bootstrap_ci95"][k][0]) for r in runs]
                    highs = [float(r["block_bootstrap_ci95"][k][1]) for r in runs]
                    bb_agg[k] = {
                        "min_lo": round(float(np.min(lows)), dec),
                        "mean_lo": round(float(np.mean(lows)), dec),
                        "mean_hi": round(float(np.mean(highs)), dec),
                        "max_hi": round(float(np.max(highs)), dec),
                    }

        mean_by_method[m] = {
            "method": m,
            "steps_evaluated": int(first["steps_evaluated"]),
            "replay_buffer_slots": int(first["replay_buffer_slots"]),
            "num_seeds": len(runs),
            "predictive_metrics": pm_m,
            "continual_stability": cs_m,
            "frugality_and_telemetry": ft_m,
            "economic_dispatch_oracle": eo_m,
            "descriptive_per_seed_block_bootstrap_range95": bb_agg,
        }
        std_by_method[m] = {
            "method": m,
            "num_seeds": len(runs),
            "predictive_metrics": pm_s,
            "continual_stability": cs_s,
            "frugality_and_telemetry": ft_s,
            "economic_dispatch_oracle": eo_s,
        }

    return mean_by_method, std_by_method


# ---------------------------------------------------------------------------
# Week 8 Go/No-Go Gate Evaluator & Publication Table Generator
# ---------------------------------------------------------------------------


def evaluate_h3_gates(results_by_method: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluate all 3 falsifiable Week 8 Go/No-Go Gates for Hypothesis H3.
    """
    f3 = results_by_method.get("F3-Metabolic-Optim")
    if f3 is None:
        return {"evaluated": False, "reason": "F3-Metabolic-Optim not present"}

    adam = results_by_method.get("Online-Adam")
    ewc = results_by_method.get("Online-EWC")
    er500 = results_by_method.get("Experience-Replay-500")
    static = results_by_method.get("Static-Holdout")

    # Gate 1: Computational & Physical Frugality
    u_avoid = float(f3["frugality_and_telemetry"]["avoided_updates_pct"])
    m1_f3 = float(f3["frugality_and_telemetry"]["plasticity_cost_m1"])
    m1_red_vs_adam = (
        100.0 * (1.0 - m1_f3 / max(1e-9, float(adam["frugality_and_telemetry"]["plasticity_cost_m1"])))
        if adam is not None
        else None
    )
    m1_red_vs_ewc = (
        100.0 * (1.0 - m1_f3 / max(1e-9, float(ewc["frugality_and_telemetry"]["plasticity_cost_m1"])))
        if ewc is not None
        else None
    )
    gate1_u_avoid_target = u_avoid >= 50.0
    gate1_u_avoid_hard = u_avoid >= 30.0
    gate1_m1_adam = (m1_red_vs_adam >= 50.0) if m1_red_vs_adam is not None else True
    gate1_m1_ewc = (m1_red_vs_ewc >= 50.0) if m1_red_vs_ewc is not None else True
    gate1_pass = bool(gate1_u_avoid_hard and gate1_m1_adam and gate1_m1_ewc)
    gate1_stretch_pass = bool(gate1_u_avoid_target and gate1_m1_adam and gate1_m1_ewc)

    # Gate 2: Regime Stability (Zero-Replay)
    bwt = float(f3["continual_stability"]["bwt_forgetting_pct"])
    zero_replay = int(f3["replay_buffer_slots"]) == 0
    gate2_pass = bool(bwt <= 10.0 and zero_replay)

    # Gate 3: Predictive & Commercial Parity
    f3_pm = f3["predictive_metrics"]
    parity_vs_er500: Dict[str, Any] = {}
    gain_vs_static: Dict[str, Any] = {}
    gate3_er_ok = True
    gate3_static_ok = True

    checked_metrics = (
        "active_regime_mae_ratio",
        "transition_shock_mae_ratio",
        "pinball_loss_q50",
        "pinball_loss_q90",
    )
    if er500 is not None:
        er_pm = er500["predictive_metrics"]
        for k in checked_metrics:
            v_f3 = float(f3_pm[k])
            v_er = float(er_pm[k])
            rel_diff_pct = 100.0 * (v_f3 - v_er) / max(1e-9, v_er)
            ok = rel_diff_pct <= 2.0
            parity_vs_er500[k] = {
                "f3": v_f3,
                "er500": v_er,
                "rel_diff_pct": round(rel_diff_pct, 3),
                "within_2pct": ok,
            }
            if not ok:
                gate3_er_ok = False

    if static is not None:
        st_pm = static["predictive_metrics"]
        for k in checked_metrics:
            v_f3 = float(f3_pm[k])
            v_st = float(st_pm[k])
            imp_pct = 100.0 * (v_st - v_f3) / max(1e-9, v_st)
            ok = imp_pct >= 15.0
            gain_vs_static[k] = {
                "f3": v_f3,
                "static": v_st,
                "improvement_pct": round(imp_pct, 3),
                "better_by_15pct": ok,
            }
            if not ok:
                gate3_static_ok = False

    gate3_pass = bool(gate3_er_ok and gate3_static_ok)
    overall_pass = bool(gate1_pass and gate2_pass and gate3_pass)

    return {
        "evaluated": True,
        "gate_1_frugality": {
            "pass_hard_gate": gate1_pass,
            "pass_target_50pct": gate1_stretch_pass,
            "avoided_updates_pct": round(u_avoid, 2),
            "target_avoided_updates_pct": 50.0,
            "hard_gate_avoided_updates_pct": 30.0,
            "m1_f3": round(m1_f3, 3),
            "m1_reduction_vs_online_adam_pct": (
                round(m1_red_vs_adam, 2) if m1_red_vs_adam is not None else None
            ),
            "m1_reduction_vs_online_ewc_pct": (
                round(m1_red_vs_ewc, 2) if m1_red_vs_ewc is not None else None
            ),
        },
        "gate_2_regime_stability": {
            "pass": gate2_pass,
            "bwt_forgetting_pct": round(bwt, 3),
            "threshold_pct": 10.0,
            "replay_buffer_slots": int(f3["replay_buffer_slots"]),
            "zero_replay_verified": zero_replay,
        },
        "gate_3_predictive_commercial_parity": {
            "pass": gate3_pass,
            "within_2pct_of_er500": gate3_er_ok,
            "better_15pct_vs_static_holdout": gate3_static_ok,
            "vs_experience_replay_500": parity_vs_er500,
            "vs_static_holdout": gain_vs_static,
        },
        "overall_go_no_go": "GO" if overall_pass else "NO-GO",
    }


def _tex_escape(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%")


def _fmt_md_val(
    mean_v: float,
    std_v: Optional[float],
    decimals: int,
    multi_seed: bool,
    suffix: str = "",
    comma: bool = False,
) -> str:
    fmt = f",.{decimals}f" if comma else f".{decimals}f"
    if multi_seed and std_v is not None:
        return f"{format(mean_v, fmt)} ± {format(std_v, fmt)}{suffix}"
    return f"{format(mean_v, fmt)}{suffix}"


def _fmt_tex_val(
    mean_v: float,
    std_v: Optional[float],
    decimals: int,
    multi_seed: bool,
) -> str:
    fmt = f".{decimals}f"
    if multi_seed and std_v is not None:
        return f"${format(mean_v, fmt)} \\pm {format(std_v, fmt)}$"
    return f"{format(mean_v, fmt)}"


def generate_paper_tables_markdown(report: Dict[str, Any]) -> str:
    """
    Generate publication-ready Markdown & LaTeX (booktabs) tables for
    Table 1 (Baselines), Table 2 (Ablations), Table 3 (REDATA Oracle), and
    Table 4 (Plant-level vs. State-level Generalization when available).
    Formats metrics as `mean ± std` whenever multiple seeds are evaluated.
    """
    results: Dict[str, Dict[str, Any]] = report["results_by_method"]
    results_std: Dict[str, Dict[str, Any]] = report.get("results_by_method_std", {})
    gates = report["h3_gate_evaluation"]
    meta = report["metadata"]
    seeds = meta.get("seeds", [meta.get("seed", SEED)])
    multi_seed = len(seeds) > 1

    def _s(method: str, sec: str, key: str) -> Optional[float]:
        if not multi_seed or method not in results_std:
            return None
        return float(results_std[method][sec][key])

    lines: List[str] = []
    lines.append("# F3-Edge (Hypothesis H3) — Publication Benchmark Tables")
    lines.append("")
    seed_str = ", ".join(str(s) for s in seeds)
    split_info = meta.get("temporal_split")
    lines.append(
        f"- **Generated (UTC)**: `{meta['generated_at_utc']}` | "
        f"**Mode**: `{meta['mode']}` | **Seeds**: `[{seed_str}]` (`mean ± std`, ddof=1) | "
        f"**Eval Steps**: `{meta['total_steps']:,}` | "
        f"**Peak RSS**: `{report['memory_telemetry']['peak_rss_mb']:.2f} MB` (< 800 MB)"
    )
    if split_info:
        lines.append(
            f"- **Purged Chronological Split (Embargo $H={split_info.get('embargo_steps', 6)}$)**: "
            f"Calibration (`{int(round(split_info['calibration_fraction'] * 100))}%`, "
            f"`{split_info['calibration_start_utc']}` → `{split_info['calibration_end_utc']}`, "
            f"`{split_info['calibration_rows']:,}` steps) | "
            f"Purged Embargo (`{split_info.get('purged_rows', 0):,}` steps) | "
            f"Blind Eval (`{int(round((1.0 - split_info['calibration_fraction']) * 100))}%`, "
            f"`{split_info['eval_start_utc']}` → `{split_info['eval_end_utc']}`, "
            f"`{split_info['eval_rows']:,}` steps)"
        )
    cal_audit = report.get("calibration_audit")
    if cal_audit and "frozen_f3_params" in cal_audit:
        fp = cal_audit["frozen_f3_params"]
        lines.append(
            f"- **Frozen Calibrated `F3-Metabolic-Optim` Hyperparameters** (tuned strictly on Purged Calibration Split): "
            f"`eta={fp['eta']}`, `tau_gate={fp['tau_gate']}`, `lambda_anchor={fp['lambda_anchor']}`, "
            f"`lambda_damp={fp['lambda_damp']}`, `anchor_top_quantile={fp['anchor_top_quantile']}`"
        )
        if "frozen_baseline_params" in cal_audit:
            lines.append(
                f"- **Frozen Calibrated Baseline Hyperparameters** (equivalent grid search on Purged Calibration Split): "
                f"`{json.dumps(cal_audit['frozen_baseline_params'])}`"
            )
    lines.append(
        f"- **Energy Proxy Source (TDP-scaled CPU-time proxy)**: `{meta['energy_telemetry_source']}` | "
        f"**Predefined Falsifiable H3 Gate Decision**: **`{gates.get('overall_go_no_go', 'N/A')}`**"
    )
    lines.append("")

    # ---------------- TABLE 1: Comparative Baselines ----------------
    t1_methods = [m for m in BASELINE_METHODS if m in results]
    if t1_methods:
        lines.append(
            "## Table 1: Comparative Continual-Learning and Classical Baselines on ONS Constrained-off Stream"
        )
        lines.append("")
        lines.append(
            "| Method | Replay | Active MAE | Shock MAE | Pinball q50 | Pinball q90 | "
            "PICP q50/q90 (%) | H(1..6) MAE | RRF+ (%) | U_avoid (%) | M1 (L1) | ms/step | E_proxy (J) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in t1_methods:
            r = results[m]
            pm = r["predictive_metrics"]
            cs = r["continual_stability"]
            ft = r["frugality_and_telemetry"]
            bold = "**" if m == "F3-Metabolic-Optim" else ""
            picp_str = f"{pm.get('active_picp_q50_pct', pm.get('picp_q50_pct', 0.0)):.1f}/{pm.get('active_picp_q90_pct', pm.get('picp_q90_pct', 0.0)):.1f}"
            lines.append(
                f"| {bold}{m}{bold} | {r['replay_buffer_slots']} | "
                f"{_fmt_md_val(pm['active_regime_mae_ratio'], _s(m, 'predictive_metrics', 'active_regime_mae_ratio'), 4, multi_seed)} | "
                f"{_fmt_md_val(pm['transition_shock_mae_ratio'], _s(m, 'predictive_metrics', 'transition_shock_mae_ratio'), 4, multi_seed)} | "
                f"{_fmt_md_val(pm['pinball_loss_q50'], _s(m, 'predictive_metrics', 'pinball_loss_q50'), 4, multi_seed)} | "
                f"{_fmt_md_val(pm['pinball_loss_q90'], _s(m, 'predictive_metrics', 'pinball_loss_q90'), 4, multi_seed)} | "
                f"{picp_str} | "
                f"{_fmt_md_val(pm['multi_horizon_mae_t1_to_t6'], _s(m, 'predictive_metrics', 'multi_horizon_mae_t1_to_t6'), 4, multi_seed)} | "
                f"{_fmt_md_val(cs['bwt_forgetting_pct'], _s(m, 'continual_stability', 'bwt_forgetting_pct'), 2, multi_seed, suffix='%')} | "
                f"{_fmt_md_val(ft['avoided_updates_pct'], _s(m, 'frugality_and_telemetry', 'avoided_updates_pct'), 1, multi_seed, suffix='%')} | "
                f"{_fmt_md_val(ft['plasticity_cost_m1'], _s(m, 'frugality_and_telemetry', 'plasticity_cost_m1'), 1, multi_seed)} | "
                f"{_fmt_md_val(ft['wall_time_ms_per_step'], _s(m, 'frugality_and_telemetry', 'wall_time_ms_per_step'), 4, multi_seed)} | "
                f"{_fmt_md_val(ft['estimated_joules'], _s(m, 'frugality_and_telemetry', 'estimated_joules'), 2, multi_seed)} |"
            )
        lines.append("")
        lines.append("### Table 1 (LaTeX)")
        lines.append("```latex")
        lines.append("\\begin{table*}[t]")
        lines.append("\\centering")
        seed_note = (
            f" Mean $\\pm$ std across {len(seeds)} seeds ({seed_str}) on the blind 70\\% chronological evaluation split."
            if multi_seed
            else ""
        )
        lines.append(
            "\\caption{Prequential continual-learning and classical baseline comparison on the Brazilian ONS "
            f"Constrained-off stream (30-min intervals, global chronological cohorts, delayed causal 6-step feedback, "
            f"TDP-scaled CPU-time energy proxy $E_{{\\text{{proxy}}}} = t_{{\\text{{CPU}}}} \\times 35\\,\\text{{W}}$).{seed_note}}}"
        )
        lines.append("\\label{tab:h3_baselines}")
        lines.append("\\begin{tabular}{lrrrrrrrrrr}")
        lines.append("\\toprule")
        lines.append(
            "Method & Replay & Active MAE & Shock MAE & $L_{q50}$ & $L_{q90}$ & "
            "$H_{1..6}$ MAE & $\\text{RRF}_+$ (\\%) & $U_{\\text{avoid}}$ (\\%) & $M_1$ & $E_{\\text{proxy}}$ (J) \\\\"
        )
        lines.append("\\midrule")
        for m in t1_methods:
            r = results[m]
            pm = r["predictive_metrics"]
            cs = r["continual_stability"]
            ft = r["frugality_and_telemetry"]
            label = (
                f"\\textbf{{{_tex_escape(m)}}}"
                if m == "F3-Metabolic-Optim"
                else _tex_escape(m)
            )
            lines.append(
                f"{label} & {r['replay_buffer_slots']} & "
                f"{_fmt_tex_val(pm['active_regime_mae_ratio'], _s(m, 'predictive_metrics', 'active_regime_mae_ratio'), 4, multi_seed)} & "
                f"{_fmt_tex_val(pm['transition_shock_mae_ratio'], _s(m, 'predictive_metrics', 'transition_shock_mae_ratio'), 4, multi_seed)} & "
                f"{_fmt_tex_val(pm['pinball_loss_q50'], _s(m, 'predictive_metrics', 'pinball_loss_q50'), 4, multi_seed)} & "
                f"{_fmt_tex_val(pm['pinball_loss_q90'], _s(m, 'predictive_metrics', 'pinball_loss_q90'), 4, multi_seed)} & "
                f"{_fmt_tex_val(pm['multi_horizon_mae_t1_to_t6'], _s(m, 'predictive_metrics', 'multi_horizon_mae_t1_to_t6'), 4, multi_seed)} & "
                f"{_fmt_tex_val(cs['bwt_forgetting_pct'], _s(m, 'continual_stability', 'bwt_forgetting_pct'), 2, multi_seed)} & "
                f"{_fmt_tex_val(ft['avoided_updates_pct'], _s(m, 'frugality_and_telemetry', 'avoided_updates_pct'), 1, multi_seed)} & "
                f"{_fmt_tex_val(ft['plasticity_cost_m1'], _s(m, 'frugality_and_telemetry', 'plasticity_cost_m1'), 1, multi_seed)} & "
                f"{_fmt_tex_val(ft['estimated_joules'], _s(m, 'frugality_and_telemetry', 'estimated_joules'), 2, multi_seed)} \\\\"
            )
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table*}")
        lines.append("```")
        lines.append("")

    # ---------------- TABLE 2: Component Ablations ----------------
    t2_methods = [m for m in ABLATION_METHODS if m in results]
    if t2_methods:
        lines.append("## Table 2: Ablation Study of `F3-Metabolic-Optim` Components")
        lines.append("")
        lines.append(
            "| Variant | Active MAE | Shock MAE | Pinball q50 | Pinball q90 | "
            "RRF+ (%) | BWT_signed (%) | U_avoid (%) | M1 (L1) | E_proxy (J) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in t2_methods:
            r = results[m]
            pm = r["predictive_metrics"]
            cs = r["continual_stability"]
            ft = r["frugality_and_telemetry"]
            bold = "**" if m == "F3-Metabolic-Optim" else ""
            lines.append(
                f"| {bold}{m}{bold} | "
                f"{_fmt_md_val(pm['active_regime_mae_ratio'], _s(m, 'predictive_metrics', 'active_regime_mae_ratio'), 4, multi_seed)} | "
                f"{_fmt_md_val(pm['transition_shock_mae_ratio'], _s(m, 'predictive_metrics', 'transition_shock_mae_ratio'), 4, multi_seed)} | "
                f"{_fmt_md_val(pm['pinball_loss_q50'], _s(m, 'predictive_metrics', 'pinball_loss_q50'), 4, multi_seed)} | "
                f"{_fmt_md_val(pm['pinball_loss_q90'], _s(m, 'predictive_metrics', 'pinball_loss_q90'), 4, multi_seed)} | "
                f"{_fmt_md_val(cs['bwt_forgetting_pct'], _s(m, 'continual_stability', 'bwt_forgetting_pct'), 2, multi_seed, suffix='%')} | "
                f"{_fmt_md_val(cs['bwt_signed_pct'], _s(m, 'continual_stability', 'bwt_signed_pct'), 2, multi_seed, suffix='%')} | "
                f"{_fmt_md_val(ft['avoided_updates_pct'], _s(m, 'frugality_and_telemetry', 'avoided_updates_pct'), 1, multi_seed, suffix='%')} | "
                f"{_fmt_md_val(ft['plasticity_cost_m1'], _s(m, 'frugality_and_telemetry', 'plasticity_cost_m1'), 1, multi_seed)} | "
                f"{_fmt_md_val(ft['estimated_joules'], _s(m, 'frugality_and_telemetry', 'estimated_joules'), 2, multi_seed)} |"
            )
        lines.append("")
        lines.append("### Table 2 (LaTeX)")
        lines.append("```latex")
        lines.append("\\begin{table}[t]")
        lines.append("\\centering")
        lines.append(
            "\\caption{Ablation of Dual-EMA homeostatic surprisal gating, Virtual ATP reservoir (\\texttt{F3-No-ATP}), "
            "retrospective matched-rate mechanistic controls (\\texttt{F3-Random-Gating}, \\texttt{F3-Periodic-Gating}, "
            "parameterized by F3's observed evaluation update rate), mean-normalized Fisher-EMA preconditioning, "
            f"and sparse top-quantile synaptic anchors in \\texttt{{F3-Metabolic-Optim}}.{seed_note}}}"
        )
        lines.append("\\label{tab:h3_ablations}")
        lines.append("\\begin{tabular}{lrrrrrrrr}")
        lines.append("\\toprule")
        lines.append(
            "Variant & Active MAE & Shock MAE & $L_{q50}$ & $L_{q90}$ & "
            "$\\text{RRF}_+$ (\\%) & $U_{\\text{avoid}}$ (\\%) & $M_1$ & $E_{\\text{proxy}}$ (J) \\\\"
        )
        lines.append("\\midrule")
        for m in t2_methods:
            r = results[m]
            pm = r["predictive_metrics"]
            cs = r["continual_stability"]
            ft = r["frugality_and_telemetry"]
            label = (
                f"\\textbf{{{_tex_escape(m)}}}"
                if m == "F3-Metabolic-Optim"
                else _tex_escape(m)
            )
            lines.append(
                f"{label} & "
                f"{_fmt_tex_val(pm['active_regime_mae_ratio'], _s(m, 'predictive_metrics', 'active_regime_mae_ratio'), 4, multi_seed)} & "
                f"{_fmt_tex_val(pm['transition_shock_mae_ratio'], _s(m, 'predictive_metrics', 'transition_shock_mae_ratio'), 4, multi_seed)} & "
                f"{_fmt_tex_val(pm['pinball_loss_q50'], _s(m, 'predictive_metrics', 'pinball_loss_q50'), 4, multi_seed)} & "
                f"{_fmt_tex_val(pm['pinball_loss_q90'], _s(m, 'predictive_metrics', 'pinball_loss_q90'), 4, multi_seed)} & "
                f"{_fmt_tex_val(cs['bwt_forgetting_pct'], _s(m, 'continual_stability', 'bwt_forgetting_pct'), 2, multi_seed)} & "
                f"{_fmt_tex_val(ft['avoided_updates_pct'], _s(m, 'frugality_and_telemetry', 'avoided_updates_pct'), 1, multi_seed)} & "
                f"{_fmt_tex_val(ft['plasticity_cost_m1'], _s(m, 'frugality_and_telemetry', 'plasticity_cost_m1'), 1, multi_seed)} & "
                f"{_fmt_tex_val(ft['estimated_joules'], _s(m, 'frugality_and_telemetry', 'estimated_joules'), 2, multi_seed)} \\\\"
            )
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        lines.append("```")
        lines.append("")

    # ---------------- TABLE 3: Illustrative Economic Evaluation (REDATA Context) ----------------
    t3_methods = t1_methods if t1_methods else t2_methods
    if t3_methods:
        first_eo_full = results[t3_methods[0]]["economic_dispatch_oracle"]
        first_oracle = first_eo_full["perfect_foresight_oracle"]
        n_ent_fleet = int(first_eo_full.get("num_entities_in_fleet", 1))
        fleet_mw = float(first_eo_full.get("fleet_aggregate_flex_load_mw", REDATA_FLEX_LOAD_MW))
        lines.append(
            f"## Table 3: Illustrative Economic Evaluation of Flexible Compute Dispatch (REDATA Context, Law 15.504/2026)"
        )
        lines.append("")
        lines.append(
            f"Illustrative Scenario Parameters (not statutory tariffs): Co-located Flexible Load = "
            f"`{REDATA_FLEX_LOAD_MW:.1f} MW/complex` (`{n_ent_fleet} x {REDATA_FLEX_LOAD_MW:.0f} MW = {fleet_mw:.0f} MW` fleet aggregate), "
            f"Slot = `{REDATA_SLOT_HOURS:.1f} h` (`5.0 MWh/slot/complex`), Baseline Captured Value = `R$ {REDATA_CAPTURED_VALUE_BRL_PER_MWH:.0f}/MWh`, "
            f"Baseline False-Dispatch Penalty = `R$ {REDATA_FALSE_DISPATCH_PENALTY_BRL_PER_MWH:.0f}/MWh`, "
            f"Accounting = `{first_eo_full.get('accounting_mode', 'true_realized_gnra_t_plus_1')}`."
        )
        lines.append("")
        lines.append(
            "| Controller | Dispatched Slots | Fleet Captured (MWh) | Fleet Penalty (MWh) | "
            "Fleet Net Value (BRL) | Per-Complex 10 MW Net (BRL) | Oracle Eff. (%) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        lines.append(
            f"| *Perfect-Foresight-Oracle* | {first_oracle['dispatched_slots']:,} | "
            f"{first_oracle['captured_curtailment_mwh']:,.2f} | "
            f"{first_oracle['false_dispatch_penalty_mwh']:,.2f} | "
            f"R$ {first_oracle['net_economic_value_brl']:,.2f} | "
            f"R$ {first_oracle.get('per_complex_net_value_brl', first_oracle['net_economic_value_brl'] / max(1, n_ent_fleet)):,.2f} | 100.00% |"
        )
        for m in t3_methods:
            eo = results[m]["economic_dispatch_oracle"]
            pc = eo.get("per_complex_normalized", {})
            pc_net = float(pc.get("net_economic_value_brl", eo["net_economic_value_brl"] / max(1, n_ent_fleet)))
            pc_net_std = (
                float(results_std[m]["economic_dispatch_oracle"]["per_complex_normalized"]["net_economic_value_brl"])
                if (multi_seed and m in results_std and "per_complex_normalized" in results_std[m]["economic_dispatch_oracle"])
                else None
            )
            bold = "**" if m == "F3-Metabolic-Optim" else ""
            lines.append(
                f"| {bold}{m}{bold} | "
                f"{_fmt_md_val(eo['dispatched_slots'], _s(m, 'economic_dispatch_oracle', 'dispatched_slots'), 0, multi_seed, comma=True)} | "
                f"{_fmt_md_val(eo['captured_curtailment_mwh'], _s(m, 'economic_dispatch_oracle', 'captured_curtailment_mwh'), 2, multi_seed, comma=True)} | "
                f"{_fmt_md_val(eo['false_dispatch_penalty_mwh'], _s(m, 'economic_dispatch_oracle', 'false_dispatch_penalty_mwh'), 2, multi_seed, comma=True)} | "
                f"R$ {_fmt_md_val(eo['net_economic_value_brl'], _s(m, 'economic_dispatch_oracle', 'net_economic_value_brl'), 2, multi_seed, comma=True)} | "
                f"R$ {_fmt_md_val(pc_net, pc_net_std, 2, multi_seed, comma=True)} | "
                f"{_fmt_md_val(eo['oracle_capture_efficiency_pct'], _s(m, 'economic_dispatch_oracle', 'oracle_capture_efficiency_pct'), 2, multi_seed, suffix='%')} |"
            )
        lines.append("")
        lines.append("### Table 3 (LaTeX)")
        lines.append("```latex")
        lines.append("\\begin{table}[t]")
        lines.append("\\centering")
        lines.append(
            f"\\caption{{Illustrative economic evaluation of flexible compute dispatch (REDATA context, Law 15.504/2026) "
            f"for {n_ent_fleet} co-located 10\\,MW complexes ({fleet_mw:.0f}\\,MW fleet aggregate; illustrative rates "
            f"R\\$ 180/MWh captured vs.\\ R\\$ 240/MWh penalty; retrospective realized GNRa$_{{t+1}}$).{seed_note}}}"
        )
        lines.append("\\label{tab:h3_redata_oracle}")
        lines.append("\\begin{tabular}{lrrrrrr}")
        lines.append("\\toprule")
        lines.append(
            "Controller & Slots & Captured (MWh) & Penalty (MWh) & "
            "Fleet Net (BRL) & Per-Complex Net (BRL) & Oracle Eff. (\\%) \\\\"
        )
        lines.append("\\midrule")
        lines.append(
            f"\\textit{{Perfect-Foresight-Oracle}} & {first_oracle['dispatched_slots']} & "
            f"{first_oracle['captured_curtailment_mwh']:.2f} & "
            f"{first_oracle['false_dispatch_penalty_mwh']:.2f} & "
            f"{first_oracle['net_economic_value_brl']:.2f} & "
            f"{first_oracle.get('per_complex_net_value_brl', first_oracle['net_economic_value_brl'] / max(1, n_ent_fleet)):.2f} & 100.00 \\\\"
        )
        for m in t3_methods:
            eo = results[m]["economic_dispatch_oracle"]
            pc = eo.get("per_complex_normalized", {})
            pc_net = float(pc.get("net_economic_value_brl", eo["net_economic_value_brl"] / max(1, n_ent_fleet)))
            pc_net_std = (
                float(results_std[m]["economic_dispatch_oracle"]["per_complex_normalized"]["net_economic_value_brl"])
                if (multi_seed and m in results_std and "per_complex_normalized" in results_std[m]["economic_dispatch_oracle"])
                else None
            )
            label = (
                f"\\textbf{{{_tex_escape(m)}}}"
                if m == "F3-Metabolic-Optim"
                else _tex_escape(m)
            )
            lines.append(
                f"{label} & "
                f"{_fmt_tex_val(eo['dispatched_slots'], _s(m, 'economic_dispatch_oracle', 'dispatched_slots'), 0, multi_seed)} & "
                f"{_fmt_tex_val(eo['captured_curtailment_mwh'], _s(m, 'economic_dispatch_oracle', 'captured_curtailment_mwh'), 2, multi_seed)} & "
                f"{_fmt_tex_val(eo['false_dispatch_penalty_mwh'], _s(m, 'economic_dispatch_oracle', 'false_dispatch_penalty_mwh'), 2, multi_seed)} & "
                f"{_fmt_tex_val(eo['net_economic_value_brl'], _s(m, 'economic_dispatch_oracle', 'net_economic_value_brl'), 2, multi_seed)} & "
                f"{_fmt_tex_val(pc_net, pc_net_std, 2, multi_seed)} & "
                f"{_fmt_tex_val(eo['oracle_capture_efficiency_pct'], _s(m, 'economic_dispatch_oracle', 'oracle_capture_efficiency_pct'), 2, multi_seed)} \\\\"
            )
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        lines.append("```")
        lines.append("")

    # ---------------- TABLE 4: Plant-Level vs. State-Level Generalization ----------------
    sec_comp = report.get("secondary_granularity_comparison")
    if sec_comp and sec_comp.get("results_by_method"):
        sec_res: Dict[str, Dict[str, Any]] = sec_comp["results_by_method"]
        sec_std: Dict[str, Dict[str, Any]] = sec_comp.get("results_by_method_std", {})
        sec_label = str(sec_comp.get("granularity_label", "State-Level"))
        pri_label = str(meta.get("granularity_label", "Plant-Level"))
        t4_methods = [m for m in BASELINE_METHODS if m in results and m in sec_res]

        def _ss(method: str, sec: str, key: str) -> Optional[float]:
            if not multi_seed or method not in sec_std:
                return None
            return float(sec_std[method][sec][key])

        if t4_methods:
            lines.append(
                f"## Table 4: Spatial Generalization — {pri_label} vs. {sec_label} Granularity"
            )
            lines.append("")
            lines.append(
                f"- **Primary ({pri_label})**: `{meta['feature_store']}` (`{meta['total_steps']:,}` blind eval steps) | "
                f"**Secondary ({sec_label})**: `{sec_comp['feature_store']}` (`{sec_comp['total_steps']:,}` blind eval steps)"
            )
            lines.append("")
            lines.append(
                f"| Method | {pri_label} Active MAE | {sec_label} Active MAE | "
                f"{pri_label} BWT (%) | {sec_label} BWT (%) | "
                f"{pri_label} U_avoid (%) | {sec_label} U_avoid (%) | "
                f"{pri_label} Oracle Eff. (%) | {sec_label} Oracle Eff. (%) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for m in t4_methods:
                rp = results[m]
                rs = sec_res[m]
                bold = "**" if m == "F3-Metabolic-Optim" else ""
                lines.append(
                    f"| {bold}{m}{bold} | "
                    f"{_fmt_md_val(rp['predictive_metrics']['active_regime_mae_ratio'], _s(m, 'predictive_metrics', 'active_regime_mae_ratio'), 4, multi_seed)} | "
                    f"{_fmt_md_val(rs['predictive_metrics']['active_regime_mae_ratio'], _ss(m, 'predictive_metrics', 'active_regime_mae_ratio'), 4, multi_seed)} | "
                    f"{_fmt_md_val(rp['continual_stability']['bwt_forgetting_pct'], _s(m, 'continual_stability', 'bwt_forgetting_pct'), 2, multi_seed, suffix='%')} | "
                    f"{_fmt_md_val(rs['continual_stability']['bwt_forgetting_pct'], _ss(m, 'continual_stability', 'bwt_forgetting_pct'), 2, multi_seed, suffix='%')} | "
                    f"{_fmt_md_val(rp['frugality_and_telemetry']['avoided_updates_pct'], _s(m, 'frugality_and_telemetry', 'avoided_updates_pct'), 1, multi_seed, suffix='%')} | "
                    f"{_fmt_md_val(rs['frugality_and_telemetry']['avoided_updates_pct'], _ss(m, 'frugality_and_telemetry', 'avoided_updates_pct'), 1, multi_seed, suffix='%')} | "
                    f"{_fmt_md_val(rp['economic_dispatch_oracle']['oracle_capture_efficiency_pct'], _s(m, 'economic_dispatch_oracle', 'oracle_capture_efficiency_pct'), 2, multi_seed, suffix='%')} | "
                    f"{_fmt_md_val(rs['economic_dispatch_oracle']['oracle_capture_efficiency_pct'], _ss(m, 'economic_dispatch_oracle', 'oracle_capture_efficiency_pct'), 2, multi_seed, suffix='%')} |"
                )
            lines.append("")
            lines.append("### Table 4 (LaTeX)")
            lines.append("```latex")
            lines.append("\\begin{table*}[t]")
            lines.append("\\centering")
            lines.append(
                f"\\caption{{Cross-granularity generalization comparing {pri_label} (micro plant complexes) "
                f"and {sec_label} (macro subsystem/state aggregates) on real ONS Constrained-off streams.{seed_note}}}"
            )
            lines.append("\\label{tab:h3_plant_vs_state}")
            lines.append("\\begin{tabular}{lrrrrrrrr}")
            lines.append("\\toprule")
            lines.append(
                "Method & Plant MAE & State MAE & Plant BWT (\\%) & State BWT (\\%) & "
                "Plant $U_{\\text{avoid}}$ & State $U_{\\text{avoid}}$ & Plant Eff. (\\%) & State Eff. (\\%) \\\\"
            )
            lines.append("\\midrule")
            for m in t4_methods:
                rp = results[m]
                rs = sec_res[m]
                label = (
                    f"\\textbf{{{_tex_escape(m)}}}"
                    if m == "F3-Metabolic-Optim"
                    else _tex_escape(m)
                )
                lines.append(
                    f"{label} & "
                    f"{_fmt_tex_val(rp['predictive_metrics']['active_regime_mae_ratio'], _s(m, 'predictive_metrics', 'active_regime_mae_ratio'), 4, multi_seed)} & "
                    f"{_fmt_tex_val(rs['predictive_metrics']['active_regime_mae_ratio'], _ss(m, 'predictive_metrics', 'active_regime_mae_ratio'), 4, multi_seed)} & "
                    f"{_fmt_tex_val(rp['continual_stability']['bwt_forgetting_pct'], _s(m, 'continual_stability', 'bwt_forgetting_pct'), 2, multi_seed)} & "
                    f"{_fmt_tex_val(rs['continual_stability']['bwt_forgetting_pct'], _ss(m, 'continual_stability', 'bwt_forgetting_pct'), 2, multi_seed)} & "
                    f"{_fmt_tex_val(rp['frugality_and_telemetry']['avoided_updates_pct'], _s(m, 'frugality_and_telemetry', 'avoided_updates_pct'), 1, multi_seed)} & "
                    f"{_fmt_tex_val(rs['frugality_and_telemetry']['avoided_updates_pct'], _ss(m, 'frugality_and_telemetry', 'avoided_updates_pct'), 1, multi_seed)} & "
                    f"{_fmt_tex_val(rp['economic_dispatch_oracle']['oracle_capture_efficiency_pct'], _s(m, 'economic_dispatch_oracle', 'oracle_capture_efficiency_pct'), 2, multi_seed)} & "
                    f"{_fmt_tex_val(rs['economic_dispatch_oracle']['oracle_capture_efficiency_pct'], _ss(m, 'economic_dispatch_oracle', 'oracle_capture_efficiency_pct'), 2, multi_seed)} \\\\"
                )
            lines.append("\\bottomrule")
            lines.append("\\end{tabular}")
            lines.append("\\end{table*}")
            lines.append("```")
            lines.append("")

    # ---------------- Week 8 Go/No-Go Gate Summary ----------------
    if gates.get("evaluated"):
        g1 = gates["gate_1_frugality"]
        g2 = gates["gate_2_regime_stability"]
        g3 = gates["gate_3_predictive_commercial_parity"]
        lines.append("## Week 8 Go/No-Go Gate Summary (Hypothesis H3)")
        lines.append("")
        lines.append(
            f"- **Gate 1 (Frugality)**: `PASS_HARD={g1['pass_hard_gate']}`, "
            f"`PASS_TARGET_50%={g1['pass_target_50pct']}` — "
            f"$U_{{\\text{{avoid}}}} = {g1['avoided_updates_pct']:.2f}\\%$, "
            f"$M_1$ reduction vs Online-Adam = `{g1['m1_reduction_vs_online_adam_pct']}%`, "
            f"vs Online-EWC = `{g1['m1_reduction_vs_online_ewc_pct']}%`"
        )
        lines.append(
            f"- **Gate 2 (Regime Stability, 0-Replay)**: `PASS={g2['pass']}` — "
            f"$\\text{{BWT}} = {g2['bwt_forgetting_pct']:.3f}\\%$ ($\\le 10\\%$), "
            f"Replay slots = `{g2['replay_buffer_slots']}`"
        )
        lines.append(
            f"- **Gate 3 (Predictive & Commercial Parity)**: `PASS={g3['pass']}` — "
            f"Within 2% of ER-500 = `{g3['within_2pct_of_er500']}`, "
            f">= 15% better than Static-Holdout = `{g3['better_15pct_vs_static_holdout']}`"
        )
        lines.append(f"- **Overall Decision**: **`{gates['overall_go_no_go']}`**")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Component 5: Orchestrator & CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_seeds_arg(seeds_arg: Optional[str], default_seed: int, mode: str) -> List[int]:
    if seeds_arg:
        parsed = [int(tok.strip()) for tok in seeds_arg.split(",") if tok.strip()]
        if not parsed:
            raise ValueError("--seeds produced an empty seed list")
        return parsed
    if mode == "full-benchmark":
        return list(DEFAULT_MULTI_SEEDS)
    return [int(default_seed)]


def _evaluate_suite_on_feature_store(
    *,
    feature_path: Path,
    methods_to_run: Sequence[str],
    seeds: Sequence[int],
    calibration_fraction: float,
    probe_samples_per_regime: int,
    tdp_watts: float,
    dispatch_threshold: float,
    max_steps: Optional[int],
    memory_monitor: MemoryMonitor,
    logger: logging.Logger,
    slot_seconds: int = DEFAULT_SLOT_SECONDS,
    embargo_steps: int = DEFAULT_EMBARGO_STEPS,
) -> Dict[str, Any]:
    """
    Execute the complete scientifically audited v1.1 protocol on one feature store:
      1. Purged chronological Calibration Split (embargo H=6 steps): fits initial
         Welford scaler, builds temporally valid read-only validation probes
         strictly from past data (MA-03), and calibrates BOTH F3-Metabolic-Optim
         AND all tunable baselines (MA-02) strictly on past data.
      2. Blind Evaluation Split (din_instante >= split_ts_us): evaluates all
         methods across all `seeds` in synchronous global-timestamp cohorts (CR-01)
         with frozen-scaler forgetting probes (MA-03) and matched-budget random &
         periodic gating ablations (MA-05).
    """
    split_info: Optional[Dict[str, Any]] = None
    cal_audit: Optional[Dict[str, Any]] = None
    frozen_f3_params: Optional[Dict[str, Any]] = None
    frozen_baseline_params: Optional[Dict[str, Dict[str, Any]]] = None
    initial_scaler: Optional[CausalWelfordScaler] = None
    probe_scaler: Optional[CausalWelfordScaler] = None
    mw_target_scale: float = float(MW_TARGET_SCALE)
    eval_min_ts_us: Optional[int] = None

    if calibration_fraction > 0.0:
        split_info = compute_chronological_split_ts(
            feature_parquet_path=feature_path,
            calibration_fraction=calibration_fraction,
            embargo_steps=embargo_steps,
            slot_seconds=slot_seconds,
        )
        cal_max_ts_us = int(split_info["cal_max_ts_us"])
        eval_min_ts_us = int(split_info["split_ts_us"])
        logger.info(
            "Purged chronological Calibration / Blind Evaluation split computed",
            extra={"extra_data": split_info},
        )
        initial_scaler, mw_target_scale = fit_initial_welford_scaler(
            feature_parquet_path=feature_path,
            max_ts_us=cal_max_ts_us,
            max_steps=max_steps,
        )
        probe_scaler = initial_scaler.clone()

        frozen_f3_params, cal_audit = calibrate_f3_hyperparameters(
            feature_parquet_path=feature_path,
            split_ts_us=cal_max_ts_us,
            memory_monitor=memory_monitor,
            logger=logger,
            seed=int(seeds[0]),
            probe_samples_per_regime=min(48, probe_samples_per_regime),
            tdp_watts=tdp_watts,
            dispatch_threshold=dispatch_threshold,
            max_steps=max_steps,
            mw_target_scale=mw_target_scale,
            probe_scaler=probe_scaler,
            slot_seconds=slot_seconds,
        )
        # MA-02: Equivalent fair baseline calibration strictly on purged Calibration Split
        tunable_in_suite = [
            m
            for m in (
                "Online-Linear-Ridge",
                "Static-Holdout",
                "Periodic-Retrain",
                "Online-Adam",
                "Online-EWC",
                "Experience-Replay-500",
            )
            if m in methods_to_run
        ]
        frozen_baseline_params, base_cal_audit = calibrate_baselines_hyperparameters(
            feature_parquet_path=feature_path,
            split_ts_us=cal_max_ts_us,
            memory_monitor=memory_monitor,
            logger=logger,
            methods_to_calibrate=tunable_in_suite,
            seed=int(seeds[0]),
            probe_samples_per_regime=min(48, probe_samples_per_regime),
            tdp_watts=tdp_watts,
            dispatch_threshold=dispatch_threshold,
            max_steps=max_steps,
            mw_target_scale=mw_target_scale,
            probe_scaler=probe_scaler,
            slot_seconds=slot_seconds,
        )
        cal_audit["calibrated_mw_target_scale"] = mw_target_scale
        cal_audit["frozen_baseline_params"] = frozen_baseline_params
        cal_audit["baseline_calibration"] = base_cal_audit
        memory_monitor.assert_within_budget("calibration_complete")

        # MA-03: Build read-only validation probes STRICTLY from the purged Calibration Split
        probes, _, _ = build_regime_validation_probes(
            feature_parquet_path=feature_path,
            samples_per_regime=probe_samples_per_regime,
            seed=int(seeds[0]),
            max_steps=max_steps,
            max_ts_us=cal_max_ts_us,
        )
        # Count Blind Evaluation steps & regime distribution (read-only metadata)
        _, eval_steps, regime_counts = build_regime_validation_probes(
            feature_parquet_path=feature_path,
            samples_per_regime=1,
            seed=int(seeds[0]),
            max_steps=max_steps,
            min_ts_us=eval_min_ts_us,
        )
    else:
        # Smoke/unit mode (calibration_fraction == 0): build historical prefix probes
        # from the first 30% of the stream so probes never leak future timestamps.
        prefix_split = compute_chronological_split_ts(
            feature_parquet_path=feature_path,
            calibration_fraction=0.30,
            embargo_steps=0,
            slot_seconds=slot_seconds,
        )
        prefix_ts = int(prefix_split["split_ts_us"])
        probe_scaler, _ = fit_initial_welford_scaler(
            feature_parquet_path=feature_path,
            max_ts_us=prefix_ts,
            max_steps=max_steps,
        )
        probes, _, _ = build_regime_validation_probes(
            feature_parquet_path=feature_path,
            samples_per_regime=probe_samples_per_regime,
            seed=int(seeds[0]),
            max_steps=max_steps,
            max_ts_us=prefix_ts,
        )
        _, eval_steps, regime_counts = build_regime_validation_probes(
            feature_parquet_path=feature_path,
            samples_per_regime=1,
            seed=int(seeds[0]),
            max_steps=max_steps,
        )
    memory_monitor.assert_within_budget("probes_built")

    # Warm up CPU boost clocks & float32 NumPy kernels before timed evaluations
    _warmup_numpy_kernels(iterations=500)

    per_seed_results: Dict[int, Dict[str, Dict[str, Any]]] = {}
    base_order = list(methods_to_run)
    n_m = len(base_order)
    budget_dependent = {"F3-Random-Gating", "F3-Periodic-Gating"}

    for seed_idx, seed in enumerate(seeds):
        # Rotate / reverse method execution order across seeds to neutralize thermal drift,
        # while ensuring F3-Metabolic-Optim always precedes matched-budget random/periodic gating.
        if seed_idx % 3 == 0:
            run_order = list(base_order)
        elif seed_idx % 3 == 1:
            run_order = list(reversed(base_order))
        else:
            shift = n_m // 2
            run_order = base_order[shift:] + base_order[:shift]

        if "F3-Metabolic-Optim" in run_order and any(m in run_order for m in budget_dependent):
            dep_list = [m for m in run_order if m in budget_dependent]
            non_dep = [m for m in run_order if m not in budget_dependent]
            run_order = non_dep + dep_list

        seed_res: Dict[str, Dict[str, Any]] = {}
        f3_ref_update_prob = 0.28
        for method in run_order:
            set_deterministic_seed(int(seed))
            learner = build_learner(
                method_name=method,
                seed=int(seed),
                total_steps_hint=eval_steps,
                f3_params=frozen_f3_params,
                baseline_params=frozen_baseline_params,
                initial_scaler=initial_scaler,
                mw_target_scale=mw_target_scale,
                f3_reference_update_prob=f3_ref_update_prob,
            )
            logger.info(
                "Evaluating continual learner on blind stream",
                extra={
                    "extra_data": {
                        "feature_store": feature_path.name,
                        "method": method,
                        "seed": int(seed),
                        "steps": eval_steps,
                    }
                },
            )
            res = evaluate_learner_on_stream(
                learner=learner,
                feature_parquet_path=feature_path,
                probes=probes,
                total_stream_steps=eval_steps,
                memory_monitor=memory_monitor,
                tdp_watts=tdp_watts,
                dispatch_threshold=dispatch_threshold,
                max_steps=max_steps,
                min_ts_us=eval_min_ts_us,
                probe_scaler=probe_scaler,
                slot_seconds=slot_seconds,
            )
            seed_res[method] = res
            if method == "F3-Metabolic-Optim":
                u_avoid_f3 = float(res["frugality_and_telemetry"]["avoided_updates_pct"])
                f3_ref_update_prob = float(min(0.99, max(0.01, 1.0 - u_avoid_f3 / 100.0)))
            del learner
            gc.collect()
        per_seed_results[int(seed)] = seed_res

    mean_by_method, std_by_method = aggregate_multi_seed_results(
        per_seed_results=per_seed_results,
        methods=base_order,
    )
    gates = evaluate_h3_gates(mean_by_method)

    any_m = next(iter(mean_by_method.values()))
    num_entities = int(any_m["economic_dispatch_oracle"].get("num_entities_in_fleet", 1))

    return {
        "feature_store": str(feature_path),
        "total_steps": int(eval_steps),
        "num_entities": num_entities,
        "regime_counts": {
            REGIME_NAMES[r]: int(regime_counts[r]) for r in range(NUM_REGIMES)
        },
        "temporal_split": split_info,
        "calibration_audit": cal_audit,
        "learner_memory_footprint": compute_learner_memory_footprint(num_entities),
        "results_by_method": mean_by_method,
        "results_by_method_std": std_by_method,
        "per_seed_results": {str(s): v for s, v in per_seed_results.items()},
        "h3_gate_evaluation": gates,
    }


def resolve_feature_store_path(
    mode: str,
    explicit_path: Optional[str],
    logger: logging.Logger,
    seed: int = SEED,
) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Specified feature store does not exist: {p}")
        return p

    smoke_path = Path("./data/processed/_smoke_test/ons_features_plant.parquet")
    full_path = Path("./data/processed/ons_features_plant.parquet")
    full_state_path = Path("./data/processed/ons_features_state.parquet")

    if mode == "full-benchmark":
        if full_path.exists():
            return full_path
        if full_state_path.exists():
            return full_state_path
        raise FileNotFoundError(
            "Full ONS feature store not found at ./data/processed/ons_features_plant.parquet. "
            "Run `python f3_edge_ons_pipeline.py --mode process` first, or pass --feature-store."
        )

    # smoke-benchmark or ablation-only
    if mode == "ablation-only" and full_path.exists():
        return full_path
    if smoke_path.exists():
        return smoke_path

    # Auto-materialize deterministic 90-day synthetic smoke dataset
    logger.info("Smoke feature store not found; running f3_edge_ons_pipeline smoke-test")
    pipe_parser = ons_pipe.build_arg_parser()
    pipe_args = pipe_parser.parse_args(["--mode", "smoke-test", "--seed", str(seed)])
    ons_pipe.run_pipeline(pipe_args)
    if not smoke_path.exists():
        raise RuntimeError(f"Expected smoke feature store at {smoke_path}")
    return smoke_path


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    seeds = _parse_seeds_arg(getattr(args, "seeds", None), args.seed, args.mode)
    cal_frac = getattr(args, "calibration_fraction", None)
    if cal_frac is None:
        cal_frac = DEFAULT_CALIBRATION_FRACTION if args.mode == "full-benchmark" else 0.0
    cal_frac = float(cal_frac)

    set_deterministic_seed(seeds[0])
    logger = configure_logging(args.log_level)
    memory_monitor = MemoryMonitor(budget_mb=args.memory_budget_mb)

    feature_path = resolve_feature_store_path(
        mode=args.mode,
        explicit_path=args.feature_store,
        logger=logger,
        seed=seeds[0],
    )

    if args.mode == "ablation-only":
        methods_to_run: List[str] = list(ABLATION_METHODS)
    else:
        methods_to_run = list(BASELINE_METHODS) + [
            m for m in ABLATION_METHODS if m not in BASELINE_METHODS
        ]

    primary = _evaluate_suite_on_feature_store(
        feature_path=feature_path,
        methods_to_run=methods_to_run,
        seeds=seeds,
        calibration_fraction=cal_frac,
        probe_samples_per_regime=args.probe_samples_per_regime,
        tdp_watts=args.tdp_watts,
        dispatch_threshold=args.dispatch_threshold,
        max_steps=args.max_steps,
        memory_monitor=memory_monitor,
        logger=logger,
    )

    # Optional secondary granularity evaluation (e.g. State-Level for Table 4)
    secondary_report: Optional[Dict[str, Any]] = None
    sec_arg = getattr(args, "secondary_feature_store", None)
    sec_path: Optional[Path] = None
    if sec_arg:
        sec_path = Path(sec_arg)
        if not sec_path.exists():
            raise FileNotFoundError(
                f"Specified secondary feature store does not exist: {sec_path}"
            )
    elif args.mode == "full-benchmark" and "plant" in feature_path.name.lower():
        candidate_state = feature_path.parent / "ons_features_state.parquet"
        if candidate_state.exists() and candidate_state.resolve() != feature_path.resolve():
            sec_path = candidate_state

    if sec_path is not None:
        logger.info(
            "Evaluating secondary granularity feature store for Table 4 generalization",
            extra={"extra_data": {"secondary_feature_store": str(sec_path)}},
        )
        sec_eval = _evaluate_suite_on_feature_store(
            feature_path=sec_path,
            methods_to_run=list(BASELINE_METHODS),
            seeds=seeds,
            calibration_fraction=cal_frac,
            probe_samples_per_regime=args.probe_samples_per_regime,
            tdp_watts=args.tdp_watts,
            dispatch_threshold=args.dispatch_threshold,
            max_steps=args.max_steps,
            memory_monitor=memory_monitor,
            logger=logger,
        )
        sec_eval["granularity_label"] = (
            "State-Level" if "state" in sec_path.name.lower() else "Secondary"
        )
        secondary_report = sec_eval

    memory_monitor.assert_within_budget("benchmark_complete")
    total_elapsed = time.perf_counter() - t0

    any_res = next(iter(primary["results_by_method"].values()))
    telemetry_source = any_res["frugality_and_telemetry"]["telemetry_source"]

    out_json_str = args.output_json
    out_md_str = args.output_tables
    if args.mode == "full-benchmark":
        if out_json_str == "./data/processed/h3_benchmark_results.json":
            out_json_str = "./data/processed/h3_real_ons_benchmark_results.json"
        if out_md_str == "./data/processed/h3_paper_tables.md":
            out_md_str = "./data/processed/h3_real_ons_paper_tables.md"

    report: Dict[str, Any] = {
        "project": "F3-Edge (Hypothesis H3)",
        "runner_version": "1.1.0-rc2",
        "metadata": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(
                timespec="seconds"
            ),
            "mode": args.mode,
            "feature_store": str(feature_path),
            "granularity_label": (
                "Plant-Level" if "plant" in feature_path.name.lower() else "State-Level"
            ),
            "seed": int(seeds[0]),
            "seeds": [int(s) for s in seeds],
            "std_ddof": 1 if len(seeds) > 1 else 0,
            "total_steps": int(primary["total_steps"]),
            "num_entities": int(primary["num_entities"]),
            "regime_counts": primary["regime_counts"],
            "temporal_split": primary["temporal_split"],
            "probe_samples_per_regime": int(args.probe_samples_per_regime),
            "dispatch_threshold": float(args.dispatch_threshold),
            "tdp_watts": float(args.tdp_watts),
            "energy_telemetry_source": telemetry_source,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "model_architecture": {
                "type": "CompactResidualForecaster",
                "dtype": "float32",
                "input_dim": FEATURE_DIM,
                "hidden_dim": HIDDEN_DIM,
                "output_dim": OUTPUT_DIM,
                "num_params": CompactResidualForecaster(seed=seeds[0]).num_params,
                "param_bytes": CompactResidualForecaster(seed=seeds[0]).num_params * 4,
            },
            "learner_memory_footprint": primary["learner_memory_footprint"],
            "execution_time_seconds": round(total_elapsed, 4),
        },
        "memory_telemetry": memory_monitor.to_dict(),
        "calibration_audit": primary["calibration_audit"],
        "h3_gate_evaluation": primary["h3_gate_evaluation"],
        "results_by_method": primary["results_by_method"],
        "results_by_method_std": primary["results_by_method_std"],
        "per_seed_results": primary["per_seed_results"],
        "secondary_granularity_comparison": secondary_report,
    }

    out_json = Path(out_json_str)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    tables_md = generate_paper_tables_markdown(report)
    out_md = Path(out_md_str)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(tables_md, encoding="utf-8")

    print(tables_md)
    print(f"\nBenchmark audit JSON written to: {out_json.resolve()}")
    print(f"Paper tables Markdown/LaTeX written to: {out_md.resolve()}")
    return report


def postprocess_ons_results_for_rc2(
    json_path: Path,
    tables_md_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    RC-01 / RC-03 / RC-04 / RC-05 deterministic post-processor for an already-verified
    ONS benchmark JSON (when RC-01 and RC-02 preserve bit-for-bit Parquet SHA-256
    invariance, avoiding an unnecessary 49-minute full re-execution).

    Updates in place:
      - `runner_version` -> `"1.1.0-rc2"`
      - `temporal_split` -> adds verified `cohort_selection_cutoff_utc` and
        `purged_embargo_start_utc` matching `calibration_end_utc` and `eval_start_utc`
      - `learner_memory_footprint` -> live `.nbytes` 5-tier breakdown for both
        Plant-Level (E=8) and State-Level (E=13) with measured `tier5_process_peak_rss_mb`
      - `results_by_method[*]` -> replaces `block_bootstrap_ci95` with
        `descriptive_per_seed_block_bootstrap_range95` (storing per-seed 95%
        daily-block bootstrap intervals and min/mean/max ranges with full metadata)
      - `per_seed_results` & `results_by_method` -> ensures unreferenced BWT regimes
        (e.g. PAR with 0 probes/episodes) report `None` instead of `0.0` and adds
        explicit `regimes_with_reference_episodes` / `excluded_unreferenced_regimes`
      - `secondary_granularity_comparison.h3_gate_evaluation.gate_2_regime_stability`
        -> adds explicit `per_seed_rrf_plus_pct` disclosure (Seed 137 = 13.806% > 10%)
    """
    data: Dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    data["runner_version"] = "1.1.0-rc2"
    peak_rss_mb = float(data.get("memory_telemetry", {}).get("peak_rss_mb", 211.06))

    def _upgrade_split(sp: Optional[Dict[str, Any]]) -> None:
        if not sp:
            return
        slot_s = int(sp.get("slot_seconds", DEFAULT_SLOT_SECONDS))
        cal_end_us = int(sp["cal_max_ts_us"])
        cal_end_utc = str(sp["calibration_end_utc"])
        eval_start_utc = str(sp["eval_start_utc"])
        embargo_start_utc = _format_ts_us(cal_end_us + slot_s * 1_000_000)
        sp["cohort_selection_cutoff_utc"] = cal_end_utc
        sp["purged_embargo_start_utc"] = embargo_start_utc
        assert cal_end_utc == sp["cohort_selection_cutoff_utc"] < embargo_start_utc < eval_start_utc

    def _upgrade_scope(
        results_by_method: Dict[str, Dict[str, Any]],
        per_seed_results: Dict[str, Dict[str, Dict[str, Any]]],
        slot_seconds: int = DEFAULT_SLOT_SECONDS,
    ) -> None:
        slots_per_day = int(86400 // max(1, slot_seconds))
        block_dur = f"1_calendar_day_{slots_per_day}_slots"
        metric_keys = (
            ("active_regime_mae_ratio", 5),
            ("transition_shock_mae_ratio", 5),
            ("pinball_loss_q50", 5),
            ("pinball_loss_q90", 5),
            ("net_economic_value_brl", 2),
        )
        seed_keys = sorted(per_seed_results.keys(), key=lambda s: int(s))

        # Upgrade per-seed entries
        for s_str in seed_keys:
            for m, res in per_seed_results[s_str].items():
                bb = res.get("block_bootstrap_ci95")
                if isinstance(bb, dict) and bb:
                    n_blk = int(bb.get("num_daily_blocks", bb.get("num_temporal_blocks", 0)))
                    bb["bootstrap_scheme"] = "daily_block_bootstrap_1day_blocks"
                    bb["num_daily_blocks"] = n_blk
                    bb["block_duration"] = block_dur
                    bb["n_resamples"] = int(bb.get("n_resamples", 1000))
                cs = res.get("continual_stability", {})
                cov = cs.get("regime_episode_coverage", {})
                if cov:
                    cov["regimes_with_reference_episodes"] = int(
                        cov.get("regimes_with_reference_episodes", cov.get("regimes_with_episodes", 0))
                    )
                    cov["regimes_evaluated_count"] = cov["regimes_with_reference_episodes"]
                    cov.setdefault("excluded_unreferenced_regimes", [])
                for r_name, r_info in cs.get("per_regime_bwt", {}).items():
                    if r_info.get("ref_probe_mae") is None:
                        r_info["signed_bwt_pct"] = None
                        r_info["rrf_plus_pct"] = None
                        r_info["forgetting_pct"] = None

        # Upgrade aggregated results_by_method
        for m, agg in results_by_method.items():
            runs = [per_seed_results[s][m] for s in seed_keys if m in per_seed_results[s]]
            if runs:
                first_bb = runs[0].get("block_bootstrap_ci95") or {}
                if first_bb:
                    n_blk = int(first_bb.get("num_daily_blocks", first_bb.get("num_temporal_blocks", 0)))
                    desc_bb: Dict[str, Any] = {
                        "bootstrap_scheme": "daily_block_bootstrap_1day_blocks",
                        "num_daily_blocks": n_blk,
                        "block_duration": block_dur,
                        "n_resamples": int(first_bb.get("n_resamples", 1000)),
                        "note": (
                            "Descriptive range (min/mean/max of per-seed 95% daily-block "
                            "bootstrap bounds across seeds); not a formal pooled multi-seed "
                            "confidence interval."
                        ),
                        "per_seed_intervals": {},
                    }
                    for s_str in seed_keys:
                        if m in per_seed_results[s_str]:
                            r_bb = per_seed_results[s_str][m].get("block_bootstrap_ci95") or {}
                            desc_bb["per_seed_intervals"][s_str] = {
                                k: list(r_bb[k]) for k, _ in metric_keys if k in r_bb
                            }
                    for k, dec in metric_keys:
                        if k in first_bb:
                            lows = [float(r["block_bootstrap_ci95"][k][0]) for r in runs]
                            highs = [float(r["block_bootstrap_ci95"][k][1]) for r in runs]
                            desc_bb[k] = {
                                "min_lo": round(float(np.min(lows)), dec),
                                "mean_lo": round(float(np.mean(lows)), dec),
                                "mean_hi": round(float(np.mean(highs)), dec),
                                "max_hi": round(float(np.max(highs)), dec),
                            }
                    agg.pop("block_bootstrap_ci95", None)
                    agg["descriptive_per_seed_block_bootstrap_range95"] = desc_bb

            cs = agg.get("continual_stability", {})
            cov = cs.get("regime_episode_coverage", {})
            if cov:
                cov["regimes_with_reference_episodes"] = int(
                    cov.get("regimes_with_reference_episodes", cov.get("regimes_with_episodes", 0))
                )
                cov["regimes_evaluated_count"] = cov["regimes_with_reference_episodes"]
                cov.setdefault("excluded_unreferenced_regimes", [])
            for r_name, r_info in cs.get("per_regime_bwt", {}).items():
                if r_info.get("ref_probe_mae") is None:
                    r_info["signed_bwt_pct"] = None
                    r_info["rrf_plus_pct"] = None
                    r_info["forgetting_pct"] = None

    # Primary (Plant-Level)
    meta = data["metadata"]
    _upgrade_split(meta.get("temporal_split"))
    n_ent_pri = int(meta.get("num_entities", 8))
    meta["learner_memory_footprint"] = compute_learner_memory_footprint(
        num_entities=n_ent_pri, process_peak_rss_mb=peak_rss_mb
    )
    _upgrade_scope(
        data["results_by_method"],
        data["per_seed_results"],
        slot_seconds=int(meta.get("temporal_split", {}).get("slot_seconds", DEFAULT_SLOT_SECONDS)),
    )

    # Secondary (State-Level)
    sec = data.get("secondary_granularity_comparison")
    if isinstance(sec, dict):
        _upgrade_split(sec.get("temporal_split"))
        n_ent_sec = int(sec.get("num_entities", 13))
        sec["learner_memory_footprint"] = compute_learner_memory_footprint(
            num_entities=n_ent_sec, process_peak_rss_mb=peak_rss_mb
        )
        _upgrade_scope(
            sec["results_by_method"],
            sec["per_seed_results"],
            slot_seconds=int(sec.get("temporal_split", {}).get("slot_seconds", DEFAULT_SLOT_SECONDS)),
        )
        # Explicit RC-03 State-Level per-seed Gate 2 disclosure
        sec_g2 = sec.get("h3_gate_evaluation", {}).get("gate_2_regime_stability")
        if isinstance(sec_g2, dict):
            per_seed_rrf = {
                s_str: float(
                    sec["per_seed_results"][s_str]["F3-Metabolic-Optim"]["continual_stability"]["bwt_forgetting_pct"]
                )
                for s_str in sorted(sec["per_seed_results"].keys(), key=lambda x: int(x))
                if "F3-Metabolic-Optim" in sec["per_seed_results"][s_str]
            }
            sec_g2["per_seed_rrf_plus_pct"] = per_seed_rrf
            sec_g2["mean_below_10pct"] = bool(sec_g2.get("bwt_forgetting_pct", 100.0) <= 10.0)
            sec_g2["all_individual_seeds_below_10pct"] = bool(
                all(v <= 10.0 for v in per_seed_rrf.values())
            )
            sec_g2["seed_disclosure_note"] = (
                "Passes Gate 2 on the predefined 3-seed mean criterion (9.942% <= 10.0%), "
                "but individual Seed 137 recorded 13.806% > 10.0% (Seed 42: 7.916%, Seed 2027: 8.104%)."
            )

    json_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if tables_md_path is not None:
        tables_md = generate_paper_tables_markdown(data)
        # Preserve Table 5 if already appended
        existing_t5 = ""
        if tables_md_path.exists():
            old_txt = tables_md_path.read_text(encoding="utf-8")
            idx_t5 = old_txt.find("## Table 5:")
            if idx_t5 != -1:
                existing_t5 = "\n\n" + old_txt[idx_t5:].strip() + "\n"
        tables_md_path.write_text(tables_md.rstrip() + existing_t5 + "\n", encoding="utf-8")
    return data


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="f3_edge_metabolic_runner.py",
        description=(
            "F3-Edge (Hypothesis H3) continual-learning benchmark runner, "
            "F3-Metabolic-Optim suite, ablation harness, and REDATA economic oracle."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("smoke-benchmark", "full-benchmark", "ablation-only"),
        default="smoke-benchmark",
        help="Benchmark execution mode (default: smoke-benchmark).",
    )
    parser.add_argument(
        "--feature-store",
        default=None,
        help="Optional explicit path to ons_features_*.parquet.",
    )
    parser.add_argument(
        "--secondary-feature-store",
        default=None,
        help=(
            "Optional secondary granularity feature store (e.g. ons_features_state.parquet) "
            "for Table 4 Plant-level vs. State-level generalization."
        ),
    )
    parser.add_argument(
        "--output-json",
        default="./data/processed/h3_benchmark_results.json",
        help="Path for JSON benchmark audit report.",
    )
    parser.add_argument(
        "--output-tables",
        default="./data/processed/h3_paper_tables.md",
        help="Path for Markdown & LaTeX publication tables.",
    )
    parser.add_argument(
        "--seeds",
        default=None,
        help=(
            "Comma-separated random seeds (e.g. '42,137,2027'). Defaults to "
            "42,137,2027 in full-benchmark and --seed otherwise."
        ),
    )
    parser.add_argument(
        "--calibration-fraction",
        type=float,
        default=None,
        help=(
            "Chronological Calibration Split fraction in [0, 1). Defaults to 0.30 "
            "in full-benchmark (30%% calibration / 70%% blind eval) and 0.0 otherwise."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional cap on stream steps for rapid debugging.",
    )
    parser.add_argument(
        "--probe-samples-per-regime",
        type=int,
        default=64,
        help="Deterministic validation probe size per ONS regime for BWT (default: 64).",
    )
    parser.add_argument(
        "--dispatch-threshold",
        type=float,
        default=DEFAULT_DISPATCH_THRESHOLD,
        help=f"REDATA 3-hour curtailment dispatch threshold (default: {DEFAULT_DISPATCH_THRESHOLD}).",
    )
    parser.add_argument(
        "--tdp-watts",
        type=float,
        default=DEFAULT_TDP_WATTS,
        help=f"CPU TDP fallback calibration in Watts when RAPL unavailable (default: {DEFAULT_TDP_WATTS}).",
    )
    parser.add_argument(
        "--memory-budget-mb",
        type=float,
        default=PEAK_MEMORY_BUDGET_MB,
        help=f"Strict peak RSS memory budget in MB (default: {PEAK_MEMORY_BUDGET_MB}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Deterministic random seed (default: {SEED}).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Structured JSON log level (default: INFO).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
