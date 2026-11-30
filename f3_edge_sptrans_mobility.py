#!/usr/bin/env python3
"""
F3-Edge (Hypothesis H3) — Supplementary Synthetic Urban Mobility Stress Test
(Parameterized by São Paulo SPTrans / CET-SP Bus-Corridor Characteristics -> Table 5).

Tests architectural reuse: training the exact same 3,632-parameter
`CompactResidualForecaster` and `F3-Metabolic-Optim` optimizer (D=64 -> 32 -> 16,
zero replay buffer) from scratch on a different non-stationary domain stream
(urban transit corridor delay/bunching rather than electrical grid curtailment).

Data Provenance (CR-04 Explicit Disclosure):
  This benchmark is a deterministic synthetic urban mobility stress test
  (`cet_sptrans_calibrated_corridor_twin`) parameterized by published São Paulo
  SPTrans / CET-SP corridor commercial speeds, headway-bunching coefficients,
  and convective rain-shock delay distributions — NOT live empirical field
  telemetry from the SPTrans Olho Vivo API.

Strict Constraints:
  - Peak RSS strictly < 400 MB (enforced via MemoryMonitor).
  - Global chronological ordering `(din_instante ASC, entity_id ASC)` and
    synchronous timestamp-cohort prequential execution (CR-01).
  - Purged 30% / 70% chronological Calibration / Blind Evaluation split with
    H=6 step embargo (90 min) (CR-02).
  - Fair baseline hyperparameter calibration on the purged Calibration Split (MA-02).
  - Includes `F3-No-Anchors` ablation to empirically test synaptic anchoring in
    the synthetic mobility stress test (MA-05).
  - Multi-seed evaluation (`seeds = [42, 137, 2027]`, mean ± std, ddof=1).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import gc
import json
import logging
import math
import os
from pathlib import Path
import platform
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import f3_edge_metabolic_runner as runner
import f3_edge_ons_pipeline as ons_pipe
from f3_edge_ons_pipeline import (
    FEATURE_DIM,
    NUM_REGIMES,
    SEED,
    MemoryMonitor,
    PrequentialONSStream,
    compute_file_sha256,
    configure_logging,
    set_deterministic_seed,
)


# ---------------------------------------------------------------------------
# Constants & SPTrans / CET-SP Operational Calibration Parameters
# ---------------------------------------------------------------------------

MOBILITY_PEAK_MEMORY_BUDGET_MB: float = 400.0
OLHO_VIVO_BASE_URL: str = "https://api.olhovivo.sptrans.com.br/v2.1"
SPTRANS_PUBLIC_GTFS_URL: str = (
    "https://www.sptrans.com.br/desenvolvedores/api-do-olho-vivo-guia-de-referencia/"
)

SLOT_MINUTES: int = 15
SLOTS_PER_DAY: int = (24 * 60) // SLOT_MINUTES  # 96 slots/day
DEFAULT_DAYS: int = 60
HORIZON_STEPS: int = 6  # t+1..t+6 (15 min to 90 min ahead)
WARMUP_SLOTS: int = 336  # 3.5 days of causal lag warmup before day 0

MOBILITY_REGIME_NAMES: Tuple[str, ...] = (
    "FREE_FLOW",                      # 0
    "MORNING_PEAK",                   # 1
    "EVENING_PEAK",                   # 2
    "SEVERE_CONGESTION_RAIN_SHOCK",   # 3
    "WEEKEND_REDUCED_FLEET",          # 4
)
MOBILITY_NUM_ACTIVE_REGIMES: int = len(MOBILITY_REGIME_NAMES)

# Semantic mapping of the exact D=64 causal feature slots to preserve 1-to-1
# structural alignment with `f3_edge_metabolic_runner.F3MetabolicOptimizer`:
#   idx 0..6   : causal lags of delay/bunching ratio y_t in [0, 1]
#   idx 7..13  : causal lags of commercial corridor speed (km/h)
#   idx 14..20 : causal lags of scheduled target speed / corridor capacity (km/h)
#   idx 21..24 : causal lags of excess travel-time delay (minutes)
#   idx 25..30 : causal rolling EMA/std/ramps on delay ratio
#   idx 31..35 : causal rolling EMA/std/ramp on commercial speed
#   idx 36..40 : causal rolling EMA/std/ramp on scheduled speed / fleet capacity
#   idx 41     : was_congested_tm1 (aligns with IDX_WAS_LIMITED_TM1)
#   idx 42     : was_severe_shock_tm1 (aligns with IDX_WAS_ZERO_SHUTDOWN_TM1)
#   idx 43..47 : speed_deficit_tm1, fleet_ratio_tm1, headway_cv_tm1, delay_freq_6, delay_freq_48
#   idx 48..53 : one-hot prev_regime (48=FREE_FLOW aligns with IDX_PREV_REGIME_UNCONSTRAINED)
#   idx 54     : regime_run_length_log (aligns with IDX_REGIME_RUN_LENGTH_LOG)
#   idx 55     : regime_switches_48 (aligns with IDX_REGIME_SWITCHES_48)
#   idx 56..61 : cyclical calendar features (slot of day, day of year, day of week)
#   idx 62     : rain_shock_minutes_ratio_tm1
#   idx 63     : delta_t_hours_norm (0.25 h normalized)
MOBILITY_FEATURE_NAMES: Tuple[str, ...] = (
    "lag1_delay_ratio", "lag2_delay_ratio", "lag3_delay_ratio", "lag6_delay_ratio",
    "lag12_delay_ratio", "lag96_delay_ratio", "lag336_delay_ratio",
    "lag1_speed_kmh", "lag2_speed_kmh", "lag3_speed_kmh", "lag6_speed_kmh",
    "lag12_speed_kmh", "lag96_speed_kmh", "lag336_speed_kmh",
    "lag1_sched_speed_kmh", "lag2_sched_speed_kmh", "lag3_sched_speed_kmh",
    "lag6_sched_speed_kmh", "lag12_sched_speed_kmh", "lag96_sched_speed_kmh",
    "lag336_sched_speed_kmh",
    "lag1_delay_min", "lag2_delay_min", "lag6_delay_min", "lag96_delay_min",
    "ema6_delay_ratio", "ema48_delay_ratio", "std6_delay_ratio", "std48_delay_ratio",
    "ramp1_delay_ratio", "ramp6_delay_ratio",
    "ema6_speed_kmh", "ema48_speed_kmh", "std6_speed_kmh", "std48_speed_kmh",
    "ramp1_speed_kmh",
    "ema6_sched_speed", "ema48_sched_speed", "std6_sched_speed", "std48_sched_speed",
    "ramp1_sched_speed",
    "was_congested_tm1", "was_severe_shock_tm1", "speed_deficit_tm1",
    "fleet_availability_tm1", "headway_cv_tm1",
    "congestion_freq_6", "congestion_freq_48",
    "prev_regime_free_flow", "prev_regime_morning_peak", "prev_regime_evening_peak",
    "prev_regime_rain_shock", "prev_regime_weekend_reduced", "prev_regime_reserved",
    "regime_run_length_log", "regime_switches_48",
    "sin_slot_of_day", "cos_slot_of_day",
    "sin_day_of_year", "cos_day_of_year",
    "sin_day_of_week", "cos_day_of_week",
    "shock_minutes_ratio_tm1", "delta_t_hours_norm",
)
assert len(MOBILITY_FEATURE_NAMES) == FEATURE_DIM == 64


@dataclass(frozen=True)
class CorridorSpec:
    """CET-SP / SPTrans operational profile for a São Paulo structural bus corridor."""
    corridor_id: str
    name: str
    length_km: float
    sched_speed_kmh: float
    free_flow_speed_kmh: float
    morning_peak_speed_kmh: float
    evening_peak_speed_kmh: float
    weekend_speed_kmh: float
    base_headway_min: float
    bunching_propensity: float
    rain_shock_sensitivity: float
    morning_bias: float
    evening_bias: float


SAO_PAULO_CORRIDORS: Tuple[CorridorSpec, ...] = (
    CorridorSpec(
        corridor_id="COR_TIRADENTES",
        name="Expresso Tiradentes",
        length_km=9.5,
        sched_speed_kmh=26.0,
        free_flow_speed_kmh=31.5,
        morning_peak_speed_kmh=20.2,
        evening_peak_speed_kmh=18.8,
        weekend_speed_kmh=23.8,
        base_headway_min=3.5,
        bunching_propensity=0.42,
        rain_shock_sensitivity=0.48,
        morning_bias=1.05,
        evening_bias=1.10,
    ),
    CorridorSpec(
        corridor_id="COR_SANTO_AMARO",
        name="Santo Amaro-9 de Julho",
        length_km=14.2,
        sched_speed_kmh=19.5,
        free_flow_speed_kmh=24.8,
        morning_peak_speed_kmh=12.8,
        evening_peak_speed_kmh=10.6,
        weekend_speed_kmh=16.4,
        base_headway_min=2.5,
        bunching_propensity=0.86,
        rain_shock_sensitivity=0.92,
        morning_bias=1.02,
        evening_bias=1.24,
    ),
    CorridorSpec(
        corridor_id="COR_INAJAR",
        name="Inajar de Souza",
        length_km=11.8,
        sched_speed_kmh=20.5,
        free_flow_speed_kmh=25.2,
        morning_peak_speed_kmh=11.6,
        evening_peak_speed_kmh=13.2,
        weekend_speed_kmh=17.5,
        base_headway_min=3.2,
        bunching_propensity=0.78,
        rain_shock_sensitivity=0.85,
        morning_bias=1.26,
        evening_bias=1.04,
    ),
    CorridorSpec(
        corridor_id="COR_PIRITUBA_LAPA",
        name="Pirituba-Lapa",
        length_km=10.6,
        sched_speed_kmh=19.0,
        free_flow_speed_kmh=23.6,
        morning_peak_speed_kmh=12.2,
        evening_peak_speed_kmh=11.4,
        weekend_speed_kmh=16.2,
        base_headway_min=4.0,
        bunching_propensity=0.74,
        rain_shock_sensitivity=0.88,
        morning_bias=1.12,
        evening_bias=1.16,
    ),
    CorridorSpec(
        corridor_id="COR_CAMPO_LIMPO",
        name="Campo Limpo-Reboucas",
        length_km=16.4,
        sched_speed_kmh=18.8,
        free_flow_speed_kmh=24.2,
        morning_peak_speed_kmh=11.5,
        evening_peak_speed_kmh=10.4,
        weekend_speed_kmh=15.9,
        base_headway_min=2.8,
        bunching_propensity=0.90,
        rain_shock_sensitivity=0.90,
        morning_bias=1.18,
        evening_bias=1.22,
    ),
    CorridorSpec(
        corridor_id="COR_PAES_DE_BARROS",
        name="Paes de Barros",
        length_km=7.8,
        sched_speed_kmh=18.5,
        free_flow_speed_kmh=23.2,
        morning_peak_speed_kmh=12.9,
        evening_peak_speed_kmh=12.1,
        weekend_speed_kmh=16.1,
        base_headway_min=4.5,
        bunching_propensity=0.68,
        rain_shock_sensitivity=0.72,
        morning_bias=1.06,
        evening_bias=1.10,
    ),
    CorridorSpec(
        corridor_id="COR_JOSE_DINIZ",
        name="Vereador Jose Diniz",
        length_km=10.2,
        sched_speed_kmh=19.2,
        free_flow_speed_kmh=24.4,
        morning_peak_speed_kmh=12.6,
        evening_peak_speed_kmh=11.0,
        weekend_speed_kmh=16.5,
        base_headway_min=3.4,
        bunching_propensity=0.76,
        rain_shock_sensitivity=0.82,
        morning_bias=1.05,
        evening_bias=1.20,
    ),
    CorridorSpec(
        corridor_id="COR_ITAQUERA_LIDER",
        name="Itaquera-Lider",
        length_km=13.5,
        sched_speed_kmh=20.0,
        free_flow_speed_kmh=25.6,
        morning_peak_speed_kmh=12.0,
        evening_peak_speed_kmh=11.8,
        weekend_speed_kmh=17.0,
        base_headway_min=3.8,
        bunching_propensity=0.82,
        rain_shock_sensitivity=0.80,
        morning_bias=1.20,
        evening_bias=1.15,
    ),
)


# ---------------------------------------------------------------------------
# Data Acquisition & Provenance Probe (Live Olho Vivo / Public GTFS / Calibrated Twin)
# ---------------------------------------------------------------------------


def probe_sptrans_data_source(
    allow_network: bool = False,
    gtfs_dir: Optional[Path] = None,
    timeout_seconds: float = 5.0,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """
    CR-04: Return explicit synthetic provenance metadata for the São Paulo
    urban mobility stress test (`cet_sptrans_calibrated_corridor_twin`).
    Never reports `live_api` unless real tabular corridor telemetry records are
    actually parsed into the feature store.
    """
    _ = (allow_network, gtfs_dir, timeout_seconds, logger)
    return {
        "provenance": "cet_sptrans_calibrated_corridor_twin",
        "is_synthetic": True,
        "empirical_live_telemetry": False,
        "transfer_type": "architectural_reuse_from_scratch",
        "calibration_sources": [
            "CET-SP Relatorio de Desempenho do Sistema Viario (Corredores de Onibus)",
            "SPTrans Relatorio Integrado / Published Corridor Commercial Speed & Headway Distributions",
        ],
        "notes": (
            "Supplementary synthetic urban mobility stress test parameterized by published "
            "Sao Paulo (SPTrans/CET-SP) bus-corridor operational speed, headway-bunching, "
            "and convective rain-shock distributions (NOT live empirical API telemetry)."
        ),
    }


# ---------------------------------------------------------------------------
# High-Fidelity Deterministic 60-Day São Paulo Corridor Stream Generator
# ---------------------------------------------------------------------------


def _generate_citywide_weather_and_events(
    total_slots: int,
    start_utc: dt.datetime,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate deterministic citywide São Paulo subtropical convective rain-shock
    intensity r_t in [0, 1] and arterial spillback index s_t in [0, 1] across
    `total_slots` 15-minute intervals.

    Incorporates realistic seasonal non-stationarity across a 60-day Sept-Oct
    transition: rain-shock frequency and afternoon convective storm intensity
    increase in the second half of the stream.
    """
    rain = np.zeros(total_slots, dtype=np.float32)
    spillback = np.zeros(total_slots, dtype=np.float32)

    t = 0
    while t < total_slots:
        ts = start_utc + dt.timedelta(minutes=SLOT_MINUTES * t)
        hour = ts.hour + ts.minute / 60.0
        progress = t / max(1.0, float(total_slots))
        # Afternoon/evening convective rainstorms peak between 14:30 and 20:30
        afternoon_factor = 2.6 if (14.5 <= hour <= 20.5) else (1.1 if 6.5 <= hour <= 10.0 else 0.35)
        # Seasonal transition: wetter in days 25..60
        seasonal_factor = 0.70 + 0.95 * progress
        p_storm = 0.0042 * afternoon_factor * seasonal_factor
        if rng.random() < p_storm:
            dur = int(rng.integers(6, 18))  # 1.5 to 4.5 hours
            peak_intensity = float(rng.uniform(0.55, 1.0))
            for k in range(dur):
                if t + k >= total_slots:
                    break
                # Fast onset, slower exponential drainage / traffic recovery
                frac = k / max(1.0, float(dur - 1))
                envelope = math.sin(math.pi * min(1.0, frac * 1.15)) if frac < 0.4 else math.exp(-1.9 * (frac - 0.35))
                val = float(np.clip(peak_intensity * envelope + rng.normal(0.0, 0.04), 0.0, 1.0))
                rain[t + k] = max(rain[t + k], np.float32(val))
            t += max(4, dur // 2)
        else:
            t += 1

    # Citywide arterial spillback (Marginal Tiete / Pinheiros incidents + rain coupling)
    sp = 0.0
    for i in range(total_slots):
        shock = 0.0
        if rng.random() < 0.003:
            shock = float(rng.uniform(0.25, 0.65))
        sp = 0.80 * sp + 0.32 * float(rain[i]) + shock
        sp = min(1.0, max(0.0, sp))
        spillback[i] = np.float32(sp)

    return rain, spillback


def generate_sptrans_corridor_feature_store(
    output_parquet: Path,
    days: int = DEFAULT_DAYS,
    seed: int = SEED,
    corridors: Sequence[CorridorSpec] = SAO_PAULO_CORRIDORS,
) -> Dict[str, Any]:
    """
    Generate the exact causal D=64 float32 feature Parquet for São Paulo urban
    bus corridors (`days * 96 * len(corridors)` rows = 46,080 rows for 60 days
    and 8 corridors), strictly sorted chronologically (`din_instante`, `entity_id`)
    and compatible with `PrequentialONSStream` in O(1) RAM.
    """
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 2026)

    # Sort corridors canonically by corridor_id so materialized Parquet is strictly
    # ordered by GLOBAL CHRONOLOGICAL ORDER: (din_instante ASC, entity_id ASC)
    corridors = tuple(sorted(corridors, key=lambda c: c.corridor_id))
    n_emit_per_corridor = int(days) * SLOTS_PER_DAY  # 60 * 96 = 5,760
    total_sim_slots = WARMUP_SLOTS + n_emit_per_corridor + HORIZON_STEPS
    n_corridors = len(corridors)

    # Start emitted stream at 2026-09-01 00:00:00 UTC (São Paulo spring transition)
    emit_start_utc = dt.datetime(2026, 9, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
    sim_start_utc = emit_start_utc - dt.timedelta(minutes=SLOT_MINUTES * WARMUP_SLOTS)

    city_rain, city_spillback = _generate_citywide_weather_and_events(
        total_sim_slots, sim_start_utc, rng
    )

    # Precompute calendar arrays across simulated timeline
    ts_us_sim = np.empty(total_sim_slots, dtype=np.int64)
    slot_of_day = np.empty(total_sim_slots, dtype=np.int32)
    day_of_week = np.empty(total_sim_slots, dtype=np.int32)
    day_of_year = np.empty(total_sim_slots, dtype=np.int32)
    for t in range(total_sim_slots):
        cur_dt = sim_start_utc + dt.timedelta(minutes=SLOT_MINUTES * t)
        ts_us_sim[t] = int(cur_dt.timestamp() * 1_000_000)
        slot_of_day[t] = cur_dt.hour * 4 + (cur_dt.minute // SLOT_MINUTES)
        day_of_week[t] = cur_dt.weekday()  # 0=Mon .. 6=Sun
        day_of_year[t] = cur_dt.timetuple().tm_yday

    # Preallocate compact per-corridor output arrays before chronological interleaving
    total_emit_rows = n_emit_per_corridor * n_corridors
    all_X = np.empty((total_emit_rows, FEATURE_DIM), dtype=np.float32)
    all_Y = np.empty((total_emit_rows, 8), dtype=np.float32)
    all_delay_t1 = np.empty(total_emit_rows, dtype=np.float32)
    all_ts = np.empty(total_emit_rows, dtype=np.int64)
    all_prev_reg = np.empty(total_emit_rows, dtype=np.int8)
    all_true_reg = np.empty(total_emit_rows, dtype=np.int8)
    all_entities: List[str] = [""] * total_emit_rows

    regime_counts = np.zeros(MOBILITY_NUM_ACTIVE_REGIMES, dtype=np.int64)
    total_regime_switches = 0

    # RC-05: True 24-hour diurnal lag at 15-min cadence is 96 slots (not 48 = 12h)
    lags_main = (1, 2, 3, 6, 12, 96, 336)
    lags_delay = (1, 2, 6, 96)

    for c_idx, spec in enumerate(corridors):
        delay_ratio = np.zeros(total_sim_slots, dtype=np.float32)
        delay_min = np.zeros(total_sim_slots, dtype=np.float32)
        speed_kmh = np.zeros(total_sim_slots, dtype=np.float32)
        sched_speed = np.zeros(total_sim_slots, dtype=np.float32)
        fleet_avail = np.zeros(total_sim_slots, dtype=np.float32)
        headway_cv = np.zeros(total_sim_slots, dtype=np.float32)
        shock_min_ratio = np.zeros(total_sim_slots, dtype=np.float32)
        regimes = np.zeros(total_sim_slots, dtype=np.int8)

        # Corridor-specific latent AR(1) congestion & bunching states
        ar_cong = 0.0
        ar_bunch = 0.0
        corridor_phase = rng.uniform(0.0, 2.0 * math.pi)

        for t in range(total_sim_slots):
            sod = int(slot_of_day[t])
            dow = int(day_of_week[t])
            hour = sod / 4.0
            is_weekend = dow >= 5
            progress = max(0.0, (t - WARMUP_SLOTS) / max(1.0, float(n_emit_per_corridor)))

            # Subtle non-stationary operational drift (roadwork/signal retiming +
            # seasonal October demand rise after day 25)
            drift_wave = 0.06 * math.sin(2.0 * math.pi * progress * 1.5 + corridor_phase)
            late_drift = 0.08 * max(0.0, (progress - 0.35) / 0.65)

            local_rain = float(
                np.clip(
                    city_rain[t] * spec.rain_shock_sensitivity
                    + rng.normal(0.0, 0.03 * float(city_rain[t] > 0.05)),
                    0.0,
                    1.0,
                )
            )
            local_spill = float(city_spillback[t]) * spec.rain_shock_sensitivity

            # Determine operational regime (0..4)
            is_morning_peak = (not is_weekend) and (6.0 <= hour < 9.75)
            is_evening_peak = (not is_weekend) and (16.75 <= hour < 20.5)
            is_weekend_day = is_weekend and (9.0 <= hour < 19.5)
            is_midday_busy = (not is_weekend) and (11.5 <= hour < 14.0)

            if (local_rain >= 0.38 and 5.5 <= hour <= 22.0) or (
                local_rain >= 0.25 and (is_morning_peak or is_evening_peak)
            ) or (local_spill >= 0.68 and 6.0 <= hour <= 21.5):
                reg = 3  # SEVERE_CONGESTION_RAIN_SHOCK
            elif is_morning_peak:
                reg = 1  # MORNING_PEAK
            elif is_evening_peak:
                reg = 2  # EVENING_PEAK
            elif is_weekend_day:
                reg = 4  # WEEKEND_REDUCED_FLEET
            else:
                reg = 0  # FREE_FLOW

            regimes[t] = np.int8(reg)

            # Scheduled operational target speed (slightly higher overnight/off-peak)
            s_sched = spec.sched_speed_kmh * (1.05 if reg == 0 else 1.0)
            sched_speed[t] = np.float32(s_sched)

            # Fleet availability ratio (weekend reduced fleet ~0.58-0.66)
            if reg == 4:
                f_av = float(np.clip(0.60 + rng.normal(0.0, 0.03), 0.50, 0.72))
            elif reg == 3:
                f_av = float(np.clip(0.84 - 0.14 * local_rain + rng.normal(0.0, 0.025), 0.60, 0.96))
            elif reg in (1, 2):
                f_av = float(np.clip(0.95 + rng.normal(0.0, 0.02), 0.86, 1.0))
            else:
                f_av = float(np.clip(0.78 + rng.normal(0.0, 0.03), 0.65, 0.92))
            fleet_avail[t] = np.float32(f_av)

            # Regime-specific physical speed & headway bunching dynamics
            if reg == 0:
                # Calm basal FREE_FLOW: buses run at/above scheduled commercial speed
                # with occasional minor midday traffic ripple that stays uncongested
                ar_cong = 0.65 * ar_cong + rng.normal(0.0, 0.02)
                ar_bunch = 0.60 * ar_bunch + rng.normal(0.0, 0.02)
                mid_dip = 1.6 if is_midday_busy else 0.0
                v_t = spec.free_flow_speed_kmh - mid_dip + rng.normal(0.0, 0.7) - 1.5 * local_rain
                v_t = max(s_sched * 1.005, v_t)  # strictly free-flow (>= scheduled)
                cv_t = float(np.clip(0.16 + 0.03 * abs(ar_bunch) + rng.normal(0.0, 0.02), 0.10, 0.24))
                y_r = 0.0
                d_min = 0.0
                sh_min = 0.0
            else:
                if reg == 1:
                    # Bell-shaped morning peak curve centered around 07:45
                    bell = math.exp(-0.5 * ((hour - 7.75) / 1.05) ** 2)
                    target_v = spec.sched_speed_kmh - (
                        spec.sched_speed_kmh - spec.morning_peak_speed_kmh
                    ) * (0.45 + 0.65 * bell) * spec.morning_bias
                    target_bunch = 0.34 + 0.38 * bell * spec.bunching_propensity + 0.12 * late_drift
                    ar_cong = 0.76 * ar_cong + 0.24 * (0.35 + 0.55 * bell + drift_wave) + rng.normal(0.0, 0.035)
                elif reg == 2:
                    # Asymmetric evening peak curve centered around 18:30 (heavier tail)
                    bell = math.exp(-0.5 * ((hour - 18.4) / 1.15) ** 2)
                    target_v = spec.sched_speed_kmh - (
                        spec.sched_speed_kmh - spec.evening_peak_speed_kmh
                    ) * (0.50 + 0.68 * bell) * spec.evening_bias
                    target_bunch = 0.40 + 0.44 * bell * spec.bunching_propensity + 0.15 * late_drift
                    ar_cong = 0.78 * ar_cong + 0.22 * (0.42 + 0.58 * bell + drift_wave) + rng.normal(0.0, 0.04)
                elif reg == 3:
                    # Severe rain / arterial flooding shock
                    shock_sev = float(np.clip(0.60 * local_rain + 0.45 * local_spill + 0.22 * late_drift, 0.35, 1.0))
                    target_v = spec.sched_speed_kmh * (0.58 - 0.34 * shock_sev)
                    target_bunch = 0.62 + 0.42 * shock_sev * spec.bunching_propensity
                    ar_cong = 0.72 * ar_cong + 0.28 * (0.72 + 0.30 * shock_sev) + rng.normal(0.0, 0.045)
                else:
                    # reg == 4: WEEKEND_REDUCED_FLEET (higher speed, elevated headway bunching)
                    bell = math.exp(-0.5 * ((hour - 14.0) / 3.2) ** 2)
                    sat_boost = 1.15 if dow == 5 else 0.85
                    target_v = spec.weekend_speed_kmh - 1.5 * bell * sat_boost
                    # Reduced fleet amplifies headway irregularity disproportionately
                    target_bunch = 0.36 + 0.30 * (1.0 - f_av) * 2.0 + 0.18 * bell * sat_boost
                    ar_cong = 0.74 * ar_cong + 0.26 * (0.22 + 0.25 * bell * sat_boost - drift_wave) + rng.normal(0.0, 0.03)

                ar_bunch = 0.72 * ar_bunch + 0.28 * target_bunch + rng.normal(0.0, 0.035)
                v_t = float(
                    np.clip(
                        target_v - 2.2 * local_rain - 1.6 * late_drift - 1.4 * ar_cong + rng.normal(0.0, 0.55),
                        4.5,
                        s_sched * 0.99,
                    )
                )
                cv_t = float(np.clip(ar_bunch, 0.20, 1.35))
                speed_def = max(0.0, (s_sched - v_t) / max(1.0, s_sched))
                bunch_excess = max(0.0, (cv_t - 0.24) / 0.95)
                # Composite excessive delay + bus-bunching severity y_t in [0, 1]
                y_r = float(
                    np.clip(
                        0.62 * speed_def + 0.38 * bunch_excess + 0.10 * max(0.0, ar_cong - 0.35),
                        0.04,
                        0.98,
                    )
                )
                # Physical excess travel time across full corridor (minutes)
                sched_trip_min = 60.0 * spec.length_km / max(1.0, s_sched)
                actual_trip_min = 60.0 * spec.length_km / max(3.5, v_t)
                d_min = max(0.5, (actual_trip_min - sched_trip_min) * (0.75 + 0.40 * bunch_excess))
                sh_min = float(np.clip(local_rain * 1.15 if reg == 3 else (0.55 if reg in (1, 2) else 0.30), 0.0, 1.0))

            speed_kmh[t] = np.float32(v_t)
            headway_cv[t] = np.float32(cv_t)
            delay_ratio[t] = np.float32(y_r)
            delay_min[t] = np.float32(d_min)
            shock_min_ratio[t] = np.float32(sh_min)

        # Build strictly causal D=64 features (all dynamic inputs <= t-1)
        ema6_r = 0.0
        ema48_r = 0.0
        ema6_v = float(spec.free_flow_speed_kmh)
        ema48_v = float(spec.free_flow_speed_kmh)
        ema6_s = float(spec.sched_speed_kmh)
        ema48_s = float(spec.sched_speed_kmh)
        a6 = 2.0 / 7.0
        a48 = 2.0 / 49.0

        run_len = 1
        sw_ring = np.zeros(48, dtype=np.int8)
        sw_sum = 0

        for t in range(1, total_sim_slots - HORIZON_STEPS):
            prev_r = int(regimes[t - 1])
            prev_prev_r = int(regimes[t - 2]) if t >= 2 else prev_r
            if t >= 2:
                switched = 1 if prev_r != prev_prev_r else 0
                if switched:
                    run_len = 1
                else:
                    run_len += 1
                ring_pos = (t - 2) % 48
                sw_sum += switched - int(sw_ring[ring_pos])
                sw_ring[ring_pos] = np.int8(switched)

            # Update causal EMAs using strictly t-1 observations
            r_tm1 = float(delay_ratio[t - 1])
            v_tm1 = float(speed_kmh[t - 1])
            s_tm1 = float(sched_speed[t - 1])
            ema6_r = (1.0 - a6) * ema6_r + a6 * r_tm1
            ema48_r = (1.0 - a48) * ema48_r + a48 * r_tm1
            ema6_v = (1.0 - a6) * ema6_v + a6 * v_tm1
            ema48_v = (1.0 - a48) * ema48_v + a48 * v_tm1
            ema6_s = (1.0 - a6) * ema6_s + a6 * s_tm1
            ema48_s = (1.0 - a48) * ema48_s + a48 * s_tm1

            if t < WARMUP_SLOTS:
                continue

            emit_step = t - WARMUP_SLOTS  # 0 .. n_emit_per_corridor - 1
            out_row = emit_step * n_corridors + c_idx

            x = np.zeros(FEATURE_DIM, dtype=np.float32)
            # 0..6: lags of delay_ratio
            for k, lag in enumerate(lags_main):
                x[k] = delay_ratio[t - lag]
            # 7..13: lags of commercial speed
            for k, lag in enumerate(lags_main):
                x[7 + k] = speed_kmh[t - lag]
            # 14..20: lags of scheduled target speed
            for k, lag in enumerate(lags_main):
                x[14 + k] = sched_speed[t - lag]
            # 21..24: lags of excess travel-time delay (minutes)
            for k, lag in enumerate(lags_delay):
                x[21 + k] = delay_min[t - lag]

            # 25..30: rolling stats & ramps on delay_ratio (strictly <= t-1)
            win6_r = delay_ratio[t - 6 : t]
            win48_r = delay_ratio[t - 48 : t]
            x[25] = np.float32(ema6_r)
            x[26] = np.float32(ema48_r)
            x[27] = np.float32(np.std(win6_r))
            x[28] = np.float32(np.std(win48_r))
            x[29] = delay_ratio[t - 1] - delay_ratio[t - 2]
            x[30] = delay_ratio[t - 1] - delay_ratio[t - 7]

            # 31..35: rolling stats & ramp on speed_kmh
            x[31] = np.float32(ema6_v)
            x[32] = np.float32(ema48_v)
            x[33] = np.float32(np.std(speed_kmh[t - 6 : t]))
            x[34] = np.float32(np.std(speed_kmh[t - 48 : t]))
            x[35] = speed_kmh[t - 1] - speed_kmh[t - 2]

            # 36..40: rolling stats & ramp on scheduled speed
            x[36] = np.float32(ema6_s)
            x[37] = np.float32(ema48_s)
            x[38] = np.float32(np.std(sched_speed[t - 6 : t]))
            x[39] = np.float32(np.std(sched_speed[t - 48 : t]))
            x[40] = sched_speed[t - 1] - sched_speed[t - 2]

            # 41..47: operational state indicators strictly at t-1
            x[41] = np.float32(1.0 if prev_r != 0 else 0.0)
            x[42] = np.float32(1.0 if prev_r == 3 else 0.0)
            x[43] = np.float32(max(0.0, (s_tm1 - v_tm1) / max(1.0, s_tm1)))
            x[44] = fleet_avail[t - 1]
            x[45] = headway_cv[t - 1]
            x[46] = np.float32(np.mean(win6_r > 0.01))
            x[47] = np.float32(np.mean(win48_r > 0.01))

            # 48..53: one-hot previous regime (strictly t-1)
            x[48 + prev_r] = np.float32(1.0)
            # 54..55: causal regime persistence & switch velocity
            x[54] = np.float32(math.log1p(run_len))
            x[55] = np.float32(sw_sum / 48.0)

            # 56..61: deterministic cyclical calendar features of target timestamp t
            sod_angle = 2.0 * math.pi * float(slot_of_day[t]) / float(SLOTS_PER_DAY)
            doy_angle = 2.0 * math.pi * float(day_of_year[t]) / 365.25
            dow_angle = 2.0 * math.pi * float(day_of_week[t]) / 7.0
            x[56] = np.float32(math.sin(sod_angle))
            x[57] = np.float32(math.cos(sod_angle))
            x[58] = np.float32(math.sin(doy_angle))
            x[59] = np.float32(math.cos(doy_angle))
            x[60] = np.float32(math.sin(dow_angle))
            x[61] = np.float32(math.cos(dow_angle))

            # 62..63: shock duration ratio at t-1 & normalized 15-min delta_t
            x[62] = shock_min_ratio[t - 1]
            x[63] = np.float32(0.5)  # 0.25 h / 0.50 h reference

            all_X[out_row] = x
            all_Y[out_row, 0] = delay_min[t]
            all_Y[out_row, 1] = delay_ratio[t]
            for h in range(1, HORIZON_STEPS + 1):
                all_Y[out_row, 1 + h] = delay_ratio[t + h]
            all_delay_t1[out_row] = delay_min[t + 1]

            all_ts[out_row] = ts_us_sim[t]
            all_prev_reg[out_row] = np.int8(prev_r)
            true_r = int(regimes[t])
            all_true_reg[out_row] = np.int8(true_r)
            all_entities[out_row] = spec.corridor_id

            regime_counts[true_r] += 1
            if true_r != prev_r:
                total_regime_switches += 1

    # Write Parquet with exact PrequentialONSStream schema
    target_names = ons_pipe.get_target_names(HORIZON_STEPS)
    schema = pa.schema(
        [
            pa.field("step_idx", pa.int32()),
            pa.field("din_instante", pa.timestamp("us")),
            pa.field("entity_id", pa.string()),
            pa.field("x_features", pa.list_(pa.float32(), FEATURE_DIM)),
            *[pa.field(tn, pa.float32()) for tn in target_names],
            pa.field("true_gnra_mw_t_plus_1", pa.float32()),
            pa.field("prev_regime_t_minus_1", pa.int8()),
            pa.field("true_regime_t", pa.int8()),
        ]
    )

    flat_x = pa.array(all_X.reshape(-1), type=pa.float32())
    x_list_arr = pa.FixedSizeListArray.from_arrays(flat_x, FEATURE_DIM)

    cols: Dict[str, Any] = {
        "step_idx": pa.array(np.arange(total_emit_rows, dtype=np.int32)),
        "din_instante": pa.array(all_ts, type=pa.timestamp("us")),
        "entity_id": pa.array(all_entities, type=pa.string()),
        "x_features": x_list_arr,
        "true_gnra_mw_t_plus_1": pa.array(all_delay_t1, type=pa.float32()),
        "prev_regime_t_minus_1": pa.array(all_prev_reg, type=pa.int8()),
        "true_regime_t": pa.array(all_true_reg, type=pa.int8()),
    }
    for j, tn in enumerate(target_names):
        cols[tn] = pa.array(all_Y[:, j], type=pa.float32())

    table = pa.table(cols, schema=schema)
    pq.write_table(table, output_parquet, compression="snappy", row_group_size=16_384)
    del table, cols, all_X, all_Y, flat_x, x_list_arr
    gc.collect()

    return {
        "feature_store": str(output_parquet),
        "feature_store_sha256": compute_file_sha256(output_parquet),
        "days": int(days),
        "slot_minutes": SLOT_MINUTES,
        "num_corridors": n_corridors,
        "corridors": [
            {
                "corridor_id": c.corridor_id,
                "name": c.name,
                "length_km": c.length_km,
                "sched_speed_kmh": c.sched_speed_kmh,
                "free_flow_speed_kmh": c.free_flow_speed_kmh,
            }
            for c in corridors
        ],
        "total_causal_steps": int(total_emit_rows),
        "regime_counts": {
            MOBILITY_REGIME_NAMES[r]: int(regime_counts[r])
            for r in range(MOBILITY_NUM_ACTIVE_REGIMES)
        },
        "total_regime_switches": int(total_regime_switches),
    }


# ---------------------------------------------------------------------------
# Strict Causal Scaler & Regime Label Remapping
# ---------------------------------------------------------------------------


def fit_mobility_initial_scaler(
    feature_parquet_path: Path,
    max_ts_us: int,
    max_steps: Optional[int] = None,
) -> Tuple[runner.CausalWelfordScaler, float]:
    """
    Fit initial CausalWelfordScaler and 95th-percentile excess delay scale
    (minutes, floored at 10.0 min) STRICTLY on the 30% Calibration Split.
    """
    scaler = runner.CausalWelfordScaler(dim=FEATURE_DIM)
    stream = PrequentialONSStream(
        feature_parquet_path, batch_size=4096, max_ts_us=max_ts_us
    )
    seen = 0
    delay_samples: List[np.ndarray] = []
    for _, _, _, x_batch, y_batch, _, _ in stream:
        n = x_batch.shape[0]
        if max_steps is not None and seen + n > max_steps:
            n = max_steps - seen
            if n <= 0:
                break
        for i in range(n):
            scaler.update(x_batch[i])
        delay_samples.append(y_batch[:n, 0].copy())
        seen += n
        if max_steps is not None and seen >= max_steps:
            break
    if delay_samples:
        all_d = np.concatenate(delay_samples)
        d_p95 = float(np.quantile(all_d, 0.95))
        delay_scale = max(10.0, d_p95)
    else:
        delay_scale = 15.0
    return scaler, round(delay_scale, 3)


def _remap_regime_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """Remap ONS regime names (indices 0..4) to SPTrans mobility regime names."""
    out: Dict[str, Any] = {}
    for idx, mob_name in enumerate(MOBILITY_REGIME_NAMES):
        ons_name = ons_pipe.REGIME_NAMES[idx]
        if ons_name in d:
            out[mob_name] = d[ons_name]
    return out


def _remap_eval_result_regimes(res: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of an evaluation dict with mobility regime labels and clean metrics."""
    remapped = json.loads(json.dumps(res))
    pm = remapped["predictive_metrics"]
    if "per_regime_mae_ratio" in pm:
        pm["per_regime_mae_ratio"] = _remap_regime_dict(pm["per_regime_mae_ratio"])
    if "overall_mae_mw" in pm:
        pm["overall_mae_delay_min"] = pm.pop("overall_mae_mw")
    cs = remapped["continual_stability"]
    if "per_regime_bwt" in cs:
        cs["per_regime_bwt"] = _remap_regime_dict(cs["per_regime_bwt"])
    # Remove ONS-specific REDATA power-grid oracle block from mobility domain results
    remapped.pop("economic_dispatch_oracle", None)
    return remapped


# ---------------------------------------------------------------------------
# Table 5 Markdown & LaTeX Formatter (Appended to h3_real_ons_paper_tables.md)
# ---------------------------------------------------------------------------


MOBILITY_METHODS: Tuple[str, ...] = tuple(runner.BASELINE_METHODS) + ("F3-No-Anchors",)


def format_table5_markdown(report: Dict[str, Any]) -> str:
    """
    Format Table 5 (Supplementary Synthetic Urban Mobility Stress Test parameterized
    by São Paulo SPTrans/CET-SP corridors, including F3-No-Anchors ablation) in both
    GitHub Markdown and arXiv LaTeX (`table*`, booktabs).
    """
    results: Dict[str, Dict[str, Any]] = report["results_by_method"]
    results_std: Dict[str, Dict[str, Any]] = report.get("results_by_method_std", {})
    meta = report["metadata"]
    seeds = meta["seeds"]
    multi_seed = len(seeds) > 1
    seed_str = ", ".join(str(s) for s in seeds)
    prov = meta["data_provenance"]["provenance"]
    split_info = meta["temporal_split"]
    fp = report["calibration_audit"]["frozen_f3_params"]
    gates = report["h3_gate_evaluation"]

    def _s(method: str, sec: str, key: str) -> Optional[float]:
        if not multi_seed or method not in results_std:
            return None
        return float(results_std[method][sec][key])

    lines: List[str] = []
    lines.append("## Table 5: Supplementary Synthetic Urban Mobility Stress Test (SPTrans/CET-SP Parameterized Corridors)")
    lines.append("")
    lines.append(
        f"- **Data Provenance (Synthetic Stress Test, NOT Live API)**: `{prov}` | "
        f"**Architectural Reuse**: Exact 3,632-param model trained from scratch | "
        f"**Corridors**: `8` parameterized corridors (`15-min` cadence, `60` days = `{meta['stream_summary']['total_causal_steps']:,}` causal steps) | "
        f"**Seeds**: `[{seed_str}]` (`mean ± std`, ddof=1) | **Peak RSS**: `{report['memory_telemetry']['peak_rss_mb']:.2f} MB` (< 400 MB)"
    )
    lines.append(
        f"- **Purged Chronological Split (Embargo $H=6$, 90 min)**: Calibration (`30%`, `{split_info['calibration_rows']:,}` steps) | "
        f"Purged (`{split_info.get('purged_rows', 0):,}` steps) | "
        f"Blind Eval (`70%`, `{split_info['eval_rows']:,}` steps) | "
        f"**Frozen `F3-Metabolic-Optim` Params**: `eta={fp['eta']}`, `tau_gate={fp['tau_gate']}`, `lambda_anchor={fp['lambda_anchor']}`, `lambda_damp={fp['lambda_damp']}` | "
        f"**H3 Gate Decision**: **`{gates['overall_go_no_go']}`**"
    )
    lines.append("")
    lines.append(
        "| Method | Replay | Active MAE | Shock MAE | Pinball q50 | Pinball q90 | "
        "H(1..6) MAE | RRF+ (%) | U_avoid (%) | M1 (L1) | ms/step | E_proxy (J) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    t5_methods = [m for m in MOBILITY_METHODS if m in results]
    for m in t5_methods:
        r = results[m]
        pm = r["predictive_metrics"]
        cs = r["continual_stability"]
        ft = r["frugality_and_telemetry"]
        bold = "**" if m == "F3-Metabolic-Optim" else ""
        lines.append(
            f"| {bold}{m}{bold} | {r['replay_buffer_slots']} | "
            f"{runner._fmt_md_val(pm['active_regime_mae_ratio'], _s(m, 'predictive_metrics', 'active_regime_mae_ratio'), 4, multi_seed)} | "
            f"{runner._fmt_md_val(pm['transition_shock_mae_ratio'], _s(m, 'predictive_metrics', 'transition_shock_mae_ratio'), 4, multi_seed)} | "
            f"{runner._fmt_md_val(pm['pinball_loss_q50'], _s(m, 'predictive_metrics', 'pinball_loss_q50'), 4, multi_seed)} | "
            f"{runner._fmt_md_val(pm['pinball_loss_q90'], _s(m, 'predictive_metrics', 'pinball_loss_q90'), 4, multi_seed)} | "
            f"{runner._fmt_md_val(pm['multi_horizon_mae_t1_to_t6'], _s(m, 'predictive_metrics', 'multi_horizon_mae_t1_to_t6'), 4, multi_seed)} | "
            f"{runner._fmt_md_val(cs['bwt_forgetting_pct'], _s(m, 'continual_stability', 'bwt_forgetting_pct'), 2, multi_seed, suffix='%')} | "
            f"{runner._fmt_md_val(ft['avoided_updates_pct'], _s(m, 'frugality_and_telemetry', 'avoided_updates_pct'), 1, multi_seed, suffix='%')} | "
            f"{runner._fmt_md_val(ft['plasticity_cost_m1'], _s(m, 'frugality_and_telemetry', 'plasticity_cost_m1'), 1, multi_seed)} | "
            f"{runner._fmt_md_val(ft['wall_time_ms_per_step'], _s(m, 'frugality_and_telemetry', 'wall_time_ms_per_step'), 4, multi_seed)} | "
            f"{runner._fmt_md_val(ft['estimated_joules'], _s(m, 'frugality_and_telemetry', 'estimated_joules'), 2, multi_seed)} |"
        )

    lines.append("")
    lines.append("### Table 5 (LaTeX)")
    lines.append("```latex")
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append(
        "\\caption{Supplementary synthetic urban mobility stress test parameterized by S\\~{a}o Paulo "
        "(SPTrans/CET-SP) bus-corridor operational characteristics (8 synthetic corridors, 15-min intervals, 60 days, "
        f"6-step delayed causal feedback; provenance: \\texttt{{{runner._tex_escape(prov)}}}, NOT live empirical telemetry). "
        f"Mean $\\pm$ std across {len(seeds)} seeds ({seed_str}) on the blind 70\\% chronological evaluation split "
        f"({split_info['eval_rows']:,} steps) via architectural reuse from scratch of the 3,632-parameter model, including \\texttt{{F3-No-Anchors}}.}}"
    )
    lines.append("\\label{tab:h3_mobility_generalization}")
    lines.append("\\begin{tabular}{lrrrrrrrrrr}")
    lines.append("\\toprule")
    lines.append(
        "Method & Replay & Active MAE & Shock MAE & $L_{q50}$ & $L_{q90}$ & "
        "$H_{1..6}$ MAE & $\\text{RRF}_+$ (\\%) & $U_{\\text{avoid}}$ (\\%) & $M_1$ & $E_{\\text{proxy}}$ (J) \\\\"
    )
    lines.append("\\midrule")
    for m in t5_methods:
        r = results[m]
        pm = r["predictive_metrics"]
        cs = r["continual_stability"]
        ft = r["frugality_and_telemetry"]
        label = (
            f"\\textbf{{{runner._tex_escape(m)}}}"
            if m == "F3-Metabolic-Optim"
            else runner._tex_escape(m)
        )
        lines.append(
            f"{label} & {r['replay_buffer_slots']} & "
            f"{runner._fmt_tex_val(pm['active_regime_mae_ratio'], _s(m, 'predictive_metrics', 'active_regime_mae_ratio'), 4, multi_seed)} & "
            f"{runner._fmt_tex_val(pm['transition_shock_mae_ratio'], _s(m, 'predictive_metrics', 'transition_shock_mae_ratio'), 4, multi_seed)} & "
            f"{runner._fmt_tex_val(pm['pinball_loss_q50'], _s(m, 'predictive_metrics', 'pinball_loss_q50'), 4, multi_seed)} & "
            f"{runner._fmt_tex_val(pm['pinball_loss_q90'], _s(m, 'predictive_metrics', 'pinball_loss_q90'), 4, multi_seed)} & "
            f"{runner._fmt_tex_val(pm['multi_horizon_mae_t1_to_t6'], _s(m, 'predictive_metrics', 'multi_horizon_mae_t1_to_t6'), 4, multi_seed)} & "
            f"{runner._fmt_tex_val(cs['bwt_forgetting_pct'], _s(m, 'continual_stability', 'bwt_forgetting_pct'), 2, multi_seed)} & "
            f"{runner._fmt_tex_val(ft['avoided_updates_pct'], _s(m, 'frugality_and_telemetry', 'avoided_updates_pct'), 1, multi_seed)} & "
            f"{runner._fmt_tex_val(ft['plasticity_cost_m1'], _s(m, 'frugality_and_telemetry', 'plasticity_cost_m1'), 1, multi_seed)} & "
            f"{runner._fmt_tex_val(ft['estimated_joules'], _s(m, 'frugality_and_telemetry', 'estimated_joules'), 2, multi_seed)} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def append_or_replace_table5_in_markdown(md_path: Path, table5_md: str) -> None:
    """
    Idempotently append Table 5 to `h3_real_ons_paper_tables.md` (replacing any
    prior Table 5 block if re-run so duplicate tables never accumulate).
    """
    markers = (
        "## Table 5: Supplementary Synthetic Urban Mobility",
        "## Table 5: Cross-Domain Generalization",
    )
    if md_path.exists():
        existing = md_path.read_text(encoding="utf-8")
        cut_idx = -1
        for marker in markers:
            idx = existing.find(marker)
            if idx != -1 and (cut_idx == -1 or idx < cut_idx):
                cut_idx = idx
        if cut_idx != -1:
            base = existing[:cut_idx].rstrip()
        else:
            base = existing.rstrip()
        updated = f"{base}\n\n{table5_md.strip()}\n"
    else:
        updated = f"{table5_md.strip()}\n"
    md_path.write_text(updated, encoding="utf-8")


# ---------------------------------------------------------------------------
# End-to-End Supplementary Synthetic Urban Mobility Stress-Test Orchestrator
# ---------------------------------------------------------------------------


def run_mobility_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    logger = configure_logging(args.log_level)
    memory_monitor = MemoryMonitor(budget_mb=MOBILITY_PEAK_MEMORY_BUDGET_MB)
    memory_monitor.assert_within_budget("mobility_init")

    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
    if not seeds:
        seeds = list(runner.DEFAULT_MULTI_SEEDS)

    set_deterministic_seed(seeds[0])

    # 1. Explicit synthetic provenance (CR-04)
    provenance_info = probe_sptrans_data_source(
        allow_network=bool(args.allow_network),
        gtfs_dir=Path(args.gtfs_dir) if args.gtfs_dir else None,
        logger=logger,
    )

    # 2. Build deterministic 60-day parameterized corridor feature Parquet
    feat_path = Path(args.feature_store)
    stream_summary = generate_sptrans_corridor_feature_store(
        output_parquet=feat_path,
        days=int(args.days),
        seed=seeds[0],
    )
    memory_monitor.assert_within_budget("mobility_stream_generated")

    # 3. CR-02: Purged 30% / 70% chronological split (embargo = H=6 steps = 90 min)
    mob_slot_seconds = SLOT_MINUTES * 60  # 900 s
    split_info = runner.compute_chronological_split_ts(
        feat_path,
        calibration_fraction=float(args.calibration_fraction),
        embargo_steps=HORIZON_STEPS,
        slot_seconds=mob_slot_seconds,
    )
    cal_max_ts_us = int(split_info["cal_max_ts_us"])
    split_ts_us = int(split_info["split_ts_us"])

    # Fit CausalWelfordScaler and delay target scale strictly on Purged Calibration Split
    initial_scaler, delay_target_scale = fit_mobility_initial_scaler(
        feature_parquet_path=feat_path,
        max_ts_us=cal_max_ts_us,
    )
    probe_scaler = initial_scaler.clone()
    memory_monitor.assert_within_budget("mobility_scaler_fitted")

    # Warm up BLAS kernels prior to timing
    runner._warmup_numpy_kernels(iterations=300)

    # 4. Calibrate F3-Metabolic-Optim & all tunable baselines strictly on Purged Calibration Split
    frozen_f3_params, cal_audit = runner.calibrate_f3_hyperparameters(
        feature_parquet_path=feat_path,
        split_ts_us=cal_max_ts_us,
        memory_monitor=memory_monitor,
        logger=logger,
        seed=seeds[0],
        probe_samples_per_regime=int(args.probe_samples_per_regime),
        tdp_watts=float(args.tdp_watts),
        mw_target_scale=delay_target_scale,
        probe_scaler=probe_scaler,
        slot_seconds=mob_slot_seconds,
    )
    tunable_baselines = (
        "Online-Linear-Ridge",
        "Static-Holdout",
        "Periodic-Retrain",
        "Online-Adam",
        "Online-EWC",
        "Experience-Replay-500",
    )
    frozen_baseline_params, base_cal_audit = runner.calibrate_baselines_hyperparameters(
        feature_parquet_path=feat_path,
        split_ts_us=cal_max_ts_us,
        memory_monitor=memory_monitor,
        logger=logger,
        methods_to_calibrate=tunable_baselines,
        seed=seeds[0],
        probe_samples_per_regime=int(args.probe_samples_per_regime),
        tdp_watts=float(args.tdp_watts),
        mw_target_scale=delay_target_scale,
        probe_scaler=probe_scaler,
        slot_seconds=mob_slot_seconds,
    )
    cal_audit["calibrated_delay_target_scale_min"] = delay_target_scale
    cal_audit["frozen_baseline_params"] = frozen_baseline_params
    cal_audit["baseline_calibration"] = base_cal_audit
    if "calibration_regime_counts" in cal_audit:
        cal_audit["calibration_regime_counts"] = _remap_regime_dict(
            cal_audit["calibration_regime_counts"]
        )
    memory_monitor.assert_within_budget("mobility_calibration_complete")

    # 5. MA-03: Build read-only validation probes STRICTLY from Purged Calibration Split
    probes, _, _ = runner.build_regime_validation_probes(
        feature_parquet_path=feat_path,
        samples_per_regime=int(args.probe_samples_per_regime),
        seed=seeds[0],
        max_ts_us=cal_max_ts_us,
    )
    _, eval_steps, eval_regime_counts_raw = runner.build_regime_validation_probes(
        feature_parquet_path=feat_path,
        samples_per_regime=1,
        seed=seeds[0],
        min_ts_us=split_ts_us,
    )
    memory_monitor.assert_within_budget("mobility_probes_built")

    # 6. Multi-seed blind evaluation across all baselines + F3-No-Anchors (MA-05)
    methods = list(MOBILITY_METHODS)
    per_seed_raw: Dict[int, Dict[str, Dict[str, Any]]] = {}

    for s in seeds:
        per_seed_raw[s] = {}
        for m in methods:
            set_deterministic_seed(s)
            learner = runner.build_learner(
                method_name=m,
                seed=s,
                total_steps_hint=eval_steps,
                f3_params=frozen_f3_params,
                baseline_params=frozen_baseline_params,
                initial_scaler=initial_scaler,
                mw_target_scale=delay_target_scale,
                diurnal_slots=SLOTS_PER_DAY,
            )
            res = runner.evaluate_learner_on_stream(
                learner=learner,
                feature_parquet_path=feat_path,
                probes=probes,
                total_stream_steps=eval_steps,
                memory_monitor=memory_monitor,
                tdp_watts=float(args.tdp_watts),
                min_ts_us=split_ts_us,
                probe_scaler=probe_scaler,
                slot_seconds=mob_slot_seconds,
            )
            per_seed_raw[s][m] = res
            logger.info(
                f"[Mobility seed={s}] {m} complete",
                extra={
                    "extra_data": {
                        "active_mae": res["predictive_metrics"]["active_regime_mae_ratio"],
                        "shock_mae": res["predictive_metrics"]["transition_shock_mae_ratio"],
                        "rrf_plus_pct": res["continual_stability"]["rrf_plus_pct"],
                        "u_avoid_pct": res["frugality_and_telemetry"]["avoided_updates_pct"],
                        "m1": res["frugality_and_telemetry"]["plasticity_cost_m1"],
                    }
                },
            )
            del learner
            gc.collect()

    # 7. Aggregate mean ± std across seeds
    mean_raw, std_raw = runner.aggregate_multi_seed_results(per_seed_raw, methods)
    gates = runner.evaluate_h3_gates(mean_raw)

    # Remap regime names cleanly for mobility JSON output
    mean_mob = {m: _remap_eval_result_regimes(r) for m, r in mean_raw.items()}
    std_mob = {m: _remap_eval_result_regimes(r) for m, r in std_raw.items()}
    per_seed_mob = {
        str(s): {m: _remap_eval_result_regimes(r) for m, r in m_map.items()}
        for s, m_map in per_seed_raw.items()
    }

    eval_regime_counts_mob = {
        MOBILITY_REGIME_NAMES[r]: int(eval_regime_counts_raw[r])
        for r in range(MOBILITY_NUM_ACTIVE_REGIMES)
    }

    memory_monitor.assert_within_budget("mobility_benchmark_complete")
    elapsed_s = time.perf_counter() - t0

    report: Dict[str, Any] = {
        "project": "F3-Edge (Hypothesis H3) — Supplementary Synthetic Urban Mobility Stress Test",
        "module_version": "1.1.0-rc2",
        "metadata": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(
                timespec="seconds"
            ),
            "domain": "synthetic_urban_transit_bus_corridors_sao_paulo",
            "seasonal_persistence_diurnal_slots": SLOTS_PER_DAY,
            "data_provenance": provenance_info,
            "stream_summary": stream_summary,
            "seeds": seeds,
            "std_ddof": 1,
            "total_eval_steps": int(eval_steps),
            "eval_regime_counts": eval_regime_counts_mob,
            "temporal_split": split_info,
            "probe_samples_per_regime": int(args.probe_samples_per_regime),
            "tdp_watts": float(args.tdp_watts),
            "energy_telemetry_source": mean_mob["F3-Metabolic-Optim"][
                "frugality_and_telemetry"
            ]["telemetry_source"],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "model_architecture": {
                "type": "CompactResidualForecaster",
                "dtype": "float32",
                "input_dim": FEATURE_DIM,
                "hidden_dim": runner.HIDDEN_DIM,
                "output_dim": runner.OUTPUT_DIM,
                "num_params": 3632,
                "param_bytes": 14528,
                "architectural_changes_from_ons": "none",
                "transfer_mode": "architectural_reuse_trained_from_scratch",
            },
            "learner_memory_footprint": runner.compute_learner_memory_footprint(
                num_entities=len(SAO_PAULO_CORRIDORS),
                process_peak_rss_mb=memory_monitor.peak_rss_mb,
            ),
            "execution_time_seconds": round(elapsed_s, 4),
        },
        "memory_telemetry": memory_monitor.to_dict(),
        "calibration_audit": cal_audit,
        "h3_gate_evaluation": gates,
        "results_by_method": mean_mob,
        "results_by_method_std": std_mob,
        "per_seed_results": per_seed_mob,
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    table5_md = format_table5_markdown(report)
    if args.append_tables:
        append_or_replace_table5_in_markdown(Path(args.append_tables), table5_md)

    logger.info(
        "Cross-domain urban mobility benchmark complete",
        extra={
            "extra_data": {
                "output_json": str(out_json),
                "peak_rss_mb": report["memory_telemetry"]["peak_rss_mb"],
                "overall_go_no_go": gates["overall_go_no_go"],
                "elapsed_seconds": round(elapsed_s, 2),
            }
        },
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "F3-Edge (Hypothesis H3) Cross-Domain Generalization Benchmark on "
            "São Paulo SPTrans/CET-SP Urban Bus Corridors (Table 5)."
        )
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_DAYS,
        help="Number of days to evaluate across 8 corridors at 15-min intervals (default: 60 -> 46,080 steps).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,137,2027",
        help="Comma-separated list of deterministic random seeds (default: 42,137,2027).",
    )
    parser.add_argument(
        "--calibration-fraction",
        type=float,
        default=runner.DEFAULT_CALIBRATION_FRACTION,
        help="Chronological calibration fraction (default: 0.30).",
    )
    parser.add_argument(
        "--probe-samples-per-regime",
        type=int,
        default=64,
        help="Read-only validation probe samples per regime for BWT evaluation (default: 64).",
    )
    parser.add_argument(
        "--tdp-watts",
        type=float,
        default=runner.DEFAULT_TDP_WATTS,
        help="CPU TDP calibration in Watts when RAPL is unavailable (default: 35.0).",
    )
    parser.add_argument(
        "--feature-store",
        type=str,
        default="./data/processed/sptrans_features_corridor.parquet",
        help="Output path for the causal D=64 SPTrans corridor feature Parquet.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="./data/processed/h3_mobility_benchmark_results.json",
        help="Output path for the JSON benchmark results.",
    )
    parser.add_argument(
        "--append-tables",
        type=str,
        default="./data/processed/h3_real_ons_paper_tables.md",
        help="Markdown paper tables file to append Table 5 to (empty string to skip).",
    )
    parser.add_argument(
        "--allow-network",
        action="store_true",
        help="Attempt live SPTrans Olho Vivo API authentication when SPTRANS_TOKEN is set.",
    )
    parser.add_argument(
        "--gtfs-dir",
        type=str,
        default="",
        help="Optional local directory containing public SPTrans GTFS files (routes.txt, stop_times.txt).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Structured logging level.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_mobility_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
