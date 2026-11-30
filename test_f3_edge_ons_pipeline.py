#!/usr/bin/env python3
"""
Unit & Integration Test Suite for F3-Edge (Hypothesis H3) ONS Pipeline.

Verifies:
  1. ONS schema evolution v1.0 -> v1.5 reconciliation (CSV ';' with comma decimals,
     CSV ',', Parquet, UTF-8 BOM, missing id_ons/ceg deterministic fallback).
  2. Critical domain rules:
     - val_geracaolimitada NULL (unconstrained) vs 0.0 (complete shutdown)
     - val_geracaonaorealizadaapurada (GNRa) deterministic backfill & NaN handling
  3. Zero temporal leakage proof: perturbing step t and t+1..t+6 leaves x_t
     bit-for-bit identical, and true_regime_t never leaks into x_t.
  4. Storage & dtype guarantees: float32/int16/dictionary encoding, zero float64,
     strict (id_ons, din_instante) sort order per subsystem partition.
  5. PrequentialONSStream O(1) iteration (single-step, micro-batch, horizon=0 & 6).
  6. ONSDataDiscovery CKAN filtering & 64 KB streaming SHA-256 download (mocked).
  7. End-to-end determinism & < 800 MB RSS budget enforcement.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import f3_edge_ons_pipeline as pipe


def _make_logger() -> Any:
    return pipe.configure_logging("WARNING")


def test_deterministic_slug_matches_duckdb_v10_reconciliation(tmp_path: Path) -> None:
    """v1.0 CSV (';' + Brazilian comma decimals + BOM) missing id_ons/ceg reconciles cleanly."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "proc"
    raw_dir.mkdir()

    # Write a v1.0 CSV with UTF-8 BOM, ';' delimiter, comma decimals, NULL vs 0,0 limit
    csv_path = raw_dir / "Restricoes_coff_eolicas-2022-05.csv"
    lines = [
        "\ufeffid_subsistema;id_estado;nom_usina;din_instante;val_geracao;"
        "val_geracaolimitada;val_disponibilidade;val_geracaoreferencia;"
        "val_geracaoreferenciafinal;cod_razaorestricao;cod_origemrestricao",
        # Row 0: Unconstrained (NULL limit & NULL reason), ref > ger => GNRa MUST be 0.0!
        "NE;BA;Usina Alpha-1;2022-05-01 00:00:00;80,50;;100,00;95,00;95,00;;",
        # Row 1: Complete shutdown (0,0 limit!), REL + LOC => GNRa = 90 - 0 = 90.0!
        "NE;BA;Usina Alpha-1;2022-05-01 00:30:00;0,00;0,00;100,00;90,00;90,00;REL;LOC",
        # Row 2: Partial limit (40,0), REL + SIS, ger > ref => GNRa clamped to 0.0!
        "NE;BA;Usina Alpha-1;2022-05-01 01:00:00;55,00;40,00;100,00;50,00;50,00;REL;SIS",
        # Row 3: Limit present (30,0) with NULL reason => still restricted, GNRa = 70 - 25 = 45.0!
        "NE;BA;Usina Alpha-1;2022-05-01 01:30:00;25,00;30,00;100,00;70,00;70,00;;",
    ]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    mm = pipe.MemoryMonitor(budget_mb=800.0)
    rec = pipe.OutOfCoreReconciler(raw_dir, proc_dir, _make_logger(), mm)
    report = rec.reconcile(dataset="eolica", start_ym="2022-05", end_ym="2022-05", granularity="plant")

    assert report.schema_versions_detected[csv_path.name]["schema_version"] == "v1.0"
    assert report.total_reconciled_rows == 4

    part_file = report.unified_store_path / "id_subsistema=NE" / "part-00000.parquet"
    table = pq.read_table(part_file)

    # Verify zero float64 columns anywhere in unified Parquet
    for f in table.schema:
        assert not pa.types.is_float64(f.type), f"Unexpected float64 column: {f.name}"

    expected_id_ons = pipe.deterministic_plant_slug("BA", "Usina Alpha-1")
    expected_ceg = pipe.deterministic_ceg_slug("BA", "Usina Alpha-1")
    assert table.column("id_ons").to_pylist() == [expected_id_ons] * 4
    assert table.column("ceg").to_pylist() == [expected_ceg] * 4
    assert table.column("dsc_restricao").to_pylist() == [""] * 4
    assert table.column("num_minutos_restricao").to_pylist() == [0, 0, 0, 0]

    # CRITICAL RULE: val_geracaolimitada NULL vs 0.0 preserved exactly!
    lims = table.column("val_geracaolimitada").to_pylist()
    assert lims[0] is None
    assert lims[1] == pytest.approx(0.0, abs=1e-6)
    assert lims[2] == pytest.approx(40.0, abs=1e-4)
    assert lims[3] == pytest.approx(30.0, abs=1e-4)

    # CRITICAL RULE: GNRa deterministic backfill!
    gnra = table.column("val_geracaonaorealizadaapurada").to_pylist()
    assert gnra[0] == pytest.approx(0.0, abs=1e-6)   # Unconstrained despite ref > ger
    assert gnra[1] == pytest.approx(90.0, abs=1e-4)  # Shutdown 0.0
    assert gnra[2] == pytest.approx(0.0, abs=1e-6)   # Clamped max(0.0, 50 - 55)
    assert gnra[3] == pytest.approx(45.0, abs=1e-4)  # Limit non-null => restricted

    # Regime mapping
    regimes = table.column("regime_id").to_pylist()
    assert regimes == [0, 1, 2, 0]


def test_v15_preserves_valid_gnra_and_backfills_nan(tmp_path: Path) -> None:
    """v1.5 Parquet preserves non-NaN GNRa verbatim and backfills IEEE-754 NaN/NULL."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "proc"
    raw_dir.mkdir()

    pq_path = raw_dir / "Restricoes_coff_fotovoltaica-2026-09.parquet"
    t0 = dt.datetime(2026, 9, 1, 12, 0, 0)
    tbl = pa.table(
        {
            "id_subsistema": pa.array(["SE", "SE", "SE"], type=pa.string()),
            "id_estado": pa.array(["MG", "MG", "MG"], type=pa.string()),
            "id_ons": pa.array(["UFV_MG_01", "UFV_MG_01", "UFV_MG_01"], type=pa.string()),
            "ceg": pa.array(["UFV.MG.01", "UFV.MG.01", "UFV.MG.01"], type=pa.string()),
            "nom_usina": pa.array(["SOLAR_MG", "SOLAR_MG", "SOLAR_MG"], type=pa.string()),
            "din_instante": pa.array(
                [t0, t0 + dt.timedelta(minutes=30), t0 + dt.timedelta(minutes=60)],
                type=pa.timestamp("us"),
            ),
            "val_geracao": pa.array([20.0, 10.0, 50.0], type=pa.float32()),
            "val_geracaolimitada": pa.array([25.0, float("nan"), 0.0], type=pa.float32()),
            "val_disponibilidade": pa.array([100.0, 100.0, 100.0], type=pa.float32()),
            "val_geracaoreferencia": pa.array([80.0, 70.0, 90.0], type=pa.float32()),
            "val_geracaoreferenciafinal": pa.array([80.0, 70.0, 90.0], type=pa.float32()),
            "cod_razaorestricao": pa.array(["PAR", "ENE", "CNF"], type=pa.string()),
            "cod_origemrestricao": pa.array(["LOC", "SIS", "SIS"], type=pa.string()),
            "dsc_restricao": pa.array(["PAR_A", "ENE_B", "CNF_C"], type=pa.string()),
            "id_pontoconexao": pa.array(["PC1", "PC1", "PC1"], type=pa.string()),
            "nom_pontoconexao": pa.array(["SE1", "SE1", "SE1"], type=pa.string()),
            "nom_agenteoperador": pa.array(["OP1", "OP1", "OP1"], type=pa.string()),
            # Row 0: explicit v1.5 GNRa=55.5 (must NOT be overwritten by 80-20=60)
            # Row 1: IEEE-754 NaN GNRa with ENE reason => backfilled to 70-10=60.0
            # Row 2: NULL GNRa with 0.0 limit & CNF => backfilled to 90-50=40.0
            "val_geracaonaorealizadaapurada": pa.array([55.5, float("nan"), None], type=pa.float32()),
            "num_minutos_rel": pa.array([0, 0, 0], type=pa.int16()),
            "num_minutos_cnf": pa.array([0, 0, 30], type=pa.int16()),
            "num_minutos_ene": pa.array([0, 30, 0], type=pa.int16()),
            "num_minutos_restricao": pa.array([30, 30, 30], type=pa.int16()),
        }
    )
    pq.write_table(tbl, pq_path)

    mm = pipe.MemoryMonitor(budget_mb=800.0)
    rec = pipe.OutOfCoreReconciler(raw_dir, proc_dir, _make_logger(), mm)
    report = rec.reconcile(dataset="fotovoltaica", start_ym="2026-09", end_ym="2026-09", granularity="plant")

    assert report.schema_versions_detected[pq_path.name]["schema_version"] == "v1.5"
    out = pq.read_table(report.view_path)

    lims = out.column("val_geracaolimitada").to_pylist()
    assert lims[0] == pytest.approx(25.0)
    assert lims[1] is None  # NaN normalized to SQL NULL
    assert lims[2] == pytest.approx(0.0)

    gnra = out.column("val_geracaonaorealizadaapurada").to_pylist()
    assert gnra[0] == pytest.approx(55.5, abs=1e-4)  # Preserved verbatim
    assert gnra[1] == pytest.approx(60.0, abs=1e-4)  # Backfilled from NaN
    assert gnra[2] == pytest.approx(40.0, abs=1e-4)  # Backfilled from NULL

    assert out.column("regime_id").to_pylist() == [5, 4, 3]


def test_zero_temporal_leakage_strict_causality(tmp_path: Path) -> None:
    """
    Gold-standard zero-leakage test:
    Perturbing ALL measurements and regime labels at step t_target and steps
    t_target+1..t_target+6 MUST produce a bit-for-bit identical x_{t_target}!
    """
    n_steps = 80
    t_target = 52
    t0 = dt.datetime(2026, 8, 1, 0, 0, 0)
    rng = np.random.default_rng(123)

    def write_view(path: Path, perturb_from_t: bool) -> None:
        ger = rng.uniform(20.0, 120.0, size=n_steps).astype(np.float32) if not perturb_from_t else None
        # Use deterministic arrays so both runs are identical prior to t_target
        r_local = np.random.default_rng(777)
        ger_arr = r_local.uniform(20.0, 120.0, size=n_steps).astype(np.float32)
        disp_arr = r_local.uniform(130.0, 150.0, size=n_steps).astype(np.float32)
        ref_arr = np.minimum(disp_arr, ger_arr + r_local.uniform(0.0, 30.0, size=n_steps).astype(np.float32))
        gnra_arr = np.maximum(np.float32(0.0), ref_arr - ger_arr).astype(np.float32)
        lim_list: List[Any] = [float(g) if (i % 3 == 0) else None for i, g in enumerate(ger_arr)]
        min_arr = np.array([30 if (i % 3 == 0) else 0 for i in range(n_steps)], dtype=np.int16)
        reg_arr = np.array([(i % 6) for i in range(n_steps)], dtype=np.int8)

        if perturb_from_t:
            # Wildly corrupt step t_target and future steps t_target+1..end
            for k in range(t_target, n_steps):
                ger_arr[k] = np.float32(0.0)
                disp_arr[k] = np.float32(999.0)
                ref_arr[k] = np.float32(999.0)
                gnra_arr[k] = np.float32(999.0)
                lim_list[k] = 0.0
                min_arr[k] = np.int16(30)
                reg_arr[k] = np.int8((int(reg_arr[k]) + 3) % 6)

        ts_list = [t0 + dt.timedelta(minutes=30 * i) for i in range(n_steps)]
        tbl = pa.table(
            {
                "entity_id": pa.array(["PLANT_A"] * n_steps, type=pa.string()),
                "id_subsistema": pa.array(["NE"] * n_steps, type=pa.string()).dictionary_encode().cast(pa.dictionary(pa.int16(), pa.string())),
                "id_estado": pa.array(["BA"] * n_steps, type=pa.string()).dictionary_encode().cast(pa.dictionary(pa.int16(), pa.string())),
                "din_instante": pa.array(ts_list, type=pa.timestamp("us")),
                "val_geracao": pa.array(ger_arr, type=pa.float32()),
                "val_geracaolimitada": pa.array(lim_list, type=pa.float32()),
                "val_disponibilidade": pa.array(disp_arr, type=pa.float32()),
                "val_geracaoreferencia": pa.array(ref_arr, type=pa.float32()),
                "val_geracaoreferenciafinal": pa.array(ref_arr, type=pa.float32()),
                "val_geracaonaorealizadaapurada": pa.array(gnra_arr, type=pa.float32()),
                "cod_razaorestricao": pa.array([None] * n_steps, type=pa.string()).dictionary_encode().cast(pa.dictionary(pa.int16(), pa.string())),
                "cod_origemrestricao": pa.array([None] * n_steps, type=pa.string()).dictionary_encode().cast(pa.dictionary(pa.int16(), pa.string())),
                "num_minutos_rel": pa.array(min_arr, type=pa.int16()),
                "num_minutos_cnf": pa.array(np.zeros(n_steps, dtype=np.int16), type=pa.int16()),
                "num_minutos_ene": pa.array(np.zeros(n_steps, dtype=np.int16), type=pa.int16()),
                "num_minutos_restricao": pa.array(min_arr, type=pa.int16()),
                "regime_id": pa.array(reg_arr, type=pa.int8()),
            }
        )
        pq.write_table(tbl, path)

    view_orig = tmp_path / "view_orig.parquet"
    view_pert = tmp_path / "view_pert.parquet"
    feat_orig = tmp_path / "feat_orig.parquet"
    feat_pert = tmp_path / "feat_pert.parquet"
    write_view(view_orig, perturb_from_t=False)
    write_view(view_pert, perturb_from_t=True)

    mm = pipe.MemoryMonitor(budget_mb=800.0)
    eng = pipe.PrequentialFeatureEngineer(_make_logger(), mm, horizon_steps=6, warmup_steps=1)
    eng.materialize(view_orig, feat_orig)
    eng.materialize(view_pert, feat_pert)

    steps_orig = {s[0]: s for s in pipe.PrequentialONSStream(feat_orig, batch_size=1)}
    steps_pert = {s[0]: s for s in pipe.PrequentialONSStream(feat_pert, batch_size=1)}

    assert t_target in steps_orig and t_target in steps_pert
    _, _, _, x_orig, y_orig, prev_orig, true_orig = steps_orig[t_target]
    _, _, _, x_pert, y_pert, prev_pert, true_pert = steps_pert[t_target]

    # Bit-for-bit identical feature vector x_t and prev_regime_{t-1}!
    assert np.array_equal(x_orig, x_pert), "TEMPORAL LEAKAGE DETECTED in x_t!"
    assert prev_orig == prev_pert
    # While targets y_t and true_regime_t MUST differ because step t was perturbed!
    assert not np.array_equal(y_orig, y_pert)
    assert true_orig != true_pert

    # Verify one-hot prev_regime matches prev_orig and does not leak true_orig
    onehot = x_orig[48:54]
    assert int(np.argmax(onehot)) == int(prev_orig)
    assert float(onehot.sum()) == pytest.approx(1.0)


def test_stream_horizon_zero_and_microbatch_and_determinism(tmp_path: Path) -> None:
    """Verify horizon_steps=0 O(1) emission, micro-batches, and reproducible hashes."""
    raw_dir = tmp_path / "raw"
    proc1 = tmp_path / "proc1"
    proc2 = tmp_path / "proc2"

    pipe.SyntheticONSGenerator(seed=42).generate(raw_dir, dataset="eolica", days=10)
    mm = pipe.MemoryMonitor(budget_mb=800.0)
    rec1 = pipe.OutOfCoreReconciler(raw_dir, proc1, _make_logger(), mm)
    rep1 = rec1.reconcile(dataset="eolica", granularity="plant", top_n=4)

    eng1 = pipe.PrequentialFeatureEngineer(_make_logger(), mm, horizon_steps=0, warmup_steps=1)
    f1 = eng1.materialize(rep1.view_path, proc1 / "feat_h0.parquet")

    # 4 plants * 10 days * 48 = 1920 rows; warmup=1, horizon=0 => 1916 timesteps
    assert f1.total_timesteps == 4 * (10 * 48 - 1)

    stream = pipe.PrequentialONSStream(f1.feature_store_path, batch_size=16)
    seen = 0
    for t_b, ts_b, ent_b, x_b, y_b, pr_b, tr_b in stream:
        assert x_b.dtype == np.float32 and x_b.shape[1] == pipe.FEATURE_DIM
        assert y_b.dtype == np.float32 and y_b.shape[1] == 2
        assert pr_b.dtype == np.int8 and tr_b.dtype == np.int8
        assert len(ts_b) == len(ent_b) == len(t_b) == x_b.shape[0]
        seen += x_b.shape[0]
    assert seen == f1.total_timesteps

    # Determinism check: identical inputs -> identical feature Parquet SHA-256
    rec2 = pipe.OutOfCoreReconciler(raw_dir, proc2, _make_logger(), mm)
    rep2 = rec2.reconcile(dataset="eolica", granularity="plant", top_n=4)
    eng2 = pipe.PrequentialFeatureEngineer(_make_logger(), mm, horizon_steps=0, warmup_steps=1)
    f2 = eng2.materialize(rep2.view_path, proc2 / "feat_h0.parquet")
    assert f1.feature_store_sha256 == f2.feature_store_sha256
    assert mm.peak_rss_mb < 800.0


def test_ckan_discovery_and_streaming_download_mocked(tmp_path: Path) -> None:
    """Verify CKAN resource filtering, Parquet preference, and streaming SHA-256."""
    mm = pipe.MemoryMonitor(budget_mb=800.0)
    disc = pipe.ONSDataDiscovery(tmp_path / "raw", _make_logger(), mm)

    fake_ckan: Dict[str, Any] = {
        "success": True,
        "result": {
            "resources": [
                {
                    "id": "r1",
                    "name": "Restricoes_coff_eolicas-2023-12",
                    "format": "parquet",
                    "url": "https://example.org/Restricoes_coff_eolicas-2023-12.parquet",
                },
                {
                    "id": "r2",
                    "name": "Restricoes_coff_eolicas-2024-01",
                    "format": "csv",
                    "url": "https://example.org/Restricoes_coff_eolicas-2024-01.csv",
                },
                {
                    "id": "r3",
                    "name": "Restricoes_coff_eolicas-2024-01",
                    "format": "parquet",
                    "url": "https://example.org/Restricoes_coff_eolicas-2024-01.parquet",
                },
                {
                    "id": "r4",
                    "name": "Restricoes_coff_eolicas-2024-02",
                    "format": "csv",
                    "url": "https://example.org/Restricoes_coff_eolicas-2024-02.csv",
                },
            ]
        },
    }

    with mock.patch.object(disc, "_http_get_json", return_value=fake_ckan):
        resources = disc.discover_resources("eolica", "2024-01", "2024-02", prefer_parquet=True)

    assert len(resources) == 2
    assert resources[0].year_month == "2024-01" and resources[0].fmt == "parquet"
    assert resources[1].year_month == "2024-02" and resources[1].fmt == "csv"

    # Mock streaming HTTP download with >64KB payload to test multi-chunk SHA-256
    payload = b"ONS_TEST_PAYLOAD_" * 10_000
    expected_sha = hashlib.sha256(payload).hexdigest()

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int = 65536) -> Any:
            buf = io.BytesIO(payload)
            while True:
                c = buf.read(chunk_size)
                if not c:
                    break
                yield c

    with mock.patch.object(pipe.requests, "get", return_value=_FakeResp()):
        dest, sha_hex = disc.download_resource(resources[0])

    assert dest.exists()
    assert sha_hex == expected_sha
    assert pipe.compute_file_sha256(dest) == expected_sha


def test_calibration_only_cohort_selection_no_blind_eval_leakage(tmp_path: Path) -> None:
    """
    CR-02: Top-N plant selection must depend ONLY on the first 30% chronological
    calibration window. Massively inflating curtailment of Plant B in the 70%
    blind eval period MUST NOT cause Plant B to overtake Plant A.
    """
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "proc"
    raw_dir.mkdir()

    n_slots = 100
    t0 = dt.datetime(2026, 9, 1, 0, 0, 0)
    rows_a_ts = [t0 + dt.timedelta(minutes=30 * i) for i in range(n_slots)]

    # Plant A: high curtailment (50 MW) in first 30% calibration, 0 MW after
    # Plant B: low curtailment (5 MW) in first 30% calibration, HUGE (500 MW) in 70% blind eval!
    gnra_a = [50.0 if i < 30 else 0.0 for i in range(n_slots)]
    gnra_b = [5.0 if i < 30 else 500.0 for i in range(n_slots)]

    all_ids = ["PLANT_A"] * n_slots + ["PLANT_B"] * n_slots
    all_ts = rows_a_ts + rows_a_ts
    all_gnra = gnra_a + gnra_b
    n_tot = len(all_ids)

    tbl = pa.table(
        {
            "id_subsistema": pa.array(["NE"] * n_tot, type=pa.string()),
            "id_estado": pa.array(["RN"] * n_tot, type=pa.string()),
            "id_ons": pa.array(all_ids, type=pa.string()),
            "ceg": pa.array(["CEG_1"] * n_tot, type=pa.string()),
            "nom_usina": pa.array(all_ids, type=pa.string()),
            "din_instante": pa.array(all_ts, type=pa.timestamp("us")),
            "val_geracao": pa.array([20.0] * n_tot, type=pa.float32()),
            "val_geracaolimitada": pa.array([20.0] * n_tot, type=pa.float32()),
            "val_disponibilidade": pa.array([100.0] * n_tot, type=pa.float32()),
            "val_geracaoreferencia": pa.array([80.0] * n_tot, type=pa.float32()),
            "val_geracaoreferenciafinal": pa.array([80.0] * n_tot, type=pa.float32()),
            "cod_razaorestricao": pa.array(["ENE"] * n_tot, type=pa.string()),
            "cod_origemrestricao": pa.array(["SIS"] * n_tot, type=pa.string()),
            "dsc_restricao": pa.array(["ENE"] * n_tot, type=pa.string()),
            "id_pontoconexao": pa.array(["PC1"] * n_tot, type=pa.string()),
            "nom_pontoconexao": pa.array(["SE1"] * n_tot, type=pa.string()),
            "nom_agenteoperador": pa.array(["OP1"] * n_tot, type=pa.string()),
            "val_geracaonaorealizadaapurada": pa.array(all_gnra, type=pa.float32()),
            "num_minutos_rel": pa.array([0] * n_tot, type=pa.int16()),
            "num_minutos_cnf": pa.array([0] * n_tot, type=pa.int16()),
            "num_minutos_ene": pa.array([30] * n_tot, type=pa.int16()),
            "num_minutos_restricao": pa.array([30] * n_tot, type=pa.int16()),
        }
    )
    pq.write_table(tbl, raw_dir / "Restricoes_coff_eolicas-2026-09.parquet")

    mm = pipe.MemoryMonitor(budget_mb=800.0)
    rec = pipe.OutOfCoreReconciler(raw_dir, proc_dir, _make_logger(), mm)
    report = rec.reconcile(
        dataset="eolica",
        start_ym="2026-09",
        end_ym="2026-09",
        granularity="plant",
        top_n=1,
        calibration_fraction=0.30,
    )
    assert report.selected_entities == ["PLANT_A"], (
        f"Top-1 leaked from blind eval! Expected ['PLANT_A'], got {report.selected_entities}"
    )
    assert report.cohort_selection_cutoff_utc is not None


def test_unified_cutoff_strictly_matches_calibration_end_and_excludes_eval(tmp_path: Path) -> None:
    """
    RC-01: Verify that OutOfCoreReconciler's cohort_selection_cutoff_utc equals
    the runner's purged calibration_end_utc, strictly precedes purged_embargo_start_utc
    and eval_start_utc, and excludes both the 6-step purged embargo and blind eval
    when ranking Top-N plants.
    """
    import f3_edge_metabolic_runner as runner

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "proc"
    raw_dir.mkdir()

    n_slots = 200
    t0 = dt.datetime(2026, 9, 1, 0, 0, 0)
    ts_grid = [t0 + dt.timedelta(minutes=30 * i) for i in range(n_slots)]

    # Valid feature timestamps span indices 1..193 (193 slots, span = 192 * 30m).
    # eval_start_ts = idx 1 + floor(0.30 * 192) = idx 58.
    # calibration_end_ts = idx 58 - 6 = idx 52.
    # Plant A leads up to idx 52; Plant B spikes massively ONLY during embargo (53..57) and eval (>=58).
    gnra_a = [40.0 if i <= 52 else 0.0 for i in range(n_slots)]
    gnra_b = [10.0 if i <= 52 else 900.0 for i in range(n_slots)]

    all_ids = ["PLANT_A"] * n_slots + ["PLANT_B"] * n_slots
    all_ts = ts_grid + ts_grid
    all_gnra = gnra_a + gnra_b
    n_tot = len(all_ids)

    tbl = pa.table(
        {
            "id_subsistema": pa.array(["NE"] * n_tot, type=pa.string()),
            "id_estado": pa.array(["RN"] * n_tot, type=pa.string()),
            "id_ons": pa.array(all_ids, type=pa.string()),
            "ceg": pa.array(["CEG_1"] * n_tot, type=pa.string()),
            "nom_usina": pa.array(all_ids, type=pa.string()),
            "din_instante": pa.array(all_ts, type=pa.timestamp("us")),
            "val_geracao": pa.array([20.0] * n_tot, type=pa.float32()),
            "val_geracaolimitada": pa.array([20.0] * n_tot, type=pa.float32()),
            "val_disponibilidade": pa.array([100.0] * n_tot, type=pa.float32()),
            "val_geracaoreferencia": pa.array([80.0] * n_tot, type=pa.float32()),
            "val_geracaoreferenciafinal": pa.array([80.0] * n_tot, type=pa.float32()),
            "cod_razaorestricao": pa.array(["ENE"] * n_tot, type=pa.string()),
            "cod_origemrestricao": pa.array(["SIS"] * n_tot, type=pa.string()),
            "dsc_restricao": pa.array(["ENE"] * n_tot, type=pa.string()),
            "id_pontoconexao": pa.array(["PC1"] * n_tot, type=pa.string()),
            "nom_pontoconexao": pa.array(["SE1"] * n_tot, type=pa.string()),
            "nom_agenteoperador": pa.array(["OP1"] * n_tot, type=pa.string()),
            "val_geracaonaorealizadaapurada": pa.array(all_gnra, type=pa.float32()),
            "num_minutos_rel": pa.array([0] * n_tot, type=pa.int16()),
            "num_minutos_cnf": pa.array([0] * n_tot, type=pa.int16()),
            "num_minutos_ene": pa.array([30] * n_tot, type=pa.int16()),
            "num_minutos_restricao": pa.array([30] * n_tot, type=pa.int16()),
        }
    )
    pq.write_table(tbl, raw_dir / "Restricoes_coff_eolicas-2026-09.parquet")

    mm = pipe.MemoryMonitor(budget_mb=800.0)
    rec = pipe.OutOfCoreReconciler(raw_dir, proc_dir, _make_logger(), mm)
    report = rec.reconcile(
        dataset="eolica",
        start_ym="2026-09",
        end_ym="2026-09",
        granularity="plant",
        top_n=1,
        calibration_fraction=0.30,
        warmup_steps=1,
        horizon_steps=6,
    )
    assert report.selected_entities == ["PLANT_A"]
    assert (
        report.cohort_selection_cutoff_utc
        == report.calibration_end_utc
        < report.purged_embargo_start_utc
        < report.eval_start_utc
    )

    # Materialize features and verify exact match with runner's chronological split
    feat_path = proc_dir / "ons_features_plant.parquet"
    eng = pipe.PrequentialFeatureEngineer(_make_logger(), mm, horizon_steps=6, warmup_steps=1)
    eng.materialize(report.view_path, feat_path)
    split_info = runner.compute_chronological_split_ts(
        feat_path, calibration_fraction=0.30, embargo_steps=6, slot_seconds=1800
    )
    assert report.cohort_selection_cutoff_utc == split_info["calibration_end_utc"]
    assert report.eval_start_utc == split_info["eval_start_utc"]
    assert (
        split_info["cohort_selection_cutoff_utc"]
        == split_info["calibration_end_utc"]
        < split_info["purged_embargo_start_utc"]
        < split_info["eval_start_utc"]
    )


def test_missing_observation_gaps_reject_misaligned_physical_horizons(tmp_path: Path) -> None:
    """
    RC-02: Inject a synthetic 2-hour timestamp gap (4 missing 30-min slots) into
    an entity stream and assert that NO row whose t+1..t+6 lookahead spans the
    gap is emitted as a valid training/evaluation sample.
    """
    t0 = dt.datetime(2026, 8, 1, 0, 0, 0)
    # 40 slots total, dropping slots 20, 21, 22, 23 (a 2-hour gap!)
    kept_indices = [i for i in range(40) if i not in (20, 21, 22, 23)]
    n_rows = len(kept_indices)
    ts_list = [t0 + dt.timedelta(minutes=30 * i) for i in kept_indices]

    tbl = pa.table(
        {
            "entity_id": pa.array(["PLANT_GAP"] * n_rows, type=pa.string()),
            "id_subsistema": pa.array(["NE"] * n_rows, type=pa.string()).dictionary_encode().cast(pa.dictionary(pa.int16(), pa.string())),
            "id_estado": pa.array(["RN"] * n_rows, type=pa.string()).dictionary_encode().cast(pa.dictionary(pa.int16(), pa.string())),
            "din_instante": pa.array(ts_list, type=pa.timestamp("us")),
            "val_geracao": pa.array(np.full(n_rows, 40.0, dtype=np.float32), type=pa.float32()),
            "val_geracaolimitada": pa.array([40.0] * n_rows, type=pa.float32()),
            "val_disponibilidade": pa.array(np.full(n_rows, 100.0, dtype=np.float32), type=pa.float32()),
            "val_geracaoreferencia": pa.array(np.full(n_rows, 80.0, dtype=np.float32), type=pa.float32()),
            "val_geracaoreferenciafinal": pa.array(np.full(n_rows, 80.0, dtype=np.float32), type=pa.float32()),
            "val_geracaonaorealizadaapurada": pa.array(np.full(n_rows, 40.0, dtype=np.float32), type=pa.float32()),
            "cod_razaorestricao": pa.array(["ENE"] * n_rows, type=pa.string()).dictionary_encode().cast(pa.dictionary(pa.int16(), pa.string())),
            "cod_origemrestricao": pa.array(["SIS"] * n_rows, type=pa.string()).dictionary_encode().cast(pa.dictionary(pa.int16(), pa.string())),
            "num_minutos_rel": pa.array(np.zeros(n_rows, dtype=np.int16), type=pa.int16()),
            "num_minutos_cnf": pa.array(np.zeros(n_rows, dtype=np.int16), type=pa.int16()),
            "num_minutos_ene": pa.array(np.full(n_rows, 30, dtype=np.int16), type=pa.int16()),
            "num_minutos_restricao": pa.array(np.full(n_rows, 30, dtype=np.int16), type=pa.int16()),
            "regime_id": pa.array(np.full(n_rows, 4, dtype=np.int8), type=pa.int8()),
        }
    )
    view_path = tmp_path / "view_gap.parquet"
    feat_path = tmp_path / "feat_gap.parquet"
    pq.write_table(tbl, view_path)

    mm = pipe.MemoryMonitor(budget_mb=800.0)
    eng = pipe.PrequentialFeatureEngineer(_make_logger(), mm, horizon_steps=6, warmup_steps=1, slot_seconds=1800)
    rep = eng.materialize(view_path, feat_path)

    # Exactly 6 rows (original slots 14, 15, 16, 17, 18, 19) have their t+1..t+6 lookahead
    # crossing the 2-hour gap and MUST be rejected!
    assert rep.misaligned_horizon_rows_rejected == 6
    assert rep.misaligned_horizon_rows_found == 0

    emitted_ts = set(pq.read_table(feat_path).column("din_instante").to_pylist())
    for bad_slot in range(14, 20):
        assert (t0 + dt.timedelta(minutes=30 * bad_slot)) not in emitted_ts
    # Rows whose entire t+1..t+6 stays strictly before (e.g. slot 13) or strictly after (slot 24) MUST be emitted
    assert (t0 + dt.timedelta(minutes=30 * 13)) in emitted_ts
    assert (t0 + dt.timedelta(minutes=30 * 24)) in emitted_ts

    # Independent DuckDB SQL LEAD audit confirms 0 misaligned rows in output
    audit = pipe.audit_physical_horizon_spacing(feat_path, view_path, slot_seconds=1800, horizon_steps=6)
    assert audit["misaligned_horizon_rows_found"] == 0
    assert audit["total_rows_audited"] == rep.total_timesteps
