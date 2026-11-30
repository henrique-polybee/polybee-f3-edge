#!/usr/bin/env python3
"""
F3-Edge (Hypothesis H3) — ONS Constrained-off Data Ingestion & Prequential Pipeline.

Production-grade, CPU-first, memory-frugal (< 800 MB RSS) pipeline that discovers,
downloads, reconciles across ONS schema versions v1.0–v1.5, engineers strictly
causal float32 features (D=64), and streams prequential continual-learning tuples
with O(1) RAM overhead and full JSON audit telemetry.

Target Hardware: Single laptop CPU (no GPU, 16 GB RAM, < 800 MB RSS budget).
Compute Engine: DuckDB (disk-spilling out-of-core SQL) + PyArrow + NumPy (float32).
Zero Pandas, zero Cloud/LLM dependencies, deterministic seed (SEED = 42).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
from dataclasses import dataclass, field
import datetime as dt
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Dict, Generator, Iterable, Iterator, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - fallback handled explicitly
    psutil = None

try:
    import requests  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - fallback to urllib
    requests = None


# ---------------------------------------------------------------------------
# Global Constants & Domain Contracts (ONS Data Dictionary v1.5 - Sept 2026)
# ---------------------------------------------------------------------------

SEED: int = 42
PEAK_MEMORY_BUDGET_MB: float = 800.0
DUCKDB_MEMORY_LIMIT: str = "384MB"
DUCKDB_THREADS: int = max(1, min(4, os.cpu_count() or 2))
STREAM_CHUNK_BYTES: int = 65_536  # 64 KB HTTP / SHA-256 streaming chunk
ARROW_BATCH_ROWS: int = 16_384
PARQUET_ROW_GROUP_SIZE: int = 65_536

CKAN_BASE_URL: str = "https://dados.ons.org.br/api/3/action/package_show"
ONS_DATASETS: Dict[str, Dict[str, str]] = {
    "eolica": {
        "package_id": "restricao_coff_eolica_usi",
        "source_type": "EOL",
        "file_prefix": "Restricoes_coff_eolicas",
    },
    "fotovoltaica": {
        "package_id": "restricao_coff_fotovoltaica",
        "source_type": "UFV",
        "file_prefix": "Restricoes_coff_fotovoltaica",
    },
}

REGIME_NAMES: Tuple[str, ...] = (
    "UNCONSTRAINED",  # 0
    "REL_LOC",        # 1
    "REL_SIS",        # 2
    "CNF",            # 3
    "ENE",            # 4
    "PAR",            # 5
)
NUM_REGIMES: int = len(REGIME_NAMES)

LAGS_MAIN: Tuple[int, ...] = (1, 2, 3, 6, 12, 48, 336)
LAGS_GNRA: Tuple[int, ...] = (1, 2, 6, 48)
MAX_LAG: int = 336
ROLLING_WINDOWS: Tuple[int, int] = (6, 48)

FEATURE_NAMES: Tuple[str, ...] = (
    # 0..6: causal lags of y_curtailment_ratio
    "lag1_ratio", "lag2_ratio", "lag3_ratio", "lag6_ratio",
    "lag12_ratio", "lag48_ratio", "lag336_ratio",
    # 7..13: causal lags of val_geracao
    "lag1_geracao", "lag2_geracao", "lag3_geracao", "lag6_geracao",
    "lag12_geracao", "lag48_geracao", "lag336_geracao",
    # 14..20: causal lags of val_disponibilidade
    "lag1_disp", "lag2_disp", "lag3_disp", "lag6_disp",
    "lag12_disp", "lag48_disp", "lag336_disp",
    # 21..24: causal lags of y_curtailment_mw (GNRa)
    "lag1_gnra", "lag2_gnra", "lag6_gnra", "lag48_gnra",
    # 25..30: causal rolling stats & ramps on y_curtailment_ratio
    "ema6_ratio", "ema48_ratio", "std6_ratio", "std48_ratio",
    "ramp1_ratio", "ramp6_ratio",
    # 31..35: causal rolling stats & ramp on val_geracao
    "ema6_geracao", "ema48_geracao", "std6_geracao", "std48_geracao",
    "ramp1_geracao",
    # 36..40: causal rolling stats & ramp on val_disponibilidade
    "ema6_disp", "ema48_disp", "std6_disp", "std48_disp",
    "ramp1_disp",
    # 41..47: causal operational & limit-state indicators up to t-1
    "was_limited_tm1", "was_zero_shutdown_tm1", "limit_ratio_tm1",
    "capacity_factor_tm1", "ref_gap_ratio_tm1",
    "curtailment_freq_6", "curtailment_freq_48",
    # 48..53: one-hot previous regime (strictly t-1, never t)
    "prev_regime_unconstrained", "prev_regime_rel_loc", "prev_regime_rel_sis",
    "prev_regime_cnf", "prev_regime_ene", "prev_regime_par",
    # 54..55: causal regime persistence & switch velocity up to t-1
    "regime_run_length_log", "regime_switches_48",
    # 56..61: deterministic cyclical calendar features of target timestamp t
    "sin_slot_of_day", "cos_slot_of_day",
    "sin_day_of_year", "cos_day_of_year",
    "sin_day_of_week", "cos_day_of_week",
    # 62..63: causal restriction duration at t-1 & known time delta to t
    "restr_minutes_ratio_tm1", "delta_t_hours_norm",
)
FEATURE_DIM: int = len(FEATURE_NAMES)
assert FEATURE_DIM == 64, f"Expected D=64 features, got {FEATURE_DIM}"

# ONS Schema v1.0..v1.5 column groups
CORE_V10_COLUMNS: Tuple[str, ...] = (
    "id_subsistema",
    "id_estado",
    "nom_usina",
    "din_instante",
    "val_geracao",
    "val_geracaolimitada",
    "val_disponibilidade",
    "val_geracaoreferencia",
    "val_geracaoreferenciafinal",
    "cod_razaorestricao",
    "cod_origemrestricao",
)
V11_ADDED_COLUMNS: Tuple[str, ...] = ("id_ons", "ceg")
V14_ADDED_COLUMNS: Tuple[str, ...] = ("dsc_restricao",)
V15_ADDED_COLUMNS: Tuple[str, ...] = (
    "id_pontoconexao",
    "nom_pontoconexao",
    "nom_agenteoperador",
    "val_geracaonaorealizadaapurada",
    "num_minutos_rel",
    "num_minutos_cnf",
    "num_minutos_ene",
    "num_minutos_restricao",
)

UNIFIED_ARROW_SCHEMA: pa.Schema = pa.schema([
    pa.field("id_subsistema", pa.dictionary(pa.int16(), pa.string())),
    pa.field("id_estado", pa.dictionary(pa.int16(), pa.string())),
    pa.field("id_ons", pa.string()),
    pa.field("ceg", pa.string()),
    pa.field("nom_usina", pa.string()),
    pa.field("source_type", pa.dictionary(pa.int16(), pa.string())),
    pa.field("din_instante", pa.timestamp("us")),
    pa.field("val_geracao", pa.float32()),
    pa.field("val_geracaolimitada", pa.float32()),  # NULL = unconstrained, 0.0 = full shutdown
    pa.field("val_disponibilidade", pa.float32()),
    pa.field("val_geracaoreferencia", pa.float32()),
    pa.field("val_geracaoreferenciafinal", pa.float32()),
    pa.field("val_geracaonaorealizadaapurada", pa.float32()),
    pa.field("cod_razaorestricao", pa.dictionary(pa.int16(), pa.string())),
    pa.field("cod_origemrestricao", pa.dictionary(pa.int16(), pa.string())),
    pa.field("dsc_restricao", pa.string()),
    pa.field("id_pontoconexao", pa.string()),
    pa.field("nom_pontoconexao", pa.string()),
    pa.field("nom_agenteoperador", pa.string()),
    pa.field("num_minutos_rel", pa.int16()),
    pa.field("num_minutos_cnf", pa.int16()),
    pa.field("num_minutos_ene", pa.int16()),
    pa.field("num_minutos_restricao", pa.int16()),
    pa.field("regime_id", pa.int8()),
    pa.field("gnra_backfilled", pa.bool_()),
])

VIEW_ARROW_SCHEMA: pa.Schema = pa.schema([
    pa.field("entity_id", pa.string()),
    pa.field("id_subsistema", pa.dictionary(pa.int16(), pa.string())),
    pa.field("id_estado", pa.dictionary(pa.int16(), pa.string())),
    pa.field("din_instante", pa.timestamp("us")),
    pa.field("val_geracao", pa.float32()),
    pa.field("val_geracaolimitada", pa.float32()),
    pa.field("val_disponibilidade", pa.float32()),
    pa.field("val_geracaoreferencia", pa.float32()),
    pa.field("val_geracaoreferenciafinal", pa.float32()),
    pa.field("val_geracaonaorealizadaapurada", pa.float32()),
    pa.field("cod_razaorestricao", pa.dictionary(pa.int16(), pa.string())),
    pa.field("cod_origemrestricao", pa.dictionary(pa.int16(), pa.string())),
    pa.field("num_minutos_rel", pa.int16()),
    pa.field("num_minutos_cnf", pa.int16()),
    pa.field("num_minutos_ene", pa.int16()),
    pa.field("num_minutos_restricao", pa.int16()),
    pa.field("regime_id", pa.int8()),
])


# ---------------------------------------------------------------------------
# Structured JSON Logging & Deterministic Utilities
# ---------------------------------------------------------------------------


class JsonLogFormatter(logging.Formatter):
    """Structured single-line JSON log formatter for auditability."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            payload.update(record.extra_data)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("f3_edge_ons")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonLogFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def set_deterministic_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hash using O(1) RAM streaming reads (64 KB chunks)."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def deterministic_plant_slug(id_estado: str, nom_usina: str) -> str:
    """
    Deterministic fallback for missing `id_ons` in pre-v1.1 ONS files.
    Must stay byte-for-byte identical to the DuckDB SQL expression in
    `OutOfCoreReconciler._build_file_select_sql`.
    """
    est = (id_estado or "UNK").strip().upper()
    usina = (nom_usina or "UNK").strip().upper()
    raw_key = f"{est}_{usina}"
    slug = re.sub(r"[^A-Z0-9]+", "_", raw_key)[:24].strip("_")
    digest = hashlib.md5(raw_key.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}" if slug else f"UNK_{digest}"


def deterministic_ceg_slug(id_estado: str, nom_usina: str) -> str:
    """Deterministic fallback for missing `ceg` in pre-v1.1 ONS files."""
    est = (id_estado or "UNK").strip().upper()
    usina = (nom_usina or "UNK").strip().upper()
    raw_key = f"{est}_{usina}"
    digest = hashlib.md5(raw_key.encode("utf-8")).hexdigest()[:12].upper()
    return f"SYN_CEG_{digest}"


def parse_ym(ym_str: str) -> Tuple[int, int]:
    match = re.fullmatch(r"(\d{4})-(\d{2})", ym_str.strip())
    if not match:
        raise ValueError(f"Invalid YYYY-MM value: {ym_str!r}")
    year, month = int(match.group(1)), int(match.group(2))
    if not (1 <= month <= 12):
        raise ValueError(f"Month out of range in {ym_str!r}")
    return year, month


def extract_ym_from_text(text: str) -> Optional[str]:
    """Extract YYYY-MM from resource names or filenames (supports - or _)."""
    match = re.search(r"(20\d{2})[-_](0[1-9]|1[0-2])", text)
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    return None


def map_regime_id(reason: Optional[str], origin: Optional[str]) -> np.int8:
    """Map ONS cod_razaorestricao + cod_origemrestricao to int8 regime_id."""
    r = (reason or "").strip().upper()
    o = (origin or "").strip().upper()
    if r == "REL":
        return np.int8(1 if o == "LOC" else 2)
    if r == "CNF":
        return np.int8(3)
    if r == "ENE":
        return np.int8(4)
    if r == "PAR":
        return np.int8(5)
    return np.int8(0)


# ---------------------------------------------------------------------------
# Memory Telemetry & Strict Budget Guard (< 800 MB RSS)
# ---------------------------------------------------------------------------


class MemoryMonitor:
    """Tracks process RSS (via psutil, falling back to tracemalloc) and enforces budget."""

    def __init__(self, budget_mb: float = PEAK_MEMORY_BUDGET_MB) -> None:
        self.budget_mb: float = float(budget_mb)
        self.backend: str = "psutil" if psutil is not None else "tracemalloc"
        self._proc = psutil.Process(os.getpid()) if psutil is not None else None
        if self._proc is None and not tracemalloc.is_tracing():
            tracemalloc.start()
        self.peak_rss_mb: float = 0.0
        self.stage_peaks_mb: Dict[str, float] = {}
        self.sample("init")

    def current_mb(self) -> float:
        if self._proc is not None:
            return float(self._proc.memory_info().rss) / (1024.0 * 1024.0)
        current_b, peak_b = tracemalloc.get_traced_memory()
        return float(max(current_b, peak_b)) / (1024.0 * 1024.0)

    def sample(self, stage: str) -> float:
        cur = self.current_mb()
        if cur > self.peak_rss_mb:
            self.peak_rss_mb = cur
        prev_stage = self.stage_peaks_mb.get(stage, 0.0)
        if cur > prev_stage:
            self.stage_peaks_mb[stage] = round(cur, 3)
        return cur

    def assert_within_budget(self, stage: str) -> None:
        cur = self.sample(stage)
        if self.peak_rss_mb >= self.budget_mb:
            raise MemoryError(
                f"Peak RSS memory budget exceeded at stage '{stage}': "
                f"{self.peak_rss_mb:.2f} MB >= {self.budget_mb:.2f} MB "
                f"(current={cur:.2f} MB, backend={self.backend})"
            )

    def to_dict(self) -> Dict[str, Any]:
        cur = self.current_mb()
        return {
            "peak_rss_mb": round(self.peak_rss_mb, 3),
            "current_rss_mb": round(cur, 3),
            "budget_mb": round(self.budget_mb, 3),
            "within_budget": bool(self.peak_rss_mb < self.budget_mb),
            "measurement_backend": self.backend,
            "stage_peaks_mb": dict(self.stage_peaks_mb),
        }


# ---------------------------------------------------------------------------
# Component 1: ONS Data Discovery, Streaming Downloader & Synthetic Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ONSResource:
    dataset: str
    year_month: str
    fmt: str  # "parquet" or "csv"
    url: str
    filename: str
    resource_id: str = ""


class ONSDataDiscovery:
    """
    Discovers monthly ONS Constrained-off resources via the ONS CKAN API
    and downloads them via 64 KB streaming chunks with retry & SHA-256 logging.
    """

    def __init__(
        self,
        raw_dir: Path,
        logger: logging.Logger,
        memory_monitor: MemoryMonitor,
        timeout_seconds: int = 30,
        max_retries: int = 4,
    ) -> None:
        self.raw_dir = raw_dir
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        self.memory_monitor = memory_monitor
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def _http_get_json(self, url: str) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if requests is not None:
                    resp = requests.get(
                        url,
                        timeout=self.timeout_seconds,
                        headers={"User-Agent": "F3-Edge-ONS-Pipeline/1.0"},
                    )
                    resp.raise_for_status()
                    return resp.json()
                req = urllib.request.Request(
                    url, headers={"User-Agent": "F3-Edge-ONS-Pipeline/1.0"}
                )
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                last_err = exc
                backoff = min(16.0, float(2 ** (attempt - 1)))
                self.logger.warning(
                    "CKAN metadata request failed; retrying",
                    extra={
                        "extra_data": {
                            "url": url,
                            "attempt": attempt,
                            "backoff_s": backoff,
                            "error": str(exc),
                        }
                    },
                )
                if attempt < self.max_retries:
                    time.sleep(backoff)
        raise RuntimeError(f"Failed to fetch CKAN package metadata from {url}: {last_err}")

    def discover_resources(
        self,
        dataset: str,
        start_ym: str,
        end_ym: str,
        prefer_parquet: bool = True,
    ) -> List[ONSResource]:
        """Query ONS CKAN API and return filtered monthly resources in [start_ym, end_ym]."""
        start_tuple = parse_ym(start_ym)
        end_tuple = parse_ym(end_ym)
        if start_tuple > end_tuple:
            raise ValueError(f"start_ym ({start_ym}) > end_ym ({end_ym})")

        datasets = ["eolica", "fotovoltaica"] if dataset == "both" else [dataset]
        selected: List[ONSResource] = []

        for ds_name in datasets:
            if ds_name not in ONS_DATASETS:
                raise ValueError(f"Unsupported dataset: {ds_name}")
            pkg_id = ONS_DATASETS[ds_name]["package_id"]
            prefix = ONS_DATASETS[ds_name]["file_prefix"]
            url = f"{CKAN_BASE_URL}?id={pkg_id}"
            payload = self._http_get_json(url)
            if not payload.get("success", False):
                raise RuntimeError(f"CKAN API returned success=False for {pkg_id}")

            resources = payload.get("result", {}).get("resources", [])
            by_month: Dict[str, Dict[str, ONSResource]] = {}

            for res in resources:
                res_url = str(res.get("url") or "").strip()
                res_name = str(res.get("name") or "")
                res_fmt = str(res.get("format") or "").strip().lower()
                if not res_url:
                    continue

                if res_fmt not in ("parquet", "csv"):
                    lower_url = res_url.lower()
                    if lower_url.endswith(".parquet"):
                        res_fmt = "parquet"
                    elif lower_url.endswith(".csv"):
                        res_fmt = "csv"
                    else:
                        continue

                ym = extract_ym_from_text(res_url) or extract_ym_from_text(res_name)
                if ym is None:
                    continue
                ym_tuple = parse_ym(ym)
                if not (start_tuple <= ym_tuple <= end_tuple):
                    continue

                canonical_name = f"{prefix}-{ym}.{res_fmt}"
                by_month.setdefault(ym, {})[res_fmt] = ONSResource(
                    dataset=ds_name,
                    year_month=ym,
                    fmt=res_fmt,
                    url=res_url,
                    filename=canonical_name,
                    resource_id=str(res.get("id") or ""),
                )

            for ym in sorted(by_month.keys()):
                formats = by_month[ym]
                if prefer_parquet and "parquet" in formats:
                    selected.append(formats["parquet"])
                elif "csv" in formats:
                    selected.append(formats["csv"])
                elif "parquet" in formats:
                    selected.append(formats["parquet"])

        self.logger.info(
            "Discovered ONS monthly resources",
            extra={
                "extra_data": {
                    "dataset": dataset,
                    "start_ym": start_ym,
                    "end_ym": end_ym,
                    "count": len(selected),
                }
            },
        )
        return selected

    def download_resource(
        self, resource: ONSResource, overwrite: bool = False
    ) -> Tuple[Path, str]:
        """
        Stream-download a single ONS file in 64 KB chunks with retry, atomic
        rename, and incremental SHA-256 verification.
        """
        dest_path = self.raw_dir / resource.filename
        if dest_path.exists() and not overwrite and dest_path.stat().st_size > 0:
            sha256_hex = compute_file_sha256(dest_path)
            self.logger.info(
                "Skipping existing raw file",
                extra={"extra_data": {"path": str(dest_path), "sha256": sha256_hex}},
            )
            return dest_path, sha256_hex

        tmp_path = self.raw_dir / f".{resource.filename}.part"
        last_err: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            hasher = hashlib.sha256()
            bytes_written = 0
            try:
                if requests is not None:
                    with requests.get(
                        resource.url,
                        stream=True,
                        timeout=self.timeout_seconds,
                        headers={"User-Agent": "F3-Edge-ONS-Pipeline/1.0"},
                    ) as resp:
                        resp.raise_for_status()
                        with tmp_path.open("wb") as out_fh:
                            for chunk in resp.iter_content(chunk_size=STREAM_CHUNK_BYTES):
                                if chunk:
                                    out_fh.write(chunk)
                                    hasher.update(chunk)
                                    bytes_written += len(chunk)
                else:
                    req = urllib.request.Request(
                        resource.url,
                        headers={"User-Agent": "F3-Edge-ONS-Pipeline/1.0"},
                    )
                    with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                        with tmp_path.open("wb") as out_fh:
                            while True:
                                chunk = resp.read(STREAM_CHUNK_BYTES)
                                if not chunk:
                                    break
                                out_fh.write(chunk)
                                hasher.update(chunk)
                                bytes_written += len(chunk)

                tmp_path.replace(dest_path)
                sha256_hex = hasher.hexdigest()
                self.memory_monitor.assert_within_budget("download")
                self.logger.info(
                    "Downloaded ONS resource",
                    extra={
                        "extra_data": {
                            "filename": resource.filename,
                            "bytes": bytes_written,
                            "sha256": sha256_hex,
                        }
                    },
                )
                return dest_path, sha256_hex
            except Exception as exc:
                last_err = exc
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                backoff = min(16.0, float(2 ** (attempt - 1)))
                self.logger.warning(
                    "Download failed; retrying",
                    extra={
                        "extra_data": {
                            "url": resource.url,
                            "attempt": attempt,
                            "backoff_s": backoff,
                            "error": str(exc),
                        }
                    },
                )
                if attempt < self.max_retries:
                    time.sleep(backoff)

        raise RuntimeError(f"Failed downloading {resource.url}: {last_err}")

    def download_range(
        self,
        dataset: str,
        start_ym: str,
        end_ym: str,
        overwrite: bool = False,
    ) -> Dict[str, str]:
        resources = self.discover_resources(dataset, start_ym, end_ym)
        checksums: Dict[str, str] = {}
        for res in resources:
            path, sha256_hex = self.download_resource(res, overwrite=overwrite)
            checksums[str(path)] = sha256_hex
        return checksums


class SyntheticONSGenerator:
    """
    Generates a deterministic, physically realistic 90-day semi-hourly ONS dataset
    spanning schema versions v1.0, v1.1, v1.2, v1.4, and v1.5 across both CSV
    (';' and ',' delimited) and Parquet formats for offline verification.
    """

    PLANTS: Tuple[Dict[str, Any], ...] = (
        {
            "source_type": "EOL",
            "id_subsistema": "NE",
            "id_estado": "BA",
            "nom_usina": "CONJ_EOL_CAETITE_SUL",
            "ceg": "EOL.CV.BA.031001-1.01",
            "capacity_mw": 180.0,
            "id_pontoconexao": "SE_IGAPORA_500",
            "nom_pontoconexao": "SE IGAPORA III 500 KV",
            "nom_agenteoperador": "NORDESTE_WIND_OP",
        },
        {
            "source_type": "EOL",
            "id_subsistema": "NE",
            "id_estado": "RN",
            "nom_usina": "CONJ_EOL_JOAO_CAMARA",
            "ceg": "EOL.CV.RN.032002-2.01",
            "capacity_mw": 210.0,
            "id_pontoconexao": "SE_JCAMARA_500",
            "nom_pontoconexao": "SE JOAO CAMARA III 500 KV",
            "nom_agenteoperador": "POTIGUAR_ENERGIA",
        },
        {
            "source_type": "EOL",
            "id_subsistema": "NE",
            "id_estado": "PI",
            "nom_usina": "CONJ_EOL_LAGOA_BARRO",
            "ceg": "EOL.CV.PI.033003-3.01",
            "capacity_mw": 160.0,
            "id_pontoconexao": "SE_SJOAO_PI_500",
            "nom_pontoconexao": "SE SAO JOAO DO PIAUI 500 KV",
            "nom_agenteoperador": "SERRA_WIND_SA",
        },
        {
            "source_type": "EOL",
            "id_subsistema": "S",
            "id_estado": "RS",
            "nom_usina": "CONJ_EOL_SANTANA_LIV",
            "ceg": "EOL.CV.RS.034004-4.01",
            "capacity_mw": 120.0,
            "id_pontoconexao": "SE_LIVRAMENTO_230",
            "nom_pontoconexao": "SE LIVRAMENTO 3 230 KV",
            "nom_agenteoperador": "PAMPA_EOLICA",
        },
        {
            "source_type": "UFV",
            "id_subsistema": "NE",
            "id_estado": "BA",
            "nom_usina": "CONJ_UFV_BOM_JESUS",
            "ceg": "UFV.RS.BA.041001-1.01",
            "capacity_mw": 240.0,
            "id_pontoconexao": "SE_BJLAPA_500",
            "nom_pontoconexao": "SE BOM JESUS DA LAPA II 500 KV",
            "nom_agenteoperador": "SOLAR_SERTAO_OP",
        },
        {
            "source_type": "UFV",
            "id_subsistema": "SE",
            "id_estado": "MG",
            "nom_usina": "CONJ_UFV_PIRAPORA_N",
            "ceg": "UFV.RS.MG.042002-2.01",
            "capacity_mw": 200.0,
            "id_pontoconexao": "SE_PIRAPORA_345",
            "nom_pontoconexao": "SE PIRAPORA 2 345 KV",
            "nom_agenteoperador": "MINAS_SOLAR_SA",
        },
        {
            "source_type": "UFV",
            "id_subsistema": "NE",
            "id_estado": "CE",
            "nom_usina": "CONJ_UFV_QUIXADA_L",
            "ceg": "UFV.RS.CE.043003-3.01",
            "capacity_mw": 150.0,
            "id_pontoconexao": "SE_QUIXADA_500",
            "nom_pontoconexao": "SE QUIXADA 500 KV",
            "nom_agenteoperador": "CEARA_SOLAR_OP",
        },
        {
            "source_type": "UFV",
            "id_subsistema": "N",
            "id_estado": "TO",
            "nom_usina": "CONJ_UFV_PALMAS_SUL",
            "ceg": "UFV.RS.TO.044004-4.01",
            "capacity_mw": 110.0,
            "id_pontoconexao": "SE_PALMAS_230",
            "nom_pontoconexao": "SE PALMAS 230 KV",
            "nom_agenteoperador": "NORTE_PV_SA",
        },
    )

    # Markov transition matrix across the 6 regimes (rows sum to 1.0)
    TRANSITION_MATRIX: np.ndarray = np.array(
        [
            [0.91, 0.025, 0.020, 0.015, 0.020, 0.010],  # 0: UNCONSTRAINED
            [0.14, 0.740, 0.050, 0.030, 0.025, 0.015],  # 1: REL_LOC
            [0.12, 0.050, 0.730, 0.040, 0.040, 0.020],  # 2: REL_SIS
            [0.16, 0.040, 0.040, 0.700, 0.040, 0.020],  # 3: CNF
            [0.15, 0.030, 0.040, 0.030, 0.720, 0.030],  # 4: ENE
            [0.18, 0.030, 0.030, 0.030, 0.030, 0.700],  # 5: PAR
        ],
        dtype=np.float64,
    )

    def __init__(self, seed: int = SEED) -> None:
        self.rng = np.random.default_rng(seed)

    def generate(
        self,
        output_dir: Path,
        dataset: str = "both",
        days: int = 90,
        start_date: dt.datetime = dt.datetime(2026, 7, 1, 0, 0, 0),
    ) -> List[Path]:
        """
        Generate 90 days (4,320 semi-hourly steps per plant) split into 3 monthly
        files exercising ONS schema evolution v1.0 -> v1.1 -> v1.2 -> v1.4 -> v1.5.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        total_steps = days * 48
        timestamps = [start_date + dt.timedelta(minutes=30 * i) for i in range(total_steps)]
        months = sorted({f"{ts.year:04d}-{ts.month:02d}" for ts in timestamps})

        # Assign schema versions & file formats across the 3 generated months so
        # every historical ONS schema evolution path is tested end-to-end.
        # Month 0: EOL = v1.0 CSV (';'), UFV = v1.1 CSV (',')
        # Month 1: EOL = v1.2 Parquet,  UFV = v1.4 Parquet
        # Month 2+: EOL = v1.5 Parquet, UFV = v1.5 Parquet (with selective NaN GNRa)
        version_plan: Dict[Tuple[str, int], Tuple[str, str, str]] = {
            ("EOL", 0): ("v1.0", "csv", ";"),
            ("UFV", 0): ("v1.1", "csv", ","),
            ("EOL", 1): ("v1.2", "parquet", ""),
            ("UFV", 1): ("v1.4", "parquet", ""),
        }

        wanted_sources = (
            {"EOL", "UFV"}
            if dataset == "both"
            else {"EOL"} if dataset == "eolica" else {"UFV"}
        )
        plants = [p for p in self.PLANTS if p["source_type"] in wanted_sources]

        # Pre-simulate continuous 90-day series per plant so cross-month streams
        # remain coherent while using deterministic id_ons matching v1.0 fallback.
        month_buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

        for plant in plants:
            src = plant["source_type"]
            cap = float(plant["capacity_mw"])
            id_ons_canonical = deterministic_plant_slug(
                plant["id_estado"], plant["nom_usina"]
            )
            regime = 0
            wind_ar = 0.55

            for step_idx, ts in enumerate(timestamps):
                ym = f"{ts.year:04d}-{ts.month:02d}"
                month_idx = months.index(ym)
                schema_ver, _, _ = version_plan.get(
                    (src, month_idx), ("v1.5", "parquet", "")
                )

                # Regime Markov step; disallow PAR in v1.0/v1.1 (introduced in v1.2)
                probs = self.TRANSITION_MATRIX[regime].copy()
                if schema_ver in ("v1.0", "v1.1"):
                    probs[5] = 0.0
                    probs /= probs.sum()
                regime = int(self.rng.choice(NUM_REGIMES, p=probs))

                slot = ts.hour * 2 + (ts.minute // 30)
                doy = ts.timetuple().tm_yday

                # Realistic physical availability & unconstrained reference generation
                avail_factor = float(
                    np.clip(0.95 + 0.03 * math.sin(2.0 * math.pi * step_idx / 480.0)
                            + self.rng.normal(0.0, 0.015), 0.72, 1.0)
                )
                val_disp = np.float32(cap * avail_factor)

                if src == "EOL":
                    # Trade-wind diurnal + synoptic AR(1)
                    diurnal = 0.58 + 0.22 * math.sin(2.0 * math.pi * (slot - 30) / 48.0)
                    seasonal = 0.08 * math.cos(2.0 * math.pi * (doy - 210) / 365.25)
                    wind_ar = 0.90 * wind_ar + 0.10 * (diurnal + seasonal) + float(
                        self.rng.normal(0.0, 0.045)
                    )
                    cf = float(np.clip(wind_ar, 0.04, 0.98))
                else:
                    # Solar clear-sky bell curve (06:00 - 18:00) + cloud noise
                    hour_frac = slot / 2.0
                    if 6.0 <= hour_frac <= 18.0:
                        sun_elev = math.sin(math.pi * (hour_frac - 6.0) / 12.0)
                        cloud = float(np.clip(1.0 - abs(self.rng.normal(0.0, 0.14)), 0.25, 1.0))
                        cf = float(np.clip(0.92 * (sun_elev ** 1.15) * cloud, 0.0, 0.96))
                    else:
                        cf = 0.0

                val_ref = np.float32(min(float(val_disp), cap * cf))

                # Apply ONS Constrained-off domain semantics strictly:
                # NULL val_geracaolimitada => NO restriction; 0.0 => full shutdown!
                cod_razao: Optional[str]
                cod_origem: Optional[str]
                val_lim: Optional[float]
                val_ger: float
                dsc_restr = ""
                min_rel, min_cnf, min_ene, min_tot = 0, 0, 0, 0

                if regime == 0 or float(val_ref) < 0.25:
                    # Unconstrained interval (or nighttime solar with no generation)
                    if regime != 0 and float(val_ref) < 0.25:
                        # Keep occasional nighttime zero-shutdown order on EOL/UFV
                        if self.rng.random() < 0.15:
                            cod_razao, cod_origem = self._regime_to_codes(regime)
                            val_lim = 0.0
                            val_ger = 0.0
                            min_tot = 30
                        else:
                            regime = 0
                            cod_razao, cod_origem = None, None
                            val_lim = None
                            val_ger = float(val_ref)
                    else:
                        cod_razao, cod_origem = None, None
                        val_lim = None
                        val_ger = float(
                            np.clip(float(val_ref) * (1.0 + self.rng.normal(0.0, 0.01)), 0.0, float(val_disp))
                        )
                else:
                    cod_razao, cod_origem = self._regime_to_codes(regime)
                    # 12% of restricted intervals are explicit 0.0 MW full shutdowns
                    if self.rng.random() < 0.12:
                        val_lim = 0.0
                        val_ger = 0.0
                        dsc_restr = f"ZERO_INJECTION_ORDER_{cod_razao}"
                        min_tot = 30
                    else:
                        cut_frac = float(self.rng.uniform(0.20, 0.80))
                        val_lim = round(max(0.1, float(val_ref) * (1.0 - cut_frac)), 3)
                        val_ger = round(min(float(val_ref), val_lim * float(self.rng.uniform(0.95, 1.02))), 3)
                        dsc_restr = f"CURTAILMENT_{cod_razao}_{cod_origem}"
                        min_tot = int(self.rng.choice([15, 20, 30]))

                    if cod_razao == "REL":
                        min_rel = min_tot
                    elif cod_razao == "CNF":
                        min_cnf = min_tot
                    elif cod_razao == "ENE":
                        min_ene = min_tot

                val_ref_final = float(val_ref) if cod_razao == "REL" else float(val_ref) * 0.995
                # True GNRa in v1.5; inject 5% NaN in v1.5 to verify NaN backfill
                true_gnra = (
                    max(0.0, float(val_ref) - val_ger)
                    if (val_lim is not None or cod_razao is not None)
                    else 0.0
                )
                gnra_v15: Optional[float] = (
                    None if (schema_ver == "v1.5" and self.rng.random() < 0.05) else round(true_gnra, 4)
                )

                row: Dict[str, Any] = {
                    "id_subsistema": plant["id_subsistema"],
                    "id_estado": plant["id_estado"],
                    "nom_usina": plant["nom_usina"],
                    "din_instante": ts,
                    "val_geracao": np.float32(val_ger),
                    "val_geracaolimitada": None if val_lim is None else np.float32(val_lim),
                    "val_disponibilidade": val_disp,
                    "val_geracaoreferencia": val_ref,
                    "val_geracaoreferenciafinal": np.float32(val_ref_final),
                    "cod_razaorestricao": cod_razao,
                    "cod_origemrestricao": cod_origem,
                    # v1.1+
                    "id_ons": id_ons_canonical,
                    "ceg": plant["ceg"],
                    # v1.4+
                    "dsc_restricao": dsc_restr,
                    # v1.5
                    "id_pontoconexao": plant["id_pontoconexao"],
                    "nom_pontoconexao": plant["nom_pontoconexao"],
                    "nom_agenteoperador": plant["nom_agenteoperador"],
                    "val_geracaonaorealizadaapurada": (
                        None if gnra_v15 is None else np.float32(gnra_v15)
                    ),
                    "num_minutos_rel": np.int16(min_rel),
                    "num_minutos_cnf": np.int16(min_cnf),
                    "num_minutos_ene": np.int16(min_ene),
                    "num_minutos_restricao": np.int16(min_tot),
                }
                month_buckets.setdefault((src, ym), []).append(row)

        written_files: List[Path] = []
        for (src, ym), rows in sorted(month_buckets.items()):
            month_idx = months.index(ym)
            schema_ver, fmt, delim = version_plan.get(
                (src, month_idx), ("v1.5", "parquet", "")
            )
            prefix = (
                ONS_DATASETS["eolica"]["file_prefix"]
                if src == "EOL"
                else ONS_DATASETS["fotovoltaica"]["file_prefix"]
            )
            cols = self._columns_for_version(schema_ver)
            out_path = output_dir / f"{prefix}-{ym}.{fmt}"

            if fmt == "csv":
                self._write_csv(out_path, rows, cols, delimiter=delim)
            else:
                self._write_parquet(out_path, rows, cols)
            written_files.append(out_path)

        return written_files

    @staticmethod
    def _regime_to_codes(regime: int) -> Tuple[Optional[str], Optional[str]]:
        if regime == 1:
            return "REL", "LOC"
        if regime == 2:
            return "REL", "SIS"
        if regime == 3:
            return "CNF", "SIS"
        if regime == 4:
            return "ENE", "SIS"
        if regime == 5:
            return "PAR", "LOC"
        return None, None

    @staticmethod
    def _columns_for_version(version: str) -> List[str]:
        cols = list(CORE_V10_COLUMNS)
        if version in ("v1.1", "v1.2", "v1.4", "v1.5"):
            cols.extend(V11_ADDED_COLUMNS)
        if version in ("v1.4", "v1.5"):
            cols.extend(V14_ADDED_COLUMNS)
        if version == "v1.5":
            cols.extend(V15_ADDED_COLUMNS)
        return cols

    @staticmethod
    def _write_csv(
        path: Path, rows: List[Dict[str, Any]], cols: List[str], delimiter: str
    ) -> None:
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, delimiter=delimiter)
            writer.writerow(cols)
            for row in rows:
                out_row = []
                for col in cols:
                    val = row[col]
                    if val is None:
                        out_row.append("")
                    elif isinstance(val, dt.datetime):
                        out_row.append(val.strftime("%Y-%m-%d %H:%M:%S"))
                    elif isinstance(val, (np.floating, float)):
                        out_row.append(f"{float(val):.4f}")
                    else:
                        out_row.append(str(val))
                writer.writerow(out_row)

    @staticmethod
    def _write_parquet(
        path: Path, rows: List[Dict[str, Any]], cols: List[str]
    ) -> None:
        type_map: Dict[str, pa.DataType] = {
            "id_subsistema": pa.string(),
            "id_estado": pa.string(),
            "nom_usina": pa.string(),
            "din_instante": pa.timestamp("us"),
            "val_geracao": pa.float32(),
            "val_geracaolimitada": pa.float32(),
            "val_disponibilidade": pa.float32(),
            "val_geracaoreferencia": pa.float32(),
            "val_geracaoreferenciafinal": pa.float32(),
            "cod_razaorestricao": pa.string(),
            "cod_origemrestricao": pa.string(),
            "id_ons": pa.string(),
            "ceg": pa.string(),
            "dsc_restricao": pa.string(),
            "id_pontoconexao": pa.string(),
            "nom_pontoconexao": pa.string(),
            "nom_agenteoperador": pa.string(),
            "val_geracaonaorealizadaapurada": pa.float32(),
            "num_minutos_rel": pa.int16(),
            "num_minutos_cnf": pa.int16(),
            "num_minutos_ene": pa.int16(),
            "num_minutos_restricao": pa.int16(),
        }
        arrays = [
            pa.array(
                [
                    None
                    if row[col] is None
                    else (
                        float(row[col])
                        if pa.types.is_floating(type_map[col])
                        else int(row[col])
                        if pa.types.is_integer(type_map[col])
                        else row[col]
                    )
                    for row in rows
                ],
                type=type_map[col],
            )
            for col in cols
        ]
        table = pa.Table.from_arrays(arrays, names=cols)
        pq.write_table(table, path, compression="zstd")


# ---------------------------------------------------------------------------
# Component 2: Out-Of-Core Reconciler (DuckDB + PyArrow Partitioned Store)
# ---------------------------------------------------------------------------


@dataclass
class ReconciliationReport:
    unified_store_path: Path
    view_path: Path
    granularity: str
    input_files_sha256: Dict[str, str] = field(default_factory=dict)
    output_files_sha256: Dict[str, str] = field(default_factory=dict)
    schema_versions_detected: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    missing_data_counts: Dict[str, int] = field(default_factory=dict)
    total_reconciled_rows: int = 0
    total_view_rows: int = 0
    total_entities: int = 0
    cohort_selection_cutoff_utc: Optional[str] = None
    cohort_selection_calibration_fraction: Optional[float] = None
    calibration_end_utc: Optional[str] = None
    purged_embargo_start_utc: Optional[str] = None
    eval_start_utc: Optional[str] = None
    selected_entities: List[str] = field(default_factory=list)


class OutOfCoreReconciler:
    """
    Reconciles ONS monthly CSV/Parquet files (v1.0–v1.5) out-of-core using
    memory-capped DuckDB + disk spilling and writes a partitioned Apache Parquet
    store sorted strictly by (id_ons, din_instante) with float32/int16/dictionary
    types, plus optional plant (Top-N) or state aggregated views.
    """

    def __init__(
        self,
        raw_dir: Path,
        processed_dir: Path,
        logger: logging.Logger,
        memory_monitor: MemoryMonitor,
        duckdb_memory_limit: str = DUCKDB_MEMORY_LIMIT,
    ) -> None:
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        self.memory_monitor = memory_monitor
        self.duckdb_memory_limit = duckdb_memory_limit

    def _discover_local_files(
        self,
        dataset: str,
        start_ym: Optional[str],
        end_ym: Optional[str],
    ) -> List[Tuple[Path, str]]:
        """Locate local .parquet and .csv ONS monthly files matching filters."""
        if not self.raw_dir.exists():
            return []
        start_t = parse_ym(start_ym) if start_ym else None
        end_t = parse_ym(end_ym) if end_ym else None

        found: List[Tuple[Path, str]] = []
        for path in sorted(self.raw_dir.iterdir()):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext not in (".parquet", ".csv"):
                continue

            name_lower = path.name.lower()
            if "eol" in name_lower:
                src_type = "EOL"
            elif "foto" in name_lower or "ufv" in name_lower or "solar" in name_lower:
                src_type = "UFV"
            else:
                src_type = "EOL"

            if dataset == "eolica" and src_type != "EOL":
                continue
            if dataset == "fotovoltaica" and src_type != "UFV":
                continue

            ym = extract_ym_from_text(path.name)
            if ym is not None and start_t is not None and end_t is not None:
                ym_t = parse_ym(ym)
                if not (start_t <= ym_t <= end_t):
                    continue

            found.append((path, src_type))
        return found

    @staticmethod
    def _inspect_csv_format(path: Path) -> Tuple[str, str]:
        """Detect CSV delimiter (';' vs ',') and decimal separator ('.' vs ',')."""
        with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
            header = fh.readline()
            sample_lines = [fh.readline() for _ in range(10)]

        delim = ";" if header.count(";") >= header.count(",") else ","
        decimal_sep = "."
        if delim == ";":
            comma_dec_hits = 0
            dot_dec_hits = 0
            for line in sample_lines:
                if not line:
                    continue
                for token in line.strip().split(";"):
                    token = token.strip().strip('"')
                    if re.fullmatch(r"-?\d+,\d+", token):
                        comma_dec_hits += 1
                    elif re.fullmatch(r"-?\d+\.\d+", token):
                        dot_dec_hits += 1
            if comma_dec_hits > dot_dec_hits:
                decimal_sep = ","
        return delim, decimal_sep

    @staticmethod
    def _infer_schema_version(lower_cols: set[str], has_par: bool) -> Tuple[str, int, List[str]]:
        missing_v15 = [
            c
            for c in (*V11_ADDED_COLUMNS, *V14_ADDED_COLUMNS, *V15_ADDED_COLUMNS)
            if c not in lower_cols
        ]
        if "val_geracaonaorealizadaapurada" in lower_cols or "id_pontoconexao" in lower_cols:
            return "v1.5", 5, missing_v15
        if "dsc_restricao" in lower_cols:
            return "v1.4", 4, missing_v15
        if "id_ons" in lower_cols or "ceg" in lower_cols:
            if has_par:
                return "v1.2", 3, missing_v15
            return "v1.1", 2, missing_v15
        return "v1.0", 1, missing_v15

    @staticmethod
    def _sql_quote_ident(ident: str) -> str:
        return '"' + ident.replace('"', '""') + '"'

    @staticmethod
    def _sql_quote_str(val: str) -> str:
        return "'" + val.replace("'", "''") + "'"

    def _build_reader_expr(self, path: Path) -> Tuple[str, Dict[str, str]]:
        """Build DuckDB FROM table function expression and inspect raw columns."""
        posix_path = path.resolve().as_posix()
        quoted_path = self._sql_quote_str(posix_path)
        if path.suffix.lower() == ".parquet":
            reader_expr = f"read_parquet({quoted_path})"
        else:
            delim, dec = self._inspect_csv_format(path)
            reader_expr = (
                f"read_csv({quoted_path}, "
                f"delim={self._sql_quote_str(delim)}, "
                f"header=true, "
                f"all_varchar=true, "
                f"ignore_errors=false, "
                f"null_padding=true)"
            )
            # Store decimal separator via helper attribute on return dict
            return reader_expr, {"__decimal_sep__": dec, "__is_csv__": "1"}
        return reader_expr, {"__decimal_sep__": ".", "__is_csv__": "0"}

    def _build_file_select_sql(
        self,
        con: duckdb.DuckDBPyConnection,
        path: Path,
        source_type: str,
        file_idx: int,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Inspect a single raw CSV/Parquet file and construct a strictly typed,
        schema-reconciled DuckDB SELECT query implementing ONS v1.0–v1.5 rules.
        """
        reader_expr, meta = self._build_reader_expr(path)
        is_csv = meta["__is_csv__"] == "1"
        dec_sep = meta["__decimal_sep__"]

        desc_rows = con.execute(f"DESCRIBE SELECT * FROM {reader_expr}").fetchall()
        col_map: Dict[str, str] = {}
        for row in desc_rows:
            raw_name = str(row[0])
            norm_name = raw_name.lstrip("\ufeff").strip().lower()
            col_map[norm_name] = raw_name

        def has_col(name: str) -> bool:
            return name in col_map

        def raw_ref(name: str) -> str:
            return self._sql_quote_ident(col_map[name])

        def clean_str_expr(name: str, default_sql: str = "NULL") -> str:
            if not has_col(name):
                return default_sql
            ref = f"TRIM(CAST({raw_ref(name)} AS VARCHAR))"
            return (
                f"CASE WHEN {ref} IS NULL OR {ref} IN ('', 'NULL', 'null', 'None', 'NONE', 'NaN', 'nan', 'NA') "
                f"THEN {default_sql} ELSE {ref} END"
            )

        def float32_expr(name: str, nullable: bool = True) -> str:
            if not has_col(name):
                return "CAST(NULL AS FLOAT)" if nullable else "CAST(0.0 AS FLOAT)"
            if is_csv:
                txt = clean_str_expr(name, "NULL")
                if dec_sep == ",":
                    txt = f"REPLACE({txt}, ',', '.')"
                casted = f"TRY_CAST({txt} AS FLOAT)"
            else:
                casted = f"TRY_CAST({raw_ref(name)} AS FLOAT)"
            # Note: use positive `isfinite(...)` guard (not `isnan(...)`) to
            # avoid DuckDB 2.0 Parquet min/max stats folding on non-null NaN columns.
            cleaned = (
                f"CASE WHEN isfinite({casted}) THEN {casted} ELSE CAST(NULL AS FLOAT) END"
            )
            if nullable:
                return cleaned
            return f"COALESCE({cleaned}, CAST(0.0 AS FLOAT))"

        def int16_expr(name: str) -> str:
            if not has_col(name):
                return "CAST(0 AS SMALLINT)"
            if is_csv:
                txt = clean_str_expr(name, "NULL")
                if dec_sep == ",":
                    txt = f"REPLACE({txt}, ',', '.')"
                casted = f"TRY_CAST(ROUND(TRY_CAST({txt} AS DOUBLE)) AS SMALLINT)"
            else:
                casted = f"TRY_CAST({raw_ref(name)} AS SMALLINT)"
            return f"COALESCE({casted}, CAST(0 AS SMALLINT))"

        def ts_expr() -> str:
            if not has_col("din_instante"):
                raise ValueError(f"Missing required column 'din_instante' in {path}")
            if is_csv:
                return f"TRY_CAST({clean_str_expr('din_instante', 'NULL')} AS TIMESTAMP)"
            return f"TRY_CAST({raw_ref('din_instante')} AS TIMESTAMP)"

        # Check if PAR appears in cod_razaorestricao for accurate v1.1 vs v1.2 tagging
        has_par = False
        if has_col("cod_razaorestricao"):
            par_cnt = con.execute(
                f"SELECT COUNT(*) FROM {reader_expr} "
                f"WHERE UPPER(TRIM(CAST({raw_ref('cod_razaorestricao')} AS VARCHAR))) = 'PAR' LIMIT 1"
            ).fetchone()
            has_par = bool(par_cnt and par_cnt[0] > 0)

        schema_ver, schema_rank, backfilled_cols = self._infer_schema_version(
            set(col_map.keys()), has_par
        )

        # Deterministic id_ons and ceg fallback expressions (byte-identical to Python)
        est_expr = f"UPPER(COALESCE({clean_str_expr('id_estado', 'NULL')}, 'UNK'))"
        sub_expr = f"UPPER(COALESCE({clean_str_expr('id_subsistema', 'NULL')}, 'UNK'))"
        usina_expr = f"COALESCE({clean_str_expr('nom_usina', 'NULL')}, 'UNK')"
        raw_key_expr = f"({est_expr} || '_' || UPPER({usina_expr}))"
        slug_part = (
            f"TRIM(BOTH '_' FROM SUBSTR(REGEXP_REPLACE({raw_key_expr}, '[^A-Z0-9]+', '_', 'g'), 1, 24))"
        )
        fallback_id_ons = (
            f"CASE WHEN {slug_part} = '' THEN 'UNK_' || SUBSTR(md5({raw_key_expr}), 1, 8) "
            f"ELSE {slug_part} || '_' || SUBSTR(md5({raw_key_expr}), 1, 8) END"
        )
        fallback_ceg = f"'SYN_CEG_' || UPPER(SUBSTR(md5({raw_key_expr}), 1, 12))"

        id_ons_expr = f"COALESCE({clean_str_expr('id_ons', 'NULL')}, {fallback_id_ons})"
        ceg_expr = f"COALESCE({clean_str_expr('ceg', 'NULL')}, {fallback_ceg})"

        razao_expr = f"UPPER({clean_str_expr('cod_razaorestricao', 'NULL')})"
        origem_expr = f"UPPER({clean_str_expr('cod_origemrestricao', 'NULL')})"

        val_ger_expr = float32_expr("val_geracao", nullable=False)
        # CRITICAL DOMAIN RULE: preserve NULL vs 0.0 for val_geracaolimitada!
        val_lim_expr = float32_expr("val_geracaolimitada", nullable=True)
        val_disp_expr = float32_expr("val_disponibilidade", nullable=False)
        val_ref_expr = float32_expr("val_geracaoreferencia", nullable=False)
        val_reffinal_expr = float32_expr("val_geracaoreferenciafinal", nullable=False)
        raw_gnra_expr = float32_expr("val_geracaonaorealizadaapurada", nullable=True)

        # CRITICAL BACKFILL RULE FOR GNRa:
        # When missing (pre-Sep 2026) or NULL/NaN:
        #   max(0.0, val_geracaoreferencia - val_geracao)
        #   ONLY if (val_geracaolimitada IS NOT NULL OR cod_razaorestricao IS NOT NULL),
        #   else 0.0.
        base_cte = f"""
        SELECT
            {sub_expr} AS id_subsistema,
            {est_expr} AS id_estado,
            {id_ons_expr} AS id_ons,
            {ceg_expr} AS ceg,
            {usina_expr} AS nom_usina,
            {self._sql_quote_str(source_type)} AS source_type,
            {ts_expr()} AS din_instante,
            {val_ger_expr} AS val_geracao,
            {val_lim_expr} AS val_geracaolimitada,
            {val_disp_expr} AS val_disponibilidade,
            {val_ref_expr} AS val_geracaoreferencia,
            {val_reffinal_expr} AS val_geracaoreferenciafinal,
            {raw_gnra_expr} AS raw_gnra,
            {razao_expr} AS cod_razaorestricao,
            {origem_expr} AS cod_origemrestricao,
            COALESCE({clean_str_expr('dsc_restricao', 'NULL')}, '') AS dsc_restricao,
            COALESCE({clean_str_expr('id_pontoconexao', 'NULL')}, '') AS id_pontoconexao,
            COALESCE({clean_str_expr('nom_pontoconexao', 'NULL')}, '') AS nom_pontoconexao,
            COALESCE({clean_str_expr('nom_agenteoperador', 'NULL')}, '') AS nom_agenteoperador,
            {int16_expr('num_minutos_rel')} AS num_minutos_rel,
            {int16_expr('num_minutos_cnf')} AS num_minutos_cnf,
            {int16_expr('num_minutos_ene')} AS num_minutos_ene,
            {int16_expr('num_minutos_restricao')} AS num_minutos_restricao,
            CAST({schema_rank} AS TINYINT) AS _schema_rank,
            CAST({file_idx} AS INTEGER) AS _file_idx
        FROM {reader_expr}
        WHERE {ts_expr()} IS NOT NULL
        """

        select_sql = f"""
        SELECT
            id_subsistema,
            id_estado,
            id_ons,
            ceg,
            nom_usina,
            source_type,
            din_instante,
            val_geracao,
            val_geracaolimitada,
            val_disponibilidade,
            val_geracaoreferencia,
            val_geracaoreferenciafinal,
            CASE
                WHEN raw_gnra IS NOT NULL THEN GREATEST(CAST(0.0 AS FLOAT), raw_gnra)
                WHEN (val_geracaolimitada IS NOT NULL) OR (cod_razaorestricao IS NOT NULL)
                    THEN GREATEST(CAST(0.0 AS FLOAT), val_geracaoreferencia - val_geracao)
                ELSE CAST(0.0 AS FLOAT)
            END AS val_geracaonaorealizadaapurada,
            cod_razaorestricao,
            cod_origemrestricao,
            dsc_restricao,
            id_pontoconexao,
            nom_pontoconexao,
            nom_agenteoperador,
            num_minutos_rel,
            num_minutos_cnf,
            num_minutos_ene,
            num_minutos_restricao,
            CAST(
                CASE
                    WHEN cod_razaorestricao = 'REL' AND cod_origemrestricao = 'LOC' THEN 1
                    WHEN cod_razaorestricao = 'REL' THEN 2
                    WHEN cod_razaorestricao = 'CNF' THEN 3
                    WHEN cod_razaorestricao = 'ENE' THEN 4
                    WHEN cod_razaorestricao = 'PAR' THEN 5
                    ELSE 0
                END AS TINYINT
            ) AS regime_id,
            CAST(raw_gnra IS NULL AS BOOLEAN) AS gnra_backfilled,
            _schema_rank,
            _file_idx
        FROM ({base_cte}) AS _norm
        """

        info = {
            "schema_version": schema_ver,
            "source_type": source_type,
            "format": path.suffix.lower().lstrip("."),
            "raw_columns": sorted(col_map.keys()),
            "backfilled_columns": backfilled_cols,
        }
        return select_sql, info

    @staticmethod
    def _stream_arrow_batches(
        con: duckdb.DuckDBPyConnection, sql: str, batch_size: int
    ) -> pa.RecordBatchReader:
        """Zero-copy Arrow RecordBatchReader compatible across DuckDB 1.x and 2.x."""
        rel = con.sql(sql)
        if hasattr(rel, "to_arrow_reader"):
            return rel.to_arrow_reader(batch_size=batch_size)
        if hasattr(rel, "fetch_arrow_reader"):
            return rel.fetch_arrow_reader(batch_size)
        return con.execute(sql).fetch_record_batch(batch_size)

    @staticmethod
    def _cast_batch_to_schema(batch: pa.RecordBatch, schema: pa.Schema) -> pa.RecordBatch:
        """Cast a DuckDB RecordBatch strictly into target PyArrow float32/int16/dict schema."""
        arrays: List[pa.Array] = []
        for field_def in schema:
            col = batch.column(field_def.name)
            if col.type == field_def.type:
                arrays.append(col)
            elif pa.types.is_dictionary(field_def.type):
                str_col = col.cast(pa.string()) if col.type != pa.string() else col
                arrays.append(str_col.dictionary_encode().cast(field_def.type))
            else:
                arrays.append(col.cast(field_def.type))
        return pa.RecordBatch.from_arrays(arrays, schema=schema)

    def reconcile(
        self,
        dataset: str = "both",
        start_ym: Optional[str] = None,
        end_ym: Optional[str] = None,
        granularity: str = "plant",
        top_n: int = 20,
        calibration_fraction: float = 0.30,
        warmup_steps: int = 1,
        horizon_steps: int = 6,
        slot_seconds: int = 1800,
    ) -> ReconciliationReport:
        """
        Reconcile all matching raw ONS files into:
          1. Partitioned Apache Parquet store:
             `./data/processed/ons_curtailment_unified.parquet/` (partitioned by `id_subsistema`,
             strictly sorted by `(id_ons, din_instante)`).
          2. Aggregated view at chosen granularity (`plant` Top-N or `state`):
             `./data/processed/ons_view_{granularity}.parquet`.
        """
        files = self._discover_local_files(dataset, start_ym, end_ym)
        if not files:
            raise FileNotFoundError(
                f"No ONS .parquet or .csv files found in {self.raw_dir} "
                f"(dataset={dataset}, start_ym={start_ym}, end_ym={end_ym})"
            )

        unified_dir = self.processed_dir / "ons_curtailment_unified.parquet"
        view_path = self.processed_dir / f"ons_view_{granularity}.parquet"
        report = ReconciliationReport(
            unified_store_path=unified_dir,
            view_path=view_path,
            granularity=granularity,
        )

        # Hash input files in O(1) RAM
        for path, _ in files:
            report.input_files_sha256[str(path)] = compute_file_sha256(path)

        spill_dir = Path(tempfile.mkdtemp(prefix="f3_edge_duckdb_"))
        con: Optional[duckdb.DuckDBPyConnection] = None
        try:
            con = duckdb.connect(database=":memory:")
            con.execute(f"SET memory_limit={self._sql_quote_str(self.duckdb_memory_limit)}")
            con.execute(f"SET temp_directory={self._sql_quote_str(spill_dir.as_posix())}")
            con.execute(f"SET threads={DUCKDB_THREADS}")
            con.execute("SET preserve_insertion_order=false")

            select_clauses: List[str] = []
            for idx, (path, src_type) in enumerate(files):
                sql_part, info = self._build_file_select_sql(con, path, src_type, idx)
                select_clauses.append(sql_part)
                report.schema_versions_detected[path.name] = info

            union_sql = "\nUNION ALL\n".join(select_clauses)
            con.execute(
                f"""
                CREATE TEMP VIEW v_reconciled AS
                SELECT
                    id_subsistema, id_estado, id_ons, ceg, nom_usina, source_type,
                    din_instante, val_geracao, val_geracaolimitada, val_disponibilidade,
                    val_geracaoreferencia, val_geracaoreferenciafinal,
                    val_geracaonaorealizadaapurada, cod_razaorestricao,
                    cod_origemrestricao, dsc_restricao, id_pontoconexao,
                    nom_pontoconexao, nom_agenteoperador, num_minutos_rel,
                    num_minutos_cnf, num_minutos_ene, num_minutos_restricao,
                    regime_id, gnra_backfilled
                FROM ({union_sql}) AS _u
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY id_ons, din_instante
                    ORDER BY _schema_rank DESC, _file_idx DESC
                ) = 1
                """
            )
            self.memory_monitor.assert_within_budget("reconcile_plan")

            # Compute missing data audit telemetry directly in DuckDB (out-of-core)
            missing_row = con.execute(
                """
                SELECT
                    COUNT(*) AS total_rows,
                    SUM(CASE WHEN val_geracaolimitada IS NULL THEN 1 ELSE 0 END) AS limit_null_unconstrained,
                    SUM(CASE WHEN val_geracaolimitada = 0.0 THEN 1 ELSE 0 END) AS limit_zero_shutdown,
                    SUM(CASE WHEN cod_razaorestricao IS NULL THEN 1 ELSE 0 END) AS razao_null,
                    SUM(CASE WHEN cod_origemrestricao IS NULL THEN 1 ELSE 0 END) AS origem_null,
                    SUM(CASE WHEN dsc_restricao = '' THEN 1 ELSE 0 END) AS dsc_empty,
                    SUM(CASE WHEN gnra_backfilled THEN 1 ELSE 0 END) AS gnra_backfilled_rows
                FROM v_reconciled
                """
            ).fetchone()
            assert missing_row is not None
            report.total_reconciled_rows = int(missing_row[0])
            report.missing_data_counts = {
                "val_geracaolimitada_null_unconstrained": int(missing_row[1]),
                "val_geracaolimitada_zero_shutdown": int(missing_row[2]),
                "cod_razaorestricao_null": int(missing_row[3]),
                "cod_origemrestricao_null": int(missing_row[4]),
                "dsc_restricao_empty": int(missing_row[5]),
                "val_geracaonaorealizadaapurada_backfilled": int(missing_row[6]),
            }

            # Prepare partitioned Parquet store directory (partitioned by id_subsistema)
            if unified_dir.exists():
                if unified_dir.is_dir():
                    shutil.rmtree(unified_dir)
                else:
                    unified_dir.unlink()
            unified_dir.mkdir(parents=True, exist_ok=True)

            subsystems = [
                str(r[0])
                for r in con.execute(
                    "SELECT DISTINCT id_subsistema FROM v_reconciled ORDER BY id_subsistema"
                ).fetchall()
            ]

            for sub in subsystems:
                part_dir = unified_dir / f"id_subsistema={sub}"
                part_dir.mkdir(parents=True, exist_ok=True)
                part_file = part_dir / "part-00000.parquet"
                reader = self._stream_arrow_batches(
                    con,
                    f"""
                    SELECT *
                    FROM v_reconciled
                    WHERE id_subsistema = {self._sql_quote_str(sub)}
                    ORDER BY id_ons ASC, din_instante ASC
                    """,
                    ARROW_BATCH_ROWS,
                )

                with pq.ParquetWriter(
                    part_file,
                    schema=UNIFIED_ARROW_SCHEMA,
                    compression="zstd",
                    use_dictionary=True,
                ) as writer:
                    for batch in reader:
                        if batch.num_rows == 0:
                            continue
                        cast_batch = self._cast_batch_to_schema(batch, UNIFIED_ARROW_SCHEMA)
                        writer.write_batch(cast_batch, row_group_size=PARQUET_ROW_GROUP_SIZE)
                report.output_files_sha256[str(part_file)] = compute_file_sha256(part_file)
                self.memory_monitor.assert_within_budget("reconcile_write_unified")

            # Build aggregated view directly from the unified Parquet store (fast & bounded RAM)
            unified_glob = (unified_dir / "**" / "*.parquet").as_posix()
            if granularity == "plant":
                # RC-01: Unified temporal cutoff matching the exact feature-valid
                # timestamp range (after warmup & horizon tail trim) and H-step
                # purged embargo used by f3_edge_metabolic_runner.py.
                cal_frac = float(min(1.0, max(0.01, calibration_fraction)))
                distinct_ts_rows = con.execute(
                    f"""
                    SELECT DISTINCT din_instante
                    FROM read_parquet({self._sql_quote_str(unified_glob)}, hive_partitioning=true)
                    ORDER BY din_instante ASC
                    """
                ).fetchall()
                assert distinct_ts_rows and distinct_ts_rows[0][0] is not None
                distinct_ts = [r[0] for r in distinct_ts_rows]

                if len(distinct_ts) > int(warmup_steps) + int(horizon_steps) + 1:
                    min_valid_ts = distinct_ts[int(warmup_steps)]
                    max_valid_ts = distinct_ts[-1 - int(horizon_steps)]
                    span_sec = (max_valid_ts - min_valid_ts).total_seconds()
                    eval_offset_slots = int(
                        math.floor((cal_frac * span_sec) / float(max(1, slot_seconds)))
                    )
                    eval_start_ts = min_valid_ts + dt.timedelta(
                        seconds=eval_offset_slots * int(slot_seconds)
                    )
                    embargo_delta = dt.timedelta(
                        seconds=int(horizon_steps) * int(slot_seconds)
                    )
                    cal_end_ts = eval_start_ts - embargo_delta
                    if cal_end_ts < min_valid_ts:
                        cal_end_ts = min_valid_ts
                    embargo_start_ts = cal_end_ts + dt.timedelta(
                        seconds=int(slot_seconds)
                    )
                    cutoff_iso = cal_end_ts.strftime("%Y-%m-%d %H:%M:%S")
                    cal_end_iso = cal_end_ts.strftime("%Y-%m-%d %H:%M:%S")
                    embargo_start_iso = embargo_start_ts.strftime("%Y-%m-%d %H:%M:%S")
                    eval_start_iso = eval_start_ts.strftime("%Y-%m-%d %H:%M:%S")
                    if int(horizon_steps) >= 2 and cal_end_ts + embargo_delta == eval_start_ts:
                        assert (
                            cutoff_iso
                            == cal_end_iso
                            < embargo_start_iso
                            < eval_start_iso
                        ), (
                            "RC-01 unified temporal cutoff ordering violation: "
                            f"cutoff={cutoff_iso}, cal_end={cal_end_iso}, "
                            f"embargo_start={embargo_start_iso}, eval_start={eval_start_iso}"
                        )
                    report.calibration_end_utc = cal_end_iso
                    report.purged_embargo_start_utc = embargo_start_iso
                    report.eval_start_utc = eval_start_iso
                else:
                    idx_fb = max(
                        0,
                        min(
                            len(distinct_ts) - 1,
                            int(math.floor(cal_frac * (len(distinct_ts) - 1))),
                        ),
                    )
                    cutoff_ts = distinct_ts[idx_fb]
                    cutoff_iso = (
                        cutoff_ts.strftime("%Y-%m-%d %H:%M:%S")
                        if isinstance(cutoff_ts, dt.datetime)
                        else str(cutoff_ts)
                    )
                    report.calibration_end_utc = cutoff_iso

                report.cohort_selection_cutoff_utc = cutoff_iso
                report.cohort_selection_calibration_fraction = cal_frac

                view_sql = f"""
                WITH unified AS (
                    SELECT * FROM read_parquet({self._sql_quote_str(unified_glob)}, hive_partitioning=true)
                ),
                top_entities AS (
                    SELECT id_ons
                    FROM unified
                    WHERE din_instante <= TIMESTAMP {self._sql_quote_str(cutoff_iso)}
                    GROUP BY id_ons
                    ORDER BY SUM(CAST(val_geracaonaorealizadaapurada AS DOUBLE) * 0.5) DESC, id_ons ASC
                    LIMIT {int(top_n)}
                )
                SELECT
                    u.id_ons AS entity_id,
                    u.id_subsistema,
                    u.id_estado,
                    u.din_instante,
                    CAST(u.val_geracao AS FLOAT) AS val_geracao,
                    CAST(u.val_geracaolimitada AS FLOAT) AS val_geracaolimitada,
                    CAST(u.val_disponibilidade AS FLOAT) AS val_disponibilidade,
                    CAST(u.val_geracaoreferencia AS FLOAT) AS val_geracaoreferencia,
                    CAST(u.val_geracaoreferenciafinal AS FLOAT) AS val_geracaoreferenciafinal,
                    CAST(u.val_geracaonaorealizadaapurada AS FLOAT) AS val_geracaonaorealizadaapurada,
                    u.cod_razaorestricao,
                    u.cod_origemrestricao,
                    CAST(u.num_minutos_rel AS SMALLINT) AS num_minutos_rel,
                    CAST(u.num_minutos_cnf AS SMALLINT) AS num_minutos_cnf,
                    CAST(u.num_minutos_ene AS SMALLINT) AS num_minutos_ene,
                    CAST(u.num_minutos_restricao AS SMALLINT) AS num_minutos_restricao,
                    CAST(u.regime_id AS TINYINT) AS regime_id
                FROM unified u
                INNER JOIN top_entities t ON u.id_ons = t.id_ons
                ORDER BY entity_id ASC, u.din_instante ASC
                """
            elif granularity == "state":
                view_sql = f"""
                WITH unified AS (
                    SELECT * FROM read_parquet({self._sql_quote_str(unified_glob)}, hive_partitioning=true)
                ),
                agg AS (
                    SELECT
                        id_subsistema || '_' || id_estado AS entity_id,
                        id_subsistema,
                        id_estado,
                        din_instante,
                        CAST(SUM(val_geracao) AS FLOAT) AS val_geracao,
                        CAST(
                            CASE
                                WHEN COUNT(val_geracaolimitada) > 0 THEN SUM(val_geracaolimitada)
                                ELSE NULL
                            END AS FLOAT
                        ) AS val_geracaolimitada,
                        CAST(SUM(val_disponibilidade) AS FLOAT) AS val_disponibilidade,
                        CAST(SUM(val_geracaoreferencia) AS FLOAT) AS val_geracaoreferencia,
                        CAST(SUM(val_geracaoreferenciafinal) AS FLOAT) AS val_geracaoreferenciafinal,
                        CAST(SUM(val_geracaonaorealizadaapurada) AS FLOAT) AS val_geracaonaorealizadaapurada,
                        CAST(LEAST(32767, MAX(num_minutos_rel)) AS SMALLINT) AS num_minutos_rel,
                        CAST(LEAST(32767, MAX(num_minutos_cnf)) AS SMALLINT) AS num_minutos_cnf,
                        CAST(LEAST(32767, MAX(num_minutos_ene)) AS SMALLINT) AS num_minutos_ene,
                        CAST(LEAST(32767, MAX(num_minutos_restricao)) AS SMALLINT) AS num_minutos_restricao
                    FROM unified
                    GROUP BY id_subsistema, id_estado, din_instante
                ),
                dom_regime AS (
                    SELECT
                        id_subsistema,
                        id_estado,
                        din_instante,
                        cod_razaorestricao,
                        cod_origemrestricao,
                        regime_id
                    FROM (
                        SELECT
                            id_subsistema,
                            id_estado,
                            din_instante,
                            cod_razaorestricao,
                            cod_origemrestricao,
                            regime_id,
                            SUM(CAST(val_geracaonaorealizadaapurada AS DOUBLE)) AS curtailed_mw,
                            COUNT(*) AS plant_cnt
                        FROM unified
                        WHERE regime_id > 0
                        GROUP BY id_subsistema, id_estado, din_instante, cod_razaorestricao, cod_origemrestricao, regime_id
                    ) _r
                    QUALIFY ROW_NUMBER() OVER (
                        PARTITION BY id_subsistema, id_estado, din_instante
                        ORDER BY curtailed_mw DESC, plant_cnt DESC, regime_id ASC
                    ) = 1
                )
                SELECT
                    a.entity_id,
                    a.id_subsistema,
                    a.id_estado,
                    a.din_instante,
                    a.val_geracao,
                    a.val_geracaolimitada,
                    a.val_disponibilidade,
                    a.val_geracaoreferencia,
                    a.val_geracaoreferenciafinal,
                    a.val_geracaonaorealizadaapurada,
                    d.cod_razaorestricao,
                    d.cod_origemrestricao,
                    a.num_minutos_rel,
                    a.num_minutos_cnf,
                    a.num_minutos_ene,
                    a.num_minutos_restricao,
                    CAST(COALESCE(d.regime_id, 0) AS TINYINT) AS regime_id
                FROM agg a
                LEFT JOIN dom_regime d
                    ON a.id_subsistema = d.id_subsistema
                   AND a.id_estado = d.id_estado
                   AND a.din_instante = d.din_instante
                ORDER BY a.entity_id ASC, a.din_instante ASC
                """
            else:
                raise ValueError(f"Unsupported granularity: {granularity}")

            if view_path.exists():
                view_path.unlink()

            view_reader = self._stream_arrow_batches(con, view_sql, ARROW_BATCH_ROWS)
            total_view_rows = 0
            seen_entities: set[str] = set()
            with pq.ParquetWriter(
                view_path,
                schema=VIEW_ARROW_SCHEMA,
                compression="zstd",
                use_dictionary=True,
            ) as writer:
                for batch in view_reader:
                    if batch.num_rows == 0:
                        continue
                    cast_batch = self._cast_batch_to_schema(batch, VIEW_ARROW_SCHEMA)
                    writer.write_batch(cast_batch, row_group_size=PARQUET_ROW_GROUP_SIZE)
                    total_view_rows += cast_batch.num_rows
                    seen_entities.update(
                        str(v) for v in cast_batch.column("entity_id").unique().to_pylist() if v is not None
                    )

            report.total_view_rows = total_view_rows
            report.total_entities = len(seen_entities)
            report.selected_entities = sorted(seen_entities)
            report.output_files_sha256[str(view_path)] = compute_file_sha256(view_path)
            self.memory_monitor.assert_within_budget("reconcile_write_view")
            self.logger.info(
                "Out-of-core reconciliation complete",
                extra={
                    "extra_data": {
                        "reconciled_rows": report.total_reconciled_rows,
                        "view_rows": report.total_view_rows,
                        "entities": report.total_entities,
                        "granularity": granularity,
                    }
                },
            )
            return report
        finally:
            if con is not None:
                con.close()
            shutil.rmtree(spill_dir, ignore_errors=True)
            gc.collect()


# ---------------------------------------------------------------------------
# Component 3: Strictly Causal Prequential Feature Engineer (Zero Leakage)
# ---------------------------------------------------------------------------


def build_feature_arrow_schema(horizon_steps: int) -> pa.Schema:
    target_fields = [
        pa.field("y_curtailment_mw", pa.float32()),
        pa.field("y_curtailment_ratio", pa.float32()),
    ] + [
        pa.field(f"y_curtailment_ratio_t_plus_{h}", pa.float32())
        for h in range(1, horizon_steps + 1)
    ]
    return pa.schema(
        [
            pa.field("step_idx", pa.int32()),
            pa.field("din_instante", pa.timestamp("us")),
            pa.field("entity_id", pa.string()),
            pa.field("x_features", pa.list_(pa.float32(), FEATURE_DIM)),
            *target_fields,
            pa.field("true_gnra_mw_t_plus_1", pa.float32()),
            pa.field("prev_regime_t_minus_1", pa.int8()),
            pa.field("true_regime_t", pa.int8()),
        ]
    )


def get_target_names(horizon_steps: int) -> Tuple[str, ...]:
    return (
        "y_curtailment_mw",
        "y_curtailment_ratio",
        *(f"y_curtailment_ratio_t_plus_{h}" for h in range(1, horizon_steps + 1)),
    )


@dataclass
class FeatureEngineeringReport:
    feature_store_path: Path
    feature_store_sha256: str
    total_timesteps: int
    total_entities: int
    horizon_steps: int
    regime_counts: Dict[str, int]
    regime_transition_matrix: Dict[str, Dict[str, int]]
    total_regime_switches: int
    misaligned_horizon_rows_rejected: int = 0
    total_rows_audited: int = 0
    misaligned_horizon_rows_found: int = 0


def audit_physical_horizon_spacing(
    feature_parquet_path: Path,
    view_parquet_path: Optional[Path] = None,
    slot_seconds: int = 1800,
    horizon_steps: int = 6,
) -> Dict[str, Any]:
    """
    RC-02: Verify via DuckDB SQL window functions (`LEAD(din_instante, h) OVER w`)
    that every emitted row satisfies exact physical horizon timestamp spacing:
        epoch(LEAD(din_instante, h) OVER w) - epoch(din_instante) = h * slot_seconds
    for all h in {1, ..., horizon_steps}.
    When `view_parquet_path` is provided, every emitted feature row (including the
    final H rows of the feature store) is audited against the complete view series.
    """
    con = duckdb.connect(database=":memory:")
    try:
        feat_posix = feature_parquet_path.resolve().as_posix().replace("'", "''")
        if horizon_steps <= 0:
            total_rows = int(
                con.execute(f"SELECT COUNT(*) FROM read_parquet('{feat_posix}')").fetchone()[0]
            )
            return {
                "total_rows_audited": total_rows,
                "exact_aligned_rows": total_rows,
                "misaligned_horizon_rows_found": 0,
                "slot_seconds": int(slot_seconds),
                "horizon_steps": int(horizon_steps),
                "audit_source": "feature_store_horizon_0",
            }

        lead_cols = ",\n               ".join(
            f"epoch(LEAD(din_instante, {h}) OVER w) - epoch(din_instante) AS d{h}"
            for h in range(1, horizon_steps + 1)
        )
        ok_cond = " AND ".join(
            f"v.d{h} = {h * int(slot_seconds)}" for h in range(1, horizon_steps + 1)
        )
        bad_cond = " OR ".join(
            f"(v.d{h} IS NULL OR v.d{h} != {h * int(slot_seconds)})"
            for h in range(1, horizon_steps + 1)
        )

        if view_parquet_path is not None and view_parquet_path.exists():
            view_posix = view_parquet_path.resolve().as_posix().replace("'", "''")
            sql = f"""
            WITH v AS (
                SELECT entity_id, din_instante,
                       {lead_cols}
                FROM read_parquet('{view_posix}')
                WINDOW w AS (PARTITION BY entity_id ORDER BY din_instante)
            )
            SELECT
                COUNT(*) AS total_rows_audited,
                COUNT(*) FILTER (WHERE {ok_cond}) AS exact_aligned_rows,
                COUNT(*) FILTER (WHERE {bad_cond}) AS misaligned_horizon_rows_found
            FROM read_parquet('{feat_posix}') f
            LEFT JOIN v
              ON f.entity_id = v.entity_id AND f.din_instante = v.din_instante
            """
            audit_source = "feature_joined_to_view_duckdb_lead"
        else:
            ok_inner = " AND ".join(
                f"d{h} = {h * int(slot_seconds)}" for h in range(1, horizon_steps + 1)
            )
            bad_inner = " OR ".join(
                f"(d{h} IS NULL OR d{h} != {h * int(slot_seconds)})"
                for h in range(1, horizon_steps + 1)
            )
            sql = f"""
            WITH v AS (
                SELECT entity_id, din_instante,
                       {lead_cols},
                       ROW_NUMBER() OVER (PARTITION BY entity_id ORDER BY din_instante DESC) AS rev_rn
                FROM read_parquet('{feat_posix}')
                WINDOW w AS (PARTITION BY entity_id ORDER BY din_instante)
            )
            SELECT
                COUNT(*) FILTER (WHERE rev_rn > {horizon_steps}) AS total_rows_audited,
                COUNT(*) FILTER (WHERE rev_rn > {horizon_steps} AND {ok_inner}) AS exact_aligned_rows,
                COUNT(*) FILTER (WHERE rev_rn > {horizon_steps} AND ({bad_inner})) AS misaligned_horizon_rows_found
            FROM v
            """
            audit_source = "feature_store_internal_duckdb_lead"

        row = con.execute(sql).fetchone()
        assert row is not None
        return {
            "total_rows_audited": int(row[0]),
            "exact_aligned_rows": int(row[1]),
            "misaligned_horizon_rows_found": int(row[2]),
            "slot_seconds": int(slot_seconds),
            "horizon_steps": int(horizon_steps),
            "audit_source": audit_source,
        }
    finally:
        con.close()


class _EntityCausalState:
    """
    Fixed-size O(1) RAM causal ring buffer & online statistics per entity.
    Maintains strictly past observations up to t-1 so computing x_t has
    mathematically zero temporal leakage from step t or future steps.
    """

    __slots__ = (
        "cap",
        "count",
        "head",
        "ratio",
        "geracao",
        "disp",
        "gnra",
        "lim_active",
        "lim_zero",
        "lim_ratio",
        "ref_gap",
        "restr_min_ratio",
        "regime",
        "switches",
        "ema6_ratio",
        "ema48_ratio",
        "ema6_ger",
        "ema48_ger",
        "ema6_disp",
        "ema48_disp",
        "run_length",
        "last_ts_us",
    )

    def __init__(self) -> None:
        self.cap: int = MAX_LAG + 2  # 338 slots -> O(1) RAM (~16 KB total)
        self.count: int = 0
        self.head: int = 0  # index of next write

        self.ratio = np.zeros(self.cap, dtype=np.float32)
        self.geracao = np.zeros(self.cap, dtype=np.float32)
        self.disp = np.zeros(self.cap, dtype=np.float32)
        self.gnra = np.zeros(self.cap, dtype=np.float32)
        self.lim_active = np.zeros(self.cap, dtype=np.float32)
        self.lim_zero = np.zeros(self.cap, dtype=np.float32)
        self.lim_ratio = np.ones(self.cap, dtype=np.float32)
        self.ref_gap = np.zeros(self.cap, dtype=np.float32)
        self.restr_min_ratio = np.zeros(self.cap, dtype=np.float32)
        self.regime = np.zeros(self.cap, dtype=np.int8)
        self.switches = np.zeros(self.cap, dtype=np.float32)

        self.ema6_ratio: np.float32 = np.float32(0.0)
        self.ema48_ratio: np.float32 = np.float32(0.0)
        self.ema6_ger: np.float32 = np.float32(0.0)
        self.ema48_ger: np.float32 = np.float32(0.0)
        self.ema6_disp: np.float32 = np.float32(0.0)
        self.ema48_disp: np.float32 = np.float32(0.0)
        self.run_length: int = 0
        self.last_ts_us: int = 0

    def _lag_index(self, lag: int) -> int:
        # lag=1 means the most recently pushed observation (t-1).
        eff_lag = min(lag, self.count)
        return (self.head - eff_lag) % self.cap

    def _get_lag(self, buf: np.ndarray, lag: int) -> np.float32:
        if self.count == 0:
            return np.float32(0.0)
        return np.float32(buf[self._lag_index(lag)])

    def _window_slice(self, buf: np.ndarray, window: int) -> np.ndarray:
        n = min(window, self.count)
        if n <= 0:
            return np.zeros(1, dtype=np.float32)
        start = (self.head - n) % self.cap
        if start < self.head:
            return buf[start:self.head]
        return np.concatenate((buf[start:], buf[:self.head]))

    def _window_std(self, buf: np.ndarray, window: int) -> np.float32:
        if self.count < 2:
            return np.float32(0.0)
        vals = self._window_slice(buf, window)
        mean = np.mean(vals, dtype=np.float32)
        diff = vals - mean
        return np.float32(np.sqrt(np.mean(diff * diff, dtype=np.float32)))

    def _window_mean(self, buf: np.ndarray, window: int) -> np.float32:
        if self.count == 0:
            return np.float32(0.0)
        return np.float32(np.mean(self._window_slice(buf, window), dtype=np.float32))

    def _window_sum(self, buf: np.ndarray, window: int) -> np.float32:
        if self.count == 0:
            return np.float32(0.0)
        return np.float32(np.sum(self._window_slice(buf, window), dtype=np.float32))

    def compute_causal_features(self, ts_us: int) -> Tuple[np.ndarray, np.int8]:
        """
        Build the fixed-dimension D=64 float32 feature vector x_t using ONLY
        observations strictly up to t-1 plus deterministic calendar features of t.
        """
        x = np.zeros(FEATURE_DIM, dtype=np.float32)
        idx = 0

        # 0..6: causal lags of y_curtailment_ratio
        for lag in LAGS_MAIN:
            x[idx] = self._get_lag(self.ratio, lag)
            idx += 1

        # 7..13: causal lags of val_geracao
        for lag in LAGS_MAIN:
            x[idx] = self._get_lag(self.geracao, lag)
            idx += 1

        # 14..20: causal lags of val_disponibilidade
        for lag in LAGS_MAIN:
            x[idx] = self._get_lag(self.disp, lag)
            idx += 1

        # 21..24: causal lags of GNRa
        for lag in LAGS_GNRA:
            x[idx] = self._get_lag(self.gnra, lag)
            idx += 1

        # 25..30: causal rolling stats & ramps on ratio
        x[idx] = self.ema6_ratio
        x[idx + 1] = self.ema48_ratio
        x[idx + 2] = self._window_std(self.ratio, 6)
        x[idx + 3] = self._window_std(self.ratio, 48)
        x[idx + 4] = self._get_lag(self.ratio, 1) - self._get_lag(self.ratio, 2)
        x[idx + 5] = self._get_lag(self.ratio, 1) - self._get_lag(self.ratio, 7)
        idx += 6

        # 31..35: causal rolling stats & ramp on val_geracao
        x[idx] = self.ema6_ger
        x[idx + 1] = self.ema48_ger
        x[idx + 2] = self._window_std(self.geracao, 6)
        x[idx + 3] = self._window_std(self.geracao, 48)
        x[idx + 4] = self._get_lag(self.geracao, 1) - self._get_lag(self.geracao, 2)
        idx += 5

        # 36..40: causal rolling stats & ramp on val_disponibilidade
        x[idx] = self.ema6_disp
        x[idx + 1] = self.ema48_disp
        x[idx + 2] = self._window_std(self.disp, 6)
        x[idx + 3] = self._window_std(self.disp, 48)
        x[idx + 4] = self._get_lag(self.disp, 1) - self._get_lag(self.disp, 2)
        idx += 5

        # 41..47: causal operational & limit-state features at t-1
        ger_tm1 = self._get_lag(self.geracao, 1)
        disp_tm1 = max(float(self._get_lag(self.disp, 1)), 1e-3)
        x[idx] = self._get_lag(self.lim_active, 1)
        x[idx + 1] = self._get_lag(self.lim_zero, 1)
        x[idx + 2] = self._get_lag(self.lim_ratio, 1)
        x[idx + 3] = np.float32(min(1.5, max(0.0, float(ger_tm1) / disp_tm1)))
        x[idx + 4] = self._get_lag(self.ref_gap, 1)
        x[idx + 5] = self._window_mean(self.lim_active, 6)
        x[idx + 6] = self._window_mean(self.lim_active, 48)
        idx += 7

        # 48..53: one-hot previous regime (strictly t-1!)
        prev_regime = (
            np.int8(self.regime[self._lag_index(1)]) if self.count > 0 else np.int8(0)
        )
        if 0 <= int(prev_regime) < NUM_REGIMES:
            x[idx + int(prev_regime)] = np.float32(1.0)
        idx += NUM_REGIMES

        # 54..55: causal regime persistence & transition velocity up to t-1
        x[idx] = np.float32(math.log1p(max(0, self.run_length)))
        x[idx + 1] = np.float32(float(self._window_sum(self.switches, 48)) / 48.0)
        idx += 2

        # 56..61: deterministic cyclical calendar encodings of target timestamp t
        ts_dt = dt.datetime.fromtimestamp(ts_us / 1_000_000.0, tz=dt.timezone.utc)
        slot_of_day = float(ts_dt.hour * 2 + (ts_dt.minute // 30))
        day_of_year = float(ts_dt.timetuple().tm_yday - 1)
        day_of_week = float(ts_dt.weekday())

        ang_slot = 2.0 * math.pi * slot_of_day / 48.0
        ang_doy = 2.0 * math.pi * day_of_year / 365.25
        ang_dow = 2.0 * math.pi * day_of_week / 7.0
        x[idx] = np.float32(math.sin(ang_slot))
        x[idx + 1] = np.float32(math.cos(ang_slot))
        x[idx + 2] = np.float32(math.sin(ang_doy))
        x[idx + 3] = np.float32(math.cos(ang_doy))
        x[idx + 4] = np.float32(math.sin(ang_dow))
        x[idx + 5] = np.float32(math.cos(ang_dow))
        idx += 6

        # 62..63: restriction minutes at t-1 & known time delta (timestamp[t] - timestamp[t-1])
        x[idx] = self._get_lag(self.restr_min_ratio, 1)
        if self.count > 0:
            delta_h = max(0.0, min(24.0, (ts_us - self.last_ts_us) / 3_600_000_000.0))
        else:
            delta_h = 0.5
        x[idx + 1] = np.float32(delta_h / 24.0)
        idx += 2

        assert idx == FEATURE_DIM
        return x, prev_regime

    def update(
        self,
        ts_us: int,
        ratio: np.float32,
        geracao: np.float32,
        disp: np.float32,
        ref: np.float32,
        gnra: np.float32,
        lim_val: Optional[float],
        restr_min: int,
        regime_id: np.int8,
    ) -> None:
        """Advance causal state with observed step t (ONLY called AFTER x_t is emitted)."""
        alpha6 = np.float32(2.0 / 7.0)
        alpha48 = np.float32(2.0 / 49.0)
        one = np.float32(1.0)

        if self.count == 0:
            self.ema6_ratio = ratio
            self.ema48_ratio = ratio
            self.ema6_ger = geracao
            self.ema48_ger = geracao
            self.ema6_disp = disp
            self.ema48_disp = disp
            self.run_length = 1
            switched = np.float32(0.0)
        else:
            self.ema6_ratio = alpha6 * ratio + (one - alpha6) * self.ema6_ratio
            self.ema48_ratio = alpha48 * ratio + (one - alpha48) * self.ema48_ratio
            self.ema6_ger = alpha6 * geracao + (one - alpha6) * self.ema6_ger
            self.ema48_ger = alpha48 * geracao + (one - alpha48) * self.ema48_ger
            self.ema6_disp = alpha6 * disp + (one - alpha6) * self.ema6_disp
            self.ema48_disp = alpha48 * disp + (one - alpha48) * self.ema48_disp
            prev_reg = self.regime[self._lag_index(1)]
            if prev_reg == regime_id:
                self.run_length += 1
                switched = np.float32(0.0)
            else:
                self.run_length = 1
                switched = np.float32(1.0)

        is_limited = lim_val is not None and not math.isnan(lim_val)
        is_zero = is_limited and (float(lim_val) == 0.0)  # type: ignore[arg-type]
        disp_safe = max(float(disp), 1e-3)
        l_ratio = (
            np.float32(min(1.0, max(0.0, float(lim_val) / disp_safe)))  # type: ignore[arg-type]
            if is_limited
            else np.float32(1.0)
        )
        r_gap = np.float32(min(1.0, max(-1.0, (float(ref) - float(geracao)) / disp_safe)))

        slot = self.head
        self.ratio[slot] = ratio
        self.geracao[slot] = geracao
        self.disp[slot] = disp
        self.gnra[slot] = gnra
        self.lim_active[slot] = np.float32(1.0 if (is_limited or int(regime_id) > 0) else 0.0)
        self.lim_zero[slot] = np.float32(1.0 if is_zero else 0.0)
        self.lim_ratio[slot] = l_ratio
        self.ref_gap[slot] = r_gap
        self.restr_min_ratio[slot] = np.float32(min(1.0, max(0.0, float(restr_min) / 30.0)))
        self.regime[slot] = regime_id
        self.switches[slot] = switched

        self.head = (self.head + 1) % self.cap
        self.count += 1
        self.last_ts_us = ts_us


class PrequentialFeatureEngineer:
    """
    Streams sorted entity observations from the reconciled view Parquet file,
    computes strictly causal D=64 float32 features and multi-horizon targets
    (t and t+1..t+H) with O(1) RAM per entity, and materializes a compact
    Apache Parquet feature store.
    """

    def __init__(
        self,
        logger: logging.Logger,
        memory_monitor: MemoryMonitor,
        horizon_steps: int = 6,
        warmup_steps: int = 1,
        slot_seconds: int = 1800,
    ) -> None:
        if horizon_steps < 0:
            raise ValueError("horizon_steps must be >= 0")
        if warmup_steps < 1:
            raise ValueError("warmup_steps must be >= 1 to guarantee strictly causal t-1 history")
        self.logger = logger
        self.memory_monitor = memory_monitor
        self.horizon_steps = horizon_steps
        self.warmup_steps = warmup_steps
        self.slot_seconds = int(slot_seconds)

    def materialize(
        self,
        view_parquet_path: Path,
        output_feature_path: Path,
    ) -> FeatureEngineeringReport:
        """
        Stream view Parquet -> causal feature Parquet in bounded RAM, then sort
        strictly in GLOBAL CHRONOLOGICAL ORDER: (din_instante ASC, entity_id ASC)
        out-of-core via memory-capped DuckDB so cross-entity temporal leakage is
        impossible.
        """
        if not view_parquet_path.exists():
            raise FileNotFoundError(f"Reconciled view not found: {view_parquet_path}")
        if output_feature_path.exists():
            output_feature_path.unlink()

        schema = build_feature_arrow_schema(self.horizon_steps)
        pf = pq.ParquetFile(view_parquet_path)

        trans_counts = np.zeros((NUM_REGIMES, NUM_REGIMES), dtype=np.int64)
        regime_totals = np.zeros(NUM_REGIMES, dtype=np.int64)
        total_timesteps = 0
        misaligned_horizon_rows_rejected = 0
        slot_interval_us = int(self.slot_seconds) * 1_000_000
        entities_seen: set[str] = set()

        # Pending output batch buffers (flushed every ARROW_BATCH_ROWS rows)
        out_step: List[int] = []
        out_ts: List[int] = []
        out_entity: List[str] = []
        out_x: List[np.ndarray] = []
        out_y_mw: List[float] = []
        out_y_ratio: List[float] = []
        out_y_h: List[List[float]] = [[] for _ in range(self.horizon_steps)]
        out_true_gnra_t1: List[float] = []
        out_prev_reg: List[int] = []
        out_true_reg: List[int] = []

        def flush(writer: pq.ParquetWriter) -> None:
            if not out_step:
                return
            x_mat = np.asarray(out_x, dtype=np.float32)
            assert x_mat.shape == (len(out_step), FEATURE_DIM)
            assert x_mat.dtype == np.float32
            x_arr = pa.FixedSizeListArray.from_arrays(
                pa.array(x_mat.ravel(), type=pa.float32()), FEATURE_DIM
            )
            cols: List[pa.Array] = [
                pa.array(out_step, type=pa.int32()),
                pa.array(out_ts, type=pa.timestamp("us")),
                pa.array(out_entity, type=pa.string()),
                x_arr,
                pa.array(out_y_mw, type=pa.float32()),
                pa.array(out_y_ratio, type=pa.float32()),
            ]
            for h_list in out_y_h:
                cols.append(pa.array(h_list, type=pa.float32()))
            cols.append(pa.array(out_true_gnra_t1, type=pa.float32()))
            cols.append(pa.array(out_prev_reg, type=pa.int8()))
            cols.append(pa.array(out_true_reg, type=pa.int8()))
            batch = pa.RecordBatch.from_arrays(cols, schema=schema)
            writer.write_batch(batch, row_group_size=PARQUET_ROW_GROUP_SIZE)

            out_step.clear()
            out_ts.clear()
            out_entity.clear()
            out_x.clear()
            out_y_mw.clear()
            out_y_ratio.clear()
            for h_list in out_y_h:
                h_list.clear()
            out_true_gnra_t1.clear()
            out_prev_reg.clear()
            out_true_reg.clear()
            self.memory_monitor.assert_within_budget("feature_engineering")

        # Streaming per-entity sliding horizon queue (length <= horizon_steps + 1)
        # Because input view is strictly sorted by (entity_id, din_instante), we hold
        # ONLY ONE _EntityCausalState (~16 KB) and a tiny H-row pending queue!
        current_entity: Optional[str] = None
        state = _EntityCausalState()
        entity_step = 0
        pending_emits: List[Tuple[int, int, str, np.ndarray, float, float, int, int]] = []

        def finalize_entity() -> None:
            # Remaining buffered items (< horizon_steps + 1) lack full future
            # targets when horizon_steps > 0, so discard cleanly.
            pending_emits.clear()

        read_cols = [
            "entity_id",
            "din_instante",
            "val_geracao",
            "val_geracaolimitada",
            "val_disponibilidade",
            "val_geracaoreferencia",
            "val_geracaonaorealizadaapurada",
            "num_minutos_restricao",
            "regime_id",
        ]

        tmp_unsorted_path = output_feature_path.with_suffix(".unsorted.tmp.parquet")
        if tmp_unsorted_path.exists():
            tmp_unsorted_path.unlink()

        try:
            with pq.ParquetWriter(
                tmp_unsorted_path,
                schema=schema,
                compression="zstd",
                use_dictionary=True,
            ) as writer:
                for batch in pf.iter_batches(batch_size=ARROW_BATCH_ROWS, columns=read_cols):
                    ent_col = batch.column("entity_id").to_pylist()
                    ts_col = batch.column("din_instante").cast(pa.int64()).to_numpy(zero_copy_only=False)
                    ger_col = batch.column("val_geracao").to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                    lim_col = batch.column("val_geracaolimitada").to_pylist()
                    disp_col = batch.column("val_disponibilidade").to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                    ref_col = batch.column("val_geracaoreferencia").to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                    gnra_col = batch.column("val_geracaonaorealizadaapurada").to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                    min_col = batch.column("num_minutos_restricao").to_numpy(zero_copy_only=False)
                    reg_col = batch.column("regime_id").to_numpy(zero_copy_only=False).astype(np.int8, copy=False)

                    n_rows = batch.num_rows
                    for i in range(n_rows):
                        ent = str(ent_col[i])
                        if ent != current_entity:
                            if current_entity is not None:
                                finalize_entity()
                            current_entity = ent
                            entities_seen.add(ent)
                            state = _EntityCausalState()
                            entity_step = 0
                            pending_emits.clear()

                        ts_us = int(ts_col[i])
                        ger = np.float32(ger_col[i])
                        disp = np.float32(disp_col[i])
                        ref = np.float32(ref_col[i])
                        gnra = np.float32(gnra_col[i])
                        lim_raw = lim_col[i]
                        lim_val: Optional[float] = None if lim_raw is None else float(lim_raw)
                        restr_min = int(min_col[i])
                        true_reg = np.int8(reg_col[i])

                        denom = max(float(disp), 1e-3)
                        y_ratio = np.float32(min(1.0, max(0.0, float(gnra) / denom)))
                        y_mw = gnra

                        # 1) Compute strictly causal features x_t BEFORE state.update(t)!
                        if entity_step >= self.warmup_steps:
                            x_t, prev_reg = state.compute_causal_features(ts_us)
                            pending_emits.append(
                                (
                                    entity_step,
                                    ts_us,
                                    ent,
                                    x_t,
                                    float(y_mw),
                                    float(y_ratio),
                                    int(prev_reg),
                                    int(true_reg),
                                )
                            )

                            # When we have horizon_steps future observations buffered
                            # (or immediately when horizon_steps == 0), pop the oldest
                            # record and verify exact physical horizon timestamp spacing
                            # (RC-02) before attaching y(t+1..t+H) and true_gnra_mw_t_plus_1.
                            if len(pending_emits) > self.horizon_steps:
                                oldest = pending_emits.pop(0)
                                s_i, t_u, e_id, x_v, ym_v, yr_v, pr_v, tr_v = oldest
                                horizon_aligned = True
                                if self.horizon_steps > 0 and slot_interval_us > 0:
                                    for h in range(self.horizon_steps):
                                        expected_delta_us = (h + 1) * slot_interval_us
                                        if (pending_emits[h][1] - t_u) != expected_delta_us:
                                            horizon_aligned = False
                                            break
                                if not horizon_aligned:
                                    misaligned_horizon_rows_rejected += 1
                                else:
                                    out_step.append(s_i)
                                    out_ts.append(t_u)
                                    out_entity.append(e_id)
                                    out_x.append(x_v)
                                    out_y_mw.append(ym_v)
                                    out_y_ratio.append(yr_v)
                                    for h in range(self.horizon_steps):
                                        out_y_h[h].append(pending_emits[h][5])  # y_ratio at t + (h+1)
                                    # Retrospective physical realized GNRa at t+1 for EconomicDispatchOracle
                                    gnra_t1_v = pending_emits[0][4] if self.horizon_steps >= 1 else 0.0
                                    out_true_gnra_t1.append(gnra_t1_v)
                                    out_prev_reg.append(pr_v)
                                    out_true_reg.append(tr_v)
                                    trans_counts[pr_v, tr_v] += 1
                                    regime_totals[tr_v] += 1
                                    total_timesteps += 1
                                    if len(out_step) >= ARROW_BATCH_ROWS:
                                        flush(writer)

                        # 2) ONLY NOW observe step t into causal state for future step t+1!
                        state.update(
                            ts_us=ts_us,
                            ratio=y_ratio,
                            geracao=ger,
                            disp=disp,
                            ref=ref,
                            gnra=gnra,
                            lim_val=lim_val,
                            restr_min=restr_min,
                            regime_id=true_reg,
                        )
                        entity_step += 1

                if current_entity is not None:
                    finalize_entity()
                flush(writer)

            # CR-01: Out-of-core global chronological sort: (din_instante ASC, entity_id ASC)
            spill_dir = Path(tempfile.mkdtemp(prefix="f3_edge_sort_"))
            con: Optional[duckdb.DuckDBPyConnection] = None
            try:
                con = duckdb.connect(database=":memory:")
                con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}'")
                con.execute(f"SET temp_directory='{spill_dir.as_posix()}'")
                con.execute(f"SET threads={DUCKDB_THREADS}")
                con.execute("SET preserve_insertion_order=false")

                tmp_posix = tmp_unsorted_path.resolve().as_posix().replace("'", "''")
                sort_sql = (
                    f"SELECT * FROM read_parquet('{tmp_posix}') "
                    f"ORDER BY din_instante ASC, entity_id ASC, step_idx ASC"
                )
                reader = OutOfCoreReconciler._stream_arrow_batches(
                    con, sort_sql, ARROW_BATCH_ROWS
                )
                with pq.ParquetWriter(
                    output_feature_path,
                    schema=schema,
                    compression="zstd",
                    use_dictionary=True,
                ) as sorted_writer:
                    for rb in reader:
                        if rb.num_rows == 0:
                            continue
                        cast_arrays: List[pa.Array] = []
                        for fdef in schema:
                            col = rb.column(fdef.name)
                            if fdef.name == "x_features":
                                flat_x = col.values.to_numpy(zero_copy_only=False).astype(
                                    np.float32, copy=False
                                )
                                cast_arrays.append(
                                    pa.FixedSizeListArray.from_arrays(
                                        pa.array(flat_x, type=pa.float32()), FEATURE_DIM
                                    )
                                )
                            elif col.type == fdef.type:
                                cast_arrays.append(col)
                            else:
                                cast_arrays.append(col.cast(fdef.type))
                        cast_rb = pa.RecordBatch.from_arrays(cast_arrays, schema=schema)
                        sorted_writer.write_batch(
                            cast_rb, row_group_size=PARQUET_ROW_GROUP_SIZE
                        )
                        self.memory_monitor.assert_within_budget("feature_global_sort")
            finally:
                if con is not None:
                    con.close()
                shutil.rmtree(spill_dir, ignore_errors=True)
        finally:
            if tmp_unsorted_path.exists():
                tmp_unsorted_path.unlink(missing_ok=True)
            gc.collect()

        matrix_dict: Dict[str, Dict[str, int]] = {
            REGIME_NAMES[r]: {
                REGIME_NAMES[c]: int(trans_counts[r, c]) for c in range(NUM_REGIMES)
            }
            for r in range(NUM_REGIMES)
        }
        regime_counts_dict = {
            REGIME_NAMES[r]: int(regime_totals[r]) for r in range(NUM_REGIMES)
        }
        total_switches = int(trans_counts.sum() - np.trace(trans_counts))
        sha256_hex = compute_file_sha256(output_feature_path)
        horizon_audit = audit_physical_horizon_spacing(
            feature_parquet_path=output_feature_path,
            view_parquet_path=view_parquet_path,
            slot_seconds=self.slot_seconds,
            horizon_steps=self.horizon_steps,
        )
        assert horizon_audit["misaligned_horizon_rows_found"] == 0, (
            f"RC-02 physical horizon spacing audit failed: {horizon_audit}"
        )
        self.memory_monitor.assert_within_budget("feature_engineering_done")

        self.logger.info(
            "Causal feature engineering complete",
            extra={
                "extra_data": {
                    "feature_store": str(output_feature_path),
                    "total_timesteps": total_timesteps,
                    "entities": len(entities_seen),
                    "total_regime_switches": total_switches,
                    "misaligned_horizon_rows_rejected": misaligned_horizon_rows_rejected,
                    "misaligned_horizon_rows_found": horizon_audit["misaligned_horizon_rows_found"],
                }
            },
        )
        return FeatureEngineeringReport(
            feature_store_path=output_feature_path,
            feature_store_sha256=sha256_hex,
            total_timesteps=total_timesteps,
            total_entities=len(entities_seen),
            horizon_steps=self.horizon_steps,
            regime_counts=regime_counts_dict,
            regime_transition_matrix=matrix_dict,
            total_regime_switches=total_switches,
            misaligned_horizon_rows_rejected=misaligned_horizon_rows_rejected,
            total_rows_audited=int(horizon_audit["total_rows_audited"]),
            misaligned_horizon_rows_found=int(horizon_audit["misaligned_horizon_rows_found"]),
        )


# ---------------------------------------------------------------------------
# Component 4: Continual Stream Iterator (O(1) RAM) & Audit Telemetry
# ---------------------------------------------------------------------------


StreamStep = Tuple[
    int,         # t (step index)
    str,         # timestamp ISO-8601
    str,         # entity_id
    np.ndarray,  # x_t: float32, shape (64,)
    np.ndarray,  # y_t: float32, shape (2 + horizon_steps,)
    np.int8,     # prev_regime_t_minus_1
    np.int8,     # true_regime_t
]

StreamBatch = Tuple[
    np.ndarray,  # t_batch: int32, shape (B,)
    List[str],   # ts_batch: list[str]
    List[str],   # entity_batch: list[str]
    np.ndarray,  # x_batch: float32, shape (B, 64)
    np.ndarray,  # y_batch: float32, shape (B, 2 + horizon_steps)
    np.ndarray,  # prev_regime_batch: int8, shape (B,)
    np.ndarray,  # true_regime_batch: int8, shape (B,)
]


class PrequentialONSStream:
    """
    O(1)-RAM continual-learning stream iterator over the engineered ONS Parquet
    feature store. Yields strictly typed float32/int8 tuples one step at a time
    (batch_size=1) or in micro-batches (batch_size > 1).
    """

    def __init__(
        self,
        feature_parquet_path: Path,
        batch_size: int = 1,
        arrow_read_rows: int = 4096,
        entity_filter: Optional[Sequence[str]] = None,
        min_ts_us: Optional[int] = None,
        max_ts_us: Optional[int] = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.feature_parquet_path = Path(feature_parquet_path)
        self.batch_size = batch_size
        self.arrow_read_rows = max(batch_size, arrow_read_rows)
        self.entity_filter = set(entity_filter) if entity_filter is not None else None
        self.min_ts_us: Optional[int] = int(min_ts_us) if min_ts_us is not None else None
        self.max_ts_us: Optional[int] = int(max_ts_us) if max_ts_us is not None else None

        pf = pq.ParquetFile(self.feature_parquet_path)
        schema_names = pf.schema_arrow.names
        self.target_cols: Tuple[str, ...] = tuple(
            n for n in schema_names if n.startswith("y_curtailment_")
        )
        self.has_true_gnra_t1: bool = "true_gnra_mw_t_plus_1" in schema_names
        self.horizon_steps: int = max(0, len(self.target_cols) - 2)
        self.total_rows: int = pf.metadata.num_rows

    def __len__(self) -> int:
        if (
            self.entity_filter is not None
            or self.min_ts_us is not None
            or self.max_ts_us is not None
        ):
            raise TypeError(
                "Length is unknown ahead of time when entity_filter or timestamp bounds are set"
            )
        if self.batch_size == 1:
            return self.total_rows
        return (self.total_rows + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Any]:
        if self.batch_size == 1:
            return self._iter_single()
        return self._iter_batches()

    def _iter_arrow_chunks_rich(self) -> Generator[
        Tuple[
            np.ndarray,
            np.ndarray,
            List[str],
            np.ndarray,
            np.ndarray,
            Optional[np.ndarray],
            np.ndarray,
            np.ndarray,
        ],
        None,
        None,
    ]:
        pf = pq.ParquetFile(self.feature_parquet_path)
        cols = [
            "step_idx",
            "din_instante",
            "entity_id",
            "x_features",
            *self.target_cols,
            *(["true_gnra_mw_t_plus_1"] if self.has_true_gnra_t1 else []),
            "prev_regime_t_minus_1",
            "true_regime_t",
        ]
        for rb in pf.iter_batches(batch_size=self.arrow_read_rows, columns=cols):
            n = rb.num_rows
            if n == 0:
                continue
            step_arr = rb.column("step_idx").to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
            ts_us_arr = rb.column("din_instante").cast(pa.int64()).to_numpy(zero_copy_only=False)
            ent_list = [str(v) for v in rb.column("entity_id").to_pylist()]

            x_list_col = rb.column("x_features")
            x_flat = x_list_col.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            x_mat = x_flat.reshape((n, FEATURE_DIM))

            y_cols = [
                rb.column(tc).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                for tc in self.target_cols
            ]
            y_mat = np.column_stack(y_cols).astype(np.float32, copy=False)

            gnra_t1_arr: Optional[np.ndarray] = (
                rb.column("true_gnra_mw_t_plus_1")
                .to_numpy(zero_copy_only=False)
                .astype(np.float32, copy=False)
                if self.has_true_gnra_t1
                else None
            )

            prev_reg = rb.column("prev_regime_t_minus_1").to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
            true_reg = rb.column("true_regime_t").to_numpy(zero_copy_only=False).astype(np.int8, copy=False)

            if self.min_ts_us is not None or self.max_ts_us is not None:
                ts_mask = np.ones(n, dtype=bool)
                if self.min_ts_us is not None:
                    ts_mask &= ts_us_arr >= self.min_ts_us
                if self.max_ts_us is not None:
                    ts_mask &= ts_us_arr < self.max_ts_us
                if not np.any(ts_mask):
                    continue
                if not np.all(ts_mask):
                    step_arr = step_arr[ts_mask]
                    ts_us_arr = ts_us_arr[ts_mask]
                    ent_list = [e for e, keep in zip(ent_list, ts_mask) if keep]
                    x_mat = x_mat[ts_mask]
                    y_mat = y_mat[ts_mask]
                    if gnra_t1_arr is not None:
                        gnra_t1_arr = gnra_t1_arr[ts_mask]
                    prev_reg = prev_reg[ts_mask]
                    true_reg = true_reg[ts_mask]
                    n = len(ent_list)

            if self.entity_filter is not None:
                mask = np.fromiter(
                    (e in self.entity_filter for e in ent_list), dtype=bool, count=n
                )
                if not np.any(mask):
                    continue
                step_arr = step_arr[mask]
                ts_us_arr = ts_us_arr[mask]
                ent_list = [e for e, keep in zip(ent_list, mask) if keep]
                x_mat = x_mat[mask]
                y_mat = y_mat[mask]
                if gnra_t1_arr is not None:
                    gnra_t1_arr = gnra_t1_arr[mask]
                prev_reg = prev_reg[mask]
                true_reg = true_reg[mask]

            yield step_arr, ts_us_arr, ent_list, x_mat, y_mat, gnra_t1_arr, prev_reg, true_reg

    def _iter_arrow_chunks(self) -> Generator[
        Tuple[np.ndarray, np.ndarray, List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        None,
        None,
    ]:
        for step_arr, ts_us_arr, ent_list, x_mat, y_mat, _, prev_reg, true_reg in self._iter_arrow_chunks_rich():
            yield step_arr, ts_us_arr, ent_list, x_mat, y_mat, prev_reg, true_reg

    def iter_timestamp_cohorts(self) -> Generator[
        Tuple[
            int,
            np.ndarray,
            List[str],
            np.ndarray,
            np.ndarray,
            Optional[np.ndarray],
            np.ndarray,
            np.ndarray,
        ],
        None,
        None,
    ]:
        """
        CR-01: Yield synchronous global-timestamp cohorts in strict non-decreasing
        chronological order:
          (ts_us, step_arr, ent_list, x_mat, y_mat, gnra_t1_arr, prev_reg, true_reg).
        Raises ValueError if global timestamp monotonicity is violated.
        """
        cur_ts: Optional[int] = None
        last_emitted_ts: Optional[int] = None
        acc_step: List[np.ndarray] = []
        acc_ent: List[str] = []
        acc_x: List[np.ndarray] = []
        acc_y: List[np.ndarray] = []
        acc_gnra: List[np.ndarray] = []
        acc_pr: List[np.ndarray] = []
        acc_tr: List[np.ndarray] = []

        def _flush_cohort():
            nonlocal last_emitted_ts
            assert cur_ts is not None
            if last_emitted_ts is not None and cur_ts < last_emitted_ts:
                raise ValueError(
                    f"Global timestamp monotonicity violation: {cur_ts} < {last_emitted_ts}"
                )
            last_emitted_ts = cur_ts
            out = (
                int(cur_ts),
                np.concatenate(acc_step).astype(np.int32, copy=False),
                list(acc_ent),
                np.vstack(acc_x).astype(np.float32, copy=False),
                np.vstack(acc_y).astype(np.float32, copy=False),
                (
                    np.concatenate(acc_gnra).astype(np.float32, copy=False)
                    if self.has_true_gnra_t1
                    else None
                ),
                np.concatenate(acc_pr).astype(np.int8, copy=False),
                np.concatenate(acc_tr).astype(np.int8, copy=False),
            )
            acc_step.clear()
            acc_ent.clear()
            acc_x.clear()
            acc_y.clear()
            acc_gnra.clear()
            acc_pr.clear()
            acc_tr.clear()
            return out

        for (
            step_arr,
            ts_us_arr,
            ent_list,
            x_mat,
            y_mat,
            gnra_t1_arr,
            prev_reg,
            true_reg,
        ) in self._iter_arrow_chunks_rich():
            n = len(ent_list)
            if n == 0:
                continue
            # Vectorized run-boundary detection within this Arrow chunk
            if n > 1 and np.any(ts_us_arr[1:] < ts_us_arr[:-1]):
                bad_i = int(np.argmax(ts_us_arr[1:] < ts_us_arr[:-1]))
                raise ValueError(
                    f"Global timestamp monotonicity violation inside chunk at idx {bad_i}: "
                    f"{int(ts_us_arr[bad_i + 1])} < {int(ts_us_arr[bad_i])}"
                )
            change_idx = np.flatnonzero(ts_us_arr[1:] != ts_us_arr[:-1]) + 1
            starts = np.concatenate(([0], change_idx))
            ends = np.concatenate((change_idx, [n]))

            for s_i, e_i in zip(starts, ends):
                seg_ts = int(ts_us_arr[s_i])
                if cur_ts is not None and seg_ts != cur_ts:
                    yield _flush_cohort()
                cur_ts = seg_ts
                acc_step.append(step_arr[s_i:e_i])
                acc_ent.extend(ent_list[s_i:e_i])
                acc_x.append(x_mat[s_i:e_i])
                acc_y.append(y_mat[s_i:e_i])
                if gnra_t1_arr is not None:
                    acc_gnra.append(gnra_t1_arr[s_i:e_i])
                acc_pr.append(prev_reg[s_i:e_i])
                acc_tr.append(true_reg[s_i:e_i])

        if cur_ts is not None and acc_ent:
            yield _flush_cohort()

    @staticmethod
    def _format_ts(ts_us: int) -> str:
        return dt.datetime.fromtimestamp(ts_us / 1_000_000.0, tz=dt.timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    def _iter_single(self) -> Generator[StreamStep, None, None]:
        for step_arr, ts_us_arr, ent_list, x_mat, y_mat, prev_reg, true_reg in self._iter_arrow_chunks():
            for i in range(len(ent_list)):
                yield (
                    int(step_arr[i]),
                    self._format_ts(int(ts_us_arr[i])),
                    ent_list[i],
                    np.array(x_mat[i], dtype=np.float32, copy=True),
                    np.array(y_mat[i], dtype=np.float32, copy=True),
                    np.int8(prev_reg[i]),
                    np.int8(true_reg[i]),
                )

    def _iter_batches(self) -> Generator[StreamBatch, None, None]:
        buf_t: List[np.ndarray] = []
        buf_ts: List[str] = []
        buf_ent: List[str] = []
        buf_x: List[np.ndarray] = []
        buf_y: List[np.ndarray] = []
        buf_pr: List[np.ndarray] = []
        buf_tr: List[np.ndarray] = []
        buffered = 0

        for step_arr, ts_us_arr, ent_list, x_mat, y_mat, prev_reg, true_reg in self._iter_arrow_chunks():
            offset = 0
            chunk_n = len(ent_list)
            while offset < chunk_n:
                take = min(self.batch_size - buffered, chunk_n - offset)
                end = offset + take
                buf_t.append(step_arr[offset:end])
                buf_ts.extend(self._format_ts(int(ts_us_arr[k])) for k in range(offset, end))
                buf_ent.extend(ent_list[offset:end])
                buf_x.append(x_mat[offset:end])
                buf_y.append(y_mat[offset:end])
                buf_pr.append(prev_reg[offset:end])
                buf_tr.append(true_reg[offset:end])
                buffered += take
                offset = end

                if buffered == self.batch_size:
                    yield (
                        np.concatenate(buf_t).astype(np.int32, copy=False),
                        list(buf_ts),
                        list(buf_ent),
                        np.vstack(buf_x).astype(np.float32, copy=False),
                        np.vstack(buf_y).astype(np.float32, copy=False),
                        np.concatenate(buf_pr).astype(np.int8, copy=False),
                        np.concatenate(buf_tr).astype(np.int8, copy=False),
                    )
                    buf_t.clear()
                    buf_ts.clear()
                    buf_ent.clear()
                    buf_x.clear()
                    buf_y.clear()
                    buf_pr.clear()
                    buf_tr.clear()
                    buffered = 0

        if buffered > 0:
            yield (
                np.concatenate(buf_t).astype(np.int32, copy=False),
                list(buf_ts),
                list(buf_ent),
                np.vstack(buf_x).astype(np.float32, copy=False),
                np.vstack(buf_y).astype(np.float32, copy=False),
                np.concatenate(buf_pr).astype(np.int8, copy=False),
                np.concatenate(buf_tr).astype(np.int8, copy=False),
            )


class AuditTelemetry:
    """Emits the deterministic `data_manifest_h3.json` audit manifest and console tables."""

    @staticmethod
    def write_manifest(
        manifest_path: Path,
        *,
        mode: str,
        dataset: str,
        granularity: str,
        start_ym: str,
        end_ym: str,
        seed: int,
        reconcile_report: ReconciliationReport,
        feature_report: FeatureEngineeringReport,
        memory_monitor: MemoryMonitor,
        execution_time_seconds: float,
        stage_timings_seconds: Dict[str, float],
        stream_verification: Dict[str, Any],
    ) -> Dict[str, Any]:
        output_hashes = dict(reconcile_report.output_files_sha256)
        output_hashes[str(feature_report.feature_store_path)] = (
            feature_report.feature_store_sha256
        )

        manifest: Dict[str, Any] = {
            "project": "F3-Edge (Hypothesis H3)",
            "pipeline_version": "1.1.0-rc2",
            "ons_data_dictionary_version": "v1.5 (Sept 2026)",
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "seed": seed,
            "run_config": {
                "mode": mode,
                "dataset": dataset,
                "granularity": granularity,
                "start_ym": start_ym,
                "end_ym": end_ym,
                "horizon_steps": feature_report.horizon_steps,
                "feature_dim": FEATURE_DIM,
                "global_sort_order": "(din_instante ASC, entity_id ASC)",
            },
            "cohort_selection_cutoff_utc": reconcile_report.cohort_selection_cutoff_utc,
            "cohort_selection_calibration_fraction": reconcile_report.cohort_selection_calibration_fraction,
            "calibration_end_utc": reconcile_report.calibration_end_utc,
            "purged_embargo_start_utc": reconcile_report.purged_embargo_start_utc,
            "eval_start_utc": reconcile_report.eval_start_utc,
            "selected_entities": reconcile_report.selected_entities,
            "physical_horizon_audit": {
                "total_rows_audited": int(feature_report.total_rows_audited),
                "misaligned_horizon_rows_found": int(feature_report.misaligned_horizon_rows_found),
                "misaligned_horizon_rows_rejected": int(feature_report.misaligned_horizon_rows_rejected),
                "slot_seconds": 1800,
                "horizon_steps": int(feature_report.horizon_steps),
            },
            "feature_names": list(FEATURE_NAMES),
            "target_names": list(get_target_names(feature_report.horizon_steps)),
            "regime_labels": {str(i): name for i, name in enumerate(REGIME_NAMES)},
            "total_reconciled_rows": reconcile_report.total_reconciled_rows,
            "total_view_rows": reconcile_report.total_view_rows,
            "total_timesteps": feature_report.total_timesteps,
            "total_entities": feature_report.total_entities,
            "schema_versions_detected": reconcile_report.schema_versions_detected,
            "missing_data_counts": reconcile_report.missing_data_counts,
            "regime_counts": feature_report.regime_counts,
            "total_regime_switches": feature_report.total_regime_switches,
            "regime_transition_matrix": feature_report.regime_transition_matrix,
            "input_files_sha256": reconcile_report.input_files_sha256,
            "output_files_sha256": output_hashes,
            "stream_verification": stream_verification,
            "memory_telemetry": memory_monitor.to_dict(),
            "execution_time_seconds": round(execution_time_seconds, 4),
            "stage_timings_seconds": {
                k: round(v, 4) for k, v in stage_timings_seconds.items()
            },
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return manifest

    @staticmethod
    def format_summary_table(manifest: Dict[str, Any]) -> str:
        lines: List[str] = []
        sep = "=" * 92
        lines.append(sep)
        lines.append("F3-EDGE (HYPOTHESIS H3) — ONS CONSTRAINED-OFF PIPELINE SUMMARY")
        lines.append(sep)
        cfg = manifest["run_config"]
        mem = manifest["memory_telemetry"]
        lines.append(
            f"Mode: {cfg['mode']} | Dataset: {cfg['dataset']} | Granularity: {cfg['granularity']} "
            f"| Feature Dim: D={cfg['feature_dim']} (float32) | Horizon: t..t+{cfg['horizon_steps']}"
        )
        lines.append(
            f"Reconciled Rows: {manifest['total_reconciled_rows']:,} | "
            f"Stream Timesteps: {manifest['total_timesteps']:,} | "
            f"Entities: {manifest['total_entities']} | "
            f"Regime Switches: {manifest['total_regime_switches']:,}"
        )
        lines.append(
            f"Peak RSS: {mem['peak_rss_mb']:.2f} MB / {mem['budget_mb']:.1f} MB "
            f"({mem['measurement_backend']}, PASS={mem['within_budget']}) | "
            f"Elapsed: {manifest['execution_time_seconds']:.2f}s"
        )
        lines.append("-" * 92)
        lines.append("SCHEMA RECONCILIATION (ONS v1.0 -> v1.5):")
        for fname, info in sorted(manifest["schema_versions_detected"].items()):
            bf = len(info["backfilled_columns"])
            lines.append(
                f"  - {fname:<46} ver={info['schema_version']:<4} "
                f"src={info['source_type']:<3} fmt={info['format']:<7} backfilled_cols={bf}"
            )
        lines.append("-" * 92)
        lines.append("REGIME TRANSITION MATRIX (rows = prev_regime[t-1], cols = true_regime[t]):")
        header = f"{'FROM \\ TO':<15}" + "".join(f"{name:>12}" for name in REGIME_NAMES) + f"{'ROW_SUM':>12}"
        lines.append(header)
        lines.append("-" * len(header))
        tm = manifest["regime_transition_matrix"]
        for r_name in REGIME_NAMES:
            row_vals = [int(tm[r_name][c_name]) for c_name in REGIME_NAMES]
            row_str = f"{r_name:<15}" + "".join(f"{v:>12,}" for v in row_vals) + f"{sum(row_vals):>12,}"
            lines.append(row_str)
        lines.append("-" * 92)
        miss = manifest["missing_data_counts"]
        lines.append(
            "DOMAIN INTEGRITY: "
            f"limit_NULL(unconstrained)={miss['val_geracaolimitada_null_unconstrained']:,} | "
            f"limit_0.0(full_shutdown)={miss['val_geracaolimitada_zero_shutdown']:,} | "
            f"GNRa_backfilled={miss['val_geracaonaorealizadaapurada_backfilled']:,}"
        )
        lines.append(sep)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-End Orchestrator & CLI Entrypoint
# ---------------------------------------------------------------------------


def verify_stream_sample(
    feature_path: Path,
    memory_monitor: MemoryMonitor,
    max_verify_steps: int = 2000,
) -> Dict[str, Any]:
    """Iterate through PrequentialONSStream to verify O(1) RAM, dtypes, and finiteness."""
    stream = PrequentialONSStream(feature_path, batch_size=1)
    checked = 0
    finite_ok = True
    dtype_ok = True
    sample_x_shape: Tuple[int, ...] = ()
    sample_y_shape: Tuple[int, ...] = ()

    for step in stream:
        t_idx, ts_str, entity_id, x_t, y_t, prev_reg, true_reg = step
        if checked == 0:
            sample_x_shape = tuple(x_t.shape)
            sample_y_shape = tuple(y_t.shape)
            prev_ts_str = ts_str
        else:
            if ts_str < prev_ts_str:
                raise AssertionError(
                    f"Global timestamp monotonicity failed: {ts_str} < {prev_ts_str}"
                )
            prev_ts_str = ts_str
        if (
            x_t.dtype != np.float32
            or y_t.dtype != np.float32
            or not isinstance(prev_reg, np.int8)
            or not isinstance(true_reg, np.int8)
            or x_t.shape != (FEATURE_DIM,)
        ):
            dtype_ok = False
            break
        if not (np.all(np.isfinite(x_t)) and np.all(np.isfinite(y_t))):
            finite_ok = False
            break
        checked += 1
        if checked >= max_verify_steps:
            break

    # Also verify micro-batch iteration
    batch_stream = PrequentialONSStream(feature_path, batch_size=32)
    first_batch = next(iter(batch_stream), None)
    microbatch_ok = (
        first_batch is not None
        and first_batch[3].dtype == np.float32
        and first_batch[4].dtype == np.float32
        and first_batch[5].dtype == np.int8
        and first_batch[6].dtype == np.int8
    )

    memory_monitor.assert_within_budget("stream_verification")
    if not (dtype_ok and finite_ok and microbatch_ok):
        raise AssertionError(
            f"Stream verification failed: dtype_ok={dtype_ok}, "
            f"finite_ok={finite_ok}, microbatch_ok={microbatch_ok}"
        )
    return {
        "steps_verified": checked,
        "dtype_float32_int8_ok": dtype_ok,
        "all_finite_ok": finite_ok,
        "microbatch_ok": microbatch_ok,
        "global_timestamp_monotonic_ok": True,
        "x_shape": list(sample_x_shape),
        "y_shape": list(sample_y_shape),
    }


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    stage_timings: Dict[str, float] = {}
    set_deterministic_seed(args.seed)
    logger = configure_logging(args.log_level)
    memory_monitor = MemoryMonitor(budget_mb=args.memory_budget_mb)

    mode = "smoke-test" if args.synthetic_smoke_test else args.mode
    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    manifest_path = Path(args.manifest_path)

    if mode == "download":
        st = time.perf_counter()
        discovery = ONSDataDiscovery(raw_dir=raw_dir, logger=logger, memory_monitor=memory_monitor)
        checksums = discovery.download_range(
            dataset=args.dataset,
            start_ym=args.start_ym,
            end_ym=args.end_ym,
            overwrite=args.overwrite,
        )
        stage_timings["download"] = time.perf_counter() - st
        memory_monitor.assert_within_budget("download_complete")
        result = {
            "mode": "download",
            "downloaded_files": checksums,
            "memory_telemetry": memory_monitor.to_dict(),
            "execution_time_seconds": round(time.perf_counter() - t0, 4),
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return result

    if mode == "smoke-test":
        # Isolated smoke-test subdirectories under raw_dir/processed_dir so real
        # downloaded ONS files are never overwritten or polluted.
        raw_dir = raw_dir / "_smoke_test"
        processed_dir = processed_dir / "_smoke_test"
        if manifest_path == Path("./data/processed/data_manifest_h3.json"):
            manifest_path = processed_dir / "data_manifest_h3.json"
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        st = time.perf_counter()
        gen = SyntheticONSGenerator(seed=args.seed)
        gen_files = gen.generate(output_dir=raw_dir, dataset=args.dataset, days=90)
        stage_timings["synthetic_generation"] = time.perf_counter() - st
        memory_monitor.assert_within_budget("synthetic_generation")
        logger.info(
            "Generated synthetic 90-day multi-version ONS dataset",
            extra={"extra_data": {"files": [f.name for f in gen_files]}},
        )
        effective_start_ym = "2026-07"
        effective_end_ym = "2026-09"
    else:
        effective_start_ym = args.start_ym
        effective_end_ym = args.end_ym

    # Stage 2: Out-of-Core Reconciliation
    st = time.perf_counter()
    reconciler = OutOfCoreReconciler(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        logger=logger,
        memory_monitor=memory_monitor,
    )
    reconcile_report = reconciler.reconcile(
        dataset=args.dataset,
        start_ym=effective_start_ym,
        end_ym=effective_end_ym,
        granularity=args.granularity,
        top_n=args.top_n,
        calibration_fraction=args.calibration_fraction,
        warmup_steps=args.warmup_steps,
        horizon_steps=args.horizon_steps,
    )
    stage_timings["reconcile"] = time.perf_counter() - st

    # Stage 3: Strictly Causal Prequential Feature Engineering
    st = time.perf_counter()
    feature_path = processed_dir / f"ons_features_{args.granularity}.parquet"
    engineer = PrequentialFeatureEngineer(
        logger=logger,
        memory_monitor=memory_monitor,
        horizon_steps=args.horizon_steps,
        warmup_steps=args.warmup_steps,
    )
    feature_report = engineer.materialize(
        view_parquet_path=reconcile_report.view_path,
        output_feature_path=feature_path,
    )
    stage_timings["feature_engineering"] = time.perf_counter() - st

    # Stage 4: Stream Verification & Manifest Emission
    st = time.perf_counter()
    stream_verif = verify_stream_sample(feature_path, memory_monitor)
    stage_timings["stream_verification"] = time.perf_counter() - st

    # Validate v1.0..v1.5 reconciliation assertions in smoke-test mode
    if mode == "smoke-test":
        detected_versions = {
            info["schema_version"]
            for info in reconcile_report.schema_versions_detected.values()
        }
        expected_min = {"v1.5"}
        if args.dataset == "both":
            expected_min = {"v1.0", "v1.1", "v1.2", "v1.4", "v1.5"}
        elif args.dataset == "eolica":
            expected_min = {"v1.0", "v1.2", "v1.5"}
        elif args.dataset == "fotovoltaica":
            expected_min = {"v1.1", "v1.4", "v1.5"}
        missing_vers = expected_min - detected_versions
        if missing_vers:
            raise AssertionError(
                f"Smoke test expected schema versions {expected_min}, missing {missing_vers} "
                f"(detected={detected_versions})"
            )
        if reconcile_report.missing_data_counts["val_geracaolimitada_zero_shutdown"] <= 0:
            raise AssertionError("Smoke test expected explicit 0.0 MW shutdown intervals")
        if reconcile_report.missing_data_counts["val_geracaolimitada_null_unconstrained"] <= 0:
            raise AssertionError("Smoke test expected NULL unconstrained intervals")
        if reconcile_report.missing_data_counts["val_geracaonaorealizadaapurada_backfilled"] <= 0:
            raise AssertionError("Smoke test expected GNRa backfilled intervals")

    memory_monitor.assert_within_budget("final")
    total_elapsed = time.perf_counter() - t0

    manifest = AuditTelemetry.write_manifest(
        manifest_path=manifest_path,
        mode=mode,
        dataset=args.dataset,
        granularity=args.granularity,
        start_ym=effective_start_ym,
        end_ym=effective_end_ym,
        seed=args.seed,
        reconcile_report=reconcile_report,
        feature_report=feature_report,
        memory_monitor=memory_monitor,
        execution_time_seconds=total_elapsed,
        stage_timings_seconds=stage_timings,
        stream_verification=stream_verif,
    )

    print(AuditTelemetry.format_summary_table(manifest))
    print(f"Audit manifest written to: {manifest_path.resolve()}")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="f3_edge_ons_pipeline.py",
        description=(
            "F3-Edge (Hypothesis H3) CPU-first, memory-frugal (< 800 MB RSS) "
            "ONS Constrained-off data ingestion & prequential continual-learning pipeline."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("download", "process", "smoke-test"),
        default="smoke-test",
        help="Pipeline execution mode (default: smoke-test).",
    )
    parser.add_argument(
        "--synthetic-smoke-test",
        action="store_true",
        help="Alias for --mode smoke-test (generates 90-day ONS v1.0–v1.5 dataset offline).",
    )
    parser.add_argument(
        "--dataset",
        choices=("eolica", "fotovoltaica", "both"),
        default="both",
        help="ONS dataset scope (default: both).",
    )
    parser.add_argument(
        "--start-ym",
        default="2024-01",
        help="Inclusive start month YYYY-MM (default: 2024-01).",
    )
    parser.add_argument(
        "--end-ym",
        default="2026-11",
        help="Inclusive end month YYYY-MM (default: 2026-11).",
    )
    parser.add_argument(
        "--granularity",
        choices=("state", "plant"),
        default="plant",
        help="Aggregation granularity for continual streams (default: plant).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Top-N most curtailed plants/clusters when --granularity=plant (default: 20).",
    )
    parser.add_argument(
        "--calibration-fraction",
        type=float,
        default=0.30,
        help="Chronological calibration fraction used for leak-free Top-N plant cohort selection (default: 0.30).",
    )
    parser.add_argument(
        "--horizon-steps",
        type=int,
        default=6,
        help="Multi-step prediction horizon t+1..t+H (default: 6).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=1,
        help="Initial causal warm-up steps per entity (default: 1).",
    )
    parser.add_argument(
        "--raw-dir",
        default="./data/raw/ons",
        help="Local directory for raw ONS monthly CSV/Parquet files (default: ./data/raw/ons).",
    )
    parser.add_argument(
        "--processed-dir",
        default="./data/processed",
        help="Output directory for reconciled Parquet store & features (default: ./data/processed).",
    )
    parser.add_argument(
        "--manifest-path",
        default="./data/processed/data_manifest_h3.json",
        help="Path for JSON audit manifest (default: ./data/processed/data_manifest_h3.json).",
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
        "--overwrite",
        action="store_true",
        help="Overwrite existing downloaded files in download mode.",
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
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
