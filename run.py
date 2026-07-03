
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def ensure_parent_dir(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def resolve_input_path(input_path: str, logger: logging.Logger) -> Path:
    input_file = Path(input_path)
    if input_file.exists():
        if input_file.name == "data.csv":
            workbook = input_file.with_name("data.csv.xlsx")
            if workbook.exists():
                logger.info("Redirecting legacy input %s to workbook %s", input_file, workbook)
                return workbook
        return input_file

    workbook = input_file.with_name("data.csv.xlsx")
    if workbook.exists() and input_file.name == "data.csv":
        logger.info("Redirecting missing legacy input %s to workbook %s", input_file, workbook)
        return workbook

    return input_file


def write_metrics(output_path: str, payload: dict[str, Any]) -> None:
    ensure_parent_dir(output_path)
    Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_config(config_path: str, logger: logging.Logger) -> dict[str, Any]:
    logger.info("Loading config from: %s", config_path)
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML config: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping with seed, window, and version")

    required_fields = {"seed", "window", "version"}
    missing_fields = sorted(required_fields - set(config))
    if missing_fields:
        raise ValueError(f"Config missing required fields: {', '.join(missing_fields)}")

    seed = config["seed"]
    window = config["window"]
    version = config["version"]

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("Config 'seed' must be an integer")
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError("Config 'window' must be a positive integer")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Config 'version' must be a non-empty string")

    logger.info("Config validated: seed=%s window=%s version=%s", seed, window, version)
    return {"seed": seed, "window": window, "version": version}


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Loading dataset from: %s", input_path)
    input_file = resolve_input_path(input_path, logger)
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        if input_file.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(input_file)
        else:
            df = pd.read_csv(input_file)
    except Exception as exc:
        raise ValueError(f"Invalid tabular input format: {exc}") from exc

    if "close" not in df.columns and df.shape[1] == 1:
        single_column_name = str(df.columns[0])
        single_column_values = df.iloc[:, 0].dropna().astype(str).tolist()
        if "," in single_column_name or any("," in value for value in single_column_values[:5]):
            reconstructed_text = "\n".join([single_column_name, *single_column_values])
            df = pd.read_csv(StringIO(reconstructed_text))

    if df.empty:
        raise ValueError("Input CSV is empty")

    if "close" not in df.columns:
        raise ValueError(f"Required column 'close' not found. Available columns: {df.columns.tolist()}")

    close = pd.to_numeric(df["close"], errors="coerce")
    if close.isna().all():
        raise ValueError("Column 'close' does not contain any numeric values")

    if close.isna().any():
        raise ValueError("Column 'close' contains invalid or missing numeric values")

    df = df.copy()
    df["close"] = close

    logger.info("Dataset loaded: %s rows, columns=%s", len(df), df.columns.tolist())
    return df


def compute_signal_metrics(df: pd.DataFrame, window: int, logger: logging.Logger) -> tuple[int, float]:
    logger.info("Computing rolling mean with window=%s", window)
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()

    logger.info("Generating binary signal")
    signal = (df["close"] > rolling_mean).astype("float64")
    signal[rolling_mean.isna()] = np.nan

    valid_signal = signal.dropna()
    if valid_signal.empty:
        raise ValueError("No valid rows available after applying the rolling window")

    rows_processed = int(valid_signal.shape[0])
    signal_rate = float(valid_signal.mean())

    logger.info(
        "Signal generated: rows_processed=%s signal_rate=%.6f ones=%s",
        rows_processed,
        signal_rate,
        int(valid_signal.sum()),
    )
    return rows_processed, signal_rate


def build_success_metrics(version: str, seed: int, rows_processed: int, signal_rate: float, latency_ms: int) -> dict[str, Any]:
    return {
    "version": version,
    "rows_processed": rows_processed,
    "metric": "signal_rate",
    "value": round(signal_rate, 6),
    "latency_ms": latency_ms,
    "seed": seed,
    "status": "success",
}


def build_error_metrics(version: str, seed: int | None, latency_ms: int, error_message: str) -> dict[str, Any]:
    return {
        "version": version,
        "rows_processed": 0,
        "metric": "signal_rate",
        "signal_rate": None,
        "value": None,
        "latency_ms": latency_ms,
        "seed": seed,
        "status": "error",
        "error_message": error_message,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="MLOps batch job for rolling mean signal generation")
    parser.add_argument("--input", required=True, help="Path to input CSV or Excel workbook")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--output", required=True, help="Path to metrics JSON output")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path to log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    start_time = time.perf_counter()
    version = "unknown"
    seed: int | None = None

    logger.info("=" * 60)
    logger.info("MLOps batch job starting")
    logger.info("Input: %s", args.input)
    logger.info("Config: %s", args.config)
    logger.info("Output: %s", args.output)
    logger.info("Log: %s", args.log_file)
    logger.info("=" * 60)

    try:
        config = load_config(args.config, logger)
        version = config["version"]
        seed = config["seed"]
        window = config["window"]

        np.random.seed(seed)
        logger.info("NumPy random seed set to %s", seed)

        df = load_dataset(args.input, logger)
        rows_processed, signal_rate = compute_signal_metrics(df, window, logger)

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        metrics = build_success_metrics(version, seed, rows_processed, signal_rate, latency_ms)

        write_metrics(args.output, metrics)
        logger.info("Metrics written to: %s", args.output)
        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        error_metrics = build_error_metrics(version, seed, latency_ms, str(exc))
        logger.error("Job failed: %s", exc, exc_info=True)

        try:
            write_metrics(args.output, error_metrics)
            logger.info("Error metrics written to: %s", args.output)
        except Exception as write_exc:
            logger.error("Failed to write error metrics: %s", write_exc, exc_info=True)

        print(json.dumps(error_metrics, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())