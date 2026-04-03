"""
MLOps batch job: rolling-mean signal pipeline.
Usage:
    python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def write_metrics(output_path: str, payload: dict) -> None:
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def fail(logger: logging.Logger, output_path: str, version: str, message: str) -> None:
    logger.error(message)
    write_metrics(output_path, {"version": version, "status": "error", "error_message": message})
    print(json.dumps({"version": version, "status": "error", "error_message": message}, indent=2))
    sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="MLOps rolling-mean signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path for log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    version = "v1"  # fallback before config is loaded
    start_time = time.time()

    logger.info("Job started")

    # ------------------------------------------------------------------
    # 1. Load + validate config
    # ------------------------------------------------------------------
    if not Path(args.config).exists():
        fail(logger, args.output, version, f"Config file not found: {args.config}")

    try:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        fail(logger, args.output, version, f"Invalid YAML config: {e}")

    if not isinstance(config, dict):
        fail(logger, args.output, version, "Config must be a YAML mapping")

    missing = [k for k in ("seed", "window", "version") if k not in config]
    if missing:
        fail(logger, args.output, version, f"Config missing required fields: {missing}")

    try:
        seed = int(config["seed"])
        window = int(config["window"])
        version = str(config["version"])
    except (TypeError, ValueError) as e:
        fail(logger, args.output, version, f"Invalid config values: {e}")

    if window < 1:
        fail(logger, args.output, version, "window must be >= 1")

    np.random.seed(seed)
    logger.info(f"Config loaded — version={version}, seed={seed}, window={window}")

    # ------------------------------------------------------------------
    # 2. Load + validate dataset
    # ------------------------------------------------------------------
    if not Path(args.input).exists():
        fail(logger, args.output, version, f"Input file not found: {args.input}")

    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        fail(logger, args.output, version, f"Failed to read CSV: {e}")

    if df.empty:
        fail(logger, args.output, version, "Input CSV is empty")

    if "close" not in df.columns:
        fail(logger, args.output, version, f"Required column 'close' not found. Columns: {list(df.columns)}")

    try:
        df["close"] = pd.to_numeric(df["close"], errors="raise")
    except Exception as e:
        fail(logger, args.output, version, f"Column 'close' contains non-numeric values: {e}")

    logger.info(f"Dataset loaded — {len(df)} rows")

    # ------------------------------------------------------------------
    # 3. Rolling mean (first window-1 rows will be NaN; excluded from signal)
    # ------------------------------------------------------------------
    logger.info(f"Computing rolling mean with window={window}")
    df["rolling_mean"] = df["close"].rolling(window=window).mean()

    # ------------------------------------------------------------------
    # 4. Signal generation (only on rows where rolling_mean is defined)
    # ------------------------------------------------------------------
    logger.info("Generating binary signal (close > rolling_mean = 1, else 0)")
    valid = df["rolling_mean"].notna()
    df.loc[valid, "signal"] = (df.loc[valid, "close"] > df.loc[valid, "rolling_mean"]).astype(int)

    signal_series = df.loc[valid, "signal"]
    rows_processed = int(valid.sum())
    signal_rate = float(round(signal_series.mean(), 4))

    logger.info(f"rows_processed={rows_processed}, signal_rate={signal_rate}")

    # ------------------------------------------------------------------
    # 5. Metrics + timing
    # ------------------------------------------------------------------
    latency_ms = int((time.time() - start_time) * 1000)

    metrics = {
        "version": version,
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": signal_rate,
        "latency_ms": latency_ms,
        "seed": seed,
        "status": "success",
    }

    write_metrics(args.output, metrics)
    logger.info(f"Metrics written to {args.output}")
    logger.info(f"Job completed successfully — latency={latency_ms}ms")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
