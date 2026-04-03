# MLOps Batch Job — Rolling Mean Signal Pipeline

A minimal MLOps-style batch job that computes a rolling-mean signal over OHLCV data.

## Local Run

**Requirements:** Python 3.9+

```bash
pip install -r requirements.txt

python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker Build & Run

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

The container includes `data.csv` and `config.yaml`, writes `metrics.json` and `run.log` internally, and prints the final metrics JSON to stdout.

## Config (`config.yaml`)

```yaml
seed: 42
window: 5
version: "v1"
```

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 48,
  "seed": 42,
  "status": "success"
}
```

> `rows_processed` is 9996 (not 10000) because the first `window-1 = 4` rows have no rolling mean yet and are excluded from signal computation — consistent, documented behavior.

## Error output shape

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

## Notes

- All paths are passed via CLI flags — no hardcoded paths anywhere.
- `numpy.random.seed(seed)` is set at startup for deterministic runs.
- Metrics JSON is written in both success and error cases.
