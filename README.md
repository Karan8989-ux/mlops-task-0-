# MLOps Batch Job

This project is a small batch job that reads a CSV with a `close` column, computes a rolling mean signal, and writes structured metrics on success or failure.

## Behavior

The job:

1. Loads `config.yaml` and validates `seed`, `window`, and `version`.
2. Reads the input CSV or Excel workbook and verifies that `close` exists and contains numeric data.
3. Computes a rolling mean using the configured window.
4. Generates a binary signal where `1` means `close > rolling_mean` and `0` otherwise.
5. Writes `metrics.json`, prints the final JSON to stdout, and exits with `0` on success or a non-zero code on failure.

## Requirements

- Python 3.9+
- pip

## Local Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the job:

```bash
python run.py --input data.csv.xlsx --config config.yaml --output metrics.json --log-file run.log
```

The command prints the final metrics JSON to stdout and writes the same payload to `metrics.json`.

## Docker Run

Build the image:

```bash
docker build -t mlops-batch-job .
```

Run the container:

```bash
docker run --rm mlops-batch-job
```

The Docker image uses the bundled `data.csv.xlsx`, `config.yaml`, `metrics.json`, and `run.log` paths in the container. It prints the final metrics JSON to stdout when it finishes.

## Config

The default config is:

```yaml
seed: 42
window: 5
version: "v1"
```

## Metrics Schema

Success output includes these keys:

- `version`
- `rows_processed`
- `metric`
- `signal_rate`
- `value`
- `latency_ms`
- `seed`
- `status`

Failure output uses the same keys and also includes `error_message`.

## Error Cases

These are handled explicitly and still produce a `metrics.json` file:

- Missing input file
- Empty CSV
- Missing `close` column
- Invalid CSV contents
- Missing config file
- Invalid config structure or types

## Example Layout

```text
.
├── config.yaml
├── data.csv.xlsx
├── Dockerfile
├── metrics.json
├── README.md
├── requirements.txt
└── run.py
```
