# Repository Guidelines

Electricity-price prediction system (浙江电价预测 V4.0). Pure-CPU ML stack (scikit-learn / LightGBM / XGBoost / statsmodels) backed by a KingbaseES (PostgreSQL-compatible) database via `psycopg2`. Runs as command-line scripts only - no API, no scheduler, no deep learning.

## Project Structure & Module Organization

```
scripts/     Production entry points (thin CLI shells): train.py, predict.py, clean_data.py, ...
  csv/       Local-dev wrappers (local PostgreSQL via _bootstrap.py): train.py, predict.py, ..., export_csv.py
src/
  common/    config, logging, metrics, errors, db_logger
  db/        connection pool, schema constants, data_rules, operations
  pipeline/  data/cleaner.py (ffill), features/ (planned)
  modeling/  trainer.py, models/ (base learners), ensemble/, evaluation/, long_term/ (+ weather/, boundary_strategies/), correction/
  serving/   predictor.py, common.py, fallback/ (planned)
tests/       pytest suite mirroring src/ layout
config/      INI files (database_config.ini is gitignored)
model/       serialized models {model_id}_{algorithm}.pkl + weather_{index_code}.pkl (gitignored)
docs/        design contracts and dev docs (Chinese)
log/         rotating per-script logs (gitignored)
```

## Build, Test, and Development Commands

Invoke every script from the repo root so `src.*` imports resolve. All accept `--dry-run`.

Production (remote KingbaseES via `config.ini` + `config/database_config.ini`):

```bash
python scripts/clean_data.py --model-id 1
python scripts/analysis_coef.py --model-id 1          # Pearson correlation
python scripts/train.py --model-id 1 --algorithm 1
python scripts/predict.py --model-id 1 --algorithm 1 --predict-date 2026-07-06
python scripts/predict_long.py --model-id 1 --predict-date 2026-07-06   # D+2~D+7
python scripts/train_weather_model.py --index-code ZJ_PU_pugfzclyc_a   # weather->index model (prereq for weather-driven boundary)
python scripts/predict_boundary.py --model-id 1 --predict-date 2026-07-06
python scripts/correct_boundary.py --model-id 1 --predict-date 2026-07-06
python scripts/cleanup_model.py --model-id 1          # Cleanup model files
```

Production entry points read connection params from `config.ini` (server host/port) + `config/database_config.ini` (db/user/password). `scripts/collect_db_info.py` is a DB-inspection utility that writes `docs/数据库信息.md` and takes no `--model-id`.

Local development against a local PostgreSQL (the `scripts/csv/` wrappers monkey-patch connection params via `_bootstrap.py`; they do **not** use the CSV backend):

```bash
python scripts/csv/clean_data.py --model-id 1
python scripts/csv/analysis_coef.py --model-id 1
python scripts/csv/train.py --model-id 1 --algorithm 1
python scripts/csv/predict.py --model-id 1 --algorithm 1 --predict-date 2026-07-06
python scripts/csv/predict_long.py --model-id 1 --predict-date 2026-07-06
python scripts/csv/correct_boundary.py --model-id 1 --predict-date 2026-07-06
```

Local DB defaults are `localhost:54321/psts_zj` (user `postgres`); edit `_LOCAL_OVERRIDES` in `scripts/csv/_bootstrap.py` to change them.

CSV backend (deprecated, offline-only) - set `DB_BACKEND=csv` to fall back to `./data/*.csv`, after a one-time export:

```bash
python scripts/csv/export_csv.py --output-dir ./data/   # run once, needs DB access
DB_BACKEND=csv python scripts/train.py --model-id 1 --algorithm 1
```

Algorithm codes: `1`=Lasso, `2`=Ridge, `4`=LightGBM, `6`=RandomForest, `7`=HistoricalMean, `-1`=Stacking.

## Database Backend & Data Flow

`src/db/operations.py` routes every DB call to one of two backends based on the `DB_BACKEND` env var (read once at module load, default `postgres`):

- `pg_backend.py` - real `psycopg2` (production KingbaseES or local PostgreSQL)
- `csv_backend.py` - CSV file simulation (deprecated; regex-parsed SQL, offline only)

Business code under `src/` is fully backend-agnostic. Connection params come from different sources per entry point:

| Entry point | Backend | Connection source |
|-------------|---------|-------------------|
| `scripts/*.py` | postgres | `config.ini` (host/port) + `config/database_config.ini` (db/user/password) |
| `scripts/csv/*.py` | postgres | `_bootstrap.py` overrides host/port/user/password to local defaults |
| `scripts/*.py` + `DB_BACKEND=csv` | csv | `./data/*.csv` (one-time `export_csv.py`) |

Production deployment requires editing two files: `config.ini` (`[server] host/port`) and `config/database_config.ini` (`[mysql] database/user/password` - the section name is historical). The DB schema is hardcoded as `SCHEMA = "psts_zj_new"` in `src/db/schema.py`; the local PostgreSQL must use the same schema. The connection pool is created on first use and reused for the process lifetime, so a DB switch requires restarting the script. See [本地数据库开发与生产部署指南](./docs/本地数据库开发与生产部署指南.md) for the full data-flow and deployment notes.

## Coding Style & Naming Conventions

- Python 3, 4-space indentation, LF line endings (enforced via `.gitattributes`).
- `snake_case` functions/variables, `PascalCase` classes, `UPPER_SNAKE` constants.
- Type hints and docstrings on public functions; lazy-import `numpy` inside metric functions.
- No formatter or linter configured - match the surrounding style.

## Testing Guidelines

Framework: `pytest`. Tests mirror the `src/` subpackage layout. Classes are `Test*`, methods are `test_<behavior>`.

```bash
pytest                                   # full suite (~190 tests)
pytest tests/test_models/test_lasso_model.py
pytest -k forward_fill                   # by keyword
```

Tests import directly from `src.*` with no extra path configuration.

## Commit & Pull Request Guidelines

Follow Conventional Commits with a concise summary (Chinese or English), as shown in `git log`:

```
feat: 浙江电价预测系统 V4.0 - 初始化项目
fix: accuracy 公式修正为 1 - smape/200
refactor: 清除死代码和未使用的导入
```

Pull requests must describe the change and the pipeline it touches, link any related issue, and pass the full pytest suite before review.

## Agent-Specific Instructions

- **Stdout contract:** every business script prints exactly one JSON line `{"status":"success|failed","errorMsg":"..."}` and exits non-zero on failure. Never `print()` inside `src/` - use `logger.*` only.
- **`--dry-run`:** compute everything but skip the final INSERT/UPDATE. Honor it on every new write path.
- **`--model-id`** is mandatory for all business scripts.
- **Models** load/save via `create_model(algorithm)` to `model/{model_id}_{algorithm}.pkl`; never hard-code model classes.
- **Weather-driven boundary:** `predict_boundary.py` dispatches weather-sensitive indices (configured in `[weather_boundary_strategy]`) to `WeatherDrivenStrategy` (forecast weather -> index curve via `model/weather_{index_code}.pkl`); falls back to `mean3`/reuse-latest if the weather model is missing or no forecast weather exists. Train via `scripts/train_weather_model.py --index-code <code>`. Strictly exogenous (weather + time-of-day only).
- **Database backend:** `src/db/operations.py` dispatches to `pg_backend` or `csv_backend` via the `DB_BACKEND` env var (read once at import). Prefer `scripts/csv/*.py` for local dev (real local PostgreSQL); the CSV backend is deprecated.
- For full architecture, DB schema, and behavioral contracts, read [CLAUDE.md](./CLAUDE.md) before extending the modeling or serving layers.

## Operational Constraints (Hard Rules)

These rules are derived from real friction encountered during development and verification. Follow them without exception.

### Never use PowerShell for file writes or patches

PowerShell string handling is unreliable in this project's environment:

- `[IO.File]::WriteAllText` with 3 arguments hits an overload-resolution bug (`MethodCountCouldNotFindBest`).
- PowerShell here-strings (`@' ... '@`) can inject a UTF-8 BOM at the start of the file, causing `SyntaxError: invalid character in identifier`.
- `python -c` with long inline SQL breaks because PowerShell quote escaping mangles multi-line strings.

**Use a Python patcher instead.** Write a temporary `.py` script that:

1. Reads the target file with `open(path, "r", encoding="utf-8")`.
2. Asserts the anchor string appears exactly once (`assert src.count(old) == 1`).
3. Performs the replacement.
4. Runs `compile(patched, path, "exec")` to catch syntax errors before writing (Python files only; skip for Markdown/INI).
5. Writes back with `open(path, "w", encoding="utf-8", newline="\n")` to enforce LF.
6. Clean up the temp script with `os.remove`.

For DB queries that return DataFrames, use the same pattern: a temp `.py` script with `Set-Content -Encoding UTF8`, run it, then delete. Never pass SQL through `python -c` on PowerShell.

### Verify tool availability before first use

Do not attempt to call a tool or module without confirming it exists. Specifically:

- `apply_patch` is **not installed** in this environment. Do not attempt `python -c "from apply_patch import main"` or `python -m apply_patch` - go directly to the Python patcher pattern above.
- If a CLI tool is needed, check with `Get-Command` or `python -c "import X"` before building a pipeline around it.

### Pre-check data prerequisites before running pipeline scripts

Before running a pipeline script (e.g. `predict_long.py`) that depends on upstream data (e.g. boundary conditions from `predict_boundary.py`):

1. Read the upstream script log first. If it logged any `WARNING` lines about skipped indicators or insufficient history, those indicators will be **missing** from the downstream feature matrix.
2. Query the DB to confirm every feature in the model `actual_selected` list has rows within the relevant lookback window (e.g. 35 days before `predict_date` for boundary prediction).
3. Only run the downstream script after confirming all features have data. A missing feature produces a cryptic sklearn error (`X has N features, but StandardScaler is expecting M`) that is expensive to diagnose after the fact.

### Write temp scripts correctly the first time

When writing a temporary Python script for DB inspection:

- Import all required modules at the top (`pandas as pd`, `numpy as np`, project modules). Do not rely on them being implicitly available.
- When filtering DataFrame columns for value checks (e.g. `df[val_cols] < 0`), ensure `val_cols` does **not** include non-numeric columns like `data_date` or `index_code` - this causes `TypeError: '<' not supported between instances of 'datetime.date' and 'int'`.
- Use `pd.to_numeric(series, errors="coerce")` before numeric comparisons if the column might contain mixed types.
- Delete the temp file after use: `Remove-Item _tmp_*.py -ErrorAction SilentlyContinue`.

