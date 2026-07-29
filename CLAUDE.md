# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project context

Electricity-price prediction system (浙江电价预测 V4.0) — a rewrite of an older V3 service. It runs as command-line scripts (no API, no scheduler) against a KingbaseES database (PostgreSQL-compatible, accessed with `psycopg2`). Pure CPU stack (sklearn / LightGBM / XGBoost / statsmodels), no deep learning.

The repository currently has **four end-to-end pipelines**: data cleaning (`cleaner.py`), Pearson correlation analysis (`correlation.py`), **model training** (`trainer.py` + Lasso model), and **prediction** (`serving/predictor.py`). The packages `src/pipeline/features/`, `src/modeling/ensemble/`, and `src/serving/fallback/` are placeholders (`__init__.py` only) and need to be built out following `docs/实施计划.md`. `docs/开发文档.md` is the design contract — read it before extending the modeling/ensemble layers.

The source-value table is **`biz_price_model_original_data`** (psts_zj_new schema). Cleaner does **not** write to a separate `_clean` table any more — it upserts ffill results back into the same source table tagged with `source = 1` (see "Wide-format data model" below).

## Running scripts

All entry points live in `scripts/` and are invoked from the project root so the `src.*` package imports resolve:

```bash
# Data cleaning (ffill on biz_price_model_original_data, writes source=1 rows back)
python scripts/clean_data.py --model-id <id> [--dry-run]

# Pearson correlation between target index_code and feature index_codes
python scripts/analysis_coef.py --model-id <id> [--dry-run]

# Model training
python scripts/train.py --model-id <id> --algorithm <type> [--dry-run]
#   algorithm types: 1=Lasso, 2=Ridge, 3=XGBoost(reserved), 4=LightGBM, 5=LSTM(reserved), 6=RandomForest, 7=HistoricalMean, -1=Stacking

# Prediction for a given date
python scripts/predict.py --model-id <id> --algorithm <type> --predict-date YYYY-MM-DD [--correction-type 1|2|3] [--dry-run]

# Boundary-condition auto-correction for a given date (writes correction_type=2 rows)
python scripts/correct_boundary.py --model-id <id> --predict-date YYYY-MM-DD [--dry-run]

# Long-term: predict boundary conditions for D+2~D+7 (writes to predict_daily_long_detail)
python scripts/predict_boundary.py --model-id <id> --predict-date YYYY-MM-DD [--dry-run]

# Long-term: predict electricity prices for D+2~D+7 (reads from predict_daily_long_detail, writes to predict_long_detail)
python scripts/predict_long.py --model-id <id> [--algorithm <type>] --predict-date YYYY-MM-DD [--dry-run]
#   default algorithm is -1=Stacking, which writes confidence_type=1/2/3

# Clean up model files (delete model files, logs, cache)
python scripts/cleanup_model.py --model-id <id> [--dry-run]

# Re-collect database schema documentation into docs/数据库信息.md
python scripts/collect_db_info.py
```

All business scripts share `src.common.kit.init_script`, which enforces `--model-id` and `--dry-run` flags. The `init_script` function also supports `extra_args` for script-specific flags (e.g. `--algorithm` in `train.py`, `--predict-date` and `--correction-type` in `predict.py`). Every script emits a JSON result `{"status":"success|failed","errorMsg":"..."}` on stdout. Exit code is non-zero on failure — keep this contract when adding new scripts; it is what the backend caller relies on.

`--dry-run` must compute everything but skip the final `INSERT`/`UPDATE`. Honor it when implementing new write paths.

### Local development with CSV backend

For local development without a KingbaseES connection, the project ships a CSV backend that mirrors the PostgreSQL interface. Wrapper scripts in `scripts/csv/` set `DB_BACKEND=csv` before importing the production script's `main()`, so the same business logic runs against CSV files in `data/` instead of the database.

```bash
# One-time: export DB tables to CSV (requires DB access, run on test server)
python scripts/csv/export_csv.py --output-dir ./data/

# Then run any pipeline locally with CSV backend
python scripts/csv/train.py --model-id <id> --algorithm <type>
python scripts/csv/predict.py --model-id <id> --predict-date YYYY-MM-DD
```

The backend switch lives in `src/db/operations.py` (env var `DB_BACKEND`) and routes to `src/db/csv_backend.py` (reads/writes `data/*.csv`) or `src/db/pg_backend.py` (PostgreSQL). Business code imports only from `operations.py` and never knows which backend is active.

**Production vs. local layout:**

| Directory | Purpose |
|-----------|---------|
| `scripts/` | Production entry points (PostgreSQL backend, default `DB_BACKEND=postgres`) |
| `scripts/csv/` | Local-dev wrappers + `export_csv.py` (CSV backend, `DB_BACKEND=csv`) |

The `data/` directory is gitignored -- populate it via `export_csv.py` before running CSV-mode scripts.

### Stdout discipline — one JSON line, no console logging

The backend listens to each script's stdout in real time and parses **exactly one line of JSON**: `{"status":"success|failed","errorMsg":"..."}`. Anything else on stdout/stderr breaks the parser.

**Rules for every business script** (`scripts/*.py` other than offline tools like `collect_db_info.py`):

- **No `print()`** anywhere except the final `print(json.dumps(result))` in the script entry point. Inside `src/` use `logger.*` only — never `print()`. The `correlation.py` dry-run that used to dump the coef table to stdout now writes it via `logger.info("[DRY-RUN] 系数明细:\n%s", df.to_string())`.
- **No console log handlers.** `src/common/logging.setup_logging()` attaches a `TimedRotatingFileHandler` to the root logger and **nothing else** — no `StreamHandler`. Specialized loggers (`get_train_logger`, etc.) also write to file only.
- **Per-script log file.** `init_script(description, logger_name, ...)` passes `logger_name` through to `setup_logging(script_name=...)`, so each entry point gets its own rotating file: `log/base/{logger_name}_{YYYY-MM-DD}.log` (midnight rotation, 30-day retention). Use a distinct `logger_name` per script (`"train"`, `"predict"`, `"clean_data"`, `"analysis_coef"`, ...).
- **Exit code carries failure.** `result["status"] == "failed"` → `sys.exit(1)`. The JSON line is still printed first so the backend can read `errorMsg`.
- **Warnings.** Third-party libs may emit warnings to stderr — suppress them at the script entry if they leak. Don't add new `warnings.warn(...)` calls that route to stderr.

If you find yourself wanting to `print()` something for debugging, use a `logger.debug(...)` or `logger.info(...)` instead and tail the per-script log file.

## Tests

`pytest` is the test runner. `tests/conftest.py` is currently empty; tests import directly from `src.*`.

```bash
pytest                                      # all tests
pytest tests/test_cleaner.py                # cleaner tests
pytest tests/test_models/test_lasso_model.py # Lasso model unit tests
pytest tests/test_cleaner.py::TestCleanForwardFill::test_partial_nan_fills_forward  # one case
pytest -k forward_fill                      # by name
```

The `tests/test_data/`, `test_features/`, `test_models/`, `test_ensemble/`, `test_prediction/`, `test_correction/`, `test_long_term/`, `test_fallback/` directories exist but are mostly empty — they mirror the planned layout in `docs/实施计划.md`. **Total: 192 passing tests** across data_rules, cleaner, correlation, trainer, base models (Lasso/Ridge/LightGBM/RandomForest/HistoricalMean), stacking ensemble, db_logger, predictor, correction, and long_term.

## Architecture and conventions that span multiple files

### Layered packages (`src/`)

```
common/    cross-cutting infra      (config, logging, crypto, errors, metrics, kit, db_logger)
db/        psycopg2 access          (connection pool, schema constants, column rules, operations)
pipeline/
  data/    load/clean/align         (cleaner.py — ffill, write clean table + record)
  features/sklearn Transformers     (planned, empty)
modeling/
  models/  base learners            (base.py + Lasso/Ridge/LightGBM/RandomForest/HistoricalMean implemented; XGBoost/LSTM reserved)
  ensemble/Stacking                 (stacking_model.py implemented; Champion/Challenger future)
  evaluation/                       (correlation.py, trainer.py — 12-step orchestrator)
serving/   predict + fallback       (common.py shared helpers; predictor.py implemented; fallback/ empty)
```

Scripts in `scripts/` are thin shells that parse args via `init_script`, call a `run_*` function from `src/`, and print the JSON result.

### Wide-format data model and dynamic data_point

The source-value table (`biz_price_model_original_data`) stores one row per `(index_code, data_date, source)` triple with the canonical **96 columns** `data0015..data2400`. There is **no `data0000`** — the day starts at 00:15 and the end-of-day settlement is the previous day's `data2400`. The detail tables (`training_detail`, `predict_detail`) share the same 96-column layout, so `get_all_columns()` is the single source of truth across read and write paths.

The `source` column on every source-value row tags provenance:

| `source` | Meaning |
|----------|---------|
| `NULL`   | Real upstream value (preferred) |
| `1`      | Manually filled / ffill-cleaned value (fallback) |

**Source-priority rule** — for any `(index_code, data_date)`, trainer/predictor/correlation prefer `source IS NULL` and fall back to `source = 1` only when the real-value row is missing. Implemented with `SELECT DISTINCT ON (index_code, data_date) ... ORDER BY ..., source NULLS FIRST`. The legacy `..._clean` / `..._clean_record` two-table scheme is no longer read; constants `TABLE_CLEAN` / `TABLE_CLEAN_RECORD` remain in `src/db/schema.py` only for backward-compatible imports.

`cleaner.py` reads `source IS NULL` rows, runs ffill, and writes the **full filled row** back into the same source table as a `source = 1` insert — old `source = 1` rows in the time window are deleted first for idempotency. There is no separate clean table any more.

Production deployments run any of three granularities, indicated by the `data_point` column (varchar `"24"`/`"48"`/`"96"`):

| `data_point` | Cadence | Non-null columns | Count |
|--------------|---------|------------------|-------|
| `24`         | hourly  | `data0100` .. `data2400` | 24 |
| `48`         | 30-min  | `data0030` .. `data2400` | 48 |
| `96`         | 15-min  | `data0015` .. `data2400` | 96 |

For lower cadences, the unused columns in the 96-wide row are simply `NULL`. Predictions for 24/48-point models write only to the mapped subset of the detail table; remaining columns stay `NULL`.

`src/db/data_rules.py` is the **single source of truth** for column rules:

- `get_all_columns()` — full 96-column list (`data0015..data2400`).
- `get_relevant_data_columns(data_point)` — the canonical non-null subset for 24/48/96 (slices `[3::4]`, `[1::2]`, `[0::1]` of the 96-list). Use this in every `SELECT`.
- `get_training_detail_columns()` / `get_predict_detail_columns()` — named aliases for the 96-column detail-table layout. Identical to `get_all_columns()`.
- `get_detail_column_mapping(data_point)` — index map from flat predictions to detail-column positions: `detail_cols[mapping[i]] == get_relevant_data_columns(data_point)[i]`. For 24-point, `mapping = [3, 7, 11, …, 95]`; 48-point, `[1, 3, …, 95]`; 96-point, `[0, 1, …, 95]`.
- `resolve_data_point(base_params, row_data_point=None, default=96)` — **the only function trainer/predictor/correlation should call to determine cadence**. Three-layer fallback:
  1. **L1 explicit** — `base_params['point']` from `biz_price_model_training_arithmetic_base`.
  2. **L2 row metadata** — the `data_point` column on a sample row (passed in as a scalar — int/varchar/None).
  3. **L3 default** — `default` (96 unless overridden).
  Invalid values at any layer are logged and skipped; the first valid value wins. There is no auto-detection from column distribution: the table is standardized and `data_point` is authoritative.

The legacy `get_data_columns(data_point)` returns `(cols, sql_str)` as a convenience wrapper around `get_relevant_data_columns` — new code should call `get_relevant_data_columns` directly.

**Probe pattern** for trainer/predictor/correlation: when `base_params['point']` is missing or non-numeric, a single `LIMIT 1` query against `TABLE_ORIGINAL` selects just the `data_point` column from one row, feeding L2 of the resolver. On the happy path (L1 hit) this query never runs.

**Long-predictor probe must use training time_slots, not predict_date.** `long_predictor.py` predicts D+2~D+7 (future dates that may have no rows in `original_data`). It must resolve `data_point` by calling `_probe_target_row_data_point(conn, target_code, time_slots)` — probing the **target index** within the model's **training time_slots**, identical to the trainer. Never probe the `predict_date` for long-term prediction: a future-date probe returns `None`, causing L2 to fail and L3 to fall back to default 96, which misaligns column mapping for 24/48-point models (predictions land in `data0015..data1200` instead of `data0030..data2400`).

### Database access pattern

`src/db/connection.py` exposes a single threaded `psycopg2.pool.ThreadedConnectionPool` (1 min / 5 max), with `get_connection(db_params)` returning a context manager that commits on success and rolls back on exception. Always use it as a context manager — releasing the connection is what returns it to the pool. The pool is created lazily on the first call and cached as a module-level singleton; call `close_all()` at process shutdown if you spawn long-running workers.

Use `psycopg2.extras.execute_values` for batch inserts (see `cleaner.py` for the canonical pattern). Direct ORM is intentionally out of scope — keep SQL explicit so KingbaseES quirks stay visible.

### Schema resolution — there are *two* mechanisms, and they disagree right now

1. **Module-level constants** in `src/db/schema.py` (`TABLE_MODEL`, `TABLE_ORIGINAL`, ...) hard-code the `psts_zj_new` schema. The implemented scripts (`cleaner.py`, `correlation.py`, `trainer.py`, `predictor.py`) use these.
2. **The three-INI design** in `src/common/config.py` (`get_db_connection_params`, `touch_schema(table, suffix)`, `get_tables_schema(suffix)`) is meant to support multiple deployment "suffixes" (`base`, `fire`, `newpower`, `market`) that map the same logical tables to different schemas. The INI files exist now in `config/` — `config.ini`, `config/database_config.ini`, `config/script_config.ini`. `Config` falls back to empty/default values, and DB credentials are currently provided by `database_config.ini`.

When you add code that needs DB credentials or per-tenant schemas, use the `Config` path (not the hardcoded constants), and create the missing INI files in `config/` rather than baking literals in. See `VALID_SUFFIXES` in `src/common/config.py` for the expected suffix vocabulary. `database_config.ini` is also where the optional Fernet-encrypted credential mode (`encode=1`, `encoded_user`, `encoded_password`) is consumed via `src/common/crypto.py:self_decode`.

### Model status / time-window contract

The `biz_price_model` row drives everything via two columns:

- `time_slots` — a JSON array `[{"startDate":"...","endDate":"..."}, ...]` of date ranges. Parse with `src.common.kit.parse_time_slots` (accepts both str and already-parsed list), and turn it into a WHERE clause with `src.db.schema.build_time_condition` (returns `1=0` for an empty list, which is the correct short-circuit). Don't reinvent these two helpers — every downstream pipeline must consume the *same* slots.
- `biz_price_model_src_index.model_id` joins to give the per-model list of feature `index_code`s. Correlation analysis filters this further with `actual_selected = true`.

After a successful run, `cleaner.py` writes a JSON summary back to `biz_price_model.clean_type_result` and flips `clean_type='1'`. Preserve this contract — the backend polls these columns.

The `clean_type_result` is a JSON array:
```json
[{"title": "指标值完整性", "value": "N 条", "status": "finish"},
 {"title": "零值清洗", "value": "N 条", "status": "finish"}]
```
Updated via `UPDATE ... SET clean_type_result = %s::jsonb`.

### Training module

`src/modeling/trainer.py` implements a 12-step training orchestrator (`run_train`):

1. Read base params from `biz_price_model_training_arithmetic_base`
2. Read model config (target_index_code, time_slots) from `biz_price_model`
3. Read feature list (`actual_selected=true`) from `biz_price_model_src_index`
   → **Resolve `data_point` via `resolve_data_point()`** (probes one row if L1 missing)
4. Load data from `biz_price_model_original_data` with source priority (`source IS NULL` preferred, `source = 1` as per-date fallback via `DISTINCT ON ... ORDER BY ..., source NULLS FIRST`)
5. Build X, y (melt → pivot → dropna → numpy, **each cadence point** = one sample)
6. Chronological date-based train/test split (not random)
7. Create model via shared algorithm factory (`src.modeling.models.create_model`)
8. Train + write loss curve (delete old, then insert)
9. Predict on test set → `selfdefine_smape` → accuracy
10. Write results to `biz_price_model_training` + `biz_price_model_training_detail`
    (uses `get_detail_column_mapping(data_point)` to place predictions in the correct columns; unmapped detail columns are left NULL)
11. Re-train on all data (train + test)
12. Save model to `model/{model_id}_{algorithm}.pkl`

**Algorithm registry** (single source of truth: `src/modeling/models/__init__.py:create_model`):
- `1` = LassoModel — `sklearn.linear_model.Lasso(warm_start=True)` with incremental `max_iter` for per-epoch MSE loss tracking. Uses `StandardScaler`. Persists `(model, scaler)` tuple via joblib.
- `2` = RidgeModel — `sklearn.linear_model.Ridge(alpha=10.0 default)` with `StandardScaler`. Closed-form solver; writes one train-MSE loss point.
- `3` = reserved for future XGBoost (not implemented; docs/算法实现.md warns not to stack XGBoost together with LightGBM by default).
- `4` = LightGBMModel — `lightgbm.LGBMRegressor` CPU tree model, no scaler. Records loss by predicting with increasing `num_iteration` snapshots.
- `5` = reserved for future LSTM (not implemented; project remains pure CPU / no deep learning for now).
- `6` = RandomForestModel — `sklearn.ensemble.RandomForestRegressor(oob_score=True)`, no scaler. Writes one OOB-MSE loss point.
- `7` = HistoricalMeanModel — time-slot historical mean baseline; ignores X and predicts per-slot averages, mainly for benchmark/diagnostics.
- `-1` = StackingModel — fusion model in `src/modeling/ensemble/stacking_model.py`. Manual fixed-size rolling-window OOF generation (no random K-fold), Ridge meta-model, and OOF residual 5%/95% interval deltas. Persisted as one file `model/{model_id}_-1.pkl` containing base learners + meta model + interval metadata. `predict.py --algorithm -1` writes point/upper/lower rows (`confidence_type=1/2/3`); old model files without interval metadata fall back to base-model prediction spread until retrained.

All train/predict/long-predict load paths must use `create_model(algorithm)`, not hard-code `LassoModel`, so every algorithm shares the same persistence path `model/{model_id}_{algorithm}.pkl`.

`_write_results` uses `delete_and_insert` (delete old + insert new) for idempotent overwrite by (model_id, algorithm).

### Serving module

`src/serving/predictor.py` mirrors trainer's data-loading layer: reads base params → resolves `data_point` (same four-layer fallback) → loads only the relevant columns → calls `model.predict()` → writes results to `biz_price_model_predict_detail` via `get_detail_column_mapping(data_point)`. The model file path follows the trainer convention: `model/{model_id}_{algorithm}.pkl`.

`src/serving/common.py` contains shared helpers used by both `predictor.py` and `long_term/long_predictor.py`: `load_model`, `load_base_params`, `load_model_config`, `load_feature_list`, `probe_predict_row_data_point`, `validate_predict_data`. All prediction modules import from this single source — don't duplicate these functions.

**Boundary-correction input contract** — `predict.py` accepts `--correction-type`:

| `correction_type` | Input feature source | Output `predict_detail.data_type` |
|---|---|---|
| `1` | Raw source rows from `biz_price_model_original_data` | `1` |
| `2` | Auto-corrected boundary rows from `biz_price_model_predict_daily_detail` | `2` |
| `3` | Manually-corrected boundary rows from `biz_price_model_predict_daily_detail` | `3` |

For `correction_type in (2, 3)`, only the configured boundary-condition indices in `config/script_config.ini:[correction_index_map]` are overridden; all other features still come from `biz_price_model_original_data` using the source-priority rule. `biz_price_model.type='dayPrev'` does not use correction and is downgraded to `correction_type=1`; real-time models (`type='day'`) can use correction. Auto-correction is generated by `scripts/correct_boundary.py` / `src.modeling.correction.runner` with the `stat_mean3` algorithm and writes `correction_type=2` rows.

**Confidence-type contract** — `biz_price_model_predict_detail.confidence_type` tags each row: `1` = point prediction, `2` = upper confidence bound, `3` = lower confidence bound. Base learners (Lasso/Ridge/LightGBM/RandomForest/HistoricalMean) write only `confidence_type=1` because they are point estimators. Stacking (`algorithm=-1`) exposes `predict_interval()` and `predict.py` writes `confidence_type=1/2/3` in one idempotent snapshot. `_write_predict_result` / `_write_predict_interval_result` delete by `(model_id, algorithm, data_date, data_type)` without filtering on `confidence_type`, so re-running the same correction source wipes any stale ensemble snapshot while keeping normal (`data_type=1`), auto-corrected (`2`), and manually-corrected (`3`) predictions side by side. Any future interval writer must use the SAME idempotency key so all three confidence rows for a given correction source stay consistent.

### DB Logger (`src/common/db_logger.py`)

`TrainingLogger(model_id)` collects human-readable training milestones in memory and writes them to `biz_price_model_training_log` on `finish()`.

**API:**
- `.start(title)` — banner header
- `.section(name)` — begin a section
- `.info(message)` — log line
- `.finish_section(name, accuracy=None)` — end section, optional accuracy percentage
- `.finish(db_params)` — flush all accumulated log lines to DB via `insert_dataframe`

**Integration:** `run_train()` in `trainer.py` creates a `TrainingLogger` at the top, calls `.section()` / `.info()` / `.finish_section()` at each of the 12 steps, and writes the log on success (outside the main try/except — a log write failure does NOT flip a successful training to `"failed"`). On failure, the error is appended and the log is written in a nested try/except.

**Table:** `psts_zj_new.biz_price_model_training_log` — columns: id (bigint PK), model_id (bigint), log_text (text), mark (varchar), update_at (timestamp).

### Metrics

`src/common/metrics.py` defines `smape`, `wmape`, `selfdefine_smape`, `compute_mape`, `rmse`, `mae`, plus `compute_all_metrics()` (returns all six in one dict) and `segment_error()` for per-segment evaluation over the day's prediction points. `numpy` is imported lazily inside each function on purpose so the module imports clean before deps are installed — keep that pattern when adding metrics.

### Logging

`src.common.logging.setup_logging(log_dir, suffix, script_name)` is called once by `init_script` and attaches a single `TimedRotatingFileHandler` (no `StreamHandler`) to the root logger, writing to `log/{suffix}/{script_name}_{YYYY-MM-DD}.log`. After that, modules grab named loggers with `get_logger(name)`. Specialized rotating file loggers (`get_train_logger`, `get_predict_logger`, `get_fallback_logger`, `get_error_logger`) write to their own `log/{suffix}/{stem}_{YYYY-MM-DD}.log` with midnight rotation and 30-day retention. **No console output anywhere** — see "Stdout discipline" above. Use these specialized loggers — don't add new rotating handlers ad hoc.

### Verified DB schema truths (deviations from `queries.py` assumptions)

The actual DB schema differs from `src/db/queries.py` assumptions in several places. Always check `information_schema.columns` before writing INSERT/UPDATE code:

| Table | Key truth |
|-------|-----------|
| `biz_arithmetic_relevance_original_data_clean_record` | LEGACY — no longer read or written. Old schema: `original_data_id`(bigint) + `clean_type`(varchar). |
| `biz_price_model_training_loss_curve` | `algorithm` is **varchar**, not `arithmetic_type`. Columns: id, model_id, algorithm, epoch_val, loss_val, mark, update_at. |
| `biz_price_model_training` | `run_status`(varchar), not `status`. `algorithm` is **smallint**. |
| `biz_price_model_training_detail` | Has **96 data columns** (`data0015..data2400`), **no** `data0000`. `algorithm` is **smallint**. For 24/48-point models, only the mapped subset of columns is populated (see `get_detail_column_mapping`). |
| `biz_price_model_predict_detail` | Same 96-column layout as `training_detail`, plus a `data_type smallint` column, a `confidence_type smallint` column, and a `predict_date date` column. `data_type` follows `predict.py --correction-type` 1:1 (`1` raw, `2` auto-corrected, `3` manually-corrected). `confidence_type`: `1` = point prediction (price), `2` = upper confidence bound, `3` = lower confidence bound. `predict_date` records the date the prediction was triggered (audit trail). Lasso (base learner) writes only `confidence_type=1`; the ensemble layer is expected to fill in `2`/`3`. **Idempotency key** for any writer here is `(model_id, algorithm, data_date, data_type)` — NOT including `confidence_type` — so normal, auto-corrected, and manually-corrected snapshots for the same day can coexist, while rerunning the same `data_type` replaces its full confidence snapshot. |
| `biz_price_model_predict_daily_detail` | Boundary-condition correction detail table. Actual schema (verified from `information_schema`): id PK, model_id bigint, data_date date, correction_type smallint default 1, index_code varchar, predict_date date, canonical 96 data columns `data0015..data2400`, create_at timestamp. **No `main_id`, no `detail_type`, no `data_type`; yes `index_code`.** `predict_date` records the date the correction was triggered (audit trail). Auto-correction writes one row per boundary index with `correction_type=2`; manual rows use `3`. Idempotency key: `(model_id, data_date, correction_type, index_code)`. |
| `biz_price_model_predict_daily_long_detail` | Long-term boundary-condition prediction table. Schema: id PK, model_id bigint, data_date date (D+k), predict_date date (trigger date D), index_code varchar, canonical 96 data columns `data0015..data2400`, create_at timestamp. **No correction_type, no algorithm, no data_type.** Written by `predict_boundary.py` using latest historical values. Idempotency key: `(model_id, data_date, index_code)`. |
| `biz_price_model_predict_long_detail` | Long-term electricity price prediction result table. Schema: id PK, model_id bigint, algorithm smallint, data_date date (D+k), canonical 96 data columns `data0015..data2400`, confidence_type smallint. Written by `predict_long.py` after reading boundary conditions from `predict_daily_long_detail`. Base learners write `confidence_type=1`; Stacking (`algorithm=-1`, default) writes `confidence_type=1/2/3`. Idempotency key: `(model_id, algorithm, data_date)` — no `data_type` dimension for long-term prediction. |
| `biz_price_model_training_arithmetic_base` | Key names: `train_split`, `test_split` (not `train_ratio`/`test_ratio`). The trainer reads `train_split` directly (with `train_ratio` as a legacy alias) via `_resolve_train_ratio`. |
| `biz_price_model_original_data` | Source-value table. Each row keyed by `(index_code, data_date, source)`. Canonical **96 data columns** `data0015..data2400` (15-min slots + 24:00 settlement, **no `data0000`**). `data_point` is **smallint** (`24`/`48`/`96`) — the row's non-null subset depends on this value. `source` is **smallint**: NULL = real value (preferred), `1` = ffill-cleaned value (fallback). Other columns: `id`(bigint PK), `data_label`(smallint), `update_at`(timestamp NOT NULL). No `org_id`. |
| `biz_price_model_training_log` | Columns: id(bigint PK), model_id(bigint), log_text(text), mark(varchar), update_at(timestamp). |

### Error hierarchy

All business errors derive from `BusinessException` in `src/common/errors.py`. Of particular note: `FallbackTriggeredException` carries a `strategy` field — when implementing `src/serving/fallback/`, raise it (don't swallow it) so upstream code can record which fallback fired.
