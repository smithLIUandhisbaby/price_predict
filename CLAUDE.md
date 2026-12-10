# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project context

Electricity-price prediction system (浙江电价预测 V4.0) — a rewrite of an older V3 service. It runs as command-line scripts (no API, no scheduler) against a KingbaseES database (PostgreSQL-compatible, accessed with `psycopg2`). Pure CPU stack (sklearn / LightGBM), no deep learning.

The repository covers **four end-to-end stages**: data cleaning (`pipeline/data/cleaner.py`), Pearson correlation analysis (`modeling/evaluation/correlation.py`), **model training** (`modeling/trainer.py` plus the base learners and runtime fusion algorithms), and **prediction** (`serving/predictor.py`, `serving/fusion_predictor.py`, `serving/emergency_predictor.py`). `src/serving/fallback/` is still an empty placeholder. Read `docs/代码架构说明.md` and `docs/核心算法实现详解.md` before extending the modeling/serving layers.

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
#   algorithm types: 1=GBR, 2=GBR_v2, 3=XGBoost(reserved), 4=LightGBM, 5=LSTM(reserved), 6=RandomForest, 7=IsotonicShortTerm(runtime), 8=TheilSenBagShort(runtime mapper), -1=LongShortFusion(runtime)

# Prediction for a given date
python scripts/predict.py --model-id <id> --algorithm <type> --predict-date YYYY-MM-DD [--correction-type 1|2|3] [--dry-run]

# Boundary-condition auto-correction for a given date (writes correction_type=2 rows)
python scripts/correct_boundary.py --model-id <id> --predict-date YYYY-MM-DD [--dry-run]

# Long-term: predict boundary conditions for D+2~D+7 (writes to predict_daily_long_detail)
python scripts/predict_boundary.py --model-id <id> --predict-date YYYY-MM-DD [--dry-run]

# Long-term: predict electricity prices for D+2~D+7 (reads from predict_daily_long_detail, writes to predict_long_detail)
python scripts/predict_long.py --model-id <id> [--algorithm <type>] --predict-date YYYY-MM-DD [--dry-run]
#   default algorithm is 4=LightGBM (writes confidence_type=1/2/3 via predict_interval); the runtime
#   algorithms 7/-1 are D+1-only (predict.py) and are rejected here

# Clean up model files (delete model files, logs, cache)
python scripts/cleanup_model.py --model-id <id> [--dry-run]

# Re-collect database schema documentation into docs/数据库信息.md
python scripts/collect_db_info.py
```

All business scripts share `src.common.kit.init_script`, which enforces `--model-id` and `--dry-run` flags. The `init_script` function also supports `extra_args` for script-specific flags (e.g. `--algorithm` in `train.py`, `--predict-date` and `--correction-type` in `predict.py`). Every script emits a JSON result `{"status":"success|failed","errorMsg":"..."}` on stdout. Exit code is non-zero on failure — keep this contract when adding new scripts; it is what the backend caller relies on.

`--dry-run` must compute everything but skip the final `INSERT`/`UPDATE`. Honor it when implementing new write paths.

### Database access

All DB calls go through `src/db/operations.py`, a thin facade over `src/db/pg_backend.py` (`psycopg2`, production KingbaseES or local PostgreSQL). Business code imports only from `operations.py` and never touches the backend module directly. Connection params come from the single `config.ini` (`[database]` host/port/database/user/password/schema + `[province] active`; template: `config.ini.example`); for local development, point it at a local PostgreSQL. The schema is resolved dynamically from `[database] schema` — there is no hardcoded province schema (see `src/db/schema.py` and `src/config/runtime.py`).

(The former CSV backend and the `scripts/csv/` local-dev wrappers were removed — the project now always connects to a real database.)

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

The `tests/test_common/`, `test_models/`, `test_ensemble/`, `test_prediction/`, `test_correction/`, `test_long_term/`, `test_sync/` directories mirror the `src/` layout. **Total: 575 passing tests** across data_rules, cleaner, correlation, trainer, base models (GBR/LightGBM/RandomForest/IsotonicShort/TheilSenBag), fusion ensemble (long_short_fusion, runtime_long_model, runtime_short_model, backtest), fusion_predictor, emergency_predictor, predictor, db_logger, correction, long_term, strategy registry, structure guard, config loader, and sync.

## Multi-Province Layout & Sync

This directory is the **Zhejiang province copy (sync target)**, not the neutral master. The master lives at `d:\CODE\python\datang\price_predict` and is the only place where common code (`src/`, `scripts/`, `tests/`, `experiment/`, `docs/`, `config/provinces/**`) is modified. Province directories consume the common code via `scripts/sync_province_code.py` (one-way master → province, hash-manifest divergence protection, `__pycache__` purge). Province directories keep their own `config.ini` (environment + DB credentials) / `tools/ssh_config.ini` / `model/` / `log/` / `experiment_local/` — sync never touches those.

To change common code: edit it in the master, run the full pytest suite there, then `sync_province_code.py --target <province> --dry-run` → apply, and re-run pytest + `validate_province_config.py` in the province directory. Zhejiang-only algorithm changes (emergency mode, long-short fusion, algorithm `7`, isotonic extrapolation, short-feature recompute) are maintained in this directory and must never be backported to the master. Local edits to whitelisted files make the next sync abort unless `--force` is passed.

See the module docstring in `scripts/sync_province_code.py` for the whitelist/blacklist, divergence semantics, and rollback conventions.

**Zhejiang** — long-short fusion (algorithm `7`=IsotonicShortTerm, `-1`=LongShortFusion; Stacking/HistoricalMean removed) is implemented in this directory only; see `docs/浙江算法改造.md`.

## Architecture and conventions that span multiple files

### Layered packages (`src/`)

```
common/    cross-cutting infra      (config, logging, crypto, errors, metrics, kit, db_logger)
db/        psycopg2 access          (connection pool, schema constants, column rules, operations)
pipeline/
  data/    load/clean/align         (cleaner.py — ffill, write clean table + record)
  features/sklearn Transformers     (planned, empty)
modeling/
  models/  base learners            (base.py + GBR/LightGBM/RandomForest/IsotonicShortTerm implemented; XGBoost/LSTM reserved)
  ensemble/ long-short fusion       (long_short_fusion.py + runtime_long_model.py + backtest.py — runtime algorithms 7/-1)
  evaluation/                       (correlation.py, trainer.py — 12-step orchestrator)
serving/   predict + fallback       (common.py shared helpers; predictor.py, fusion_predictor.py implemented; fallback/ empty)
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

### Schema resolution

`src/db/schema.py` resolves the active schema dynamically via `get_config().get_db_schema()` (from `config.ini [database] schema`, set per active province) — there is no hardcoded province schema and no per-tenant suffix mechanism (the legacy `VALID_SUFFIXES` / `touch_schema` / `get_tables_schema` API was removed; a structure-guard test enforces its absence).

When you add code that needs DB credentials, use the `Config` path (`get_db_connection_params()`), never hardcoded literals. The optional Fernet-encrypted credential mode (`encode=1`, `encoded_user`, `encoded_password` in `config.ini [database]`) is consumed via `src/common/crypto.py:self_decode`.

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
- `1` = GBRModel — `sklearn.ensemble.GradientBoostingRegressor` (replaced the original Lasso slot). Defaults `n_estimators=200, max_depth=6, learning_rate=0.05`; loss curve is a single in-sample MSE point; `fit_quantile()` with `loss='quantile'` enables interval prediction.
- `2` = GBRModel (GBR_v2) — same class as `1`; hyperparameters come from the per-model base_params, so the two slots train with different configured params.
- `3` = reserved for future XGBoost (not implemented).
- `4` = LightGBMModel — `lightgbm.LGBMRegressor` CPU tree model, no scaler. Records loss by predicting with increasing `num_iteration` snapshots.
- `5` = reserved for future LSTM (not implemented; project remains pure CPU / no deep learning for now).
- `6` = RandomForestModel — `sklearn.ensemble.RandomForestRegressor(oob_score=True)`, no scaler. Writes one OOB-MSE loss point.
- `7` = IsotonicShortTermModel — **runtime** algorithm (no offline pkl). `sklearn.isotonic.IsotonicRegression(increasing=True, out_of_bounds="clip")` fitted on-site on the pooled previous 3 days' (short_feature, target) curve pairs; predicts the predict day from its raw short-feature disclosure. Orchestrated by `src/serving/fusion_predictor.py:run_short_predict`.
- `8` = TheilSenBagShortTermModel — **runtime** short-leg mapper (no offline pkl, internal only; never written to `biz_price_model`). Exact Theil-Sen (median of all pairwise slopes, no sklearn random subsampling) + point-level bootstrap (B=30, fixed seed `20261021`); extrapolates naturally outside the training X range instead of clipping. Selected per `biz_price_model.type` via `short_mapper` / `short_mapper_by_type` (`day:theil_bag` enables it for the real-time target); instantiated only through `runtime_short_model._create_short_mapper`.
- `-1` = LongShortFusionModel — **runtime** long-short fusion (docs/浙江算法改造.md). `src/serving/fusion_predictor.py:run_fusion_predict` fits the isotonic short leg on-site, retrains a lag-feature LightGBM long leg on `[history_start, D-1]` (`src/modeling/ensemble/runtime_long_model.py`), derives inverse-error weights from a ~2K-day day-by-day backtest (`src/modeling/ensemble/backtest.py`), and writes point/upper/lower rows (`confidence_type=1/2/3`) with a residual-quantile interval. No offline artifact; `fit()`/`predict()` on the registry entry raise RuntimeError.

Offline algorithms (`1/2/4/6`) share the persistence path `model/{model_id}_{algorithm}.pkl` via `create_model(algorithm)`. `7`/`-1` are runtime-only: `train.py` validates the `[long_short_fusion]` settings, then writes placeholder training artifacts instead of training — one `biz_price_model_training` row (`accuracy=NULL`, `run_status='completed'`, `model_path=NULL`) plus a `biz_price_model_training_log` entry, while clearing stale loss-curve/training-detail rows for that `(model_id, algorithm)` left over from the old offline-era algorithms (7=HistoricalMean, -1=Stacking). For `-1` the placeholder additionally includes a training-view eval (`_fusion_training_eval`): (a) a long-leg LGBM loss curve — the same lag-feature LightGBM as the runtime long leg (`runtime_long_loss_curve`, in-sample MSE every 20 trees) written to `biz_price_model_training_loss_curve`; (b) a test-set replay — tail days reserved by `train_split` are each re-predicted with the full fusion pipeline (short leg fitted for that day, long leg retrained on [history start, D-1], online inverse-error weights, replay starting 2K days before the first test day), giving `accuracy = 1 - MAPE` in `biz_price_model_training` and per-day fused predictions in `biz_price_model_training_detail` (same tables/semantics as offline algorithms; fusion itself has no convergence process to show, and 7 writes no curve and no test-set detail). Both eval products are best-effort — insufficient history or a data error logs a WARNING and the placeholder record is still written with `accuracy=NULL` and no detail.

`_write_results` uses `delete_and_insert` (delete old + insert new) for idempotent overwrite by (model_id, algorithm).

### Serving module

`src/serving/predictor.py` mirrors trainer's data-loading layer: reads base params → resolves `data_point` (same four-layer fallback) → loads only the relevant columns → calls `model.predict()` → writes results to `biz_price_model_predict_detail` via `get_detail_column_mapping(data_point)`. The model file path follows the trainer convention: `model/{model_id}_{algorithm}.pkl`. `run_predict` also dispatches the runtime algorithms: `7` → `run_short_predict` and `-1` → `run_fusion_predict` (both in `src/serving/fusion_predictor.py`, D+1-only).

`src/serving/fusion_predictor.py` is the long-short fusion orchestrator (docs/浙江算法改造.md): `run_fusion_predict` loads raw (target, short_feature) curves from `[history_start, D_p]` (source NULL-first), fits the isotonic short leg on D_p−1 (falling back up to `short_train_fallback_days`), retrains the lag-feature LGBM long leg on `[history_start, D_p−1]`, runs the ~2K-day online backtest for inverse-error weights + residuals, fuses, and writes `confidence_type=1/2/3` via the shared interval writer. `run_short_predict` writes the standalone algorithm-7 point prediction. Degradation: one leg unavailable → pure other leg + WARNING; both unavailable → failed; no valid backtest days → equal weights + zero-width interval.

`src/serving/common.py` contains shared helpers used by both `predictor.py` and `long_term/long_predictor.py`: `load_model`, `load_base_params`, `load_model_config`, `load_feature_list`, `probe_predict_row_data_point`, `validate_predict_data`. All prediction modules import from this single source — don't duplicate these functions.

**Boundary-correction input contract** — `predict.py` accepts `--correction-type`:

| `correction_type` | Input feature source | Output `predict_detail.data_type` |
|---|---|---|
| `1` | Raw source rows from `biz_price_model_original_data` | `1` |
| `2` | Auto-corrected boundary rows from `biz_price_model_predict_daily_detail` | `2` |
| `3` | Manually-corrected boundary rows from `biz_price_model_predict_daily_detail` | `3` |

For `correction_type in (2, 3)`, only the configured boundary-condition indices in `config/provinces/<省>.ini:[correction_index_map]` are overridden; all other features still come from `biz_price_model_original_data` using the source-priority rule. `biz_price_model.type='dayPrev'` does not use correction and is downgraded to `correction_type=1`; real-time models (`type='day'`) can use correction. Auto-correction is generated by `scripts/correct_boundary.py` / `src.modeling.correction.runner` with the `stat_mean3` algorithm and writes `correction_type=2` rows.

**Confidence-type contract** — `biz_price_model_predict_detail.confidence_type` tags each row: `1` = point prediction, `2` = upper confidence bound, `3` = lower confidence bound. Offline base learners (GBR/LightGBM/RandomForest) write only `confidence_type=1` because they are point estimators; algorithm `7` (isotonic short) likewise writes only `1`. The long-short fusion (`algorithm=-1`) writes `confidence_type=1/2/3` in one idempotent snapshot (point + residual-quantile upper/lower from `run_fusion_predict`). `_write_predict_result` / `_write_predict_interval_result` delete by `(model_id, algorithm, data_date, data_type)` without filtering on `confidence_type`, so re-running the same correction source wipes any stale ensemble snapshot while keeping normal (`data_type=1`), auto-corrected (`2`), and manually-corrected (`3`) predictions side by side. Any future interval writer must use the SAME idempotency key so all three confidence rows for a given correction source stay consistent.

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

### Verified DB schema truths (deviations from `pg_backend.py` assumptions)

The actual DB schema differs from `src/db/pg_backend.py` assumptions in several places. Always check `information_schema.columns` before writing INSERT/UPDATE code:

| Table | Key truth |
|-------|-----------|
| `biz_arithmetic_relevance_original_data_clean_record` | LEGACY — no longer read or written. Old schema: `original_data_id`(bigint) + `clean_type`(varchar). |
| `biz_price_model_training_loss_curve` | `algorithm` is **varchar**, not `arithmetic_type`. Columns: id, model_id, algorithm, epoch_val, loss_val, mark, update_at. |
| `biz_price_model_training` | `run_status`(varchar), not `status`. `algorithm` is **smallint**. |
| `biz_price_model_training_detail` | Has **96 data columns** (`data0015..data2400`), **no** `data0000`. `algorithm` is **smallint**. For 24/48-point models, only the mapped subset of columns is populated (see `get_detail_column_mapping`). |
| `biz_price_model_predict_detail` | Same 96-column layout as `training_detail`, plus a `data_type smallint` column, a `confidence_type smallint` column, and a `predict_date date` column. `data_type` follows `predict.py --correction-type` 1:1 (`1` raw, `2` auto-corrected, `3` manually-corrected). `confidence_type`: `1` = point prediction (price), `2` = upper confidence bound, `3` = lower confidence bound. `predict_date` records the date the prediction was triggered (audit trail). Offline base learners write only `confidence_type=1`; the fusion layer (`algorithm=-1`) fills in `2`/`3`. **Idempotency key** for any writer here is `(model_id, algorithm, data_date, data_type)` — NOT including `confidence_type` — so normal, auto-corrected, and manually-corrected snapshots for the same day can coexist, while rerunning the same `data_type` replaces its full confidence snapshot. |
| `biz_price_model_predict_daily_detail` | Boundary-condition correction detail table. Actual schema (verified from `information_schema`): id PK, model_id bigint, data_date date, correction_type smallint default 1, index_code varchar, predict_date date, canonical 96 data columns `data0015..data2400`, create_at timestamp. **No `main_id`, no `detail_type`, no `data_type`; yes `index_code`.** `predict_date` records the date the correction was triggered (audit trail). Auto-correction writes one row per boundary index with `correction_type=2`; manual rows use `3`. Idempotency key: `(model_id, data_date, correction_type, index_code)`. |
| `biz_price_model_predict_daily_long_detail` | Long-term boundary-condition prediction table. Schema: id PK, model_id bigint, data_date date (D+k), predict_date date (trigger date D), index_code varchar, canonical 96 data columns `data0015..data2400`, create_at timestamp. **No correction_type, no algorithm, no data_type.** Written by `predict_boundary.py` using latest historical values. Idempotency key: `(model_id, data_date, index_code)`. |
| `biz_price_model_predict_long_detail` | Long-term electricity price prediction result table. Schema: id PK, model_id bigint, algorithm smallint, data_date date (D+k), canonical 96 data columns `data0015..data2400`, confidence_type smallint. Written by `predict_long.py` after reading boundary conditions from `predict_daily_long_detail`. The default LightGBM (`algorithm=4`) exposes `predict_interval()` and writes `confidence_type=1/2/3`; models without it write `1` only. The runtime algorithms `7`/`-1` are D+1-only and rejected by `predict_long.py`. Idempotency key: `(model_id, algorithm, data_date)` — no `data_type` dimension for long-term prediction. |
| `biz_price_model_training_arithmetic_base` | Key names: `train_split`, `test_split` (not `train_ratio`/`test_ratio`). The trainer reads `train_split` directly (with `train_ratio` as a legacy alias) via `_resolve_train_ratio`. |
| `biz_price_model_original_data` | Source-value table. Each row keyed by `(index_code, data_date, source)`. Canonical **96 data columns** `data0015..data2400` (15-min slots + 24:00 settlement, **no `data0000`**). `data_point` is **smallint** (`24`/`48`/`96`) — the row's non-null subset depends on this value. `source` is **smallint**: NULL = real value (preferred), `1` = ffill-cleaned value (fallback). Other columns: `id`(bigint PK), `data_label`(smallint), `update_at`(timestamp NOT NULL). No `org_id`. |
| `biz_price_model_training_log` | Columns: id(bigint PK), model_id(bigint), log_text(text), mark(varchar), update_at(timestamp). |

### Error hierarchy

All business errors derive from `BusinessException` in `src/common/errors.py`. Of particular note: `FallbackTriggeredException` carries a `strategy` field — when implementing `src/serving/fallback/`, raise it (don't swallow it) so upstream code can record which fallback fired.
