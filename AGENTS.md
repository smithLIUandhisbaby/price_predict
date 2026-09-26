# Repository Guidelines

Electricity-price prediction system (浙江电价预测 V4.0). Pure-CPU ML stack (scikit-learn / LightGBM / XGBoost / statsmodels) backed by a KingbaseES (PostgreSQL-compatible) database via `psycopg2`. Runs as command-line scripts only - no API, no scheduler, no deep learning.

## Project Structure & Module Organization

```
scripts/     Production entry points (thin CLI shells): train.py, predict.py, clean_data.py, ...
src/
  common/    config, logging, metrics, errors, db_logger
  db/        connection pool, schema constants, data_rules, operations
  pipeline/  data/cleaner.py (ffill), features/ (planned)
  modeling/  trainer.py, models/ (base learners), ensemble/, evaluation/, long_term/ (+ weather/, boundary_strategies/), correction/
  serving/   predictor.py, common.py, fallback/ (planned)
tests/       pytest suite mirroring src/ layout
config/      Province business configs (config/provinces/*.ini)
model/       serialized models {model_id}_{algorithm}.pkl + weather_{index_code}.pkl (gitignored)
docs/        design contracts and dev docs (Chinese)
log/         rotating per-script logs (gitignored)
```

## Build, Test, and Development Commands

Invoke every script from the repo root so `src.*` imports resolve. All accept `--dry-run`.

Production (remote KingbaseES via `config.ini`):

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

Production entry points read all connection params from the single `config.ini` (`[database]` host/port/database/user/password/schema). `scripts/collect_db_info.py` is a DB-inspection utility that writes `docs/数据库信息.md` and takes no `--model-id`.

For local development, point `config.ini [database]` at a local PostgreSQL (e.g. `localhost:54321/psts_zj`, schema `psts_zj_new`) and run the same `scripts/*.py` entry points.

Algorithm codes: `1`=GBR, `2`=GBR_v2, `4`=LightGBM, `6`=RandomForest, `7`=IsotonicShortTerm (runtime isotonic short-term), `-1`=LongShortFusion (runtime long-short fusion, D+1 production slot). `7`/`-1` are **runtime algorithms**: no offline `model/*.pkl`, both legs are fitted on-site during prediction, and they require a `[long_short_fusion]` section in `config/provinces/*.ini` (missing/disabled section -> loud failure). `train.py` for them writes placeholder training artifacts (training record + training log) instead of training; for `-1` it additionally writes a long-leg LGBM loss curve and a test-set replay (tail days after `train_split` re-predicted with the full fusion pipeline -> `accuracy = 1 - MAPE` in `biz_price_model_training` + per-day rows in `biz_price_model_training_detail`; eval failure falls back to `accuracy=NULL`; 7 writes no curve and no test-set detail). **Emergency mode:** `[long_short_fusion] emergency_short_only = true` reroutes `-1` to pure isotonic output (pool the previous 3 days' (short_feature, price) pairs, NaN-only filtering, no quality gates) + out-of-sample replay residual interval; LGBM fallbacks: correction-trigger (type 2/3) prefers offline algorithm 4, isotonic failure prefers the runtime LGBM leg; emergency training eval replays the emergency semantics per test day (no loss curve). **Short-dataset end offset:** for `biz_price_model.type = 'day'` (real-time price target) the short-term dataset ends at D-2 instead of D-1 (window whole-shifted, length unchanged, D-1 excluded across all short legs — emergency pooling, fusion/single-day fit + fallback, algorithm 7, and all replays), via `short_dataset_end_offset` in `runtime_short_model.py`; other types ('dayPrev'/NULL) keep D-1. See [实时电价预测修改](./docs/实时电价预测修改.md). See [浙江算法改造](./docs/浙江算法改造.md) and [应急版本](./docs/应急版本.md).

## Database Backend & Data Flow

`src/db/operations.py` is a thin facade re-exporting `src/db/pg_backend.py` (real `psycopg2`, production KingbaseES or local PostgreSQL). Business code under `src/` imports only from `operations.py`. (The former CSV backend and `scripts/csv/` wrappers were removed.)

Production deployment requires editing one file: `config.ini` (`[database]` host/port/database/schema/user/password + `[province] active`; template: `config.ini.example`). The DB schema is resolved dynamically from `config.ini [database] schema` via `src/db/schema.py` (no hardcoded province; missing key is a hard error). The connection pool is created on first use and reused for the process lifetime, so a DB switch requires restarting the script. See [本地数据库开发与生产部署指南](./docs/本地数据库开发与生产部署指南.md) for the full data-flow and deployment notes.

## Multi-Province Layout & Sync

**本目录是浙江省的省目录副本（sync target），不是主库。** 真正的主库（neutral master）在 `d:\CODE\python\datang\price_predict`，是公共代码唯一的修改点。本目录通过主库的 `scripts/sync_province_code.py` 接收公共代码，并在浙江公共代码之上叠加了浙江特有的算法改动（应急模式 / 长期-短期融合等，见 `docs/应急版本.md`）。

> **硬规则（不可违反）：浙江版本的代码只在浙江目录内维护，任何情况下都不得推送到主库目录 `d:\CODE\python\datang\price_predict`。**
> 具体包括：不把浙江当主库运行同步脚本、不把浙江的改动反向写回主库、不使用 `--force`/`cp`/`rsync`/手工拷贝把浙江的 `src/`、`scripts/`、`tests/`、`docs/` 等覆盖回主库。浙江的算法改动若需回流主库，必须由主库侧把关、逐文件显式决定，Agent 不得擅自执行。

父级目录同时存在如下省目录副本（供理解拓扑，不得反推主库）：

- **Province-only files (sync never touches):** `config.ini` (environment + DB credentials), `tools/ssh_config.ini` (deployment credentials), `model/`, `log/`, `cache/`, `experiment_local/`, `docs/数据库信息.md`, `.trae/`, `.git/`, and any other province-specific assets.
- **Sync whitelist (master → province, one-way):** `src/**`, `scripts/**`, `tests/**`, `experiment/**`, `docs/**` (excluding `数据库信息.md`), `tools/**` (excluding `tools/ssh_config.ini`), `pytest.ini`, `.gitattributes`, `.gitignore`, `config.ini.example`, `CLAUDE.md`, `AGENTS.md`, `DEPLOY.md`, `config/provinces/**`.

Sync flow (`scripts/sync_province_code.py`, run from the master root):

```bash
python scripts/sync_province_code.py --target yunnan --dry-run   # review the plan first
python scripts/sync_province_code.py --target yunnan            # apply (use --force to override divergence)
python scripts/sync_province_code.py --target all                # every province
```

Divergence protection: the master keeps `.sync/<province>.json` (relpath → sha256). If a file in the province directory no longer matches the recorded hash (i.e. someone edited common code in place there), sync aborts with the file list unless `--force` is passed. Sync also purges `__pycache__` under `src/`/`scripts/`/`tests/` in the target.

Province onboarding: copy a `config/provinces/*.ini` template in the master, fill in the business sections (`[correction_index_map]`, `[mid_long_boundary_*]`, `[boundary_required_groups]`, weather sections, optional `[puwld_correction]`), point the province directory's `config.ini` at its DB (copy from `config.ini.example`), then run `validate_province_config.py` in the province directory. Back up the whole province directory before the first sync; rollback = copy the backup back.

Full details: [docs/省份同步机制.md](./docs/省份同步机制.md).

## Coding Style & Naming Conventions

- Python 3, 4-space indentation, LF line endings (enforced via `.gitattributes`).
- `snake_case` functions/variables, `PascalCase` classes, `UPPER_SNAKE` constants.
- Type hints and docstrings on public functions; lazy-import `numpy` inside metric functions.
- No formatter or linter configured - match the surrounding style.

## Testing Guidelines

Framework: `pytest`. Tests mirror the `src/` subpackage layout. Classes are `Test*`, methods are `test_<behavior>`.

```bash
pytest                                   # full suite (380 tests)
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

- **硬规则——本目录是浙江省目录，不是主库：** 严禁把浙江代码推送到主库 `d:\CODE\python\datang\price_predict`。不运行/不修改本目录的 `sync_province_code.py` 来“同步浙江到其它目录”，也不以任何方式把浙江的 `src/`/`scripts/`/`tests/` 等拷贝覆盖回主库。如需回流，向用户说明并等待显式决定。
- **Stdout contract:** every business script prints exactly one JSON line `{"status":"success|failed","errorMsg":"..."}` and exits non-zero on failure. Never `print()` inside `src/` - use `logger.*` only.
- **`--dry-run`:** compute everything but skip the final INSERT/UPDATE. Honor it on every new write path.
- **`--model-id`** is mandatory for all business scripts.
- **Models** load/save via `create_model(algorithm)` to `model/{model_id}_{algorithm}.pkl`; never hard-code model classes.
- **Weather-driven boundary:** `predict_boundary.py` dispatches weather-sensitive indices (configured in `[weather_boundary_strategy]`) to `WeatherDrivenStrategy` (forecast weather -> index curve via `model/weather_{index_code}.pkl`); falls back to `mean3`/reuse-latest if the weather model is missing or no forecast weather exists. Train via `scripts/train_weather_model.py --index-code <code>`. Strictly exogenous (weather + time-of-day only).
- **Database backend:** all DB calls go through `src/db/operations.py`, which re-exports `src/db/pg_backend.py` (`psycopg2` only). For local dev, point `config.ini [database]` at a local PostgreSQL.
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

