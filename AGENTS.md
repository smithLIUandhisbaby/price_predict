# Repository Guidelines

Electricity-price prediction system (浙江电价预测 V4.0). Pure-CPU ML stack (scikit-learn / LightGBM) backed by a KingbaseES (PostgreSQL-compatible) database via `psycopg2`. Runs as command-line scripts only - no API, no scheduler, no deep learning.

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

Algorithm codes: `1`=GBR, `2`=GBR_v2, `4`=LightGBM, `6`=RandomForest, `7`=IsotonicShortTerm (runtime isotonic short-term), `8`=TheilSenBagShort (runtime exact Theil-Sen + point-level bootstrap short-term mapper, internal only), `-1`=LongShortFusion (runtime long-short fusion, D+1 production slot). `7`/`8`/`-1` are **runtime algorithms**: no offline `model/*.pkl`, both legs are fitted on-site during prediction, and they require a `[long_short_fusion]` section in `config/provinces/*.ini` (missing/disabled section -> loud failure). `train.py` for them writes placeholder training artifacts (training record + training log) instead of training; for `-1` it additionally writes a long-leg LGBM loss curve and a test-set replay (tail days after `train_split` re-predicted with the full fusion pipeline -> `accuracy = 1 - MAPE` in `biz_price_model_training` + per-day rows in `biz_price_model_training_detail`; eval failure falls back to `accuracy=NULL`; 7 writes no curve and no test-set detail). **Emergency mode:** `[long_short_fusion] emergency_short_only = true` reroutes `-1` to pure short-model output (pool the previous 3 days' (short_feature, price) pairs, NaN-only filtering, no quality gates) + out-of-sample replay residual interval; the short mapper is resolved per `biz_price_model.type` via `short_mapper` (default `isotonic`, clip) / `short_mapper_by_type` (e.g. `day:theil_bag` = exact Theil-Sen + point-level bootstrap, B=30 fixed seed); LGBM fallbacks: correction-trigger (type 2/3) prefers offline algorithm 4, short-model failure prefers the runtime LGBM leg; emergency training eval replays the emergency semantics per test day (no loss curve). **Short-dataset end day (sliding):** for `biz_price_model.type = 'day'` (real-time price target) the short-term dataset end day slides on D-1 target-price availability — ends at D-1 when the D-1 target curve is present (any non-NaN value), otherwise at D-2 (window length unchanged, only the end day slides; resolved per construction day across all short legs — emergency pooling + replay residual interval, fusion/single-day fit + fallback, algorithm 7, and all replays), via `resolve_short_end_offset` (actual) / `short_dataset_end_offset` (load-window upper bound, still 2 for `'day'`) in `runtime_short_model.py`; other types ('dayPrev'/NULL) always end at D-1. See [浙江算法改造](./docs/浙江算法改造.md) and [核心算法实现详解](./docs/核心算法实现详解.md).

## Database Backend & Data Flow

`src/db/operations.py` is a thin facade re-exporting `src/db/pg_backend.py` (real `psycopg2`, production KingbaseES or local PostgreSQL). Business code under `src/` imports only from `operations.py`. (The former CSV backend and `scripts/csv/` wrappers were removed.)

Production deployment requires editing one file: `config.ini` (`[database]` host/port/database/schema/user/password + `[province] active`; template: `config.ini.example`). The DB schema is resolved dynamically from `config.ini [database] schema` via `src/db/schema.py` (no hardcoded province; missing key is a hard error). The connection pool is created on first use and reused for the process lifetime, so a DB switch requires restarting the script. See [代码架构说明](./docs/代码架构说明.md) for the full data-flow and deployment notes.

## 数据情况、口径与结论（浙江）

### 生产数据库（KingbaseES）

Schema 由 `config.ini [database] schema` 动态解析（当前浙江为 `psts_zj_new`，气象在 `psts_zj_pg`）。完整表结构见 `docs/数据库信息.md`（由 `scripts/collect_db_info.py` 生成）。

- `biz_price_model` — 模型注册表。关键字段：`type`（`dayPrev`=日前电价目标，`day`=实时电价目标）、`data_point`（24/48/96）、`target_index_code`（目标电价在原始表中的 index_code，**由 DB 行决定，禁止硬编码**）、`time_slots`（训练日期区间 JSON）、`plant_type`、`use_flag`。
- `biz_price_model_original_data` — 目标电价原始曲线。按 `(index_code, data_date, data_point)` 一行一条宽表记录，96 列为 `data0015`…`data2400`（varchar）；**没有 `data0000`**，00:00 归入前一日的 `data2400`。24/48 点模型只填充对应子集列，其余列为 NULL。
- `biz_arithmetic_relevance_original_data`（清洗副本 `_clean`）— 外生指标/边界条件原始曲线，布局同上；模型特征由 src_index 映射表（`biz_price_model_src_index` / `biz_arithmetic_relevance_src_index`）指定的 index_code 读取。
- `biz_price_model_training` / `biz_price_model_training_detail` / `biz_price_model_training_loss_curve` / `biz_price_model_training_log` — 训练记录（accuracy、algorithm、run_status、model_path）、逐日训练视图预测、损失曲线、训练日志。
- `biz_price_model_predict_detail` — 预测结果宽表。幂等键为 `(model_id, algorithm, data_date, data_type)`，`data_type` 与修正来源一致（1=原始边界、2=自动修正、3=人工修正）；`confidence_type` 1/2/3 分别表示点预测/区间上限/区间下限。重跑按幂等键整组替换；`data_point` 只决定写入哪些时间列，不参与幂等键。
- `biz_price_model_predict_daily_detail` — 按 `(model_id, data_date, correction_type, index_code)` 保存逐日曲线；`correction_type=2` 为短特征重算后的预测日曲线（备查）。
- `psts_zj_pg.biz_energy_renewal_mete_data`（`[weather_source]`）— 气象预报数据（辐照度/温度/风速/风向/降水，含城市维度），用于天气驱动的边界预测；严格外生，只用气象+时段。

### 历史数据集（仅实验/回放，生产不读取）

路径 `D:\CODE\python\datang\ZHEJIANG\浙江电价预测数据`：

- `统一结算点电价`：48 点/日（2024-01-01~2026-07-20）+ `新增数据\电价.xlsx`（2026-07-21~08-05）。
- `交易中心披露预测边界条件`：96 点/日（外来电/光伏/风电/系统负荷/发电总出力/固定机组计划/新能源）；`实际边界条件`：96 点/日。
- 补充数据：`8~10月电价补充数据.xlsx`（2026-08-01~10-20，长表含日前+实时）、`8-10月边界条件补充.xlsx`（同区间 9 类边界）；补充段**覆盖同日期旧值**。原始数据集不含 2026 年 9~10 月。
- `数据说明.md` 仅 3 行口径：预测边界 D 日披露 D+1；实际边界 D 日汇总；气象 D+1~D+15。

### 关键口径

- 电价单位统一为 **元/MWh**；目标曲线按 `data_point` 为 24/48/96 点。
- 时间列：`data0015`=00:15，`data2400`=24:00，无 `data0000`。
- 竞价空间（浙江短特征）`ZJ_PU_djycjjkj_a = 系统负荷 − 光伏总出力 − 风电总出力 − 外来电 − 固定机组出力计划`（`[computed_boundary_formula]`）。
- `recompute_short_feature=true`：短腿拟合前重算窗口内每日竞价空间；外来电（puwld）先做异常检测（日中位数阈值、负荷比例阈值、卡值唯一值占比），仅异常曲线用前 3 天**非异常**曲线的逐点均值替换，正常曲线保留。
- 目标类型：`dayPrev`=日前电价（D 日披露 D+1）；`day`=实时电价（实际值 D 日汇总，价格链路滞后一天）。`type='day'` 时短期数据集结束日按 D-1 目标电价可得性在 D-1/D-2 间滑动（窗口长度不变），其他类型恒为 D-1。
- **可信建模区间从 2025-04-01 开始**：2024-01~2024-04 电价为全零；固定机组出力计划至 2025-02 仍全零，无法重建竞价空间。更早数据只能用于非竞价空间类实验。

### 数据质量与评估结论（已由回放验证）

- **原始 1-MAPE 在浙江跨季不可用**：午间近零/负电价使分母爆炸（2024-06 各算法的月度 1-MAPE 均为 -4.55；2025-05 部分算法低至 0.16）。评估一律以 **MAE / 1-WAPE** 为主口径，或使用分母下限 50 元/MWh 的 1-MAPE。
- **3 天池化窗口受价格尖峰影响**：池内前几日出现尖峰时映射整体偏高（如 2026-10-20），属数据侧问题，不是映射函数缺陷。
- **单特征优于多特征**：竞价空间单特征全周期 MAE（日前 30.44 / 实时 64.80）优于加入发电总出力（日前 +0.38 / 实时 +1.51）、加入负荷/光伏/风电/外来电/固定机组（日前 +2.96 / 实时 +6.92）、全部 6 特征（日前 +3.45 / 实时 +7.01）。原因：发电总出力与竞价空间相关 0.925、负荷 0.826，信息冗余且共线性放大稳健估计方差。
- **日内形态**：竞价空间与“去日均值形态”的相关均值 0.685（日前）/0.441（实时），但模型输出振幅仅为实际的 0.66/0.34；多特征放大振幅却不改善形态，总 MAE 反而变差。
- **目标差异**：实时电价对稳健线性映射的收益远大于日前（MAE -14.5% vs -3.8%）；日前在重度越界日（>50% 点越界）反而变差（56.18→62.07），因此当前仅实时目标启用 Theil+Bag。
- 回放/评估产物统一放 `experiment_local/results/`，不进入生产包；生产口径回放脚本为 `experiment_local/production_mapper_replay.py`（直接调用生产函数）。

## Multi-Province Layout & Sync

**本目录是浙江省的省目录副本（sync target），不是主库。** 真正的主库（neutral master）在 `d:\CODE\python\datang\price_predict`，是公共代码唯一的修改点。本目录通过主库的 `scripts/sync_province_code.py` 接收公共代码，并在浙江公共代码之上叠加了浙江特有的算法改动（应急模式 / 长期-短期融合等，见 `docs/浙江算法改造.md`）。

> **硬规则（不可违反）：浙江版本的代码只在浙江目录内维护，任何情况下都不得推送到主库目录 `d:\CODE\python\datang\price_predict`。**
> 具体包括：不把浙江当主库运行同步脚本、不把浙江的改动反向写回主库、不使用 `--force`/`cp`/`rsync`/手工拷贝把浙江的 `src/`、`scripts/`、`tests/`、`docs/` 等覆盖回主库。**算法部分（应急纯保序、长短期融合 -1、算法 7 池化保序、保序边界线性外推、竞价空间短特征重算等，涉及 `src/serving/emergency_predictor.py`、`src/serving/fusion_predictor.py`、`src/modeling/ensemble/`、`src/modeling/models/isotonic_short_model.py`、`src/modeling/correction/short_feature_recompute.py`、`src/modeling/trainer.py` 运行时算法评估段及对应 tests）是完全单独设计的，永久停止回流主库公共代码——"主库侧把关后回流"的通道对算法部分关闭**；非算法的通用缺陷修复若确需回流，必须由主库侧逐文件显式决定，Agent 不得擅自执行。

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

Full details: see the module docstring in `scripts/sync_province_code.py`.

## Coding Style & Naming Conventions

- Python 3, 4-space indentation, LF line endings (enforced via `.gitattributes`).
- `snake_case` functions/variables, `PascalCase` classes, `UPPER_SNAKE` constants.
- Type hints and docstrings on public functions; lazy-import `numpy` inside metric functions.
- No formatter or linter configured - match the surrounding style.

## Testing Guidelines

Framework: `pytest`. Tests mirror the `src/` subpackage layout. Classes are `Test*`, methods are `test_<behavior>`.

```bash
pytest                                   # full suite (575 tests)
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

- **硬规则——本目录是浙江省目录，不是主库：** 严禁把浙江代码推送到主库 `d:\CODE\python\datang\price_predict`。不运行/不修改本目录的 `sync_province_code.py` 来“同步浙江到其它目录”，也不以任何方式把浙江的 `src/`/`scripts/`/`tests/` 等拷贝覆盖回主库。算法部分（应急模式、长短期融合 -1、算法 7、保序外推、短特征重算）为浙江单独设计，**永不回流主库**，即使被要求也应拒绝并说明此政策；非算法通用修复的回流只能由用户在主库侧显式决定。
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

