# 浙江电价预测系统 V4.0

命令行驱动的电价预测系统：CPU 机器学习栈（scikit-learn / LightGBM），
KingbaseES（PostgreSQL 兼容）通过 `psycopg2` 访问。无 API、无调度器、无深度学习。

> **目录定位**：本目录是**浙江省目录副本（sync target）**，不是主库。公共代码
> （`src/`、`scripts/`、`tests/`、`experiment/`、`docs/`、`config/provinces/`）由主库
> `d:\CODE\python\datang\price_predict` 单向同步；`config.ini`、`tools/ssh_config.ini`、
> `model/`、`log/`、`experiment_local/` 为省专属文件，同步不会覆盖。
>
> 浙江特有的算法改造（应急纯保序、长短期融合 `-1`、算法 `7` 池化保序、保序边界线性外推、
> 竞价空间短特征重算）只在本目录维护，**永不回流主库**。

## 环境与依赖

生产代码（`src/` + `scripts/`）：

- Python 3.8
- `psycopg2-binary`、`pandas`、`numpy`、`scikit-learn`、`lightgbm`、`joblib`、`cryptography`
- 仓库不提供 `requirements.txt`，按上表安装即可

实验 / 回放（`experiment_local/`，可选）：额外需要 `statsmodels`、`matplotlib`、`scipy`。
实验脚本不连数据库，全部从本地 CSV / Excel 读数。

## 配置

生产环境只需改一个文件：`config.ini`（模板见 `config.ini.example`）。

```ini
[database]
host = ...
port = ...
database = ...
schema = psts_zj_new
user = ...
password = ...

[province]
active = zj
```

- 数据库 schema 由 `config.ini [database] schema` 动态解析（`src/db/schema.py`），缺 key 直接报错。
- 省份业务配置在 `config/provinces/zj.ini`，主要段落：
  - `[correction_index_map]` — 边界自动修正的指标映射
  - `[mid_long_boundary_*]` / `[boundary_required_groups]` — 中长期边界预测
  - `[puwld_correction]` — 外来电异常检测与替换
  - `[computed_boundary_formula]` — 竞价空间等计算指标的公式
  - `[long_short_fusion]` — 运行时算法 `7` / `-1` 的短腿 mapper、融合权重与
    残差区间参数；其中 `emergency_short_only` 决定 `-1` 走应急纯保序还是长短期融合
  - `[mid_long_interval]` / `[weather_source]` / `[weather_boundary_*]` — 天气驱动边界
  - `[storage]` — 存储相关参数
- 连接池在首次使用时创建并被进程复用，切换数据库需重启脚本。
- 改完 `config/provinces/zj.ini` 后建议跑一次 `python scripts/validate_province_config.py` 自检。

## 常用命令

所有脚本从仓库根目录运行（保证 `src.*` 可导入），业务脚本均支持 `--dry-run`。

```bash
python scripts/clean_data.py --model-id 1
python scripts/analysis_coef.py --model-id 1                 # Pearson 相关性
python scripts/train.py --model-id 1 --algorithm 1
python scripts/predict.py --model-id 1 --algorithm 1 --predict-date 2026-07-06
python scripts/predict_long.py --model-id 1 --predict-date 2026-07-06      # D+2~D+7，默认 algorithm=4
python scripts/train_weather_model.py --index-code ZJ_PU_pugfzclyc_a
python scripts/predict_boundary.py --model-id 1 --predict-date 2026-07-06
python scripts/correct_boundary.py --model-id 1 --predict-date 2026-07-06
python scripts/cleanup_model.py --model-id 1
python scripts/collect_db_info.py                            # 生成 docs/数据库信息.md
python scripts/validate_province_config.py                   # 省份配置自检（无需 --model-id）
```

公共代码同步（在**主库**根目录执行，不在本省目录执行）：

```bash
python scripts/sync_province_code.py --target zhejiang --dry-run   # 先review
python scripts/sync_province_code.py --target zhejiang
```

每个业务脚本向 stdout 输出且仅输出一行 JSON：

```json
{"status": "success", "errorMsg": ""}
```

失败时退出码非 0。

## 算法号

| 编号 | 算法 | 说明 |
|---|---|---|
| 1 | GBR | 离线模型 |
| 2 | GBR_v2 | 离线模型（超参来自 base_params） |
| 3 | XGBoost | 预留，未实现 |
| 4 | LightGBM | 离线模型 |
| 5 | LSTM | 预留，未实现 |
| 6 | RandomForest | 离线模型 |
| 7 | IsotonicShortTerm | 运行时保序，无离线 pkl |
| 8 | TheilSenBagShort | 运行时 Theil-Sen + 点级 bootstrap，仅内部 mapper |
| -1 | LongShortFusion（槽位） | D+1 生产槽位，见下方说明 |

`7` / `8` / `-1` 在预测时现场拟合，依赖 `config/provinces/zj.ini` 的
`[long_short_fusion]` 段（缺失或禁用会明确报错）。`train.py` 对它们只写占位训练记录。
`predict_long.py` 只接受离线算法，`7` / `-1` 是 D+1-only，会被拒绝。

> **`-1` 是槽位，不是固定算法。** 前端用 `algorithm=-1` 认定 D+1「生产预测」输出位，
> 注册实现是 `LongShortFusionModel`（长短期融合：短期腿现场拟合 + 长期腿 lag 特征 LGBM
> 每日重训 + 逆误差加权 + 残差分位区间）。但 `[long_short_fusion] emergency_short_only`
> 为 `true` 时（**浙江当前配置即为此**），`run_fusion_predict` 会直接转
> `run_emergency_short_predict`，输出**应急纯保序**结果（前 3 天池化 mapper
> + 样本外回放残差区间），融合分支不执行。改成 `false` 或缺省才恢复真正的长短期融合。

## 目录结构

```
scripts/            入口脚本（薄壳：解析参数 → 调 src → 输出 JSON）
src/
  common/           配置、日志、指标、错误、加解密、脚本公共件
  config/           运行期配置访问（DB schema、省份参数解析）
  db/               连接池、schema 常量、列规则、operations 门面 → pg_backend
  pipeline/         数据清洗（ffill）、特征工程（correlation_features）
  modeling/         训练编排、基学习器、长短期融合、修正、中长期、评估、策略注册、模型清理
  serving/          predictor / fusion_predictor / emergency_predictor、共享工具、降级占位
experiment/         无数据库依赖的通用实验框架（主库同步）
experiment_local/   浙江专属实验：标准数据集、回放脚本、结果与报告（不同步）
config/             config.ini（本地，gitignore）+ config/provinces/*.ini
tests/              pytest，目录镜像 src/
docs/               设计契约与开发文档
model/              序列化模型（gitignore）
log/                按脚本轮转日志（gitignore）
```

## 实验与回放（experiment_local）

`experiment_local/` 是浙江专属的实验工作区，**不参与主库同步**，不连数据库。

- `dataset/` — 标准数据集与构建脚本。`dataset/data/price.csv`（长表 `date,slot,da,rt`，
  48 点/日）与 `dataset/data/boundary_forecast.csv`（96 点原生边界）是大多数实验的输入；
  口径见 `experiment_local/docs/标准数据集.md`。
- `exp_utils/` — 可复用组件（数据装载、指标、日期、并行、IO、统计），
  说明见 `experiment_local/docs/实验通用工具模块.md` 与 `可复用组件库说明.md`。
- `adapters/` — 跨省迁移适配（云南）。
- `production_mapper_replay.py` — 直接调用生产函数做口径回放（最接近实盘）。
- 专题实验脚本：`classical_ts_replay.py`（经典统计时序模型超短样本 D+1 回放）、
  `lstm_replay.py` / `lstm_rolling_replay.py` / `lstm_residual_replay.py`、
  `bag_rounds_tuning.py`、`high_price_diagnosis.py`、`conformal_interval.py`、
  `actual_boundary_experiment.py`。
- `results/` — 各专题的结果目录（CSV + 图 + `report.md`），已有
  `classical_ts/`、`lstm_replay/`、`lstm_rolling_replay/`、`bag_rounds_tuning/`、
  `high_price/`、`actual_boundary/`、`yunnan_migration/` 等。

> 实验结论：在「前 3 天超短样本 → D+1 曲线」上，ARIMA / SARIMA / Holt-Winters 全部不优于
> 现行生产短期腿，详见 `experiment_local/results/classical_ts/report.md`。

## 测试

```bash
pytest                                   # 全量
pytest tests/test_models/test_lasso_model.py
pytest -k forward_fill
```

测试直接 `from src.*` 导入，无需额外路径配置。

## 文档索引

**现行文档（与代码保持一致）**

- [AGENTS.md](./AGENTS.md) — 仓库规则、数据口径、运维约束
- [CLAUDE.md](./CLAUDE.md) — 架构与跨模块约定
- [docs/代码架构说明.md](./docs/代码架构说明.md) — 分层、数据流、配置方式
- [docs/脚本接口手册.md](./docs/脚本接口手册.md) — 各脚本参数与行为
- [docs/核心算法实现详解.md](./docs/核心算法实现详解.md) — 算法实现细节
- [docs/浙江算法改造.md](./docs/浙江算法改造.md) — 浙江算法改造背景与实施记录
- [docs/修正模块开发文档.md](./docs/修正模块开发文档.md) — 边界条件自动修正模块设计
- [docs/数据库信息.md](./docs/数据库信息.md) — 表结构（由 `scripts/collect_db_info.py` 生成）
- [DEPLOY.md](./DEPLOY.md) — 部署与容器内运行方式
- [experiment_local/docs/](./experiment_local/docs/) — 实验数据集与工具模块说明

**历史文档（保留决策脉络，部分路径已过时）**

`docs/跨省通用化改造计划.md`、`docs/改造成果与剩余工作.md`、`docs/硬编码盘点清单.md`、
`docs/中长期*.md`、`docs/竞价空间+修正计划.md`、`docs/置信区间实验.md`、
`docs/算法面试题库.md`、`docs/dayahead-feature-experiment/` 等。
这些文档记录当时的设计与实验，现行行为以“现行文档”一节为准。
