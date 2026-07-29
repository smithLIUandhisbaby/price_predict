# -*- coding: utf-8 -*-
"""
puwld (外来电) LightGBM 修正模型。

依据《浙江外来电异常识别与修正_最终报告》方法A：直接建模
``外来电 = f(系统负荷, 发电出力, 新能源, 光伏, 风电, 固定机组, 竞价空间,
时刻, 星期, 是否工作日)`` 的非线性映射 (实验 MAPE 3.7%，显著优于统计法)。

全局单模型（特征指标数据是全局的，不区分 model_id），持久化到
``model/correction_{index_code}.pkl``（joblib，与 weather_{index_code}.pkl
同模式）。删除 pkl 即可在下次运行时触发重训。

时刻特征由 data 列名换算为分钟数 (``data0015`` → 15)，故 24/48/96 点
三种粒度天然兼容。
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.common.config import get_config
from src.common.logging import get_logger
from src.db.operations import query_to_dataframe
from src.db.schema import TABLE_ORIGINAL
from src.modeling.correction.puwld_anomaly import detect_anomaly

logger = get_logger("puwld_model")

# 负荷 group key — 点级比值检测与训练日过滤都以它为基准
LOAD_GROUP = "puxtfhyc"


def col_to_minutes(col: str) -> int:
    """``dataHHMM`` 列名 → 当日分钟数 (``data0015``→15, ``data2400``→1440)。"""
    hh, mm = int(col[4:6]), int(col[6:8])
    return hh * 60 + mm


def build_feature_frame(
    data_date: str,
    data_cols: List[str],
    group_values: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """构造单日逐时刻特征长表。

    Parameters
    ----------
    data_date : str
        ``YYYY-MM-DD``。
    data_cols : list of str
        当前粒度的 data 列名 (24/48/96 列)。
    group_values : dict
        ``{group_key: np.ndarray shape (n,)}`` — 各伴随指标当日曲线，
        缺失的 group 直接不出现在 dict 中（预测时按训练列补 NaN）。

    Returns
    -------
    pd.DataFrame
        列: ``data_date``, ``minute``, 以及每个 group 一列。
    """
    frame: Dict[str, object] = {
        "data_date": [data_date] * len(data_cols),
        "minute": [col_to_minutes(c) for c in data_cols],
    }
    for group, vals in group_values.items():
        frame[group] = np.asarray(vals, dtype=np.float64)
    return pd.DataFrame(frame)


class PuwldCorrectionModel:
    """外来电修正 LightGBM 回归器（列驱动，缺列补 NaN）。

    与 :class:`WeatherIndexModel` 同模式：fit 时记录特征 group 列清单并
    随模型持久化，predict 时按训练列对齐 —— 某伴随指标临时缺失时补
    NaN，LightGBM 原生容忍缺失值。
    """

    def __init__(self) -> None:
        self.feature_groups: Optional[List[str]] = None
        self.model = None
        self.fitted = False

    # ------------------------------------------------------------------
    # 特征矩阵
    # ------------------------------------------------------------------

    def _make_x(self, df: pd.DataFrame, groups: List[str]) -> np.ndarray:
        """长表 → 特征矩阵: [groups..., tod sin/cos, dow sin/cos, is_workday]。"""
        n = len(df)
        cols: List[np.ndarray] = []
        for g in groups:
            if g in df.columns:
                cols.append(pd.to_numeric(df[g], errors="coerce").to_numpy(dtype=np.float64))
            else:
                cols.append(np.full(n, np.nan))

        minute = pd.to_numeric(df["minute"], errors="coerce").to_numpy(dtype=np.float64)
        tod = 2.0 * np.pi * minute / 1440.0
        cols.append(np.sin(tod))
        cols.append(np.cos(tod))

        dates = pd.to_datetime(df["data_date"])
        dow = dates.dt.dayofweek.to_numpy(dtype=np.float64)
        dow_angle = 2.0 * np.pi * dow / 7.0
        cols.append(np.sin(dow_angle))
        cols.append(np.cos(dow_angle))
        cols.append((dow < 5).astype(np.float64))       # is_workday

        return np.column_stack(cols)

    # ------------------------------------------------------------------
    # fit / predict
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> None:
        """训练。*df* 由 :func:`build_feature_frame` 拼接而来。"""
        from lightgbm import LGBMRegressor      # 懒加载重依赖

        self.feature_groups = [
            c for c in df.columns if c not in ("data_date", "minute")
        ]
        X = self._make_x(df, self.feature_groups)
        y = np.asarray(y, dtype=np.float64)
        mask = np.isfinite(y)

        self.model = LGBMRegressor(
            n_estimators=300,
            num_leaves=31,
            max_depth=6,
            learning_rate=0.05,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            n_jobs=-1,
            verbose=-1,
            random_state=42,
        )
        self.model.fit(X[mask], y[mask])
        self.fitted = True

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted or self.model is None:
            raise RuntimeError("PuwldCorrectionModel not fitted")
        X = self._make_x(df, self.feature_groups or [])
        return np.asarray(self.model.predict(X), dtype=np.float64)

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        import joblib

        joblib.dump(
            {"feature_groups": self.feature_groups, "model": self.model}, path
        )

    def load(self, path: str) -> None:
        import joblib

        obj = joblib.load(path)
        self.feature_groups = obj.get("feature_groups")
        self.model = obj.get("model")
        self.fitted = self.model is not None


# ---------------------------------------------------------------------------
# 模型获取（load-or-train）
# ---------------------------------------------------------------------------

def model_path(target_code: str) -> str:
    """修正模型 pkl 路径: ``model/correction_{index_code}.pkl``。"""
    root = get_config().get_storage_root("model")
    return str(root / f"correction_{target_code}.pkl")


def _load_history_wide(
    conn,
    index_codes: List[str],
    data_cols: List[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """拉取多指标历史宽表 (source NULLS FIRST，与 runner._load_row 同规范)。"""
    codes_in = ",".join(f"'{c}'" for c in index_codes)
    cols_str = ", ".join(data_cols)
    sql = f"""
        SELECT DISTINCT ON (index_code, data_date)
               index_code, data_date, {cols_str}
        FROM {TABLE_ORIGINAL}
        WHERE index_code IN ({codes_in})
          AND data_date >= '{start_date}'
          AND data_date < '{end_date}'
          AND (source IS NULL OR source = 1)
        ORDER BY index_code, data_date, source NULLS FIRST
    """
    return query_to_dataframe(conn, sql)


def ensure_model(
    conn,
    target_code: str,
    feature_code_map: Dict[str, str],
    data_cols: List[str],
    settings: Dict,
    predict_date: str,
    dry_run: bool = False,
) -> Optional[PuwldCorrectionModel]:
    """加载或训练 puwld 修正模型。

    pkl 存在 → 直接加载返回；不存在 → 用近 ``train_lookback_days`` 天的
    正常历史日（异常日经 :func:`detect_anomaly` 剔除）现场训练并保存
    （*dry_run* 时不落盘）。正常日数不足 ``min_train_days`` 返回 ``None``。

    Parameters
    ----------
    feature_code_map : dict
        ``{group_key: index_code}`` — like 解析后的伴随指标编码。
    """
    path = model_path(target_code)
    if os.path.isfile(path):
        model = PuwldCorrectionModel()
        model.load(path)
        if model.fitted:
            logger.info("加载已有 puwld 修正模型: %s", path)
            return model
        logger.warning("模型文件 %s 无法加载为有效模型，将重新训练", path)

    lookback = int(settings.get("train_lookback_days", 540))
    min_days = int(settings.get("min_train_days", 60))
    d0 = datetime.strptime(predict_date, "%Y-%m-%d")
    start_date = (d0 - timedelta(days=lookback)).strftime("%Y-%m-%d")

    all_codes = [target_code] + list(feature_code_map.values())
    raw = _load_history_wide(conn, all_codes, data_cols, start_date, predict_date)
    if raw is None or raw.empty:
        logger.warning("训练窗口 %s ~ %s 内无历史数据，无法训练 puwld 修正模型",
                       start_date, predict_date)
        return None

    code_to_group = {v: k for k, v in feature_code_map.items()}

    # 组织为 {date: {group_or_target: values}}
    by_date: Dict[str, Dict[str, np.ndarray]] = {}
    for _, row in raw.iterrows():
        date_str = pd.to_datetime(row["data_date"]).strftime("%Y-%m-%d")
        vals = pd.to_numeric(row[data_cols], errors="coerce").to_numpy(dtype=np.float64)
        code = str(row["index_code"])
        key = "__target__" if code == target_code else code_to_group.get(code)
        if key is None:
            continue
        by_date.setdefault(date_str, {})[key] = vals

    frames: List[pd.DataFrame] = []
    targets: List[np.ndarray] = []
    skipped = 0
    for date_str in sorted(by_date):
        day = by_date[date_str]
        target_vals = day.get("__target__")
        if target_vals is None or not np.isfinite(target_vals).any():
            continue
        is_bad, _ = detect_anomaly(target_vals, day.get(LOAD_GROUP), settings)
        if is_bad:
            skipped += 1
            continue
        group_values = {k: v for k, v in day.items() if k != "__target__"}
        frames.append(build_feature_frame(date_str, data_cols, group_values))
        targets.append(target_vals)

    n_days = len(frames)
    logger.info("puwld 训练集: 正常日 %d 天 (剔除异常日 %d 天，窗口 %s ~ %s)",
                n_days, skipped, start_date, predict_date)
    if n_days < min_days:
        logger.warning("正常训练日 %d < min_train_days=%d，放弃训练", n_days, min_days)
        return None

    df = pd.concat(frames, ignore_index=True)
    y = np.concatenate(targets)
    model = PuwldCorrectionModel()
    model.fit(df, y)

    # 训练集 R2 (LightGBM 无留出评估需求 — 记录量级供日志排查)
    y_hat = model.predict(df)
    mask = np.isfinite(y)
    ss_res = float(np.sum((y[mask] - y_hat[mask]) ** 2))
    ss_tot = float(np.sum((y[mask] - np.mean(y[mask])) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    logger.info("puwld 修正模型训练完成: 样本=%d 天=%d 特征组=%s 训练R2=%.4f",
                int(mask.sum()), n_days, model.feature_groups, r2)

    if dry_run:
        logger.info("[DRY-RUN] 跳过模型落盘: %s", path)
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model.save(path)
        logger.info("puwld 修正模型已保存: %s", path)
    return model
