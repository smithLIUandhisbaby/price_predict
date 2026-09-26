# -*- coding: utf-8 -*-
"""运行时长期腿 — 目标 lag 特征 LGBM，每日现场重训（v2 设计）。

与实验验证（``experiment_local/iso_lgb_fusion.py``）及生产链路重放验证
（``experiment_local/fusion_replay_v2.py``）保持同款：长期腿不是离线
产物，而是每次预测时用 [历史起点, D-1] 的 (short_feature, 目标) 历史
现场训练的 LightGBM：

  特征 = short_feature 原始披露值 + slot/hour/dow + 目标自身滞后
         （lag1/2/3/7、同槽 roll7 均值/标准差）；
  预测 = 训练截止 D-1 后外推 D，天然样本外。

原离线长期腿（外生特征、训练截止 D-11）重放 MAE 63~71，是短期腿的
2~3 倍，融合验收未过；本模块是重放验证通过的替代（docs/浙江算法改造
.md §2.2）。因此 ``backtest.py`` 不再需要 e_long 样本外守卫。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error

#: 验证超参（docs/浙江算法改造.md §8.7：以验证参数为准，不做配置化）
LGB_PARAMS: Dict[str, object] = dict(
    n_estimators=200, learning_rate=0.05, num_leaves=31,
    min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
    random_state=42, verbosity=-1,
)

LONG_FEATURES = ["feature", "slot", "hour", "dow",
                 "lag1", "lag2", "lag3", "lag7", "roll_mean7", "roll_std7"]


def curves_to_long_df(
    curves: Dict[Tuple[str, str], np.ndarray],
    target_code: str,
    short_feature: str,
    days: List[str],
    n_points: int,
) -> pd.DataFrame:
    """``(code, day) -> 96 点曲线`` 索引转 ``(date, slot, target, feature)`` 长表。

    缺失曲线的 (day, slot) 以 NaN 填充，保证后续 shift/rolling 按
    "可用日序列"（而非日历日）计算——与验证代码的语义一致。
    """
    rows = []
    for day in days:
        t = curves.get((target_code, day))
        f = curves.get((short_feature, day))
        for slot in range(n_points):
            rows.append({
                "date": day,
                "slot": slot,
                "target": None if t is None else t[slot],
                "feature": None if f is None else f[slot],
            })
    if not rows:
        # 空窗口：返回带列与 dtype 的空表，保证下游 add_lag_features
        # / runtime_long_predict 的空分支可达（两支均不可用 -> failed）
        return pd.DataFrame({
            "date": pd.Series(dtype="datetime64[ns]"),
            "slot": pd.Series(dtype="int64"),
            "target": pd.Series(dtype="float64"),
            "feature": pd.Series(dtype="float64"),
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def add_lag_features(df: pd.DataFrame, n_points: int) -> pd.DataFrame:
    """目标自回归特征：lag1/2/3/7 + 同槽 roll7 统计 + hour/dow。"""
    d = df.sort_values(["slot", "date"]).reset_index(drop=True).copy()
    for k in (1, 2, 3, 7):
        d[f"lag{k}"] = d.groupby("slot")["target"].shift(k)
    d["roll_mean7"] = (
        d.groupby("slot")["target"].shift(1)
        .groupby(d["slot"]).rolling(7).mean().reset_index(drop=True)
    )
    d["roll_std7"] = (
        d.groupby("slot")["target"].shift(1)
        .groupby(d["slot"]).rolling(7).std().reset_index(drop=True)
    )
    d["hour"] = d["slot"] * 24 // n_points
    d["dow"] = d["date"].dt.dayofweek
    return d


def runtime_long_loss_curve(
    long_df: pd.DataFrame,
    lgb_params: Optional[Dict[str, object]] = None,
    iter_step: int = 20,
) -> Optional[List[Tuple[int, float]]]:
    """拟合长期腿同款 LGBM 并返回分段样本内 MSE loss 曲线。

    供 ``train.py --algorithm -1`` 落库展示：融合算法本身无离线训练，
    平台训练视图展示长期腿 lag 特征 LGBM 的收敛曲线。拟合口径与
    ``runtime_long_predict`` 一致（target + 全特征完整的行）；曲线
    粒度与 ``LightGBMModel`` 相同——每 ``iter_step`` 棵树记录一次
    截断样本内 MSE。历史不足（完整行为空）时返回 None。
    """
    if long_df is None or long_df.empty:
        return None
    train = long_df.dropna(subset=["target"] + LONG_FEATURES)
    if train.empty:
        return None
    params = dict(lgb_params or LGB_PARAMS)
    n_estimators = int(params.get("n_estimators", 200))
    X = train[LONG_FEATURES].to_numpy(dtype=np.float64)
    y = train["target"].to_numpy(dtype=np.float64)
    lgb = LGBMRegressor(**params)
    lgb.fit(X, y)
    booster = lgb.booster_

    history: List[Tuple[int, float]] = []
    epoch = 1
    for k in range(iter_step, n_estimators + 1, iter_step):
        mse = mean_squared_error(y, booster.predict(X, num_iteration=k))
        history.append((epoch, float(mse)))
        epoch += 1
    if not history:
        history.append((1, float(mean_squared_error(y, lgb.predict(X)))))
    return history


def runtime_long_predict(
    long_df: pd.DataFrame,
    day: str,
    n_points: int,
    lgb_params: Optional[Dict[str, object]] = None,
) -> Optional[np.ndarray]:
    """训练 ``[历史起点, D-1]`` 的 LGBM 并预测 *day*；不可用返回 None。

    门槛与重放验证一致：训练集 = ``date < day`` 且 (target + 全特征)
    完整的行；预测行要求 short_feature 曲线满 ``n_points`` 点。历史
    不足（lag 特征全 NaN）或预测日特征不全时返回 None，由调用方
    WARNING 并退化为纯短期。
    """
    if long_df is None or long_df.empty:
        return None
    day_ts = pd.Timestamp(day)
    train = long_df[long_df["date"] < day_ts].dropna(
        subset=["target"] + LONG_FEATURES)
    pred = (long_df[long_df["date"] == day_ts]
            .dropna(subset=["feature"]).sort_values("slot"))
    if train.empty or pred.empty or len(pred) != n_points:
        return None
    lgb = LGBMRegressor(**(lgb_params or LGB_PARAMS))
    lgb.fit(train[LONG_FEATURES], train["target"])
    return np.asarray(lgb.predict(pred[LONG_FEATURES]), dtype=np.float64)
