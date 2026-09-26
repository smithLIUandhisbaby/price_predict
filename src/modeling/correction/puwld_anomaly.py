# -*- coding: utf-8 -*-
"""
puwld (外来电) 日前预测异常检测。

依据《浙江外来电异常识别与修正_最终报告》：异常表现为数据通道卡值导致的
整日/半日塌陷 —— 常数平台 (P1)、近零 (P2)、负值 (P3)、半日塌陷 (P4)。
判定证据（任一命中即视为异常日）：

* 日中位数 < ``day_median_min`` (正常日中位数 2 万+ MW)；
* 外来电/系统负荷 中位比值 < ``load_ratio_min`` (正常约 0.33)；
* 唯一值数/点数 < ``stuck_unique_ratio`` (卡值特征，正常日 96 点约 92 个唯一值)；
* 存在负值。

点级 mask 用于半日塌陷场景 —— 只替换异常时段，夜间正常点保留原预测。

纯 numpy 实现（除 like 解析需 DB），无副作用；调用方见
:mod:`src.modeling.correction.runner`。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from src.common.errors import ConfigError
from src.common.logging import get_logger
from src.db.operations import query_to_dataframe
from src.db.schema import TABLE_ORIGINAL

logger = get_logger("puwld_anomaly")


def resolve_index_codes_by_like(conn, like_keys: List[str]) -> Dict[str, str]:
    """按 ``LIKE '%<key>%'`` 从源值表解析每个 group key 的真实 index_code。

    实际编码带省份前后缀，故需求要求用 like 匹配。
    多匹配取最短编码并 warning；无匹配则该 key 缺席结果 dict (warning)。

    Returns
    -------
    dict
        ``{like_key: index_code}``，只含解析成功的 key。
    """
    resolved: Dict[str, str] = {}
    for key in like_keys:
        sql = f"""
            SELECT DISTINCT index_code
            FROM {TABLE_ORIGINAL}
            WHERE index_code LIKE '%{key}%'
        """
        df = query_to_dataframe(conn, sql)
        if df is None or df.empty:
            logger.warning("like '%%%s%%' 未匹配到任何 index_code", key)
            continue
        codes = sorted(df["index_code"].astype(str).tolist(), key=lambda c: (len(c), c))
        if len(codes) > 1:
            logger.warning(
                "like '%%%s%%' 匹配到 %d 个编码 %s，取最短 %s",
                key, len(codes), codes, codes[0],
            )
        resolved[key] = codes[0]
    return resolved


def detect_anomaly(
    values: np.ndarray,
    load_values: np.ndarray = None,
    settings: Dict = None,
) -> Tuple[bool, np.ndarray]:
    """检测单日 puwld 曲线是否异常，并给出点级替换 mask。

    Parameters
    ----------
    values : np.ndarray, shape (n,)
        当日 puwld 曲线（24/48/96 点均可，NaN 容忍）。
    load_values : np.ndarray or None
        同日系统负荷曲线（同 shape）。缺失时退化为纯阈值判定。
    settings : dict
        ``Config.get_puwld_correction_settings()`` 返回值（至少含
        ``day_median_min`` / ``load_ratio_min`` / ``stuck_unique_ratio``）。

    Returns
    -------
    (is_anomalous, point_mask)
        *is_anomalous* — 日级判定；*point_mask* — shape (n,) 布尔数组，
        True 表示该点应被模型预测值替换。日级正常时 mask 全 False；
        日级异常但逐点规则未命中任何点时兜底置全天 True。
    """
    settings = settings or {}
    if not settings or not settings.get("day_median_min") or not settings.get("load_ratio_min") or not settings.get("stuck_unique_ratio"):
        raise ConfigError("[puwld_correction] 缺少异常检测阈值配置")
    day_median_min = float(settings["day_median_min"])
    load_ratio_min = float(settings["load_ratio_min"])
    stuck_unique_ratio = float(settings["stuck_unique_ratio"])

    values = np.asarray(values, dtype=np.float64)
    n = values.shape[0]
    finite = np.isfinite(values)
    if not finite.any():
        # 整日无有效值 — 无法判定，交由上游"缺行跳过"逻辑处理
        return False, np.zeros(n, dtype=bool)

    valid = values[finite]

    load = None
    if load_values is not None:
        load_arr = np.asarray(load_values, dtype=np.float64)
        if load_arr.shape == values.shape and np.isfinite(load_arr).any():
            load = load_arr

    # ---- 日级证据 ----
    day_median = float(np.median(valid))
    evidence: List[str] = []

    if day_median < day_median_min:
        evidence.append(f"日中位数 {day_median:.0f} < {day_median_min:.0f}")

    ratio_median = float("nan")
    if load is not None:
        both = finite & np.isfinite(load) & (load > 0)
        if both.any():
            ratio_median = float(np.median(values[both] / load[both]))
            if ratio_median < load_ratio_min:
                evidence.append(
                    f"负荷比中位数 {ratio_median:.3f} < {load_ratio_min:.2f}"
                )

    unique_ratio = len(np.unique(valid)) / float(valid.size)
    if unique_ratio < stuck_unique_ratio:
        evidence.append(f"唯一值占比 {unique_ratio:.2f} < {stuck_unique_ratio:.2f} (卡值)")

    if (valid < 0).any():
        evidence.append(f"存在负值 (min={valid.min():.0f})")

    if not evidence:
        return False, np.zeros(n, dtype=bool)

    logger.info(
        "puwld 异常判定命中: %s (中位数=%.0f 比值=%.3f 唯一值占比=%.2f)",
        "; ".join(evidence), day_median, ratio_median, unique_ratio,
    )

    # ---- 点级 mask (覆盖 P4 半日塌陷: 正常时段不动) ----
    mask = np.zeros(n, dtype=bool)
    mask |= finite & (values < 0)                       # 负值点
    mask |= finite & (values < day_median_min)          # 绝对水平塌陷点
    if load is not None:
        both = finite & np.isfinite(load) & (load > 0)
        ratio_bad = np.zeros(n, dtype=bool)
        ratio_bad[both] = (values[both] / load[both]) < load_ratio_min
        mask |= ratio_bad                               # 逐点比值塌陷
    if not mask.any():
        # 兜底: 日级已判异常但逐点规则未命中 (如高位卡值) — 整日替换
        mask = finite.copy()
    return True, mask
