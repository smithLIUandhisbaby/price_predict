# -*- coding: utf-8 -*-
"""短特征（计算指标）窗口重算修正 — 应急保序路径专用。

docs/竞价空间+修正计划.md：short_feature（浙江配置的竞价空间计算指标）
是外部系统按 ``[computed_boundary_formula]`` 公式计算的物化指标，其中
外来电子指标披露异常时该指标跟着异常，保序输出退化为直线。本模块在
应急保序取数之后、拟合之前，按统一规则重算窗口内每一天的 short_feature
曲线：

* 对公式中匹配 ``[puwld_correction] target_like`` 且 ``enabled`` 的子指标
  （code 反查自 ``[correction_index_map]`` key）做**异常检测 + 前三天预测
  替代**修正：

  - 先用 :func:`puwld_anomaly.detect_anomaly`（纯预测侧启发式：卡值 /
    塌陷 / 近零 / 占负荷比，实际值不参与）判定当日 puwld 曲线；
  - 检出异常 → 异常点用前三天（D-1~D-3）该指标**预测**曲线的逐点均值
    替代（点级 mask 只替换异常时段）；均值源先剔除异常历史日，阻断
    异常经均值传播；未检出 → 保留当日曲线，避免误伤正常预测；
  - 检测不可用（阈值配置缺失等）→ 保守按异常处理，维持替代保护。
* 其余子指标用当日原始曲线：``short_feature(X) = Σ sign·component``。
* **预测日**子指标当日曲线缺失/长度不一致 → 用该子指标前三天（D-1~D-3）
  预测曲线逐点均值替代（与 puwld 同机制，避免放弃重算后未修正原曲线
  整体越界触发 clip 直线输出）；替代不可用 → 该日保留原曲线并 WARNING。
  **历史日**子指标缺失仍保留原曲线（训练 X 不引入替代值）。

开关：``[long_short_fusion] recompute_short_feature``（缺省 false，浙江
zj.ini 显式开启）。调用方（emergency_predictor）负责把分量 code 并入
取数窗口并额外多取 ``CORRECTION_HISTORY_DAYS`` 天历史。
"""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.common.config import get_config
from src.common.logging import get_logger
from src.modeling.correction.puwld_anomaly import detect_anomaly
from src.modeling.long_term.boundary_predictor import _parse_computed_formula

logger = get_logger("short_feature_recompute")

#: puwld 前三天预测替代使用的历史天数。
CORRECTION_HISTORY_DAYS = 3

_DATE_FMT = "%Y-%m-%d"

#: 检测结论的日志标签（key 对应 _detect_curve 的 state）。
_STATE_LABELS = {
    "normal": "正常→保留",
    "anomalous": "异常→替代",
    "unavailable": "检测不可用→保守替代",
}


def recompute_extra_codes(short_feature: str) -> List[str]:
    """Return extra index_codes to load when recompute is enabled.

    返回重算所需的全部取数 code（公式子指标；puwld 修正只消费其自身
    的历史预测曲线，实际披露指标不再参与），调用方将其并入
    ``_load_window_data`` 的取数清单；short_feature 本身已由调用方加载，
    不重复返回。不满足重算前提（short_feature 不在
    ``[computed_boundary_formula]``）时返回空列表。
    """
    prepared = _prepare(short_feature)
    if prepared is None:
        return []
    _, terms, index_map, _puwld_code, _puwld_settings = prepared
    codes: List[str] = []
    for _, sub_group in terms:
        code = index_map.get(sub_group)
        if code:
            codes.append(code)
    return list(dict.fromkeys(codes))


def recompute_short_feature_curves(
    curves: Dict[Tuple[str, str], np.ndarray],
    short_feature: str,
    predict_date: str,
) -> Dict[str, np.ndarray]:
    """Recompute *short_feature* curves in-place over the whole window.

    对 ``curves`` 中 short_feature 出现的每一天执行统一修正规则并覆写
    ``curves[(short_feature, day)]``。返回实际重算成功的
    ``{day: curve}`` 字典（predict_date 缺失时其键不存在，调用方跳过
    落库）。开关未开启 / 前提不满足时返回空 dict 且不修改 curves。
    """
    prepared = _prepare(short_feature)
    if prepared is None:
        return {}
    group, terms, index_map, puwld_code, puwld_settings = prepared
    # 负荷参照：公式的正项分量（系统负荷预测），供占负荷比检测
    load_code = next(
        (index_map.get(g) for s, g in terms if s > 0 and index_map.get(g)),
        None,
    )
    logger.info(
        "短特征重算开启: %s(%s) 公式=%s, puwld 前三天预测替代 code=%s",
        short_feature, group,
        " ".join(f"{'+' if s > 0 else '-'}{g}" for s, g in terms),
        puwld_code,
    )

    recomputed: Dict[str, np.ndarray] = {}
    days = sorted(day for (code, day) in curves if code == short_feature)
    for day in days:
        original = np.asarray(curves[(short_feature, day)], dtype=np.float64)
        d = _parse_day(day)
        merged: Optional[np.ndarray] = None
        missing: List[str] = []
        for sign, sub_group in terms:
            sub_code = index_map.get(sub_group)
            curve = curves.get((sub_code, day)) if sub_code else None
            values: Optional[np.ndarray] = None
            mismatch_len: Optional[int] = None
            if curve is not None:
                arr = np.asarray(curve, dtype=np.float64)
                if arr.shape == original.shape:
                    values = arr
                else:
                    mismatch_len = int(arr.shape[0])
            if values is None and sub_code and day == predict_date:
                # 预测日子指标缺失/长度不一致 → 前三天预测均值替代，
                # 避免放弃重算后未修正原曲线整体越界触发 clip 直线输出。
                substitute = _component_mean3(
                    curves, sub_code, d, int(original.shape[0]),
                    puwld_settings if sub_code == puwld_code else None,
                    load_code,
                )
                if substitute is not None:
                    logger.warning(
                        "重算 %s %s: 预测日子指标 %s 曲线缺失(长度=%s)，"
                        "已用前三天预测均值替代 (%s)",
                        short_feature, day, sub_group,
                        mismatch_len if mismatch_len is not None else "缺",
                        _diag(substitute),
                    )
                    values = substitute
            if values is None:
                if mismatch_len is not None:
                    logger.warning(
                        "重算 %s %s: 子指标 %s 曲线长度 %d 与原曲线 %d 不一致，"
                        "保留原曲线",
                        short_feature, day, sub_group,
                        mismatch_len, original.shape[0],
                    )
                missing.append(sub_group)
                continue
            if puwld_code is not None and sub_code == puwld_code:
                raw_puwld = values.copy()
                state, mask = _detect_curve(
                    curves, sub_code, day, load_code, puwld_settings,
                    values.shape[0],
                )
                if state != "normal":
                    mean3 = _mean3_forecast_correct(
                        curves, sub_code, d, values,
                        puwld_settings, load_code,
                    )
                    # 点级 mask：半日塌陷只替换异常时段，正常点保留
                    values = np.where(mask, mean3, values)
                if day == predict_date:
                    logger.info(
                        "重算输入诊断 %s %s 修正子指标 %s(%+d): 检测=%s | "
                        "修正前 %s | 修正后 %s | Δ均值=%+.1f",
                        short_feature, day, sub_group, sign,
                        _STATE_LABELS[state],
                        _diag(raw_puwld), _diag(values),
                        float(np.nanmean(values) - np.nanmean(raw_puwld)),
                    )
                elif state == "anomalous":
                    logger.warning(
                        "重算 %s %s: 历史日 puwld 检出异常，已用前三天预测均值替代",
                        short_feature, day,
                    )
            elif day == predict_date:
                logger.info(
                    "重算输入诊断 %s %s 分量 %s(%+d): %s",
                    short_feature, day, sub_group, sign, _diag(values),
                )
            term = sign * values
            merged = term if merged is None else merged + term
        if missing:
            logger.warning(
                "重算 %s %s: 子指标 %s 当日曲线缺失，保留原曲线",
                short_feature, day, ",".join(missing),
            )
            continue
        merged = np.asarray(merged, dtype=np.float64)
        if merged.shape != original.shape or not np.isfinite(merged).any():
            logger.warning(
                "重算 %s %s: 结果形状/有效性不通过 (shape=%s)，保留原曲线",
                short_feature, day, merged.shape,
            )
            continue
        logger.info(
            "重算 %s %s: 原均值=%.1f 唯一值=%d → 重算均值=%.1f 唯一值=%d",
            short_feature, day,
            float(np.nanmean(original)), int(np.unique(original[~np.isnan(original)]).size),
            float(np.nanmean(merged)), int(np.unique(merged[~np.isnan(merged)]).size),
        )
        curves[(short_feature, day)] = merged
        recomputed[day] = merged

    if predict_date not in recomputed:
        logger.warning(
            "预测日 %s 的 %s 未重算成功（原曲线照常参与预测），不落库",
            predict_date, short_feature,
        )
    return recomputed


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------

def _prepare(short_feature: str):
    """Resolve formula/terms/puwld target code for *short_feature*.

    返回 ``(group, terms, index_map, puwld_code, puwld_settings)``；前提
    不满足返回 ``None``（重算关闭路径）。``puwld_code`` 为被修正子指标的
    预测 code（来自 ``[correction_index_map]`` key 中匹配
    ``[puwld_correction] target_like`` 者），未启用/未配置时为 ``None``；
    ``puwld_settings`` 为异常检测阈值配置。
    """
    config = get_config()
    computed_map = config.get_computed_boundary_formula_map()
    index_map = config.get_mid_long_boundary_index_map()
    code_to_group = {v: k for k, v in index_map.items()}
    group = code_to_group.get(short_feature)
    if group is None or group not in computed_map:
        logger.info(
            "短特征 %s 不在 [computed_boundary_formula] 中，跳过重算",
            short_feature,
        )
        return None

    terms = _parse_computed_formula(computed_map[group])

    puwld_settings = config.get_puwld_correction_settings()
    target_like = str(puwld_settings.get("target_like") or "").strip()
    puwld_code: Optional[str] = None
    if puwld_settings.get("enabled") and target_like:
        for fc in config.get_correction_index_map():
            if target_like in fc:
                puwld_code = fc
                break
        if puwld_code is None:
            logger.warning(
                "[correction_index_map] 中无 key 含 %r，puwld 前三天预测替代修正不生效",
                target_like,
            )
    return group, terms, index_map, puwld_code, puwld_settings


def _diag(arr: np.ndarray) -> str:
    """曲线诊断摘要：min/max/均值/唯一值数（直线判定的关键证据）。"""
    a = np.asarray(arr, dtype=np.float64)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return "empty"
    uniq = np.unique(np.round(a, 6)).size
    return (
        f"min={a.min():.1f} max={a.max():.1f} mean={a.mean():.1f} "
        f"unique={uniq}"
    )


def _detect_curve(
    curves: Dict[Tuple[str, str], np.ndarray],
    code: str,
    day: str,
    load_code: Optional[str],
    settings: Dict,
    n: int,
) -> Tuple[str, np.ndarray]:
    """单日 puwld 预测曲线异常检测。

    Returns
    -------
    (state, point_mask)，``state ∈ {"normal", "anomalous", "unavailable"}``：

    * ``normal`` — 未检出异常，保留当日曲线；
    * ``anomalous`` — 检出异常，按 mask 替代；
    * ``unavailable`` — 检测不可用（阈值配置缺失等），保守按异常处理
      （mask 全 True，维持替代保护；调用方**不得**据此过滤均值源，
      否则替代值将无源可用）。

    负荷参照曲线缺失/长度不一致时退化为纯阈值判定。
    """
    curve = curves.get((code, day))
    if curve is None:
        return "unavailable", np.ones(n, dtype=bool)
    arr = np.asarray(curve, dtype=np.float64)
    if arr.shape != (n,):
        return "unavailable", np.ones(n, dtype=bool)
    load_arr: Optional[np.ndarray] = None
    if load_code:
        load = curves.get((load_code, day))
        if load is not None:
            load_arr = np.asarray(load, dtype=np.float64)
            if load_arr.shape != (n,):
                load_arr = None
    try:
        anomalous, mask = detect_anomaly(arr, load_arr, settings)
        return ("anomalous" if anomalous else "normal"), np.asarray(mask, dtype=bool)
    except Exception as exc:  # noqa: BLE001 — 阈值缺失等配置问题
        logger.warning("puwld 异常检测不可用(%s)，%s 保守按异常处理", exc, day)
        return "unavailable", np.ones(n, dtype=bool)


def _iter_mean3_sources(
    curves: Dict[Tuple[str, str], np.ndarray],
    code: str,
    day,
    n: int,
    puwld_settings: Optional[Dict],
    load_code: Optional[str],
):
    """产出 ``(prev_day, curve)``：D-1~D-3 中可用且（puwld 时）未检出
    异常的预测曲线。缺失/长度不一致逐日剔除。"""
    for back in range(1, CORRECTION_HISTORY_DAYS + 1):
        prev = (day - timedelta(days=back)).strftime(_DATE_FMT)
        f = curves.get((code, prev))
        if f is None:
            continue
        f_arr = np.asarray(f, dtype=np.float64)
        if f_arr.shape != (n,):
            logger.info("前三天替代 历史日 %s: 曲线长度不一致，剔除", prev)
            continue
        if puwld_settings is not None:
            state, _ = _detect_curve(
                curves, code, prev, load_code, puwld_settings, n,
            )
            if state == "anomalous":
                logger.info("前三天替代 历史日 %s: 检出异常，剔除出均值源", prev)
                continue
        yield prev, f_arr


def _mean3_forecast_correct(
    curves: Dict[Tuple[str, str], np.ndarray],
    forecast_code: str,
    day,
    today: np.ndarray,
    puwld_settings: Optional[Dict] = None,
    load_code: Optional[str] = None,
) -> np.ndarray:
    """前三天预测替代：*day* 的 *forecast_code* 曲线用 D-1~D-3 预测
    曲线的逐点均值替代（实际值不参与；历史缺失/异常日剔除）。"""
    n = today.shape[0]
    stack: List[np.ndarray] = []
    used: List[str] = []
    for prev, f_arr in _iter_mean3_sources(
        curves, forecast_code, day, n, puwld_settings, load_code,
    ):
        stack.append(f_arr)
        used.append(prev)
    if not stack:
        logger.info(
            "puwld 前三天替代 %s: 无可用历史预测曲线，保留当日原曲线", day,
        )
        return today
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 全 NaN 列
        mean3 = np.nanmean(np.vstack(stack), axis=0)
    mean3 = np.where(np.isfinite(mean3), mean3, today)
    logger.info(
        "puwld 前三天替代 %s: 历史日 [%s] Δ均值=%+.1f",
        day, ",".join(used),
        float(np.nanmean(mean3) - np.nanmean(today)),
    )
    return mean3


def _component_mean3(
    curves: Dict[Tuple[str, str], np.ndarray],
    sub_code: str,
    day,
    n: int,
    puwld_settings: Optional[Dict] = None,
    load_code: Optional[str] = None,
) -> Optional[np.ndarray]:
    """预测日子指标缺失时的前三天预测均值替代；不可用返回 ``None``。

    与 puwld 前三天替代同机制：D-1~D-3 该子指标预测曲线逐点均值，
    历史日缺失/长度不一致逐日剔除；*puwld_settings* 非空（缺失的正是
    puwld）时均值源额外剔除异常历史日。无可用历史或结果含 NaN 视为
    替代不可用（由调用方回退保留原曲线）。
    """
    stack: List[np.ndarray] = [
        f_arr for _, f_arr in _iter_mean3_sources(
            curves, sub_code, day, n, puwld_settings, load_code,
        )
    ]
    if not stack:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 全 NaN 列
        mean3 = np.nanmean(np.vstack(stack), axis=0)
    if not np.isfinite(mean3).all():
        return None
    return mean3


def _parse_day(day: str):
    return datetime.strptime(day, _DATE_FMT).date()
