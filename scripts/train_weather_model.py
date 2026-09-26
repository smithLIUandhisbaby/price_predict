# -*- coding: utf-8 -*-
"""训练天气驱动指标模型并持久化。

Usage:
  python scripts/train_weather_model.py --index-code PROV_PU_pugfzclyc_a
  python scripts/train_weather_model.py --index-code PROV_PU_pugfzclyc_a --dry-run
  python scripts/train_weather_model.py --index-code PROV_PU_pugfzclyc_a \
      --start-date 2026-02-01 --end-date 2026-05-23

读取历史天气（[weather_source] 气象表）与历史指标值
（biz_price_model_original_data），在重叠期拟合 LightGBM 天气->指标模型，
保存到 model/weather_{index_code}.pkl。可用 --start-date/--end-date 限定训练
窗口（排除已知坏数据段）。模型为纯外生模型：输入只有天气变量 + 时刻。
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.config import get_config
from src.common.logging import get_logger, setup_logging
from src.common.metrics import smape
from src.db.connection import get_connection
from src.db.operations import query_to_dataframe
from src.db.schema import TABLE_ORIGINAL
from src.modeling.long_term.weather import WeatherIndexModel
from src.modeling.long_term.weather.pg_provider import PgWeatherProvider
from src.modeling.long_term.weather.settings import (
    model_root,
    weather_strategy_map,
    weather_var_specs,
)

logger = get_logger("train_weather")

_HOUR_COLS = [f"data{h:02d}00" for h in range(1, 25)]


def _group_for_index(index_code: str):
    for group, idx in weather_strategy_map().items():
        if idx == index_code:
            return group
    return None


def _normalize_date(s):
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")


def _load_index_history(conn, index_code: str, start_date=None, end_date=None) -> pd.DataFrame:
    cols = ", ".join(_HOUR_COLS)
    where = f"index_code = '{index_code}' AND (source IS NULL OR source = 1)"
    if start_date:
        where += f" AND data_date >= '{start_date}'"
    if end_date:
        where += f" AND data_date <= '{end_date}'"
    sql = f"""
        SELECT DISTINCT ON (index_code, data_date)
               data_date, {cols}
        FROM {TABLE_ORIGINAL}
        WHERE {where}
        ORDER BY index_code, data_date, source NULLS FIRST
    """
    df = query_to_dataframe(conn, sql)
    if df is None or df.empty:
        return pd.DataFrame(columns=["data_date", "hour", "value"])
    df = df.copy()
    df["data_date"] = _normalize_date(df["data_date"])
    m = df.melt(
        id_vars="data_date", value_vars=_HOUR_COLS,
        var_name="slot", value_name="value",
    )
    m["hour"] = m["slot"].map(lambda s: int(s[4:6]))
    m["value"] = pd.to_numeric(m["value"], errors="coerce")
    return m[["data_date", "hour", "value"]].dropna(subset=["value"])


def _r2(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def main():
    parser = argparse.ArgumentParser(description="训练天气驱动指标模型")
    parser.add_argument(
        "--index-code", required=True, help="目标 index_code (如 PROV_PU_pugfzclyc_a)"
    )
    parser.add_argument("--dry-run", action="store_true", help="仅训练评估，不保存模型")
    parser.add_argument("--start-date", default=None, help="训练窗口起始日 YYYY-MM-DD（可选，排除坏数据段）")
    parser.add_argument("--end-date", default=None, help="训练窗口结束日 YYYY-MM-DD（可选）")
    args = parser.parse_args()

    setup_logging(
        log_dir=os.path.join(os.path.dirname(__file__), "..", "log"),
        suffix="base",
        script_name="train_weather",
    )

    result = {"status": "success", "errorMsg": ""}
    try:
        group = _group_for_index(args.index_code)
        if group is None:
            raise ValueError(f"{args.index_code} 未在 [weather_boundary_strategy] 配置")
        var_specs = weather_var_specs(group)
        window = ""
        if args.start_date or args.end_date:
            window = f" 窗口={args.start_date or '..'}~{args.end_date or '..'}"
        logger.info("训练天气模型: index=%s group=%s var_specs=%s%s", args.index_code, group, var_specs, window)

        config = get_config()
        db_params = config.get_db_connection_params()
        with get_connection(db_params) as conn:
            pv = _load_index_history(conn, args.index_code, args.start_date, args.end_date)
            if pv.empty:
                raise ValueError(f"无 {args.index_code} 的历史数据（检查窗口/数据）")
            pv["data_date"] = _normalize_date(pv["data_date"])
            dates = sorted(pv["data_date"].unique())
            logger.info("指标历史: %d 天 (%s ~ %s)", len(dates), dates[0], dates[-1])

            provider = PgWeatherProvider(conn)
            weather = provider.load(dates, var_specs)
            if weather is None or weather.empty:
                raise ValueError("无法加载历史天气数据，检查 [weather_source] 配置")
            weather["data_date"] = _normalize_date(weather["data_date"])

            merged = pv.merge(weather, on=["data_date", "hour"], how="inner")
            merged = merged.dropna(subset=["value"])
            if merged.empty:
                raise ValueError("天气与指标历史无重叠日期")

            all_dates = sorted(merged["data_date"].unique())
            cut = max(1, int(len(all_dates) * 0.8))
            tr = merged[merged["data_date"].isin(set(all_dates[:cut]))]
            te = merged[merged["data_date"].isin(set(all_dates[cut:]))]

            feat_cols = [c for c in merged.columns if c not in ("data_date", "hour", "value")]

            hold = WeatherIndexModel()
            hold.fit(tr[["data_date", "hour"] + feat_cols], tr["value"].to_numpy())
            hold_r2 = float("nan")
            hold_smape = float("nan")
            if not te.empty:
                yp = hold.predict(te[["data_date", "hour"] + feat_cols])
                hold_r2 = _r2(te["value"].to_numpy(), yp)
                hold_smape = smape(yp, te["value"].to_numpy())

            model = WeatherIndexModel()
            model.fit(merged[["data_date", "hour"] + feat_cols], merged["value"].to_numpy())

            if not args.dry_run:
                root = model_root()
                os.makedirs(str(root), exist_ok=True)
                path = str(root / f"weather_{args.index_code}.pkl")
                model.save(path)
                logger.info("模型已保存: %s", path)

            train_r2 = _r2(
                merged["value"].to_numpy(),
                model.predict(merged[["data_date", "hour"] + feat_cols]),
            )
            logger.info(
                "训练完成: 样本=%d 天=%d 特征=%d 留出R2=%.4f 留出sMAPE=%.2f%% 训练R2=%.4f gap=%.4f",
                len(merged), len(all_dates), len(feat_cols), hold_r2, hold_smape,
                train_r2, train_r2 - hold_r2,
            )
    except Exception as exc:
        logger.exception("训练失败 index_code=%s", args.index_code)
        result = {"status": "failed", "errorMsg": str(exc)}

    print(json.dumps(result, ensure_ascii=False))
    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()