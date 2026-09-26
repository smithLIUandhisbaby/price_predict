"""PostgreSQL weather provider reading the renewal-mete table.

Province-modular: schema/table/column names come from [weather_source] config
(see src.modeling.long_term.weather.settings), so swapping to another province
only needs its own config section - no code change.

Supports two city modes per variable (from [weather_boundary_vars]):
  * ``mean``     - one province-mean column ``{var}`` (default; solar).
  * ``per_city`` - one column per city ``{var}__{city}`` (wind; lets the model
    learn spatial weighting instead of pre-averaging).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from src.common.errors import ConfigError
from src.common.logging import get_logger
from src.modeling.strategies.registry import register_weather_provider
from src.db.operations import query_to_dataframe
from src.modeling.long_term.weather.preprocess import clean_values, impute_hourly
from src.modeling.long_term.weather.settings import (
    parse_dtype_map,
    weather_source,
)

logger = get_logger("weather_provider")

# Canonical 24 hourly columns data0100..data2400 (01:00 .. 24:00).
_HOUR_COLS = [f"data{h:02d}00" for h in range(1, 25)]


class PgWeatherProvider:
    """Reads the mete table; aggregates per (variable, city_mode)."""

    def __init__(self, conn=None) -> None:
        self._conn = conn
        src = weather_source()
        schema = src.get("schema")
        if not schema:
            raise ConfigError(
                "[weather_source] schema 未配置"
                "（检查 config/provinces/<省>.ini [weather_source]）"
            )
        schema = schema.strip()
        if not schema:
            raise ConfigError("[weather_source] schema 不能为空")
        self.schema = schema
        self.table = src.get("table", "biz_energy_renewal_mete_data")
        self.date_col = src.get("date_column", "data_date")
        self.dtype_col = src.get("data_type_column", "data_type")
        self.city_col = src.get("city_column", "city")
        self.city_subset = [
            c.strip() for c in src.get("city_subset", "").split(",") if c.strip()
        ]
        self.dtype_map = parse_dtype_map(src.get("data_type_map", ""))
        self._var_to_label = {role: label for label, role in self.dtype_map.items()}

    def _qualified(self) -> str:
        return f"{self.schema}.{self.table}"

    def load(self, dates: List[str], var_specs: List[Tuple[str, str]]) -> pd.DataFrame:
        """Load weather for *dates*; return one row per (data_date, hour).

        ``var_specs`` is a list of ``(variable, city_mode)``.  Returns columns
        ``data_date, hour`` plus one column per variable (mean) or per
        (variable, city) (per_city).
        """
        if not dates or not var_specs:
            return pd.DataFrame(columns=["data_date", "hour"])
        wanted = [
            (var, mode, self._var_to_label[var])
            for var, mode in var_specs
            if var in self._var_to_label
        ]
        if not wanted:
            logger.warning(
                "no data_type labels resolved for var_specs=%s; check data_type_map",
                var_specs,
            )
            return pd.DataFrame(columns=["data_date", "hour"])
        labels = list({label for _, _, label in wanted})
        cols_str = ", ".join(_HOUR_COLS)
        dates_sql = ", ".join(f"'{d}'" for d in dates)
        labels_sql = ", ".join(f"'{l}'" for l in labels)
        sql = (
            f"SELECT {self.dtype_col} AS dtype, {self.date_col} AS data_date, "
            f"{self.city_col} AS city, {cols_str} "
            f"FROM {self._qualified()} "
            f"WHERE {self.date_col} IN ({dates_sql}) "
            f"AND {self.dtype_col} IN ({labels_sql})"
        )
        df = query_to_dataframe(self._conn, sql)
        return self._aggregate(df, wanted)

    def _aggregate(
        self, raw: pd.DataFrame, wanted: List[Tuple[str, str, str]]
    ) -> pd.DataFrame:
        if raw is None or raw.empty:
            return pd.DataFrame(columns=["data_date", "hour"])
        df = raw.copy()
        for c in _HOUR_COLS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if self.city_subset and self.city_col in df.columns:
            df = df[df[self.city_col].astype(str).isin(self.city_subset)]

        frames = []
        for var, mode, label in wanted:
            sub = df[df["dtype"].astype(str) == label]
            if sub.empty:
                continue
            sub = clean_values(sub, var, _HOUR_COLS)
            if mode == "per_city":
                m = sub.melt(
                    id_vars=["data_date", self.city_col],
                    value_vars=_HOUR_COLS,
                    var_name="slot",
                    value_name=var,
                )
                m["hour"] = m["slot"].map(lambda s: int(s[4:6]))
                p = m.pivot_table(
                    index=["data_date", "hour"],
                    columns=self.city_col,
                    values=var,
                    aggfunc="mean",
                )
                p.columns = [f"{var}__{c}" for c in p.columns]
                p = p.reset_index()
            else:
                g = sub.groupby("data_date")[_HOUR_COLS].mean()
                m = g.reset_index().melt(
                    id_vars="data_date",
                    value_vars=_HOUR_COLS,
                    var_name="slot",
                    value_name=var,
                )
                m["hour"] = m["slot"].map(lambda s: int(s[4:6]))
                p = m[["data_date", "hour", var]]
            frames.append(p)

        if not frames:
            return pd.DataFrame(columns=["data_date", "hour"])
        out = frames[0]
        for f in frames[1:]:
            out = out.merge(f, on=["data_date", "hour"], how="outer")
        value_cols = [c for c in out.columns if c not in ("data_date", "hour")]
        out = impute_hourly(out, value_cols)
        return out.sort_values(["data_date", "hour"]).reset_index(drop=True)

def _pg_provider_factory(conn=None) -> PgWeatherProvider:
    """Default PostgreSQL weather provider factory."""
    return PgWeatherProvider(conn)


register_weather_provider("pg", _pg_provider_factory)
