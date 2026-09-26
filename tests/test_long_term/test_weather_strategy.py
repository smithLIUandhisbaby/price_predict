# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

import src.modeling.long_term.boundary_strategies.weather as weather_mod
from src.modeling.long_term.boundary_strategies.weather import WeatherDrivenStrategy

# 测试自包含：strategy map 与省份 ini 解耦（各省份 [weather_boundary_strategy]
# 配置不同，如云南暂无天气数据源该段为空），固定注入一份映射。
_STRATEGY_MAP = {"pugfzclyc": "NMGX_PU_pugfzclyc_a", "pufdzclyc": "NMGX_PU_pufdzclyc_a"}


def _patch_strategy_map(monkeypatch):
    monkeypatch.setattr(weather_mod, "weather_strategy_map",
                        lambda: dict(_STRATEGY_MAP))


def _hourly_df(date="2026-07-11"):
    return pd.DataFrame(
        [
            {
                "data_date": date,
                "hour": h,
                "irradiance": float(h),
                "temperature": float(h),
            }
            for h in range(1, 25)
        ]
    )


class _FakeModel:
    """Stand-in WeatherIndexModel: predict ignores columns, returns constant."""

    def __init__(self, value=42.0):
        self._value = value

    def predict(self, df):
        return np.full(len(df), self._value)


class _FakeProvider:
    def __init__(self, df):
        self._df = df

    def load(self, dates, var_specs):
        if self._df.empty:
            return self._df.copy()
        return self._df[self._df["data_date"].isin(dates)].copy()


def test_not_configured_returns_none():
    s = WeatherDrivenStrategy(model=_FakeModel())
    assert s.predict("NMGX_PU_not_configured_a", "2026-07-09", "2026-07-11", 48) is None


def test_model_missing_falls_back(monkeypatch):
    # configured index but model file absent -> None (fallback), regardless of
    # whether real model files exist on disk.
    _patch_strategy_map(monkeypatch)
    monkeypatch.setattr(weather_mod, "_model_path", lambda code: f"/nonexistent/weather_{code}.pkl")
    s = WeatherDrivenStrategy(provider=_FakeProvider(_hourly_df()))
    assert s.predict("NMGX_PU_pufdzclyc_a", "2026-07-09", "2026-07-11", 48) is None


def test_predicts_with_injected_model(monkeypatch):
    _patch_strategy_map(monkeypatch)
    s = WeatherDrivenStrategy(
        provider=_FakeProvider(_hourly_df("2026-07-11")),
        model=_FakeModel(value=42.0),
    )
    curve = s.predict("NMGX_PU_pugfzclyc_a", "2026-07-09", "2026-07-11", 48)
    assert curve is not None
    assert len(curve) == 48
    assert np.allclose(curve, 42.0)


def test_no_weather_returns_none(monkeypatch):
    _patch_strategy_map(monkeypatch)
    empty = pd.DataFrame(columns=["data_date", "hour", "irradiance", "temperature"])
    s = WeatherDrivenStrategy(
        provider=_FakeProvider(empty),
        model=_FakeModel(),
    )
    assert s.predict("NMGX_PU_pugfzclyc_a", "2026-07-09", "2026-07-11", 48) is None

class _NegativeModel:
    """Simulates a model that predicts negative values at some hours."""

    def predict(self, df):
        n = len(df)
        out = np.full(n, 42.0)
        out[:6] = -10.0   # nighttime hours -> negative
        return out


def test_negative_predictions_clamped_to_zero(monkeypatch):
    _patch_strategy_map(monkeypatch)
    s = WeatherDrivenStrategy(
        provider=_FakeProvider(_hourly_df("2026-07-11")),
        model=_NegativeModel(),
    )
    curve = s.predict("NMGX_PU_pugfzclyc_a", "2026-07-09", "2026-07-11", 48)
    assert curve is not None
    assert len(curve) == 48
    assert np.all(curve >= 0.0), "curve should be non-negative"
    assert np.allclose(curve[:6], 0.0), "negative hours should be clamped to 0"
    assert np.allclose(curve[6:], 42.0), "positive hours should be unchanged"
