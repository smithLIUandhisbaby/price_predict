"""Weather-driven boundary strategy: forecast weather -> index curve.

Strictly exogenous: only weather variables and time-of-day are used as model
inputs (no actual-value features, no autoregressive lags), because those are
the only inputs available for future D+k dates.  Self-contained: does not
import the shared Config.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from src.common.logging import get_logger
from src.modeling.long_term.weather import WeatherIndexModel, align_cadence
from src.modeling.long_term.weather.pg_provider import PgWeatherProvider
from src.modeling.long_term.weather.settings import (
    model_root,
    weather_strategy_map,
    weather_var_specs,
)

logger = get_logger("weather_strategy")


def _group_for_index(index_code: str) -> Optional[str]:
    for group, idx in weather_strategy_map().items():
        if idx == index_code:
            return group
    return None


def _model_path(index_code: str) -> str:
    return str(model_root() / f"weather_{index_code}.pkl")


class WeatherDrivenStrategy:
    """Predict a boundary index curve from forecast weather.

    Returns the predicted curve aligned to ``data_point`` slots, or ``None``
    when the index is not weather-configured, the model file is missing, or no
    forecast weather is available - in all those cases the caller falls back to
    the existing statistical (mean3) / reuse-latest path.

    A pre-built *model* and *provider* may be injected for testing.
    """

    def __init__(
        self,
        conn=None,
        provider: Optional[PgWeatherProvider] = None,
        model: Optional[WeatherIndexModel] = None,
    ) -> None:
        self._conn = conn
        self._provider = provider
        self._model = model

    def predict(
        self,
        index_code: str,
        predict_date: str,
        target_date: str,
        data_point: int,
    ) -> Optional[np.ndarray]:
        group = _group_for_index(index_code)
        if group is None:
            return None

        if self._model is not None:
            model = self._model
        else:
            try:
                path = _model_path(index_code)
            except Exception as exc:
                logger.warning("解析模型路径失败 %s: %s，回退", index_code, exc)
                return None
            if not os.path.isfile(path):
                logger.info("天气模型缺失 %s，回退统计方法", path)
                return None
            model = WeatherIndexModel()
            try:
                model.load(path)
            except Exception as exc:
                logger.warning("加载天气模型失败 %s: %s，回退", path, exc)
                return None

        var_specs = weather_var_specs(group)
        provider = self._provider or PgWeatherProvider(self._conn)
        try:
            weather = provider.load([target_date], var_specs)
            if weather is None or weather.empty:
                logger.warning("无 %s 的预报天气 (%s)，回退", index_code, target_date)
                return None
            aligned = align_cadence(weather, data_point)
            if aligned.empty:
                return None
            curve = model.predict(aligned)
        except Exception as exc:
            logger.warning("天气预测异常 %s %s: %s，回退统计方法", index_code, target_date, exc)
            return None
        arr = np.asarray(curve, dtype=float).reshape(-1)
        # Power output (PV/wind) is physically non-negative; clamp small
        # negative predictions LightGBM can produce near zero-nighttime hours.
        return np.maximum(0.0, arr)