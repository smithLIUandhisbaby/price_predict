"""Weather -> index regression model (strictly exogenous, column-driven)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.modeling.long_term.weather.transform import build_features


class WeatherIndexModel:
    """Lightweight regressor mapping weather+calendar features to an index.

    Column-driven: at fit time it records the weather columns present
    (``feature_columns``) and persists them, so mean (``irradiance``) and
    per-city (``wind_speed__杭州市``) layouts are handled identically - the
    model just uses whatever columns the provider returned at training.

    Strictly exogenous: inputs are weather variables and time-of-day only -
    never actual-value indices or autoregressive lags, which are unavailable
    for future D+k dates.  Persisted via joblib to
    ``model/weather_{index_code}.pkl``.
    """

    def __init__(self) -> None:
        self.feature_columns = None
        self.model = None
        self.fitted = False

    def fit(self, weather_df: pd.DataFrame, y) -> None:
        self.feature_columns = [
            c for c in weather_df.columns if c not in ("data_date", "hour")
        ]
        X = build_features(weather_df, self.feature_columns, strict=True)
        y = np.asarray(y, dtype=float)
        mask = ~np.isnan(y)
        from lightgbm import LGBMRegressor

        self.model = LGBMRegressor(
            n_estimators=200,
            num_leaves=15,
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

    def predict(self, weather_df: pd.DataFrame) -> np.ndarray:
        if not self.fitted or self.model is None:
            raise RuntimeError("WeatherIndexModel not fitted")
        # non-strict: a city absent from a future forecast -> NaN -> LightGBM
        X = build_features(weather_df, self.feature_columns, strict=False)
        return self.model.predict(X)

    def save(self, path: str) -> None:
        import joblib

        joblib.dump(
            {"feature_columns": self.feature_columns, "model": self.model}, path
        )

    def load(self, path: str) -> None:
        import joblib

        obj = joblib.load(path)
        # back-compat: older pkls stored 'variables' instead of 'feature_columns'
        self.feature_columns = obj.get("feature_columns") or obj.get("variables")
        self.model = obj.get("model")
        self.fitted = self.model is not None