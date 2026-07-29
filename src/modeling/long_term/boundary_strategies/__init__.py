"""Boundary-condition prediction strategies.

Weather-driven indices dispatch to WeatherDrivenStrategy; all others keep the
existing statistical (mean3) / reuse-latest behaviour in boundary_predictor.
"""
from src.modeling.long_term.boundary_strategies.weather import WeatherDrivenStrategy

__all__ = ["WeatherDrivenStrategy", "try_weather_boundary"]


def try_weather_boundary(conn, index_code, predict_date, target_date, data_point):
    """Attempt weather-driven boundary prediction.

    Returns the predicted curve (numpy.ndarray) or ``None`` so the caller can
    fall back to the statistical / reuse-latest path.
    """
    return WeatherDrivenStrategy(conn).predict(
        index_code, predict_date, target_date, data_point
    )