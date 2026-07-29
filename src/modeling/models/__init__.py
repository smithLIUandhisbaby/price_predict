# -*- coding: utf-8 -*-
"""Model factory — single source of truth for ``algorithm`` dispatch.

This module is the only place that maps an ``algorithm`` integer to a
concrete :class:`BaseModel` subclass.  All call sites — trainer,
short-term predictor, long-term predictor, ensemble stacking — must go
through :func:`create_model` rather than instantiating model classes
directly.  That way adding a new algorithm is a one-line registry edit
(plus the model implementation itself), not a hunt across the codebase.

Algorithm ID convention (see ``docs/算法实现.md``):

==========  ========================  ===============
``id``      class                     status
==========  ========================  ===============
``1``       :class:`GBRModel`        implemented (was Lasso)
``2``       :class:`GBRModel`        implemented (was Ridge)
``3``       *(reserved for XGBoost)*  not implemented
``4``       :class:`LightGBMModel`    implemented
``5``       *(reserved for LSTM)*     not implemented
``6``       :class:`RandomForestModel`  implemented
``7``       :class:`HistoricalMeanModel`  implemented
``-1``      :class:`StackingModel`    implemented (融合)
==========  ========================  ===============

``-1`` is reserved for the **fused** model output regardless of which
base learners are used inside — front-end code keys off ``algorithm =
-1`` to render "the production prediction".
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.modeling.models.base import BaseModel
from src.modeling.models.lasso_model import LassoModel
from src.modeling.models.ridge_model import RidgeModel
from src.modeling.models.lightgbm_model import LightGBMModel
from src.modeling.models.random_forest_model import RandomForestModel
from src.modeling.models.historical_mean_model import HistoricalMeanModel
from src.modeling.models.gbr_model import GBRModel


# StackingModel is imported lazily in create_model(-1) to avoid a circular
# import: stacking_model imports src.modeling.models.base, and importing the
# package __init__ first would otherwise try to import stacking_model again.
_REGISTRY: Dict[int, type] = {
    1: GBRModel,
    2: GBRModel,
    4: LightGBMModel,
    6: RandomForestModel,
    7: HistoricalMeanModel,
}

#: Display names — used by trainer log sections and front-end labels.
ALGORITHM_NAMES: Dict[int, str] = {
    1: "GBR",
    2: "GBR_v2",
    4: "LightGBM",
    6: "RandomForest",
    7: "HistoricalMean",
    -1: "Stacking",
}


def create_model(
    algorithm: int,
    params: Optional[Dict[str, Any]] = None,
) -> BaseModel:
    """Instantiate the :class:`BaseModel` registered for *algorithm*.

    Raises
    ------
    ValueError
        If *algorithm* is not in the registry.  Reserved-but-unimplemented
        IDs (3, 5) raise just like unknown IDs — the registry contains
        only working models.
    """
    if algorithm == -1:
        from src.modeling.ensemble.stacking_model import StackingModel
        return StackingModel(params or {})

    cls = _REGISTRY.get(algorithm)
    if cls is None:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    return cls(params or {})


__all__ = [
    "BaseModel",
    "LassoModel",
    "RidgeModel",
    "LightGBMModel",
    "RandomForestModel",
    "HistoricalMeanModel",
    "create_model",
    "ALGORITHM_NAMES",
]
