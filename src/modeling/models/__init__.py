# -*- coding: utf-8 -*-
"""Model factory — single source of truth for ``algorithm`` dispatch.

This module is the only place that maps an ``algorithm`` integer to a
concrete :class:`BaseModel` subclass.  All call sites — trainer,
short-term predictor, long-term predictor, ensemble fusion — must go
through :func:`create_model` rather than instantiating model classes
directly.  That way adding a new algorithm is a one-line registry edit
(plus the model implementation itself), not a hunt across the codebase.

Algorithm ID convention (see ``docs/算法实现.md``):

==========  =============================  ===============
``id``      class                          status
==========  =============================  ===============
``1``       :class:`GBRModel`              implemented (was Lasso)
``2``       :class:`GBRModel`              implemented (was Ridge)
``3``       *(reserved for XGBoost)*       not implemented
``4``       :class:`LightGBMModel`         implemented
``5``       *(reserved for LSTM)*          not implemented
``6``       :class:`RandomForestModel`     implemented
``7``       :class:`IsotonicShortTermModel`  implemented（运行时拟合）
``8``       :class:`TheilSenBagShortTermModel` implemented（运行时拟合）
``-1``      :class:`LongShortFusionModel`   implemented（运行时融合）
==========  =============================  ===============

``7``, ``8`` and ``-1`` are **runtime algorithms** — they have no offline
training artifact.  ``8`` is the Theil-Sen + bootstrap short-term mapper
used by the real-time slot (``short_mapper = theil_bag``); it is internal
to the short-leg dispatch and is never written to ``biz_price_model``.
``-1`` is reserved for the **fused** model output
regardless of which models are combined inside — front-end code keys off
``algorithm = -1`` to render "the production prediction".  See
docs/浙江算法改造.md.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.modeling.models.base import BaseModel
from src.modeling.models.lasso_model import LassoModel
from src.modeling.models.ridge_model import RidgeModel
from src.modeling.models.lightgbm_model import LightGBMModel
from src.modeling.models.random_forest_model import RandomForestModel
from src.modeling.models.isotonic_short_model import IsotonicShortTermModel
from src.modeling.models.theil_sen_short_model import TheilSenBagShortTermModel
from src.modeling.models.gbr_model import GBRModel


# Runtime algorithms are imported lazily in create_model to avoid a circular
# import: their modules import src.modeling.models.base, and importing the
# package __init__ first would otherwise try to import them again.
_REGISTRY: Dict[int, type] = {
    1: GBRModel,
    2: GBRModel,
    4: LightGBMModel,
    6: RandomForestModel,
    7: IsotonicShortTermModel,
    8: TheilSenBagShortTermModel,
}

#: Display names — used by trainer log sections and front-end labels.
ALGORITHM_NAMES: Dict[int, str] = {
    1: "GBR",
    2: "GBR_v2",
    4: "LightGBM",
    6: "RandomForest",
    7: "IsotonicShort",
    8: "TheilSenBagShort",
    -1: "LongShortFusion",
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
        from src.modeling.ensemble.long_short_fusion import LongShortFusionModel
        return LongShortFusionModel(params or {})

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
    "IsotonicShortTermModel",
    "TheilSenBagShortTermModel",
    "create_model",
    "ALGORITHM_NAMES",
]
