# -*- coding: utf-8 -*-
"""
ModelRunner — 模型训练与评估。

封装训练/评估流水线，支持：
- 单模型训练与评估 (GBR/LightGBM/RF)
- 自定义模型注入 (继承 BaseModel 的任何类)
- 多模型对比

注：算法 7（IsotonicShortTerm）与 -1（LongShortFusion）为运行时算法，
仅服务于生产 D+1 预测链路（src/serving/fusion_predictor.py），
不适用本离线实验框架，故不在解析映射中。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class ModelRunner:
    """模型训练与评估运行器。

    Parameters
    ----------
    X_train, X_test : np.ndarray
        训练/测试特征矩阵。
    y_train, y_test : np.ndarray
        训练/测试目标向量。
    meta_train, meta_test : pd.DataFrame, optional
        训练/测试元数据 (data_date, time_slot)。
    """

    def __init__(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        meta_train: Optional[pd.DataFrame] = None,
        meta_test: Optional[pd.DataFrame] = None,
    ):
        self.X_train = np.asarray(X_train, dtype=np.float64)
        self.X_test = np.asarray(X_test, dtype=np.float64)
        self.y_train = np.asarray(y_train, dtype=np.float64)
        self.y_test = np.asarray(y_test, dtype=np.float64)
        self.meta_train = meta_train
        self.meta_test = meta_test
        self._trained_models: Dict[str, Any] = {}

    def train_and_evaluate(
        self,
        algorithm: str = "GBR",
        model_params: Optional[Dict[str, Any]] = None,
        custom_model: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """训练单个模型并在测试集上评估。

        Parameters
        ----------
        algorithm : str
            算法名称: "GBR" | "GBR_v2" | "LightGBM" | "RandomForest"
            或数字 ID: 1 | 2 | 4 | 6。
        model_params : dict, optional
            模型超参数。
        custom_model : BaseModel, optional
            自定义模型实例 (优先级高于 algorithm)。

        Returns
        -------
        dict
            {
                "algorithm": str,
                "model": 训练好的模型,
                "y_pred": 预测值,
                "metrics": 评估指标,
                "loss_history": 损失曲线,
            }
        """
        from src.modeling.models import create_model, ALGORITHM_NAMES

        if custom_model is not None:
            model = custom_model
        else:
            algo_id = self._resolve_algorithm_id(algorithm)
            params = model_params or {}
            model = create_model(algo_id, params)

        model.fit(self.X_train, self.y_train)
        y_pred = model.predict(self.X_test)
        loss_history = model.get_loss_history()

        from experiment.evaluator import compute_all_metrics
        metrics = compute_all_metrics(y_pred, self.y_test)

        self._trained_models[algorithm] = model

        return {
            "algorithm": algorithm,
            "model": model,
            "y_pred": y_pred,
            "y_true": self.y_test,
            "metrics": metrics,
            "loss_history": loss_history,
        }

    def run_all(
        self,
        algorithms: Optional[List[str]] = None,
        model_params: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """训练并评估所有指定算法。

        Parameters
        ----------
        algorithms : list[str], optional
            要运行的算法列表。默认全部。
        model_params : dict, optional
            {algorithm: {param: value, ...}} 各算法的超参数。

        Returns
        -------
        list[dict]
            各模型的训练结果列表。
        """
        if algorithms is None:
            algorithms = ["GBR", "LightGBM", "RandomForest"]

        results = []
        for algo in algorithms:
            params = (model_params or {}).get(algo, {})
            result = self.train_and_evaluate(algorithm=algo, model_params=params)
            results.append(result)

        return results

    def compare_models(
        self,
        algorithms: Optional[List[str]] = None,
        model_params: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """对比多个模型的性能。

        Parameters
        ----------
        algorithms : list[str], optional
            要对比的算法列表。
        model_params : dict, optional
            各算法超参数。

        Returns
        -------
        dict
            {
                "results": list[dict],  # 各模型结果
                "comparison": dict,     # {model: {metrics}}
                "best_model": str,      # 最优模型名
                "best_accuracy": float, # 最优准确率
            }
        """
        results = self.run_all(algorithms=algorithms, model_params=model_params)

        comparison = {}
        best_model = None
        best_accuracy = -1.0

        for r in results:
            algo = r["algorithm"]
            accuracy = r["metrics"].get("accuracy", 0)
            comparison[algo] = r["metrics"]

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model = algo

        return {
            "results": results,
            "comparison": comparison,
            "best_model": best_model,
            "best_accuracy": best_accuracy,
        }

    @staticmethod
    def _resolve_algorithm_id(algorithm: str) -> int:
        """将算法名称解析为算法 ID。"""
        mapping = {
            "GBR": 1,
            "GBR_v2": 2,
            "LightGBM": 4,
            "RandomForest": 6,
            "1": 1, "2": 2, "4": 4, "6": 6,
        }
        if str(algorithm) in mapping:
            return mapping[str(algorithm)]
        raise ValueError(f"未知算法: {algorithm}。支持: {list(mapping.keys())}")


# ---------------------------------------------------------------------------
# 便捷工厂函数
# ---------------------------------------------------------------------------

def create_runner_from_data(
    X: np.ndarray,
    y: np.ndarray,
    meta: Optional[pd.DataFrame] = None,
    train_ratio: float = 0.8,
) -> ModelRunner:
    """从完整数据创建 ModelRunner (自动划分训练/测试集)。

    Parameters
    ----------
    X : np.ndarray
        特征矩阵。
    y : np.ndarray
        目标向量。
    meta : pd.DataFrame, optional
        元数据 (data_date, time_slot)。
    train_ratio : float
        训练集比例。

    Returns
    -------
    ModelRunner
    """
    from experiment.data_loader import split_by_date

    if meta is not None:
        X_train, X_test, y_train, y_test, meta_train, meta_test = split_by_date(
            X, y, meta, train_ratio=train_ratio
        )
    else:
        n_total = len(y)
        n_train = max(1, int(n_total * train_ratio))
        X_train, X_test = X[:n_train], X[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]
        meta_train = None
        meta_test = None

    return ModelRunner(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        meta_train=meta_train,
        meta_test=meta_test,
    )
