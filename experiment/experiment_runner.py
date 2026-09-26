# -*- coding: utf-8 -*-
"""
ExperimentRunner — 一站式实验入口。

封装数据加载→特征工程→训练→评估→对比全流程，
LLM 只需几行代码即可完成一个完整实验。

Usage:
    from experiment import ExperimentRunner

    runner = ExperimentRunner(
        data_path="price_data.csv",
        data_format="wide",
        target_code="PROV_PU_xxx",
        feature_codes=["code1", "code2"],
    )

    # 添加特征工程
    runner.add_lag_features(lags=[1, 24, 96])
    runner.add_fourier_features()

    # 运行实验
    results = runner.run_all(output_path="results/")
    comparison = runner.compare_models(algorithms=["GBR", "LightGBM", "RandomForest"])
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from experiment.data_loader import (
    build_X_y,
    load_data,
    split_by_date,
)
from experiment.feature_engineer import (
    add_custom_feature,
    add_fourier_features,
    add_lag_features,
    add_rolling_stats_features,
    add_time_features,
)
from experiment.model_runner import ModelRunner


class ExperimentRunner:
    """电价预测实验框架。

    Parameters
    ----------
    data_path : str
        本地数据文件路径 (CSV/Excel)。
    data_format : str
        数据格式: "auto" | "wide" | "long"。
    target_code : str
        目标指标 index_code。
    feature_codes : list[str]
        初始特征指标 index_code 列表。
    data_point : int
        数据点数量 (24/48/96)，宽表格式使用。
    train_ratio : float
        训练集比例。
    source_priority : bool
        是否按 source 优先级去重。
    """

    def __init__(
        self,
        data_path: str,
        data_format: str = "auto",
        target_code: str = "",
        feature_codes: Optional[List[str]] = None,
        data_point: int = 96,
        train_ratio: float = 0.8,
        source_priority: bool = True,
    ):
        self.data_path = data_path
        self.data_format = data_format
        self.target_code = target_code
        self.feature_codes = feature_codes or []
        self.data_point = data_point
        self.train_ratio = train_ratio
        self.source_priority = source_priority

        self._raw_df: Optional[pd.DataFrame] = None
        self._engineered_df: Optional[pd.DataFrame] = None
        self._X: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self._meta: Optional[pd.DataFrame] = None
        self._runner: Optional[ModelRunner] = None
        self._results: List[Dict[str, Any]] = []

    def load(self) -> "ExperimentRunner":
        """加载数据 (链式调用)。"""
        self._raw_df = load_data(
            self.data_path,
            data_format=self.data_format,
            data_point=self.data_point,
            source_priority=self.source_priority,
        )
        self._engineered_df = self._raw_df.copy()
        return self

    def add_lag_features(
        self,
        lags: Optional[List[int]] = None,
        codes: Optional[List[str]] = None,
    ) -> "ExperimentRunner":
        """添加滞后特征。"""
        if self._engineered_df is None:
            raise RuntimeError("请先调用 load()")

        target_codes = codes or (self.feature_codes + [self.target_code])
        self._engineered_df = add_lag_features(
            self._engineered_df,
            codes=target_codes,
            lags=lags,
            n_slots_per_day=self.data_point,
        )
        return self

    def add_fourier_features(
        self,
        periods: Optional[List[int]] = None,
        n_slots: Optional[int] = None,
    ) -> "ExperimentRunner":
        """添加傅里叶时间周期特征。"""
        if self._engineered_df is None:
            raise RuntimeError("请先调用 load()")

        self._engineered_df = add_fourier_features(
            self._engineered_df,
            n_slots=n_slots or self.data_point,
            periods=periods,
        )
        return self

    def add_time_features(
        self,
        n_slots: Optional[int] = None,
    ) -> "ExperimentRunner":
        """添加时间特征 (小时/星期/周末)。"""
        if self._engineered_df is None:
            raise RuntimeError("请先调用 load()")

        self._engineered_df = add_time_features(
            self._engineered_df,
            n_slots=n_slots or self.data_point,
        )
        return self

    def add_rolling_stats_features(
        self,
        codes: Optional[List[str]] = None,
        windows: Optional[List[int]] = None,
        stats: Optional[List[str]] = None,
    ) -> "ExperimentRunner":
        """添加滚动统计特征。"""
        if self._engineered_df is None:
            raise RuntimeError("请先调用 load()")

        target_codes = codes or (self.feature_codes + [self.target_code])
        self._engineered_df = add_rolling_stats_features(
            self._engineered_df,
            codes=target_codes,
            windows=windows,
            stats=stats,
        )
        return self

    def add_custom_feature(
        self,
        feature_name: str,
        fn: Callable[[pd.DataFrame], pd.Series],
    ) -> "ExperimentRunner":
        """注入自定义特征函数。"""
        if self._engineered_df is None:
            raise RuntimeError("请先调用 load()")

        self._engineered_df = add_custom_feature(
            self._engineered_df,
            feature_name=feature_name,
            fn=fn,
        )
        return self

    def build_dataset(
        self,
        target_code: Optional[str] = None,
        feature_codes: Optional[List[str]] = None,
        dropna: bool = True,
    ) -> "ExperimentRunner":
        """构建 X, y 数据集。"""
        if self._engineered_df is None:
            raise RuntimeError("请先调用 load()")

        tc = target_code or self.target_code
        fc = feature_codes or self.feature_codes

        self._X, self._y, self._meta = build_X_y(
            self._engineered_df,
            target_code=tc,
            feature_codes=fc,
            dropna=dropna,
        )
        return self

    def setup_runner(self) -> "ExperimentRunner":
        """创建 ModelRunner 并划分训练/测试集。"""
        if self._X is None or self._y is None:
            raise RuntimeError("请先调用 build_dataset()")

        X_train, X_test, y_train, y_test, meta_train, meta_test = split_by_date(
            self._X, self._y, self._meta, train_ratio=self.train_ratio
        )

        self._runner = ModelRunner(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            meta_train=meta_train,
            meta_test=meta_test,
        )
        return self

    def train_single(
        self,
        algorithm: str = "GBR",
        model_params: Optional[Dict[str, Any]] = None,
        custom_model: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """训练单个模型。"""
        if self._runner is None:
            self.setup_runner()

        return self._runner.train_and_evaluate(
            algorithm=algorithm,
            model_params=model_params,
            custom_model=custom_model,
        )

    def run_all(
        self,
        algorithms: Optional[List[str]] = None,
        model_params: Optional[Dict[str, Dict[str, Any]]] = None,
        output_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """运行所有算法。

        Parameters
        ----------
        algorithms : list[str], optional
            要运行的算法列表。
        model_params : dict, optional
            各算法超参数。
        output_path : str, optional
            结果输出目录。

        Returns
        -------
        list[dict]
            各模型训练结果。
        """
        if self._runner is None:
            self.setup_runner()

        self._results = self._runner.run_all(
            algorithms=algorithms,
            model_params=model_params,
        )

        if output_path:
            self._save_results(output_path)

        return self._results

    def compare_models(
        self,
        algorithms: Optional[List[str]] = None,
        model_params: Optional[Dict[str, Dict[str, Any]]] = None,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """对比多个模型。"""
        if self._runner is None:
            self.setup_runner()

        comparison = self._runner.compare_models(
            algorithms=algorithms,
            model_params=model_params,
        )

        if output_path:
            self._save_comparison(comparison, output_path)

        return comparison

    def _save_results(self, output_path: str) -> None:
        """保存结果到 CSV。"""
        from experiment.evaluator import output_results

        for r in self._results:
            algo = r["algorithm"]
            metrics = r["metrics"]
            output_results([{**metrics, "algorithm": algo}], output_path, algo)

    def _save_comparison(
        self,
        comparison: Dict[str, Any],
        output_path: str,
    ) -> None:
        """保存对比结果到 CSV。"""
        from experiment.evaluator import output_comparison

        output_comparison(comparison["comparison"], output_path)

    @property
    def raw_dataframe(self) -> Optional[pd.DataFrame]:
        """原始加载的数据。"""
        return self._raw_df

    @property
    def engineered_dataframe(self) -> Optional[pd.DataFrame]:
        """特征工程后的数据。"""
        return self._engineered_df

    @property
    def X(self) -> Optional[np.ndarray]:
        """特征矩阵。"""
        return self._X

    @property
    def y(self) -> Optional[np.ndarray]:
        """目标向量。"""
        return self._y

    @property
    def metadata(self) -> Optional[pd.DataFrame]:
        """元数据。"""
        return self._meta

    @property
    def results(self) -> List[Dict[str, Any]]:
        """最近一次运行的结果。"""
        return self._results
