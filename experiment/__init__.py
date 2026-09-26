# -*- coding: utf-8 -*-
"""
实验框架 — 本地验证新特征工程/算法的独立实验环境。

本模块提供无数据库依赖的本地实验流水线，用于快速验证
新特征工程方法或新算法是否适配电价预测场景。

Usage:
    from experiment import ExperimentRunner

    runner = ExperimentRunner(
        data_path="data.csv",
        data_format="wide",
        target_code="PROV_PU_xxx",
        feature_codes=["code1", "code2"],
    )
    results = runner.run_all(output_path="results/")
"""

from experiment.experiment_runner import ExperimentRunner

__all__ = ["ExperimentRunner"]
