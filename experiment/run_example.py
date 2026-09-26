# -*- coding: utf-8 -*-
"""
示例实验脚本 — 展示如何使用实验框架。

运行方式:
    cd d:\\CODE\\python\\datang\\ZHEJIANG\\price_predict
    conda activate datang
    python experiment/run_example.py

本脚本演示:
1. 生成模拟数据
2. 特征工程 (lag/fourier)
3. 训练多个模型
4. 结果输出
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

# 确保项目根目录在 sys.path 中
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def generate_mock_data(
    output_path: str = "experiment/mock_price_data.csv",
    n_days: int = 60,
    n_slots: int = 96,
    n_features: int = 5,
) -> str:
    """生成模拟电价数据 (宽表格式 CSV)。

    模拟真实场景:
    - 目标指标: 负荷电价 (含日内周期波动)
    - 特征指标: 负荷量、温度、湿度、发电量、降雨量
    - 数据点: 96 个 (15分钟粒度)
    """
    np.random.seed(42)
    dates = pd.date_range(end="2025-12-31", periods=n_days, freq="D")

    all_cols = []
    for h in range(0, 25):
        for m in (15, 30, 45):
            if h == 0 and m < 15:
                continue
            all_cols.append(f"data{h:02d}{m:02d}")
    all_cols.append("data2400")
    all_cols = all_cols[:96]

    target_code = "DEMO_PU_pugfzclyc_a"
    feature_codes = [
        "DEMO_PU_load",
        "DEMO_PU_temperature",
        "DEMO_PU_humidity",
        "DEMO_PU_generation",
        "DEMO_PU_rainfall",
    ]
    all_codes = [target_code] + feature_codes

    rows = []
    for d in dates:
        date_str = d.strftime("%Y-%m-%d")
        dayofweek = d.dayofweek

        for code in all_codes:
            base = np.random.uniform(50, 200)

            if code == target_code:
                # 目标: 负荷电价，含日内U型曲线
                hours = np.arange(n_slots) * 24 / n_slots
                daily_pattern = 1.5 - 1.0 * np.exp(-0.5 * ((hours - 14) / 4) ** 2)
                daily_pattern += 0.3 * np.sin(2 * np.pi * hours / 24)
                values = base * daily_pattern + np.random.normal(0, 10, n_slots)
                values = np.maximum(values, 10)
            elif code == "DEMO_PU_load":
                # 负荷量: 与电价正相关
                values = base * (0.8 + 0.6 * np.sin(2 * np.pi * np.arange(n_slots) / n_slots))
                values += np.random.normal(0, 5, n_slots)
            elif code == "DEMO_PU_temperature":
                # 温度: 日间波动
                hours = np.arange(n_slots) * 24 / n_slots
                values = 20 + 10 * np.sin(2 * np.pi * (hours - 6) / 24)
                values += np.random.normal(0, 2, n_slots)
            elif code == "DEMO_PU_humidity":
                values = 60 + 20 * np.sin(2 * np.pi * np.arange(n_slots) / n_slots + 1)
                values += np.random.normal(0, 3, n_slots)
            elif code == "DEMO_PU_generation":
                values = base * (0.7 + 0.3 * np.sin(2 * np.pi * np.arange(n_slots) / n_slots))
                values += np.random.normal(0, 5, n_slots)
            elif code == "DEMO_PU_rainfall":
                values = np.maximum(0, np.random.exponential(2, n_slots))

            row = {"index_code": code, "data_date": date_str}
            for i, col in enumerate(all_cols):
                row[col] = round(values[i], 2)
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"生成模拟数据: {output_path} ({len(df)} 行)")
    return output_path


def run_demo():
    """运行示例实验。"""
    from experiment import ExperimentRunner

    print("=" * 60)
    print("电价预测实验框架 — 示例演示")
    print("=" * 60)

    data_path = generate_mock_data()
    output_dir = "experiment/results"

    print("\n[Step 1] 创建 ExperimentRunner")
    runner = ExperimentRunner(
        data_path=data_path,
        data_format="wide",
        target_code="DEMO_PU_pugfzclyc_a",
        feature_codes=[
            "DEMO_PU_load",
            "DEMO_PU_temperature",
            "DEMO_PU_humidity",
            "DEMO_PU_generation",
            "DEMO_PU_rainfall",
        ],
        data_point=96,
        train_ratio=0.8,
    )

    print("\n[Step 2] 加载数据")
    runner.load()
    df = runner.raw_dataframe
    print(f"  原始数据: {len(df)} 行, {df['index_code'].nunique()} 个指标")

    print("\n[Step 3] 特征工程")
    print("  - 添加滞后特征 (lag=[1, 4, 8, 24, 96])")
    runner.add_lag_features(lags=[1, 4, 8, 24, 96])
    print("  - 添加傅里叶特征 (period=[1, 2, 4])")
    runner.add_fourier_features(periods=[1, 2, 4])
    print("  - 添加时间特征")
    runner.add_time_features()
    print("  - 添加滚动统计特征 (窗口=[24, 96])")
    runner.add_rolling_stats_features(windows=[24, 96])

    df_eng = runner.engineered_dataframe
    print(f"  特征工程后: {len(df_eng)} 行, {df_eng['index_code'].nunique()} 个指标")

    print("\n[Step 4] 构建数据集")
    runner.build_dataset(dropna=True)
    print(f"  X 形状: {runner.X.shape}")
    print(f"  y 形状: {runner.y.shape}")

    print("\n[Step 5] 训练与评估")
    comparison = runner.compare_models(
        algorithms=["GBR", "LightGBM", "RandomForest"],
        output_path=output_dir,
    )

    print("\n" + "=" * 60)
    print("实验结果")
    print("=" * 60)

    for algo, metrics in comparison["comparison"].items():
        print(f"\n  {algo}:")
        print(f"    accuracy:  {metrics['accuracy']:.4f}")
        print(f"    mape:      {metrics['mape']:.4f}")
        print(f"    smape:     {metrics['smape']:.4f}")
        print(f"    wmape:     {metrics['wmape']:.4f}")
        print(f"    rmse:      {metrics['rmse']:.4f}")
        print(f"    mae:       {metrics['mae']:.4f}")

    print(f"\n  最优模型: {comparison['best_model']} "
          f"(accuracy={comparison['best_accuracy']:.4f})")

    print(f"\n  结果文件: {output_dir}/")
    for f in os.listdir(output_dir):
        print(f"    - {f}")

    print("\n" + "=" * 60)
    print("实验完成!")
    print("=" * 60)

    return comparison


if __name__ == "__main__":
    run_demo()
