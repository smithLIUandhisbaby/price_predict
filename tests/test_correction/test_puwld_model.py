# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.correction.puwld_model``.

LightGBM 修正模型：特征构造、fit/predict、save/load 往返、缺列对齐、
以及 ensure_model 的 load-or-train / 异常日剔除 / 训练日不足契约。
"""

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.modeling.correction import puwld_model as pm

# 24 点粒度 — 保持测试轻量
DATA_COLS_24 = [f"data{h:02d}00" for h in range(1, 25)]

SETTINGS = {
    "day_median_min": 12000.0,
    "load_ratio_min": 0.15,
    "stuck_unique_ratio": 0.5,
    "train_lookback_days": 400,
    "min_train_days": 5,
}


def _make_training_frame(n_days=30, seed=0):
    """合成训练集: target = 0.35*load - 0.2*solar + 噪声。"""
    rng = np.random.RandomState(seed)
    frames, targets = [], []
    dates = pd.date_range("2026-01-01", periods=n_days).strftime("%Y-%m-%d")
    for d in dates:
        load = 60000 + 10000 * rng.rand(len(DATA_COLS_24))
        solar = 8000 * rng.rand(len(DATA_COLS_24))
        target = 0.35 * load - 0.2 * solar + rng.normal(0, 100, len(DATA_COLS_24))
        frames.append(pm.build_feature_frame(
            d, DATA_COLS_24, {"puxtfhyc": load, "pugfzclyc": solar},
        ))
        targets.append(target)
    return pd.concat(frames, ignore_index=True), np.concatenate(targets)


class TestHelpers:

    def test_col_to_minutes(self):
        assert pm.col_to_minutes("data0015") == 15
        assert pm.col_to_minutes("data0100") == 60
        assert pm.col_to_minutes("data2400") == 1440

    def test_build_feature_frame_shape_and_columns(self):
        vals = np.arange(24, dtype=float)
        df = pm.build_feature_frame("2026-06-25", DATA_COLS_24, {"puxtfhyc": vals})
        assert len(df) == 24
        assert list(df.columns) == ["data_date", "minute", "puxtfhyc"]
        assert df["minute"].iloc[0] == 60
        assert df["minute"].iloc[-1] == 1440


class TestPuwldCorrectionModel:

    def test_fit_predict_recovers_relationship(self):
        df, y = _make_training_frame()
        model = pm.PuwldCorrectionModel()
        model.fit(df, y)
        assert model.fitted
        assert model.feature_groups == ["puxtfhyc", "pugfzclyc"]

        pred = model.predict(df)
        assert pred.shape == y.shape
        # 训练集上应基本还原线性关系 (LightGBM，宽松界)
        mape = float(np.mean(np.abs(pred - y) / np.abs(y)))
        assert mape < 0.10

    def test_predict_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            pm.PuwldCorrectionModel().predict(pd.DataFrame())

    def test_predict_with_missing_group_column(self):
        """预测时某伴随指标缺失 → 按训练列补 NaN，不抛异常。"""
        df, y = _make_training_frame()
        model = pm.PuwldCorrectionModel()
        model.fit(df, y)

        frame = pm.build_feature_frame(
            "2026-06-25", DATA_COLS_24,
            {"puxtfhyc": np.full(24, 65000.0)},   # pugfzclyc 缺席
        )
        pred = model.predict(frame)
        assert pred.shape == (24,)
        assert np.isfinite(pred).all()

    def test_save_load_roundtrip(self, tmp_path):
        df, y = _make_training_frame(n_days=10)
        model = pm.PuwldCorrectionModel()
        model.fit(df, y)
        path = str(tmp_path / "correction_test.pkl")
        model.save(path)

        loaded = pm.PuwldCorrectionModel()
        loaded.load(path)
        assert loaded.fitted
        assert loaded.feature_groups == model.feature_groups
        np.testing.assert_allclose(loaded.predict(df), model.predict(df))


class TestEnsureModel:

    def _wide_history(self, n_days, anomalous_days=0):
        """构造 _load_history_wide 返回的宽表 (target + 负荷两个指标)。"""
        rng = np.random.RandomState(42)
        rows = []
        dates = pd.date_range("2026-01-01", periods=n_days).strftime("%Y-%m-%d")
        for i, d in enumerate(dates):
            load = 60000 + 10000 * rng.rand(len(DATA_COLS_24))
            if i < anomalous_days:
                target = np.full(len(DATA_COLS_24), 2200.0)   # P1 卡值日
            else:
                target = 0.35 * load + rng.normal(0, 100, len(DATA_COLS_24))
            rows.append({"index_code": "ZJ_PU_puwld_a", "data_date": d,
                         **dict(zip(DATA_COLS_24, target))})
            rows.append({"index_code": "ZJ_PU_puxtfhyc_a", "data_date": d,
                         **dict(zip(DATA_COLS_24, load))})
        return pd.DataFrame(rows)

    def _ensure(self, tmp_path, raw_df, settings=None, dry_run=False):
        path = str(tmp_path / "correction_ZJ_PU_puwld_a.pkl")
        with patch.object(pm, "model_path", return_value=path), \
             patch.object(pm, "query_to_dataframe", return_value=raw_df):
            model = pm.ensure_model(
                MagicMock(),
                target_code="ZJ_PU_puwld_a",
                feature_code_map={"puxtfhyc": "ZJ_PU_puxtfhyc_a"},
                data_cols=DATA_COLS_24,
                settings=settings or SETTINGS,
                predict_date="2026-06-25",
                dry_run=dry_run,
            )
        return model, path

    def test_trains_and_saves_when_missing(self, tmp_path):
        model, path = self._ensure(tmp_path, self._wide_history(20))
        assert model is not None and model.fitted
        assert os.path.isfile(path)

    def test_loads_existing_model_without_retraining(self, tmp_path):
        model, path = self._ensure(tmp_path, self._wide_history(20))
        # 第二次: query 返回空也应直接加载 pkl，不触发训练
        model2, _ = self._ensure(tmp_path, pd.DataFrame())
        assert model2 is not None and model2.fitted
        assert model2.feature_groups == model.feature_groups

    def test_anomalous_days_excluded_from_training(self, tmp_path):
        """10 天中 6 天卡值 → 正常日 4 < min_train_days=5 → 放弃训练。

        若异常日未被剔除，10 天足够训练 — 该断言证明剔除生效。
        """
        raw = self._wide_history(10, anomalous_days=6)
        model, path = self._ensure(tmp_path, raw)
        assert model is None
        assert not os.path.isfile(path)

    def test_insufficient_days_returns_none(self, tmp_path):
        model, path = self._ensure(tmp_path, self._wide_history(3))
        assert model is None
        assert not os.path.isfile(path)

    def test_empty_history_returns_none(self, tmp_path):
        model, _ = self._ensure(tmp_path, pd.DataFrame())
        assert model is None

    def test_dry_run_trains_but_does_not_save(self, tmp_path):
        model, path = self._ensure(tmp_path, self._wide_history(20), dry_run=True)
        assert model is not None and model.fitted
        assert not os.path.isfile(path)
