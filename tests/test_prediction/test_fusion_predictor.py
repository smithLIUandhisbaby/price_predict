# -*- coding: utf-8 -*-
"""Tests for ``src.serving.fusion_predictor`` (algorithms -1 and 7)."""

from datetime import date, datetime, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.db.data_rules import get_relevant_data_columns
from src.serving import fusion_predictor as fp_mod
from src.serving.predictor import PredictInputs

TARGET = "T"
SHORT = "F1"
D_P = "2026-06-15"
HISTORY_START = "2026-06-01"
DATA_POINT = 48
N = 48
_COLS = get_relevant_data_columns(DATA_POINT)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _settings(**over):
    s = {
        "enabled": True,
        "short_feature": SHORT,
        "short_train_fallback_days": 2,
        "min_train_points": 48,
        "stuck_unique_ratio": 0.5,
        "isotonic_increasing": True,
        "error_window_days": 5,
        "error_eps": 0.01,
        "short_weight_floor": 0.0,
        "short_weight_cap": 1.0,
        "interval_quantiles": [0.05, 0.95],
    }
    s.update(over)
    return s


def _mk_cfg(settings):
    cfg = MagicMock()
    cfg.get_long_short_fusion_settings.return_value = settings
    cfg.get_db_connection_params.return_value = {}
    return cfg


def _day_index(day):
    d0 = date(2026, 6, 1)
    return (datetime.strptime(day, "%Y-%m-%d").date() - d0).days


def _curves(day):
    """Perfectly monotone relation y = 2x + 100, drifting +0.5/day."""
    i = _day_index(day)
    x = 10.0 + 80.0 * np.arange(N) / (N - 1) + 0.5 * i
    return x, 2.0 * x + 100.0


def _history_days():
    """[历史起点, D_p]：time_slots startDate 到预测日。"""
    d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
    start = datetime.strptime(HISTORY_START, "%Y-%m-%d").date()
    n = (d_p - start).days
    return [
        (d_p - timedelta(days=back)).strftime("%Y-%m-%d")
        for back in range(n, -1, -1)
    ]


def _window_df(days, stuck_days=(), missing=()):
    """Wide rows for TARGET + SHORT over *days*.

    ``stuck_days`` get a constant SHORT curve (卡值); ``missing`` drops the
    (code, day) row entirely.
    """
    rows = []
    for day in days:
        x, y = _curves(day)
        for code, vals in ((TARGET, y), (SHORT, x)):
            if (code, day) in missing:
                continue
            if code == SHORT and day in stuck_days:
                vals = np.full(N, 50.0)
            row = {"index_code": code, "data_date": day, "_date": day}
            row.update({c: float(v) for c, v in zip(_COLS, vals)})
            rows.append(row)
    return pd.DataFrame(rows)


def _predict_day_df():
    return _window_df([D_P])


def _mk_inputs(raw_df, effective_ct=1, data_type=1):
    return PredictInputs(
        base_params={},
        model_config={"target_code": TARGET, "type": "day"},
        target_code=TARGET,
        time_slots=[{"startDate": HISTORY_START, "endDate": "2026-06-14"}],
        feature_codes=[SHORT],
        data_point=DATA_POINT,
        effective_correction_type=effective_ct,
        data_type=data_type,
        raw_df=raw_df,
    )


class _FakeConnCtx:
    def __init__(self):
        self.conn = MagicMock()

    def __enter__(self):
        return self.conn

    def __exit__(self, *args):
        return False


# ---------------------------------------------------------------------------
# run_fusion_predict (algorithm -1)
# ---------------------------------------------------------------------------


class TestRunFusionPredict:

    def _run(self, settings=None, window_df=None, effective_ct=1,
             data_type=None, dry_run=False):
        settings = settings if settings is not None else _settings()
        cfg = _mk_cfg(settings)
        if window_df is None:
            window_df = _window_df(_history_days())
        inputs = _mk_inputs(_predict_day_df(), effective_ct=effective_ct,
                            data_type=data_type if data_type is not None else effective_ct)
        writer = MagicMock()
        loader = MagicMock(return_value=window_df)
        with patch.object(fp_mod, "get_config", return_value=cfg), \
             patch.object(fp_mod, "get_connection", return_value=_FakeConnCtx()), \
             patch.object(fp_mod, "_assemble_predict_inputs", return_value=inputs), \
             patch.object(fp_mod, "_load_window_data", loader), \
             patch.object(fp_mod, "_write_predict_interval_result", writer):
            result = fp_mod.run_fusion_predict(
                1, D_P, correction_type=effective_ct, dry_run=dry_run,
            )
        return result, writer, loader

    def test_success_writes_three_rows(self):
        result, writer, _ = self._run()
        assert result["status"] == "success"
        assert writer.call_count == 1
        args, kwargs = writer.call_args
        assert args[1] == 1          # model_id
        assert args[2] == -1         # algorithm
        assert args[3] == D_P
        assert kwargs["data_point"] == DATA_POINT
        assert kwargs["data_type"] == 1

    def test_fused_curve_close_to_truth(self):
        """两支在干净数据上均准确 → 融合输出 ≈ y_true。"""
        result, writer, _ = self._run()
        assert result["status"] == "success"
        y_fused = writer.call_args.args[4]
        _, y_true = _curves(D_P)
        assert np.allclose(y_fused, y_true, atol=5.0)

    def test_interval_brackets_fused(self):
        result, writer, _ = self._run()
        y_fused = writer.call_args.args[4]
        y_lower = writer.call_args.args[5]
        y_upper = writer.call_args.args[6]
        assert np.all(y_lower <= y_fused)
        assert np.all(y_fused <= y_upper)

    def test_correction_type_propagates(self):
        result, writer, _ = self._run(effective_ct=3)
        assert result["status"] == "success"
        assert writer.call_args.kwargs["data_type"] == 3

    def test_assemble_inputs_receives_correction_type(self):
        cfg = _mk_cfg(_settings())
        inputs = _mk_inputs(_predict_day_df())
        assembler = MagicMock(return_value=inputs)
        window = _window_df(_history_days())
        with patch.object(fp_mod, "get_config", return_value=cfg), \
             patch.object(fp_mod, "get_connection", return_value=_FakeConnCtx()), \
             patch.object(fp_mod, "_assemble_predict_inputs", assembler), \
             patch.object(fp_mod, "_load_window_data", return_value=window), \
             patch.object(fp_mod, "_write_predict_interval_result", MagicMock()):
            res = fp_mod.run_fusion_predict(1, D_P, correction_type=2)
        assert res["status"] == "success"
        assert assembler.call_args.args[3] == 2

    def test_loader_uses_history_window(self):
        """取数窗口 = [time_slots 最早 startDate, D_p]，仅目标 + 短期特征。"""
        _, _, loader = self._run()
        args, kwargs = loader.call_args
        assert args[1] == [TARGET, SHORT]
        assert args[2] == HISTORY_START
        assert args[3] == D_P
        assert kwargs["data_point"] == DATA_POINT

    def test_short_history_degrades_to_pure_short(self):
        """历史不足（lag 特征无法形成）→ 长期支退化，纯短期输出。"""
        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        days = [
            (d_p - timedelta(days=back)).strftime("%Y-%m-%d")
            for back in (2, 1, 0)
        ]
        result, writer, _ = self._run(window_df=_window_df(days))
        assert result["status"] == "success"
        y_fused = writer.call_args.args[4]
        _, y_true = _curves(D_P)
        # 纯短期来自 D-1 拟合（漂移 1.0/天 → clip 误差 ≤ 2）
        assert np.allclose(y_fused, y_true, atol=3.0)

    def test_stuck_predict_day_degrades_to_pure_long(self):
        """预测日特征卡值 → 短期支退化（长期腿 LGBM 不受卡值门槛约束）。"""
        result, writer, _ = self._run(
            window_df=_window_df(_history_days(), stuck_days={D_P}))
        assert result["status"] == "success"
        assert writer.call_count == 1
        y_fused = writer.call_args.args[4]
        assert len(y_fused) == N
        assert not np.isnan(y_fused).any()

    def test_missing_predict_day_curve_fails(self):
        """预测日特征曲线整条缺失 → 两支均不可用 → failed。"""
        result, _, _ = self._run(
            window_df=_window_df(_history_days(), missing={(SHORT, D_P)}))
        assert result["status"] == "failed"
        assert "均不可用" in result["errorMsg"]

    def test_empty_window_fails(self):
        """窗口无数据 → 两支均不可用 → failed（v2 长期腿依赖历史曲线）。"""
        result, _, _ = self._run(window_df=pd.DataFrame())
        assert result["status"] == "failed"
        assert "均不可用" in result["errorMsg"]

    def test_dry_run_skips_writer(self):
        result, writer, _ = self._run(dry_run=True)
        assert result["status"] == "success"
        assert writer.call_count == 0

    def test_missing_settings_section_fails(self):
        result, _, _ = self._run(settings={})
        assert result["status"] == "failed"
        assert "配置缺失" in result["errorMsg"]

    def test_disabled_settings_fails(self):
        result, _, _ = self._run(settings=_settings(enabled=False))
        assert result["status"] == "failed"
        assert "未启用" in result["errorMsg"]

    def test_y_true_nan_backtest_day_skipped(self):
        """回测日 y_true 有 NaN → 该日跳过，不进入权重/残差。"""
        days = _history_days()
        window = _window_df(days)
        bad_day = days[7]
        mask = window["_date"] == bad_day
        # poison the TARGET row's first slot with NaN
        idx = window[(window["index_code"] == TARGET) & mask].index
        window.loc[idx[0], _COLS[0]] = np.nan
        result, writer, _ = self._run(window_df=window)
        assert result["status"] == "success"
        # weights still produced from the remaining days
        assert writer.call_count == 1

    def test_stuck_prev_day_joins_pool(self):
        """池化拟合转正：D_p-1 卡值不再触发回退/拒绝，照常参与池化，
        短期支仍可用（无质量门槛语义与应急路径一致）。"""
        days = _history_days()
        d_prev = days[-2]
        window = _window_df(days, stuck_days={d_prev})
        result, writer, _ = self._run(window_df=window)
        assert result["status"] == "success"
        assert writer.call_count == 1
        y_fused = writer.call_args.args[4]
        assert len(y_fused) == N
        assert np.isfinite(y_fused).all()

    def test_short_leg_slides_with_target_availability(self, caplog):
        """融合短期支池化窗口随 D-1 目标可得性滑动（可得起于 D-1 /
        不可得起于 D-2）。"""
        import logging

        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        d_minus1 = (d_p - timedelta(days=1)).strftime("%Y-%m-%d")
        d_minus2 = (d_p - timedelta(days=2)).strftime("%Y-%m-%d")

        with caplog.at_level(logging.INFO, logger="fusion_predictor"):
            result, _, _ = self._run()
        assert result["status"] == "success"
        msgs = [rec.getMessage() for rec in caplog.records]
        pool_msgs = [m for m in msgs if "短期支:" in m and "池化窗口" in m]
        assert pool_msgs and d_minus1 in pool_msgs[0]
        assert "mapper=isotonic" in pool_msgs[0]

        caplog.clear()
        window = _window_df(_history_days(), missing={(TARGET, d_minus1)})
        with caplog.at_level(logging.INFO, logger="fusion_predictor"):
            result2, _, _ = self._run(window_df=window)
        assert result2["status"] == "success"
        msgs2 = [rec.getMessage() for rec in caplog.records]
        pool_msgs2 = [m for m in msgs2 if "短期支:" in m and "池化窗口" in m]
        assert pool_msgs2 and d_minus2 in pool_msgs2[0]
        assert d_minus1 not in pool_msgs2[0]

    def test_empty_time_slots_fails(self):
        """time_slots 为空 → 无法确定长期腿历史起点 → failed。"""
        cfg = _mk_cfg(_settings())
        inputs = _mk_inputs(_predict_day_df())
        inputs.time_slots = []
        with patch.object(fp_mod, "get_config", return_value=cfg), \
             patch.object(fp_mod, "get_connection", return_value=_FakeConnCtx()), \
             patch.object(fp_mod, "_assemble_predict_inputs", return_value=inputs), \
             patch.object(fp_mod, "_load_window_data", MagicMock()), \
             patch.object(fp_mod, "_write_predict_interval_result", MagicMock()):
            res = fp_mod.run_fusion_predict(1, D_P)
        assert res["status"] == "failed"
        assert "历史起点" in res["errorMsg"]

    def test_emergency_switch_forwards_to_emergency_predictor(self):
        """emergency_short_only=true → 整体转发应急预测，不再装配融合输入。"""
        from src.serving import emergency_predictor as ep_mod
        fake = MagicMock(return_value={"status": "success", "errorMsg": ""})
        cfg = _mk_cfg(_settings(emergency_short_only=True))
        with patch.object(fp_mod, "get_config", return_value=cfg), \
             patch.object(fp_mod, "get_connection") as mconn, \
             patch.object(fp_mod, "_assemble_predict_inputs") as assembler, \
             patch.object(ep_mod, "run_emergency_short_predict", fake):
            res = fp_mod.run_fusion_predict(
                1, D_P, correction_type=2, dry_run=True)
        assert res["status"] == "success"
        fake.assert_called_once_with(
            1, D_P, correction_type=2, dry_run=True,
            settings=fake.call_args.kwargs["settings"],
        )
        fwd_settings = fake.call_args.kwargs["settings"]
        assert fwd_settings["short_feature"] == SHORT
        assert fwd_settings["emergency_short_only"] is True
        mconn.assert_not_called()
        assembler.assert_not_called()

    def test_emergency_switch_off_keeps_fusion_path(self):
        """emergency_short_only=false/缺省 → 原融合路径（回归保护）。"""
        from src.serving import emergency_predictor as ep_mod
        fake = MagicMock()
        inputs = _mk_inputs(_predict_day_df())
        cfg = _mk_cfg(_settings(emergency_short_only=False))
        with patch.object(fp_mod, "get_config", return_value=cfg), \
             patch.object(fp_mod, "get_connection", return_value=_FakeConnCtx()), \
             patch.object(fp_mod, "_assemble_predict_inputs", return_value=inputs), \
             patch.object(fp_mod, "_load_window_data",
                          return_value=_window_df(_history_days())), \
             patch.object(fp_mod, "_write_predict_interval_result", MagicMock()), \
             patch.object(ep_mod, "run_emergency_short_predict", fake):
            res = fp_mod.run_fusion_predict(1, D_P)
        assert res["status"] == "success"
        fake.assert_not_called()


# ---------------------------------------------------------------------------
# run_short_predict (algorithm 7)
# ---------------------------------------------------------------------------


class TestRunShortPredict:

    def _run(self, window_df=None, settings=None, dry_run=False,
             model_type="dayPrev"):
        settings = settings if settings is not None else _settings()
        cfg = _mk_cfg(settings)
        if window_df is None:
            d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
            days = [
                (d_p - timedelta(days=back)).strftime("%Y-%m-%d")
                for back in (2, 1, 0)
            ]
            window_df = _window_df(days)
        writer = MagicMock()
        loader = MagicMock(return_value=window_df)
        model_cfg = {"target_code": TARGET, "type": model_type, "time_slots": []}
        with patch.object(fp_mod, "get_config", return_value=cfg), \
             patch.object(fp_mod, "get_connection", return_value=_FakeConnCtx()), \
             patch.object(fp_mod, "load_base_params", return_value={}), \
             patch.object(fp_mod, "load_model_config", return_value=model_cfg), \
             patch.object(fp_mod, "probe_predict_row_data_point",
                          return_value=DATA_POINT), \
             patch.object(fp_mod, "_load_window_data", loader), \
             patch.object(fp_mod, "_write_predict_result", writer):
            result = fp_mod.run_short_predict(1, D_P, dry_run=dry_run)
        return result, writer, loader

    def test_success_writes_point_row(self):
        result, writer, _ = self._run()
        assert result["status"] == "success"
        assert writer.call_count == 1
        args, kwargs = writer.call_args
        assert args[1] == 1
        assert args[2] == 7
        assert args[3] == D_P
        assert kwargs["data_type"] == 1

    def test_prediction_follows_prev_day_mapping(self):
        """D-1 拟合 y=2x+100 → D_p 预测 ≈ 2x+100（顶点 clip 误差 1）。"""
        result, writer, _ = self._run()
        y_pred = writer.call_args.args[4]
        x, y_true = _curves(D_P)
        assert np.allclose(y_pred, y_true, atol=1.5)

    def test_falls_back_to_d_minus_2(self):
        """D_p-1 特征卡值 → 用 D_p-2 拟合（clip 误差 2，证明回退生效）。"""
        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        d_minus1 = (d_p - timedelta(days=1)).strftime("%Y-%m-%d")
        d_minus2 = (d_p - timedelta(days=2)).strftime("%Y-%m-%d")
        window = _window_df([d_minus2, d_minus1, D_P], stuck_days={d_minus1})
        result, writer, _ = self._run(window_df=window)
        assert result["status"] == "success"
        y_pred = writer.call_args.args[4]
        _, y_true = _curves(D_P)
        # trained on D-2: the top slot clips at y(D-2)max = y_true max - 2
        assert y_pred[-1] == pytest.approx(y_true[-1] - 2.0, abs=1e-6)

    def test_all_train_days_stuck_still_succeeds(self):
        """池化拟合转正：无质量门槛，训练日全卡值也照常参与池化拟合
        （仅剔 NaN），预测成功。"""
        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        d_minus1 = (d_p - timedelta(days=1)).strftime("%Y-%m-%d")
        d_minus2 = (d_p - timedelta(days=2)).strftime("%Y-%m-%d")
        window = _window_df(
            [d_minus2, d_minus1, D_P], stuck_days={d_minus1, d_minus2},
        )
        result, writer, _ = self._run(window_df=window)
        assert result["status"] == "success"
        assert writer.call_count == 1
        assert np.isfinite(writer.call_args.args[4]).all()

    def test_missing_predict_day_curve_fails(self):
        window = _window_df([D_P], missing={(SHORT, D_P)})
        result, _, _ = self._run(window_df=window)
        assert result["status"] == "failed"
        assert "原始曲线" in result["errorMsg"]

    def test_dry_run_skips_writer(self):
        result, writer, _ = self._run(dry_run=True)
        assert result["status"] == "success"
        assert writer.call_count == 0

    def test_missing_settings_section_fails(self):
        result, _, _ = self._run(settings={})
        assert result["status"] == "failed"
        assert "配置缺失" in result["errorMsg"]

    def test_real_time_train_day_is_d_minus_1_when_target_present(self):
        """实时目标(docs/实时电价预测修改.md §10) + D-1 目标可得 → 训练日
        = D-1（顶层 slot 按 D-1 上限 clip）。"""
        result, writer, _ = self._run(model_type="day")
        assert result["status"] == "success"
        y_pred = writer.call_args.args[4]
        _, y_true = _curves(D_P)
        assert y_pred[-1] == pytest.approx(y_true[-1] - 1.0, abs=1e-6)

    def test_real_time_train_day_slides_to_d_minus_2_when_target_missing(self):
        """D-1 目标电价不可得 → 训练日滑到 D-2（= 改动前的固定行为）。"""
        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        d_minus1 = (d_p - timedelta(days=1)).strftime("%Y-%m-%d")
        days = [
            (d_p - timedelta(days=back)).strftime("%Y-%m-%d")
            for back in (3, 2, 1, 0)
        ]
        window = _window_df(days, missing={(TARGET, d_minus1)})
        result, writer, _ = self._run(window_df=window, model_type="day")
        assert result["status"] == "success"
        y_pred = writer.call_args.args[4]
        _, y_true = _curves(D_P)
        assert y_pred[-1] == pytest.approx(y_true[-1] - 2.0, abs=1e-6)

    def test_real_time_window_start_extended_to_d_minus_4(self):
        """实时目标(type='day')：加载窗口覆盖池化取数需要
        = D_p − (EMERGENCY_FIT_DAYS + max_offset − 1) = D_p − 4。"""
        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        result, _, loader = self._run(model_type="day")
        assert result["status"] == "success"
        assert loader.call_args.args[2] == \
            (d_p - timedelta(days=4)).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# run_predict dispatch (runtime algorithms)
# ---------------------------------------------------------------------------


class TestRunPredictDispatch:

    def test_minus_one_dispatches_to_fusion(self):
        from src.serving import predictor as predictor_mod
        fake = MagicMock(return_value={"status": "success", "errorMsg": ""})
        with patch.object(fp_mod, "run_fusion_predict", fake):
            res = predictor_mod.run_predict(1, -1, D_P)
        fake.assert_called_once_with(1, D_P, correction_type=1, dry_run=False)
        assert res["status"] == "success"

    def test_seven_dispatches_to_short(self):
        from src.serving import predictor as predictor_mod
        fake = MagicMock(return_value={"status": "success", "errorMsg": ""})
        with patch.object(fp_mod, "run_short_predict", fake):
            res = predictor_mod.run_predict(1, 7, D_P)
        fake.assert_called_once_with(1, D_P, dry_run=False)
        assert res["status"] == "success"

    def test_invalid_correction_type_fails_before_dispatch(self):
        from src.serving import predictor as predictor_mod
        fake = MagicMock()
        with patch.object(fp_mod, "run_fusion_predict", fake):
            res = predictor_mod.run_predict(1, -1, D_P, correction_type=9)
        assert res["status"] == "failed"
        fake.assert_not_called()
