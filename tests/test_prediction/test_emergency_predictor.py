# -*- coding: utf-8 -*-
"""Tests for ``src.serving.emergency_predictor`` (emergency_short_only)."""

import logging
from datetime import date, datetime, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.db.data_rules import get_relevant_data_columns
from src.serving import emergency_predictor as ep_mod

TARGET = "T"
SHORT = "F1"
D_P = "2026-06-15"
DATA_POINT = 48
N = 48
_COLS = get_relevant_data_columns(DATA_POINT)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _settings(**over):
    s = {
        "enabled": True,
        "emergency_short_only": True,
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


def _window_days(n_days=15):
    """[D_p-14, D_p]：覆盖 2K 回放日 + 各自前三天。"""
    d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
    return [
        (d_p - timedelta(days=back)).strftime("%Y-%m-%d")
        for back in range(n_days - 1, -1, -1)
    ]


def _window_df(days, missing=()):
    rows = []
    for day in days:
        x, y = _curves(day)
        for code, vals in ((TARGET, y), (SHORT, x)):
            if (code, day) in missing:
                continue
            row = {"index_code": code, "data_date": day, "_date": day}
            row.update({c: float(v) for c, v in zip(_COLS, vals)})
            rows.append(row)
    return pd.DataFrame(rows)


class _FakeConnCtx:

    def __init__(self):
        self.conn = MagicMock()

    def __enter__(self):
        return self.conn

    def __exit__(self, *args):
        return False


def _model_cfg(model_type="day"):
    return {
        "target_code": TARGET,
        "type": model_type,
        "time_slots": [{"startDate": "2026-06-01", "endDate": "2026-06-14"}],
    }


def _run(settings=None, window_df=None, correction_type=1, dry_run=False,
         model_type="day", runtime_long=None, offline_error=None,
         missing=()):
    """Run the emergency predictor with all DB/model touchpoints mocked.

    *runtime_long* stubs ``runtime_long_predict``（运行时 LGBM 兜底腿）：
    None（默认）= 返回真实风格曲线的 stub；False = 返回 None（腿失效）。
    *offline_error* 让 ``_predict_with_offline_model`` 抛异常（离线腿失效）。
    """
    settings = _settings() if settings is None else settings
    cfg = _mk_cfg(settings)
    if window_df is None:
        window_df = _window_df(_window_days(), missing=missing)
    if runtime_long is None:
        runtime_long = MagicMock(
            side_effect=lambda df, day, n: _curves(day)[1])
    elif runtime_long is False:
        runtime_long = MagicMock(return_value=None)
    writer = MagicMock()
    point_writer = MagicMock()
    offline = MagicMock(side_effect=offline_error) if offline_error \
        else MagicMock()
    loader = MagicMock(return_value=window_df)
    model_log = MagicMock()
    with patch.object(ep_mod, "get_config", return_value=cfg), \
         patch.object(ep_mod, "get_connection",
                      return_value=_FakeConnCtx()), \
         patch.object(ep_mod, "load_base_params", return_value={}), \
         patch.object(ep_mod, "load_model_config",
                      return_value=_model_cfg(model_type)), \
         patch.object(ep_mod, "probe_predict_row_data_point",
                      return_value=DATA_POINT), \
         patch.object(ep_mod, "_load_window_data", loader), \
         patch.object(ep_mod, "runtime_long_predict", runtime_long), \
         patch.object(ep_mod, "_write_predict_interval_result", writer), \
         patch.object(ep_mod, "_write_predict_result", point_writer), \
         patch.object(ep_mod, "_predict_with_offline_model", offline), \
         patch.object(ep_mod, "write_model_log", model_log):
        result = ep_mod.run_emergency_short_predict(
            1, D_P, correction_type=correction_type, dry_run=dry_run,
            settings=settings,
        )
    return SimpleResult(
        result, writer, point_writer, offline, runtime_long, loader, model_log)


class SimpleResult:

    def __init__(self, result, writer, point_writer, offline,
                 runtime_long, loader, model_log):
        self.result = result
        self.writer = writer
        self.point_writer = point_writer
        self.offline = offline
        self.runtime_long = runtime_long
        self.loader = loader
        self.model_log = model_log


# ---------------------------------------------------------------------------
# Main path: pure isotonic (pooled previous-3-days fit) + residual interval
# ---------------------------------------------------------------------------


class TestEmergencyMainPath:

    def test_success_writes_interval_rows(self):
        r = _run()
        assert r.result["status"] == "success"
        assert r.writer.call_count == 1
        args, kwargs = r.writer.call_args
        assert args[1] == 1          # model_id
        assert args[2] == -1         # algorithm = -1 slot
        assert args[3] == D_P
        assert len(args[4]) == N     # y_pred
        assert kwargs["data_point"] == DATA_POINT
        assert kwargs["data_type"] == 1
        r.point_writer.assert_not_called()
        r.offline.assert_not_called()

    def test_prediction_close_to_truth(self):
        """前三天池化拟合 y=2x+100 → D_p 预测 ≈ y_true（clip 误差 ~1）。"""
        r = _run()
        assert r.result["status"] == "success"
        y_pred = r.writer.call_args.args[4]
        _, y_true = _curves(D_P)
        assert np.allclose(y_pred, y_true, atol=3.5)

    def test_interval_brackets_prediction(self):
        r = _run()
        y_pred = r.writer.call_args.args[4]
        y_lower = r.writer.call_args.args[5]
        y_upper = r.writer.call_args.args[6]
        assert np.all(y_lower <= y_pred)
        assert np.all(y_pred <= y_upper)

    def test_loader_window_spans_replay_and_fit_days(self):
        """取数窗口 ≥ 2K 回放日 + 前三天拟合。"""
        r = _run()
        args, kwargs = r.loader.call_args
        start = datetime.strptime(args[2], "%Y-%m-%d").date()
        end = datetime.strptime(args[3], "%Y-%m-%d").date()
        assert (end - start).days >= 13  # 10 回放日 + 3 拟合日
        assert args[1] == [TARGET, SHORT]
        assert kwargs["data_point"] == DATA_POINT

    def test_real_time_window_start_extended_one_extra_day(self):
        """实时目标(type='day')取数窗口按偏移**上界**多回看一天 = D_p − 14。"""
        r = _run()  # 默认 model_type="day"
        start = datetime.strptime(
            r.loader.call_args.args[2], "%Y-%m-%d").date()
        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        assert start == d_p - timedelta(days=14)  # 10 回放 + 3 拟合 + 1 偏移上界

    def test_real_time_pool_uses_d_minus_1_when_target_present(self):
        """实时目标且 D-1 目标电价可得 → 池化 [D-3, D-1]（顶层 clip 到 D-1 上限）。"""
        r = _run()  # 默认 model_type="day"，窗口内 D-1 目标齐备
        assert r.result["status"] == "success"
        y_pred = r.writer.call_args.args[4]
        _, y_true = _curves(D_P)
        assert y_pred[-1] == pytest.approx(y_true[-1] - 1.0, abs=1e-6)

    def test_real_time_pool_slides_to_d_minus_2_when_target_missing(self):
        """D-1 目标电价不可得 → 结束日滑到 D-2（= 改动前的固定行为）。"""
        d_minus1 = (datetime.strptime(D_P, "%Y-%m-%d").date()
                    - timedelta(days=1)).strftime("%Y-%m-%d")
        r = _run(missing={(TARGET, d_minus1)})
        assert r.result["status"] == "success"
        y_pred = r.writer.call_args.args[4]
        _, y_true = _curves(D_P)
        assert y_pred[-1] == pytest.approx(y_true[-1] - 2.0, abs=1e-6)

    def test_real_time_pool_logs_actual_window(self, caplog):
        """实际池化日可从 INFO 日志读出（可得 D-1 / 不可得 D-2）。"""
        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        d_minus1 = (d_p - timedelta(days=1)).strftime("%Y-%m-%d")
        d_minus2 = (d_p - timedelta(days=2)).strftime("%Y-%m-%d")

        with caplog.at_level(logging.INFO, logger="emergency_predictor"):
            _run()
        ok_msgs = [rec.getMessage() for rec in caplog.records
                   if "池化" in rec.getMessage()]
        assert any(d_minus1 in m for m in ok_msgs)

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="emergency_predictor"):
            _run(missing={(TARGET, d_minus1)})
        slid_msgs = [rec.getMessage() for rec in caplog.records
                     if "池化" in rec.getMessage()]
        assert any(d_minus2 in m for m in slid_msgs)
        assert not any(d_minus1 in m for m in slid_msgs)

    def test_no_residuals_degrades_to_zero_width_interval(self):
        """窗口仅有拟合三天 + 预测日 → 回放残差为空 → 零宽区间仍 success。

        用 dayPrev（恒 D-1 三日池化）语义构造，天然契合该三天窗口；实时
        目标(D-1 目标可得→D-1 起 / 不可得→D-2 起)的零宽路径由回放无有效
        日的既有用例（缺目标/短特征）覆盖。
        """
        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        days = [
            (d_p - timedelta(days=back)).strftime("%Y-%m-%d")
            for back in (3, 2, 1, 0)
        ]
        r = _run(window_df=_window_df(days), model_type="dayPrev")
        assert r.result["status"] == "success"
        y_pred = r.writer.call_args.args[4]
        y_lower = r.writer.call_args.args[5]
        y_upper = r.writer.call_args.args[6]
        assert np.array_equal(y_lower, y_pred)
        assert np.array_equal(y_upper, y_pred)

    def test_dry_run_skips_writer(self):
        r = _run(dry_run=True)
        assert r.result["status"] == "success"
        r.writer.assert_not_called()
        r.point_writer.assert_not_called()

    def test_settings_loaded_from_config_when_omitted(self):
        """settings=None → 从 config 加载并校验。"""
        settings = _settings()
        cfg = _mk_cfg(settings)
        with patch.object(ep_mod, "get_config", return_value=cfg), \
             patch.object(ep_mod, "get_connection",
                          return_value=_FakeConnCtx()), \
             patch.object(ep_mod, "load_base_params", return_value={}), \
             patch.object(ep_mod, "load_model_config",
                          return_value=_model_cfg()), \
             patch.object(ep_mod, "probe_predict_row_data_point",
                          return_value=DATA_POINT), \
             patch.object(ep_mod, "_load_window_data",
                          return_value=_window_df(_window_days())), \
             patch.object(ep_mod, "_write_predict_interval_result",
                          MagicMock()) as writer:
            result = ep_mod.run_emergency_short_predict(1, D_P)
        assert result["status"] == "success"
        assert writer.call_count == 1

    def test_invalid_settings_fail_without_db(self):
        cfg = _mk_cfg({})
        with patch.object(ep_mod, "get_config", return_value=cfg), \
             patch.object(ep_mod, "get_connection") as mconn:
            result = ep_mod.run_emergency_short_predict(1, D_P)
        assert result["status"] == "failed"
        assert "配置缺失" in result["errorMsg"]
        mconn.assert_not_called()


# ---------------------------------------------------------------------------
# correction_type=1: isotonic failure fallback chain
# ---------------------------------------------------------------------------


class TestIsoFailureFallback:

    def test_missing_predict_curve_falls_back_to_runtime_lgbm(self):
        """预测日特征曲线整条缺失 → 运行时 LGBM 兜底（点预测落库）。"""
        r = _run(missing={(SHORT, D_P)})
        assert r.result["status"] == "success"
        r.writer.assert_not_called()
        assert r.point_writer.call_count == 1
        args, kwargs = r.point_writer.call_args
        assert args[2] == -1
        assert args[3] == D_P
        assert len(args[4]) == N
        assert kwargs["data_type"] == 1
        r.offline.assert_not_called()  # 运行时 LGBM 成功则不再走离线

    def test_fit_failure_falls_back_to_runtime_lgbm(self):
        """前三天全缺 → 拟合零点对 → 兜底。"""
        r = _run(window_df=_window_df([D_P]))
        assert r.result["status"] == "success"
        assert r.point_writer.call_count == 1
        r.offline.assert_not_called()

    def test_runtime_lgbm_none_then_offline(self):
        """运行时 LGBM 失效 → 离线算法 4（algorithm=-1 落库）。"""
        r = _run(missing={(SHORT, D_P)}, runtime_long=False)
        assert r.result["status"] == "success"
        r.point_writer.assert_not_called()
        r.offline.assert_called_once()
        args, kwargs = r.offline.call_args
        assert args[0] == 1
        assert args[1] == 4  # FALLBACK_OFFLINE_ALGORITHM
        assert args[2] == D_P
        assert kwargs["correction_type"] == 1
        assert kwargs["write_algorithm"] == -1

    def test_both_legs_fail(self):
        r = _run(missing={(SHORT, D_P)}, runtime_long=False,
                 offline_error=RuntimeError("no pkl"))
        assert r.result["status"] == "failed"
        assert "均不可用" in r.result["errorMsg"]
        assert "model/1_4.pkl" in r.result["errorMsg"]

    def test_dry_run_fallback_writes_nothing(self):
        r = _run(missing={(SHORT, D_P)}, dry_run=True)
        assert r.result["status"] == "success"
        r.point_writer.assert_not_called()
        r.offline.assert_not_called()


# ---------------------------------------------------------------------------
# Fallback visibility (降级不再静默)
# ---------------------------------------------------------------------------


class TestFallbackVisibility:
    """兜底产出与保序同槽位 → 必须落 FALLBACK_MARK 标记 + 逐日诊断。"""

    def test_iso_failure_records_fallback_marker(self):
        r = _run(missing={(SHORT, D_P)})
        assert r.result["status"] == "success"
        r.model_log.assert_called_once()
        args, kwargs = r.model_log.call_args
        assert args[1] == 1                      # model_id
        assert kwargs["mark"] == ep_mod.FALLBACK_MARK
        assert D_P in args[2]
        assert "运行时 LGBM" in args[2]           # 实际产出路径
        assert "窗口逐日诊断" in args[2]

    def test_fit_failure_marker_carries_window_diagnosis(self):
        """前三天全缺（生产实时模型场景）：标记逐日指出缺失侧。"""
        r = _run(window_df=_window_df([D_P]))
        assert r.result["status"] == "success"
        text = r.model_log.call_args.args[2]
        assert "特征与目标均缺失" in text

    def test_offline_fallback_also_records_marker(self):
        r = _run(missing={(SHORT, D_P)}, runtime_long=False)
        assert r.result["status"] == "success"
        assert "离线 LightGBM" in r.model_log.call_args.args[2]

    def test_dry_run_fallback_writes_no_marker(self):
        r = _run(missing={(SHORT, D_P)}, dry_run=True)
        assert r.result["status"] == "success"
        r.model_log.assert_not_called()

    def test_both_legs_fail_writes_no_marker(self):
        r = _run(missing={(SHORT, D_P)}, runtime_long=False,
                 offline_error=RuntimeError("no pkl"))
        assert r.result["status"] == "failed"
        r.model_log.assert_not_called()

    def test_successful_isotonic_writes_no_marker(self):
        r = _run()
        assert r.result["status"] == "success"
        r.model_log.assert_not_called()

    def test_partial_pool_window_warns_with_diagnosis(self, caplog):
        """池化窗口仅 2/3 天可用（生产日前模型场景）→ WARNING + 诊断。"""
        d_minus1 = (datetime.strptime(D_P, "%Y-%m-%d").date()
                    - timedelta(days=1)).strftime("%Y-%m-%d")
        with caplog.at_level(logging.WARNING, logger="emergency_predictor"):
            r = _run(missing={(TARGET, d_minus1)}, model_type="dayPrev")
        assert r.result["status"] == "success"
        r.model_log.assert_not_called()  # 保序仍成功 → 无降级标记
        messages = [rec.getMessage() for rec in caplog.records]
        assert any(
            ep_mod.FALLBACK_MARK in m and "不完整" in m for m in messages
        )

    def test_iso_failure_logged_at_error(self, caplog):
        with caplog.at_level(logging.ERROR, logger="emergency_predictor"):
            _run(missing={(SHORT, D_P)})
        errors = [rec.getMessage() for rec in caplog.records
                  if rec.levelno >= logging.ERROR]
        assert any(ep_mod.FALLBACK_MARK in m for m in errors)


# ---------------------------------------------------------------------------
# correction_type=2/3: correction-triggered fallback chain
# ---------------------------------------------------------------------------


class TestCorrectionFallback:

    def test_correction_two_prefers_offline_lgbm(self):
        """修正触发 → 离线算法 4 优先（唯一消费修正后特征的路径）。"""
        r = _run(correction_type=2)
        assert r.result["status"] == "success"
        r.offline.assert_called_once()
        args, kwargs = r.offline.call_args
        assert args[1] == 4
        assert kwargs["correction_type"] == 2
        assert kwargs["write_algorithm"] == -1
        r.runtime_long.assert_not_called()   # 不走运行时 LGBM
        r.writer.assert_not_called()
        r.point_writer.assert_not_called()

    def test_correction_three_prefers_offline_lgbm(self):
        r = _run(correction_type=3)
        assert r.result["status"] == "success"
        r.offline.assert_called_once()
        assert r.offline.call_args.kwargs["correction_type"] == 3

    def test_offline_failure_degrades_to_runtime_lgbm(self):
        r = _run(correction_type=2, offline_error=RuntimeError("no pkl"))
        assert r.result["status"] == "success"
        r.offline.assert_called_once()
        assert r.point_writer.call_count == 1
        kwargs = r.point_writer.call_args.kwargs
        assert kwargs["data_type"] == 2  # day 模型下修正类型原样传递

    def test_dayprev_correction_writes_original_type2(self):
        """dayPrev 模型 correction_type=2：运行时 LGBM 兜底仍以原始
        correction_type=2 落库，与正常 (data_type=1) 结果键隔离、互不覆盖。"""
        r = _run(correction_type=2, model_type="dayPrev",
                 offline_error=RuntimeError("no pkl"))
        assert r.result["status"] == "success"
        kwargs = r.point_writer.call_args.kwargs
        assert kwargs["data_type"] == 2

    def test_both_legs_fail(self):
        r = _run(correction_type=2, offline_error=RuntimeError("no pkl"),
                 runtime_long=False)
        assert r.result["status"] == "failed"
        assert "修正触发" in r.result["errorMsg"]

    def test_main_path_not_used_for_correction(self):
        """修正触发不尝试保序主路径（保序不消费修正输入）。"""
        r = _run(correction_type=2)
        assert r.result["status"] == "success"
        r.writer.assert_not_called()


# ---------------------------------------------------------------------------
# 短特征重算修正接线（docs/竞价空间+修正计划.md）
# ---------------------------------------------------------------------------


class TestShortFeatureRecomputeWiring:

    def _run_recompute(self, settings=None, dry_run=False, recompute_result=None):
        """开启 recompute_short_feature 跑主路径，重算函数全 mock。

        返回 (result, writer, correction_writer, loader, recompute_mock)。
        """
        settings = _settings(recompute_short_feature=True) if settings is None \
            else settings
        cfg = _mk_cfg(settings)
        if recompute_result is None:
            recompute_result = {D_P: _curves(D_P)[0]}
        correction_writer = MagicMock()
        recompute_mock = MagicMock(return_value=recompute_result)
        extras_mock = MagicMock(return_value=["C1", "C2"])
        writer = MagicMock()
        loader = MagicMock(return_value=_window_df(_window_days()))
        with patch.object(ep_mod, "get_config", return_value=cfg), \
             patch.object(ep_mod, "get_connection",
                          return_value=_FakeConnCtx()), \
             patch.object(ep_mod, "load_base_params", return_value={}), \
             patch.object(ep_mod, "load_model_config",
                          return_value=_model_cfg()), \
             patch.object(ep_mod, "probe_predict_row_data_point",
                          return_value=DATA_POINT), \
             patch.object(ep_mod, "_load_window_data", loader), \
             patch.object(ep_mod, "recompute_extra_codes", extras_mock), \
             patch.object(ep_mod, "recompute_short_feature_curves",
                          recompute_mock), \
             patch.object(ep_mod, "_write_correction", correction_writer), \
             patch.object(ep_mod, "runtime_long_predict",
                          MagicMock(side_effect=lambda df, day, n:
                                    _curves(day)[1])), \
             patch.object(ep_mod, "_write_predict_interval_result", writer), \
             patch.object(ep_mod, "_write_predict_result", MagicMock()), \
             patch.object(ep_mod, "_predict_with_offline_model", MagicMock()):
            result = ep_mod.run_emergency_short_predict(
                1, D_P, dry_run=dry_run, settings=settings,
            )
        return result, writer, correction_writer, loader, recompute_mock

    def test_enabled_extends_codes_and_window(self):
        """开启重算 → 取数 code 扩展 + 窗口多回看 CORRECTION_HISTORY_DAYS 天。"""
        result, _, correction_writer, loader, recompute_mock = self._run_recompute()
        assert result["status"] == "success"
        codes = loader.call_args.args[1]
        assert codes == [TARGET, SHORT, "C1", "C2"]
        start = datetime.strptime(
            loader.call_args.args[2], "%Y-%m-%d").date()
        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        # 10 回放 + 3 拟合 + 1 偏移上界 + 3 修正历史
        assert start == d_p - timedelta(days=17)
        recompute_mock.assert_called_once()
        # 修正后的预测日曲线落库备查
        correction_writer.assert_called_once()
        args, _ = correction_writer.call_args
        assert args[1] == 1            # model_id
        assert args[2] == D_P
        assert args[3] == SHORT
        assert len(args[4]) == N

    def test_dry_run_skips_correction_write(self):
        result, writer, correction_writer, _, _ = self._run_recompute(dry_run=True)
        assert result["status"] == "success"
        writer.assert_not_called()
        correction_writer.assert_not_called()

    def test_recompute_miss_predict_day_skips_write(self):
        """预测日重算失败（返回 dict 无该键）→ 不落库，预测照常。"""
        result, writer, correction_writer, _, _ = self._run_recompute(
            recompute_result={})
        assert result["status"] == "success"
        assert writer.call_count == 1
        correction_writer.assert_not_called()

    def test_disabled_keeps_default_behavior(self):
        """开关缺省关闭 → 重算函数零介入、窗口与 code 不变。"""
        cfg = _mk_cfg(_settings())
        writer = MagicMock()
        loader = MagicMock(return_value=_window_df(_window_days()))
        extras_mock = MagicMock()
        recompute_mock = MagicMock()
        with patch.object(ep_mod, "get_config", return_value=cfg), \
             patch.object(ep_mod, "get_connection",
                          return_value=_FakeConnCtx()), \
             patch.object(ep_mod, "load_base_params", return_value={}), \
             patch.object(ep_mod, "load_model_config",
                          return_value=_model_cfg()), \
             patch.object(ep_mod, "probe_predict_row_data_point",
                          return_value=DATA_POINT), \
             patch.object(ep_mod, "_load_window_data", loader), \
             patch.object(ep_mod, "recompute_extra_codes", extras_mock), \
             patch.object(ep_mod, "recompute_short_feature_curves",
                          recompute_mock), \
             patch.object(ep_mod, "runtime_long_predict",
                          MagicMock(side_effect=lambda df, day, n:
                                    _curves(day)[1])), \
             patch.object(ep_mod, "_write_predict_interval_result", writer), \
             patch.object(ep_mod, "_write_predict_result", MagicMock()), \
             patch.object(ep_mod, "_predict_with_offline_model", MagicMock()):
            result = ep_mod.run_emergency_short_predict(
                1, D_P, settings=_settings())
        assert result["status"] == "success"
        extras_mock.assert_not_called()
        recompute_mock.assert_not_called()
        assert loader.call_args.args[1] == [TARGET, SHORT]
        start = datetime.strptime(
            loader.call_args.args[2], "%Y-%m-%d").date()
        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        assert start == d_p - timedelta(days=14)
