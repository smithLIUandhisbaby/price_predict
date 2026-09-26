# -*- coding: utf-8 -*-
"""Tests for ``src.serving.emergency_predictor`` (emergency_short_only)."""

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
         patch.object(ep_mod, "_predict_with_offline_model", offline):
        result = ep_mod.run_emergency_short_predict(
            1, D_P, correction_type=correction_type, dry_run=dry_run,
            settings=settings,
        )
    return SimpleResult(
        result, writer, point_writer, offline, runtime_long, loader)


class SimpleResult:

    def __init__(self, result, writer, point_writer, offline,
                 runtime_long, loader):
        self.result = result
        self.writer = writer
        self.point_writer = point_writer
        self.offline = offline
        self.runtime_long = runtime_long
        self.loader = loader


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
        """实时目标(type='day')取数窗口起始日多回看一天 = D_p − 14。"""
        r = _run()  # 默认 model_type="day"
        start = datetime.strptime(
            r.loader.call_args.args[2], "%Y-%m-%d").date()
        d_p = datetime.strptime(D_P, "%Y-%m-%d").date()
        assert start == d_p - timedelta(days=14)  # 10 回放 + 3 拟合 + 1 偏移

    def test_real_time_pool_prediction_unaffected_by_d_minus_1(self):
        """实时目标：池化用 [D-4, D-2]，D-1 目标缺失不影响点预测 y_pred。"""
        d_minus1 = (datetime.strptime(D_P, "%Y-%m-%d").date()
                    - timedelta(days=1)).strftime("%Y-%m-%d")
        r_full = _run()
        r_missing = _run(missing={(TARGET, d_minus1)})
        assert r_full.result["status"] == "success"
        assert r_missing.result["status"] == "success"
        assert np.array_equal(
            r_full.writer.call_args.args[4],
            r_missing.writer.call_args.args[4],
        )

    def test_no_residuals_degrades_to_zero_width_interval(self):
        """窗口仅有拟合三天 + 预测日 → 回放残差为空 → 零宽区间仍 success。

        用 dayPrev（D-1 三日池化）语义构造，天然契合该三天窗口；实时
        目标(D-2)的零宽路径由回放无有效日的既有用例（缺目标/短特征）
        覆盖。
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
