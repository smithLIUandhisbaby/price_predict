# -*- coding: utf-8 -*-
"""
Training logger that persists condensed logs to database.

Captures training milestones and writes them to
``<schema>.biz_price_model_training_log`` in a human-readable format.

Usage::

    from src.common.db_logger import TrainingLogger

    log = TrainingLogger(model_id=123)
    log.start("模型训练任务启动")
    log.section("数据集划分")
    log.info("加载数据集: 87,600 条样本")
    log.info("训练集: 70% (61,320 条)")
    log.finish_section("数据集划分")
    log.finish()  # writes to DB
"""

from datetime import datetime
from typing import List, Optional

import pandas as pd

from src.db.connection import get_connection
from src.db.operations import insert_dataframe
from src.db.schema import TABLE_TRAINING_LOG


class TrainingLogger:
    """Condensed training logger that persists to database.

    Collects log messages in memory, then writes the full log to
    ``biz_price_model_training_log`` when ``finish()`` is called.
    """

    def __init__(self, model_id: int) -> None:
        self.model_id = model_id
        self._lines: List[str] = []
        self._section_stack: List[str] = []
        self._start_time = datetime.now()

    def _ts(self) -> str:
        """Return current time as ``[HH:MM:SS]``."""
        return datetime.now().strftime("%H:%M:%S")

    def start(self, title: str) -> None:
        """Log training start banner."""
        ts = self._ts()
        self._lines.append(f"{ts} ========================================")
        self._lines.append(f"{ts} >>> {title} <<<")
        self._lines.append(f"{ts} 数据版本: 已清洗数据")
        self._lines.append(f"{ts} ========================================")

    def section(self, name: str) -> None:
        """Begin a new section (e.g., "数据集划分", "Lasso")."""
        ts = self._ts()
        self._lines.append("─────────────────────────────────")
        self._lines.append(f"{ts} [开始] {name}")
        self._section_stack.append(name)

    def info(self, message: str) -> None:
        """Log an info message."""
        ts = self._ts()
        self._lines.append(f"{ts} {message}")

    def finish_section(self, name: str, accuracy: Optional[float] = None) -> None:
        """End a section with optional accuracy."""
        ts = self._ts()
        acc_str = f" (精度: {accuracy:.1f}%)" if accuracy is not None else ""
        self._lines.append(f"{ts} [完成] {name}{acc_str}")
        self._lines.append("─────────────────────────────────")

        # Pop from stack if it matches
        if self._section_stack and self._section_stack[-1] == name:
            self._section_stack.pop()

    def finish(self, db_params: Optional[dict] = None) -> None:
        """Write the accumulated log to database.

        Parameters
        ----------
        db_params : dict, optional
            Database connection params. If None, uses get_config().
        """
        if db_params is None:
            from src.common.config import get_config
            config = get_config()
            db_params = config.get_db_connection_params()

        log_text = "\n".join(self._lines)

        with get_connection(db_params) as conn:
            write_model_log(conn, self.model_id, log_text)


def write_model_log(
    conn,
    model_id: int,
    log_text: str,
    mark: Optional[str] = None,
) -> None:
    """Append one row to the model-scoped log sink.

    ``biz_price_model_training_log`` (``model_id`` / ``log_text`` /
    ``mark`` / ``update_at``) is the only free-form, model-keyed log table
    in the schema.  The training side writes it via
    :class:`TrainingLogger`; the prediction side uses it to record
    runtime events that would otherwise be invisible in the data — e.g.
    the emergency isotonic path degrading to its LGBM fallback, tagged
    with *mark* so the event is queryable after the fact.

    Parameters
    ----------
    conn : psycopg2 connection
        Live connection to write with (caller owns commit/lifetime).
    model_id : int
        Model ID from ``biz_price_model``.
    log_text : str
        Human-readable log body.
    mark : str, optional
        Event tag (e.g. ``-1_predict_fallback``); ``None`` for plain
        training logs.
    """
    df = pd.DataFrame([{
        "model_id": model_id,
        "log_text": log_text,
        "mark": mark,
        "update_at": pd.Timestamp.now(),
    }])
    insert_dataframe(conn, df, TABLE_TRAINING_LOG)
