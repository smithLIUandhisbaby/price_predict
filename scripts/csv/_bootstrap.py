# -*- coding: utf-8 -*-
"""
本地数据库引导模块

在导入任何生产代码之前，将 Config 单例的数据库连接参数
替换为本地 PostgreSQL（localhost:54321/psts_zj）。

使用方式 — 在每个本地入口脚本的第一行业务导入之前：

    import _bootstrap          # noqa: F401  — 副作用导入，完成配置替换

原理：
  1. 强制 DB_BACKEND=postgres，走真实 psycopg2 通道（而非 CSV 模拟）。
  2. 实例化 Config 单例（此时它读取的是远程服务器的 config.ini）。
  3. Monkey-patch get_db_connection_params()，保留原始逻辑解析的
     database 等字段，但将 host / port / user / password 覆盖为本地值。

约束：
  - 不修改 src/ 下任何一行代码
  - 不修改 scripts/ 下的生产入口脚本
  - 仅通过 Python 运行时替换 Config 方法实现拦截
"""

import os
import sys

# ── 1. 强制使用 PostgreSQL 后端 ──────────────────────────
# 防止环境中残留 DB_BACKEND=csv 导致走错通道
os.environ["DB_BACKEND"] = "postgres"

# ── 2. 确保项目根目录在 sys.path 中 ──────────────────────
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# ── 3. 本地数据库连接参数 ────────────────────────────────
_LOCAL_OVERRIDES = {
    "host": "localhost",
    "port": 54321,
    "database": "psts_zj",
    "user": "postgres",
    "password": "dtxy@1234.",
}

# ── 4. Monkey-patch Config ──────────────────────────────
from src.common.config import Config as _Config

_original_get_db_connection_params = _Config.get_db_connection_params


def _patched_get_db_connection_params(self, suffix="base"):
    """返回本地数据库连接参数，覆盖远程服务器地址。"""
    params = _original_get_db_connection_params(self, suffix)
    params.update(_LOCAL_OVERRIDES)
    return params


_Config.get_db_connection_params = _patched_get_db_connection_params
