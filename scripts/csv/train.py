# -*- coding: utf-8 -*-
"""
本地数据库模式 — 模型训练

连接本地 PostgreSQL (localhost:54321/psts_zj) 执行训练，
业务逻辑与生产脚本完全一致。

用法:
  python scripts/csv/train.py --model-id <id> --algorithm <type>
  python scripts/csv/train.py --model-id <id> --algorithm <type> --dry-run
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import scripts.csv._bootstrap  # noqa: F401 — 副作用导入，替换数据库连接

from scripts.train import main

if __name__ == "__main__":
    main()
