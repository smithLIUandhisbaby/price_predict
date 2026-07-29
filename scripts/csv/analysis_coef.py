# -*- coding: utf-8 -*-
"""
本地数据库模式 — Pearson 相关系数分析

用法:
  python scripts/csv/analysis_coef.py --model-id <id>
  python scripts/csv/analysis_coef.py --model-id <id> --dry-run
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import scripts.csv._bootstrap  # noqa: F401

from scripts.analysis_coef import main

if __name__ == "__main__":
    main()
