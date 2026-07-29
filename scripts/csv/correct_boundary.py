# -*- coding: utf-8 -*-
"""
本地数据库模式 — 边界条件自动修正

用法:
  python scripts/csv/correct_boundary.py --model-id <id> --predict-date YYYY-MM-DD
  python scripts/csv/correct_boundary.py --model-id <id> --predict-date YYYY-MM-DD --dry-run
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import scripts.csv._bootstrap  # noqa: F401

from scripts.correct_boundary import main

if __name__ == "__main__":
    main()
