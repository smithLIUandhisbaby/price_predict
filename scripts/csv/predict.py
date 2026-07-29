# -*- coding: utf-8 -*-
"""
本地数据库模式 — 日前预测

用法:
  python scripts/csv/predict.py --model-id <id> --predict-date YYYY-MM-DD
  python scripts/csv/predict.py --model-id <id> --algorithm <type> --predict-date YYYY-MM-DD --dry-run
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import scripts.csv._bootstrap  # noqa: F401

from scripts.predict import main

if __name__ == "__main__":
    main()
