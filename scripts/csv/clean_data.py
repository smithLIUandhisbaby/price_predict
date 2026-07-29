# -*- coding: utf-8 -*-
"""
本地数据库模式 — 数据清洗

用法:
  python scripts/csv/clean_data.py --model-id <id>
  python scripts/csv/clean_data.py --model-id <id> --dry-run
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import scripts.csv._bootstrap  # noqa: F401

from scripts.clean_data import main

if __name__ == "__main__":
    main()
