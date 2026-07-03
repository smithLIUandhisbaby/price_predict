# -*- coding: utf-8 -*-
"""
数据清洗入口脚本

用法:
  python scripts/clean_data.py --model-id <id>
  python scripts/clean_data.py --model-id <id> --dry-run
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.kit import init_script
from src.pipeline.data.cleaner import run_clean


def main():
    args = init_script("数据清洗脚本", "clean_data")
    result = run_clean(args.model_id, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
