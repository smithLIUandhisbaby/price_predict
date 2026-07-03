# -*- coding: utf-8 -*-
"""
Pearson 相关系数分析入口脚本

用法:
  python scripts/analysis_coef.py --model-id <id>
  python scripts/analysis_coef.py --model-id <id> --dry-run
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.kit import init_script
from src.modeling.evaluation.correlation import run_analysis


def main():
    args = init_script("Pearson 相关系数分析脚本", "analysis_coef")
    result = run_analysis(args.model_id, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
