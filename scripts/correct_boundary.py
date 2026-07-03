# -*- coding: utf-8 -*-
"""
边界条件自动修正入口脚本 (stat_mean3)

用法:
  python scripts/correct_boundary.py --model-id <id> --predict-date YYYY-MM-DD
  python scripts/correct_boundary.py --model-id <id> --predict-date YYYY-MM-DD --dry-run

仅适用于 biz_price_model.type='day' 的实时电价模型；
dayPrev 模型会被识别并直接返回 success（不修正）。
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.kit import init_script
from src.modeling.correction.runner import run_boundary_correction


def main():
    extra_args = [
        ("--predict-date", {
            "type": str,
            "required": True,
            "help": "预测日期 YYYY-MM-DD",
        }),
    ]
    args = init_script("边界条件自动修正", "correct_boundary", extra_args=extra_args)
    result = run_boundary_correction(
        args.model_id,
        args.predict_date,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
