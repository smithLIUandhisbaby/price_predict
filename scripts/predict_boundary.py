# -*- coding: utf-8 -*-
"""
边界条件预测入口脚本

用法:
  python scripts/predict_boundary.py --model-id <id> --predict-date YYYY-MM-DD
  python scripts/predict_boundary.py --model-id <id> --predict-date YYYY-MM-DD --dry-run

为 D+2~D+7 预测边界条件，写入 biz_price_model_predict_daily_long_detail。
五个中长期边界指标使用数学方法独立预测；其他特征使用最新历史值兼容填充。
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.kit import init_script
from src.modeling.long_term.boundary_predictor import run_boundary_prediction


def main():
    extra_args = [
        ("--predict-date", {
            "type": str,
            "required": True,
            "help": "预测基准日期 YYYY-MM-DD (D日，将预测 D+2~D+7)",
        }),
    ]
    args = init_script("边界条件预测", "predict_boundary", extra_args=extra_args)
    result = run_boundary_prediction(
        args.model_id,
        args.predict_date,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
