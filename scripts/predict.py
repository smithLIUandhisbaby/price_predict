# -*- coding: utf-8 -*-
"""
预测入口脚本

用法:
  python scripts/predict.py --model-id <id> --predict-date YYYY-MM-DD
  python scripts/predict.py --model-id <id> --algorithm <type> --predict-date YYYY-MM-DD --dry-run

算法类型:
  -1 = Stacking 融合算法（默认，输出点预测 + 上下置信区间）
   1 = Lasso (L1 正则化线性回归)
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.kit import init_script
from src.serving.predictor import run_predict


def main():
    extra_args = [
        ("--algorithm", {
            "type": int,
            "default": -1,
            "help": "算法类型 (-1=Stacking融合算法，默认；1=Lasso)",
        }),
        ("--predict-date", {
            "type": str,
            "required": True,
            "help": "预测日期 YYYY-MM-DD",
        }),
        ("--correction-type", {
            "type": int,
            "default": 1,
            "choices": [1, 2, 3],
            "help": "输入特征来源: 1=原始, 2=自动修正, 3=手动修正 (默认 1)",
        }),
    ]
    args = init_script("预测脚本", "predict", extra_args=extra_args)
    result = run_predict(
        args.model_id,
        args.algorithm,
        args.predict_date,
        correction_type=args.correction_type,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
