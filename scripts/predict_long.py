# -*- coding: utf-8 -*-
"""
中长期电价预测入口脚本

用法:
  python scripts/predict_long.py --model-id <id> --predict-date YYYY-MM-DD
  python scripts/predict_long.py --model-id <id> --algorithm <type> --predict-date YYYY-MM-DD --dry-run

读取 predict_boundary.py 生成的边界条件，预测 D+2~D+7 的电价。
默认使用 Stacking 融合算法，结果写入 biz_price_model_predict_long_detail；
Stacking 输出点预测 + 上下置信区间。

前置条件：需先执行 predict_boundary.py 生成边界条件数据。
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.kit import init_script
from src.modeling.long_term.long_predictor import run_long_predict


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
            "help": "预测基准日期 YYYY-MM-DD (D日，将预测 D+2~D+7)",
        }),
    ]
    args = init_script("中长期电价预测", "predict_long", extra_args=extra_args)
    result = run_long_predict(
        args.model_id,
        args.algorithm,
        args.predict_date,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
