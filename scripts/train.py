# -*- coding: utf-8 -*-
"""
模型训练入口脚本

用法:
  python scripts/train.py --model-id <id> --algorithm <type>
  python scripts/train.py --model-id <id> --algorithm <type> --dry-run

算法类型:
  -1 = 融合算法(stacking)
  1 = Lasso (L1 正则化线性回归)

"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.kit import init_script
from src.modeling.trainer import run_train


def main():
    extra_args = [
        ("--algorithm", {
            "type": int,
            "required": True,
            "help": "算法类型 (1=Lasso)",
        }),
    ]
    args = init_script("模型训练脚本", "train", extra_args=extra_args)
    result = run_train(args.model_id, args.algorithm, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
