# -*- coding: utf-8 -*-
"""
模型训练入口脚本

用法:
  python scripts/train.py --model-id <id> --algorithm <type>
  python scripts/train.py --model-id <id> --algorithm <type> --dry-run

算法类型:
   4 = LightGBM（长期模型；融合算法 -1 的依赖，train 后即可 predict -1）
   1 = GBR / 2 = GBR_v2 / 6 = RandomForest（其他离线模型）
   7 = 保序短期 / -1 = 长短期融合（运行时算法，无离线训练；本脚本仅做
       前置校验并输出提示性成功，预测由 predict.py 现场拟合。其中 -1
       额外拟合长期腿同款 LGBM 生成 loss 曲线供平台训练视图展示）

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
            "help": "算法类型 (4=LightGBM；1/2/6=其他离线模型；7/-1=运行时算法仅校验)",
        }),
    ]
    args = init_script("模型训练脚本", "train", extra_args=extra_args)
    result = run_train(args.model_id, args.algorithm, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
