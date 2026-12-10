# -*- coding: utf-8 -*-
"""
预测入口脚本

用法:
  python scripts/predict.py --model-id <id> --predict-date YYYY-MM-DD
  python scripts/predict.py --model-id <id> --algorithm <type> --predict-date YYYY-MM-DD --dry-run

算法类型:
  -1 = 长短期融合算法（默认；保序短期 + 每日重训 lag 特征 LGBM 长期腿，
       两支均运行时现场拟合，逆误差加权输出点预测 + 上下置信区间）；
       浙江应急开关 [long_short_fusion] emergency_short_only=true 时，
       -1 改为纯短期模型输出（预测日前三天池化拟合 + 样本外回放残差置信
       区间，修正触发/短期模型失效走 LightGBM 兜底）。短期腿 mapper 由
       short_mapper / short_mapper_by_type 决定（isotonic=保序 clip；
       theil_bag=精确 Theil-Sen + 点级 bootstrap）
   7 = 短期模型（用前三天竞价空间-电价点对现场拟合，mapper 同上，仅点预测）
   1 = GBR / 4 = LightGBM / 6 = RandomForest（离线模型，需先 train.py）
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
            "help": "算法类型 (-1=长短期融合/应急开关切换，默认；7=短期模型；1/4/6=离线模型)",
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
