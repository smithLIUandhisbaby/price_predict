# -*- coding: utf-8 -*-
"""
删除模型相关文件

用法:
  python scripts/cleanup_model.py --model-id <id>
  python scripts/cleanup_model.py --model-id <id> --dry-run
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.kit import init_script
from src.modeling.cleanup import delete_model_artifacts


def main():
    args = init_script("删除模型相关文件", "cleanup_model")
    result = delete_model_artifacts(args.model_id, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()