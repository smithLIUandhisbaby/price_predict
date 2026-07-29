# -*- coding: utf-8 -*-
"""
从测试服务器导出数据库表为 CSV 文件

用法:
  python scripts/csv/export_csv.py --output-dir ./data/
  python scripts/csv/export_csv.py --output-dir ./data/ --tables model src_index
  python scripts/csv/export_csv.py --output-dir ./data/ --dry-run

需要在测试服务器网络环境下运行。
"""

import json
import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pandas as pd
import psycopg2

# 所有需要导出的表：(数据库表名, CSV文件名)
ALL_TABLES = [
    ("biz_price_model", "model.csv"),
    ("biz_price_model_src_index", "src_index.csv"),
    ("biz_price_model_original_data", "original_data.csv"),
    ("biz_price_model_training_arithmetic_base", "arithmetic_base.csv"),
    ("biz_price_model_analysis_coef", "analysis_coef.csv"),
    ("biz_price_model_training", "training.csv"),
    ("biz_price_model_training_detail", "training_detail.csv"),
    ("biz_price_model_training_loss_curve", "loss_curve.csv"),
    ("biz_price_model_training_log", "training_log.csv"),
    ("biz_price_model_predict_detail", "predict_detail.csv"),
    ("biz_price_model_predict_daily_detail", "daily_detail.csv"),
    ("biz_price_model_predict_long_detail", "long_detail.csv"),
    ("biz_price_model_predict_daily_long_detail", "daily_long_detail.csv"),
]

SCHEMA = "psts_zj_new"


def get_db_config():
    """从 config/database_config.ini 读取数据库连接参数。"""
    from src.common.config import get_config
    config = get_config()
    return config.get_db_connection_params()


def export_tables(output_dir, table_filter=None, dry_run=False):
    """导出表为 CSV 文件。
    Args:
        output_dir: CSV 输出目录
        table_filter: 可选，可导出指定表名（如 ['model', 'src_index']）
        dry_run: True 时只打印 SQL 不实际执行
    """
    os.makedirs(output_dir, exist_ok=True)

    # 过滤表
    tables = ALL_TABLES
    if table_filter:
        tables = [
            (t, f) for t, f in ALL_TABLES
            if any(key in t for key in table_filter)
        ]

    if not tables:
        print(json.dumps({"status": "failed", "errorMsg": "没有匹配的表"}))
        return

    if dry_run:
        for table, filename in tables:
            sql = f"SELECT * FROM {SCHEMA}.{table}"
            print(f"[DRY-RUN] Would export: {sql} -> {output_dir}/{filename}")
        print(json.dumps({"status": "success", "errorMsg": ""}))
        return

    db_config = get_db_config()
    conn = None
    try:
        conn = psycopg2.connect(
            host=str(db_config["host"]),
            port=int(str(db_config["port"])),
            database=str(db_config["database"]),
            user=str(db_config["user"]),
            password=str(db_config["password"]),
        )
    except Exception as e:
        print(json.dumps({"status": "failed", "errorMsg": f"数据库连接失败: {e}"}))
        sys.exit(1)

    results = []
    try:
        for table, filename in tables:
            sql = f"SELECT * FROM {SCHEMA}.{table}"
            try:
                df = pd.read_sql_query(sql, conn)
                filepath = os.path.join(output_dir, filename)
                # Serialize list/dict cells (JSONB columns) as proper JSON
                for col in df.columns:
                    if df[col].dtype == "object":
                        df[col] = df[col].apply(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, (list, dict)) else x)
                df.to_csv(filepath, index=False, encoding="utf-8-sig")
                row_count = len(df)
                results.append({"table": table, "file": filename, "rows": row_count, "status": "ok"})
                print(f"  OK: {table} -> {filename} ({row_count} rows)")
            except Exception as e:
                results.append({"table": table, "file": filename, "rows": 0, "status": f"error: {e}"})
                print(f"  FAIL: {table} -> {e}")
    finally:
        conn.close()

    failed = [r for r in results if r["status"] != "ok"]
    if failed:
        print(json.dumps({
            "status": "failed",
            "errorMsg": f"{len(failed)} 张表导出失败",
            "details": results,
        }))
        sys.exit(1)
    else:
        print(json.dumps({
            "status": "success",
            "errorMsg": "",
            "exported": len(results),
            "total_rows": sum(r["rows"] for r in results),
        }))


def main():
    parser = argparse.ArgumentParser(description="从测试服务器导出数据库表为 CSV")
    parser.add_argument("--output-dir", default="./data", help="CSV 输出目录")
    parser.add_argument("--tables", nargs="*", help="可导出指定表（支持模糊匹配）")
    parser.add_argument("--dry-run", action="store_true", help="仅打印 SQL，不实际执行")
    args = parser.parse_args()

    export_tables(args.output_dir, table_filter=args.tables, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
