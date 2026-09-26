"""
数据库信息采集脚本 v2
使用 pg_stat 近似行数，快速遍历所有 schema → 表 → 列信息
输出到 docs/数据库信息.md
"""

import os
import sys
import psycopg2
from psycopg2 import sql
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.config import get_config

def _focus_schemas():
    """聚焦 schema 由激活省份的配置决定（get_db_schema 缺省即报错）。"""
    return [get_config().get_db_schema()]


OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "..", "docs", "数据库信息.md")


def get_connection():
    config = get_config()
    db_params = config.get_db_connection_params()
    return psycopg2.connect(**db_params)


def get_all_schemas(cur):
    cur.execute("""
        SELECT schema_name FROM information_schema.schemata
        WHERE schema_name NOT IN ('information_schema', 'pg_catalog', 'pg_toast')
          AND schema_name NOT LIKE 'pg_%'
        ORDER BY schema_name
    """)
    return [r[0] for r in cur.fetchall()]


def get_tables_in_schema(cur, schema):
    cur.execute(sql.SQL("""
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = {} AND table_type = 'BASE TABLE'
        ORDER BY table_name
    """).format(sql.Literal(schema)))
    return [r[0] for r in cur.fetchall()]


def get_approx_row_counts(cur, schema):
    """通过 pg_stat_user_tables 获取近似行数（瞬间返回）"""
    cur.execute(sql.SQL("""
        SELECT relname, n_live_tup
        FROM pg_stat_user_tables
        WHERE schemaname = {}
    """).format(sql.Literal(schema)))
    return {r[0]: r[1] for r in cur.fetchall()}


def get_table_columns(cur, schema, table):
    cur.execute(sql.SQL("""
        SELECT column_name, data_type, character_maximum_length,
               is_nullable, column_default, ordinal_position
        FROM information_schema.columns
        WHERE table_schema = {} AND table_name = {}
        ORDER BY ordinal_position
    """).format(sql.Literal(schema), sql.Literal(table)))
    return cur.fetchall()


def get_pk_info(cur, schema, table):
    cur.execute(sql.SQL("""
        SELECT c.column_name
        FROM information_schema.table_constraints tc
        JOIN information_schema.constraint_column_usage ccu
          ON tc.constraint_name = ccu.constraint_name
        JOIN information_schema.columns c
          ON c.table_schema = tc.table_schema
         AND c.table_name = tc.table_name
         AND c.column_name = ccu.column_name
        WHERE tc.constraint_type = 'PRIMARY KEY'
          AND tc.table_schema = {} AND tc.table_name = {}
    """).format(sql.Literal(schema), sql.Literal(table)))
    return [r[0] for r in cur.fetchall()]


def get_table_sample(cur, schema, table, limit=2):
    try:
        cur.execute(sql.SQL("SELECT * FROM {}.{} LIMIT {}").format(
            sql.Identifier(schema), sql.Identifier(table),
            sql.Literal(limit)))
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        return cols, rows
    except Exception as e:
        return None, str(e)


def fmt(v):
    if v is None:
        return "NULL"
    s = str(v)
    return s[:250] + "..." if len(s) > 250 else s


def main():
    print("连接数据库...")
    config = get_config()
    db_params = config.get_db_connection_params()
    conn = get_connection()
    cur = conn.cursor()

    print("采集 schema 列表...")
    schemas = get_all_schemas(cur)

    lines = [
        "# 数据库信息",
        f"\n> 采集时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"> 数据库: `{db_params['database']}` @ `{db_params['host']}:{db_params['port']}`",
        f"> 用户: `{db_params['user']}`\n",
    ]

    # Schema 总览
    lines.append("## Schema 列表\n")
    for s in schemas:
        tables = get_tables_in_schema(cur, s)
        marker = " ★ 重点" if s in _focus_schemas() else ""
        lines.append(f"- **{s}** — {len(tables)} 张表{marker}")
    lines.append("")

    for schema in schemas:
        tables = get_tables_in_schema(cur, schema)
        is_focus = schema in _focus_schemas()
        row_counts = get_approx_row_counts(cur, schema)

        lines.append(f"---\n\n## Schema: `{schema}` ({len(tables)} 张表)\n")

        if not is_focus:
            lines.append("| 表名 | 近似行数 |")
            lines.append("|------|----------|")
            for t in tables:
                lines.append(f"| `{t}` | {row_counts.get(t, '?')} |")
            lines.append("")
            continue

        # 重点 schema: 详细信息
        for i, tbl in enumerate(tables):
            print(f"  [{i+1}/{len(tables)}] {schema}.{tbl}")
            lines.append(f"### 📋 `{schema}`.`{tbl}`\n")
            lines.append(f"- **近似行数**: {row_counts.get(tbl, '?')}")

            pks = get_pk_info(cur, schema, tbl)
            lines.append(f"- **主键**: {', '.join(pks) if pks else '无'}")

            cols = get_table_columns(cur, schema, tbl)
            lines.append(f"\n| # | 列名 | 类型 | 可空 | 默认值 |")
            lines.append("|---|------|------|------|--------|")
            for c in cols:
                name, dtype, maxlen, nullable, default, pos = c
                default_s = "-"
                if default:
                    default_s = str(default)[:60]
                lines.append(f"| {pos} | `{name}` | {dtype} | {nullable} | {default_s} |")
            lines.append("")

            sample = get_table_sample(cur, schema, tbl)
            if sample[0]:
                scols, srows = sample
                lines.append(f"**样本数据 (前 {len(srows)} 行):**\n")
                lines.append("| " + " | ".join(f"`{c}`" for c in scols) + " |")
                lines.append("|" + "|".join("---" for _ in scols) + "|")
                for row in srows:
                    lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
                lines.append("")

    cur.close()
    conn.close()

    md = "\n".join(lines)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\n[DONE] Output: {OUTPUT_FILE}")
    print(f"   Size: {len(md):,} chars, {md.count(chr(10))} lines")


if __name__ == "__main__":
    main()
