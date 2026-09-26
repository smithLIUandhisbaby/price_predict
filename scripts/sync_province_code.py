# -*- coding: utf-8 -*-
"""省目录同步脚本：主库公共代码单向推送到省目录。

主库（本目录）是公共代码的唯一修改点；云南 / NEIMENGGUXI / ZHEJIANG 下的
price_predict 目录通过本脚本接收公共代码，同时保留各自省属文件
（config.ini / tools/ssh_config.ini / model/ / log/ / docs/数据库信息.md
等，同步永不触碰）。

同步白名单（主库 → 省目录）：
  src/ scripts/ tests/ docs/ experiment/ tools/ config/provinces/
  pytest.ini .gitattributes .gitignore config.ini.example
  CLAUDE.md AGENTS.md DEPLOY.md
  （docs/数据库信息.md 为各省生成物，不同步；tools/ssh_config.ini 为
   各省自有的部署凭据，不同步）

防误覆盖（分歧保护）：主库维护 .sync/<省>.json（relpath → sha256）。
若省目录中某个公共文件当前哈希 ≠ 上次同步记录，说明该文件在省目录被直接
修改过 —— 默认中止并列出分歧文件，需显式 --force 才会覆盖。

用法：
  python scripts/sync_province_code.py --target yunnan --dry-run
  python scripts/sync_province_code.py --target all
  python scripts/sync_province_code.py --target zhejiang --force

stdout 契约：单行 JSON {"status": "success|failed", "errorMsg": "..."}，
失败退出码非 0；明细同时附带在 JSON 的扩展字段中。

【浙江版附加守卫】本脚本仅允许在真正主库根运行。若被误放在省目录（如本版
ZHEJIANG 目录）里执行，将从“上一级”解析出错误的 master_root（即该省目录自身）
并把省代码当主库推送 —— 因此浙江版在 main() 入口强制校验 master_root 下是否
同时存在全部姊妹省目录，缺失即报错拒绝，防止省目录代码反向推送主库/其它省。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.logging import setup_logging, get_logger

# 省名 → 省目录（相对主库根）
TARGET_DIRS = {
    "yunnan": os.path.join("..", "云南", "price_predict"),
    "neimengguxi": os.path.join("..", "NEIMENGGUXI", "price_predict"),
    "zhejiang": os.path.join("..", "ZHEJIANG", "price_predict"),
}

# 递归同步的目录（相对主库根）
SYNC_DIRS = (
    "src",
    "scripts",
    "tests",
    "docs",
    "experiment",
    "tools",
    os.path.join("config", "provinces"),
)

# 单文件同步（相对主库根）
SYNC_FILES = (
    "pytest.ini",
    ".gitattributes",
    ".gitignore",
    "config.ini.example",
    "CLAUDE.md",
    "AGENTS.md",
    "DEPLOY.md",
)

# docs/ 下省目录生成物，不同步
EXCLUDED_DOC_FILES = {"数据库信息.md"}

# 各省自有的部署凭据（主库存在也不推送，防止覆盖省目录配置）
EXCLUDED_SYNC_FILES = {"tools/ssh_config.ini"}

# 同步后清除省目录下这些代码目录中的 __pycache__（防跨省 .pyc 路径污染）
PYCACHE_PURGE_DIRS = ("src", "scripts", "tests", "experiment", "tools")

MANIFEST_DIR = os.path.join(".sync")

logger = get_logger("sync_province_code")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel_norm(path: str) -> str:
    return path.replace(os.sep, "/")


def collect_master_files(master_root: str) -> List[str]:
    """按白名单收集主库待同步文件的相对路径（正斜杠）。"""
    files: List[str] = []
    for d in SYNC_DIRS:
        base = os.path.join(master_root, d)
        if not os.path.isdir(base):
            continue
        for cur, dirnames, filenames in os.walk(base):
            dirnames[:] = [n for n in dirnames if n != "__pycache__"]
            for name in sorted(filenames):
                rel = _rel_norm(os.path.relpath(os.path.join(cur, name), master_root))
                if name in EXCLUDED_DOC_FILES or rel in EXCLUDED_SYNC_FILES:
                    continue
                files.append(rel)
    for f in SYNC_FILES:
        if os.path.isfile(os.path.join(master_root, f)):
            files.append(_rel_norm(f))
    return sorted(files)


def load_manifest(master_root: str, target: str) -> Dict[str, str]:
    path = os.path.join(master_root, MANIFEST_DIR, f"{target}.json")
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_manifest(master_root: str, target: str, manifest: Dict[str, str]) -> None:
    path = os.path.join(master_root, MANIFEST_DIR, f"{target}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2, sort_keys=True)


def build_plan(
    master_root: str,
    target_root: str,
    manifest: Dict[str, str],
) -> Tuple[List[str], List[str], List[str]]:
    """计算 (待复制, 待删除, 分歧) 三个相对路径列表。

    分歧 = 省目录中的公共文件在上次同步之后被直接修改过（当前哈希与清单
    记录不符）。存在分歧时调用方必须中止或要求 --force。
    """
    master_files = collect_master_files(master_root)
    master_set = set(master_files)

    copies: List[str] = []
    deletes: List[str] = []
    divergences: List[str] = []

    for rel in master_files:
        src = os.path.join(master_root, rel)
        dst = os.path.join(target_root, rel)
        if not os.path.isfile(dst):
            copies.append(rel)
            continue
        dst_hash = _sha256(dst)
        if dst_hash == _sha256(src):
            continue
        # 与主库不一致：常规更新，或省目录本地改动（分歧）
        copies.append(rel)
        if rel in manifest and dst_hash != manifest[rel]:
            divergences.append(rel)

    for rel in sorted(manifest.keys()):
        if rel in master_set:
            continue
        dst = os.path.join(target_root, rel)
        if os.path.isfile(dst):
            if _sha256(dst) != manifest[rel]:
                # 主库已删但省目录改过 → 分歧；--force 时随 deletes 一并删除
                divergences.append(rel)
                deletes.append(rel)
            else:
                deletes.append(rel)

    return copies, deletes, divergences


def purge_pycache(target_root: str) -> int:
    """删除省目录代码树下的全部 __pycache__，返回删除的目录数。"""
    removed = 0
    for d in PYCACHE_PURGE_DIRS:
        base = os.path.join(target_root, d)
        if not os.path.isdir(base):
            continue
        for cur, dirnames, _filenames in os.walk(base, topdown=True):
            for name in list(dirnames):
                if name == "__pycache__":
                    shutil.rmtree(os.path.join(cur, name), ignore_errors=True)
                    dirnames.remove(name)
                    removed += 1
    return removed


def _assert_master_root(master_root: str) -> Optional[str]:
    """校验 master_root 是否为真正主库根；非主库根时返回错误信息（否则 None）。

    省目录（如 ZHEJIANG）内也各有一份本脚本；若直接在省目录里运行，master_root
    会解析成该省目录自身，从而把该省代码当作主库向外推送。真正的主库根应能
    相对自身同时解析出全部姊妹省目录（dev 下 ..\\云南\\price_predict 等）。该守卫
    强制本脚本只在主库根可运行，杜绝“省目录代码推送到主库/其它目录”。
    """
    missing = [
        rel for rel in TARGET_DIRS.values()
        if not os.path.isdir(os.path.normpath(os.path.join(master_root, rel)))
    ]
    if missing:
        return (
            f"master_root 解析为 {master_root}，其下缺少主库应有的姊妹省目录"
            f"（{'、'.join(missing)}）。本脚本仅允许在真正主库根 "
            f"(d:\\CODE\\python\\datang\\price_predict) 运行，拒绝在此目录把代码"
            f"当作主库推送。请在主库目录重新执行。"
        )
    return None


def sync_one(
    target: str,
    master_root: str,
    dry_run: bool,
    force: bool,
) -> Dict[str, object]:
    """同步单个省目录，返回结果字典（status/errorMsg 由 main 汇总）。"""
    target_root = os.path.normpath(os.path.join(master_root, TARGET_DIRS[target]))
    if not os.path.isdir(target_root):
        return {"target": target, "error": f"省目录不存在: {target_root}"}

    manifest = load_manifest(master_root, target)
    copies, deletes, divergences = build_plan(master_root, target_root, manifest)

    result: Dict[str, object] = {
        "target": target,
        "copies": copies,
        "deletes": deletes,
    }

    if divergences and not force:
        result["error"] = (
            f"省目录 {target} 的公共代码存在本地改动（{len(divergences)} 个文件，"
            f"如 {divergences[0]}），需 --force 覆盖或先回移到主库: "
            + "; ".join(divergences[:10])
        )
        return result

    if divergences:
        logger.warning("target=%s --force 覆盖 %d 个分歧文件: %s",
                       target, len(divergences), ", ".join(divergences))

    if not dry_run:
        for rel in copies:
            dst = os.path.join(target_root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(master_root, rel), dst)
        for rel in deletes:
            os.remove(os.path.join(target_root, rel))
        purged = purge_pycache(target_root)
        save_manifest(master_root, target, {rel: _sha256(os.path.join(master_root, rel))
                                            for rel in collect_master_files(master_root)})
        result["purgedPycache"] = purged

    logger.info(
        "target=%s dry_run=%s copies=%d deletes=%d divergences=%d",
        target, dry_run, len(copies), len(deletes), len(divergences),
    )
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="主库公共代码同步到省目录")
    parser.add_argument(
        "--target",
        required=True,
        choices=sorted(list(TARGET_DIRS.keys()) + ["all"]),
        help="目标省份（或 all）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印同步计划，不写任何文件",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="覆盖分歧保护（省目录公共代码被直接修改过时仍强制同步）",
    )
    args = parser.parse_args(argv)

    setup_logging("sync")
    master_root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

    guard_err = _assert_master_root(master_root)
    if guard_err:
        print(json.dumps({"status": "failed", "errorMsg": guard_err}, ensure_ascii=False))
        return 1

    targets = sorted(TARGET_DIRS.keys()) if args.target == "all" else [args.target]
    results = []
    errors = []
    for name in targets:
        one = sync_one(name, master_root, args.dry_run, args.force)
        results.append(one)
        if "error" in one:
            errors.append(f"{name}: {one['error']}")
            break  # 逐省串行，首个失败即停，避免部分同步

    payload = {
        "status": "failed" if errors else "success",
        "errorMsg": " | ".join(errors),
        "dryRun": args.dry_run,
        "targets": results,
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
