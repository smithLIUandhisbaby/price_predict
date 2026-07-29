# -*- coding: utf-8 -*-
"""
模型文件清理模块

提供安全、彻底、跨平台的模型文件删除功能。
"""

import glob
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

from src.common.config import get_config

logger = logging.getLogger(__name__)


class SecurityError(Exception):
    """安全错误：路径穿越攻击检测"""
    pass


def _validate_path_safety(root: Path, target: Path) -> bool:
    """验证目标路径是否在根目录内，防止路径穿越攻击。

    Args:
        root: 根目录
        target: 目标路径

    Returns:
        True if safe, False otherwise
    """
    try:
        root_resolved = root.resolve()
        target_resolved = target.resolve()

        # 检查目标路径是否在根目录内
        if root_resolved == target_resolved:
            return True

        # 检查目标路径的父目录是否包含根目录
        try:
            target_resolved.relative_to(root_resolved)
            return True
        except ValueError:
            return False
    except Exception:
        return False


def _safe_delete_file(file_path: Path, retries: int = 3, delay: float = 1.0) -> Tuple[bool, str]:
    """安全删除单个文件，支持重试机制。

    Args:
        file_path: 要删除的文件路径
        retries: 重试次数
        delay: 重试间隔（秒）

    Returns:
        (success, error_message)
    """
    for attempt in range(retries):
        try:
            file_path.unlink()
            return True, ""
        except PermissionError as e:
            if attempt < retries - 1:
                logger.warning(
                    "文件被占用，%0.1f秒后重试 (%d/%d): %s",
                    delay, attempt + 1, retries, file_path
                )
                time.sleep(delay)
            else:
                return False, f"文件被占用，无法删除: {e}"
        except OSError as e:
            # Windows specific error codes
            if hasattr(e, 'winerror') and e.winerror == 32:  # ERROR_SHARING_VIOLATION
                if attempt < retries - 1:
                    logger.warning(
                        "文件被占用，%0.1f秒后重试 (%d/%d): %s",
                        delay, attempt + 1, retries, file_path
                    )
                    time.sleep(delay)
                else:
                    return False, f"文件被占用，无法删除: {e}"
            else:
                return False, f"删除文件失败: {e}"
        except Exception as e:
            return False, f"删除文件失败: {e}"

    return False, "未知错误"


def _safe_delete_directory(dir_path: Path) -> Tuple[bool, str]:
    """安全删除目录及其所有内容。

    Args:
        dir_path: 要删除的目录路径

    Returns:
        (success, error_message)
    """
    try:
        shutil.rmtree(dir_path)
        return True, ""
    except PermissionError as e:
        return False, f"目录权限不足，无法删除: {e}"
    except OSError as e:
        return False, f"删除目录失败: {e}"
    except Exception as e:
        return False, f"删除目录失败: {e}"


def _find_model_files(model_root: Path, model_id: int) -> List[Path]:
    """查找模型相关的文件。

    Args:
        model_root: 模型存储根目录
        model_id: 模型ID

    Returns:
        找到的文件路径列表
    """
    files = []
    pattern = f"{model_id}_*.pkl"
    files.extend(model_root.glob(pattern))
    return files


def _find_log_files(log_root: Path, model_id: int) -> List[Path]:
    """查找日志相关的文件。

    Args:
        log_root: 日志存储根目录
        model_id: 模型ID

    Returns:
        找到的文件路径列表
    """
    files = []
    # 查找包含模型ID的日志文件
    for log_dir in log_root.rglob("*"):
        if log_dir.is_file() and str(model_id) in log_dir.name:
            files.append(log_dir)
    return files


def _find_cache_files(cache_root: Path, model_id: int) -> List[Path]:
    """查找缓存相关的文件。

    Args:
        cache_root: 缓存存储根目录
        model_id: 模型ID

    Returns:
        找到的文件路径列表
    """
    files = []
    pattern = f"{model_id}_*"
    files.extend(cache_root.glob(pattern))
    return files


def delete_model_artifacts(model_id: int, dry_run: bool = False) -> Dict[str, str]:
    """删除模型相关的所有文件。

    Args:
        model_id: 模型ID
        dry_run: 如果为True，只检查不删除

    Returns:
        包含操作结果的字典
    """
    result: Dict[str, str] = {"status": "success", "errorMsg": ""}

    try:
        config = get_config()

        # 获取存储根目录
        model_root = config.get_storage_root("model")
        log_root = config.get_storage_root("log")
        cache_root = config.get_storage_root("cache")

        logger.info(
            "开始清理模型文件 model_id=%d, dry_run=%s",
            model_id, dry_run
        )
        logger.info(
            "存储路径: model=%s, log=%s, cache=%s",
            model_root, log_root, cache_root
        )

        deleted_files: List[str] = []
        errors: List[str] = []

        # 1. 删除模型文件
        logger.info("查找模型文件...")
        model_files = _find_model_files(model_root, model_id)
        for file_path in model_files:
            # 安全校验
            if not _validate_path_safety(model_root, file_path):
                error_msg = f"安全错误：路径不在允许的根目录内: {file_path}"
                logger.error(error_msg)
                errors.append(error_msg)
                continue

            if dry_run:
                logger.info("[DRY-RUN] 将删除模型文件: %s", file_path)
                deleted_files.append(str(file_path))
            else:
                logger.info("删除模型文件: %s", file_path)
                success, error_msg = _safe_delete_file(file_path)
                if success:
                    deleted_files.append(str(file_path))
                else:
                    logger.error("删除模型文件失败: %s, 错误: %s", file_path, error_msg)
                    errors.append(error_msg)

        # 2. 删除日志文件
        logger.info("查找日志文件...")
        log_files = _find_log_files(log_root, model_id)
        for file_path in log_files:
            # 安全校验
            if not _validate_path_safety(log_root, file_path):
                error_msg = f"安全错误：路径不在允许的根目录内: {file_path}"
                logger.error(error_msg)
                errors.append(error_msg)
                continue

            if dry_run:
                logger.info("[DRY-RUN] 将删除日志文件: %s", file_path)
                deleted_files.append(str(file_path))
            else:
                logger.info("删除日志文件: %s", file_path)
                success, error_msg = _safe_delete_file(file_path)
                if success:
                    deleted_files.append(str(file_path))
                else:
                    logger.error("删除日志文件失败: %s, 错误: %s", file_path, error_msg)
                    errors.append(error_msg)

        # 3. 删除缓存文件
        logger.info("查找缓存文件...")
        cache_files = _find_cache_files(cache_root, model_id)
        for file_path in cache_files:
            # 安全校验
            if not _validate_path_safety(cache_root, file_path):
                error_msg = f"安全错误：路径不在允许的根目录内: {file_path}"
                logger.error(error_msg)
                errors.append(error_msg)
                continue

            if dry_run:
                logger.info("[DRY-RUN] 将删除缓存文件: %s", file_path)
                deleted_files.append(str(file_path))
            else:
                logger.info("删除缓存文件: %s", file_path)
                success, error_msg = _safe_delete_file(file_path)
                if success:
                    deleted_files.append(str(file_path))
                else:
                    logger.error("删除缓存文件失败: %s, 错误: %s", file_path, error_msg)
                    errors.append(error_msg)

        # 汇总结果
        if errors:
            result["status"] = "failed"
            result["errorMsg"] = "; ".join(errors)
            logger.error("清理完成，但有错误发生: %s", result["errorMsg"])
        else:
            if deleted_files:
                logger.info("清理完成，删除了 %d 个文件", len(deleted_files))
            else:
                logger.info("清理完成，没有找到需要删除的文件")

        # 记录审计日志
        logger.info(
            "清理操作完成 model_id=%d, deleted=%d, errors=%d, dry_run=%s",
            model_id, len(deleted_files), len(errors), dry_run
        )

    except Exception as e:
        logger.exception("清理模型文件失败 model_id=%s", model_id)
        result["status"] = "failed"
        result["errorMsg"] = str(e)

    return result