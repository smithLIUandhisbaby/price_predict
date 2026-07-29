# -*- coding: utf-8 -*-
"""
单元测试：模型文件清理模块
"""

import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.modeling.cleanup import (
    delete_model_artifacts,
    _validate_path_safety,
    _safe_delete_file,
    _safe_delete_directory,
    _find_model_files,
    _find_log_files,
    _find_cache_files,
    SecurityError,
)


class TestValidatePathSafety:
    """测试路径安全验证"""

    def test_safe_path_inside_root(self, tmp_path):
        """测试安全路径：在根目录内"""
        root = tmp_path / "root"
        root.mkdir()
        target = root / "model_123.pkl"
        target.touch()

        assert _validate_path_safety(root, target) is True

    def test_unsafe_path_outside_root(self, tmp_path):
        """测试不安全路径：在根目录外"""
        root = tmp_path / "root"
        root.mkdir()
        target = tmp_path / "outside" / "model_123.pkl"
        target.parent.mkdir()

        assert _validate_path_safety(root, target) is False

    def test_unsafe_path_traversal(self, tmp_path):
        """测试路径穿越攻击"""
        root = tmp_path / "root"
        root.mkdir()
        target = root / ".." / ".." / "etc" / "passwd"

        assert _validate_path_safety(root, target) is False

    def test_same_directory(self, tmp_path):
        """测试相同目录"""
        root = tmp_path / "root"
        root.mkdir()

        assert _validate_path_safety(root, root) is True


class TestSafeDeleteFile:
    """测试安全删除文件"""

    def test_delete_existing_file(self, tmp_path):
        """测试删除存在的文件"""
        file_path = tmp_path / "test.txt"
        file_path.write_text("test content")

        success, error = _safe_delete_file(file_path)

        assert success is True
        assert error == ""
        assert not file_path.exists()

    def test_delete_nonexistent_file(self, tmp_path):
        """测试删除不存在的文件"""
        file_path = tmp_path / "nonexistent.txt"

        success, error = _safe_delete_file(file_path)

        assert success is False
        assert "删除文件失败" in error

    def test_delete_readonly_file(self, tmp_path):
        """测试删除只读文件"""
        file_path = tmp_path / "readonly.txt"
        file_path.write_text("test content")
        file_path.chmod(0o444)  # 只读权限

        # 注意：这个测试在Windows上可能行为不同
        # 在Windows上，只读文件可能需要特殊处理
        try:
            success, error = _safe_delete_file(file_path)
            # 如果删除成功（某些系统允许），清理权限
            if not file_path.exists():
                pass  # 文件已删除，无需清理
        except Exception:
            # 如果删除失败，恢复权限以便清理
            if file_path.exists():
                file_path.chmod(0o666)
                file_path.unlink()
            pytest.skip("无法测试只读文件删除")


class TestSafeDeleteDirectory:
    """测试安全删除目录"""

    def test_delete_existing_directory(self, tmp_path):
        """测试删除存在的目录"""
        dir_path = tmp_path / "test_dir"
        dir_path.mkdir()
        (dir_path / "file1.txt").write_text("content1")
        (dir_path / "subdir").mkdir()
        (dir_path / "subdir" / "file2.txt").write_text("content2")

        success, error = _safe_delete_directory(dir_path)

        assert success is True
        assert error == ""
        assert not dir_path.exists()

    def test_delete_nonexistent_directory(self, tmp_path):
        """测试删除不存在的目录"""
        dir_path = tmp_path / "nonexistent_dir"

        success, error = _safe_delete_directory(dir_path)

        # 删除不存在的目录会报错
        assert success is False
        assert "删除目录失败" in error


class TestFindModelFiles:
    """测试查找模型文件"""

    def test_find_existing_model_files(self, tmp_path):
        """测试查找存在的模型文件"""
        model_id = 123456789
        # 创建测试文件
        (tmp_path / f"{model_id}_1.pkl").touch()
        (tmp_path / f"{model_id}_2.pkl").touch()
        (tmp_path / f"{model_id}_4.pkl").touch()
        (tmp_path / "other_model_1.pkl").touch()

        files = _find_model_files(tmp_path, model_id)

        assert len(files) == 3
        assert all(f.name.startswith(str(model_id)) for f in files)

    def test_find_no_model_files(self, tmp_path):
        """测试没有找到模型文件"""
        model_id = 123456789
        (tmp_path / "other_model_1.pkl").touch()

        files = _find_model_files(tmp_path, model_id)

        assert len(files) == 0


class TestFindLogFiles:
    """测试查找日志文件"""

    def test_find_existing_log_files(self, tmp_path):
        """测试查找存在的日志文件"""
        model_id = 123456789
        # 创建测试文件
        (tmp_path / f"train_{model_id}.log").touch()
        (tmp_path / f"predict_{model_id}.log").touch()
        (tmp_path / "other_train.log").touch()

        files = _find_log_files(tmp_path, model_id)

        assert len(files) == 2
        assert all(str(model_id) in f.name for f in files)

    def test_find_no_log_files(self, tmp_path):
        """测试没有找到日志文件"""
        model_id = 123456789
        (tmp_path / "other_train.log").touch()

        files = _find_log_files(tmp_path, model_id)

        assert len(files) == 0


class TestFindCacheFiles:
    """测试查找缓存文件"""

    def test_find_existing_cache_files(self, tmp_path):
        """测试查找存在的缓存文件"""
        model_id = 123456789
        # 创建测试文件
        (tmp_path / f"{model_id}_cache1.tmp").touch()
        (tmp_path / f"{model_id}_cache2.tmp").touch()
        (tmp_path / "other_cache.tmp").touch()

        files = _find_cache_files(tmp_path, model_id)

        assert len(files) == 2
        assert all(f.name.startswith(str(model_id)) for f in files)

    def test_find_no_cache_files(self, tmp_path):
        """测试没有找到缓存文件"""
        model_id = 123456789
        (tmp_path / "other_cache.tmp").touch()

        files = _find_cache_files(tmp_path, model_id)

        assert len(files) == 0


class TestDeleteModelArtifacts:
    """测试主删除函数"""

    def test_delete_existing_model(self, tmp_path):
        """测试删除存在的模型"""
        model_id = 123456789
        model_root = tmp_path / "model"
        model_root.mkdir()
        log_root = tmp_path / "log"
        log_root.mkdir()
        cache_root = tmp_path / "cache"
        cache_root.mkdir()

        # 创建测试文件
        (model_root / f"{model_id}_1.pkl").write_text("model content")
        (log_root / f"train_{model_id}.log").write_text("log content")
        (cache_root / f"{model_id}_cache.tmp").write_text("cache content")

        with patch("src.modeling.cleanup.get_config") as mock_config:
            mock_config.return_value.get_storage_root.side_effect = lambda x: {
                "model": model_root,
                "log": log_root,
                "cache": cache_root,
            }[x]

            result = delete_model_artifacts(model_id)

        assert result["status"] == "success"
        assert result["errorMsg"] == ""
        assert not (model_root / f"{model_id}_1.pkl").exists()
        assert not (log_root / f"train_{model_id}.log").exists()
        assert not (cache_root / f"{model_id}_cache.tmp").exists()

    def test_delete_nonexistent_model(self, tmp_path):
        """测试删除不存在的模型（幂等性）"""
        model_id = 123456789
        model_root = tmp_path / "model"
        model_root.mkdir()
        log_root = tmp_path / "log"
        log_root.mkdir()
        cache_root = tmp_path / "cache"
        cache_root.mkdir()

        with patch("src.modeling.cleanup.get_config") as mock_config:
            mock_config.return_value.get_storage_root.side_effect = lambda x: {
                "model": model_root,
                "log": log_root,
                "cache": cache_root,
            }[x]

            result = delete_model_artifacts(model_id)

        assert result["status"] == "success"
        assert result["errorMsg"] == ""

    def test_dry_run_mode(self, tmp_path):
        """测试 dry-run 模式"""
        model_id = 123456789
        model_root = tmp_path / "model"
        model_root.mkdir()
        log_root = tmp_path / "log"
        log_root.mkdir()
        cache_root = tmp_path / "cache"
        cache_root.mkdir()

        # 创建测试文件
        (model_root / f"{model_id}_1.pkl").write_text("model content")

        with patch("src.modeling.cleanup.get_config") as mock_config:
            mock_config.return_value.get_storage_root.side_effect = lambda x: {
                "model": model_root,
                "log": log_root,
                "cache": cache_root,
            }[x]

            result = delete_model_artifacts(model_id, dry_run=True)

        assert result["status"] == "success"
        # 文件应该仍然存在
        assert (model_root / f"{model_id}_1.pkl").exists()

    def test_security_validation(self, tmp_path):
        """测试安全验证"""
        model_id = "../../etc"
        model_root = tmp_path / "model"
        model_root.mkdir()
        log_root = tmp_path / "log"
        log_root.mkdir()
        cache_root = tmp_path / "cache"
        cache_root.mkdir()

        with patch("src.modeling.cleanup.get_config") as mock_config:
            mock_config.return_value.get_storage_root.side_effect = lambda x: {
                "model": model_root,
                "log": log_root,
                "cache": cache_root,
            }[x]

            result = delete_model_artifacts(model_id)

        # 应该成功，因为找不到匹配的文件
        assert result["status"] == "success"

    def test_permission_error_handling(self, tmp_path):
        """测试权限错误处理"""
        model_id = 123456789
        model_root = tmp_path / "model"
        model_root.mkdir()
        log_root = tmp_path / "log"
        log_root.mkdir()
        cache_root = tmp_path / "cache"
        cache_root.mkdir()

        # 创建测试文件
        (model_root / f"{model_id}_1.pkl").write_text("model content")

        with patch("src.modeling.cleanup.get_config") as mock_config:
            mock_config.return_value.get_storage_root.side_effect = lambda x: {
                "model": model_root,
                "log": log_root,
                "cache": cache_root,
            }[x]

            with patch("src.modeling.cleanup._safe_delete_file") as mock_delete:
                mock_delete.return_value = (False, "权限不足")

                result = delete_model_artifacts(model_id)

        assert result["status"] == "failed"
        assert "权限不足" in result["errorMsg"]