# -*- coding: utf-8 -*-
"""tests for scripts/sync_province_code.py（主库 → 省目录单向同步）。

用 tmp_path 构造假主库/假省目录，通过 importlib 直接加载脚本模块，
不依赖真实省目录与 TARGET_DIRS 映射。
"""
import importlib.util
import json
import os
import pathlib
import sys

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "sync_province_code.py"


def _load_sync_module():
    spec = importlib.util.spec_from_file_location("sync_province_code", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sync_province_code"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def spc(monkeypatch):
    mod = _load_sync_module()
    monkeypatch.setattr(mod, "TARGET_DIRS", {"fake": "fake_target"})
    return mod


def _make_master(root: pathlib.Path) -> None:
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("print('a')\n", encoding="utf-8")
    (root / "scripts").mkdir()
    (root / "scripts" / "b.py").write_text("print('b')\n", encoding="utf-8")
    (root / "docs").mkdir()
    (root / "docs" / "数据库信息.md").write_text("generated", encoding="utf-8")
    (root / "docs" / "readme.md").write_text("doc", encoding="utf-8")
    (root / "config" / "provinces").mkdir(parents=True)
    (root / "config" / "provinces" / "x.ini").write_text("[a]\n", encoding="utf-8")
    (root / "config.ini.example").write_text("[database]\n", encoding="utf-8")
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "tools").mkdir()
    (root / "tools" / "push.py").write_text("print('p')\n", encoding="utf-8")
    # 省属文件（主库也有自己的，但绝不应同步）
    (root / "config.ini").write_text("[database]\n", encoding="utf-8")
    (root / "tools" / "ssh_config.ini").write_text("[ssh]\nhost=master\n", encoding="utf-8")


def _make_target(root: pathlib.Path) -> None:
    root.mkdir(parents=True)
    (root / "config.ini").write_text("[database]\nhost=1\n", encoding="utf-8")
    (root / "tools").mkdir()
    (root / "tools" / "ssh_config.ini").write_text("[ssh]\nhost=prov\n", encoding="utf-8")
    (root / "model").mkdir()
    (root / "model" / "m.pkl").write_bytes(b"\x80\x03model")
    (root / "docs").mkdir()
    (root / "docs" / "数据库信息.md").write_text("province-owned", encoding="utf-8")


class TestWhitelistAndBlacklist:
    def test_whitelist_copied_blacklist_untouched(self, spc, tmp_path):
        master = tmp_path / "master"
        target = tmp_path / "master" / "fake_target"
        _make_master(master)
        _make_target(target)

        result = spc.sync_one("fake", str(master), dry_run=False, force=False)

        assert "error" not in result
        # 白名单：src/scripts/docs(排除生成物)/provinces/pytest.ini
        assert (target / "src" / "a.py").read_text(encoding="utf-8") == "print('a')\n"
        assert (target / "scripts" / "b.py").exists()
        assert (target / "docs" / "readme.md").exists()
        assert (target / "config" / "provinces" / "x.ini").exists()
        assert (target / "pytest.ini").exists()
        assert (target / "config.ini.example").exists()
        assert (target / "tools" / "push.py").exists()
        # 黑名单：省属文件原样保留（主库的 config.ini / tools/ssh_config.ini 不同步）
        assert (target / "config.ini").read_text(encoding="utf-8") == "[database]\nhost=1\n"
        assert (target / "tools" / "ssh_config.ini").read_text(encoding="utf-8") == "[ssh]\nhost=prov\n"
        assert (target / "model" / "m.pkl").exists()
        # 主库 docs/数据库信息.md 不覆盖省目录同名生成物
        assert (target / "docs" / "数据库信息.md").read_text(encoding="utf-8") == "province-owned"
        # 清单落盘
        manifest = json.loads((master / ".sync" / "fake.json").read_text(encoding="utf-8"))
        assert "src/a.py" in manifest

    def test_dry_run_writes_nothing(self, spc, tmp_path):
        master = tmp_path / "master"
        target = tmp_path / "master" / "fake_target"
        _make_master(master)
        _make_target(target)
        before = sorted(str(p.relative_to(target)) for p in target.rglob("*"))

        result = spc.sync_one("fake", str(master), dry_run=True, force=False)

        assert "error" not in result
        after = sorted(str(p.relative_to(target)) for p in target.rglob("*"))
        assert before == after
        assert not (master / ".sync").exists()


class TestDivergenceProtection:
    def test_local_modification_aborts_second_sync(self, spc, tmp_path):
        master = tmp_path / "master"
        target = tmp_path / "master" / "fake_target"
        _make_master(master)
        _make_target(target)
        spc.sync_one("fake", str(master), dry_run=False, force=False)

        # 省目录直接改公共代码
        (target / "src" / "a.py").write_text("print('hacked')\n", encoding="utf-8")

        result = spc.sync_one("fake", str(master), dry_run=False, force=False)
        assert "error" in result
        assert "src/a.py" in result["error"]
        # 中止后不覆盖
        assert (target / "src" / "a.py").read_text(encoding="utf-8") == "print('hacked')\n"

    def test_force_overrides_divergence(self, spc, tmp_path):
        master = tmp_path / "master"
        target = tmp_path / "master" / "fake_target"
        _make_master(master)
        _make_target(target)
        spc.sync_one("fake", str(master), dry_run=False, force=False)
        (target / "src" / "a.py").write_text("print('hacked')\n", encoding="utf-8")

        result = spc.sync_one("fake", str(master), dry_run=False, force=True)

        assert "error" not in result
        assert (target / "src" / "a.py").read_text(encoding="utf-8") == "print('a')\n"

    def test_master_update_is_not_divergence(self, spc, tmp_path):
        master = tmp_path / "master"
        target = tmp_path / "master" / "fake_target"
        _make_master(master)
        _make_target(target)
        spc.sync_one("fake", str(master), dry_run=False, force=False)

        # 主库正常演进 → 正常同步，不视为分歧
        (master / "src" / "a.py").write_text("print('a2')\n", encoding="utf-8")
        result = spc.sync_one("fake", str(master), dry_run=False, force=False)
        assert "error" not in result
        assert (target / "src" / "a.py").read_text(encoding="utf-8") == "print('a2')\n"


class TestDeleteAndPycache:
    def test_master_deleted_file_removed_from_target(self, spc, tmp_path):
        master = tmp_path / "master"
        target = tmp_path / "master" / "fake_target"
        _make_master(master)
        _make_target(target)
        spc.sync_one("fake", str(master), dry_run=False, force=False)

        os.remove(master / "src" / "a.py")
        result = spc.sync_one("fake", str(master), dry_run=False, force=False)

        assert "error" not in result
        assert "src/a.py" in result["deletes"]
        assert not (target / "src" / "a.py").exists()

    def test_pycache_purged(self, spc, tmp_path):
        master = tmp_path / "master"
        target = tmp_path / "master" / "fake_target"
        _make_master(master)
        _make_target(target)
        stale = target / "src" / "__pycache__"
        stale.mkdir(parents=True)
        (stale / "a.cpython-38.pyc").write_bytes(b"\x00")

        result = spc.sync_one("fake", str(master), dry_run=False, force=False)

        assert "error" not in result
        assert result["purgedPycache"] == 1
        assert not stale.exists()


class TestCollect:
    def test_collect_master_files_excludes_pycache_and_doc(self, spc, tmp_path):
        master = tmp_path / "master"
        _make_master(master)
        (master / "src" / "__pycache__").mkdir()
        (master / "src" / "__pycache__" / "x.pyc").write_bytes(b"\x00")

        files = spc.collect_master_files(str(master))

        assert "src/a.py" in files
        assert "scripts/b.py" in files
        assert "docs/readme.md" in files
        assert "config/provinces/x.ini" in files
        assert "pytest.ini" in files
        assert "config.ini.example" in files
        assert "tools/push.py" in files
        assert "docs/数据库信息.md" not in files
        assert "tools/ssh_config.ini" not in files
        assert "config.ini" not in files
        assert not any(f.startswith("src/__pycache__") for f in files)
