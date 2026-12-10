# -*- coding: utf-8 -*-
"""Tests for the unified configuration loader.

Covers the single-file ``config.ini`` contract: ``[database]`` connection
params, Fernet-encoded credentials, hard failures on missing config, and
shared province-ini path resolution (including the weather subsystem).
"""
import pytest

import src.common.config as config_module
from src.common.config import Config, active_province_ini_path, get_config
from src.common.crypto import self_encode
from src.common.errors import ConfigError

VALID_CONFIG_INI = """\
[database]
host = 10.0.0.8
port = 54321
database = psts_test
schema = schema_test
user = test_user
password = test_pass

[province]
active = tst
"""

PROVINCE_INI = """\
[storage]
model_root = model

[weather_source]
schema = mete_schema

[correction_index_map]
TST_PU_pugfzclyc_a = TST_PU_pugfzclyc_b
"""


@pytest.fixture(autouse=True)
def _reset_singleton():
    Config._instance = None
    yield
    Config._instance = None


@pytest.fixture
def install_project(tmp_path, monkeypatch):
    """Build a minimal project tree under tmp_path and point the loader at it."""

    def _install(config_ini=VALID_CONFIG_INI, province_ini=PROVINCE_INI):
        provinces_dir = tmp_path / "config" / "provinces"
        provinces_dir.mkdir(parents=True, exist_ok=True)
        (tmp_path / "config.ini").write_text(config_ini, encoding="utf-8")
        (provinces_dir / "tst.ini").write_text(province_ini, encoding="utf-8")
        monkeypatch.setattr(config_module, "PROJECT_ROOT", str(tmp_path))
        monkeypatch.setattr(
            config_module, "CONFIG_INI_PATH", str(tmp_path / "config.ini")
        )
        Config._instance = None
        return tmp_path

    return _install


class TestDatabaseSection:
    def test_parses_connection_params(self, install_project):
        install_project()
        assert get_config().get_db_connection_params() == {
            "host": "10.0.0.8",
            "port": 54321,
            "database": "psts_test",
            "user": "test_user",
            "password": "test_pass",
        }

    def test_host_port_schema_accessors(self, install_project):
        install_project()
        cfg = get_config()
        assert cfg.host == "10.0.0.8"
        assert cfg.port == 54321
        assert cfg.get_db_schema() == "schema_test"

    def test_encoded_credentials(self, install_project):
        encoded_ini = (
            "[database]\n"
            "host = 10.0.0.8\n"
            "port = 54321\n"
            "database = psts_test\n"
            "schema = schema_test\n"
            "encode = 1\n"
            "encoded_user = %s\n"
            "encoded_password = %s\n"
            "\n"
            "[province]\n"
            "active = tst\n"
        ) % (
            self_encode("test_user").decode("utf-8"),
            self_encode("test_pass").decode("utf-8"),
        )
        install_project(config_ini=encoded_ini)
        params = get_config().get_db_connection_params()
        assert params["user"] == "test_user"
        assert params["password"] == "test_pass"


class TestMidLongIntervalSettings:
    def test_missing_section_returns_defaults(self, install_project):
        install_project()
        assert get_config().get_mid_long_interval_settings() == {
            "enabled": True,
            "interval_quantiles": [0.05, 0.95],
            "replay_days": 30,
            "min_replay_days": 7,
            "allow_in_sample_fallback": False,
        }

    def test_parses_section(self, install_project):
        province_ini = PROVINCE_INI + """
[mid_long_interval]
enabled = false
interval_quantiles = 0.1,0.9
replay_days = 45
min_replay_days = 5
allow_in_sample_fallback = true
"""
        install_project(province_ini=province_ini)
        assert get_config().get_mid_long_interval_settings() == {
            "enabled": False,
            "interval_quantiles": [0.1, 0.9],
            "replay_days": 45,
            "min_replay_days": 5,
            "allow_in_sample_fallback": True,
        }

    def test_invalid_quantiles_fall_back(self, install_project):
        province_ini = PROVINCE_INI + """
[mid_long_interval]
interval_quantiles = 0.1
replay_days = 0
min_replay_days = 0
"""
        install_project(province_ini=province_ini)
        settings = get_config().get_mid_long_interval_settings()
        assert settings["interval_quantiles"] == [0.05, 0.95]
        assert settings["replay_days"] == 30
        assert settings["min_replay_days"] == 7


class TestHardFailures:
    def test_missing_config_ini(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            config_module, "CONFIG_INI_PATH", str(tmp_path / "absent.ini")
        )
        with pytest.raises(ConfigError):
            active_province_ini_path()

    def test_missing_database_section(self, install_project):
        install_project(config_ini="[province]\nactive = tst\n")
        with pytest.raises(ConfigError):
            get_config().host

    def test_missing_user(self, install_project):
        install_project(
            config_ini=VALID_CONFIG_INI.replace("user = test_user\n", "")
        )
        with pytest.raises(ConfigError):
            get_config().get_db_connection_params()

    def test_empty_schema(self, install_project):
        install_project(
            config_ini=VALID_CONFIG_INI.replace("schema = schema_test", "schema =")
        )
        with pytest.raises(ConfigError):
            get_config().get_db_schema()

    def test_non_integer_port(self, install_project):
        install_project(
            config_ini=VALID_CONFIG_INI.replace("port = 54321", "port = abc")
        )
        with pytest.raises(ConfigError):
            get_config().port

    def test_missing_active_province(self, install_project):
        install_project(
            config_ini=VALID_CONFIG_INI.replace("active = tst\n", "")
        )
        with pytest.raises(ConfigError):
            get_config()

    def test_province_ini_missing(self, install_project):
        root = install_project()
        (root / "config" / "provinces" / "tst.ini").unlink()
        with pytest.raises(ConfigError):
            get_config()


class TestProvinceIni:
    def test_active_province_ini_path(self, install_project):
        root = install_project()
        assert active_province_ini_path() == str(
            root / "config" / "provinces" / "tst.ini"
        )

    def test_script_param_reads_province_ini(self, install_project):
        install_project()
        assert get_config().get_script_param("storage", "model_root") == "model"

    def test_correction_index_map_preserves_case(self, install_project):
        install_project()
        assert get_config().get_correction_index_map() == {
            "TST_PU_pugfzclyc_a": "TST_PU_pugfzclyc_b"
        }

    def test_weather_settings_share_province_path(self, install_project):
        from src.modeling.long_term.weather import settings as weather_settings

        install_project()
        assert weather_settings.weather_source() == {"schema": "mete_schema"}


FUSION_INI = """\
[long_short_fusion]
enabled = true
short_feature = F1
"""


class TestLongShortFusionMapperSettings:
    """短期腿 mapper 配置解析（isotonic / theil_bag）。"""

    def test_defaults_when_keys_absent(self, install_project):
        install_project(province_ini=FUSION_INI)
        settings = get_config().get_long_short_fusion_settings()
        assert settings["short_mapper"] == "isotonic"
        assert settings["short_mapper_by_type"] == {}
        assert settings["short_bag_rounds"] == 30
        assert settings["short_bag_seed"] == 20261021

    def test_mapper_by_type_parsed(self, install_project):
        install_project(province_ini=FUSION_INI + (
            "short_mapper = isotonic\n"
            "short_mapper_by_type = day:theil_bag, dayPrev:isotonic\n"
            "short_bag_rounds = 7\n"
            "short_bag_seed = 123\n"
        ))
        settings = get_config().get_long_short_fusion_settings()
        assert settings["short_mapper"] == "isotonic"
        assert settings["short_mapper_by_type"] == {
            "day": "theil_bag", "dayPrev": "isotonic",
        }
        assert settings["short_bag_rounds"] == 7
        assert settings["short_bag_seed"] == 123

    def test_invalid_short_mapper_raises(self, install_project):
        install_project(province_ini=FUSION_INI + "short_mapper = ridge\n")
        with pytest.raises(ValueError, match="short_mapper 非法值"):
            get_config().get_long_short_fusion_settings()

    def test_malformed_by_type_raises(self, install_project):
        install_project(province_ini=FUSION_INI + "short_mapper_by_type = day\n")
        with pytest.raises(ValueError, match="格式非法"):
            get_config().get_long_short_fusion_settings()

    def test_invalid_by_type_value_raises(self, install_project):
        install_project(
            province_ini=FUSION_INI + "short_mapper_by_type = day:lasso\n")
        with pytest.raises(ValueError, match="非法项"):
            get_config().get_long_short_fusion_settings()

    def test_invalid_bag_rounds_raises(self, install_project):
        install_project(province_ini=FUSION_INI + "short_bag_rounds = abc\n")
        with pytest.raises(ValueError, match="short_bag_rounds 非法值"):
            get_config().get_long_short_fusion_settings()

    def test_bag_rounds_out_of_range_raises(self, install_project):
        install_project(province_ini=FUSION_INI + "short_bag_rounds = 201\n")
        with pytest.raises(ValueError, match="short_bag_rounds 越界"):
            get_config().get_long_short_fusion_settings()

    def test_invalid_bag_seed_raises(self, install_project):
        install_project(province_ini=FUSION_INI + "short_bag_seed = xyz\n")
        with pytest.raises(ValueError, match="short_bag_seed 非法值"):
            get_config().get_long_short_fusion_settings()

    def test_bag_seed_out_of_range_raises(self, install_project):
        install_project(
            province_ini=FUSION_INI + f"short_bag_seed = {2 ** 32}\n")
        with pytest.raises(ValueError, match="short_bag_seed 越界"):
            get_config().get_long_short_fusion_settings()
