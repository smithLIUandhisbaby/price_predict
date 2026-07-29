# -*- coding: utf-8 -*-
"""
Unified configuration loader for the electricity price prediction system.

Loads three ini files and exposes typed accessors.
Singleton — loaded once, cached at module level.
"""

import configparser
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

from .crypto import self_decode

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

VALID_SUFFIXES = ("base", "fire", "newpower", "market")


class Config:
    """Unified configuration singleton."""

    _instance: Optional["Config"] = None

    def __new__(cls) -> "Config":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def __init__(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        self._root_parser = configparser.ConfigParser()
        self._db_parser = configparser.ConfigParser()
        self._script_parser = configparser.ConfigParser()
        # index_code values in script_config.ini can be case-sensitive
        # (e.g. ZJ_PU_djycjjkj_a).  ConfigParser lowercases option keys
        # by default, which would break correction_index_map lookups.
        self._script_parser.optionxform = str

        self._load_config_ini()
        self._load_database_config_ini()
        self._load_script_config_ini()

    # ------------------------------------------------------------------
    # Internal loaders
    # ------------------------------------------------------------------

    def _load_config_ini(self) -> None:
        path = os.path.join(PROJECT_ROOT, "config.ini")
        if not os.path.isfile(path):
            logger.warning("config.ini not found at %s, using defaults", path)
            return
        self._root_parser.read(path, encoding="utf-8")

    def _load_database_config_ini(self) -> None:
        path = os.path.join(PROJECT_ROOT, "config", "database_config.ini")
        if not os.path.isfile(path):
            logger.warning(
                "database_config.ini not found at %s, using defaults", path
            )
            return
        self._db_parser.read(path, encoding="utf-8")

    def _load_script_config_ini(self) -> None:
        path = os.path.join(PROJECT_ROOT, "config", "script_config.ini")
        if not os.path.isfile(path):
            logger.warning(
                "script_config.ini not found at %s, using defaults", path
            )
            return
        self._script_parser.read(path, encoding="utf-8")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _suffix_section(suffix: str) -> str:
        if suffix not in VALID_SUFFIXES:
            raise ValueError(
                f"Invalid suffix '{suffix}'. Must be one of {VALID_SUFFIXES}"
            )
        return f"schema_{suffix}"

    def _is_encode_enabled(self) -> bool:
        try:
            return self._db_parser.getint("mysql", "encode") == 1
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def host(self) -> str:
        """Server host from config files.

        Preferred location is root ``config.ini`` section ``[server]``.
        For compatibility with the current project config layout, also
        accept ``config/database_config.ini`` section ``[server]``.
        """
        for parser in (self._root_parser, self._db_parser):
            try:
                return parser.get("server", "host")
            except (configparser.NoSectionError, configparser.NoOptionError):
                continue
        return "127.0.0.1"

    @property
    def port(self) -> int:
        """Server port from config files."""
        for parser in (self._root_parser, self._db_parser):
            try:
                return parser.getint("server", "port")
            except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
                continue
        return 3306

    def get_db_connection_params(self, suffix: str = "base") -> Dict[str, Any]:
        """Return a dict suitable for creating a DB connection.

        Keys: host, port, database, user, password.
        """
        params: Dict[str, Any] = {
            "host": self.host,
            "port": self.port,
            "database": "psts_zj",
            "user": "",
            "password": "",
        }

        for parser in (self._db_parser, self._root_parser):
            try:
                params["database"] = parser.get("mysql", "database")
                break
            except (configparser.NoSectionError, configparser.NoOptionError):
                continue

        if self._is_encode_enabled():
            try:
                enc_user = self._db_parser.get("mysql", "encoded_user")
                params["user"] = self_decode(enc_user)
            except (configparser.NoOptionError, Exception) as exc:
                logger.error("Failed to decode encoded_user: %s", exc)

            try:
                enc_pass = self._db_parser.get("mysql", "encoded_password")
                params["password"] = self_decode(enc_pass)
            except (configparser.NoOptionError, Exception) as exc:
                logger.error("Failed to decode encoded_password: %s", exc)
        else:
            for parser in (self._db_parser, self._root_parser):
                try:
                    params["user"] = parser.get("mysql", "user")
                    break
                except (configparser.NoSectionError, configparser.NoOptionError):
                    continue
            for parser in (self._db_parser, self._root_parser):
                try:
                    params["password"] = parser.get("mysql", "password")
                    break
                except (configparser.NoSectionError, configparser.NoOptionError):
                    continue

        return params

    def get_tables_schema(self, suffix: str = "base") -> Dict[str, str]:
        """Return a dict mapping table short names to schema names.

        Example: {'t_price_pred': 'psts_zj_base', ...}
        """
        section = self._suffix_section(suffix)
        try:
            items = self._db_parser.items(section)
        except configparser.NoSectionError:
            logger.warning("Schema section [%s] not found", section)
            return {}
        return dict(items)

    def touch_schema(self, table: str, suffix: str = "base") -> str:
        """Resolve a fully qualified schema-qualified table name.

        Returns ``schema.table`` using the schema defined in the
        ``[schema_<suffix>]`` section for *table*.

        If the table is not found in the mapping, the raw *table* string
        is returned as-is (no schema prefix).
        """
        section = self._suffix_section(suffix)
        try:
            schema = self._db_parser.get(section, table)
        except (configparser.NoSectionError, configparser.NoOptionError):
            logger.debug(
                "Table '%s' not found in [%s], returning unqualified",
                table,
                section,
            )
            return table
        return f"{schema}.{table}"

    def get_script_param(
        self, section: str, key: str, fallback: Optional[str] = None
    ) -> Optional[str]:
        """Get a business parameter from script_config.ini.

        Returns *fallback* (default ``None``) when the section or key is
        missing.
        """
        try:
            return self._script_parser.get(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError):
            return fallback

    def get_script_param_int(
        self, section: str, key: str, fallback: int = 0
    ) -> int:
        """Get a business parameter as an integer."""
        try:
            return self._script_parser.getint(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return fallback

    def get_script_param_float(
        self, section: str, key: str, fallback: float = 0.0
    ) -> float:
        """Get a business parameter as a float."""
        try:
            return self._script_parser.getfloat(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return fallback

    def get_script_param_bool(
        self, section: str, key: str, fallback: bool = False
    ) -> bool:
        """Get a business parameter as a boolean."""
        try:
            return self._script_parser.getboolean(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return fallback

    def get_correction_index_map(self) -> Dict[str, str]:
        """Return the day-ahead → actual index_code mapping for boundary correction.

        Reads section ``[correction_index_map]`` from ``script_config.ini``
        and returns its keys/values as a ``dict``.  Empty section / missing
        file → empty dict (caller must handle).
        """
        try:
            items = self._script_parser.items("correction_index_map")
        except configparser.NoSectionError:
            logger.warning(
                "[correction_index_map] section missing from script_config.ini"
            )
            return {}
        return dict(items)

    def get_mid_long_boundary_index_map(self) -> Dict[str, str]:
        """Return group-code → index_code mapping for mid/long boundary prediction."""
        try:
            items = self._script_parser.items("mid_long_boundary_index")
        except configparser.NoSectionError:
            logger.warning(
                "[mid_long_boundary_index] section missing from script_config.ini"
            )
            return {}
        return dict(items)

    def get_mid_long_boundary_method_map(self) -> Dict[str, str]:
        """Return group-code → primary prediction method mapping.

        Missing section falls back to the first-version defaults from
        docs/中长期预测指标计划.md.
        """
        defaults = {
            "djycjjkj": "mean3",
            "puxtfhyc": "mean3",
            "pugfzclyc": "mean3",
            "pufdzclyc": "mean3",
            "puwld": "mean7",
        }
        try:
            configured = dict(self._script_parser.items("mid_long_boundary_method"))
        except configparser.NoSectionError:
            logger.warning(
                "[mid_long_boundary_method] section missing; using defaults"
            )
            return defaults
        defaults.update({k: v.strip() for k, v in configured.items() if v.strip()})
        return defaults

    def get_mid_long_boundary_fallback_method_map(self) -> Dict[str, str]:
        """Return group-code → fallback prediction method mapping."""
        defaults = {
            "djycjjkj": "median7",
            "puxtfhyc": "same_weekday_or_mean7",
            "pugfzclyc": "mean7",
            "pufdzclyc": "mean7",
            "puwld": "mean3",
        }
        try:
            configured = dict(
                self._script_parser.items("mid_long_boundary_fallback_method")
            )
        except configparser.NoSectionError:
            logger.warning(
                "[mid_long_boundary_fallback_method] section missing; using defaults"
            )
            return defaults
        defaults.update({k: v.strip() for k, v in configured.items() if v.strip()})
        return defaults

    def get_computed_boundary_formula_map(self) -> Dict[str, str]:
        """Return group-code -> formula mapping for computed boundary indicators.

        Reads ``[computed_boundary_formula]`` from ``script_config.ini``.
        Formula format: ``"sub1 - sub2 + sub3"`` (group_codes with +/- operators).
        Empty section / missing file -> empty dict (caller handles).
        """
        try:
            items = self._script_parser.items("computed_boundary_formula")
        except configparser.NoSectionError:
            return {}
        return {k: v.strip() for k, v in items if v.strip()}

    def get_puwld_correction_settings(self) -> Dict[str, Any]:
        """Return puwld (外来电) anomaly-correction settings.

        Reads ``[puwld_correction]`` from ``script_config.ini`` and
        coerces types.  Missing section / keys fall back to the defaults
        below (matching docs/数据修正新增计划.md and the experiment
        report thresholds).

        Keys:
            enabled (bool), target_like (str), feature_likes (List[str]),
            day_median_min (float), load_ratio_min (float),
            stuck_unique_ratio (float), train_lookback_days (int),
            min_train_days (int).
        """
        section = "puwld_correction"
        feature_likes_raw = self.get_script_param(
            section, "feature_likes",
            "puxtfhyc,pufzdclyc,puxnyzclyc,pugfzclyc,pufdzclyc,pugdcl,djycjjkj",
        )
        return {
            "enabled": self.get_script_param_bool(section, "enabled", False),
            "target_like": (self.get_script_param(section, "target_like", "puwld") or "puwld").strip(),
            "feature_likes": [s.strip() for s in feature_likes_raw.split(",") if s.strip()],
            "day_median_min": self.get_script_param_float(section, "day_median_min", 12000.0),
            "load_ratio_min": self.get_script_param_float(section, "load_ratio_min", 0.15),
            "stuck_unique_ratio": self.get_script_param_float(section, "stuck_unique_ratio", 0.5),
            "train_lookback_days": self.get_script_param_int(section, "train_lookback_days", 540),
            "min_train_days": self.get_script_param_int(section, "min_train_days", 60),
        }

    def get_storage_root(self, root_type: str) -> Path:
        """获取存储根目录路径。

        Args:
            root_type: 存储类型，可选值: 'model', 'log', 'cache'

        Returns:
            Path对象，指向存储根目录

        Raises:
            ValueError: 当root_type不是有效值时
        """
        valid_types = ("model", "log", "cache")
        if root_type not in valid_types:
            raise ValueError(
                f"Invalid root_type '{root_type}'. Must be one of {valid_types}"
            )

        config_key = f"{root_type}_root"
        configured_path = self.get_script_param("storage", config_key)

        if configured_path:
            if os.path.isabs(configured_path):
                return Path(configured_path)
            return Path(PROJECT_ROOT) / configured_path

        defaults = {
            "model": "model",
            "log": "log",
            "cache": "cache",
        }
        return Path(PROJECT_ROOT) / defaults[root_type]


# ------------------------------------------------------------------
# Module-level convenience accessor
# ------------------------------------------------------------------

def get_config() -> Config:
    """Return the singleton :class:`Config` instance."""
    return Config()
