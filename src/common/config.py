# -*- coding: utf-8 -*-
"""
Unified configuration loader for the electricity price prediction system.

One environment file at the project root — ``config.ini``:

  [database]  host / port / database / schema / user / password
              (+ optional encode / encoded_user / encoded_password)
  [province]  active = <省代码>  ->  config/provinces/<active>.ini

Per-environment credentials live only in ``config.ini``; business parameters
live in the active province ini (synced from the neutral master repo).
Missing configuration raises :class:`ConfigError` — no silent defaults and
no legacy multi-file fallback.
Singleton — loaded once, cached at module level.
"""

import configparser
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from .crypto import self_decode
from .errors import ConfigError

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

CONFIG_INI_PATH = os.path.join(PROJECT_ROOT, "config.ini")


def _read_config_ini() -> configparser.ConfigParser:
    """Read the single environment file ``config.ini`` (hard requirement)."""
    parser = configparser.ConfigParser()
    if not os.path.isfile(CONFIG_INI_PATH):
        raise ConfigError(
            f"环境配置缺失：{CONFIG_INI_PATH} 不存在"
            "（格式参考 config.ini.example）"
        )
    parser.read(CONFIG_INI_PATH, encoding="utf-8")
    return parser


def active_province_ini_path() -> str:
    """Return the active province ini path ``config/provinces/<active>.ini``.

    Pure path resolution over ``config.ini`` — usable by subsystems that must
    not depend on the :class:`Config` singleton.  Raises :class:`ConfigError`
    when ``config.ini`` is missing, ``[province] active`` is unset, or the
    province file does not exist.
    """
    parser = _read_config_ini()
    try:
        active = (parser.get("province", "active") or "").strip()
    except (configparser.NoSectionError, configparser.NoOptionError):
        active = ""
    if not active:
        raise ConfigError(
            "config.ini 未配置 [province] active（格式参考 config.ini.example）"
        )
    candidate = os.path.join(
        PROJECT_ROOT, "config", "provinces", f"{active}.ini"
    )
    if not os.path.isfile(candidate):
        raise ConfigError(
            f"省份配置不存在：{candidate}"
            f"（config.ini [province] active = {active}）"
        )
    return candidate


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

        self._parser = _read_config_ini()

        # index_code values in the province ini can be case-sensitive
        # (e.g. <PROV>_PU_xxx_a).  ConfigParser lowercases option keys
        # by default, which would break correction_index_map lookups.
        self._script_parser = configparser.ConfigParser()
        self._script_parser.optionxform = str
        self._script_parser.read(
            active_province_ini_path(), encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _db_get(self, key: str) -> str:
        """Return a required non-empty ``[database]`` value (loud failure)."""
        try:
            value = (self._parser.get("database", key) or "").strip()
        except (configparser.NoSectionError, configparser.NoOptionError):
            value = ""
        if not value:
            raise ConfigError(
                f"config.ini [database] {key} 未配置"
                "（格式参考 config.ini.example）"
            )
        return value

    def _is_encode_enabled(self) -> bool:
        try:
            return self._parser.getint("database", "encode") == 1
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def host(self) -> str:
        """Database host from ``config.ini [database] host``."""
        return self._db_get("host")

    @property
    def port(self) -> int:
        """Database port from ``config.ini [database] port``."""
        try:
            return int(self._db_get("port"))
        except ValueError:
            raise ConfigError("config.ini [database] port 必须是整数")

    def get_db_schema(self) -> str:
        """Return the active DB schema from ``[database] schema``.

        Required — there is no province fallback: missing configuration raises
        so callers fail loudly instead of silently using another province.
        """
        return self._db_get("schema")

    def get_db_connection_params(self, suffix: str = "base") -> Dict[str, Any]:
        """Return a dict suitable for creating a DB connection.

        Keys: host, port, database, user, password.
        """
        params: Dict[str, Any] = {
            "host": self.host,
            "port": self.port,
            "database": self._db_get("database"),
            "user": "",
            "password": "",
        }

        if self._is_encode_enabled():
            try:
                params["user"] = self_decode(
                    self._parser.get("database", "encoded_user")
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to decode encoded_user: %s", exc)

            try:
                params["password"] = self_decode(
                    self._parser.get("database", "encoded_password")
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to decode encoded_password: %s", exc)
        else:
            params["user"] = self._db_get("user")
            params["password"] = self._db_get("password")

        return params

    def get_script_param(
        self, section: str, key: str, fallback: Optional[str] = None
    ) -> Optional[str]:
        """Get a business parameter from the active province ini.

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

    def get_boundary_required_groups(self) -> List[str]:
        """Return required mid/long boundary group codes from province config.

        Reads ``[boundary_required_groups] groups`` (comma separated) from the
        active province ini.  Missing/empty is invalid — new provinces must
        declare their own required boundary group list explicitly.
        """
        raw = self.get_script_param("boundary_required_groups", "groups") or ""
        groups = [g.strip() for g in raw.split(",") if g.strip()]
        if not groups:
            raise ValueError(
                "[boundary_required_groups] groups 未配置"
                "（config/provinces/<省>.ini）"
            )
        return groups

    def get_correction_index_map(self) -> Dict[str, str]:
        """Return the day-ahead → actual index_code mapping for boundary correction.

        Reads section ``[correction_index_map]`` from the active province ini
        and returns its keys/values as a ``dict``.  Empty section / missing
        file → empty dict (caller must handle).
        """
        try:
            items = self._script_parser.items("correction_index_map")
        except configparser.NoSectionError:
            logger.warning(
                "[correction_index_map] section missing from province ini"
            )
            return {}
        return dict(items)

    def get_mid_long_boundary_index_map(self) -> Dict[str, str]:
        """Return group-code → index_code mapping for mid/long boundary prediction."""
        try:
            items = self._script_parser.items("mid_long_boundary_index")
        except configparser.NoSectionError:
            logger.warning(
                "[mid_long_boundary_index] section missing from province ini"
            )
            return {}
        return dict(items)

    def get_mid_long_boundary_method_map(self) -> Dict[str, str]:
        """Return group-code → primary prediction method mapping.

        Missing section falls back to the first-version defaults from
        docs/中长期预测指标计划.md.
        """
        try:
            items = self._script_parser.items("mid_long_boundary_method")
        except configparser.NoSectionError:
            logger.warning(
                "[mid_long_boundary_method] section missing from province ini"
            )
            return {}
        return {k: v.strip() for k, v in items if v.strip()}

    def get_mid_long_boundary_fallback_method_map(self) -> Dict[str, str]:
        """Return group-code → fallback prediction method mapping."""
        try:
            items = self._script_parser.items("mid_long_boundary_fallback_method")
        except configparser.NoSectionError:
            logger.warning(
                "[mid_long_boundary_fallback_method] section missing from province ini"
            )
            return {}
        return {k: v.strip() for k, v in items if v.strip()}

    def get_computed_boundary_formula_map(self) -> Dict[str, str]:
        """Return group-code -> formula mapping for computed boundary indicators.

        Reads ``[computed_boundary_formula]`` from the active province ini.
        Formula format: ``"sub1 - sub2 + sub3"`` (group_codes with +/- operators).
        Empty section / missing file -> empty dict (caller handles).
        """
        try:
            items = self._script_parser.items("computed_boundary_formula")
        except configparser.NoSectionError:
            return {}
        return {k: v.strip() for k, v in items if v.strip()}

    def get_puwld_correction_settings(self) -> Dict[str, Any]:
        """Return anomaly-correction settings from [puwld_correction].

        Config-only: no province defaults.  A missing section means the
        correction branch is disabled (empty dict -> callers skip it), so a
        new province cannot accidentally inherit Zhejiang thresholds.
        """
        section = "puwld_correction"
        if not self._script_parser.has_section(section):
            logger.warning("[%s] 未配置，修正分支关闭", section)
            return {}
        return {
            "enabled": self.get_script_param_bool(section, "enabled", False),
            "target_like": (self.get_script_param(section, "target_like") or "").strip(),
            "feature_likes": [
                s.strip()
                for s in (self.get_script_param(section, "feature_likes") or "").split(",")
                if s.strip()
            ],
            "day_median_min": self.get_script_param_float(section, "day_median_min"),
            "load_ratio_min": self.get_script_param_float(section, "load_ratio_min"),
            "stuck_unique_ratio": self.get_script_param_float(section, "stuck_unique_ratio"),
            "train_lookback_days": self.get_script_param_int(section, "train_lookback_days"),
            "min_train_days": self.get_script_param_int(section, "min_train_days"),
            "load_group": (self.get_script_param(section, "load_group") or "").strip(),
            "strategy": (self.get_script_param(section, "strategy") or "external_model").strip(),
        }

    def get_long_short_fusion_settings(self) -> Dict[str, Any]:
        """Return long-short fusion settings from ``[long_short_fusion]``.

        算法 7（保序短期）与 -1（长短期融合）的运行时配置。缺失该段
        返回空 dict，由调用方（train/predict 前置校验）明确报错；省份
        未配置该段即无法使用融合算法，不提供跨省默认值。
        """
        section = "long_short_fusion"
        if not self._script_parser.has_section(section):
            return {}
        raw_q = self.get_script_param(section, "interval_quantiles", "0.05,0.95") or "0.05,0.95"
        quantiles = []
        for tok in raw_q.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                quantiles.append(float(tok))
            except ValueError:
                continue
        if len(quantiles) != 2:
            quantiles = [0.05, 0.95]
        raw_recompute = (self.get_script_param(
            section, "recompute_short_feature") or "").strip().lower()
        if raw_recompute and raw_recompute not in (
            "true", "false", "1", "0", "yes", "no", "on", "off",
        ):
            raise ValueError(
                f"[{section}] recompute_short_feature 非法值: "
                f"{raw_recompute!r}（应为布尔值）"
            )
        # 短期腿 mapper（语义见 src/modeling/ensemble/long_short_fusion.py）：
        # isotonic=保序回归 clip（默认）；theil_bag=精确 Theil-Sen + 点级
        # bootstrap（全局稳健直线，范围外自然外推）。
        valid_mappers = ("isotonic", "theil_bag")
        short_mapper = (
            self.get_script_param(section, "short_mapper") or "isotonic"
        ).strip().lower()
        if short_mapper not in valid_mappers:
            raise ValueError(
                f"[{section}] short_mapper 非法值: {short_mapper!r} "
                f"（可选: {', '.join(valid_mappers)}）"
            )
        raw_by_type = (
            self.get_script_param(section, "short_mapper_by_type") or ""
        ).strip()
        mapper_by_type: Dict[str, str] = {}
        for tok in raw_by_type.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if ":" not in tok:
                raise ValueError(
                    f"[{section}] short_mapper_by_type 格式非法: {tok!r} "
                    "（应为 type:mapper[,type:mapper]）"
                )
            type_key, _, mapper_val = tok.partition(":")
            type_key = type_key.strip()
            mapper_val = mapper_val.strip().lower()
            if not type_key or mapper_val not in valid_mappers:
                raise ValueError(
                    f"[{section}] short_mapper_by_type 非法项: {tok!r} "
                    f"（可选 mapper: {', '.join(valid_mappers)}）"
                )
            mapper_by_type[type_key] = mapper_val

        raw_rounds = (
            self.get_script_param(section, "short_bag_rounds") or ""
        ).strip()
        if raw_rounds:
            try:
                bag_rounds = int(raw_rounds)
            except ValueError:
                raise ValueError(
                    f"[{section}] short_bag_rounds 非法值: {raw_rounds!r}"
                    "（应为整数）"
                )
            if bag_rounds < 0 or bag_rounds > 200:
                raise ValueError(
                    f"[{section}] short_bag_rounds 越界: {bag_rounds}"
                    "（应为 0~200）"
                )
        else:
            bag_rounds = 30

        raw_seed = (
            self.get_script_param(section, "short_bag_seed") or ""
        ).strip()
        if raw_seed:
            try:
                bag_seed = int(raw_seed)
            except ValueError:
                raise ValueError(
                    f"[{section}] short_bag_seed 非法值: {raw_seed!r}"
                    "（应为整数）"
                )
            if bag_seed < 0 or bag_seed > 2 ** 32 - 1:
                raise ValueError(
                    f"[{section}] short_bag_seed 越界: {bag_seed}"
                    "（应为 0~2^32-1）"
                )
        else:
            bag_seed = 20261021

        return {
            "enabled": self.get_script_param_bool(section, "enabled", False),
            "emergency_short_only": self.get_script_param_bool(
                section, "emergency_short_only", False),
            # 短特征（计算指标）窗口重算修正开关，缺省关闭（见
            # src/modeling/correction/short_feature_recompute.py）。
            "recompute_short_feature": raw_recompute in (
                "true", "1", "yes", "on"),
            # 短期腿映射器：默认 isotonic；short_mapper_by_type 按
            # biz_price_model.type 覆盖（day=实时，dayPrev=日前）。
            "short_mapper": short_mapper,
            "short_mapper_by_type": mapper_by_type,
            # Theil+Bag 参数（仅 mapper=theil_bag 生效）；B=0 关闭 bagging。
            "short_bag_rounds": bag_rounds,
            "short_bag_seed": bag_seed,
            "short_feature": (self.get_script_param(section, "short_feature") or "").strip(),
            "short_train_fallback_days": self.get_script_param_int(
                section, "short_train_fallback_days", 2),
            "min_train_points": self.get_script_param_int(section, "min_train_points", 48),
            "stuck_unique_ratio": self.get_script_param_float(
                section, "stuck_unique_ratio", 0.5),
            "isotonic_increasing": self.get_script_param_bool(
                section, "isotonic_increasing", True),
            "error_window_days": self.get_script_param_int(section, "error_window_days", 5),
            "error_eps": self.get_script_param_float(section, "error_eps", 0.01),
            "short_weight_floor": self.get_script_param_float(section, "short_weight_floor", 0.0),
            "short_weight_cap": self.get_script_param_float(section, "short_weight_cap", 1.0),
            "interval_quantiles": sorted(quantiles),
        }

    def get_mid_long_interval_settings(self) -> Dict[str, Any]:
        """Return algorithm-4 mid/long residual-interval settings.

        Reads ``[mid_long_interval]`` from the active province ini.  Unlike
        ``[long_short_fusion]`` (which fails fast when missing), a missing
        section here must not break algorithm 4 — we return usable defaults
        with a WARNING so the interval degrades gracefully.

        ``interval_quantiles`` follows the same parsing rule as the fusion
        settings: two comma-separated floats, falling back to 0.05/0.95.
        """
        section = "mid_long_interval"
        defaults = {
            "enabled": True,
            "interval_quantiles": [0.05, 0.95],
            "replay_days": 30,
            "min_replay_days": 7,
            "allow_in_sample_fallback": False,
        }
        if not self._script_parser.has_section(section):
            logger.warning("[%s] 未配置，使用缺省区间设置", section)
            return defaults

        raw_q = self.get_script_param(
            section, "interval_quantiles", "0.05,0.95") or "0.05,0.95"
        quantiles = []
        for tok in raw_q.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                quantiles.append(float(tok))
            except ValueError:
                continue
        if len(quantiles) != 2:
            logger.warning(
                "[%s] interval_quantiles 非法 (%r)，回退 0.05/0.95", section, raw_q)
            quantiles = [0.05, 0.95]

        replay_days = self.get_script_param_int(section, "replay_days", 30)
        if not 1 <= replay_days <= 365:
            logger.warning(
                "[%s] replay_days=%d 越界，回退 30", section, replay_days)
            replay_days = 30
        min_replay_days = self.get_script_param_int(section, "min_replay_days", 7)
        if min_replay_days < 1:
            logger.warning(
                "[%s] min_replay_days=%d 非法，回退 7", section, min_replay_days)
            min_replay_days = 7

        return {
            "enabled": self.get_script_param_bool(section, "enabled", True),
            "interval_quantiles": sorted(quantiles),
            "replay_days": replay_days,
            "min_replay_days": min_replay_days,
            "allow_in_sample_fallback": self.get_script_param_bool(
                section, "allow_in_sample_fallback", False),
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
