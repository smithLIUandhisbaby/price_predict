"""Cross-province configuration layer (Phase 2).

Everything province-specific (DB schema, business index maps, weather source,
correction thresholds) is resolved through this package or consumed from the
province config files.  ``src.core.*`` / algorithm modules must never re-literal
province names or Zhejiang default values.
"""
from src.config.runtime import (  # noqa: F401
    get_db_schema,
    get_database,
    require_script_param,
)
