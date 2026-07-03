"""Custom exception hierarchy for the electricity price prediction system."""

from typing import Any, Dict, Optional


class BusinessException(Exception):
    """Base exception for all business logic errors in the system."""

    def __init__(
        self,
        message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigError(BusinessException):
    """Configuration loading or parsing errors."""


class DatabaseError(BusinessException):
    """Database connection or query errors."""


class DataMissingException(BusinessException):
    """Required data is missing — triggers fallback behaviour."""


class FeatureValidationError(BusinessException):
    """Feature data failed validation checks."""
