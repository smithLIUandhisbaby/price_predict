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


class ModelNotFoundException(BusinessException):
    """Model file not found on disk or in the registry."""


class FeatureValidationError(BusinessException):
    """Feature data failed validation checks."""


class FallbackTriggeredException(BusinessException):
    """Signals that a fallback strategy was activated.

    Carries the name of the strategy that was used so upstream callers can
    inspect or log it.
    """

    def __init__(
        self,
        message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        strategy: str = "",
    ) -> None:
        super().__init__(message=message, details=details)
        self.strategy = strategy
