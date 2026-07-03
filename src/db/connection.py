"""Database connection manager using psycopg2 for KingbaseES (PostgreSQL-compatible).

Provides a thread-safe connection pool and context-manager-based
connection lifecycle for use throughout the application.
"""

from __future__ import annotations

import logging
from typing import Dict

from psycopg2 import pool
from psycopg2.extensions import connection as PgConnection

_logger = logging.getLogger(__name__)

_pool: pool.ThreadedConnectionPool | None = None


class _ConnectionContext:
    """Context manager that borrows a connection from the pool on entry
    and returns it on exit, rolling back on exception."""

    def __init__(self, conn_pool: pool.ThreadedConnectionPool) -> None:
        self._conn_pool = conn_pool
        self.conn: PgConnection | None = None

    def __enter__(self) -> PgConnection:
        """Borrow a connection from the pool, retrying on error."""
        try:
            self.conn = self._conn_pool.getconn()
        except Exception:
            _logger.exception("Failed to get connection from pool")
            raise
        try:
            # Verify the connection is still alive; reconnect if not.
            with self.conn.cursor() as cur:
                cur.execute("SELECT 1")
        except Exception:
            _logger.warning("Stale connection detected, reconnecting")
            self._reconnect()
        return self.conn

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> bool:
        """Return the connection to the pool. Roll back on exception."""
        if self.conn is None:
            return False
        try:
            if exc_type is not None:
                _logger.debug("Rolling back connection due to exception: %s", exc_val)
                self.conn.rollback()
            else:
                self.conn.commit()
        except Exception:
            _logger.exception("Error finalizing connection; closing instead")
            try:
                self._conn_pool.putconn(self.conn, close=True)
            except Exception:
                _logger.exception("Failed to close broken connection")
            self.conn = None
            # Don't suppress the original exception.
            return False
        self._conn_pool.putconn(self.conn)
        self.conn = None
        return False

    def _reconnect(self) -> None:
        """Close the stale connection and borrow a fresh one."""
        if self.conn is not None:
            try:
                self._conn_pool.putconn(self.conn, close=True)
            except Exception:
                _logger.exception("Error closing stale connection")
            self.conn = None
        self.conn = self._conn_pool.getconn()


def get_connection(db_config: Dict[str, object]) -> _ConnectionContext:
    """Return a context manager that yields a connection from the pool.

    Creates the thread-safe connection pool on first call.

    Parameters
    ----------
    db_config : dict
        Dictionary with keys: host, port, database, user, password.

    Returns
    -------
    _ConnectionContext
        A context manager whose ``__enter__`` returns a live
        ``psycopg2.extensions.connection``.

    Raises
    ------
    psycopg2.Error
        If the pool cannot be created or a connection cannot be obtained.
    """
    global _pool
    if _pool is None:
        _logger.info(
            "Initializing connection pool -> %s:%s/%s",
            db_config["host"],
            db_config["port"],
            db_config["database"],
        )
        _pool = pool.ThreadedConnectionPool(
            1,  # minconn
            5,  # maxconn
            host=str(db_config["host"]),
            port=int(str(db_config["port"])),
            database=str(db_config["database"]),
            user=str(db_config["user"]),
            password=str(db_config["password"]),
        )
    return _ConnectionContext(_pool)


def close_all() -> None:
    """Close all connections held by the pool and shut it down."""
    global _pool
    if _pool is not None:
        _logger.info("Closing connection pool")
        _pool.closeall()
        _pool = None
