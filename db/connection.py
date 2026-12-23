"""
PostgreSQL connection management using asyncpg.

Provides a connection pool and a startup health-check function.
Includes retry logic with exponential backoff to wait for the
database to become ready during container startup.
"""

import asyncio
import logging
import re
from datetime import date as date_type

import asyncpg

from config import settings

logger = logging.getLogger("system")

# ISO date string pattern: 'YYYY-MM-DD'
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _sanitize_query_args(*args):
    """Convert ISO date strings to date objects for asyncpg compatibility.

    asyncpg requires proper date/datetime objects for PostgreSQL date columns.
    Passing a string like '2026-07-07' causes:
        DataError: invalid input for query argument $N: '2026-07-07'
        ('str' object has no attribute 'toordinal')

    This helper auto-converts any string matching YYYY-MM-DD to a date object,
    so callers don't need to remember to use date objects everywhere.
    Only converts standalone strings — strings inside tuples/lists are left alone
    since those are typically used for IN clauses or composite types.
    """
    converted = []
    for arg in args:
        if isinstance(arg, str) and _ISO_DATE_RE.match(arg):
            converted.append(date_type.fromisoformat(arg))
        else:
            converted.append(arg)
    return tuple(converted)

# Maximum time (in seconds) to wait for PostgreSQL to become available
DB_CONNECT_TIMEOUT = 60
DB_RETRY_BASE_DELAY = 1.0  # seconds


class DatabaseManager:
    """Manages an asyncpg connection pool for the wheel state database."""

    def __init__(self) -> None:
        self.pool: asyncpg.Pool | None = None
        self._dsn: str = settings.database_url

    async def connect(self) -> None:
        """
        Create the connection pool and apply the schema.

        Retries with exponential backoff if PostgreSQL is not yet ready.
        Falls back to localhost if the Docker hostname doesn't resolve
        (e.g. when running standalone scripts on the host).
        """
        logger.info(
            "Connecting to PostgreSQL at %s:%s (timeout=%ds) ...",
            settings.db_host, settings.db_port, DB_CONNECT_TIMEOUT,
        )

        deadline = asyncio.get_event_loop().time() + DB_CONNECT_TIMEOUT
        delay = DB_RETRY_BASE_DELAY
        attempt = 0
        tried_localhost = False

        while asyncio.get_event_loop().time() < deadline:
            attempt += 1
            try:
                self.pool = await asyncpg.create_pool(
                    dsn=self._dsn,
                    min_size=1,
                    max_size=5,
                )
                logger.info("PostgreSQL connection pool created (attempt %d).", attempt)
                await self._apply_schema()
                return
            except (OSError, asyncpg.PostgresError, asyncpg.InvalidCatalogNameError) as exc:
                # If running outside Docker, the service name won't resolve.
                # Fall back to localhost immediately (port is mapped in docker-compose).
                if not tried_localhost and "postgres-db" in self._dsn:
                    self._dsn = self._dsn.replace("postgres-db", "localhost")
                    logger.info("Falling back to localhost for DB connection ...")
                    tried_localhost = True
                    continue  # retry immediately with localhost

                logger.warning(
                    "PostgreSQL not ready yet (attempt %d): %s. Retrying in %.1fs ...",
                    attempt, exc, delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, 10)  # exponential backoff, cap at 10s

        # Final attempt after timeout
        logger.error(
            "PostgreSQL did not become available within %d seconds. "
            "Check that the postgres-db container is running.",
            DB_CONNECT_TIMEOUT,
        )
        raise ConnectionError(
            f"Could not connect to PostgreSQL at {settings.database_url} "
            f"after {attempt} attempts."
        )

    async def _apply_schema(self) -> None:
        """Execute schema.sql to ensure all tables exist."""
        schema_path = "db/schema.sql"
        try:
            async with self.pool.acquire() as conn:
                with open(schema_path, "r", encoding="utf-8") as f:
                    sql = f.read()
                await conn.execute(sql)
                logger.info("Database schema applied from %s.", schema_path)
        except FileNotFoundError:
            logger.warning("Schema file %s not found — skipping schema migration.", schema_path)

    async def health_check(self) -> bool:
        """Run SELECT 1 to verify the database connection is alive."""
        if self.pool is None:
            logger.error("Database pool is not initialized.")
            return False
        try:
            async with self.pool.acquire() as conn:
                result = await conn.fetchval("SELECT 1")
                if result == 1:
                    logger.info("PostgreSQL health check: OK.")
                    return True
                logger.error("PostgreSQL health check: unexpected result %s.", result)
                return False
        except Exception as exc:
            logger.error("PostgreSQL health check FAILED: %s", exc)
            return False

    async def disconnect(self) -> None:
        """Close the connection pool."""
        if self.pool:
            await self.pool.close()
            logger.info("PostgreSQL connection pool closed.")

    async def run_query(self, query: str, *args) -> list[asyncpg.Record]:
        """Execute a read query and return results."""
        try:
            async with self.pool.acquire() as conn:
                return await conn.fetch(query, *_sanitize_query_args(*args))
        except (OSError, asyncpg.PostgresError) as exc:
            logger.error("PostgreSQL query error: %s", exc)
            await self._notify_db_error(exc)
            raise

    async def execute(self, query: str, *args) -> str:
        """Execute a write query."""
        try:
            async with self.pool.acquire() as conn:
                return await conn.execute(query, *_sanitize_query_args(*args))
        except (OSError, asyncpg.PostgresError) as exc:
            logger.error("PostgreSQL execute error: %s", exc)
            await self._notify_db_error(exc)
            raise

    async def _notify_db_error(self, exc: Exception) -> None:
        """Send a critical alert on database errors."""
        try:
            from notifier import notify, AlertLevel
            await notify(
                f"\U0001f534 PostgreSQL ERROR: {type(exc).__name__}: {str(exc)[:100]}",
                AlertLevel.CRITICAL,
            )
        except Exception:
            pass  # Never crash due to notification failure


# Singleton instance
db = DatabaseManager()
