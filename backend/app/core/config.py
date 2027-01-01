
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import URL


# Resolve the project root independently of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Load environment variables from the project root.
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Centralized application configuration."""

    database_host: str
    database_port: int
    database_name: str
    database_user: str
    database_password: str = field(repr=False)

    @property
    def database_url(self) -> URL:
        """Build a SQLAlchemy-compatible PostgreSQL URL."""

        return URL.create(
            drivername="postgresql+psycopg",
            username=self.database_user,
            password=self.database_password,
            host=self.database_host,
            port=self.database_port,
            database=self.database_name,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and validate application settings."""

    password = os.getenv("DB_PASSWORD")

    if not password:
        raise ValueError(
            "DB_PASSWORD is missing from the environment configuration."
        )

    try:
        port = int(os.getenv("DB_PORT", "5432"))
    except ValueError as exc:
        raise ValueError("DB_PORT must be a valid integer.") from exc

    if not 1 <= port <= 65535:
        raise ValueError("DB_PORT must be between 1 and 65535.")

    return Settings(
        database_host=os.getenv("DB_HOST", "localhost"),
        database_port=port,
        database_name=os.getenv(
            "DB_NAME", "enterprise_knowledge"
        ),
        database_user=os.getenv("DB_USER", "postgres"),
        database_password=password,
    )
