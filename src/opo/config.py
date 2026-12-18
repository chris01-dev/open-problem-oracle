from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings. Every field can be overridden with an OPO_* environment variable or a .env file."""

    model_config = SettingsConfigDict(env_prefix="OPO_", env_file=".env", extra="ignore")

    data_dir: Path = Field(default=Path("data"), description="Root of all local state.")

    site_url: str = "https://lefttosolve.com"
    source_repo: str = "lefttosolve2/open-math-agents"
    user_agent: str = "opo/0.1"
    # Seconds between requests to the site; bounds the load of a full catalogue snapshot.
    request_spacing: float = 1.2
    catalogue_page_size: int = 200

    api_host: str = "127.0.0.1"
    api_port: int = 8600

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def warehouse_path(self) -> Path:
        return self.data_dir / "warehouse.duckdb"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.snapshots_dir, self.index_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
