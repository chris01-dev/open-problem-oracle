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
    erdos_repo: str = "teorth/erdosproblems"
    user_agent: str = "opo/0.1"
    # Optional. Without a token GitHub allows 60 requests an hour, which is too few for pull-request history.
    github_token: str | None = None
    github_spacing: float = 0.8
    # Folders and files of the source repository whose contents are mirrored locally.
    mirror_paths: list[str] = [
        "reductions",
        "statements",
        "proofs",
        "data",
        "content/open_review.json",
        "content/community_review.json",
    ]
    # Seconds between requests to the site; bounds the load of a full catalogue snapshot.
    request_spacing: float = 1.2
    catalogue_page_size: int = 200

    # Names and kinds of every declaration of the Lean mathematical library, published with its documentation.
    library_index_url: str = (
        "https://leanprover-community.github.io/mathlib4_docs/declarations/declaration-data.bmp"
    )

    # Models. Both were chosen by measurement on this corpus; "hash" selects a dependency-free stand-in.
    embedder_model: str = "Qwen/Qwen3-Embedding-4B"
    embedder_query_template: str = "Instruct: {instruction}\nQuery:"
    embedder_document_prefix: str = ""
    embedder_max_tokens: int = 768
    embedder_batch_size: int = 16
    # Folder of an adapter made by `opo tune`; empty uses the embedding model as published.
    embedder_adapter: str = ""
    reranker_model: str = "Qwen/Qwen3-Reranker-4B"
    # Systems whose own chance of delivering a proof is shown beside the overall forecast, as a
    # comma-separated list of names the way submitters write them. Empty shows the overall forecast only.
    focus_systems: str = ""
    reranker_max_tokens: int = 1024
    reranker_batch_size: int = 8

    api_host: str = "127.0.0.1"
    api_port: int = 8600

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def pulls_dir(self) -> Path:
        return self.data_dir / "pulls"

    @property
    def mirror_dir(self) -> Path:
        return self.data_dir / "mirror"

    @property
    def warehouse_path(self) -> Path:
        return self.data_dir / "warehouse.duckdb"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def focus(self) -> list[str]:
        return [name.strip() for name in self.focus_systems.split(",") if name.strip()]

    @property
    def attempts_path(self) -> Path:
        """The owner's log of attempts, including those that ended with nothing submitted."""
        return self.data_dir / "attempts.csv"

    @property
    def forecasts_dir(self) -> Path:
        return self.data_dir / "forecasts"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.snapshots_dir, self.index_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
