"""Central configuration, read once from environment variables.

Both processes (vectorizer job and search app) share this module so that the
embedding model, dimensions and Cosmos DB names can never drift apart.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str | None = None, required: bool = False) -> str:
    # An empty variable counts as unset, so a blank value falls back to the default.
    value = os.getenv(name) or default
    if required and not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value or ""


@dataclass(frozen=True)
class Settings:
    # Microsoft Foundry (AIServices resource). Example: https://my-foundry.openai.azure.com
    foundry_endpoint: str = field(default_factory=lambda: _env("FOUNDRY_ENDPOINT", required=True).rstrip("/"))
    embedding_deployment: str = field(default_factory=lambda: _env("EMBEDDING_DEPLOYMENT", "text-embedding-3-small"))
    embedding_dimensions: int = field(default_factory=lambda: int(_env("EMBEDDING_DIMENSIONS", "1536")))
    chat_deployment: str = field(default_factory=lambda: _env("CHAT_DEPLOYMENT", "gpt-5.4-mini"))
    # Reasoning models accept "none"/"minimal"/"low"/...; leave empty for non-reasoning models.
    chat_reasoning_effort: str = field(default_factory=lambda: _env("CHAT_REASONING_EFFORT", "low"))
    chat_max_output_tokens: int = field(default_factory=lambda: int(_env("CHAT_MAX_OUTPUT_TOKENS", "600")))

    # Cosmos DB for NoSQL
    cosmos_endpoint: str = field(default_factory=lambda: _env("COSMOS_ENDPOINT", required=True))
    cosmos_database: str = field(default_factory=lambda: _env("COSMOS_DATABASE", "ragdb"))
    cosmos_container: str = field(default_factory=lambda: _env("COSMOS_CONTAINER", "fintech_docs"))
    cosmos_cache_container: str = field(default_factory=lambda: _env("COSMOS_CACHE_CONTAINER", "semantic_cache"))

    # Storage (vectorizer only)
    storage_account_url: str = field(default_factory=lambda: _env("STORAGE_ACCOUNT_URL", ""))
    storage_container: str = field(default_factory=lambda: _env("STORAGE_CONTAINER", "raw-data"))
    source_blob: str = field(default_factory=lambda: _env("SOURCE_BLOB", "fintech/fintech_corpus.json"))

    # Tuning
    embed_batch_size: int = field(default_factory=lambda: int(_env("EMBED_BATCH_SIZE", "64")))
    upsert_concurrency: int = field(default_factory=lambda: int(_env("UPSERT_CONCURRENCY", "16")))
    chunk_tokens: int = field(default_factory=lambda: int(_env("CHUNK_TOKENS", "512")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "64")))
    default_top_k: int = field(default_factory=lambda: int(_env("DEFAULT_TOP_K", "5")))
    min_similarity: float = field(default_factory=lambda: float(_env("MIN_SIMILARITY", "0.30")))
    cache_similarity: float = field(default_factory=lambda: float(_env("CACHE_SIMILARITY", "0.95")))
    cache_enabled: bool = field(default_factory=lambda: _env("CACHE_ENABLED", "true").lower() == "true")

    @property
    def openai_base_url(self) -> str:
        # Azure OpenAI v1 API: no api-version parameter needed.
        return f"{self.foundry_endpoint}/openai/v1/"


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
