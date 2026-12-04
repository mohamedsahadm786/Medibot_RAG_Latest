from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = "postgresql+asyncpg://medibot:medibot@localhost:5433/medibot_v2"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # OpenAI (or OpenRouter: an sk-or-... key switches the base URL automatically)
    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model_primary: str = "gpt-4o"
    openai_model_aux: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Pinecone
    pinecone_api_key: str = ""
    pinecone_index_name: str = "medibot-v2"
    pinecone_namespace: str = "medibot"

    # LangSmith
    langchain_tracing_v2: bool = True
    langchain_api_key: str = ""
    langchain_project: str = "medibot-v2"

    # App
    app_env: str = "development"
    rate_limit_per_minute: int = 10
    semantic_cache_threshold: float = 0.95
    max_crag_retries: int = 1
    memory_window: int = 3


    # ── LLM provider helpers ──────────────────────────────────────────────────
    @property
    def uses_openrouter(self) -> bool:
        return (
            "openrouter.ai" in self.openai_base_url
            or self.openai_api_key.strip().startswith("sk-or-")
        )

    @property
    def llm_base_url(self) -> str | None:
        """None = api.openai.com; OpenRouter keys get OpenRouter's endpoint."""
        if self.openai_base_url:
            return self.openai_base_url.rstrip("/")
        if self.uses_openrouter:
            return "https://openrouter.ai/api/v1"
        return None

    def _provider_model(self, name: str) -> str:
        # OpenRouter model ids are "<vendor>/<model>", e.g. openai/gpt-4o
        if self.uses_openrouter and "/" not in name:
            return f"openai/{name}"
        return name

    @property
    def primary_model(self) -> str:
        return self._provider_model(self.openai_model_primary)

    @property
    def aux_model(self) -> str:
        return self._provider_model(self.openai_model_aux)

    @property
    def embedding_model(self) -> str:
        return self._provider_model(self.openai_embedding_model)


settings = Settings()
