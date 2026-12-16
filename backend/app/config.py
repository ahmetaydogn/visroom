from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://visroom:visroom@localhost:5432/visroom"
    redis_url: str = "redis://localhost:6379/0"
    media_dir: str = "./data/media"
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen3:4b"
    detector_weights: str = "yoloe-26s-seg.pt"
    embed_model: str = "facebook/dinov2-small"
    embed_dim: int = 384
    depth_model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    # pgvector cosine distance; altı "aynı eşya" sayılır.
    match_threshold: float = 0.35
    detect_conf: float = 0.2
    unload_models_after_job: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
