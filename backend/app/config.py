from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://visroom:visroom@localhost:5432/visroom"
    redis_url: str = "redis://localhost:6379/0"
    media_dir: str = "./data/media"
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen3:4b-instruct-2507-q4_K_M"
    # Geometri belirsiz kaldığında "masanın üstünde mi?" diye sorulan yerel görsel model (Ollama).
    vlm_model: str = "qwen3-vl:4b-instruct"
    vlm_enabled: bool = True
    detector_weights: str = "yoloe-26s-seg.pt"
    embed_model: str = "facebook/dinov2-small"
    embed_dim: int = 384
    depth_model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    # pgvector cosine distance; altı "aynı eşya" sayılır.
    match_threshold: float = 0.35
    detect_conf: float = 0.2
    # YOLOE girdi boyutu. 640'ta cüzdan/kumanda gibi küçük eşyalar kayboluyor; 1280 bizim fotoğraflarda belirgin daha iyi.
    detect_imgsz: int = 1280
    # Eşya olarak kaydedilmez; sadece "destek zinciri" için tespit edilir: masanın arka kenarı bunlarla
    # örtülüyse (laptop duvar dibinde, önünde klavye) masa → klavye → laptop zinciri kurulur.
    support_prompts: list[str] = ["keyboard", "book", "paper", "bottle", "box", "computer mouse", "notebook", "tablet"]
    unload_models_after_job: bool = True
    # Kayıtlar UTC saklanır; kullanıcıya bu saat diliminde gösterilir.
    timezone: str = "Europe/Istanbul"


@lru_cache
def get_settings() -> Settings:
    return Settings()
