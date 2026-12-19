from functools import lru_cache
from urllib.parse import urlparse

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Fotoğraflar ve sorular yalnızca bu hostlardaki Ollama'ya gider (her şey yerel).
LOCAL_OLLAMA_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "ollama"})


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
    whisper_model: str = "medium"
    whisper_language: str = "tr"
    whisper_device: str = "auto"  # auto, cuda veya cpu
    whisper_compute_type: str = "auto"  # auto, int8_float16, float16 veya int8
    whisper_download_root: str = "/root/.cache/whisper"  # Kalıcı models biriminde.
    whisper_beam_size: int = 5
    whisper_timeout: float = 120.0  # API'nin ses sonucunu bekleme süresi (saniye).
    detector_weights: str = "yoloe-26s-seg.pt"
    embed_model: str = "facebook/dinov2-small"
    embed_dim: int = 384
    depth_model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    # pgvector cosine distance; altı "aynı eşya" sayılır.
    match_threshold: float = 0.35
    detect_conf: float = 0.2
    # YOLOE girdi boyutu. 640'ta cüzdan/kumanda gibi küçük eşyalar kayboluyor; 1280 bizim fotoğraflarda belirgin daha iyi.
    detect_imgsz: int = 1280
    # Çıkarım öncesi uzun kenar sınırı (0 = kapalı). YOLOE 1280, Depth Anything 518 çalışır; 4K/48 MP fotoğraflarda
    # retina_masks=True maskeleri 8000×6000'e geri büyütüp ~900 MB RAM ve 40 sn CPU harcıyordu. 2048 px sınırı
    # mevcut ornek/masalar/test1 fotoğraflarına dokunmaz (en büyüğü 2000 px), dev fotoğrafları ~5x hızlandırır.
    # 1600 denendi: masalar'daki 1920 px fotoğrafları da küçültüp çift yeniden örneklemeyle eşikteki iki tespiti
    # kaybettirdi (27/32 -> 25/30); hızda 2048'den farkı yok.
    max_image_side: int = 2048
    video_sample_fps: float = 2.0
    video_max_candidates: int = 60
    video_max_frames: int = 10
    video_min_frame_diff: float = 0.08
    video_min_sharpness_ratio: float = 0.35
    video_max_upload_bytes: int = 100 * 1024 * 1024  # 100 MB
    # Eşya olarak kaydedilmez; sadece "destek zinciri" için tespit edilir: masanın arka kenarı bunlarla
    # örtülüyse (laptop duvar dibinde, önünde klavye) masa → klavye → laptop zinciri kurulur.
    support_prompts: list[str] = ["keyboard", "book", "paper", "bottle", "box", "computer mouse", "notebook", "tablet"]
    # Çeldirici istemler: eşyalarla AYNI geçişte tespit edilir ama eşya olarak kaydedilmez ve destek zincirine girmez.
    # YOLOE her kutuya tek sınıf verir; bu sabit/arka plan nesneleri sözlükte olmazsa monitörleri laptop/tablet/
    # telefon, masa lambalarını mikrofon sanıyor. Kullanıcı aynı istemi çapa/eşya olarak kaydettiyse o istem
    # çeldirici sayılmaz (onun tespitini bastırmaz).
    distractor_prompts: list[str] = ["computer monitor", "monitor", "desk lamp", "lamp"]
    unload_models_after_job: bool = True
    # Kayıtlar UTC saklanır; kullanıcıya bu saat diliminde gösterilir.
    timezone: str = "Europe/Istanbul"

    @field_validator("ollama_url")
    @classmethod
    def _ollama_must_be_local(cls, v: str) -> str:
        """Yanlış bir .env ayarı oda fotoğraflarını dış sunucuya göndermesin."""
        parsed = urlparse(v)
        host = parsed.hostname  # küçük harfe çevirir, IPv6 köşeli parantezlerini atar
        if host not in LOCAL_OLLAMA_HOSTS:
            raise ValueError(
                f"OLLAMA_URL yerel olmalı ({', '.join(sorted(LOCAL_OLLAMA_HOSTS))}); verilen host: {host!r}"
            )
        if parsed.scheme not in ("http", "https"):  # ftp://localhost:11434 gibi adresler httpx'te zaten çalışmaz
            raise ValueError(f"OLLAMA_URL http veya https olmalı; verilen şema: {parsed.scheme!r}")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
