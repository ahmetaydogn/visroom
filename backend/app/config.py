from functools import lru_cache
from typing import Literal, Self
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from pydantic import AnyHttpUrl, Field, TypeAdapter, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Ollama her zaman yerel kalır. "ollama" yalnızca Docker'daki Ollama hizmeti içindir.
LOCAL_OLLAMA_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "ollama"})
HTTP_URL = TypeAdapter(AnyHttpUrl)


class Settings(BaseSettings):
    # Model doğrulamasında tüm ayarlar (API anahtarı dahil) hata metnine girmesin.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    database_url: str = "postgresql+psycopg://visroom:visroom@localhost:5432/visroom"
    redis_url: str = "redis://localhost:6379/0"
    media_dir: str = "./data/media"
    media_retention_days: int = Field(default=0, ge=0)
    ollama_url: str = "http://localhost:11434"
    llm_provider: Literal["ollama", "openai_compat"] = "ollama"
    vlm_provider: Literal["ollama", "openai_compat"] = "ollama"
    llm_model: str = "qwen3:4b-instruct-2507-q4_K_M"
    # Geometri belirsiz kaldığında "masanın üstünde mi?" diye sorulan yerel görsel model (Ollama).
    vlm_model: str = "qwen3-vl:4b-instruct"
    # Yükleme ekranındaki "Güçlü yerel model" tuşu açıkken yerel taramada `vlm_model` yerine kullanılır. Boşsa tuş çıkmaz.
    vlm_large_model: str = ""
    vlm_enabled: bool = True
    vlm_missing_items_enabled: bool = False
    vlm_reference_search_enabled: bool = False
    setup_check_enabled: bool = False
    setup_note_enabled: bool = False
    twin_anchors_enabled: bool = False
    surface_check_enabled: bool = False
    # Ana bulut hizmeti yanıt vermezse taramanın tamamını `vlm_model` ile bu bilgisayarda yap.
    vlm_local_fallback_enabled: bool = False
    # Bir gözlemdeki tüm VLM çağrılarının (konum, kitap sırtı ve iki eşya araması) ortak süresi (sn). Dolunca kalan
    # çağrılar atlanır: iş süresi sınırı (900 sn) aşılıp hazır sonuçlar kaybolmasın. 0 bütün VLM çağrılarını atlar.
    vlm_budget_seconds: float = Field(default=300.0, ge=0.0)
    cloud_api_base_url: str = "https://openrouter.ai/api/v1"
    cloud_api_key: str = Field(default="", repr=False, exclude=True)
    cloud_llm_model: str = "deepseek/deepseek-v4.1-flash-1214"
    cloud_vlm_model: str = "deepseek/deepseek-v4.1-flash-1214"
    item_vlm_model: str = ""
    item_vlm_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: str = Field(default="", repr=False, exclude=True)
    cloud_reasoning_effort: Literal["", "none", "low", "medium", "high"] = "none"
    cloud_http_referer: str = ""
    cloud_app_title: str = "Visroom"
    whisper_model: str = "medium"
    whisper_language: str = "tr"
    whisper_device: str = "auto"  # auto, cuda veya cpu
    whisper_compute_type: str = "auto"  # auto, int8_float16, float16 veya int8
    whisper_download_root: str = "/root/.cache/whisper"  # Kalıcı models biriminde.
    whisper_beam_size: int = 5
    whisper_timeout: float = 120.0  # API'nin ses sonucunu bekleme süresi (saniye).
    detector_weights: str = "yoloe-26s-seg.pt"
    # H2+ takviyeleri bağımsızdır. Boş ağırlık yolu ilgili dedektörü kapatır.
    notebook_specialist_weights: str = ""
    notebook_specialist_conf: float = Field(default=0.25, gt=0.0, le=1.0)
    weak_openvocab_weights: str = ""
    weak_openvocab_conf: float = Field(default=0.50, gt=0.0, le=1.0)
    weak_openvocab_context_prompts: list[str] = ["desk", "laptop", "bottle", "cup", "computer mouse", "pen", "book"]
    embed_model: str = "facebook/dinov2-small"
    embed_dim: int = 384
    depth_model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    # pgvector cosine distance; altı "aynı eşya" sayılır.
    match_threshold: float = 0.35
    # Taramada bulunamayan referanslı eşyayı fotoğrafıyla ara. Yerel modellerle çalışır, buluta istek göndermez.
    photo_search_enabled: bool = True
    # Rafta hâlâ bulunamayan kayıtlı kitabı PaddleOCR ile ara. İşlemcide ve tamamen yerel çalışır.
    book_ocr_enabled: bool = True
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
    video_max_missing_vlm_frames: int = 5
    video_min_frame_diff: float = 0.08
    video_min_sharpness_ratio: float = 0.35
    video_max_upload_bytes: int = 100 * 1024 * 1024  # 100 MB
    video_delete_raw_after_process: bool = False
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

    @property
    def specialists_enabled(self) -> bool:
        return bool(self.notebook_specialist_weights or self.weak_openvocab_weights)

    @property
    def reference_search_active(self) -> bool:
        """Bulutta veya yerel modelde çalışır. Yerelde `VLM_MODEL=qwen3-vl:8b-instruct` önerilir."""
        return self.vlm_reference_search_enabled and self.vlm_budget_seconds > 0

    @property
    def setup_check_active(self) -> bool:
        return self.setup_check_enabled and self.vlm_provider == "openai_compat"

    @property
    def setup_note_active(self) -> bool:
        return self.setup_note_enabled and self.vlm_provider == "openai_compat"

    @property
    def twin_anchors_active(self) -> bool:
        """Bulutta veya yerel modelde çalışır."""
        return self.twin_anchors_enabled

    @property
    def local_fallback_active(self) -> bool:
        return self.vlm_local_fallback_enabled and self.vlm_provider == "openai_compat"

    @property
    def large_model_available(self) -> bool:
        """Tuş yalnızca taramanın yerelde yapılabildiği düzende anlamlıdır."""
        return bool(self.vlm_large_model.strip()) and (self.vlm_provider == "ollama" or self.local_fallback_active)

    @property
    def surface_check_active(self) -> bool:
        """Zemin ve duvar rafı sorusu, konum doğrulamasının devamıdır. Yerel modelle de çalışır."""
        return self.surface_check_enabled and self.vlm_enabled and self.vlm_budget_seconds > 0

    @property
    def item_vlm_enabled(self) -> bool:
        return self.vlm_provider == "openai_compat" and bool(self.item_vlm_model.strip())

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

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, v: str) -> str:
        """Yanlış ad ilk soruda veya fotoğrafta değil, açılışta anlaşılsın."""
        try:
            ZoneInfo(v)
        except (KeyError, OSError, ValueError):  # ZoneInfoNotFoundError bir KeyError'dır
            raise ValueError(f"TIMEZONE geçerli bir saat dilimi olmalı (ör. Europe/Istanbul); verilen: {v!r}") from None
        return v

    @field_validator("cloud_http_referer")
    @classmethod
    def _validate_referer(cls, v: str) -> str:
        """Satır sonu başka bir HTTP başlığı ekleyebilir. ASCII dışı karakter gönderim anında hata verir."""
        if not v.isascii() or not v.isprintable():
            raise ValueError("CLOUD_HTTP_REFERER yalnızca yazdırılabilir ASCII karakterler içermeli")
        return v

    @field_validator("cloud_api_base_url", "item_vlm_base_url")
    @classmethod
    def _validate_cloud_url(cls, v: str, info: ValidationInfo) -> str:
        name = info.field_name.upper()
        try:
            url = HTTP_URL.validate_python(v, strict=True)
        except ValueError:
            raise ValueError(f"{name} geçerli bir HTTP veya HTTPS adresi olmalı") from None
        if not url.host or not url.host.strip(".") or url.port == 0:
            raise ValueError(f"{name} geçerli bir sunucu ve port içermeli")
        if url.username or url.password or url.query is not None or url.fragment is not None:
            raise ValueError(f"{name} kullanıcı bilgisi, sorgu veya parça içermemeli")
        # Normalleştirme öncesi kontrol et. Örneğin Pydantic 127.1 adresini 127.0.0.1 yapar.
        if url.scheme == "http" and urlparse(v).hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError(f"{name} için dış sunucularda HTTPS zorunludur")
        return v

    @model_validator(mode="after")
    def _validate_cloud_settings(self) -> Self:
        if "openai_compat" in (self.llm_provider, self.vlm_provider) and not self.cloud_api_key.strip():
            raise ValueError("Bulut sağlayıcısı seçildiğinde CLOUD_API_KEY boş olamaz")
        if self.llm_provider == "openai_compat" and not self.cloud_llm_model.strip():
            raise ValueError("LLM_PROVIDER=openai_compat iken CLOUD_LLM_MODEL boş olamaz")
        if self.vlm_provider == "openai_compat" and not self.cloud_vlm_model.strip():
            raise ValueError("VLM_PROVIDER=openai_compat iken CLOUD_VLM_MODEL boş olamaz")
        if self.item_vlm_model.strip() and not self.openrouter_api_key.strip():
            raise ValueError("ITEM_VLM_MODEL doluyken OPENROUTER_API_KEY boş olamaz")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
