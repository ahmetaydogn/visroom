"""8 GB VRAM koruması: worker (YOLOE/Depth/DINOv2) ile api (/ask → Ollama) GPU'yu aynı anda kullanmasın.

- `gpu_lock()`: Redis üzerinde tek bir kilit (`visroom:gpu_lock`). Boştayken alınması ~1-2 ms.
  Redis'e ulaşılamazsa (geliştirme, test, geçici kesinti) uyarı loglanır ve kilitsiz devam edilir.
- `unload_ollama_if_loaded()`: worker GPU işine başlamadan önce Ollama'da VRAM'de duran model var mı bakar
  (`/api/ps`, ~2 ms). Yalnızca varsa `keep_alive: 0` ile boşaltır; yoksa hiçbir ek istek atmaz.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

import httpx
from redis import Redis
from redis.exceptions import RedisError

from .config import get_settings

LOCK_NAME = "visroom:gpu_lock"
OLLAMA_PS_TIMEOUT = 3  # sn: Ollama yerel, /api/ps anında döner
OLLAMA_UNLOAD_TIMEOUT = 30  # sn: boşaltma isteği modeli VRAM'den atınca döner

log = logging.getLogger("visroom.gpulock")


@contextmanager
def gpu_lock(timeout: int = 600, blocking_timeout: int = 180, client=None) -> Iterator[None]:
    """GPU'yu kullanan kodu sarar. `timeout`: sahibi çökse bile kilit bu kadar saniye sonra kendiliğinden düşer.
    `blocking_timeout`: kilit için en çok bu kadar beklenir; dolarsa uyarıyla kilitsiz devam edilir
    (soruyu/işi tamamen düşürmektense OOM riskini almak daha az kötü; kilit sahibi zaten `timeout` ile sınırlı)."""
    lock = None
    owned_client = client is None  # kendi açtığımız istemciyi kapatırız (api uzun yaşar, bağlantı sızmasın)
    try:
        if owned_client:
            client = Redis.from_url(get_settings().redis_url, socket_connect_timeout=2, socket_timeout=5)
        lock = client.lock(LOCK_NAME, timeout=timeout, blocking_timeout=blocking_timeout)
        if not lock.acquire():
            log.warning("GPU kilidi %s sn içinde alınamadı; kilitsiz devam ediliyor", blocking_timeout)
            lock = None
    except RedisError as e:
        log.warning("GPU kilidi için Redis'e ulaşılamadı (%s); kilitsiz devam ediliyor", e.__class__.__name__)
        lock = None
    try:
        yield
    finally:
        if lock is not None:
            try:
                lock.release()
            except RedisError as e:  # LockError da RedisError: kilidin süresi dolmuş olabilir
                log.warning("GPU kilidi bırakılamadı (%s)", e.__class__.__name__)
        if owned_client and client is not None:
            try:
                client.close()
            except RedisError as e:
                log.warning("Redis istemcisi kapatılamadı (%s)", e.__class__.__name__)


def unload_ollama_if_loaded(ollama_url: str, http_client=None) -> list[str]:
    """Ollama'da VRAM'de yüklü model varsa boşalt, boşaltılanların adlarını döndür.
    Yüklü model yoksa tek bir GET dışında istek atılmaz. Ollama'ya ulaşılamazsa `[]` (iş yine sürer)."""
    http = http_client or httpx
    try:
        r = http.get(f"{ollama_url}/api/ps", timeout=OLLAMA_PS_TIMEOUT)
        r.raise_for_status()
        names = [m["name"] for m in (r.json().get("models") or [])]
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as e:
        log.warning("Ollama /api/ps okunamadı (%s); boşaltma atlandı", e.__class__.__name__)
        return []
    unloaded: list[str] = []
    for name in names:
        try:
            r = http.post(
                f"{ollama_url}/api/generate",
                json={"model": name, "prompt": "", "keep_alive": 0},
                timeout=OLLAMA_UNLOAD_TIMEOUT,
            )
            r.raise_for_status()
            unloaded.append(name)
        except httpx.HTTPError as e:
            log.warning("Ollama modeli %s boşaltılamadı (%s)", name, e.__class__.__name__)
    if unloaded:
        log.warning("GPU işi öncesi Ollama modelleri VRAM'den boşaltıldı: %s", ", ".join(unloaded))
    return unloaded
