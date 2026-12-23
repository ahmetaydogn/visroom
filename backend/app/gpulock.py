"""8 GB VRAM koruması: worker (YOLOE/Depth/DINOv2) ile api (/ask → Ollama) GPU'yu aynı anda kullanmasın.

- `gpu_lock()`: Redis üzerinde tek bir kilit (`visroom:gpu_lock`). Boştayken alınması ~1-2 ms.
  Redis'e ulaşılamazsa (geliştirme, test, geçici kesinti) uyarı loglanır ve kilitsiz devam edilir.
  Kilit doluyken `required=True` isteyen çağıran `GpuBusyError` alır, dolu GPU'ya ikinci bir model yüklemez.
- `unload_ollama_if_loaded()`: worker GPU işine başlamadan önce Ollama'da VRAM'de duran model var mı bakar
  (`/api/ps`, ~2 ms). Yalnızca varsa `keep_alive: 0` ile boşaltır ve gerçekten düştüğünü doğrular; yoksa hiçbir
  ek istek atmaz.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import httpx
from redis import Redis
from redis.exceptions import RedisError

from .config import get_settings

LOCK_NAME = "visroom:gpu_lock"
OLLAMA_PS_TIMEOUT = 3  # sn: Ollama yerel, /api/ps anında döner
OLLAMA_UNLOAD_TIMEOUT = 30  # sn: boşaltma isteği modeli VRAM'den atınca döner
_PS_ERRORS = (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError)

log = logging.getLogger("visroom.gpulock")


class GpuBusyError(RuntimeError):
    """GPU başka bir işte: kilit istenen süre içinde alınamadı."""


def _renew_lock(lock, timeout: float, interval: float, stop: threading.Event) -> None:
    """İş sürdükçe kilidin süresini baştan başlat. Hata olursa yalnızca yenileme durur, asıl iş devam eder."""
    while not stop.wait(interval):
        try:
            lock.extend(timeout, replace_ttl=True)
        except (RedisError, TypeError, AttributeError) as e:  # LockError da RedisError: kilit artık bizim olmayabilir
            log.warning("GPU kilidinin süresi yenilenemedi (%s); yenileme durduruldu", e.__class__.__name__)
            return


@contextmanager
def gpu_lock(
    timeout: int = 600, blocking_timeout: float = 180, client=None, *,
    required: bool = False, wait_timeout: float | None = None, renew_interval: float | None = None,
) -> Iterator[None]:
    """GPU'yu kullanan kodu sarar. `timeout`: sahibi çökse bile kilit bu kadar saniye sonra kendiliğinden düşer.
    İş bundan uzun sürerse arka plandaki iş parçacığı süreyi `renew_interval` (varsayılan `timeout / 3`) arayla yeniler.
    `wait_timeout` (verilmezse `blocking_timeout`): kilit için en çok bu kadar beklenir. Dolarsa `required=True` iken
    `GpuBusyError` fırlatılır, aksi halde uyarıyla kilitsiz devam edilir (işi tamamen düşürmektense OOM riskini almak
    daha az kötü). Redis'e ulaşılamazsa iki durumda da uyarıyla kilitsiz devam edilir."""
    wait = blocking_timeout if wait_timeout is None else wait_timeout
    interval = max(1.0, timeout / 3.0) if renew_interval is None else renew_interval
    owned_client = client is None  # kendi açtığımız istemciyi kapatırız (api uzun yaşar, bağlantı sızmasın)
    lock = renewer = None
    stop = threading.Event()
    try:
        try:
            if owned_client:
                client = Redis.from_url(get_settings().redis_url, socket_connect_timeout=2, socket_timeout=5)
            # thread_local=False: jeton iş parçacığına özel kalırsa yenileme iş parçacığı kilidi "alınmamış" görür.
            candidate = client.lock(LOCK_NAME, timeout=timeout, blocking_timeout=wait, thread_local=False)
            acquired = candidate.acquire()
        except RedisError as e:
            log.warning("GPU kilidi için Redis'e ulaşılamadı (%s); kilitsiz devam ediliyor", e.__class__.__name__)
        else:
            if acquired:
                lock = candidate
            elif required:
                raise GpuBusyError(f"GPU kilidi {wait:g} sn içinde alınamadı")
            else:
                log.warning("GPU kilidi %s sn içinde alınamadı; kilitsiz devam ediliyor", wait)
        if lock is not None and callable(getattr(lock, "extend", None)):
            renewer = threading.Thread(
                target=_renew_lock, args=(lock, timeout, interval, stop), name="gpu-kilidi-yenileme", daemon=True,
            )
            renewer.start()
        yield
    finally:
        if renewer is not None:  # bırakılan kilit yeniden uzatılmaya çalışılmasın
            stop.set()
            renewer.join(timeout=2.0)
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


def _loaded_models(http, ollama_url: str) -> list[str]:
    r = http.get(f"{ollama_url}/api/ps", timeout=OLLAMA_PS_TIMEOUT)
    r.raise_for_status()
    return [m["name"] for m in (r.json().get("models") or [])]


def _wait_until_unloaded(http, ollama_url: str, names: list[str], poll_timeout: float, poll_interval: float) -> None:
    """Boşaltılan modeller `/api/ps` listesinden düşene kadar en çok `poll_timeout` saniye bekle."""
    deadline = time.monotonic() + poll_timeout
    while True:
        try:
            loaded = _loaded_models(http, ollama_url)
        except _PS_ERRORS as e:
            log.warning("Ollama modellerinin boşaldığı doğrulanamadı (%s)", e.__class__.__name__)
            return
        remaining = [name for name in names if name in loaded]
        if not remaining:
            return
        left = deadline - time.monotonic()
        if left <= 0:
            log.warning("Ollama modelleri %s sn sonra hâlâ VRAM'de görünüyor: %s", poll_timeout, ", ".join(remaining))
            return
        time.sleep(min(poll_interval, left))


def _unload_loaded_models(http, ollama_url: str, poll_timeout: float, poll_interval: float) -> list[str]:
    try:
        names = _loaded_models(http, ollama_url)
    except _PS_ERRORS as e:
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
        _wait_until_unloaded(http, ollama_url, unloaded, poll_timeout, poll_interval)
    return unloaded


def unload_ollama_if_loaded(
    ollama_url: str, http_client=None, *, poll_timeout: float = 10.0, poll_interval: float = 0.25,
) -> list[str]:
    """Ollama'da VRAM'de yüklü model varsa boşalt, düştüğünü doğrula, boşaltılanların adlarını döndür.
    Yüklü model yoksa tek bir GET dışında istek atılmaz. Ollama'ya ulaşılamazsa `[]` (iş yine sürer)."""
    if http_client is not None:
        return _unload_loaded_models(http_client, ollama_url, poll_timeout, poll_interval)
    # trust_env=False: ortamdaki HTTP_PROXY yerel isteği dışarı yönlendirmesin.
    with httpx.Client(trust_env=False) as http:
        return _unload_loaded_models(http, ollama_url, poll_timeout, poll_interval)
