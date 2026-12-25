"""API'nin kaydettiği görüntü ve ses dosyalarını tek GPU worker sırayla işler."""

import logging
import time

from redis import Redis
from rq import Queue
from rq.exceptions import InvalidJobOperation, NoSuchJobError
from sqlalchemy import text
from sqlalchemy.orm import Session

from .config import get_settings

QUEUE_NAME = "visroom"
# Kullanıcı sesli sorusunun başında bekler. Worker bu kuyruğu önce boşaltır (docker-compose.yml: "voice visroom").
VOICE_QUEUE = "voice"
OBSERVATION_JOB_TIMEOUT = 900  # sn

log = logging.getLogger("visroom.jobs")


class QueueUnavailableError(RuntimeError):
    """İş kuyruktan kayboldu: Redis yeniden başlamış veya kaydın süresi dolmuş olabilir."""


def _connect() -> Redis:
    # Süre sınırı olmadan yanıt vermeyen bir Redis isteği (ve kullanıcıyı) sonsuza kadar bekletirdi.
    return Redis.from_url(get_settings().redis_url, socket_connect_timeout=2, socket_timeout=5)


def queue() -> Queue:
    return Queue(QUEUE_NAME, connection=_connect())


def enqueue_observation(observation_id: int) -> None:
    queue().enqueue(
        "app.worker.pipeline.process_observation", observation_id, job_timeout=OBSERVATION_JOB_TIMEOUT,
    )


def enqueue_reference(reference_id: int) -> None:
    queue().enqueue("app.worker.pipeline.embed_reference", reference_id, job_timeout=300)


def enqueue_references(reference_ids: list[int]) -> None:
    ids = list(reference_ids)
    if not ids:
        return
    queue().enqueue("app.worker.pipeline.embed_references", ids, job_timeout=300 + 30 * len(ids))


def enqueue_discovery(draft_id: str) -> None:
    queue().enqueue("app.worker.discovery.discover_room", draft_id, job_timeout=600)


def setup_barrier(session: Session, key: int | None) -> None:
    """API kuyruğa yazmadan önce alır. Worker aynı kilitte commit veya rollback'i bekler."""
    if key is not None and session.get_bind().dialect.name == "postgresql":
        session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": key})


def enqueue_setup(reference_ids: list[int], observation_ids: list[int], key: int):
    """Tek Redis işlemiyle önce referansları tek işte, sonra gözlemleri sıraya koy."""
    ids = list(reference_ids)
    if not ids and not observation_ids:
        return []
    q = queue()
    batch = []
    if ids:
        batch.append(
            q.prepare_data("app.worker.pipeline.embed_references", args=(ids, key), timeout=300 + 30 * len(ids))
        )
    batch.extend(
        q.prepare_data("app.worker.pipeline.process_observation", args=(obs, key), timeout=OBSERVATION_JOB_TIMEOUT)
        for obs in observation_ids
    )
    return q.enqueue_many(batch)


def cancel_job(job) -> None:
    """Kuyruktan çıkarma hatası, çağıranın asıl hatasını gölgelemesin."""
    try:
        job.cancel()
    except Exception as e:
        log.warning("Kuyruk işi iptal edilemedi (%s)", type(e).__name__)


def run_transcription(
    audio_path: str, timeout: float | None = None, poll_interval: float = 0.2, initial_prompt: str | None = None,
) -> str:
    """Yerel dosyanın yolunu ve ad ipucunu öncelikli ses kuyruğuna gönder, yazıya dökülmesini bekle."""
    timeout = get_settings().whisper_timeout if timeout is None else timeout
    conn = _connect()
    try:
        job = Queue(VOICE_QUEUE, connection=conn).enqueue(
            "app.worker.speech.transcribe_audio", audio_path, initial_prompt,
            job_timeout=300, result_ttl=120, failure_ttl=120,
        )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job.refresh()
            if job.is_finished:
                result = job.return_value()
                return result if isinstance(result, str) else ""
            if job.is_failed:
                raise RuntimeError("ses yazıya dökülemedi")
            time.sleep(min(poll_interval, max(0, deadline - time.monotonic())))
        cancel_job(job)
        raise TimeoutError("ses işleme zaman aşımına uğradı")
    except (NoSuchJobError, InvalidJobOperation):  # ikincisi: kayıt, durumu okunurken silindi
        raise QueueUnavailableError("ses işi kuyrukta bulunamadı") from None
    finally:
        conn.close()
