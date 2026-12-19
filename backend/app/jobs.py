"""API'nin kaydettiği görüntü ve ses dosyalarını tek GPU worker sırayla işler."""

import time

from redis import Redis
from rq import Queue

from .config import get_settings

QUEUE_NAME = "visroom"


def queue() -> Queue:
    return Queue(QUEUE_NAME, connection=Redis.from_url(get_settings().redis_url))


def enqueue_observation(observation_id: int) -> None:
    queue().enqueue("app.worker.pipeline.process_observation", observation_id, job_timeout=600)


def enqueue_reference(reference_id: int) -> None:
    queue().enqueue("app.worker.pipeline.embed_reference", reference_id, job_timeout=300)


def run_transcription(
    audio_path: str, timeout: float | None = None, poll_interval: float = 0.2, initial_prompt: str | None = None,
) -> str:
    """Yerel dosyanın yolunu ve ad ipucunu kuyruğa gönder, yazıya dökülmesini bekle."""
    settings = get_settings()
    timeout = settings.whisper_timeout if timeout is None else timeout
    conn = Redis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=5)
    try:
        job = Queue(QUEUE_NAME, connection=conn).enqueue(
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
        raise TimeoutError("ses işleme zaman aşımına uğradı")
    finally:
        conn.close()
