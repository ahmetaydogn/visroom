"""İş kuyruğu. API görüntüyü kaydedip işi kuyruğa atar, GPU worker sırayla işler."""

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
