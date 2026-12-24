"""Yerel ses akışı. Gerçek mikrofon, model, GPU veya Redis gerektirmez."""

import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import httpx
import numpy as np
import pytest
from redis.exceptions import RedisError

from app import jobs, main
from app.config import Settings
from app.db import get_session
from app.models import Anchor, Item, Observation, ObservationSource, Room, Sighting
from app.worker import speech


@pytest.mark.parametrize("device,compute_type,available,expected", [
    ("auto", "auto", True, ("cuda", "int8_float16")),
    ("auto", "auto", False, ("cpu", "int8")),
    ("cuda", "auto", False, ("cuda", "int8_float16")),
    ("cpu", "auto", True, ("cpu", "int8")),
    ("auto", "float16", True, ("cuda", "float16")),
    ("cuda", "int8", False, ("cuda", "int8")),
])
def test_resolve_whisper_runtime(device, compute_type, available, expected):
    assert speech.resolve_whisper_runtime(device, compute_type, available) == expected


def test_cuda_available_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert not speech._cuda_available()


def test_preload_cuda_libs_linux(monkeypatch, tmp_path):
    for name in ("cublas", "cudnn"):
        lib = tmp_path / name / "lib"
        lib.mkdir(parents=True)
        (lib / f"lib{name}.so.9").touch()
        (lib / "other.so").touch()
    monkeypatch.setattr(speech, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(speech, "import_module", lambda name: SimpleNamespace(__path__=[tmp_path / name.split(".")[1]]))
    load = Mock(side_effect=[OSError(), None])
    monkeypatch.setattr(speech.ctypes, "CDLL", load)
    speech._preload_cuda_libs()
    assert {Path(c.args[0]).name for c in load.call_args_list} == {"libcublas.so.9", "libcudnn.so.9"}
    assert all(c.kwargs["mode"] == speech.ctypes.RTLD_GLOBAL for c in load.call_args_list)


def test_decode_audio_pcm(monkeypatch):
    samples = np.array([-1, -0.25, 0, 0.75], dtype=np.float32)
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=samples.tobytes()))
    monkeypatch.setattr(speech.subprocess, "run", run)
    audio = speech._decode_audio("ses kaydı.webm")
    run.assert_called_once_with(
        ["ffmpeg", "-nostdin", "-threads", "0", "-i", "ses kaydı.webm",
         "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True, check=False, timeout=speech.DECODE_TIMEOUT,
    )
    assert audio.dtype == np.float32
    np.testing.assert_array_equal(audio, samples)


def test_decode_audio_failure(monkeypatch):
    monkeypatch.setattr(speech.subprocess, "run", Mock(return_value=SimpleNamespace(returncode=1)))
    with pytest.raises(RuntimeError, match="^ses dosyası çözülemedi$"):
        speech._decode_audio("bozuk.wav")


@pytest.mark.parametrize("result", [
    SimpleNamespace(returncode=0, stdout=b""),
    SimpleNamespace(returncode=187, stderr=b"0x00 at pos 36 invalid as first byte of an EBML number"),  # yalnızca başlık
])
def test_transcribe_empty_audio_skips_gpu_and_model(monkeypatch, tmp_path, result):
    path = tmp_path / "boş.wav"
    path.touch()
    monkeypatch.setattr(speech.subprocess, "run", Mock(return_value=result))
    lock = Mock()
    monkeypatch.setattr(speech, "gpu_lock", lock)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    assert speech.transcribe_audio(str(path)) == ""
    lock.assert_not_called()


@pytest.fixture
def worker(tmp_path, monkeypatch):
    audio = tmp_path / "ses.wav"
    audio.write_bytes(b"ses")
    settings = Settings(_env_file=None, whisper_download_root=str(tmp_path / "cache" / "whisper"))
    events = []

    @contextmanager
    def lock():
        events.append("lock")
        try:
            yield
        finally:
            events.append("unlock")

    def segments():
        events.append("segments")
        for text in [" Termosum ", " ", " nerede?\n"]:
            yield SimpleNamespace(text=text)

    def load(name, *, device, compute_type, download_root, local_files_only):
        assert name == "medium" and local_files_only is True
        assert download_root == settings.whisper_download_root and Path(download_root).is_dir()
        events.append((device, compute_type))
        return model

    model = Mock()
    model.transcribe.return_value = (segments(), None)
    monkeypatch.setattr(speech, "_decode_audio", Mock(return_value=np.array([0.25, -0.5], dtype=np.float32)))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=load))
    monkeypatch.setattr(speech, "get_settings", lambda: settings)
    monkeypatch.setattr(speech, "gpu_lock", lock)
    monkeypatch.setattr(speech, "_cuda_available", lambda: True)
    monkeypatch.setattr(speech, "unload_ollama_if_loaded", lambda url: events.append(("unload", url)))
    monkeypatch.setattr(speech, "_preload_cuda_libs", lambda: events.append("preload"))
    monkeypatch.setattr(speech, "gc", SimpleNamespace(collect=lambda: events.append("gc")))
    monkeypatch.setattr(speech, "_free_cuda", lambda: events.append("free"))
    return str(audio), settings, model, events


@pytest.mark.parametrize("prompt", [None, "", "termos, Nutuk, kitaplık"])
def test_transcribe_cuda_under_lock(worker, prompt):
    path, settings, model, events = worker
    assert speech.transcribe_audio(path, initial_prompt=prompt) == "Termosum nerede?"
    speech._decode_audio.assert_called_once_with(path)
    model.transcribe.assert_called_once_with(
        speech._decode_audio.return_value, language="tr", beam_size=5, vad_filter=True,
        condition_on_previous_text=False, initial_prompt=prompt or None,
    )
    assert events == [
        "lock", ("unload", settings.ollama_url), "preload", ("cuda", "int8_float16"),
        "segments", "gc", "free", "unlock",
    ]


@pytest.mark.parametrize("error", [OSError(), ValueError()])
def test_transcribe_downloads_only_on_cache_miss(worker, monkeypatch, error):
    path, settings, model, _ = worker
    load = Mock(side_effect=[error, model])
    monkeypatch.setattr(sys.modules["faster_whisper"], "WhisperModel", load)
    assert speech.transcribe_audio(path) == "Termosum nerede?"
    options = dict(device="cuda", compute_type="int8_float16", download_root=settings.whisper_download_root)
    assert load.call_args_list == [
        call("medium", local_files_only=True, **options),
        call("medium", local_files_only=False, **options),
    ]


def test_transcribe_cuda_load_error_uses_cached_cpu_model(worker, monkeypatch):
    path, settings, model, events = worker
    load = Mock(side_effect=[RuntimeError("CUDA"), model])
    monkeypatch.setattr(sys.modules["faster_whisper"], "WhisperModel", load)
    assert speech.transcribe_audio(path, "Nutuk") == "Termosum nerede?"
    root = settings.whisper_download_root
    assert load.call_args_list == [
        call("medium", device="cuda", compute_type="int8_float16", download_root=root, local_files_only=True),
        call("medium", device="cpu", compute_type="int8", download_root=root, local_files_only=True),
    ]
    assert events[3:] == ["gc", "free", "segments", "gc", "free", "unlock"]
    assert model.transcribe.call_args.kwargs["initial_prompt"] == "Nutuk"


def test_transcribe_cuda_failure_releases_before_cpu(worker, caplog):
    path, _, model, events = worker
    model.transcribe.side_effect = [RuntimeError("CUDA"), model.transcribe.return_value]
    assert speech.transcribe_audio(path) == "Termosum nerede?"
    speech._decode_audio.assert_called_once_with(path)
    assert events[3:] == [
        ("cuda", "int8_float16"), "gc", "free", ("cpu", "int8"), "segments", "gc", "free", "unlock",
    ]
    assert "CPU" in caplog.text


def test_transcribe_cpu_skips_ollama(worker, monkeypatch):
    path, _, _, events = worker
    monkeypatch.setattr(speech, "_cuda_available", lambda: False)
    assert speech.transcribe_audio(path) == "Termosum nerede?"
    assert events == [("cpu", "int8"), "segments", "gc", "free"]


def test_transcribe_explicit_cuda_failure_no_retry(worker):
    path, settings, model, events = worker
    settings.whisper_device = "cuda"
    model.transcribe.side_effect = RuntimeError("CUDA")
    with pytest.raises(RuntimeError, match="CUDA"):
        speech.transcribe_audio(path)
    assert model.transcribe.call_count == 1
    assert events[-3:] == ["gc", "free", "unlock"]


def test_transcribe_model_load_failure_cleans_up(worker, monkeypatch):
    path, _, _, events = worker
    monkeypatch.setattr(sys.modules["faster_whisper"], "WhisperModel", Mock(side_effect=ValueError("model")))
    with pytest.raises(ValueError, match="model"):
        speech.transcribe_audio(path)
    assert events[-3:] == ["gc", "free", "unlock"]


def test_transcribe_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        speech.transcribe_audio(str(tmp_path / "yok.wav"))


def segment(*words, silence=0, probability=0):
    return SimpleNamespace(no_speech_prob=silence, avg_logprob=probability, words=[
        SimpleNamespace(start=a, end=b, word=text) for a, b, text in words
    ])


def test_sentences_split_pause_and_punctuation_filter_noise_and_limit_time():
    segments = [
        segment((0, .2, " Bu"), (.2, .5, " benim")),
        segment((1.3, 1.6, " masam."), (1.6, 2, "Saatim?"), (2, 2.2, "Burada!")),
        segment((2.2, 2.5, "Altyazı M.K."), (2.5, 3, "Abone ol!"), (3, 3.2, "İzlediğiniz için teşekkür ederim.")),
        segment((3.2, 4, "Gürültü."), silence=.61, probability=-1.01),
        segment((4, 4.2, "Yatak"), silence=.6, probability=-2),
        segment((5.01, 5.5, "Kalemim"), (5.5, 6, "kırmızı"), silence=.9, probability=-1),
    ]
    rows = speech.sentences_from_words(segments, 5.5)
    assert [(s.start, s.end, s.text) for s in rows] == [
        (0, 1.6, "Bu benim masam."), (1.6, 2, "Saatim?"), (2, 2.2, "Burada!"),
        (4, 4.2, "Yatak"), (5.01, 5.5, "Kalemim"),
    ]
    rows = speech.sentences_from_words([segment((0, 1, "a" * 310 + "."))] * 61, 10)
    assert len(rows) == 60 and all(len(s.text) == 300 for s in rows)


def test_video_words_share_whisper_lock_cpu_fallback_and_release(worker):
    path, _, model, events = worker
    model.transcribe.side_effect = [RuntimeError("CUDA"), (iter([segment((.1, 2, "Masa."))]), None)]
    sentence, = speech.transcribe_sentences(path, 1.5)
    speech._decode_audio.assert_called_once_with(path, 1.5)
    assert sentence.model_dump() == {"start": .1, "end": 1.5, "text": "Masa."}
    assert all(c.kwargs["word_timestamps"] and c.kwargs["vad_filter"] for c in model.transcribe.call_args_list)
    assert events[3:] == [("cuda", "int8_float16"), "gc", "free", ("cpu", "int8"), "gc", "free", "unlock"]


def test_video_without_audio_skips_model_and_limits_decode(monkeypatch, tmp_path):
    path = tmp_path / "sessiz.mp4"
    path.touch()
    run = Mock(return_value=SimpleNamespace(returncode=1, stderr=b"Output file #0 does not contain any stream"))
    monkeypatch.setattr(speech.subprocess, "run", run)
    monkeypatch.setattr(speech, "_transcribe", Mock())
    assert speech.transcribe_sentences(path, 12.5) == []
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("-t") + 1] == "12.5"
    speech._transcribe.assert_not_called()


@pytest.fixture
def queued_job(monkeypatch):
    redis, queue = Mock(), Mock()
    conn = redis.from_url.return_value
    job = queue.return_value.enqueue.return_value
    job.is_finished = job.is_failed = False
    monkeypatch.setattr(jobs, "Redis", redis)
    monkeypatch.setattr(jobs, "Queue", queue)
    yield job
    redis.from_url.assert_called_once_with(jobs.get_settings().redis_url, socket_connect_timeout=2, socket_timeout=5)
    queue.assert_called_once_with(jobs.VOICE_QUEUE, connection=conn)
    queue.return_value.enqueue.assert_called_once()
    conn.close.assert_called_once_with()


@pytest.mark.parametrize("result,expected,prompt", [("Merhaba", "Merhaba", "Nutuk, kitaplık"), (None, "", None)])
def test_job_result(queued_job, result, expected, prompt):
    def refresh():
        queued_job.is_finished = queued_job.refresh.call_count == 2

    queued_job.refresh.side_effect = refresh
    queued_job.return_value.return_value = result
    assert jobs.run_transcription("ses.wav", poll_interval=0, initial_prompt=prompt) == expected
    jobs.Queue.return_value.enqueue.assert_called_once_with(
        "app.worker.speech.transcribe_audio", "ses.wav", prompt, job_timeout=300, result_ttl=120, failure_ttl=120,
    )
    assert queued_job.refresh.call_count == 2


def test_job_failed(queued_job):
    queued_job.is_failed = True
    with pytest.raises(RuntimeError, match="ses yazıya dökülemedi"):
        jobs.run_transcription("ses.wav")


def test_job_timeout(queued_job):
    with pytest.raises(TimeoutError, match="ses işleme zaman aşımına uğradı"):
        jobs.run_transcription("ses.wav", timeout=0)
    queued_job.refresh.assert_not_called()
    queued_job.cancel.assert_called_once_with()


def test_job_redis_failure(queued_job):
    queued_job.refresh.side_effect = RedisError()
    with pytest.raises(RedisError):
        jobs.run_transcription("ses.wav")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def transcribe(monkeypatch):
    run = Mock()
    monkeypatch.setattr(jobs, "run_transcription", run)
    return run


@pytest.fixture
async def client(db_session, tmp_path, monkeypatch, transcribe):
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(media_dir=str(tmp_path)))
    monkeypatch.setitem(main.app.dependency_overrides, get_session, lambda: db_session)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://localhost") as api:
        yield api
    assert not list((tmp_path / "voice").glob("*"))


def _audio(name="ses.wav", mime="audio/wav", data=b"ses"):
    return {"audio": (name, data, mime)}


@pytest.fixture
def catalog(db_session):
    room = Room(name="salon")
    desk = Anchor(room=room, name="masa", detector_prompt="desk")
    shelf = Anchor(room=room, name="kitaplık", detector_prompt="bookshelf", shelf_levels=5)
    item = Item(name="termos", aliases=["matara"], detector_prompt="thermos")
    db_session.add_all([room, desk, shelf, item, Item(name="cüzdan", detector_prompt="wallet")])
    db_session.commit()
    return room, desk, shelf, item


def test_voice_prompt_empty(db_session):
    assert main._voice_prompt(db_session) is None


def test_voice_prompt_unique_names(db_session, catalog):
    room, _, _, item = catalog
    item.aliases = ["matara", "  MATARA ", "Termos", "  ", "İnce   Memed", "ince memed"]
    db_session.add(Anchor(room=room, name="Masa", detector_prompt="table"))
    db_session.commit()
    assert main._voice_prompt(db_session) == "termos, matara, İnce Memed, cüzdan, masa, kitaplık, salon"


def test_voice_prompt_length_includes_separators(db_session, catalog):
    assert main._voice_prompt(db_session, max_chars=14) == "termos, matara"
    assert main._voice_prompt(db_session, max_chars=13) == "termos, masa"
    assert main._voice_prompt(db_session, max_chars=0) is None


@pytest.mark.anyio
class TestVoiceAPI:
    @pytest.mark.parametrize("name,mime,suffix", [
        ("ses.WAV", "audio/wav", ".wav"),
        ("blob", "Audio/WebM; codecs=opus", ".webm"),
        ("blob", "audio/mp4", ".m4a"),
    ])
    async def test_ask(self, client, transcribe, tmp_path, monkeypatch, name, mime, suffix):
        def read(path):
            path = Path(path)
            assert path.parent == tmp_path / "voice" and path.suffix == suffix
            assert path.read_bytes() == b"ses"
            return "  Termosum\n  nerede? "

        result = {"answer": "Masada.", "items": [1], "facts": "termos masa üstünde"}

        def answer(question, prepared):
            assert question == "Termosum nerede?" and prepared.items == []
            assert not Path(transcribe.call_args.args[0]).exists()
            return result

        transcribe.side_effect = read
        monkeypatch.setattr(main.llm, "complete_answer", answer)
        r = await client.post("/voice/ask", files=_audio(name, mime))
        assert r.status_code == 200
        assert r.json() == {"transcript": "Termosum nerede?", **result, "evidences": [], "quick": False}

    async def test_ask_unknown_item_uses_existing_answer(self, client, transcribe):
        transcribe.return_value = "Anahtar nerede?"
        r = await client.post("/voice/ask", files=_audio())
        assert r.status_code == 200
        assert r.json()["items"] == [] and r.json()["answer"] == "Bu soruda kayıtlı bir eşya bulamadım."

    async def test_ask_passes_catalog_prompt(self, client, catalog, transcribe):
        transcribe.return_value = "Anahtar nerede?"
        r = await client.post("/voice/ask", files=_audio())
        assert r.status_code == 200
        assert transcribe.call_args.kwargs == {"initial_prompt": "termos, matara, cüzdan, masa, kitaplık, salon"}

    @pytest.mark.parametrize("name,mime", [("ses.exe", "audio/webm"), ("blob", "text/plain"), ("resim.jpg", "image/jpeg")])
    async def test_ask_bad_type(self, client, transcribe, name, mime):
        r = await client.post("/voice/ask", files=_audio(name, mime))
        assert r.status_code == 400
        transcribe.assert_not_called()

    async def test_ask_too_large(self, client, transcribe):
        r = await client.post("/voice/ask", files=_audio(data=b"x" * (20 * 1024 * 1024 + 1)))
        assert r.status_code == 413 and r.json()["detail"] == "dosya 20 MB sınırını aşıyor"
        transcribe.assert_not_called()

    async def test_ask_silent(self, client, transcribe):
        transcribe.return_value = "  \n\t"
        r = await client.post("/voice/ask", files=_audio())
        assert r.status_code == 400 and r.json()["detail"] == "seste anlaşılır konuşma bulunamadı"

    @pytest.mark.parametrize("error,status,detail", [
        (RuntimeError(), 503, "ses işleme servisi şu an yanıt veremedi"),
        (RedisError(), 503, "ses işleme servisi şu an yanıt veremedi"),
        (TimeoutError(), 504, "ses işleme zaman aşımına uğradı"),
    ])
    async def test_ask_service_errors_remove_file(self, client, transcribe, error, status, detail):
        def fail(path):
            assert Path(path).read_bytes() == b"ses"
            raise error

        transcribe.side_effect = fail
        r = await client.post("/voice/ask", files=_audio())
        assert r.status_code == status and r.json()["detail"] == detail
        assert not Path(transcribe.call_args.args[0]).exists()

    async def test_note_and_whereabouts(self, client, catalog, db_session, transcribe):
        room, desk, _, item = catalog
        transcribe.return_value = "Mataram masanın üstünde."
        r = await client.post("/voice/note", data={"room_id": room.id}, files=_audio())
        assert r.status_code == 200
        sg = db_session.query(Sighting).one()
        obs = db_session.get(Observation, sg.observation_id)
        assert (obs.source, obs.status, obs.room_id) == (ObservationSource.voice, "done", room.id)
        assert r.json() == {
            "transcript": transcribe.return_value, "sighting_id": sg.id, "item_id": item.id, "item_name": "termos",
            "room_id": room.id, "anchor_id": desk.id, "anchor_name": "masa", "relation": "on",
            "detail": {}, "text": "masa üstünde", "title": "Masanın üstünde",
        }
        where = (await client.get(f"/items/{item.id}/whereabouts")).json()
        assert where["last_seen"]["text"] == "masa üstünde"
        assert where["most_frequent"][0]["anchor_id"] == desk.id

    @pytest.mark.parametrize("ordinal", ["2.", "ikinci"])
    async def test_note_shelf(self, client, catalog, transcribe, ordinal):
        room, _, shelf, _ = catalog
        transcribe.return_value = f"Termosum kitaplığın alttan {ordinal} rafında."
        r = await client.post("/voice/note", files=_audio())
        assert r.status_code == 200
        assert transcribe.call_args.kwargs == {"initial_prompt": "termos, matara, cüzdan, masa, kitaplık, salon"}
        data = r.json()
        assert (data["room_id"], data["anchor_id"], data["relation"]) == (room.id, shelf.id, "inside")
        assert data["detail"] == {"shelf_level": 2}
        assert data["text"] == "kitaplık, alttan 2. raf"
        assert data["title"] == "Kitaplıkta alttan 2. raf"

    @pytest.mark.parametrize("explicit_name", [True, False])
    async def test_note_resolves_room_by_name_or_anchor(self, client, catalog, db_session, transcribe, explicit_name):
        room, desk, *_ = catalog
        other = Room(name="mutfak")
        db_session.add(other)
        if explicit_name:
            db_session.add(Anchor(room=other, name="masa", detector_prompt="table"))
        db_session.commit()
        transcribe.return_value = ("Salonda " if explicit_name else "") + "termosum masanın altında."
        r = await client.post("/voice/note", files=_audio())
        assert r.status_code == 200
        assert r.json()["room_id"] == room.id and r.json()["anchor_id"] == desk.id

    async def test_note_ambiguous_room(self, client, catalog, db_session, transcribe):
        db_session.add(Anchor(room=Room(name="mutfak"), name="masa", detector_prompt="table"))
        db_session.commit()
        transcribe.return_value = "Termosum masanın üstünde."
        r = await client.post("/voice/note", files=_audio())
        assert r.status_code == 422 and "hangi oda" in r.json()["detail"]
        assert db_session.query(Observation).count() == db_session.query(Sighting).count() == 0

    @pytest.mark.parametrize("relation", ["üstünde", "yanında"])
    async def test_note_one_mention_matches_two_anchors(self, client, catalog, db_session, transcribe, relation):
        room, desk, *_ = catalog
        desk.name = "çalışma masası"
        db_session.add(Anchor(room=room, name="yemek masası", detector_prompt="table"))
        db_session.commit()
        transcribe.return_value = f"Termosum masanın {relation}."
        r = await client.post("/voice/note", files=_audio())
        assert r.status_code == 422 and "çapa" in r.json()["detail"]
        assert db_session.query(Observation).count() == db_session.query(Sighting).count() == 0

    async def test_note_explicit_neighbor(self, client, catalog, transcribe):
        _, desk, *_ = catalog
        transcribe.return_value = "Termosum masanın üstünde, kitaplığın yanında."
        r = await client.post("/voice/note", files=_audio())
        assert r.status_code == 200
        assert r.json()["anchor_id"] == desk.id
        assert r.json()["detail"] == {"neighbors": ["kitaplık"]}

    @pytest.mark.parametrize("text,room_id,status,detail", [
        ("Anahtar masanın üstünde", None, 422, "kayıtlı bir eşya bulunamadı"),
        ("Termosum ve cüzdanım masanın üstünde", None, 422, "birden çok eşya"),
        ("Termosumu aldım", None, 422, "çapa veya konum ilişkisi"),
        ("Termosum masada", None, 422, "çapa veya konum ilişkisi"),
        ("Termosum kanepenin üstünde", None, 422, "çapa veya konum ilişkisi"),
        ("Termosum masanın üstünde", 999, 404, "oda yok"),
    ])
    async def test_note_rejected_no_rows(self, client, catalog, db_session, transcribe, text, room_id, status, detail):
        transcribe.return_value = text
        data = {} if room_id is None else {"room_id": room_id}
        r = await client.post("/voice/note", data=data, files=_audio())
        assert r.status_code == status and detail in r.json()["detail"]
        assert db_session.query(Observation).count() == db_session.query(Sighting).count() == 0

    async def test_manual_source_unchanged(self, client, catalog, db_session):
        room, _, _, item = catalog
        r = await client.post(f"/items/{item.id}/sightings", json={"room_id": room.id, "text": "masanın üstünde"})
        assert r.status_code == 200
        assert db_session.query(Observation).one().source == ObservationSource.manual


def test_voice_web_controls(web):
    voice, home = web("voice"), web("home")
    assert 'note ? "/voice/note" : "/voice/ask"' in voice
    assert "new MediaRecorder(stream)" in voice and 'type: "file", accept: "audio/*' in home
    assert "stream.getTracks().forEach(track => track.stop())" in voice
    assert 'signal.addEventListener("abort", abort' in voice and "recorder.stop()" in voice
    assert "finally {" in voice and voice.index("release();", voice.index("finally {")) > 0
    assert "voice(true, recordNote)" in home and "voice(false, recordAsk)" in home
    assert "voice(false)" in home and "voice(true)" in home and "sendVoice(ctx" in home
