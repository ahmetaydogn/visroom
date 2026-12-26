"""Görev 7.4: LLM'siz hazır yanıtlar, ters sorgu, konum silme, sistem durumu ve web arayüzü denetimleri.
GPU, Redis, Ollama ve PostgreSQL gerektirmez."""

import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

with warnings.catch_warnings():
    # Starlette, TestClient için httpx yerine httpx2 öneriyor. Yalnızca bu uyarı.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from app import jobs, llm, main
from app.config import get_settings
from app.db import get_session
from app.models import Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting
from app.whereabouts import (
    AnchorQuery, Place, asks_contents, find_anchor_query, format_contents_answer, format_quick_answer, genitive,
    is_simple_location_question, last_seen, locative,
)

NOW = datetime(2026, 12, 16, 17, 0, tzinfo=timezone.utc)  # İstanbul 20:00


# --------------------------------------------------------------------------- hazır yanıt: saf fonksiyonlar

@pytest.mark.parametrize("question", [
    "Termosum nerede?", "TERMOSUM NEREDE", "termosum nerde", "Nerede benim termosum?", "Termosum neredeydi?",
    "Termosum en son nerede görüldü?", "Termosumu nereye koydum?", "Termosumu en son nerede bıraktım?",
    "Termosumun nerede olduğunu biliyor musun?", "Annemin termosu şu an nerede acaba?", "Nutuk nerede?",
    "Cüzdanım?", "Termosum", "Anahtarım ne tarafta?", "Anahtarım hangi tarafta?", "Anahtarım ne taraftaydı?",
])
def test_simple_questions(question):
    assert is_simple_location_question(question)


@pytest.mark.parametrize("question", [
    "", "?", "Termosum masada mı?", "Termosumu nereden aldım?", "Termosumu nereye koymalıyım?", "Termosum kırıldı",
    "Termosum en sık nerede?", "Termosum genelde nerede duruyor?", "Termosum genellikle nerede?",
    "Termosum hep nerede?", "Termosum çoğunlukla nerede?", "Termosum kaç kez nerede görüldü?",
    "Termosum ne zamanlar nerede?", "Termosum hangi tarihte neredeydi?", "Termosumun nerede olduğunun geçmişi",
    "Termosum nerede, karşılaştır", "Hangisi nerede?", "Termosum nerelerde?", "Termosum nerelerde görüldü?",
    "Termosum son zamanlarda nerede?", "Termosumun nerede olma sıklığı", "Termosum nerede, istatistiği ver",
    "Termosum dün neredeydi?", "Termosum en son ne zaman nerede görüldü?", "Termosum neden nerede bilinmiyor?",
    "Termosum ve telefonum nerede?", "Termosum ile telefonum nerede?", "Termosum nerede, telefonum nerede?",
    "Masanın üstündeki termos nerede?", "Termosum nerede olabilir?", "Termosum nerede, masada mı?",
])
def test_questions_left_to_llm(question):
    assert not is_simple_location_question(question)


@pytest.mark.parametrize("question, names, simple", [
    ("Suç ve Ceza nerede?", ["Suç ve Ceza"], True),
    ("Suç ve Ceza?", ["Suç ve Ceza"], True),
    ("Suç ve Ceza nerede?", [], False),
    ("Suç ve Ceza ve telefonum nerede?", ["Suç ve Ceza"], False),
    ("Saat Kaç kitabım nerede?", ["Saat Kaç"], True),
    ("Saat Kaç en sık nerede?", ["Saat Kaç"], False),
    ("Mataram nerede?", ["termos", "matara"], True),
    ("Osmanlı Tarihi nerede?", ["Osmanlı Tarihi"], True),
    ("Cüzdanım kayıp", ["cüzdan"], False),
])
def test_item_name_words_do_not_make_question_complex(question, names, simple):
    assert is_simple_location_question(question, names) is simple


@pytest.mark.parametrize("last, expected", [
    (None, "termos için henüz kayıtlı bir konum yok."),
    (Place("çalışma masası üstünde", 1, seen_at=datetime(2026, 12, 16, 11, 0, tzinfo=timezone.utc)),
     "termos en son bugün 14:00 görüldü: çalışma masası üstünde."),
    (Place("kitaplık, alttan 1. raf", 2, seen_at=datetime(2026, 12, 15, 10, 0)),
     "termos en son dün 13:00 görüldü: kitaplık, alttan 1. raf."),
    (Place("masa üstünde, lamba yanında", 1, seen_at=datetime(2026, 12, 1, 10, 0)),
     "termos en son 01.12.2026 13:00 görüldü: masa üstünde, lamba yanında."),
    (Place("masa üstünde.", 1), "termos görüldü: masa üstünde."),
])
def test_quick_answer_text(last, expected):
    assert format_quick_answer("termos", last, now=NOW) == expected


# --------------------------------------------------------------------------- ters sorgu: saf fonksiyonlar

@pytest.mark.parametrize("name, owner, place", [
    ("çalışma masası", "çalışma masasının", "çalışma masasında"), ("masa", "masanın", "masada"),
    ("kitaplık", "kitaplığın", "kitaplıkta"), ("koltuk", "koltuğun", "koltukta"), ("dolap", "dolabın", "dolapta"),
    ("mutfak dolabı", "mutfak dolabının", "mutfak dolabında"), ("TV ünitesi", "TV ünitesinin", "TV ünitesinde"),
    ("büyük kutu", "büyük kutunun", "büyük kutuda"), ("raf", "rafın", "rafta"), ("laptop", "laptopun", "laptopta"),
    ("Kitap Rafı", "Kitap Rafının", "Kitap Rafında"), ("göz", "gözün", "gözde"),
    # Okunuşu bilinmeyen adlara ek uydurulmaz.
    ("TV", "TV", None), ("IKEA", "IKEA", None), ("masa 2", "masa 2", None), ("kitaplık (sol)", "kitaplık (sol)", None),
])
def test_turkish_suffixes(name, owner, place):
    assert (genitive(name), locative(name)) == (owner, place)


@pytest.mark.parametrize("name, relation, shelf, contents, expected", [
    ("çalışma masası", Relation.on, None, [("termos", Relation.on), ("cüzdan", Relation.on)],
     "Çalışma masasının üstünde şu eşyalar görünüyor: termos, cüzdan."),
    ("çalışma masası", Relation.on, None, [], "Çalışma masasının üstünde kayıtlı bir eşya görünmüyor."),
    ("çalışma masası", None, None, [], "Çalışma masasında kayıtlı bir eşya görünmüyor."),
    ("çalışma masası", None, None, [("termos", Relation.on), ("çanta", Relation.under), ("Nutuk", Relation.inside)],
     "Çalışma masasında şu eşyalar görünüyor: termos, çanta (altında), Nutuk."),
    ("kitaplık", Relation.inside, 2, [("Nutuk", Relation.inside)],
     "Kitaplığın alttan 2. rafında şu eşyalar görünüyor: Nutuk."),
    ("ikea dolabı", Relation.next_to, None, [], "İkea dolabının yanında kayıtlı bir eşya görünmüyor."),
    ("TV", Relation.under, None, [("konsol", Relation.under)], "TV altında şu eşyalar görünüyor: konsol."),
    ("TV", None, None, [], "TV çevresinde kayıtlı bir eşya görünmüyor."),
    ("iPhone standı", None, None, [], "iPhone standında kayıtlı bir eşya görünmüyor."),
])
def test_contents_answer_text(name, relation, shelf, contents, expected):
    query = AnchorQuery(1, name, relation, shelf, frozenset())
    assert format_contents_answer(query, contents) == expected


@pytest.mark.parametrize("question, expected", [
    ("Masanın üstünde ne var?", True), ("Masada neler duruyor?", True), ("Masada ne duruyor?", True),
    ("Rafta hangi eşyalar var?", True), ("Lambam nerede?", False), ("Lambam ne tarafta?", False),
    ("Lambam ne zaman görüldü?", False),
])
def test_asks_contents(question, expected):
    assert asks_contents(question) is expected


# --------------------------------------------------------------------------- API ortamı

@pytest.fixture
def home(db_session):
    """Masanın üstünde görülmüş termos ve hiç görülmemiş telefon."""
    room = Room(name="oda")
    desk = Anchor(room=room, name="masa", detector_prompt="desk")
    item = Item(name="termos", detector_prompt="thermos", aliases=["matara"])
    phone = Item(name="telefon", detector_prompt="phone")
    db_session.add_all([desk, item, phone])
    db_session.flush()
    obs = Observation(room_id=room.id, source=ObservationSource.manual, status="done")
    db_session.add(obs)
    db_session.flush()
    sighting = Sighting(item_id=item.id, observation_id=obs.id, anchor_id=desk.id, relation=Relation.on)
    db_session.add(sighting)
    db_session.commit()
    return SimpleNamespace(room=room, desk=desk, item=item, phone=phone, obs=obs, sighting=sighting)


@pytest.fixture
def client(db_session):
    main.app.dependency_overrides[get_session] = lambda: db_session
    try:
        yield TestClient(main.app)  # bağlam yöneticisi olmadan: lifespan (init_db) çalışmaz
    finally:
        main.app.dependency_overrides.clear()


@pytest.fixture
def generate(monkeypatch):
    """LLM çağrısını say. Hazır yanıtta hiç çağrılmamalı."""
    mock = Mock(return_value="Termosun masanın üstünde.")
    monkeypatch.setattr(llm, "_generate", mock)
    return mock


def _ask(client, question, **extra):
    response = client.post("/ask", json={"question": question, **extra})
    assert response.status_code == 200
    return response.json()


# --------------------------------------------------------------------------- hazır yanıt: API

@pytest.mark.parametrize("question", ["Termosum nerede?", "Termosum?", "Mataram ne tarafta?"])
def test_simple_question_is_answered_without_llm(home, client, generate, question):
    body = _ask(client, question)
    assert body["quick"] is True and body["items"] == [home.item.id]
    assert re.fullmatch(r"termos en son (bugün|dün) \d\d:\d\d görüldü: masa üstünde\.", body["answer"])
    assert body["evidences"][0]["sighting_id"] == home.sighting.id
    assert body["facts"].startswith("- termos: en son ")
    generate.assert_not_called()


def test_never_seen_item_is_answered_without_llm(home, client, generate):
    body = _ask(client, "Telefonum nerede?")
    assert body["quick"] is True and body["evidences"] == []
    assert body["answer"] == "telefon için henüz kayıtlı bir konum yok."
    generate.assert_not_called()


@pytest.mark.parametrize("provider", ["ollama", "openai_compat"])
def test_template_answers_need_neither_gpu_nor_network(home, client, monkeypatch, provider):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("CLOUD_API_KEY", "gizli")
    get_settings.cache_clear()
    monkeypatch.setattr(llm, "gpu_lock", Mock(side_effect=AssertionError("GPU kilidi alınmamalı")))
    monkeypatch.setattr(llm.cloud_ai, "chat_completion", Mock(side_effect=AssertionError("buluta gidilmemeli")))
    assert _ask(client, "Termosum nerede?")["quick"] is True
    assert "termos" in _ask(client, "Masanın üstünde ne var?")["answer"]


@pytest.mark.parametrize("payload", [
    {"question": "Termosum nerede?", "use_llm": True},
    {"question": "Termosum en sık nerede?"},
    {"question": "Termosum genelde nerede?"},
    {"question": "Termosum nerelerde görüldü?"},
    {"question": "Termosum kaç kez görüldü?"},
    {"question": "Termosum ve telefonum nerede?"},
    {"question": "Termosum, telefonum nerede?"},  # iki eşya eşleşti
])
def test_llm_answers_when_requested_or_needed(home, client, generate, payload):
    body = client.post("/ask", json=payload).json()
    assert body["quick"] is False and body["answer"] == "Termosun masanın üstünde."
    generate.assert_called_once()


def test_unknown_item_is_not_marked_quick(home, client, generate):
    body = _ask(client, "Uzay mekiği nerede?")
    assert body["quick"] is False and body["answer"] == "Bu soruda kayıtlı bir eşya bulamadım."
    generate.assert_not_called()


def test_voice_question_gets_quick_answer(home, client, generate, monkeypatch):
    monkeypatch.setattr(jobs, "run_transcription", Mock(return_value="Mataram nerede?"))
    body = client.post("/voice/ask", files={"audio": ("ses.wav", b"ses", "audio/wav")}).json()
    assert body["transcript"] == "Mataram nerede?" and body["quick"] is True
    assert body["answer"].startswith("termos en son ") and body["answer"].endswith("masa üstünde.")
    generate.assert_not_called()


def test_library_call_uses_llm_by_default(home, db_session, monkeypatch, ollama_post):
    """Tek eşyalı hazır yanıtı API açar. `llm.answer` eskisi gibi LLM'e sorar."""
    monkeypatch.setattr(llm, "gpu_lock", lambda **kwargs: nullcontext())
    ollama_post.return_value.json.return_value = {"message": {"content": "Masada."}}
    result = llm.answer(db_session, "Termosum nerede?")
    assert result["answer"] == "Masada." and "quick" not in result
    ollama_post.assert_called_once()


# --------------------------------------------------------------------------- ters sorgu: veritabanı ve API

@pytest.fixture
def study(db_session, generate):
    """Masa ve dört raflı kitaplık. `see` her çağrıda bir saat sonraki görülmeyi ekler. LLM hiç çağrılmamalı."""
    room = Room(name="çalışma odası")
    desk = Anchor(room=room, name="çalışma masası", detector_prompt="desk")
    shelf = Anchor(room=room, name="kitaplık", detector_prompt="bookshelf", shelf_levels=4)
    items = {name: Item(name=name, detector_prompt="x") for name in ("termos", "cüzdan", "laptop", "Nutuk", "Devlet")}
    db_session.add_all([desk, shelf, *items.values()])
    db_session.flush()
    obs = Observation(room_id=room.id, source=ObservationSource.manual, status="done")
    db_session.add(obs)
    db_session.commit()
    hours = iter(range(1, 100))

    def see(name, anchor, relation, detail=None, evidence=None):
        sighting = Sighting(
            item_id=items[name].id, observation_id=obs.id, anchor_id=anchor.id if anchor else None, relation=relation,
            detail=detail or {}, evidence_path=evidence, seen_at=NOW + timedelta(hours=next(hours)),
        )
        db_session.add(sighting)
        db_session.commit()
        return sighting

    yield SimpleNamespace(db=db_session, room=room, desk=desk, shelf=shelf, items=items, obs=obs, see=see)
    generate.assert_not_called()


def test_anchor_with_relation_lists_items_and_evidence(study, client):
    first = study.see("termos", study.desk, Relation.on, evidence="kare.jpg")
    second = study.see("cüzdan", study.desk, Relation.on)
    study.see("laptop", study.desk, Relation.under)
    study.see("Nutuk", study.shelf, Relation.inside, {"shelf_level": 2})
    question = "Çalışma masasının üstünde ne var?"
    body = _ask(client, question)
    assert body["answer"] == "Çalışma masasının üstünde şu eşyalar görünüyor: termos, cüzdan."
    assert body["items"] == [study.items["termos"].id, study.items["cüzdan"].id]
    assert [(e["item_name"], e["sighting_id"], e["evidence_url"]) for e in body["evidences"]] == [
        ("termos", first.id, f"/sightings/{first.id}/evidence"), ("cüzdan", second.id, None),
    ]
    assert body["evidences"][0]["text"] == "çalışma masası üstünde"
    assert [line.split(":")[0] for line in body["facts"].splitlines() if line.startswith("-")] == ["- termos", "- cüzdan"]
    assert "kare.jpg" not in str(body)
    assert body["quick"] is False  # use_llm yanıtı değiştirmez, arayüz yeniden sormayı önermemeli
    assert _ask(client, question, use_llm=True) == body
    assert llm.answer(study.db, question)["answer"] == body["answer"]


@pytest.mark.parametrize("question, expected", [
    ("Masanın üstünde ne var?", "Çalışma masasının üstünde şu eşyalar görünüyor: termos."),
    ("Çalışma masamın üstündekiler neler?", "Çalışma masasının üstünde şu eşyalar görünüyor: termos."),
    ("Masanın altında ne var?", "Çalışma masasının altında şu eşyalar görünüyor: cüzdan."),
    ("Masanın yanında ne var?", "Çalışma masasının yanında kayıtlı bir eşya görünmüyor."),
    ("Çalışma masasında ne var?", "Çalışma masasında şu eşyalar görünüyor: termos, cüzdan (altında)."),
    ("Çalışma odasındaki çalışma masasında ne var?",
     "Çalışma masasında şu eşyalar görünüyor: termos, cüzdan (altında)."),
    ("Kitaplıkta neler var?", "Kitaplıkta şu eşyalar görünüyor: laptop, Nutuk, Devlet."),
    ("Kitaplığın 2. rafında ne var?", "Kitaplığın alttan 2. rafında şu eşyalar görünüyor: Nutuk."),
    ("Kitaplığın ikinci rafında ne var?", "Kitaplığın alttan 2. rafında şu eşyalar görünüyor: Nutuk."),
    ("Kitaplığın en alt rafında ne var?", "Kitaplığın alttan 1. rafında şu eşyalar görünüyor: Devlet."),
    ("Kitaplığın en üst rafında ne var?", "Kitaplığın alttan 4. rafında kayıtlı bir eşya görünmüyor."),
    ("Kitaplığın raflarında ne var?", "Kitaplığın içinde şu eşyalar görünüyor: Nutuk, Devlet."),
    ("Kitaplığın üstünde ne var?", "Kitaplığın üstünde şu eşyalar görünüyor: laptop."),
])
def test_anchor_relation_and_shelf_filters(study, client, question, expected):
    study.see("termos", study.desk, Relation.on)
    study.see("cüzdan", study.desk, Relation.under)
    study.see("laptop", study.shelf, Relation.on)
    study.see("Nutuk", study.shelf, Relation.inside, {"shelf_level": 2})
    study.see("Devlet", study.shelf, Relation.inside, {"shelf_level": 1})
    assert _ask(client, question)["answer"] == expected


def test_moved_item_is_listed_only_at_its_last_place(study, client):
    study.see("termos", study.desk, Relation.on)
    study.see("cüzdan", study.desk, Relation.on)
    study.see("cüzdan", study.desk, Relation.under)
    study.see("termos", study.shelf, Relation.inside, {"shelf_level": 3})
    study.see("termos", None, None)  # konumu belirsiz kayıt son konumu değiştirmez
    body = _ask(client, "Çalışma masasının üstünde ne var?")
    assert body["answer"] == "Çalışma masasının üstünde kayıtlı bir eşya görünmüyor."
    assert body["items"] == body["evidences"] == [] and body["facts"] == ""
    assert _ask(client, "Kitaplığın 3. rafında ne var?")["items"] == [study.items["termos"].id]


def test_empty_anchor_without_relation(study, client):
    assert _ask(client, "Çalışma masasında ne var?")["answer"] == "Çalışma masasında kayıtlı bir eşya görünmüyor."


def test_voice_reverse_question(study, client, monkeypatch):
    study.see("termos", study.desk, Relation.on)
    monkeypatch.setattr(jobs, "run_transcription", Mock(return_value="Masanın üstünde ne var?"))
    body = client.post("/voice/ask", files={"audio": ("ses.wav", b"ses", "audio/wav")}).json()
    assert body["answer"] == "Çalışma masasının üstünde şu eşyalar görünüyor: termos."


@pytest.mark.parametrize("question", [
    "Buzdolabının üstünde ne var?",  # çapa yok
    "Masanın ve kitaplığın üstünde ne var?",  # iki çapa
    "Çalışma odasında ne var?",  # oda adı, masa değil
    "Çalışma masası nerede?", "Çalışma masası ne tarafta?", "Masanın üstündeki vazo nerede?",
    "Masadaki kutunun içinde ne var?",  # kutu kayıtlı değil, masanın içi sorulmadı
    "Kitaplığın 9. rafında ne var?",  # dört raf var
])
def test_ambiguous_reverse_question_keeps_fallback(study, client, question):
    study.see("termos", study.desk, Relation.on)
    assert _ask(client, question) == {
        "answer": "Bu soruda kayıtlı bir eşya bulamadım.", "items": [], "facts": "", "evidences": [], "quick": False,
    }


def test_top_shelf_of_unknown_shelf_count_is_not_guessed(study):
    study.shelf.shelf_levels = None
    study.db.commit()
    assert find_anchor_query(study.db, "Kitaplığın en üst rafında ne var?") is None
    assert find_anchor_query(study.db, "Kitaplığın en alt rafında ne var?").shelf_level == 1


def test_shelf_word_does_not_mean_another_anchor(study, client):
    study.db.add(Anchor(room=study.room, name="raf", detector_prompt="shelf"))
    study.db.commit()
    study.see("Nutuk", study.shelf, Relation.inside, {"shelf_level": 2})
    assert _ask(client, "Kitaplığın 2. rafında ne var?")["items"] == [study.items["Nutuk"].id]
    assert _ask(client, "Rafın üstünde ne var?")["answer"] == "Rafın üstünde kayıtlı bir eşya görünmüyor."


def test_same_anchor_name_in_two_rooms(study, client):
    kitchen = Anchor(room=Room(name="mutfak"), name="çalışma masası", detector_prompt="table")
    study.db.add(kitchen)
    study.db.commit()
    study.see("termos", study.desk, Relation.on)
    study.see("cüzdan", kitchen, Relation.on)
    assert _ask(client, "Masanın üstünde ne var?")["items"] == [study.items["termos"].id, study.items["cüzdan"].id]
    assert _ask(client, "Mutfaktaki masanın üstünde ne var?")["items"] == [study.items["cüzdan"].id]


def test_item_sharing_a_word_with_the_anchor(study, client):
    """Eşyalar arasında "masa lambası" varken de "masanın üstünde ne var" çapayı sorar."""
    study.items["lamba"] = Item(name="masa lambası", detector_prompt="lamp")
    study.db.add(study.items["lamba"])
    study.db.commit()
    study.see("lamba", study.desk, Relation.on)
    assert _ask(client, "Masanın üstünde ne var?")["answer"] == (
        "Çalışma masasının üstünde şu eşyalar görünüyor: masa lambası."
    )
    assert _ask(client, "Masa lambam nerede?")["answer"].startswith("masa lambası en son ")


def test_question_naming_an_item_still_goes_to_llm(home, client, generate):
    body = _ask(client, "Masanın üstünde termosumdan başka ne var?")
    assert body["items"] == [home.item.id] and body["answer"] == "Termosun masanın üstünde."
    generate.assert_called_once()


# --------------------------------------------------------------------------- DELETE /sightings/{id}

@pytest.fixture
def media_file():
    """MEDIA_DIR altında dosya oluştur."""
    root = Path(get_settings().media_dir)

    def create(name="obs1_item1_ab.jpg", folder="evidence"):
        path = root / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"jpeg")
        return path

    return create


def _add(db, home, path=None):
    """Termosu masanın altında gösteren daha yeni bir kayıt."""
    sighting = Sighting(item_id=home.item.id, observation_id=home.obs.id, anchor_id=home.desk.id,
                        relation=Relation.under, evidence_path=str(path) if path else None)
    db.add(sighting)
    db.commit()
    return sighting


def test_delete_unknown_sighting_404(home, client, db_session):
    response = client.delete("/sightings/999")
    assert response.status_code == 404 and response.json()["detail"] == "konum kaydı yok"
    assert db_session.query(Sighting).count() == 1


def test_deleting_wrong_sighting_restores_previous_place(home, client, db_session, media_file):
    path, other = media_file(), media_file("obs1_item2_cd.jpg")
    wrong_id = _add(db_session, home, path).id
    assert last_seen(db_session, home.item.id).text == "masa altında"
    response = client.delete(f"/sightings/{wrong_id}")
    assert response.status_code == 200 and response.json() == {"deleted": wrong_id}
    assert last_seen(db_session, home.item.id).sighting_id == home.sighting.id
    assert _ask(client, "Termosum nerede?")["answer"].endswith("görüldü: masa üstünde.")
    assert not path.exists() and other.exists()
    assert client.delete(f"/sightings/{wrong_id}").status_code == 404
    assert client.delete(f"/sightings/{home.sighting.id}").status_code == 200  # kanıtsız kayıt
    assert last_seen(db_session, home.item.id) is None


@pytest.mark.parametrize("owner", ["sighting", "observation", "reference", "anchor"])
@pytest.mark.parametrize("spelling", ["same", "different"])
def test_shared_evidence_file_is_kept(home, client, db_session, media_file, owner, spelling):
    path = media_file()
    raw = str(path if spelling == "same" else path.parent / ".." / "evidence" / path.name)
    if owner == "sighting":
        _add(db_session, home, raw)
    elif owner == "observation":
        db_session.add(Observation(room_id=home.room.id, source=ObservationSource.photo, image_path=raw))
    elif owner == "anchor":
        db_session.add(Anchor(room_id=home.room.id, name="yatak", detector_prompt="bed", image_path=raw))
    else:
        db_session.add(ItemReference(item_id=home.item.id, image_path=raw))
    db_session.commit()
    assert client.delete(f"/sightings/{_add(db_session, home, path).id}").status_code == 200
    assert path.exists()


def test_last_row_using_shared_file_deletes_it(home, client, db_session, media_file):
    path = media_file()
    first, second = _add(db_session, home, path).id, _add(db_session, home, path).id
    _add(db_session, home, media_file("obs1xitem1_ab.jpg"))  # addaki "_" SQL jokeri sayılmamalı
    client.delete(f"/sightings/{first}")
    assert path.exists()
    client.delete(f"/sightings/{second}")
    assert not path.exists()


def test_reference_and_outside_files_are_never_deleted(home, client, db_session, media_file, tmp_path):
    media_dir = Path(get_settings().media_dir)
    reference = media_file("termos.jpg", "references")
    media_file()
    outside = tmp_path / "özel.jpg"
    outside.write_bytes(b"jpeg")
    for path in (reference, outside, media_dir / "evidence" / ".." / ".." / outside.name, media_dir, "kayıp.jpg"):
        assert client.delete(f"/sightings/{_add(db_session, home, path).id}").status_code == 200
    assert reference.exists() and outside.exists() and media_dir.is_dir()


def test_locked_evidence_file_does_not_fail_the_request(home, client, db_session, media_file, monkeypatch, caplog):
    path = media_file()
    wrong_id = _add(db_session, home, path).id
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", Mock(side_effect=PermissionError(str(path))))
        assert client.delete(f"/sightings/{wrong_id}").json() == {"deleted": wrong_id}
    assert "PermissionError" in caplog.text and path.name not in caplog.text


def test_failed_commit_keeps_evidence_file(home, client, db_session, media_file, monkeypatch):
    path = media_file()
    wrong_id = _add(db_session, home, path).id
    monkeypatch.setattr(db_session, "commit", Mock(side_effect=RuntimeError("bağlantı koptu")))
    with pytest.raises(RuntimeError):
        client.delete(f"/sightings/{wrong_id}")
    assert path.exists()


def test_delete_from_another_site_is_rejected(home, client, db_session):
    response = client.delete(f"/sightings/{home.sighting.id}", headers={"Origin": "https://baska-site.example"})
    assert response.status_code == 403 and db_session.query(Sighting).count() == 1


# --------------------------------------------------------------------------- GET /status

QUEUE_UNKNOWN = {"redis_ok": False, "queue_visroom": None, "queue_voice": None, "workers": None}


@pytest.fixture
def redis_up(monkeypatch):
    """İki kuyruğu ve bir worker'ı olan sahte Redis bağlantısı."""
    connection = SimpleNamespace(close=Mock())

    class Client:
        def __enter__(self):
            return connection

        def __exit__(self, *exc):
            connection.close()

    lengths = {jobs.QUEUE_NAME: 2, jobs.VOICE_QUEUE: 1}
    monkeypatch.setattr(main.Redis, "from_url", Mock(return_value=Client()))
    monkeypatch.setattr(main, "Queue", lambda name, connection: SimpleNamespace(count=lengths[name]))
    monkeypatch.setattr(main.Worker, "all", Mock(return_value=[object()]))
    return connection


@pytest.fixture
def redis_down(monkeypatch):
    monkeypatch.setattr(main.Redis, "from_url", Mock(side_effect=RedisConnectionError("Redis yok")))


def test_status_counts_and_defaults(home, client, db_session, redis_up):
    db_session.add_all([
        ItemReference(item_id=home.item.id, image_path="a.jpg"),
        Observation(room_id=home.room.id, source=ObservationSource.photo),
        Observation(room_id=home.room.id, source=ObservationSource.photo, status="failed"),
    ])
    db_session.commit()
    response = client.get("/status")
    assert response.status_code == 200 and response.json() == {
        "rooms": 1, "anchors": 1, "items": 2, "references": 1, "observations": 3, "sightings": 1,
        "queued_observations": 1, "redis_ok": True, "queue_visroom": 2, "queue_voice": 1, "workers": 1,
        "processing_observations": 0, "max_upload_bytes": 20 * 1024 * 1024, "video_max_upload_bytes": 100 * 1024 * 1024,
        "video_max_seconds": 30,
        "llm_provider": "ollama", "vlm_provider": "ollama", "vlm_enabled": True, "vlm_missing_items_enabled": False,
        "vlm_reference_search_enabled": False, "item_vlm_enabled": False, "setup_check_enabled": False,
        "setup_note_enabled": False, "twin_anchors_enabled": False, "surface_check_enabled": False, "large_model_available": False,
        "notebook_specialist_enabled": False, "video_delete_raw_after_process": False, "media_bytes": 0,
    }
    redis_up.close.assert_called_once_with()


@pytest.mark.parametrize("provider, enabled, budget, active", [
    ("ollama", True, 300, True), ("ollama", True, 0, False), ("openai_compat", False, 300, False),
    ("openai_compat", True, 300, True), ("openai_compat", True, 0, False),
])
def test_reference_search_status(client, redis_down, monkeypatch, provider, enabled, budget, active):
    monkeypatch.setenv("VLM_REFERENCE_SEARCH_ENABLED", str(enabled))
    monkeypatch.setenv("VLM_PROVIDER", provider)
    monkeypatch.setenv("VLM_ENABLED", "false")
    monkeypatch.setenv("VLM_BUDGET_SECONDS", str(budget))
    monkeypatch.setenv("CLOUD_API_KEY", "örnek")
    get_settings.cache_clear()
    assert client.get("/status").json()["vlm_reference_search_enabled"] is active


@pytest.mark.parametrize("provider, enabled, active", [
    ("ollama", True, False), ("openai_compat", False, False), ("openai_compat", True, True),
])
@pytest.mark.parametrize("flag", ["setup_check_enabled", "setup_note_enabled", "twin_anchors_enabled"])
def test_setup_status(client, redis_down, monkeypatch, provider, enabled, active, flag):
    active = active or enabled and flag == "twin_anchors_enabled"  # ikiz ayrımı yerel modelle de çalışır
    monkeypatch.setenv(flag.upper(), str(enabled))
    monkeypatch.setenv("VLM_PROVIDER", provider)
    monkeypatch.setenv("VLM_ENABLED", "false")
    monkeypatch.setenv("VLM_BUDGET_SECONDS", "0")
    monkeypatch.setenv("CLOUD_API_KEY", "örnek")
    get_settings.cache_clear()
    assert client.get("/status").json()[flag] is active


def test_status_on_empty_database(client, redis_down):
    body = client.get("/status").json()
    counts = ("rooms", "anchors", "items", "references", "observations", "sightings", "queued_observations")
    assert [body[name] for name in counts] == [0] * 7


@pytest.mark.parametrize("url", ["redis://:parola@127.0.0.1:1/0", "bozuk://:parola@redis"])
def test_status_survives_unreachable_redis(home, client, monkeypatch, caplog, url):
    """Gerçek redis-py istemcisiyle: kapalı port ve geçersiz adres."""
    monkeypatch.setenv("REDIS_URL", url)
    get_settings.cache_clear()
    response = client.get("/status")
    assert response.status_code == 200
    body = response.json()
    assert {name: body[name] for name in QUEUE_UNKNOWN} == QUEUE_UNKNOWN and body["items"] == 2
    assert "kuyruk durumu okunamadı" in caplog.text and "parola" not in response.text + caplog.text


def test_status_survives_error_while_reading_queue(client, monkeypatch, redis_up):
    monkeypatch.setattr(main.Worker, "all", Mock(side_effect=RedisConnectionError("koptu")))
    body = client.get("/status").json()
    assert {name: body[name] for name in QUEUE_UNKNOWN} == QUEUE_UNKNOWN
    redis_up.close.assert_called_once_with()


def test_status_never_leaks_secrets_or_paths(client, monkeypatch, redis_down):
    secrets = {
        "ITEM_VLM_MODEL": "ayri-gorsel", "ITEM_VLM_BASE_URL": "https://ayri.example.org/v1",
        "OPENROUTER_API_KEY": "sk-ikinci-anahtar", "CLOUD_API_BASE_URL": "https://ana.example.org/v1",
        "CLOUD_VLM_MODEL": "ana-gorsel", "CLOUD_LLM_MODEL": "ana-metin",
        "CLOUD_API_KEY": "sk-gizli-anahtar", "DATABASE_URL": "postgresql+psycopg://kisi:dbparola@sunucu/vt",
        "REDIS_URL": "redis://:redisparola@redis:6379/0", "NOTEBOOK_SPECIALIST_WEIGHTS": "/agirlik/defter.pt",
        "WEAK_OPENVOCAB_WEIGHTS": "/agirlik/zayif.pt",
    }
    flags = {
        "LLM_PROVIDER": "openai_compat", "VLM_PROVIDER": "openai_compat", "VLM_MISSING_ITEMS_ENABLED": "true",
        "VIDEO_DELETE_RAW_AFTER_PROCESS": "true",
    }
    for name, value in {**secrets, **flags}.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    response = client.get("/status")
    body = response.json()
    assert body["llm_provider"] == body["vlm_provider"] == "openai_compat"
    assert body["item_vlm_enabled"] is True
    assert body["notebook_specialist_enabled"] is body["vlm_missing_items_enabled"] is True
    assert body["video_delete_raw_after_process"] is True
    for secret in (*secrets.values(), "gizli", "parola", "agirlik", Path(get_settings().media_dir).parent.name):
        assert secret not in response.text
    assert not {name.lower() for name in (*secrets, "MEDIA_DIR")} & set(body)


def test_blank_specialist_path_is_disabled(client, monkeypatch, redis_down):
    monkeypatch.setenv("NOTEBOOK_SPECIALIST_WEIGHTS", "   ")
    get_settings.cache_clear()
    assert client.get("/status").json()["notebook_specialist_enabled"] is False


def test_media_bytes_counts_only_readable_files_inside_media(client, redis_down, media_file, tmp_path, monkeypatch):
    media_file().write_bytes(b"x" * 100)
    media_file("foto.jpg", "observations").write_bytes(b"x" * 23)
    media_file("kilitli.jpg").write_bytes(b"x" * 1000)
    outside = tmp_path / "dışarı"
    outside.mkdir()
    (outside / "büyük.bin").write_bytes(b"x" * 5000)
    link = Path(get_settings().media_dir) / "bağlantı"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        import _winapi  # Windows'ta sembolik bağ yetkisi yoksa aynı sınırı dizin bağlantısıyla sına
        _winapi.CreateJunction(str(outside), str(link))
    stat = Path.stat

    def guarded(self, **kwargs):
        if self.name == "kilitli.jpg":
            raise PermissionError("kilitli")
        return stat(self, **kwargs)

    monkeypatch.setattr(Path, "stat", guarded)
    assert client.get("/status").json()["media_bytes"] == 123


def test_status_media_cache_expires_and_tracks_directory(client, redis_down, media_file, tmp_path, monkeypatch):
    clock = Mock(return_value=100)
    monkeypatch.setattr(main, "time", SimpleNamespace(monotonic=clock))
    count = Mock(wraps=main._media_bytes)
    monkeypatch.setattr(main, "_media_bytes", count)
    assert client.get("/status").json()["media_bytes"] == 0  # klasör henüz yok
    media_file().write_bytes(b"123")
    clock.return_value = 399.99
    assert client.get("/status").json()["media_bytes"] == 0
    clock.return_value = 400
    assert client.get("/status").json()["media_bytes"] == 3
    other = tmp_path / "ikinci"
    other.mkdir()
    (other / "test.jpg").write_bytes(b"12")
    get_settings().media_dir = str(other)
    assert client.get("/status").json()["media_bytes"] == 2
    assert count.call_count == 3


def test_concurrent_status_requests_share_one_count(monkeypatch, tmp_path):
    start = Barrier(8, timeout=5)
    count = Mock(wraps=main._media_bytes)
    monkeypatch.setattr(main, "_media_bytes", count)
    (tmp_path / "test.jpg").write_bytes(b"123")

    def read(_):
        start.wait()
        return main._cached_media_bytes(tmp_path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(read, range(8))) == [3] * 8
    count.assert_called_once()


# --------------------------------------------------------------------------- GET /observations

def test_observations_newest_first_with_limit(home, client, db_session):
    assert [o["id"] for o in client.get("/observations").json()] == [home.obs.id]
    base = datetime(2100, 1, 1, tzinfo=timezone.utc)
    rows = [
        Observation(room_id=home.room.id, source=ObservationSource.photo, created_at=base + timedelta(minutes=minute))
        for minute in (5, 9, 5, *([0] * 20))
    ]
    db_session.add_all(rows)
    db_session.commit()
    ids = [row.id for row in rows]
    body = client.get("/observations").json()
    assert len(body) == 20 and [o["id"] for o in body[:3]] == [ids[1], ids[2], ids[0]]  # eşit zamanda yeni kayıt önce
    assert set(body[0]) == {
        "id", "room_id", "source", "status", "stalled", "retryable", "error", "created_at",
        "room_name", "sighting_count", "preview_url", "local_fallback", "large_local_model",
    }
    assert [o["id"] for o in client.get("/observations?limit=1").json()] == [ids[1]]
    assert client.get("/observations?limit=200").json()[-1]["id"] == home.obs.id


@pytest.mark.parametrize("limit", ["0", "-1", "201", "çok"])
def test_observations_limit_is_validated(client, limit):
    assert client.get("/observations", params={"limit": limit}).status_code == 422


# --------------------------------------------------------------------------- web arayüzü

def test_web_offers_llm_answer_after_quick_answer(web):
    source = web("home")
    for part in ("model.hidden = !result.quick", "use_llm: useLlm", "quickQuestion = text",
                 "ask(quickQuestion, true)", "showAnswer(result, result.transcript)", "locate(scene, form, result.items)"):
        assert part in source


def test_web_wrong_sighting_button(web):
    dom, api = web("dom"), web("api")
    assert '"Yeri yanlış" : "Bu yanlış, sil"' in dom and "`/sightings/${row.sighting_id}`" in dom
    assert 'el("dialog")' in dom and "dialog.showModal()" in dom
    assert "removeRecord(ctx.api" in dom and "done = ctx.reload" in dom
    assert api.index("await approve()") < api.index('await api(path, null, "DELETE")')
    assert api.index("await approve(error.counts)") < api.index('path + "?cascade=true"')


def test_web_status_strip(web):
    source = web("app")
    for part in ('ctx.api("/status")', "llm_provider", "s.redis_ok", "s.workers", "s.queue_visroom",
                 "s.queue_voice", "s.rooms", "s.items", "s.sightings", "s.media_bytes", "catch", "refresh.onclick"):
        assert part in source
    assert "status.vlm_provider" in web("format")
    assert "monitor(ctx);" in source and "loadStatus();" in source
    assert "current?.abort()" in source and "clearInterval(timer)" in source and "signal.throwIfAborted()" in web("api")


def test_web_scan_text_follows_vlm_provider(web):
    for screen in ("scan", "scans"):
        assert "ctx.privacy(true)" in web(screen)
    assert "ctx.privacy(false)" in web("home") and "Ses bu bilgisayarda işleniyor" in web("voice")
    assert "visualProvider(status)" in web("format") and "vlm_missing_items_enabled" in web("format")


def test_web_never_sends_missing_room(web):
    for module, start in (("forms", "function anchorEditor"), ("forms", "const id = requireRoom(room.value)"),
                          ("rooms", "function stackEditor"), ("item", "function manual"), ("voice", "function sendVoice")):
        source = web(module)
        source = source[source.index(start):]
        assert source.index("requireRoom(") < source.index("ctx.api(")
    assert "const room = requireRoom(roomId)" in web("api")


def test_web_room_selection(web):
    assert "ctx.selectRoom(created.id)" in web("rooms")
    assert "ctx.selectRoom(id)" in web("room") and "roomId: selectedRoom" in web("app")
    assert "select.value = String(value)" in web("dom")
    # Çapalar oda kimliği ile birlikte gelir, oda değişirken yarışan istek yoktur.
    assert "anchors: await api(`/rooms/${room.id}/anchors`)" in web("api")
    assert "r.id === Number(room.value)" in web("item") and "room.onchange = loadAnchors" in web("item")


def test_web_strips_only_sequential_numbering(web):
    assert "parseStackTitles(titles.value)" in web("rooms")
    assert "numbered.every(" in web("format") and "Number(m[1]) === i + 1" in web("format")


def test_web_counts_only_located_sightings(web):
    assert "resultText(rows)" in web("scan") and "row.relation != null && row.anchor_id != null" in web("scan")


def test_web_buttons_are_disabled_during_requests(web):
    source = web("dom")
    assert "if (button.disabled) return;" in source
    assert source.index("button.disabled = true;") < source.index("await work();") < source.index("finally {")
    assert source.index("finally {") < source.index("button.disabled = false;")
    assert "whileDisabled(submit," in source and "whileDisabled(action," in source
    for name in ("forms", "rooms", "room", "item", "scans"):
        assert "editor(" in web(name)
    assert "if (submit.disabled) return;" in web("home")


def test_web_polling_tolerates_transient_errors(web):
    source = web("api")
    assert source.index("await read();") < source.rindex("errors = 0;") < source.index("++errors >= 3")
    assert "clearTimeout(timer)" in web("dom")
