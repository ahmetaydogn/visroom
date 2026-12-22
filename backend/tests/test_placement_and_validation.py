"""Görev 7.1: Türkçe konum ayrıştırma, konum kaydı koruması ve şema doğrulama. Redis/GPU yok."""

import warnings
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from sqlalchemy import text as sql_text
from sqlalchemy.exc import IntegrityError

with warnings.catch_warnings():
    # Starlette, TestClient için httpx yerine httpx2 öneriyor. Yalnızca bu uyarı.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from app import llm, main
from app.config import Settings
from app.db import get_session
from app.models import (
    Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, Stack, StackMember,
)
from app.schemas import AnchorIn, AnchorOut, ManualSightingIn, RoomIn, RoomOut, StackIn
from app.textmatch import (
    find_items, match_spine_titles, name_key, name_score, normalize, parse_placement, parse_relation,
    parse_shelf_level, stems, tokens,
)

MASA, KOLTUK, KITAPLIK = 1, 2, 3
ANCHORS = [(MASA, "masa"), (KOLTUK, "koltuk"), (KITAPLIK, "kitaplık")]


# --- normalize, gövdeler ve ad eşleştirme ---

def _score(text, name):
    return name_score(tokens(text), name)


@pytest.mark.parametrize("a,b", [
    ("kâğıt", "kağıt"), ("KÂĞIT", "kağıt"), ("Âlim Îman Sükûn", "alim iman sükun"),
    ("İnce Memed", "ince memed"), ("ISTANBUL", "ıstanbul"), (" İnce \t Memed ", "ince memed"),
    ("I\u0307nce", "ince"),  # ayrık yazılmış İ
])
def test_name_key_unifies_spellings(a, b):
    assert name_key(a) == name_key(b) == b


def test_normalize_keeps_dotless_i():
    assert normalize("ALTINDA") == "altında" and name_key("ISTANBUL") != name_key("istanbul")


@pytest.mark.parametrize("text,name", [
    ("termosum", "termos"), ("masamın", "masa"), ("çalışma masamın", "çalışma masası"), ("sandalyenin", "sandalye"),
    ("kitaplığın", "kitaplık"), ("koltuğun", "koltuk"), ("karamazov kardeşleri", "Karamazov Kardeşler"),
    ("oyun kumandam", "oyun kumandası"), ("Devlet kitabım", "Devlet kitabı"), ("mataram", "matara"),
    ("kağıdım", "kağıt"), ("kâğıdım", "kağıt"), ("kağıdım", "kâğıt"), ("salonda", "salon"),
    ("kalemliğim", "kalemlik"), ("anahtarlarımı", "anahtar"), ("masadakinin", "masa"), ("masalarımızdan", "masa"),
    ("yeşil termosum", "yeşil termosu"), ("kol saatimi", "kol saati"), ("laptopta", "laptop"), ("sehpayla", "sehpa"),
    ("saksının", "saksı"), ("tepsinin", "tepsi"), ("dolabında", "dolap"), ("kitaplığımın", "kitaplık"),
    ("IKEA", "ikea"), ("ikea", "IKEA"), ("ikea rafında", "IKEA rafı"), ("IKEA RAFINDA", "ikea rafı"),
    ("iPad", "IPAD"), ("IPAD'im", "iPad"), ("Ayanın masasının", "Ayan'ın masası"),
    ("TV", "tv"), ("TV'nin", "tv"), ("tv nerede", "TV"), ("PC'm", "pc"), ("Suç ve Ceza", "suç ve ceza"),
])
def test_inflected_names_match(text, name):
    assert _score(text, name) == 1.0


@pytest.mark.parametrize("text,name", [
    ("kalemliğim", "kalem"), ("kitaplığın", "kitap"), ("anahtarlık", "anahtar"), ("masal", "masa"), ("masaj", "masa"),
    ("kitapçı", "kitap"), ("termossuz", "termos"), ("balta", "bal"), ("bilgisayar", "bilgi"),
    ("sakız", "saksı"), ("saksı", "sakız"), ("tepe", "tepsi"), ("tepsi", "tepe"),
    ("evet", "ev"), ("sunum", "su"), ("tvler", "tv"), ("ve de bu", "ve"), ("", "termos"), ("termos", "!"),
])
def test_derived_and_unrelated_words_do_not_match(text, name):
    assert _score(text, name) == 0.0


@pytest.mark.parametrize("word,expected", [
    ("masası", "masa"), ("kumandası", "kumanda"), ("kitabı", "kitab"), ("kitabı", "kitap"), ("termosu", "termos"),
])
def test_stems_expected(word, expected):
    assert expected in stems(word)


@pytest.mark.parametrize("word", ["saksı", "tepsi", "masası", "kapı", "rafı", "kutu", "adası", "tv"])
def test_stems_never_shortened_below_four_letters(word):
    assert all(len(s) >= 4 or len(s) == len(word) for s in stems(word))


def test_function_words_in_title_are_skipped():
    assert _score("suç ceza nerede", "Suç ve Ceza") == 1.0


def test_find_items_exclude_and_longest():
    items = [(1, ["masa"]), (2, ["masa lambası"])]
    text = "Masa lambam masanın üstünde"
    assert find_items(text, items, 1.0) == [1, 2]
    assert find_items(text, items, 1.0, exclude={2}, longest=True) == [2]
    assert find_items("Anahtar masanın üstünde", items, 1.0, exclude={1}, longest=True) == []
    # "masa" ayrıca kendi başına geçiyorsa elenmez.
    assert find_items("masa lambam ve masa", items, 1.0, longest=True) == [1, 2]


# --- ilişki sözcükleri ---

@pytest.mark.parametrize("word,expected", [
    ("içinde", "inside"), ("içine", "inside"), ("içinden", "inside"), ("içerisinde", "inside"), ("rafta", "inside"),
    ("raflarında", "inside"), ("rafındaki", "inside"), ("üstünde", "on"), ("üstüne", "on"), ("üzerinde", "on"),
    ("üzerine", "on"), ("altında", "under"), ("ALTINA", "under"), ("altındaki", "under"), ("yanında", "next_to"),
    ("YANINA", "next_to"), ("yakınında", "near"), ("yakınlarında", "near"),
    ("için", None), ("altın", None), ("en üst", None), ("en alt", None), ("alttan", None), ("Ayan", None),
    ("yanlış", None), ("yakın", None), ("rafine", None), ("", None),
])
def test_parse_relation_explicit_forms(word, expected):
    assert parse_relation(word) == expected


def test_parse_relation_priority():
    assert parse_relation("kitaplığın üstünde, en alt rafında") == "inside"
    assert parse_relation("koltuğun yanındaki masanın üstünde") == "on"
    assert parse_relation("annem için altın yüzük") is None


# --- konum cümlesi ---

@pytest.mark.parametrize("text,anchor,relation,neighbors", [
    ("Termos koltuğun yanındaki masanın üstünde", MASA, "on", ["koltuk"]),
    ("Masamın üstünde, koltuğun yanında", MASA, "on", ["koltuk"]),
    ("Koltuğun yanında, masanın üstünde", MASA, "on", ["koltuk"]),
    ("Masanın altında, koltuğun yakınında, kitaplığın yanında", MASA, "under", ["koltuk", "kitaplık"]),
    ("Koltuğun YANINDA, masanın önünde", KOLTUK, "next_to", ["masa"]),
    ("koltuğun yanında ve masanın", KOLTUK, "next_to", ["masa"]),
    ("koltuğun yakınında", KOLTUK, "near", []),
    ("masanın üstünde, koltuk", MASA, "on", []),
    ("masanın üstündeki kitaplığın rafında", KITAPLIK, "inside", []),
    ("masanın üstünde, yani masamın üzerinde", MASA, "on", []),
    ("kitaplığın alttan ikinci rafına koydum", KITAPLIK, "inside", []),
    ("kitaplıkta, en alt rafta", KITAPLIK, "inside", []),
    ("kitaplığın ikinci rafının üstünde", KITAPLIK, "inside", []),
])
def test_parse_placement(text, anchor, relation, neighbors):
    placement = parse_placement(text, ANCHORS)
    assert (placement.anchor_id, placement.relation, placement.neighbors) == (anchor, relation, neighbors)


@pytest.mark.parametrize("text", [
    "masanın üstünde, koltuğun altında",             # iki asıl konum
    "masanın üstünde, masanın altında",
    "masanın yanında, koltuğun yanında",             # tek bir ana çapa yok
    "koltuğun yanındaki masa",                       # yalnızca niteleyici
    "kitaplığın rafındaki termos",
    "Termos masanın yanındaki kanepenin üstünde",    # kanepe kayıtlı değil
    "Termos masadaki kutunun içinde",
    "Termos masa örtüsünün altında",
    "Termos masanın üstündeki rafta",
    "Termos masada, rafın yanında",
    "kitaplığın ikinci rafının altında",
    "kanepenin üstünde", "masada", "üstünde", "üstünde masanın", "masa için altın", "",
])
def test_parse_placement_uncertain_is_none(text):
    assert parse_placement(text, ANCHORS) is None


def test_parse_placement_longer_anchor_shadows_shorter():
    anchors = [(MASA, "masa"), (9, "çalışma masası")]
    placement = parse_placement("çalışma masasının üstünde", anchors)
    assert (placement.anchor_id, placement.anchor_tokens) == (9, {0, 1})
    assert parse_placement("masanın üstünde", anchors).anchor_id == MASA
    # Eksik ad yeterli değil: hangi masa olduğu bilinmiyor.
    assert parse_placement("masanın üstünde", [(8, "yemek masası"), (9, "çalışma masası")]) is None


def test_parse_placement_same_named_anchors_are_ambiguous():
    anchors = [(1, "masa"), (2, "Masa"), (3, "koltuk")]
    assert parse_placement("masanın üstünde", anchors) is None
    assert parse_placement("masanın yanındaki koltuğun üstünde", anchors).anchor_id == 3


@pytest.mark.parametrize("text,relation", [
    ("Kitap ikea rafında", "inside"), ("Kitap IKEA rafının üstünde", "on"), ("Kitap ikea rafının yanında", "next_to"),
])
def test_parse_placement_anchor_named_shelf(text, relation):
    placement = parse_placement(text, [(5, "IKEA rafı")])
    assert (placement.anchor_id, placement.relation) == (5, relation)


@pytest.mark.parametrize("text,name,positions", [
    ("TV'nin yanında", "tv", {0}),
    ("Ayan'ın masasının üstünde, koltuk", "Ayan'ın masası", {0, 1, 2}),
])
def test_parse_placement_apostrophe(text, name, positions):
    placement = parse_placement(text, [(7, name), (KOLTUK, "koltuk")])
    assert (placement.anchor_id, placement.neighbors, placement.anchor_tokens) == (7, [], positions)


def test_parse_placement_tokens_and_item_name():
    assert parse_placement("Masa lambam masanın üstünde", ANCHORS).anchor_tokens == {2}
    # Eşya adının başındaki "masa" komşu değildir.
    text = "Masa lambam koltuğun yanında"
    assert parse_placement(text, ANCHORS).anchor_tokens == {2}
    assert parse_placement(text, ANCHORS, ["masa lambası"]).neighbors == []
    # Çekimli çapa, ilişkisi çözülemese de eşya sayılmasın.
    assert parse_placement("Anahtar koltuğun yanında, masanın önünde", ANCHORS).anchor_tokens == {1, 3}


# --- raf katı ---

@pytest.mark.parametrize("text,levels,expected", [
    ("1984 kitaplığın ikinci rafında", 5, 2),
    ("1984 kitaplığın 3. rafında", 5, 3),
    ("1984 kitaplığın rafında", None, None),
    ("kitaplığın rafında 1984 var", None, None),
    ("ikinci kitabı alttan 3. rafa koydum", 5, 3),
    ("ikinci kitabı rafa koydum", 5, None),
    ("rafın ikinci kitabı", 5, None),
    ("rafların sekizincisinde", 10, 8),
    ("rafların sekizincisinde", 5, None),
    ("raf 2", 5, 2), ("2'nci raf", 5, 2), ("3üncü rafta", 5, 3), ("on birinci raf", 12, 11),
    ("en alttan ikinci raf", 5, 2), ("en üstten ikinci raf", 5, 4), ("yukarıdan ikinci raf", 5, 4),
    ("en alt raf", None, 1), ("en alt raf", 5, 1), ("en üst raf", 5, 5),
    ("üstten 2. raf", None, None), ("en üst raf", None, None), ("en üst 2. raf", None, None),
    ("0. raf", 5, None), ("6. raf", 5, None), ("5. raf", 5, 5), ("üstten 6. raf", 5, None), ("6. raf", None, 6),
    ("birinci rafta mı ikinci rafta mı", 5, None),
    ("ALTINCI RAFTA", 8, 6),
])
def test_parse_shelf_level(text, levels, expected):
    assert parse_shelf_level(text, levels) == expected


# --- kitap sırtları ---

def test_spine_exact_title_beats_window_match():
    catalog = [(1, ["Dune"]), (2, ["Dune Mesihi"])]
    assert match_spine_titles(["Dune Mesihi"], catalog) == [2]
    assert match_spine_titles(["Dune"], catalog) == [1]
    # Tam başlıklar birbirine çok benziyorsa sonuç yine belirsizdir.
    assert match_spine_titles(["Beyaz Geceler"], [(1, ["Beyaz Geceler"]), (2, ["Beyaz Geceleri"])]) == []


# --- API ---

@pytest.fixture
def api(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(main.jobs, "enqueue_reference", Mock())
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(media_dir=str(tmp_path)))
    monkeypatch.setitem(main.app.dependency_overrides, get_session, lambda: db_session)
    # Bağlam yöneticisi olmadan: lifespan (PostgreSQL'e init_db) çalışmaz.
    return TestClient(main.app)


@pytest.fixture
def home(db_session):
    """Salon: masa, koltuk, 5 raflı kitaplık. Mutfak: tezgah."""
    room, other = Room(name="salon"), Room(name="mutfak")
    rows = SimpleNamespace(
        room=room, other=other,
        desk=Anchor(room=room, name="masa", detector_prompt="desk"),
        sofa=Anchor(room=room, name="koltuk", detector_prompt="sofa"),
        shelf=Anchor(room=room, name="kitaplık", detector_prompt="bookshelf", shelf_levels=5),
        counter=Anchor(room=other, name="tezgah", detector_prompt="counter"),
        item=Item(name="termos", detector_prompt="thermos", aliases=["matara"]),
    )
    db_session.add_all(vars(rows).values())
    db_session.commit()
    return rows


def _rows(db):
    db.rollback()  # yanıttan sonra oturumda bekleyen kayıt varsa sayılmasın
    return [db.query(t).count() for t in (Observation, Sighting)]


def _report(api, home, **body):
    return api.post(f"/items/{home.item.id}/sightings", json={"room_id": home.room.id, **body})


def test_manual_unknown_anchor_404(api, home, db_session):
    r = _report(api, home, anchor_id=999, relation="on")
    assert r.status_code == 404 and r.json()["detail"] == "çapa yok"
    assert _rows(db_session) == [0, 0]


def test_manual_anchor_of_another_room_422(api, home, db_session):
    r = _report(api, home, anchor_id=home.counter.id, relation="on")
    assert r.status_code == 422 and r.json()["detail"] == "çapa bu odaya ait değil"
    assert _rows(db_session) == [0, 0]


@pytest.mark.parametrize("body", [
    {}, {"relation": "on"}, {"text": "üstünde"}, {"text": "masada"}, {"text": "kanepenin üstünde"},
    {"text": "tezgahın üstünde"}, {"text": "masanın üstünde, koltuğun altında"}, {"text": "koltuğun yanındaki masa"},
    {"text": "masanın yanındaki kanepenin üstünde"}, {"relation": "on", "text": "masa"},
])
def test_manual_without_anchor_or_relation_422(api, home, db_session, body):
    r = _report(api, home, **body)
    assert r.status_code == 422
    assert "çapa" in r.json()["detail"] and "konum ilişkisi" in r.json()["detail"]
    assert _rows(db_session) == [0, 0]


def test_manual_anchor_without_relation_422(api, home, db_session):
    assert _report(api, home, anchor_id=home.desk.id).status_code == 422
    # Cümledeki ilişki başka bir çapaya ait. Seçilen çapaya aktarılmaz.
    assert _report(api, home, anchor_id=home.sofa.id, text="masanın üstünde").status_code == 422
    assert _rows(db_session) == [0, 0]


@pytest.mark.parametrize("body,relation,detail", [
    ({"relation": "on"}, "on", {}),
    ({"text": "üstünde"}, "on", {}),
    ({"text": "masanın altında, koltuğun yanında"}, "under", {"neighbors": ["koltuk"]}),
])
def test_manual_explicit_anchor(api, home, db_session, body, relation, detail):
    r = _report(api, home, anchor_id=home.desk.id, **body)
    assert r.status_code == 200 and r.json()["relation"] == relation
    sg = db_session.get(Sighting, r.json()["id"])
    assert (sg.anchor_id, sg.detail) == (home.desk.id, detail)


def test_manual_explicit_anchor_resolves_same_name(api, home, db_session):
    twin = Anchor(room=home.room, name="Masa", detector_prompt="table")
    db_session.add(twin)
    db_session.commit()
    assert _report(api, home, text="masanın üstünde").status_code == 422
    r = _report(api, home, anchor_id=twin.id, text="masanın üstünde")
    assert r.status_code == 200 and r.json()["anchor_id"] == twin.id


def test_manual_neighbor_from_modifier(api, home, db_session):
    r = _report(api, home, text="Termos koltuğun yanındaki masanın üstünde")
    sg = db_session.get(Sighting, r.json()["id"])
    assert (sg.anchor_id, sg.relation, sg.detail) == (home.desk.id, Relation.on, {"neighbors": ["koltuk"]})


@pytest.mark.parametrize("level,status", [(1, 200), (5, 200), (6, 422), (0, 422), (-1, 422)])
def test_manual_shelf_level_limits(api, home, db_session, level, status):
    r = _report(api, home, anchor_id=home.shelf.id, relation="inside", shelf_level=level)
    assert r.status_code == status
    assert _rows(db_session) == ([1, 1] if status == 200 else [0, 0])


def test_shelf_level_of_text_only_for_inside(api, home, db_session):
    r = _report(api, home, text="1984 kitaplığın ikinci rafında")
    assert db_session.get(Sighting, r.json()["id"]).detail == {"shelf_level": 2}
    r = _report(api, home, text="ikinci rafın altında", anchor_id=home.desk.id, relation="on")
    assert db_session.get(Sighting, r.json()["id"]).detail == {}


@pytest.mark.parametrize("room,where,status", [
    ("salon", "kanepenin üstünde", 422), ("salon", "masanın üstünde, koltuğun altında", 422),
    ("mutfak", "masanın üstünde", 422), (0, "masanın üstünde", 404), (999, "masanın üstünde", 404),
])
def test_bad_where_leaves_nothing(api, home, db_session, tmp_path, room, where, status):
    room_id = {"salon": home.room.id, "mutfak": home.other.id}.get(room, room)
    r = api.post("/items", data={"name": "kupa", "detector_prompt": "cup", "room_id": room_id, "where": where},
                 files={"image": ("kupa.jpg", b"\xff\xd8\xff", "image/jpeg")})
    assert r.status_code == status
    assert _rows(db_session) == [0, 0]
    r = api.post("/stacks", json={"name": "yığın", "titles": ["Nutuk"], "room_id": room_id, "where": where})
    assert r.status_code == status
    assert _rows(db_session) == [0, 0]
    assert db_session.query(Item).count() == 1  # yalnızca önceden kayıtlı termos
    assert db_session.query(Stack).count() == db_session.query(StackMember).count() == 0
    assert db_session.query(ItemReference).count() == 0
    assert not list(tmp_path.rglob("*.jpg"))
    main.jobs.enqueue_reference.assert_not_called()


# --- sesli not: yazma yolunda sıkı eşleştirme ---

@pytest.fixture
def note(api, monkeypatch):
    def send(transcript, room_id=None):
        monkeypatch.setattr(main.jobs, "run_transcription", Mock(return_value=transcript))
        data = {} if room_id is None else {"room_id": room_id}
        return api.post("/voice/note", data=data, files={"audio": ("ses.wav", b"ses", "audio/wav")})
    return send


def _item(db, name):
    item = Item(name=name, detector_prompt="object", aliases=[])
    db.add(item)
    db.commit()
    return item


@pytest.mark.parametrize("names", [["masa"], ["masa lambası"], ["masa", "masa lambası"]])
@pytest.mark.parametrize("text", ["Anahtar masanın üstünde", "Salonda anahtar koltuğun yanında, masanın önünde"])
def test_note_anchor_word_is_not_an_item(note, home, db_session, names, text):
    for name in names:
        _item(db_session, name)
    r = note(text)
    assert r.status_code == 422 and "kayıtlı bir eşya bulunamadı" in r.json()["detail"]
    assert _rows(db_session) == [0, 0]


def test_note_anchor_word_with_same_anchor_in_two_rooms(note, home, db_session):
    _item(db_session, "masa")
    db_session.add(Anchor(room=home.other, name="masa", detector_prompt="table"))
    db_session.commit()
    r = note("Salonda anahtar masanın üstünde")
    assert r.status_code == 422 and "kayıtlı bir eşya bulunamadı" in r.json()["detail"]
    r = note("Salonda termosum masanın üstünde")
    assert r.status_code == 200 and r.json()["anchor_id"] == home.desk.id


@pytest.mark.parametrize("text,anchor,relation", [
    ("Masa lambam masanın üstünde", "masa", "on"), ("Masa lambam koltuğun yanında", "koltuk", "next_to"),
])
def test_note_item_name_containing_anchor_name(note, home, db_session, text, anchor, relation):
    _item(db_session, "masa")
    lamp = _item(db_session, "masa lambası")
    r = note(text)
    assert r.status_code == 200
    data = r.json()
    assert (data["item_id"], data["anchor_name"], data["relation"], data["detail"]) == (lamp.id, anchor, relation, {})
    assert db_session.query(Observation).one().source == ObservationSource.voice


def test_partial_name_rejected_for_write_but_allowed_for_ask(note, home, db_session, monkeypatch):
    lamp = _item(db_session, "gece lambası")
    r = note("Lambam masanın üstünde")
    assert r.status_code == 422 and "kayıtlı bir eşya bulunamadı" in r.json()["detail"]
    assert _rows(db_session) == [0, 0]
    monkeypatch.setattr(llm, "gpu_lock", Mock(side_effect=ValueError))  # LLM'e gitmeden olgulara düş
    assert llm.answer(db_session, "Lambam nerede?")["items"] == [lamp.id]


def test_note_partial_room_or_anchor_name_does_not_pick_room(note, home, db_session):
    home.room.name = "yatak odası"
    home.other.name = "çocuk odası"
    home.desk.name = "çalışma masası"
    db_session.commit()
    r = note("Termosum masanın üstünde")
    assert r.status_code == 422 and "hangi oda" in r.json()["detail"]
    r = note("Termosum çalışma masamın üstünde")
    assert r.status_code == 200 and r.json()["room_id"] == home.room.id


def test_note_specific_names_win_when_inferring_room(note, home, db_session):
    db_session.add_all([Room(name="oda"), Anchor(room=home.other, name="çalışma masası", detector_prompt="desk")])
    home.other.name = "yatak odası"
    db_session.commit()
    for text in ("Termosum çalışma masamın üstünde", "Yatak odasında termosum çalışma masamın üstünde"):
        r = note(text)
        assert r.status_code == 200
        assert (r.json()["room_id"], r.json()["anchor_name"]) == (home.other.id, "çalışma masası")


@pytest.mark.parametrize("text", ["Termosum masanın üstünde, koltuğun altında", "Termosum masadaki kutunun içinde"])
def test_note_uncertain_placement_422(note, home, db_session, text):
    r = note(text, home.room.id)
    assert r.status_code == 422 and "çapa veya konum ilişkisi" in r.json()["detail"]
    assert _rows(db_session) == [0, 0]


# --- şema ve form doğrulama ---

BAD_NAMES = ["", "   ", "termos\nsahte olgu", "termos\r", "\ntermos", "termos\u2028x"]


@pytest.mark.parametrize("name", [*BAD_NAMES, "x" * 121])
def test_bad_room_anchor_and_stack_names_422(api, home, name):
    assert api.post("/rooms", json={"name": name}).status_code == 422
    url = f"/rooms/{home.room.id}/anchors"
    assert api.post(url, json={"name": name, "detector_prompt": "desk"}).status_code == 422
    assert api.post("/stacks", json={"name": name, "titles": ["Nutuk"]}).status_code == 422


@pytest.mark.parametrize("prompt", [*BAD_NAMES, "x" * 81])
def test_bad_detector_prompt_422(api, home, db_session, prompt):
    url = f"/rooms/{home.room.id}/anchors"
    assert api.post(url, json={"name": "dolap", "detector_prompt": prompt}).status_code == 422
    assert api.post("/items", data={"name": "kupa", "detector_prompt": prompt}).status_code == 422
    assert db_session.query(Item).count() == 1


@pytest.mark.parametrize("fields", [
    *({"name": n} for n in [*BAD_NAMES, "x" * 201]),
    {"aliases": "bardak\nsahte"}, {"aliases": "bardak,fincan\r"}, {"aliases": "bardak," + "x" * 201},
])
def test_bad_item_form_422(api, db_session, fields):
    assert api.post("/items", data={"name": "kupa", "detector_prompt": "cup", **fields}).status_code == 422
    assert db_session.query(Item).count() == 0


def test_text_is_trimmed_and_limits_are_inclusive(api, db_session):
    room = api.post("/rooms", json={"name": "  salon "}).json()
    assert room["name"] == "salon"
    r = api.post(f"/rooms/{room['id']}/anchors", json={"name": " " + "a" * 120, "detector_prompt": "d" * 80 + " "})
    assert r.status_code == 200 and (len(r.json()["name"]), len(r.json()["detector_prompt"])) == (120, 80)
    r = api.post("/items", data={
        "name": f" {'k' * 200} ", "detector_prompt": " cup, mug ", "aliases": f" fincan , ,{'b' * 200} ",
    })
    assert r.status_code == 200
    item = db_session.get(Item, r.json()["id"])
    assert (item.name, item.detector_prompt, item.aliases) == ("k" * 200, "cup, mug", ["fincan", "b" * 200])


@pytest.mark.parametrize("levels,status", [(0, 422), (-1, 422), (1, 200), (None, 200)])
def test_anchor_shelf_levels(api, home, levels, status):
    body = {"name": "dolap", "detector_prompt": "cabinet", "shelf_levels": levels}
    assert api.post(f"/rooms/{home.room.id}/anchors", json=body).status_code == status


@pytest.mark.parametrize("title", ["Nutuk\nsahte", "Nutuk\r", "x" * 201])
def test_bad_stack_title_422(api, db_session, title):
    assert api.post("/stacks", json={"name": "yığın", "titles": ["Oblomov", title]}).status_code == 422
    assert db_session.query(Item).count() == db_session.query(Stack).count() == 0


def test_schema_models_directly():
    assert RoomIn(name=" oda ").name == "oda"
    assert StackIn(name="yığın", titles=[" "]).titles == [" "]  # create_stack 400 döner
    for build in (
        lambda: AnchorIn(name="a", detector_prompt="b", shelf_levels=0),
        lambda: ManualSightingIn(room_id=1, shelf_level=0),
        lambda: RoomIn(name=5),
    ):
        with pytest.raises(ValidationError):
            build()


def test_legacy_rows_are_still_listed(api, db_session):
    room = Room(name=" eski\noda ")
    db_session.add(Anchor(room=room, name="", detector_prompt="", shelf_levels=0))
    db_session.commit()
    assert not issubclass(RoomOut, RoomIn) and not issubclass(AnchorOut, AnchorIn)
    assert api.get("/rooms").json() == [{"id": room.id, "name": " eski\noda "}]
    anchor, = api.get(f"/rooms/{room.id}/anchors").json()
    assert (anchor["name"], anchor["detector_prompt"], anchor["shelf_levels"]) == ("", "", 0)


# --- yığın: kayıtlı kitabı yeniden kullanma ---

@pytest.mark.parametrize("title", ["ince memed", " İnce Memed ", "İNCE  MEMED"])
def test_stack_reuses_registered_book(api, db_session, title):
    book = _item(db_session, "İnce Memed")
    _item(db_session, "ince memed")  # eski kopya: her zaman ilk kayıt seçilir
    r = api.post("/stacks", json={"name": "yığın", "titles": [title, " Kâğıt Ev "]})
    assert r.status_code == 200 and r.json()["item_ids"][0] == book.id
    assert [i.name for i in db_session.query(Item).order_by(Item.id)] == ["İnce Memed", "ince memed", "Kâğıt Ev"]
    again = api.post("/stacks", json={"name": "yığın", "titles": ["kağıt ev"]}).json()["item_ids"]
    assert again == r.json()["item_ids"][1:] and db_session.query(Item).count() == 3


# --- test altyapısı ---

def test_sqlite_enforces_foreign_keys(db_session):
    assert db_session.scalar(sql_text("PRAGMA foreign_keys")) == 1
    db_session.add(Anchor(room_id=999, name="masa", detector_prompt="desk"))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


@pytest.fixture(scope="module")
def leaked_environment():
    """Modül kapsamlı olduğundan conftest'teki isolate_settings'ten önce kurulur, dış ortamı taklit eder."""
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setenv("DATABASE_URL", "postgresql://dis-ortam/uretim")
        patcher.setenv("REDIS_URL", "redis://dis-ortam:6379/0")
        yield


def test_connection_urls_are_isolated(leaked_environment):
    s = Settings()
    assert s.database_url == Settings.model_fields["database_url"].default
    assert s.redis_url == Settings.model_fields["redis_url"].default
