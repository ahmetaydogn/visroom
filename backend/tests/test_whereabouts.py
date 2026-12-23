from datetime import datetime, timezone

from app.whereabouts import local_time


NOW = datetime(2026, 12, 16, 17, 0, tzinfo=timezone.utc)  # İstanbul 20:00


def test_utc_shown_in_istanbul_time():
    seen = datetime(2026, 12, 16, 11, 0, tzinfo=timezone.utc)
    assert local_time(seen, "Europe/Istanbul", now=NOW) == "bugün 14:00"


def test_naive_datetime_treated_as_utc():
    assert local_time(datetime(2026, 12, 16, 11, 0), "Europe/Istanbul", now=NOW) == "bugün 14:00"


def test_yesterday_and_older():
    # 15 Aralık 22:30 UTC = 16 Aralık 01:30 İstanbul: UTC'de dün, yerelde bugün.
    assert local_time(datetime(2026, 12, 15, 22, 30, tzinfo=timezone.utc), "Europe/Istanbul", now=NOW) == "bugün 01:30"
    assert local_time(datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc), "Europe/Istanbul", now=NOW) == "dün 13:00"
    assert local_time(datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc), "Europe/Istanbul", now=NOW) == "01.12.2026 13:00"


def test_strip_thinking():
    from app.llm import strip_thinking

    assert strip_thinking("hmm, düşünelim...\n</think>\n\nTermosun masanın üstünde.") == "Termosun masanın üstünde."
    assert strip_thinking("Termosun masanın üstünde.") == "Termosun masanın üstünde."


# --- Görev 1.3: veritabanı sorguları (bellekte SQLite) ---

from app.models import Anchor, Item, Observation, ObservationSource, Relation, Room, Sighting  # noqa: E402
from app.whereabouts import last_seen, most_frequent, place_title  # noqa: E402


def test_place_titles_keep_turkish_case_and_stack_order():
    assert place_title(Relation.on, "çalışma masası") == "Çalışma masasının üstünde"
    assert place_title(Relation.under, "ince sehpa") == "İnce sehpanın altında"
    assert place_title(Relation.next_to, "ışık") == "Işığın yanında"
    assert place_title(Relation.near, "TV") == "TV yakınında"
    assert place_title(Relation.inside, "raf 2", {"shelf_level": 3}) == "Raf 2, alttan 3. raf"
    assert place_title(Relation.on, "masa", {"neighbors": ["koltuk"]}) == "Masanın üstünde, koltuğun yanında"
    for position in (1, 2, 4):
        detail = {"shelf_level": 1, "stack_position": position, "stack_size": 4}
        assert place_title(Relation.inside, "kitaplık", detail) == (
            f"Kitaplıkta alttan 1. raf, yığında üstten {position}. sıra"
        )


def _seed(session):
    room = Room(name="salon")
    session.add(room)
    session.flush()
    desk = Anchor(room_id=room.id, name="çalışma masası", detector_prompt="desk")
    shelf = Anchor(room_id=room.id, name="kitaplık", detector_prompt="bookshelf", shelf_levels=4)
    item = Item(name="defter", detector_prompt="notebook", aliases=[])
    session.add_all([desk, shelf, item])
    session.flush()
    obs = Observation(room_id=room.id, source=ObservationSource.manual, status="done")
    session.add(obs)
    session.flush()

    def add(day, anchor, rel, detail=None):
        session.add(Sighting(item_id=item.id, observation_id=obs.id, anchor_id=anchor.id if anchor else None,
                             relation=rel, detail=detail or {}, seen_at=datetime(2026, 12, day, 12, tzinfo=timezone.utc)))

    return item, desk, shelf, add


def test_last_seen_ignores_uncertain(db_session):
    """Y2: sonradan gelen 'konumu belirsiz' kayıt önceki geçerli konumu ezmez."""
    item, desk, _, add = _seed(db_session)
    add(1, desk, Relation.on)
    add(5, None, None, {"neighbors": ["koltuk"]})
    db_session.commit()
    place = last_seen(db_session, item.id)
    assert place.text == "çalışma masası üstünde" and place.anchor_id == desk.id


def test_last_seen_only_uncertain_is_none(db_session):
    item, _, _, add = _seed(db_session)
    add(5, None, None)
    db_session.commit()
    assert last_seen(db_session, item.id) is None


def test_legacy_rows_without_anchor_are_ignored(db_session):
    """Çapası olmayan eski 'on' kayıtları doğru konumu gölgelemez, en sık yerlere 'konumu belirsiz' diye girmez."""
    item, desk, _, add = _seed(db_session)
    add(1, desk, Relation.on)
    for day in (2, 3, 4):
        add(day, None, Relation.on)
    db_session.commit()
    place = last_seen(db_session, item.id)
    assert (place.anchor_id, place.seen_at.day) == (desk.id, 1)
    assert [(p.text, p.count) for p in most_frequent(db_session, item.id)] == [("çalışma masası üstünde", 1)]


def test_only_legacy_rows_without_anchor_means_never_seen(db_session):
    item, _, _, add = _seed(db_session)
    add(1, None, Relation.on)
    db_session.commit()
    assert last_seen(db_session, item.id) is None and most_frequent(db_session, item.id) == []


def test_most_frequent_groups_by_shelf_level_and_skips_uncertain(db_session):
    """O4: raf katı gruplamaya ve metne girer; relation=None kayıtlar sayılmaz."""
    item, desk, shelf, add = _seed(db_session)
    for day in (1, 2, 3):
        add(day, shelf, Relation.inside, {"shelf_level": 1})
    for day in (4, 5):
        add(day, shelf, Relation.inside, {"shelf_level": 3})
    add(6, desk, Relation.on)
    for day in (7, 8, 9, 10):
        add(day, None, None)
    db_session.commit()

    places = most_frequent(db_session, item.id)
    assert [(p.text, p.count) for p in places] == [
        ("kitaplık, alttan 1. raf", 3),
        ("kitaplık, alttan 3. raf", 2),
        ("çalışma masası üstünde", 1),
    ]
    assert places[0].seen_at.day == 3
    assert all("belirsiz" not in p.text for p in places)


def test_most_frequent_tie_broken_by_recency_and_limit(db_session):
    item, desk, shelf, add = _seed(db_session)
    add(1, desk, Relation.on)
    add(2, shelf, Relation.inside, {"shelf_level": 2})
    db_session.commit()
    places = most_frequent(db_session, item.id, limit=1)
    assert [p.text for p in places] == ["kitaplık, alttan 2. raf"]
