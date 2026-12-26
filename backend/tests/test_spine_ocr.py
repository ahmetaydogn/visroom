"""Görsel modelin kaçırdığı kitapları PaddleOCR ile arama. Gerçek model ve ağ gerekmez."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from app.config import Settings, get_settings
from app.models import Anchor, Item, Observation, ObservationSource, Relation, Room, Sighting
from app.spatial import Box
from app.textmatch import match_spine_titles
from app.worker import pipeline, spine_ocr
from app.worker.spine_ocr import MATCH_RATIO, SpineReader, TextLine, decode, join_lines
from app.worker.vision import Detection, JobTimeoutException

SIZE = (400, 400)


def test_enabled_by_default_and_local(monkeypatch):
    monkeypatch.delenv("BOOK_OCR_ENABLED")
    settings = Settings()
    assert settings.book_ocr_enabled and settings.vlm_provider == "ollama"


def test_decode_collapses_repeats_and_averages_kept_steps():
    scores = np.zeros((6, 4))
    for step, (char, score) in enumerate([(1, .9), (1, .8), (0, .9), (1, .7), (2, .5), (3, .6)]):
        scores[step, char] = score
    text, score = decode(scores, ["", "a", "ş", " "])
    assert text == "aaş" and score == pytest.approx((.9 + .7 + .5 + .6) / 4)
    assert decode(np.eye(4)[[0, 0]], ["", "a", "ş", " "]) == ("", 0.0)


def test_join_lines_rebuilds_split_titles():
    stacked = [TextLine("flat", 10, 40, 60, 50, "Şeyler"), TextLine("flat", 10, 10, 60, 20, "Küçük"),
               TextLine("flat", 12, 25, 58, 35, "Masum"), TextLine("flat", 200, 10, 260, 20, "Hobbit")]
    texts = join_lines(stacked)
    assert "Küçük Masum Şeyler" in texts and not any("Hobbit" in t and t != "Hobbit" for t in texts)
    assert "BEDEN DİLİ" in join_lines([TextLine("up", 0, 10, 20, 90, "DİLİ"), TextLine("up", 2, 100, 20, 180, "BEDEN")])
    assert "BEDEN DİLİ" in join_lines([TextLine("down", 0, 10, 20, 90, "BEDEN"), TextLine("down", 2, 100, 20, 180, "DİLİ")])
    # Dik iki satır: aşağı okunan yazıda ilk satır sağda, yukarı okunanda soldadır.
    assert "Da Vinci Şifresi" in join_lines([TextLine("down", 0, 0, 20, 90, "Şifresi"), TextLine("down", 22, 0, 42, 90, "Da Vinci")])
    assert "Da Vinci Şifresi" in join_lines([TextLine("up", 0, 0, 20, 90, "Da Vinci"), TextLine("up", 22, 0, 42, 90, "Şifresi")])


@pytest.mark.parametrize("raw, title", [("SARAN", "Satranç"), ("Ca", "Çan")])
def test_ratio_rejects_measured_false_matches(raw, title):
    catalog = [(1, [title])]
    assert match_spine_titles([raw], catalog) == [1]
    assert match_spine_titles([raw], catalog, min_ratio=MATCH_RATIO) == []
    assert match_spine_titles([title.upper()], catalog, min_ratio=MATCH_RATIO) == [1]


def test_short_titles_are_left_to_the_vision_model():
    assert spine_ocr.searchable(["Aşk", "Çan", "1984", "Dune", "Aşk Elif Şafak"]) == ["1984", "Dune", "Aşk Elif Şafak"]


def test_reader_keeps_better_direction_and_skips_sure_one():
    reader = SpineReader(detector=object(), recognizer=object())
    results = iter([("ʇɐʞ", .4), ("kat", .8), ("sefiller", .95), ("yatay", .7)])
    reader._recognize = Mock(side_effect=lambda piece: next(results))
    tall, wide = np.zeros((60, 10, 3), np.uint8), np.zeros((10, 60, 3), np.uint8)
    assert reader._read_piece(tall) == ("down", "kat", .8)
    assert reader._read_piece(tall) == ("up", "sefiller", .95)  # ters yön denenmedi
    assert reader._read_piece(wide) == ("flat", "yatay", .7)
    assert all(call.args[0].shape == wide.shape for call in reader._recognize.call_args_list)


def test_text_boxes_from_heat_map():
    pytest.importorskip("cv2")
    heat = np.zeros((100, 200), np.float32)
    heat[20:30, 40:120], heat[60:70, 40:120] = .9, .4  # ikincisi eşiğin altında
    quad, = spine_ocr.text_quads(heat, 400, 100)
    (x1, y1), (x2, y2) = quad.min(axis=0), quad.max(axis=0)
    assert x1 < 80 and x2 > 236 and y1 < 20 and y2 > 29 and x2 - x1 < 200
    pixels = np.zeros((100, 400, 3), np.uint8)
    pixels[20:30, 80:240] = 255
    piece = spine_ocr.cut_quad(pixels, quad)
    assert piece.shape[1] > 5 * piece.shape[0] and piece[piece.shape[0] // 2, piece.shape[1] // 2].tolist() == [255] * 3


@pytest.fixture
def shelf(db_session, monkeypatch):
    """İki katlı kitaplık. Okuyucu her bant için sıradaki satırları döndürür, 1. kat (en alt) önce okunur."""
    settings = get_settings()
    settings.book_ocr_enabled, settings.vlm_enabled = True, False
    root = pipeline.Path(settings.media_dir)
    root.mkdir()
    room = Room(name="salon")
    case = Anchor(room=room, name="kitaplık", detector_prompt="bookshelf", shelf_levels=2)
    db_session.add_all([room, case])
    db_session.commit()
    photo = root / "salon.png"
    Image.new("RGB", SIZE, "white").save(photo)
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(photo))
    db_session.add(obs)
    db_session.commit()
    v = Mock()
    v.detect.side_effect = lambda image, prompts, **kwargs: [
        Detection("bookshelf", Box(50, 50, 350, 350), .9)] if "bookshelf" in prompts else []
    v.depth_map.return_value = None
    v.embed.return_value = []
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    reader = Mock()
    reader.read.return_value = []
    factory = Mock(return_value=reader)
    monkeypatch.setattr(spine_ocr, "SpineReader", factory)

    def book(name):
        row = Item(name=name, detector_prompt="book")
        db_session.add(row)
        db_session.commit()
        return row

    def run():
        pipeline._process_photo(db_session, obs, [])
        db_session.commit()
        return db_session.query(Sighting).order_by(Sighting.item_id).all()

    return SimpleNamespace(v=v, reader=reader, factory=factory, book=book, run=run, obs=obs, case=case, s=settings,
                           session=db_session)


def test_missing_book_is_placed_on_its_level(shelf):
    nutuk, hobbit = shelf.book("Nutuk"), shelf.book("Hobbit")
    shelf.reader.read.side_effect = [["HOBBIT"], ["NUTUK", "Yabancı"]]
    rows = {row.item_id: row for row in shelf.run()}
    assert {i: row.detail["shelf_level"] for i, row in rows.items()} == {hobbit.id: 1, nutuk.id: 2}
    row = rows[nutuk.id]
    assert (row.anchor_id, row.relation, row.confidence) == (shelf.case.id, Relation.inside, .9)
    assert row.detail["source"] == "ocr_spine" and row.bbox[0] == 50 and row.bbox[3] < 250
    bottom, top = (call.args[0] for call in shelf.reader.read.call_args_list)
    assert bottom.width == top.width == 300 and bottom.height < 300


def test_same_book_in_overlapping_bands_loses_only_its_level(shelf):
    shelf.book("Nutuk")
    shelf.reader.read.side_effect = [["NUTUK"], ["NUTUK"]]
    row, = shelf.run()
    assert row.detail == {"source": "ocr_spine"} and row.relation == Relation.inside


def test_clipped_shelf_has_no_level(shelf):
    shelf.book("Nutuk")
    shelf.v.detect.side_effect = lambda image, prompts, **kwargs: [
        Detection("bookshelf", Box(50, 50, 350, 400), .9)] if "bookshelf" in prompts else []
    shelf.reader.read.side_effect = [["NUTUK"], []]
    row, = shelf.run()
    assert "shelf_level" not in row.detail


def test_known_books_compete_but_are_not_rewritten(shelf, monkeypatch):
    dune, second = shelf.book("Dune"), shelf.book("Dune Mesihi")
    place = Sighting(item_id=dune.id, observation_id=shelf.obs.id, anchor_id=shelf.case.id, relation=Relation.inside,
                     confidence=1, seen_at=pipeline.datetime(2025, 1, 1), detail={"source": "vlm_spine"})
    monkeypatch.setattr(pipeline, "_match_frame", lambda v, frame, *args: frame.sightings.append(place))
    shelf.reader.read.side_effect = [["DUNE"], []]
    row, = shelf.run()
    assert row.item_id == dune.id and row.detail["source"] == "vlm_spine"
    assert second.id not in {r.item_id for r in shelf.run()}


@pytest.mark.parametrize("change", ["off", "no_books", "no_shelf", "short_title"])
def test_models_are_not_loaded_without_need(shelf, change):
    if change != "no_books":
        shelf.book("Aşk" if change == "short_title" else "Nutuk")
    shelf.s.book_ocr_enabled = change != "off"
    if change == "no_shelf":
        shelf.case.shelf_levels = None
        shelf.session.commit()
    assert not shelf.run()
    shelf.factory.assert_not_called()


def test_failure_is_optional_but_job_timeout_propagates(shelf, caplog):
    shelf.book("Nutuk")
    shelf.reader.read.side_effect = RuntimeError("model yok")
    assert not shelf.run() and "raflar ikinci kez okunamadı" in caplog.text
    shelf.reader.read.side_effect = JobTimeoutException("süre")
    with pytest.raises(JobTimeoutException):
        pipeline._process_photo(shelf.session, shelf.obs, [])


def test_time_limit_never_leaves_a_shelf_half_read(shelf, monkeypatch):
    shelf.book("Nutuk")
    clock = iter([0.0, 1.0, *[1000.0] * 20])
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    shelf.reader.read.side_effect = [[], ["NUTUK"]]
    row, = shelf.run()
    assert row.detail["shelf_level"] == 2 and shelf.reader.read.call_count == 2


def test_video_reads_at_most_three_frames(shelf):
    shelf.book("Nutuk")
    shelf.obs.source = ObservationSource.video
    images = [Image.new("RGB", SIZE, (shade, 0, 0)) for shade in range(0, 250, 50)]
    shelf.reader.read.side_effect = lambda strip: ["NUTUK"] if shelf.reader.read.call_count % 2 else []
    pipeline._process_video(shelf.session, shelf.obs, [], images, pipeline.datetime(2025, 1, 1))
    shelf.session.commit()
    row, = shelf.session.query(Sighting)
    assert row.detail["shelf_level"] == 1 and row.detail["video_frames"] == 3
    assert shelf.reader.read.call_count == 6 and shelf.factory.call_count == 1
