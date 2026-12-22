"""GPU, Redis ve Ollama olmadan kitap sırtı okuma ve değerlendirme."""

import base64
import io
import json
from contextlib import nullcontext
from unittest import mock

import httpx
import numpy as np
import pytest
from PIL import Image

from app import degerlendir_kitaplik as evaluation
from app.spatial import (
    Box, merge_book_regions, prefer_wider_shelf, shelf_band_boxes, shelf_level, shelf_looks_cropped,
)
from app.textmatch import match_spine_titles
from app.worker import vlm
from app.worker.vision import Detection


def test_match_spines_turkish_typos_alias_and_order():
    catalog = [(1, ["Yeraltından Notlar"]), (2, ["Kreutzer Sonat"]),
               (3, ["Oblomov", "Gonçarov"]), (4, ["İğde Çiçeği ve Gümüş Gölü"])]
    raw = ["Gonçarov", "X", "Yeraltindan Notlar", "Kreuzer Sonat", "Oblomov", "Olmayan Kitap",
           "İĞDE ÇİÇEĞİ VE GÜMÜŞ GÖLÜ", "  ", "!!!"]
    assert match_spine_titles(raw, catalog) == [3, 1, 2, 4]
    assert match_spine_titles(["Notlar Yeraltından"], catalog, 1.0) == [1]
    assert match_spine_titles(["Kreuzer Sonat"], catalog, 1.0) == []


def test_match_spines_ties_and_duplicates():
    catalog = [(5, ["Beyaz Geceler", "Gece"]), (6, ["Gece"]), (7, ["Suç ve Ceza", "Suç ve Ceza"])]
    assert match_spine_titles(["Gece", "Suç ve Ceza", "Beyaz Geceler", "Gece"], catalog) == [7, 5]
    assert match_spine_titles(["kitap"], [(1, ["kitab"]), (2, ["kital"])]) == []
    assert match_spine_titles(["a"], [(1, ["a"])]) == []


def test_match_spines_folds_turkish_letters():
    catalog = [(1, ["Beden Dili"]), (2, ["Olasılıksız"]), (3, ["Küçük Masum Şeyler"]),
               (4, ["İnsancıklar"]), (5, ["Çığ Gölü"])]
    raw = ["BEDEN DILI", "ÇLASILIKSIZ", "KÜÇÜK MASUM SEYLER", "INSANCIKLAR", "CIG GOLU"]
    assert match_spine_titles(raw, catalog) == [1, 2, 3, 4, 5]
    assert match_spine_titles(raw, catalog, min_ratio=1.0) == [1, 3, 4, 5]


def test_match_spines_finds_title_among_author_and_publisher_words():
    catalog = [(1, ["Daha"]), (2, ["Olasılıksız"]), (3, ["Beyaz Geceler"]), (4, ["Da Vinci Şifresi"])]
    raw = ["KLASIK FYODOR DOSTOYEVSKI | BEYAZ GECELER", "DAHA HAKAN GONDAY",
           "O'LASILIKSIZ Adam Fawer", "DAN BROWN DA VINCI RESİ"]
    assert match_spine_titles(raw, catalog) == [3, 1, 2, 4]
    assert match_spine_titles(raw, catalog, min_ratio=1.0) == [3, 1]


@pytest.mark.parametrize("raw, title, expected", [
    ("Siyaset ve Siyasi Bilimler", "Simyacı", []),
    ("The New York Times Best Seller", "Sefiller", []),
    ("O'LASILIKSIZ Adam Fawer", "Olasılıksız", [1]),
    ("DAHA HAKAN GONDAY", "Daha", [1]),
])
def test_match_spines_single_word_window(raw, title, expected):
    assert match_spine_titles([raw], [(1, [title])]) == expected


def test_match_spines_short_title_window_requires_stronger_match():
    # Pencerede 4/5 harf aynı. Tam başlığın olağan benzerlik eşiği korunur.
    catalog = [(1, ["Kitap"]), (2, ["Nar"])]
    assert match_spine_titles(["KITAB YAYINLARI", "NAR YAYINLARI"], catalog) == []
    assert match_spine_titles(["KITAB"], catalog) == [1]


def test_match_spines_rejects_close_books_but_not_aliases():
    raw = ["Beyaz Geceler"]
    assert match_spine_titles(raw, [(1, ["Beyaz Geceler"]), (2, ["Beyaz Geceleri"])]) == []
    assert match_spine_titles(raw, [(1, ["Beyaz Geceler", "Beyaz Geceleri"])]) == [1]


def test_shelf_looks_cropped_limits():
    size = (200, 100)
    assert shelf_looks_cropped(Box(5, 0, 190, 57), size)
    assert shelf_looks_cropped(Box(10, 5, 130, 68), size)
    assert not shelf_looks_cropped(Box(10, 6, 130, 68), size)
    assert not shelf_looks_cropped(Box(10, 5, 129, 68), size)
    assert not shelf_looks_cropped(Box(10, 5, 130, 69), size)
    assert not shelf_looks_cropped(Box(60, 20, 140, 90), size)
    assert not shelf_looks_cropped(Box(0, 0, 120, 60), (0, 100))
    assert not shelf_looks_cropped(Box(0, 0, 120, 0), (200, 0))


def test_prefer_wider_shelf_requires_both_gains():
    current = Box(0, 0, 100, 100)
    assert not prefer_wider_shelf(current, Box(0, 0, 60, 160))
    assert not prefer_wider_shelf(current, Box(0, 0, 120, 110))
    assert not prefer_wider_shelf(current, Box(0, 0, 120, 115))  # yükseklik tam %15
    assert not prefer_wider_shelf(current, Box(0, 0, 92, 125))  # alan tam %15
    assert prefer_wider_shelf(current, Box(0, 0, 100, 116))


def test_shelf_bands_bottom_up_and_clipped():
    shelf = Box(10, 20, 120, 320)
    assert shelf_band_boxes(shelf, 3) == [
        (1, Box(10, 212, 120, 320)), (2, Box(10, 112, 120, 228)), (3, Box(10, 20, 120, 128)),
    ]
    for level, band in shelf_band_boxes(shelf, 3, pad_frac=0):
        assert shelf_level(band, shelf, 3) == level
    assert shelf_band_boxes(shelf, 1) == [(1, shelf)]
    with pytest.raises(ValueError, match="levels >= 1 olmalı"):
        shelf_band_boxes(shelf, 0)


def test_book_regions_transitive_and_sorted():
    boxes = [Box(0, 0, 20, 20), Box(22, 0, 42, 20), Box(40, 0, 55, 20), Box(1, 20, 18, 38),
             Box(90, 0, 100, 10), Box(0, 80, 10, 90)]
    expected = [Box(0, 0, 55, 38), boxes[4], boxes[5]]
    assert merge_book_regions(boxes) == merge_book_regions(boxes[::-1]) == expected
    assert merge_book_regions([]) == []


def test_crop_clipped_and_scaled():
    image = Image.new("RGB", (200, 100))
    assert vlm.crop_region(image, Box(0, 50, 100, 100), 0.1).size == (110, 55)
    assert vlm.crop_region(image, Box(0, 0, 200, 100), max_side=80).size == (80, 40)


def vertical_stripes():
    # Dikey şeritlere hafif bir aydınlık geçişi ekle ki gy sıfır olmasın.
    y, x = np.indices((48, 96))
    return Image.fromarray((180 * ((x // 16) % 2) + y).astype(np.uint8))


def test_needs_vertical_rotation():
    stripes = vertical_stripes()
    assert vlm.needs_vertical_rotation(stripes)
    assert not vlm.needs_vertical_rotation(stripes.rotate(90, expand=True))
    assert not vlm.needs_vertical_rotation(Image.new("L", (20, 20), 100))
    assert not vlm.needs_vertical_rotation(Image.new("L", (1, 20)))
    assert not vlm.needs_vertical_rotation(Image.new("L", (20, 1)))
    boundary = Image.fromarray(np.array([[0, 23], [20, 43]], dtype=np.uint8))
    assert vlm.needs_vertical_rotation(boundary)
    assert not vlm.needs_vertical_rotation(boundary, min_ratio=1.16)


def test_spine_question_describes_open_ocr_in_reading_order():
    stack, shelf = vlm.spine_question(), vlm.spine_question("shelf")
    assert "LEFT to RIGHT" not in stack
    assert "LEFT to RIGHT" in shelf and "vertical" in shelf
    for prompt in (stack, shelf):
        assert "TOP to BOTTOM" in prompt and "exactly as printed" in prompt
        assert "at most once" in prompt and "Do not guess" in prompt
        assert "JSON array of strings" in prompt and "[]" in prompt


@pytest.mark.parametrize("text", [
    '<think>["Yanlış"]</think> [" Devlet ", "", "Oblomov"]',
    '```json\n["Devlet","Oblomov"]\n```',
    'Cevap ["Devlet", "Oblomov"].',
])
def test_parse_titles(text):
    assert vlm.parse_spine_list(text) == ["Devlet", "Oblomov"]


@pytest.mark.parametrize("text", [None, "", "bozuk", "[]", '["Devlet", 4]', '["a",]', '{"a":["Devlet"]}'])
def test_parse_invalid_titles(text):
    assert vlm.parse_spine_list(text) == []


def response(text):
    result = mock.Mock()
    result.json.return_value = {"message": {"content": text}}
    return result


@pytest.mark.parametrize("orientation", ["stack", "shelf"])
def test_spines_rotate_only_vertical_shelf_once(monkeypatch, orientation):
    post = mock.Mock(return_value=response("[]"))
    monkeypatch.setattr(vlm.httpx, "post", post)
    image = vertical_stripes()
    vlm.read_book_spines(image, Box(0, 0, 96, 48), ["Devlet"], orientation=orientation)
    post.assert_called_once()
    encoded, = post.call_args.kwargs["json"]["messages"][0]["images"]
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as sent:
        assert sent.format == "JPEG"
        if orientation == "shelf":
            assert sent.size == (48, 96)
            # Saat yönünün tersine dönüşte sağdaki açık şerit üste gelir.
            assert sent.getpixel((24, 8))[0] > sent.getpixel((24, 88))[0]
        else:
            assert sent.size == image.size
            assert sent.getpixel((8, 24))[0] < sent.getpixel((88, 24))[0]


@pytest.mark.parametrize("orientation", ["stack", "shelf"])
def test_spines_no_catalog_or_valid_negative(monkeypatch, orientation):
    post = mock.Mock(return_value=response("[]"))
    monkeypatch.setattr(vlm.httpx, "post", post)
    image, box = Image.new("RGB", (200, 100)), Box(10, 10, 100, 60)
    assert vlm.read_book_spines(image, box, []) == []
    post.assert_not_called()
    catalog = ["İnce Memed", "Devlet"]
    assert vlm.read_book_spines(image, box, catalog, orientation=orientation) == []
    post.assert_called_once()
    body = post.call_args.kwargs["json"]
    assert body["options"] == {"temperature": 0, "num_predict": 512, "repeat_penalty": 1.2}
    assert body["stream"] is body["think"] is False
    prompt = body["messages"][0]["content"]
    assert prompt == vlm.spine_question(orientation)
    assert all(title not in prompt for title in catalog)


def test_ask_on_keeps_original_options(monkeypatch):
    post = mock.Mock(return_value=response("yes"))
    monkeypatch.setattr(vlm.httpx, "post", post)
    assert vlm.ask_on(Image.new("RGB", (200, 100)), Box(10, 10, 100, 60), "book", "desk") is True
    assert post.call_args.kwargs["json"]["options"] == {"temperature": 0, "num_predict": 5}


@pytest.mark.parametrize("bad", [response(""), response("[bozuk]"), httpx.ConnectError("bağlanamadı")])
def test_spines_retry(monkeypatch, bad):
    post = mock.Mock(side_effect=[bad, response('["Devlet"]')])
    monkeypatch.setattr(vlm.httpx, "post", post)
    assert vlm.read_book_spines(Image.new("RGB", (20, 20)), Box(0, 0, 10, 10), ["Devlet"]) == ["Devlet"]
    assert post.call_count == 2


def test_spines_give_up_on_broken_response(monkeypatch, caplog):
    post = mock.Mock(return_value=response("bozuk"))
    monkeypatch.setattr(vlm.httpx, "post", post)
    assert vlm.read_book_spines(Image.new("RGB", (20, 20)), Box(0, 0, 10, 10), ["Devlet"]) == []
    assert post.call_count == 2 and "geçerli yanıt alınamadı" in caplog.text


def test_stack_score_partial_order():
    expected = ["A", "B", "C"]
    score = evaluation.score_stack_prediction(expected, ["A", "D", "C"])
    assert (score["tp"], score["fp"], score["fn"]) == (2, 1, 1)
    assert score["sira_dogru"] and not score["tam_eslesme"]
    assert not evaluation.score_stack_prediction(expected, ["C", "B"])["sira_dogru"]
    assert evaluation.score_stack_prediction(expected, expected)["tam_eslesme"]


def test_shelf_wrong_level_and_summary():
    shelf = evaluation.score_shelf_prediction({"1": ["A", "B"]}, {1: ["A"], 2: ["B", "C"]})
    assert (shelf["tp"], shelf["fp"], shelf["fn"]) == (1, 2, 1)
    assert shelf["raf_dogrulugu"] == 0.5 and shelf["halusinasyon"] == 1
    assert shelf["raflar"]["1"]["fn"] == 1
    assert evaluation.score_shelf_prediction({}, {})["tam_eslesme"]
    assert evaluation.score_shelf_prediction({}, {2: ["C"]})["fp"] == 1
    stack = evaluation.score_stack_prediction(["A"], ["A"])
    summary = evaluation.summarize_book_eval([dict(shelf, vlm_sn=4, vlm_cagri=2), dict(stack, vlm_sn=5)])
    assert (summary["tp"], summary["fp"], summary["fn"]) == (2, 2, 1)
    assert summary["kesinlik"] == 0.5 and summary["duyarlilik"] == pytest.approx(2 / 3)
    assert summary["f1"] == pytest.approx(4 / 7)
    assert summary["halusinasyon"] == 1 and summary["ortalama_vlm_sn"] == 3
    assert evaluation.summarize_book_eval([])["f1"] == 0


@pytest.mark.parametrize("alternatives, expected", [
    ([Box(0, 0, 200, 55), Box(0, 45, 200, 98)], Box(0, 0, 200, 98)),
    ([], Box(0, 0, 180, 60)),
    ([Box(0, 0, 100, 95)], Box(0, 0, 180, 60)),
    ([Box(0, 0, 200, 65)], Box(0, 0, 180, 60)),
])
def test_evaluation_cropped_shelf_fallback(tmp_path, alternatives, expected):
    path = tmp_path / "raf.png"
    Image.new("RGB", (200, 100)).save(path)
    v = mock.Mock()
    v.depth_map.return_value = None
    v.detect.side_effect = [
        [Detection("shelf", Box(0, 0, 100, 60), .9), Detection("bookcase", Box(80, 0, 180, 60), .8)],
        [Detection("bookshelf", box, .7) for box in alternatives],
    ]
    regions = evaluation._regions(v, path, {"tur": "kitaplik", "raf_sayisi": 1})
    assert regions == [(1, expected)]
    assert v.detect.call_args_list == [
        mock.call(mock.ANY, evaluation.SHELF_PROMPTS),
        mock.call(mock.ANY, evaluation.SHELF_PROMPTS, imgsz=640),
    ]
    v.depth_map.assert_not_called()  # worker yedeği derinlikten önce, derinliksiz seçer


@pytest.mark.parametrize("draw", [True, False])
def test_evaluation_two_stages(tmp_path, monkeypatch, draw):
    labels = {
        "_katalog": ["İrade Terbiyesi", "Devlet"], "_es_anlamlilar": {"Devlet": ["Platon"]},
        "masa.png": {"tur": "yigin", "kutu": [1, 1, 50, 60], "beklenen": ["Devlet"]},
        "raf.png": {"tur": "kitaplik", "raf_sayisi": 2, "raflar": {"2": ["İrade Terbiyesi"]}},
        "uzak.png": {"tur": "yigin", "beklenen": []},
        "bos.png": {"tur": "kitaplik", "raf_sayisi": 4, "raflar": {}},
    }
    for name in ("masa", "raf", "uzak", "bos"):
        Image.new("RGB", (200, 100)).save(tmp_path / f"{name}.png")
    (tmp_path / "beklenen.json").write_text(json.dumps(labels), encoding="utf-8")
    v = mock.Mock()
    v.detect.side_effect = [[Detection("shelf", Box(0, 0, 200, 100), .8)],
                            [Detection("books", Box(10, 20, 70, 70), .7)], []]
    v.depth_map.return_value = None
    answers = iter([["Platon"], [], ["İrade Terbiyesi"], []])

    def read(image, box, names, **kwargs):
        v.unload.assert_called_once()
        v.unload_detector.assert_not_called()
        v.unload_depth.assert_not_called()
        v.depth_map.assert_not_called()
        assert names == ["İrade Terbiyesi", "Devlet"]
        return next(answers)

    monkeypatch.setattr(evaluation, "Vision", lambda: v)
    monkeypatch.setattr(evaluation, "gpu_lock", nullcontext)
    monkeypatch.setattr(evaluation, "unload_ollama_if_loaded", mock.Mock())
    monkeypatch.setattr(evaluation, "read_book_spines", read)
    evaluation.main([str(tmp_path)] + ([] if draw else ["--no-draw"]))
    report = json.loads((tmp_path / "kitaplik_ozet.json").read_text(encoding="utf-8"))
    assert report["ozet"]["tp"] == 2 and report["ozet"]["f1"] == 1
    assert report["ozet"]["bolge_bulunamadi"] == 1 and report["ozet"]["tam_eslesme"] == 3
    shelf_prompts = ["bookshelf", "bookcase", "shelf", "shelving unit"]
    assert [c.args[1] for c in v.detect.call_args_list] == [shelf_prompts, ["book", "books"], shelf_prompts]
    assert (tmp_path / "kitaplik_gorsel" / "raf_kitaplik.jpg").exists() == draw


def test_missing_expected_title_keeps_catalog_closed(tmp_path, monkeypatch, capsys):
    labels = {"_katalog": ["Oblomov"],
              "a.png": {"tur": "yigin", "kutu": [0, 0, 50, 50], "beklenen": ["Devlet"]}}
    Image.new("RGB", (50, 50)).save(tmp_path / "a.png")
    (tmp_path / "beklenen.json").write_text(json.dumps(labels), encoding="utf-8")
    monkeypatch.setattr(evaluation, "Vision", mock.Mock())
    monkeypatch.setattr(evaluation, "gpu_lock", nullcontext)
    monkeypatch.setattr(evaluation, "unload_ollama_if_loaded", mock.Mock())
    read = mock.Mock(return_value=["Devlet"])
    monkeypatch.setattr(evaluation, "read_book_spines", read)
    report = evaluation.evaluate(tmp_path, draw=False)
    assert "Devlet" in capsys.readouterr().out
    assert read.call_args.args[2] == ["Oblomov"]
    assert report["ozet"]["fn"] == 1
