"""GPU, Redis ve Ollama olmadan kitap sırtı okuma ve değerlendirme."""

import json
from contextlib import nullcontext
from unittest import mock

import httpx
import pytest
from PIL import Image

from app import degerlendir_kitaplik as evaluation
from app.spatial import Box, merge_book_regions, shelf_band_boxes, shelf_level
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
    prompt = vlm.spine_question(["Devlet", "İrade Terbiyesi"], "shelf")
    assert "TOP to BOTTOM (or LEFT to RIGHT if vertical)" in prompt
    assert "\n- Devlet\n- İrade Terbiyesi\n\n" in prompt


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


def test_spines_no_catalog_or_valid_negative(monkeypatch):
    post = mock.Mock(return_value=response("[]"))
    monkeypatch.setattr(vlm.httpx, "post", post)
    image, box = Image.new("RGB", (200, 100)), Box(10, 10, 100, 60)
    assert vlm.read_book_spines(image, box, []) == []
    post.assert_not_called()
    assert vlm.read_book_spines(image, box, ["İnce Memed"]) == []
    post.assert_called_once()
    body = post.call_args.kwargs["json"]
    assert body["options"] == {"temperature": 0, "num_predict": 256}
    assert body["stream"] is body["think"] is False
    assert "İnce Memed" in body["messages"][0]["content"]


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
        assert v.depth_map.call_count == 1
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
    assert [c.args[1] for c in v.detect.call_args_list] == [
        ["bookshelf", "shelf"], ["book", "books"], ["bookshelf", "shelf"],
    ]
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
