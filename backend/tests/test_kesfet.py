"""app.kesfet saf yardımcıları: GPU'suz."""

import json

import numpy as np
import pytest
from PIL import Image

from app import config, gpulock, spatial
from app.kesfet import (
    DEFAULT_ITEMS,
    DEFAULT_SYNONYMS,
    DRAFT_STATUS,
    ROOM_ANCHOR_GROUPS,
    ROOM_SHELF_GROUPS,
    SCORE_NO_ANCHOR,
    build_draft_labels,
    dedupe_room_anchors,
    list_photos,
    pick_informative,
    pick_room_subsets,
    prompt_to_item,
    scan_folder,
    summarize_room_scan,
    summarize_scan,
    synonyms_for,
    verdict_kind,
)
from app.spatial import Box
from app.worker import vision, vlm
from app.worker.vision import Detection


def det(prompt, conf=0.5, rel="on", vlm_aday=False, counts=None, **extra):
    d = {"istem": prompt, "guven": conf, "iliski": rel, "vlm_aday": vlm_aday,
         "istem_sayilari": counts or {prompt: 1}}
    d.update(extra)
    return d


def rec(photo, anchor=True, **items):
    return {
        "foto": photo,
        "capa": {"istem": "desk", "guven": 0.8, "parca": 1} if anchor else None,
        "esyalar": items,
    }


def sample_records():
    return [
        rec("a.jpg", laptop=det("laptop", 0.9), cup=det("mug", 0.6)),
        rec("b.jpg", anchor=False, laptop=det("laptop", 0.7, rel=None)),
        rec("c.jpg", microphone=det("boom mic", 0.3, rel="not_on", vlm_aday=True,
                                    counts={"boom mic": 1, "microphone": 2}),
            cup=det("cup", 0.4, rel="not_on", vlm_aday=True)),
        rec("d.jpg", cup=det("mug", 0.8)),
    ]


# --- varsayılanlar ---

def test_default_synonyms_have_unique_prompts():
    syn = synonyms_for(DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    allp = [p for ps in syn.values() for p in ps]
    assert len(allp) == len(set(allp)), "bir istem iki eşyaya ait olmamalı"
    assert set(DEFAULT_SYNONYMS) <= set(DEFAULT_ITEMS)
    owner = prompt_to_item(syn)
    assert owner["boom mic"] == "microphone"
    assert owner["bottle"] == "water bottle"
    assert owner["wallet"] == "wallet"  # eşanlamlısı olmayan kendi adıyla


def test_prompt_to_item_first_sorted_item_wins():
    assert prompt_to_item({"b": ["bottle"], "a": ["bottle", "x"]}) == {"bottle": "a", "x": "a"}


def test_list_photos_skips_outputs_and_non_images(tmp_path):
    for name in ["b.jpg", "a.PNG", "c.webp", "d.jpeg", "kaynak.json", "a_sonuc.jpg", "b_kesif.jpg", "not.txt"]:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "kesif_gorsel").mkdir()
    (tmp_path / "kesif_gorsel" / "e.jpg").write_bytes(b"x")
    assert [p.name for p in list_photos(tmp_path)] == ["a.PNG", "b.jpg", "c.webp", "d.jpeg"]


# --- summarize_scan ---

def test_summarize_anchor_rate_and_missing_list():
    s = summarize_scan(sample_records())
    assert s["toplam_foto"] == 4
    assert s["masa_bulunan"] == 3
    assert s["masa_orani"] == 0.75
    assert s["masa_yok"] == ["b.jpg"]
    assert s["capa_istemi"] == {"desk": 3}


def test_summarize_synonym_breakdown():
    s = summarize_scan(sample_records())
    cup = s["esyalar"]["cup"]
    assert cup["foto"] == 3
    assert cup["en_iyi_istem"] == {"mug": 2, "cup": 1}
    assert cup["ortalama_guven"] == round((0.6 + 0.4 + 0.8) / 3, 3)
    mic = s["esyalar"]["microphone"]
    assert mic["en_iyi_istem"] == {"boom mic": 1}
    # Tüm kutular: hangi kelimenin kaç kez tuttuğu (en iyi olmasa da).
    assert mic["tum_istem_kutulari"] == {"microphone": 2, "boom mic": 1}


def test_summarize_geometry_counts():
    s = summarize_scan(sample_records())
    assert s["geometri"] == {"on": 3, "not_on": 2, "masasiz": 1, "vlm_aday": 2}
    lap = s["esyalar"]["laptop"]
    assert (lap["on"], lap["not_on"], lap["masasiz"], lap["vlm_aday"]) == (1, 0, 1, 0)
    assert "vlm" not in s  # VLM çalışmadıysa bölüm yok


def test_summarize_lists_undetected_items_with_zero():
    s = summarize_scan(sample_records(), items=["wallet", "laptop"])
    assert s["esyalar"]["wallet"]["foto"] == 0
    assert s["esyalar"]["wallet"]["ortalama_guven"] is None
    assert s["esyalar"]["wallet"]["en_iyi_istem"] == {}
    # foto sayısına göre azalan sıra: sıfırlar sonda
    assert list(s["esyalar"])[-1] == "wallet"
    assert list(s["esyalar"])[0] == "cup"


def test_summarize_vlm_answers_counted():
    records = [rec("x.jpg", cup=det("cup", rel="not_on", vlm_aday=True, vlm=True),
                   pen=det("pen", rel="not_on", vlm_aday=True, vlm=None))]
    s = summarize_scan(records)
    assert s["vlm"] == {"soruldu": 2, "evet": 1, "belirsiz": 1}


def test_summarize_empty():
    s = summarize_scan([])
    assert s["toplam_foto"] == 0 and s["masa_orani"] == 0.0 and s["esyalar"] == {}


def test_summary_is_json_serializable():
    json.dumps(summarize_scan(sample_records(), items=list(DEFAULT_ITEMS)), ensure_ascii=False)


# --- pick_informative ---

def test_pick_informative_priority_order():
    picks = pick_informative(sample_records(), limit=10)
    names = [p["foto"] for p in picks]
    assert names[0] == "b.jpg"  # masa yok en üstte
    assert picks[0]["puan"] >= SCORE_NO_ANCHOR
    assert "masa bulunamadı" in picks[0]["nedenler"]
    assert names[1] == "c.jpg"  # not_on + çoklu VLM + mikrofon
    reasons = " ".join(picks[1]["nedenler"])
    assert "not_on" in reasons and "VLM" in reasons and "mikrofon" in reasons
    assert set(names) == {"a.jpg", "b.jpg", "c.jpg", "d.jpg"}


def test_pick_informative_limit_and_determinism():
    records = sample_records()
    a = pick_informative(records, limit=2)
    b = pick_informative(list(reversed(records)), limit=2)
    assert a == b
    assert len(a) == 2
    assert pick_informative(records, limit=0) == []


def test_pick_informative_ties_broken_by_name():
    records = [rec(n, cup=det("cup")) for n in ["z.jpg", "m.jpg", "a.jpg"]]
    assert [p["foto"] for p in pick_informative(records, limit=3)] == ["a.jpg", "m.jpg", "z.jpg"]


def test_pick_informative_rare_item_bonus():
    records = [rec(f"{i:02}.jpg", cup=det("cup")) for i in range(20)]
    records.append(rec("99.jpg", cup=det("cup"), wallet=det("wallet")))
    top = pick_informative(records, limit=1)[0]
    assert top["foto"] == "99.jpg"
    assert any("nadir" in r and "wallet" in r for r in top["nedenler"])


def test_pick_informative_single_vlm_candidate_not_bonus():
    one = rec("one.jpg", cup=det("cup", rel="on", vlm_aday=True))
    two = rec("two.jpg", cup=det("cup", rel="on", vlm_aday=True), pen=det("pen", rel="on", vlm_aday=True))
    filler = [rec(f"f{i}.jpg", cup=det("cup"), pen=det("pen")) for i in range(10)]
    picks = {p["foto"]: p for p in pick_informative([one, two] + filler, limit=20)}
    assert picks["two.jpg"]["puan"] > picks["one.jpg"]["puan"] == 0


# --- build_draft_labels ---

def test_draft_format_and_status():
    records = sample_records()
    draft = build_draft_labels(records, ["c.jpg", "a.jpg"], DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    assert list(draft)[0] == "_durum"
    assert draft["_durum"] == DRAFT_STATUS
    assert "TASLAK" in draft["_durum"] and "ONAY" in draft["_durum"]
    assert draft["a.jpg"] == {"cup": "on", "laptop": "on"}
    assert draft["c.jpg"] == {"cup": "not_on", "microphone": "not_on"}
    assert draft["_esyalar"] == {"cup": "kupa", "laptop": "bilgisayar", "microphone": "mikrofon"}
    assert draft["_istemler"]["microphone"] == DEFAULT_SYNONYMS["microphone"]
    assert "laptop" not in draft["_istemler"]  # eşanlamlısı yok: degerlendir eşya adını kullanır
    assert "b.jpg" not in draft and "d.jpg" not in draft  # yalnızca seçilenler
    json.dumps(draft, ensure_ascii=False)


def test_draft_is_readable_by_degerlendir_conventions():
    """degerlendir.py: "_" ile başlayan anahtarları atlar, fotoğraf değerleri eşya -> on/not_on sözlüğüdür."""
    draft = build_draft_labels(sample_records(), ["a.jpg", "b.jpg", "c.jpg"], DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    for key, value in draft.items():
        if key.startswith("_"):
            continue
        assert isinstance(value, dict)
        assert set(value.values()) <= {"on", "not_on"}
        assert set(value) <= set(draft["_esyalar"])


def test_draft_notes_for_missing_anchor_and_vlm():
    draft = build_draft_labels(sample_records(), ["b.jpg", "c.jpg", "a.jpg"], DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    assert draft["b.jpg"] == {"laptop": "not_on"}
    assert "masa bulunamadı" in draft["_notlar"]["b.jpg"]
    assert "cup" in draft["_notlar"]["c.jpg"] and "microphone" in draft["_notlar"]["c.jpg"]
    assert "a.jpg" not in draft["_notlar"]


def test_draft_uses_vlm_yes_as_on():
    records = [rec("x.jpg", cup=det("cup", rel="not_on", vlm_aday=True, vlm=True),
                   pen=det("pen", rel="not_on", vlm_aday=True, vlm=False))]
    draft = build_draft_labels(records, ["x.jpg"], DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    assert draft["x.jpg"] == {"cup": "on", "pen": "not_on"}
    assert "_notlar" not in draft  # VLM cevap verdi: belirsiz değil


def test_draft_empty_photo_and_unknown_selection():
    records = [rec("bos.jpg")]
    draft = build_draft_labels(records, ["bos.jpg", "yok.jpg"], DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    assert draft["bos.jpg"] == {}
    assert "hiç eşya" in draft["_notlar"]["bos.jpg"]
    assert "yok.jpg" not in draft


# --- O10: --vlm sonrası çizim rengi güncel karardan gelir ---

def test_verdict_kind_geometry_only():
    assert verdict_kind(det("cup", rel="on")) == "on"
    assert verdict_kind(det("cup", rel="not_on")) == "not_on"
    assert verdict_kind(det("cup", rel=None)) == "masasiz"


def test_verdict_kind_vlm_candidate_without_answer_stays_orange():
    assert verdict_kind(det("cup", rel="not_on", vlm_aday=True)) == "vlm"  # --vlm verilmedi: "vlm" anahtarı yok
    assert verdict_kind(det("cup", rel="not_on", vlm_aday=True, vlm=None)) == "vlm"  # VLM belirsiz


def test_verdict_kind_vlm_answer_overrides_geometry():
    assert verdict_kind(det("cup", rel="not_on", vlm_aday=True, vlm=True)) == "on"
    assert verdict_kind(det("cup", rel="not_on", vlm_aday=True, vlm=False)) == "not_on"


def test_verdict_kind_ignores_vlm_field_when_not_candidate():
    """Aday olmayan eşyada geometri geçerli (VLM'e hiç sorulmadı)."""
    assert verdict_kind(det("cup", rel="not_on", vlm_aday=False, vlm=True)) == "not_on"


# --- çok çapalı oda keşfi ---

def test_room_prompts_are_disjoint():
    prompts = [p for group in ROOM_ANCHOR_GROUPS.values() for p in group]
    assert len(prompts) == len(set(prompts))
    assert set(prompts).isdisjoint(prompt_to_item(synonyms_for(DEFAULT_ITEMS, DEFAULT_SYNONYMS)))
    assert set(prompts).isdisjoint(DEFAULT_ITEMS)
    assert ROOM_SHELF_GROUPS == {"bookshelf"}


def test_dedupe_room_anchors_uses_iou_and_confidence():
    desk = Box(0, 0, 100, 100)
    table = Box(0, 0, 100, 50)  # IoU tam 0.5
    shelf = Box(1, 0, 101, 100)
    chair = Box(70, 0, 170, 100)
    anchors = {"desk": desk, "table": table, "chair": chair}
    confs = {"desk": 0.7, "table": 0.8, "chair": 0.6, "bookshelf": 0.9}
    assert dedupe_room_anchors(anchors, confs) == {"table": table, "chair": chair}
    assert dedupe_room_anchors(anchors, confs, 0.51) == anchors
    assert dedupe_room_anchors({"desk": desk, "bookshelf": shelf}, confs) == {"bookshelf": shelf}
    assert dedupe_room_anchors({}, {}) == {}


def room(photo, keys, links=(), total=0, inside=0, stacks=0):
    return {
        "foto": photo,
        "capalar": {key: {"guven": 0.8} for key in keys},
        "kitap_istatistik": {"toplam_kitap": total, "raf_ici_kitap": inside, "yigin_sayisi": stacks},
        "esyalar": {item: det(item, rel=rel, capa=key, iliski_ham=rel) for item, key, rel in links},
    }


def test_summarize_room_scan():
    records = [
        room("a", ["desk", "bookshelf"], [("book", "bookshelf", "inside"), ("cup", "desk", "on")], 3, 2),
        room("b", ["bed", "desk"], [("cup", "bed", "on"), ("shoe", "desk", "under")]),
        room("c", ["bookshelf"]),
        room("d", [], [("cup", None, None)]),
    ]
    s = summarize_room_scan(records, ["wallet"])
    assert (s["toplam_foto"], s["capali_foto"], s["capasiz_foto"]) == (4, 3, 1)
    assert s["capa_sayilari"] == {"desk": 2, "bed": 1, "bookshelf": 2}
    assert (s["coklu_capa_foto"], s["kitaplikli_foto"], s["raf_ici_kitapli_foto"]) == (2, 2, 1)
    assert s["iliski_dagilimi"] == {"desk:on": 1, "desk:under": 1, "bed:on": 1, "bookshelf:inside": 1}
    assert s["esyalar"]["cup"]["foto"] == 3 and s["esyalar"]["cup"]["oran"] == 0.75
    assert s["esyalar"]["wallet"]["foto"] == 0
    assert summarize_room_scan([])["capali_foto"] == 0
    json.dumps(s)


def test_room_subsets_filter_score_and_sort():
    keys = ["desk", "bed", "bookshelf"]
    desk = [("book", "desk", "on"), ("cup", "desk", "on")]
    mixed = [("book", "desk", "on"), ("cup", "bed", "on")]
    records = [
        room("bos", ["desk", "bed", "chair", "table"]),
        room("tek_esya", keys, mixed[:1]),
        room("tek_capa", ["desk"], desk, total=99, stacks=20),
        room("masa", keys, desk, total=4),
        room("raf", keys, desk, total=4, inside=3),
        room("yigin", keys, desk, total=4, inside=3, stacks=1),
        room("z", keys, mixed),
        room("a", keys, mixed),
    ]
    picks = pick_room_subsets(records, limit=2)
    assert picks == pick_room_subsets(records[::-1], limit=2)
    assert [p["foto"] for p in picks["kitapliklar"]] == ["yigin", "raf"]
    assert [p["foto"] for p in picks["coklu_capa_odalar"]] == ["a", "z"]
    all_rooms = pick_room_subsets(records)["coklu_capa_odalar"]
    assert {p["foto"] for p in all_rooms} == {"a", "z", "masa", "raf", "yigin"}
    assert all(p["nedenler"] for p in all_rooms)
    assert pick_room_subsets(records, 0) == {"kitapliklar": [], "coklu_capa_odalar": []}


@pytest.mark.parametrize(("key", "relation"), [("bed", "on"), ("table", "on"), ("bookshelf", "inside")])
def test_room_bonus_with_equal_diversity(key, relation):
    keys = ["desk", key]
    records = [
        room("a", keys, [("cup", "desk", "on"), ("book", "desk", "under")]),
        room("b", keys, [("cup", "desk", "on"), ("book", key, relation)]),
    ]
    assert pick_room_subsets(records, limit=1)["coklu_capa_odalar"][0]["foto"] == "b"


@pytest.fixture
def scan_scene(tmp_path, monkeypatch):
    """Gerçek küçültme, geometri, çizim ve dosya çıktısı. Yalnızca model çağrılarını taklit et."""
    events = []
    objects = []
    Image.new("RGB", (800, 600)).save(tmp_path / "oda.png")

    class FakeVision:
        def detect(self, image, prompts, *, imgsz=None):
            assert image.size == (400, 300)
            events.append("detect" if imgsz is None else (imgsz, set(prompts)))
            return [obj for obj in objects if obj.prompt in prompts]

        def unload_detector(self):
            events.append("unload_detector")

        def depth_map(self, image):
            events.append("depth")
            return np.ones((image.height, image.width))

        def unload_depth(self):
            events.append("unload_depth")

        def unload(self):
            events.append("unload")

    monkeypatch.setattr(config, "get_settings", lambda: config.Settings(max_image_side=400))
    monkeypatch.setattr(vision, "Vision", FakeVision)
    monkeypatch.setattr(gpulock, "unload_ollama_if_loaded", lambda url: events.append("ollama"))
    monkeypatch.setattr(vlm, "ask_on", lambda *args: pytest.fail("VLM çağrısı beklenmiyor"))
    return objects, events


def test_room_scan_outputs_and_all_books(tmp_path, scan_scene):
    objects, events = scan_scene
    objects.extend([
        Detection("desk", Box(0, 100, 180, 290), 0.6),
        Detection("nightstand", Box(0, 100, 180, 290), 0.9),
        Detection("shelf", Box(200, 0, 310, 290), 0.8),
        Detection("bookshelf", Box(300, 0, 390, 290), 0.7),
        Detection("book", Box(320, 50, 360, 70), 0.9),
        Detection("book", Box(320, 70, 360, 90), 0.4),
        Detection("book", Box(20, 70, 60, 110), 0.6),
        Detection("cup", Box(70, 70, 100, 110), 0.7),
        Detection("shoe", Box(90, 220, 150, 280), 0.8),
    ])
    draft = tmp_path / "beklenen_taslak.json"
    draft.write_bytes(b"eski")
    report = scan_folder(tmp_path, room_mode=True)
    assert events == [
        "ollama", "detect", "detect",
        (640, {"desk", "table", "coffee table", "nightstand", "bed", "chair", "carpet", "rug"}),
        "depth", "unload",
    ]
    assert report["mod"] == "oda" and report["ayarlar"]["limit"] == 15
    assert json.loads((tmp_path / "kesif_ozet.json").read_text(encoding="utf-8")) == report
    assert draft.read_bytes() == b"eski"
    assert report["kitapliklar"][0]["foto"] == report["coklu_capa_odalar"][0]["foto"] == "oda.png"
    record, = report["kayitlar"]
    assert set(record["capalar"]) == {"table", "bookshelf"}
    assert record["capalar"]["bookshelf"] == {"istem": "shelf", "guven": 0.8, "parca": 2, "kutu": [400, 0, 780, 580]}
    assert record["kitap_istatistik"] == {"toplam_kitap": 3, "raf_ici_kitap": 2, "yigin_sayisi": 1, "en_buyuk_yigin": 2}
    assert record["esyalar"]["book"]["kutu"] == [640, 100, 720, 140]
    assert record["esyalar"]["book"]["iliski"] == "inside"
    assert report["ozet"]["iliski_dagilimi"] == {"bookshelf:inside": 1, "table:on": 1, "table:under": 1}
    with Image.open(tmp_path / "kesif_gorsel/oda_kesif.jpg") as img:
        assert img.size == (400, 300)


def test_room_scan_vlm_after_unload(tmp_path, scan_scene, monkeypatch):
    objects, events = scan_scene
    objects.extend([
        Detection("bed", Box(0, 80, 200, 290), 0.8),
        Detection("shoe", Box(50, 220, 90, 260), 0.7),
        Detection("book", Box(50, 60, 90, 95), 0.7),
    ])

    def ask(image, box, item, anchor):
        assert events[-1] == "unload" and (item, anchor) == ("shoe", "bed")
        assert box.mask is None and box.support is None
        return True

    monkeypatch.setattr(vlm, "ask_on", ask)
    report = scan_folder(tmp_path, room_mode=True, use_vlm=True, draw_all=True)
    shoe = report["kayitlar"][0]["esyalar"]["shoe"]
    assert shoe["iliski_ham"] == "under" and shoe["iliski"] == "on"
    assert report["ozet"]["iliski_dagilimi"] == {"bed:on": 2}
    assert report["kayitlar"][0]["kitap_istatistik"]["en_buyuk_yigin"] == 0
    assert not report["coklu_capa_odalar"] and (tmp_path / "kesif_gorsel/oda_kesif.jpg").exists()
    assert not (tmp_path / "beklenen_taslak.json").exists()


def test_room_shelf_precedes_desk_and_skips_vlm(tmp_path, scan_scene):
    objects, _ = scan_scene
    objects.extend([
        Detection("desk", Box(0, 100, 350, 290), 0.9),
        Detection("bookshelf", Box(0, 0, 100, 200), 0.8),
        Detection("book", Box(30, 80, 80, 110), 0.7),  # Kutuya göre masanın da üstünde.
        Detection("shoe", Box(355, 180, 395, 220), 0.8),
    ])
    report = scan_folder(tmp_path, room_mode=True, use_vlm=True)
    assert report["ozet"]["iliski_dagilimi"] == {"bookshelf:inside": 1, "desk:next_to": 1}


def test_room_support_excludes_shelf_anchors_and_distractors(tmp_path, scan_scene, monkeypatch):
    objects, _ = scan_scene
    mask = np.ones((300, 400), dtype=bool)
    objects.extend([
        Detection("desk", Box(0, 80, 150, 290, mask=mask), 0.8),
        Detection("shelf", Box(250, 0, 400, 290, mask=mask), 0.8),
        Detection("lamp", Box(50, 10, 90, 100), 0.7),
        Detection("keyboard", Box(10, 110, 90, 140), 0.7),
    ])
    calls = []

    def chain(anchor, others, depth):
        calls.append((anchor.x1, [b.x1 for b in others]))
        return anchor.mask

    monkeypatch.setattr(spatial, "support_chain", chain)
    scan_folder(tmp_path, room_mode=True, limit=0)
    assert calls == [(0, [10])]
    assert not list((tmp_path / "kesif_gorsel").iterdir())


def test_scan_default_keeps_desk_schema(tmp_path, scan_scene):
    objects, events = scan_scene
    objects.extend([
        Detection("table", Box(0, 100, 180, 290), 0.8),
        Detection("bed", Box(200, 0, 390, 290), 0.7),
        Detection("shoe", Box(90, 220, 150, 280), 0.8),
    ])
    report = scan_folder(tmp_path)
    assert events == ["ollama", "detect", "detect", (640, {"desk", "table", "carpet", "rug"}), "depth", "unload"]
    assert set(report) == {"klasor", "tarih", "ayarlar", "ozet", "secilenler", "kayitlar"}
    assert report["ayarlar"]["limit"] == 10 and "nightstand" not in report["ayarlar"]["istemler"]
    record, = report["kayitlar"]
    assert record["capa"] == {"istem": "table", "guven": 0.8, "parca": 1}
    assert record["diger_capalar"] == {"bed": 1} and "capalar" not in record
    assert record["esyalar"]["shoe"] == det("shoe", 0.8, "not_on", True, iliski_ham="under", kutu=[180, 440, 300, 560])
    assert (tmp_path / "beklenen_taslak.json").exists()
