"""Kişisel eşya değerlendirme aracı: saf eşik mantığı ve sahte Vision ile uçtan uca akış (GPU'suz)."""

import json
import math

import pytest
from PIL import Image

from app import degerlendir_esya as de
from app.config import get_settings
from app.spatial import Box
from app.worker.vision import Detection

# --- sweep_thresholds ---------------------------------------------------------


def test_sweep_clean_separation():
    rows = de.sweep_thresholds([0.1, 0.2], [0.5, 0.7])
    assert [r["esik"] for r in rows] == de.DEFAULT_THRESHOLDS
    by = {r["esik"]: r for r in rows}
    assert by[0.35] == {
        "esik": 0.35, "tp": 2, "fn": 0, "fp": 0, "tn": 2, "duyarlilik": 1.0, "kesinlik": 1.0, "f1": 1.0,
    }
    assert (by[0.15]["tp"], by[0.15]["fn"]) == (1, 1)
    assert (by[0.60]["fp"], by[0.60]["tn"]) == (1, 1)


def test_sweep_overlap():
    (row,) = de.sweep_thresholds([0.2, 0.4, 0.6], [0.3, 0.8], [0.45])
    assert (row["tp"], row["fn"], row["fp"], row["tn"]) == (2, 1, 1, 1)
    assert row["duyarlilik"] == row["kesinlik"] == row["f1"] == 0.667


def test_sweep_empty_lists():
    (row,) = de.sweep_thresholds([], [], [0.3])
    assert row == {"esik": 0.3, "tp": 0, "fn": 0, "fp": 0, "tn": 0, "duyarlilik": 0.0, "kesinlik": 0.0, "f1": 0.0}
    assert de.sweep_thresholds([0.1], [0.2], []) == []


def test_sweep_boundary_is_inclusive():
    (row,) = de.sweep_thresholds([0.35], [0.35], [0.35])
    assert (row["tp"], row["fp"]) == (1, 1)


# --- recommend_threshold ------------------------------------------------------


def test_recommend_midpoint_when_clean():
    rec = de.recommend_threshold([0.1, 0.2], [0.5, 0.4])
    assert rec["onerilen_esik"] == pytest.approx(0.3)
    assert rec["bosluk"] == pytest.approx(0.2)
    assert rec["ortusme"] is False
    (row,) = de.sweep_thresholds([0.1, 0.2], [0.5, 0.4], [rec["onerilen_esik"]])
    assert (row["tp"], row["fp"]) == (2, 0)


def test_recommend_tiny_gap_survives_rounding():
    pos, neg = [0.30001], [0.30002]
    (row,) = de.sweep_thresholds(pos, neg, [de.recommend_threshold(pos, neg)["onerilen_esik"]])
    assert (row["tp"], row["fp"]) == (1, 0)


def test_recommend_overlap_warns_and_gives_zero_fp_alternative():
    pos, neg = [0.1, 0.2, 0.4], [0.3, 0.8, 0.9]
    rec = de.recommend_threshold(pos, neg)
    assert rec["ortusme"] is True and "UYARI" in rec["aciklama"]
    assert rec["bosluk"] == pytest.approx(-0.1)
    best, safe = de.sweep_thresholds(pos, neg, [rec["onerilen_esik"], rec["sifir_fp_esik"]])
    assert (best["tp"], best["fp"]) == (3, 1)
    assert (safe["tp"], safe["fp"]) == (2, 0) and rec["sifir_fp_tp"] == 2


def test_recommend_overlap_avoids_many_false_positives():
    """Tek bir uzak pozitif için onlarca yanlış eşleşme kabul edilmez."""
    pos, neg = [0.1, 0.15, 0.2, 0.7], [0.4 + i / 100 for i in range(20)]
    rec = de.recommend_threshold(pos, neg)
    (row,) = de.sweep_thresholds(pos, neg, [rec["onerilen_esik"]])
    assert (row["tp"], row["fp"]) == (3, 0)
    assert rec["onerilen_esik"] == rec["sifir_fp_esik"]


def test_recommend_equal_f1_prefers_fewer_false_positives():
    # t=0.1: tp 1, fp 0 -> F1 2/3; t=0.4: tp 2, fp 2 -> F1 2/3
    rec = de.recommend_threshold([0.1, 0.4], [0.2, 0.3])
    assert rec["onerilen_esik"] == pytest.approx(0.15)


def test_recommend_all_positives_behind_negatives():
    rec = de.recommend_threshold([0.5], [0.2])
    assert rec["sifir_fp_esik"] is None and rec["ortusme"] is True
    assert rec["onerilen_esik"] >= 0.5


@pytest.mark.parametrize("pos, neg, word", [([], [0.4], "pozitif"), ([0.1], [], "negatif")])
def test_recommend_without_evidence(pos, neg, word):
    rec = de.recommend_threshold(pos, neg)
    assert rec["onerilen_esik"] is None and word in rec["aciklama"]


# --- küçük yardımcılar --------------------------------------------------------


def test_stats_summary():
    assert de.stats_summary([]) is None
    assert de.stats_summary([0.3, 0.1, 0.23456]) == {"sayi": 3, "min": 0.1, "ortanca": 0.2346, "maks": 0.3}


def test_list_item_photos(tmp_path):
    for name in ["b.heic", "a.JPG", "c.heif", "d.png", "e.webp", "f.jpeg",
                 "a_esya.jpg", "a_sonuc.jpg", "a_kesif.jpg", "not.txt"]:
        (tmp_path / name).touch()
    (tmp_path / "alt.jpg").mkdir()
    assert [p.name for p in de.list_item_photos(tmp_path)] == ["a.JPG", "b.heic", "c.heif", "d.png", "e.webp", "f.jpeg"]


def test_box_iou():
    assert de.box_iou(Box(0, 0, 10, 10), Box(0, 0, 10, 10)) == pytest.approx(1.0)
    assert de.box_iou(Box(0, 0, 10, 10), Box(5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert de.box_iou(Box(0, 0, 10, 10), Box(20, 0, 30, 10)) == 0.0


def test_open_uses_shared_helper_when_present(tmp_path, monkeypatch):
    marker = Image.new("RGB", (3, 3))
    monkeypatch.setattr(de.vis_mod, "open_image", lambda p: marker, raising=False)
    assert de._open(tmp_path / "yok.heic") is marker


def test_open_fallback_applies_exif_orientation(tmp_path, monkeypatch):
    monkeypatch.delattr(de.vis_mod, "open_image", raising=False)
    exif = Image.Exif()
    exif[0x0112] = 6  # dikey telefon fotoğrafı
    Image.new("RGB", (40, 20)).save(tmp_path / "a.jpg", exif=exif)
    img = de._open(tmp_path / "a.jpg")
    assert img.size == (20, 40) and img.mode == "RGB"


# --- uçtan uca (sahte Vision) -------------------------------------------------
# Her "nesne" düz renkli bir karedir; kırmızı kanal = referansa mesafe * 200. Sahte gömme rengi kırpmanın
# ortasından okur: yanlış yerden kırpılırsa (ölçek hatası) siyah arka plan okunur ve mesafe tutmaz.

BG = (0, 0, 255)


def color(distance):
    return (round(distance * 200), 255, 0)


class FakeVision:
    instances: list = []
    scenes: dict = {}  # görüntünün sol üst piksel kimliği -> [(istem, güven, kutu)]
    fail_embed = False

    def __init__(self):
        self.unloaded = 0
        self.detect_calls = []
        self.sizes = []
        self.embedded = []
        FakeVision.instances.append(self)

    def detect(self, image, prompts, *, imgsz=None):
        self.detect_calls.append((image.size, list(prompts)))
        self.sizes.append(imgsz)
        scene = self.scenes[image.getpixel((0, 0))[2]]
        k = max(image.size) / 400  # sahneler 400 px genişlikte tanımlı
        return [Detection(p, Box(*(c * k for c in box)), conf) for p, conf, box in scene if p in prompts]

    def embed(self, crops):
        if self.fail_embed:
            raise RuntimeError("CUDA out of memory")
        out = []
        for c in crops:
            self.embedded.append(c.size)
            r, g, _ = c.getpixel((c.width // 2, c.height // 2))
            cos = 1 - r / 200 if g > 128 else -1.0  # arka plan: mesafe 2.0
            out.append([cos, math.sqrt(max(0.0, 1 - cos * cos))])
        return out

    def unload(self):
        self.unloaded += 1


@pytest.fixture
def item_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(FakeVision, "instances", [])
    monkeypatch.setattr(FakeVision, "scenes", {})
    monkeypatch.setattr(FakeVision, "fail_embed", False)
    monkeypatch.setattr(de.vis_mod, "Vision", FakeVision)
    monkeypatch.setattr(de, "unload_ollama_if_loaded", lambda url: [])

    def photo(rel, objects, scale=1):
        """objects: [(mesafe, istem, güven, kutu)]. PNG: renkler kayıpsız kalsın."""
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        key = len(FakeVision.scenes) + 1
        img = Image.new("RGB", (400 * scale, 300 * scale), BG)
        for dist, _, _, box in objects:
            img.paste(color(dist), tuple(c * scale for c in box))
        img.paste((0, 0, key), (0, 0, 8 * scale, 8 * scale))  # sahne kimliği; küçültmede de korunur
        img.save(path)
        FakeVision.scenes[key] = [(p, conf, box) for _, p, conf, box in objects]

    left, mid, right = (20, 50, 80, 200), (150, 50, 210, 200), (300, 50, 360, 200)
    root = "termos"
    # en güvenli kutu (0.9) referans olmalı, diğeri değil
    photo(f"{root}/referans/r1.png", [(0.0, "thermos", 0.9, mid), (0.8, "bottle", 0.3, left)])
    photo(f"{root}/pozitif/p1.png", [
        (0.6, "bottle", 0.95, left), (0.1, "thermos", 0.4, mid), (0.7, "bottle", 0.5, right),
        (0.1, "monitor", 0.9, (220, 10, 290, 40)),  # çeldirici istem: ölçüme girmez
    ])
    photo(f"{root}/pozitif/p2.png", [(0.2, "thermos", 0.5, mid), (0.2, "bottle", 0.5, (152, 52, 212, 200))])
    photo(f"{root}/pozitif/p3.png", [])
    photo(f"{root}/negatif_zor/z1.png", [(0.4, "thermos", 0.8, left), (0.9, "bottle", 0.8, right)])
    for i, dist in enumerate([0.9, 0.5, 0.8, 0.6, 0.7, 0.55]):
        photo(f"harici/h{i}.png", [(dist, "bottle", 0.8, mid)])
    photo("harici/h9_bos.png", [])
    return tmp_path, photo


PROMPTS = ["thermos", "bottle"]


def test_evaluate_item_end_to_end(item_folder, capsys):
    tmp, _ = item_folder
    folder, neg = tmp / "termos", tmp / "harici"
    before = sorted(p.name for p in neg.iterdir())
    rep = de.evaluate_item(folder, PROMPTS, [neg])

    assert rep["pozitif_mesafeler"] == pytest.approx([0.1, 0.2], abs=1e-3)
    assert rep["sahne_ici_celdirici_mesafeler"] == pytest.approx([0.6, 0.7], abs=1e-3)
    assert rep["negatif_zor_mesafeler"] == pytest.approx([0.4, 0.9], abs=1e-3)
    assert sorted(rep["harici_negatif_mesafeler"]) == pytest.approx([0.5, 0.55, 0.6, 0.7, 0.8, 0.9], abs=1e-3)
    assert rep["kacirilan_pozitif"] == 1
    assert rep["foto_sayilari"] == {"pozitif": 3, "negatif_zor": 1, "harici_negatif": 7}
    assert rep["referanslar"][0]["istem"] == "thermos"

    # İkinci istemin aynı nesneye verdiği kutu negatif sayılmaz ama kayıtta görünür.
    roles = {r["foto"]: [b["rol"] for b in r["kutular"]] for r in rep["kayitlar"]["pozitif"]}
    assert roles == {"p1.png": ["pozitif", "celdirici", "celdirici"], "p2.png": ["pozitif", "ayni_nesne"], "p3.png": []}

    # En tehlikeli 5 harici negatif, yakından uzağa.
    assert [x["foto"] for x in rep["en_tehlikeli_harici"]] == ["h1.png", "h5.png", "h3.png", "h4.png", "h2.png"]
    assert rep["oneri"]["onerilen_esik"] == pytest.approx(0.3, abs=1e-3)

    assert json.loads((folder / "esya_ozet.json").read_text(encoding="utf-8")) == rep
    assert sorted(p.name for p in (folder / "esya_gorsel").iterdir()) == [
        "neg_z1.jpg", "p1_esya.jpg", "p2_esya.jpg", "ref_r1.jpg",
    ]
    assert sorted(p.name for p in neg.iterdir()) == before  # harici klasöre yazılmaz

    (v,) = FakeVision.instances
    assert v.unloaded == 1
    # Referansta embed_reference gibi yalnız eşya istemleri, sahnelerde pipeline gibi çeldiriciler de var.
    assert v.detect_calls[0][1] == PROMPTS
    # Referans üretimdeki embed_reference ile aynı tespit boyutunda, sahneler varsayılan boyutta.
    assert v.sizes[0] == min(640, get_settings().detect_imgsz) and set(v.sizes[1:]) == {None}
    assert set(get_settings().distractor_prompts) <= set(v.detect_calls[1][1])

    out = capsys.readouterr().out
    for text in ["sahne_ici_celdirici", "h1.png", "Önerilen eşik", "0.60", "<- şu anki"]:
        assert text in out


def test_large_photo_is_detected_small_but_cropped_from_original(item_folder):
    tmp, photo = item_folder
    photo("termos/pozitif/p4.png", [(0.15, "thermos", 0.9, (150, 50, 210, 200))], scale=8)  # 3200 px
    rep = de.evaluate_item(tmp / "termos", PROMPTS, draw=False)
    (v,) = FakeVision.instances
    limit = get_settings().max_image_side
    assert max(max(size) for size, _ in v.detect_calls) == limit
    w, h = v.embedded[-3]  # p4'ün tek kırpması; sonraki ikisi z1'in
    assert abs(w - 480) <= 1 and abs(h - 1200) <= 1
    rec = rep["kayitlar"]["pozitif"][-1]
    assert rec["foto"] == "p4.png" and rec["en_yakin"] == pytest.approx(0.15, abs=1e-3)


def test_reference_without_detection_uses_whole_image(item_folder):
    tmp, photo = item_folder
    photo("termos/referans/r2.png", [])
    rep = de.evaluate_item(tmp / "termos", PROMPTS, draw=False)
    assert rep["referanslar"][1]["istem"] is None
    assert rep["referanslar"][1]["kirpma_boyutu"] == [400, 300]


def test_no_draw_and_optional_folders(item_folder):
    tmp, _ = item_folder
    folder = tmp / "termos"
    (folder / "negatif_zor" / "z1.png").unlink()
    (folder / "negatif_zor").rmdir()
    rep = de.evaluate_item(folder, PROMPTS, draw=False)
    assert not (folder / "esya_gorsel").exists() and (folder / "esya_ozet.json").exists()
    assert rep["mesafe_ozeti"]["negatif_zor"] is None and rep["mesafe_ozeti"]["harici_negatif"] is None


def test_unreadable_photo_is_reported_not_counted(item_folder):
    tmp, _ = item_folder
    (tmp / "termos" / "pozitif" / "bozuk.heic").write_bytes(b"resim degil")
    rep = de.evaluate_item(tmp / "termos", PROMPTS, draw=False)
    assert len(rep["acilamayan"]) == 1 and "bozuk.heic" in rep["acilamayan"][0]
    assert rep["foto_sayilari"]["pozitif"] == 3 and rep["kacirilan_pozitif"] == 1


def test_unload_called_on_error(item_folder, monkeypatch):
    tmp, _ = item_folder
    monkeypatch.setattr(FakeVision, "fail_embed", True)
    with pytest.raises(RuntimeError, match="out of memory"):
        de.evaluate_item(tmp / "termos", PROMPTS)
    assert FakeVision.instances[0].unloaded == 1


def test_missing_or_empty_folder_fails_before_loading_models(item_folder):
    tmp, _ = item_folder
    with pytest.raises(FileNotFoundError):
        de.evaluate_item(tmp / "termos", PROMPTS, [tmp / "yanlis_ad"])
    (tmp / "bos").mkdir()
    with pytest.raises(ValueError, match="fotoğraf yok"):
        de.evaluate_item(tmp / "termos", PROMPTS, [tmp / "bos"])
    assert FakeVision.instances == []


def test_cli_arguments(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(de, "evaluate_item", lambda *a, **k: calls.append((a, k)))
    de.main([str(tmp_path), "--prompts", "thermos, Water  Bottle", "--neg", "a", "--neg", "b", "--no-draw"])
    ((folder, prompts, neg), kwargs), = calls
    assert folder == tmp_path and prompts == ["thermos", "water bottle"]
    assert [p.name for p in neg] == ["a", "b"] and kwargs == {"draw": False}
