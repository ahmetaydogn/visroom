"""Görev 2.3a: open_image() — EXIF yönü, HEIC/HEIF ve dosya tanıtıcısı (GPU gerekmez)."""

import sys

import pytest
from PIL import Image

from app.kesfet import list_photos
from app.worker import vision
from app.worker.vision import open_image

RED, GREEN, BLUE, YELLOW = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)
ORIENTATION = 0x0112


def _quadrants(size=(400, 200)) -> Image.Image:
    """Dört çeyreği farklı renkte görüntü: sol üst kırmızı, sağ üst yeşil, sol alt mavi, sağ alt sarı."""
    w, h = size
    img = Image.new("RGB", size, RED)
    img.paste(GREEN, (w // 2, 0, w, h // 2))
    img.paste(BLUE, (0, h // 2, w // 2, h))
    img.paste(YELLOW, (w // 2, h // 2, w, h))
    return img


def _exif(orientation: int) -> Image.Exif:
    exif = Image.Exif()
    exif[ORIENTATION] = orientation
    return exif


def _corners(img: Image.Image) -> list[tuple]:
    """Sol üst, sağ üst, sol alt, sağ alt (sıkıştırma kenar etkisinden kaçmak için 10 px içeriden)."""
    w, h = img.size
    return [img.getpixel(p) for p in [(10, 10), (w - 11, 10), (10, h - 11), (w - 11, h - 11)]]


def _assert_corners(img: Image.Image, expected: list[tuple]) -> None:
    for got, want in zip(_corners(img), expected, strict=True):
        assert all(abs(g - w) <= 30 for g, w in zip(got, want, strict=True)), f"{got} != {want}"


def test_exif_orientation_6_rotated_upright(tmp_path):
    path = tmp_path / "dikey.jpg"
    _quadrants().save(path, quality=95, exif=_exif(6))
    with Image.open(path) as raw:  # ön koşul: dosyada pikseller gerçekten yatay
        assert raw.size == (400, 200)
        assert raw.getexif()[ORIENTATION] == 6

    img = open_image(path)

    assert img.size == (200, 400)
    assert img.mode == "RGB"
    # 90° saat yönü: sol alt -> sol üst, sol üst -> sağ üst, sağ alt -> sol alt, sağ üst -> sağ alt
    _assert_corners(img, [BLUE, RED, YELLOW, GREEN])
    assert img.getexif().get(ORIENTATION, 1) == 1  # ikinci kez döndürülmesin


def test_without_exif_unchanged(tmp_path):
    path = tmp_path / "yatay.png"
    src = _quadrants()
    src.save(path)
    img = open_image(str(path))  # str yol da kabul edilir (DB'deki image_path)
    assert img.size == (400, 200)
    assert img.tobytes() == src.tobytes()


def test_converted_to_rgb_and_file_closed(tmp_path):
    path = tmp_path / "saydam.png"
    Image.new("RGBA", (20, 10), (255, 0, 0, 128)).save(path)
    img = open_image(path)
    assert img.mode == "RGB"
    path.unlink()  # Windows'ta açık kalan tanıtıcı burada PermissionError verirdi
    assert img.getpixel((0, 0)) == RED  # pikseller bellekte


def test_other_formats_work_without_pillow_heif(tmp_path, monkeypatch):
    path = tmp_path / "a.png"
    _quadrants().save(path)
    monkeypatch.setitem(sys.modules, "pillow_heif", None)  # import pillow_heif -> ImportError
    vision._register_heif.cache_clear()
    try:
        assert vision._register_heif() is False
        assert open_image(path).size == (400, 200)
    finally:
        vision._register_heif.cache_clear()


def test_list_photos_includes_heic(tmp_path):
    for name in ["a.heic", "b.HEIF", "c.jpg", "d.txt"]:
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in list_photos(tmp_path)] == ["a.heic", "b.HEIF", "c.jpg"]


@pytest.mark.parametrize("suffix", [".heic", ".HEIF"])
def test_heic_opens(tmp_path, suffix):
    pillow_heif = pytest.importorskip("pillow_heif")
    path = tmp_path / f"foto{suffix}"
    pillow_heif.from_pillow(_quadrants()).save(path, quality=95)
    img = open_image(path)
    assert img.size == (400, 200)
    assert img.mode == "RGB"
    _assert_corners(img, [RED, GREEN, BLUE, YELLOW])
    path.unlink()


def test_heic_orientation_applied_exactly_once(tmp_path):
    """pillow-heif yönü kendisi çözebilir; exif_transpose ile birlikte çift döndürme olmamalı."""
    pytest.importorskip("pillow_heif")
    vision._register_heif()
    path = tmp_path / "dikey.heic"
    # Image.save telefon gibi yazar: yatay piksel + döndürme bilgisi (from_pillow yönü farklı işler).
    _quadrants().save(path, format="HEIF", quality=95, exif=_exif(6).tobytes())
    img = open_image(path)
    assert img.size == (200, 400)
    _assert_corners(img, [BLUE, RED, YELLOW, GREEN])
