"""Yerel fotoğraf okuma, JPEG önizleme ve kanıt çizimi. GPU gerektirmez."""

import re
import struct
import uuid
import warnings
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

# Bozuk veya aşırı büyük bir görseli açarken Pillow ve pillow-heif'in verebildiği hatalar.
_IMAGE_ERRORS = (
    Image.DecompressionBombError, UnidentifiedImageError, RuntimeError, EOFError, OSError, ValueError, SyntaxError,
    struct.error,
)


class MediaReadError(ValueError):
    """Görsel bozuk, eksik ya da güvenle açılamayacak kadar büyük."""


def photo_size(path: str | Path) -> tuple[int, int]:
    """Yüklemede tüm pikselleri doğrula, yönü düzeltilmiş boyutu sakla."""
    try:
        with open_media_image(path) as image:
            return image.size
    except _IMAGE_ERRORS as exc:
        raise MediaReadError("Fotoğraf okunamadı") from exc


@lru_cache(maxsize=1)
def _register_heif() -> bool:
    """HEIF eklentisi yoksa diğer biçimleri açmaya devam et."""
    try:
        import pillow_heif
    except ImportError:
        return False
    pillow_heif.register_heif_opener()
    return True


def open_media_image(path: str | Path) -> Image.Image:
    """Telefonun EXIF yönünü piksellere uygula ve dosyadan bağımsız RGB görüntü döndür."""
    _register_heif()
    with warnings.catch_warnings():
        # 108 MP telefon fotoğrafı uyarı eşiğini aşar ama açılabilir. Asıl sınır (~179 MP) DecompressionBombError verir.
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")


def resolve_media_path(raw_path: str | None, media_dir: str | Path) -> Path | None:
    """Veritabanındaki yolu bağlantıları çözerek denetle. Yalnızca mevcut dosyaları kabul et."""
    if not raw_path:
        return None
    try:
        path = Path(raw_path).resolve(strict=True)
        root = Path(media_dir).resolve(strict=True)
        if path.is_relative_to(root) and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def frames_file(video: Path) -> Path:
    """Kurulumun tarama için sakladığı kareler videonun yanında, aynı adla durur."""
    return video.with_suffix(".frames")


def _slashes(path: object) -> str:
    """Windows ve `repr` ile kaçırılmış ters bölüler dahil bütün ayraçları tek "/" yap."""
    return re.sub(r"[\\/]+", "/", str(path)).rstrip("/")


def mask_local_paths(text: str, media_dir: str | Path) -> str:
    """Hata metnindeki medya yollarını `<media>/...` biçimine, diğer mutlak yolları yalnızca dosya adına indir.
    Web adreslerine ve medya dışındaki göreli yollara dokunulmaz."""
    configured = Path(media_dir)
    roots = {_slashes(p) for p in (configured, configured.absolute(), configured.resolve())} - {"", "."}
    # Yol; sürücü, "/" veya çift ters bölü ile ya da göreli MEDIA_DIR ile başlar. "http://" ve "1/2" yol değildir.
    beginnings = [r"[A-Za-z]:[\\/]", r"/(?!/)", r"\\\\"]
    if not configured.is_absolute() and (parts := [re.escape(part) for part in configured.parts]):
        beginnings.append(r"[\\/]+".join(parts) + r"[\\/]")
    begin = rf"(?<![\w./\\-])(?:{'|'.join(beginnings)})"
    # Tırnak içindeki yol boşluk içerebilir. Noktalama varsa tırnak yolu değil yolla başlayan bir cümleyi sarıyordur.
    # Tırnaksız yol ilk boşlukta veya noktalama işaretinde biter.
    quoted = r"[^'\"\r\n<>|:,;]*"
    pattern = rf"""(?<='){begin}{quoted}(?=')|(?<="){begin}{quoted}(?=")|{begin}[^\s'"<>|:,;()]*"""

    def shorten(match: re.Match) -> str:
        path = _slashes(match[0])
        for root in roots:
            if path.casefold() == root.casefold() or path.casefold().startswith(f"{root}/".casefold()):
                return "<media>" + path[len(root):]
        return path.rsplit("/", 1)[-1]

    return re.sub(pattern, shorten, text)


@lru_cache(maxsize=128)
def _cached_thumbnail(path: str, _mtime_ns: int, _size: int, max_side: int, quality: int) -> bytes:
    """Değişiklik zamanı ve boyut yalnızca önbellek anahtarıdır: dosya değişince önizleme yeniden üretilir."""
    image = open_media_image(path)
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = BytesIO()
    image.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def render_jpeg_thumbnail(path: Path, max_side: int = 480, quality: int = 85) -> bytes:
    """Küçük JPEG önizleme. 48 MP HEIC her sayfa yenilemesinde yeniden çözülmesin diye son 128'i bellekte tutulur."""
    try:
        stat = path.stat()
        return _cached_thumbnail(str(path), stat.st_mtime_ns, stat.st_size, max_side, quality)
    except _IMAGE_ERRORS as exc:
        raise MediaReadError("Görsel okunamadı") from exc


@lru_cache(maxsize=16)
def _label_font(size: int):
    # Linux ve Windows'ta Türkçe harfleri destekleyen yazı tiplerini tercih et.
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_evidence_image(
    image: Image.Image, bbox: list[float] | None, *, anchor_bbox: list[float] | None = None,
    label: str = "", max_side: int = 960,
) -> Image.Image:
    """Orijinal koordinatlardaki çapa ve eşyayı karenin ayrı bir kopyasında işaretle."""
    # Büyük video karelerinin her eşya için tam boy kopyasını oluşturmadan küçült.
    if max(image.size) > max_side:
        scale = max_side / max(image.size)
        size = max(1, round(image.width * scale)), max(1, round(image.height * scale))
        result = image.resize(size, Image.Resampling.LANCZOS, reducing_gap=2.0)
        if result.mode != "RGB":
            result = result.convert("RGB")
    else:
        result = image.convert("RGB")
    w, h = result.size
    draw = ImageDraw.Draw(result)
    stroke = max(1, round(max(w, h) / 480))

    def outline(box: list[float], color: str, width: int) -> None:
        x1, y1, x2, y2 = box
        draw.rectangle(
            (round(x1 * w / image.width), round(y1 * h / image.height),
             min(w - 1, round(x2 * w / image.width)), min(h - 1, round(y2 * h / image.height))),
            outline=color, width=width,
        )

    if anchor_bbox is not None:
        outline(anchor_bbox, "#00bfea", stroke)
    if bbox is not None:
        outline(bbox, "#32f574", 2 * stroke + 1)

    label = " ".join(label.split())
    if label:
        size = max(12, round(max(w, h) / 40))
        font = _label_font(size)
        pad = max(2, size // 3)
        # Şeridi kutunun karşı tarafına yerleştir. Uzun eşya adını görüntüye sığdır.
        box = bbox or anchor_bbox
        bottom = box is not None and box[1] + box[3] < image.height
        text = label
        while label and draw.textlength(text, font=font) > w - 4 * pad:
            label = label[:-1]
            text = label + "…"
        left, top, right, base = draw.textbbox((0, 0), text, font=font)
        height = base - top + 2 * pad
        y = max(0, h - height - pad) if bottom else pad
        draw.rounded_rectangle((pad, y, right - left + 3 * pad, y + height), radius=pad,
                               fill="#102535")
        draw.text((2 * pad - left, y + pad - top), text, font=font, fill="white")
    return result


def save_evidence_image(
    image: Image.Image, bbox: list[float] | None, *, media_dir: str | Path, obs_id: int, item_id: int,
    anchor_bbox: list[float] | None = None, label: str = "", max_side: int = 960,
) -> str:
    result = render_evidence_image(image, bbox, anchor_bbox=anchor_bbox, label=label, max_side=max_side)
    directory = Path(media_dir) / "evidence"
    directory.mkdir(parents=True, exist_ok=True)
    if not directory.resolve().is_relative_to(Path(media_dir).resolve()):
        raise ValueError("Kanıt dizini medya klasörünün dışında")
    path = directory / f"obs{obs_id}_item{item_id}_{uuid.uuid4().hex[:12]}.jpg"
    out = path.open("xb")
    try:
        with out:
            result.save(out, "JPEG", quality=90)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return str(path)
