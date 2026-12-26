"""Kelimeyle bulunamayan veya gömmesi tutmayan eşyayı referans fotoğrafıyla ara. Tamamen yereldir.
YOLOE'ye istem olarak eşyanın fotoğrafı gösterilir, bulduğu kutular DINOv2 yamalarıyla tek tek karşılaştırılır."""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..spatial import Box

BACKGROUND = 128  # `vision.pad_square` dolgusuyla aynı gri: arka plan ve dolgu birlikte elenir
MIN_PATCHES = 4
# 210 benzer eşya tuzağında 0,28'e kadar yeni yanlış çıkmadı. Başka odalardaki 678 karşılaştırmada 0,28 üç benzer
# hoparlörü karıştırdı, 0,26 hiçbirini.
MATCH_DISTANCE = 0.26
REFERENCE_SCALE = 0.12  # görsel istemde eşyanın uzun kenarı / kare. Odadaki eşyalar da kabaca bu boydadır.
CROP_PADDING = 0.12  # `room_setup.PADDING`: kurulum kesitinin eşya çevresinde bıraktığı pay
MAX_ITEMS = 16  # tek taramada fotoğrafıyla aranan eşya
MAX_CANDIDATES = 8  # kare ve eşya başına en güvenli kutular


def place_reference(image: Image.Image, box: Box, side: int) -> tuple[Image.Image, Box]:
    """Kareyi dolduran eşyayı boş zeminde oda boyuna küçült. YOLOE görsel istemden boyu da öğrenir: kurulumun
    eşyaya dayalı kesitleri olduğu gibi verilirse odadaki küçük eşya yerine masanın tamamı aday çıkar."""
    if box.w >= 0.97 * image.width and box.h >= 0.97 * image.height:  # kutu kesitin tamamı, payı çıkar
        pad = CROP_PADDING / (1 + 2 * CROP_PADDING)
        box = Box(image.width * pad, image.height * pad, image.width * (1 - pad), image.height * (1 - pad))
    longest = max(box.w, box.h)
    if longest <= 1.5 * REFERENCE_SCALE * max(image.size):
        return image, box
    scale = side * REFERENCE_SCALE / longest
    small = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (side, side), (BACKGROUND,) * 3)
    x, y = (side - small.width) // 2, (side - small.height) // 2
    canvas.paste(small, (x, y))
    return canvas, Box(x + box.x1 * scale, y + box.y1 * scale, x + box.x2 * scale, y + box.y2 * scale)


def isolate(image: Image.Image, box: Box) -> Image.Image | None:
    """Kutuyu kırp, maske varsa arka planı griye boya. Masanın deseni ve komşu eşya benzerliği bozmasın."""
    x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
    x2, y2 = min(image.width, int(box.x2)), min(image.height, int(box.y2))
    if x2 <= x1 or y2 <= y1:
        return None
    piece = image.crop((x1, y1, x2, y2)).convert("RGB")
    if box.mask is None or box.mask.shape != (image.height, image.width):
        return piece
    mask = box.mask[y1:y2, x1:x2]
    if mask.mean() < 0.1:  # maske nesneyi kaçırmış, kutunun tamamı daha güvenilir
        return piece
    pixels = np.array(piece)
    pixels[~mask] = BACKGROUND
    return Image.fromarray(pixels)


def object_patches(square: Image.Image, grid: int) -> np.ndarray:
    """Kare kesitte nesnenin üstüne düşen yamalar (grid × grid, satır sırasıyla)."""
    small = np.asarray(square.resize((grid * 7, grid * 7), Image.Resampling.BILINEAR)).astype(int)
    colored = (np.abs(small - BACKGROUND).max(axis=2) > 6).reshape(grid, 7, grid, 7).mean(axis=(1, 3)) > 0.5
    return colored.ravel() if colored.sum() >= MIN_PATCHES else np.ones(grid * grid, dtype=bool)


def patch_distance(reference: np.ndarray, candidate: np.ndarray) -> float:
    """İki eşyanın birim uzunluktaki yamalarını iki yönde en benzerleriyle eşle. 0 aynı, 1 ilgisiz.
    Tek vektörlük gömmeden farklı olarak açı değişince ortak kalan parçalar puanı ayakta tutar."""
    similarity = reference @ candidate.T
    return float(1.0 - (similarity.max(axis=1).mean() + similarity.max(axis=0).mean()) / 2)
