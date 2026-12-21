"""GPU modelleri. Hepsi ilk kullanımda yüklenir; aşama bitince unload_detector/depth/embedder,
iş bitince unload() ile VRAM boşaltılır (8 GB için)."""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..config import get_settings
from ..spatial import Box, prefer_wider_shelf, select_anchor_parts, shelf_looks_cropped


@lru_cache(maxsize=1)
def _register_heif() -> bool:
    """Pillow'a .heic/.heif desteğini bir kez ekle. pillow-heif kurulu değilse diğer biçimler yine açılır."""
    try:
        import pillow_heif
    except ImportError:
        return False
    pillow_heif.register_heif_opener()
    return True


def open_image(path: str | Path) -> Image.Image:
    """Fotoğrafı RGB aç, EXIF yönünü piksellere uygula (dikey telefon fotoğrafı yan yatmasın), dosyayı kapat."""
    _register_heif()
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def pad_square(image: Image.Image, color: tuple[int, int, int] = (128, 128, 128)) -> Image.Image:
    """Görüntüyü en-boy oranını koruyarak RGB kareye tamamla."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if rgb.width == rgb.height:
        return rgb
    side = max(rgb.width, rgb.height)
    return ImageOps.pad(rgb, (side, side), color=color)


@dataclass
class Detection:
    prompt: str
    box: Box
    conf: float


def select_reference_box(dets: list[Detection], image_size: tuple[int, int]) -> Box | None:
    """Referans fotoğrafındaki ana eşyayı güven, merkeze yakınlık ve alana göre seç."""
    if not dets:
        return None
    w, h = image_size
    img_area = max(float(w * h), 1.0)

    def score(d: Detection) -> float:
        b = d.box
        area_frac = max(0.0, min(1.0, (b.w * b.h) / img_area))
        cx = b.cx / max(float(w), 1.0)
        cy = b.cy / max(float(h), 1.0)
        cdist = math.hypot(cx - 0.5, cy - 0.5)
        return d.conf * max(0.2, 1.0 - cdist) * (max(area_frac, 1e-6) ** 0.35)

    return max(dets, key=score).box


class Vision:
    def __init__(self) -> None:
        self.s = get_settings()
        self._detector = None
        self._detector_classes: tuple[str, ...] = ()
        # Sınıf kümesi -> YOLOE metin gömmesi (get_text_pe). get_text_pe her çağrıda MobileCLIP metin modelini
        # yeniden kurup kodluyor (~2 sn); eşya ve destek istemleri arasında gidip gelince her fotoğrafta tekrar
        # ediyordu. Gömme dedektörün kafasından geçer (GPU tensörü): dedektör boşaltılınca önbellek de temizlenir.
        self._text_pe_cache: dict[tuple[str, ...], object] = {}
        self._embedder = None
        self._depth = None

    # --- tespit (YOLOE-26, açık kelimeli) ---
    def detect(self, image: Image.Image, prompts: list[str], *, imgsz: int | None = None) -> list[Detection]:
        if not prompts:
            return []
        from ultralytics import YOLOE

        if self._detector is None:
            # Ultralytics'in anonim kullanım telemetrisini kapat (her şey yerel kalmalı).
            from ultralytics import settings as yolo_settings

            yolo_settings.update({"sync": False})
            self._detector = YOLOE(self.s.detector_weights)
        classes = tuple(sorted(set(prompts)))
        if classes != self._detector_classes:
            self._set_classes(classes)
            self._detector_classes = classes
        result = self._detector.predict(
            image, conf=self.s.detect_conf, imgsz=self.s.detect_imgsz if imgsz is None else imgsz,
            retina_masks=True, verbose=False,
        )[0]
        # retina_masks: maskeler orijinal görüntü boyutunda (H, W) gelir.
        masks = (result.masks.data.cpu().numpy() > 0.5) if result.masks is not None else [None] * len(result.boxes)
        out = []
        for xyxy, cls, conf, mask in zip(
            result.boxes.xyxy.tolist(), result.boxes.cls.int().tolist(), result.boxes.conf.tolist(), masks
        ):
            out.append(Detection(result.names[cls], Box(*xyxy, mask=mask), float(conf)))
        return out

    def _set_classes(self, classes: tuple[str, ...]) -> None:
        """Sınıfları metin gömmesi önbelleğiyle ayarla. get_text_pe yoksa (eski sürüm/sahte nesne) eski yol."""
        get_text_pe = getattr(self._detector, "get_text_pe", None)
        if get_text_pe is None:
            self._detector.set_classes(list(classes))
            return
        pe = self._text_pe_cache.get(classes)
        if pe is None:
            pe = get_text_pe(list(classes))
            self._text_pe_cache[classes] = pe
        self._detector.set_classes(list(classes), pe)

    # --- gömme (DINOv2): "benim termosum" eşleştirmesi ---
    def embed(self, crops: list[Image.Image]) -> list[list[float]]:
        if not crops:
            return []
        import torch
        from transformers import AutoImageProcessor, AutoModel

        if self._embedder is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            proc = AutoImageProcessor.from_pretrained(self.s.embed_model)
            model = AutoModel.from_pretrained(self.s.embed_model).to(device).eval()
            self._embedder = (proc, model, device)
        proc, model, device = self._embedder
        with torch.inference_mode():
            # Kare dolgu, DINOv2'nin merkez kırpmasında uzun ince eşyaların uçlarındaki kaybı azaltır.
            inputs = proc(images=[pad_square(c) for c in crops], return_tensors="pt").to(device)
            feats = model(**inputs).pooler_output
            feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.cpu().tolist()

    # --- derinlik (Depth Anything V2): önde/arkada ayrımı ---
    def depth_map(self, image: Image.Image) -> np.ndarray:
        import torch
        from transformers import pipeline

        if self._depth is None:
            device = 0 if torch.cuda.is_available() else -1
            self._depth = pipeline("depth-estimation", model=self.s.depth_model, device=device)
        depth = self._depth(image)["depth"]
        return np.asarray(depth.resize(image.size), dtype=np.float32)

    # --- boşaltma: her aşama bitince o modeli at, aynı anda VRAM'de tek model kalsın ---
    def unload_detector(self) -> None:
        if self._detector is None:
            return
        self._detector = None
        self._detector_classes = ()
        self._text_pe_cache.clear()  # GPU tensörleri: dedektörle birlikte bırakılmalı
        _free_cuda()

    def unload_depth(self) -> None:
        if self._depth is None:
            return
        self._depth = None
        _free_cuda()

    def unload_embedder(self) -> None:
        if self._embedder is None:
            return
        self._embedder = None
        _free_cuda()

    def unload(self) -> None:
        self._detector = self._embedder = self._depth = None
        self._detector_classes = ()
        self._text_pe_cache.clear()
        _free_cuda()


def _free_cuda() -> None:
    """Python referanslarını topla, sonra PyTorch'un önbelleğe aldığı VRAM'i sürücüye geri ver.
    gc önce gelmeli: döngüsel referanslarda kalan tensörler toplanmadan empty_cache onları bırakamaz."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def select_shelf_with_fallback(
    v: Vision, image: Image.Image, prompts: list[str], detections: list[Detection], depth: np.ndarray | None = None,
) -> tuple[Box, list[Detection]]:
    """Birleşik kitaplık kutusunu ve yalnızca yedek seçildiyse yeni tespitleri döndür."""
    def merge(parts: list[Detection]) -> Box:
        _, box, _ = select_anchor_parts(
            [d.box for d in parts], {i: d.conf for i, d in enumerate(parts)}, depth, shelf=True,
        )
        return box

    merged = merge(detections)
    if shelf_looks_cropped(merged, image.size):
        alt = v.detect(image, prompts, imgsz=640)
        if alt:
            candidate = merge(alt)
            if prefer_wider_shelf(merged, candidate):
                return candidate, alt
    return merged, []


def with_depth(box: Box, depth: np.ndarray | None) -> Box:
    """Kutuya derinlik ekle: maske varsa maskenin pikselleri, yoksa kutu. Ortanca + (10, 90) yüzdelik aralığı."""
    if depth is None:
        return box
    if box.mask is not None and box.mask.shape == depth.shape and box.mask.any():
        values = depth[box.mask]
    else:
        h, w = depth.shape
        x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
        x2, y2 = min(w, int(box.x2)), min(h, int(box.y2))
        if x2 <= x1 or y2 <= y1:
            return box
        values = depth[y1:y2, x1:x2].ravel()
    lo, hi = np.percentile(values, [10, 90])
    return replace(box, depth=float(np.median(values)), depth_range=(float(lo), float(hi)))


def resize_for_inference(image: Image.Image, max_side: int) -> tuple[Image.Image, float]:
    """Uzun kenarı `max_side`'ı geçen görüntüyü en-boy oranını koruyarak küçült: (görüntü, ölçek).
    Sınır kapalıysa (max_side <= 0) ya da görüntü zaten küçükse aynı nesne ve 1.0 döner (yeniden örnekleme yok,
    piksel düzeyinde birebir aynı). Çıkarım koordinatlarını orijinale çevirmek için: scale_box(kutu, 1 / ölçek)."""
    longest = max(image.size)
    if max_side <= 0 or longest <= max_side:
        return image, 1.0
    scale = max_side / longest
    size = (max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale)))
    return image.resize(size, Image.Resampling.LANCZOS), scale


def scale_box(box: Box, factor: float) -> Box:
    """Kutu koordinatlarını `factor` ile çarp. factor 1.0 ise kutu aynen döner (maske/destek dahil).
    Aksi halde maskesiz/desteksiz kopya döner: maskeler işlenen görüntünün boyutundadır, ölçeklenmiş kutuyla uyuşmaz."""
    if factor == 1.0:
        return box
    return replace(
        box, x1=box.x1 * factor, y1=box.y1 * factor, x2=box.x2 * factor, y2=box.y2 * factor, mask=None, support=None
    )


def crop(image: Image.Image, box: Box) -> Image.Image:
    return image.crop((int(box.x1), int(box.y1), int(box.x2), int(box.y2)))
