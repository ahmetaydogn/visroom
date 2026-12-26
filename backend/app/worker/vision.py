"""GPU modelleri. Hepsi ilk kullanımda yüklenir; aşama bitince unload_detector/depth/embedder,
iş bitince unload() ile VRAM boşaltılır (8 GB için)."""

from __future__ import annotations

import gc
import logging
import math
import traceback
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..config import get_settings
from ..media import open_media_image as open_image
from ..spatial import (
    SAME_OBJECT_IOU, Box, box_iou, furniture_under_tv, is_headboard, prefer_wider_shelf, select_anchor_parts,
    shelf_looks_cropped, stands_before, stands_on,
)
from .photo_search import isolate, object_patches, place_reference

try:
    from rq.timeouts import JobTimeoutException
except ImportError:  # rq kurulu değilse iş zaman aşımı da oluşmaz
    class JobTimeoutException(Exception):
        """RQ iş süresi doldu."""

log = logging.getLogger("visroom.worker.vision")

NOTEBOOK_SPECIALIST_PROMPTS: frozenset[str] = frozenset({"notebook", "open notebook", "spiral notebook"})
WEAK_OPENVOCAB_GROUPS: dict[str, frozenset[str]] = {
    "microphone": frozenset({"microphone", "studio microphone", "condenser microphone", "desk microphone", "boom mic"}),
    "earbuds case": frozenset({"earbuds case", "earphone case", "airpods case", "charging case"}),
}

HEADBOARD_BED_CONF = 0.35  # başlık kuralı bu güvenin altındaki yataklarda ölçülmedi
LOW_RES_SIDE = 1280  # TV ünitesi eşikleri bu boyutta ölçüldü, 2048 px'ten doğrudan geçişte iki kare kaçtı
RUG_PROMPTS = frozenset({"carpet", "rug"})

# Referans fotoğrafıyla arama. Düşük eşik bol aday verir, kimliğe yama karşılaştırması karar verir.
PHOTO_CONF = 0.08
PATCH_SIDE = 448  # 224 px'te küçük ayrıntılar aynı yamaya düşüyor
PATCH_BATCH = 16

# TV ünitesi: 19 kelime 1280 px'te güvenilir sonuç vermedi. 640 px'te "tv" ve altındaki genel mobilya adları yeterli.
TV_STAND_PROMPTS: frozenset[str] = frozenset({"tv stand", "tv cabinet"})
TV_PROMPT = "tv"  # aynı 14 karede "television" 4, "tv" 14 kez bulundu
TV_DECOYS = ("monitor", "remote control")  # masadaki ekran televizyon, ünitedeki kumanda fare sayılmasın
TV_FURNITURE = ("cabinet", "desk", "shelf", "tv stand")
# "tv" bilgisayar ekranını da buluyor. Üstünde klavye veya fare, önünde sandalye duran mobilya çalışma masasıdır.
# Fare eşiği yüksek: uzaktaki kumanda 0,32 ile fare sanıldı. Klavye masada 0,24'e kadar düşebiliyor.
DESK_SIGNS = {"keyboard": 0.20, "mouse": 0.40}
CHAIR_CONFIDENCE = 0.50
TV_MIN_CONFIDENCE = 0.40
TV_MIN_WIDTH = 0.10  # görüntü genişliğine oran
TV_RIVAL_CONFIDENCE = 0.50  # televizyonu taşıyan gerçek mobilyada en çok 0,46, ekranlı masada en az 0,51 ölçüldü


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


def needed_specialist_prompts(
    requested_prompts: list[str], existing_dets: list[Detection],
) -> tuple[str | None, list[str]]:
    """Karede hiç bulunmayan grupları seç. Tam eşleşme 'earbuds' ile 'earbuds case'i ayrı tutar."""
    found = {d.prompt for d in existing_dets}
    requested = dict.fromkeys(requested_prompts)
    notebook_prompt = None
    if NOTEBOOK_SPECIALIST_PROMPTS.isdisjoint(found):
        notebook_prompt = next((p for p in requested if p in NOTEBOOK_SPECIALIST_PROMPTS), None)
    weak_ov_prompts = []
    for group in WEAK_OPENVOCAB_GROUPS.values():
        if group.isdisjoint(found):
            weak_ov_prompts.extend(p for p in requested if p in group)
    return notebook_prompt, weak_ov_prompts


def _load_detector(weights: str):
    from ultralytics import YOLOE, settings as yolo_settings

    yolo_settings.update({"sync": False})  # Ultralytics'in anonim kullanım telemetrisini kapat.
    return YOLOE(weights)


def _load_pretrained(component, name: str):
    """Model diskteyse internete hiç çıkma. Eksik önbellek her bileşende ayrı metinli OSError verir, metne bakma."""
    try:
        return component.from_pretrained(name, local_files_only=True)
    except PermissionError:
        raise
    except OSError:
        log.info("%s önbellekten açılamadı, Hugging Face üzerinden indiriliyor.", name)
    return component.from_pretrained(name, local_files_only=False)


def _weights_available(weights: str) -> bool:
    if Path(weights).is_file():
        return True
    log.warning("Takviye ağırlık dosyası bulunamadı, bu dedektör atlanıyor: %s", weights)
    return False


def _set_classes(model, classes: tuple[str, ...], pe_cache: dict[tuple[str, ...], object]) -> None:
    """Metin gömmelerini yalnızca aynı modelde kullan. Eski sürümlerde gömmesiz çağrıyı koru."""
    get_text_pe = getattr(model, "get_text_pe", None)
    if get_text_pe is None:
        model.set_classes(list(classes))
        return
    if classes not in pe_cache:
        pe_cache[classes] = get_text_pe(list(classes))
    model.set_classes(list(classes), pe_cache[classes])


def _predict_detections(model, image: Image.Image, conf: float, imgsz: int, **options) -> list[Detection]:
    """Sonuç tensörlerini burada bırak, aşamalar arasında yalnızca CPU verisi taşı."""
    result = model.predict(image, conf=conf, imgsz=imgsz, retina_masks=True, verbose=False, **options)[0]
    # retina_masks ile maskeler orijinal görüntü boyutunda (H, W) gelir.
    masks = (result.masks.data.cpu().numpy() > 0.5) if result.masks is not None else [None] * len(result.boxes)
    return [
        Detection(result.names[cls], Box(*xyxy, mask=mask), float(score))
        for xyxy, cls, score, mask in zip(
            result.boxes.xyxy.tolist(), result.boxes.cls.int().tolist(), result.boxes.conf.tolist(), masks
        )
    ]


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
        if self._detector is None:
            self._detector = _load_detector(self.s.detector_weights)
        classes = tuple(sorted(set(prompts)))
        if classes != self._detector_classes:
            _set_classes(self._detector, classes, self._text_pe_cache)
            self._detector_classes = classes
        return _predict_detections(
            self._detector, image, self.s.detect_conf, self.s.detect_imgsz if imgsz is None else imgsz,
        )

    def supplement_weak_frames(
        self, frames: list[tuple[Image.Image, list[str], list[Detection]]], *, imgsz: int | None = None,
    ) -> None:
        """Eksik sınıfları karelerin kendi listelerine ekle. Her dedektörü tüm kareler için bir kez yükle.
        Dedektörler birbirinden yalıtılmıştır: biri bozuksa uyarı yazılır, belleği boşaltılır ve diğeri yine
        çalışır. Hatalar en sonda çağırana bildirilir: worker taban tespitlerle devam eder, ölçüm aracı ise
        eksik takviyeyle yanıltıcı sonuç üretmeden durur."""
        if not self.s.specialists_enabled:
            return
        notebook_frames = []
        weak_frames = []
        for image, prompts, dets in frames:
            nb_prompt, need_p = needed_specialist_prompts(prompts, dets)
            if nb_prompt and self.s.notebook_specialist_weights:
                notebook_frames.append((image, nb_prompt, dets))
            if need_p and self.s.weak_openvocab_weights:
                weak_frames.append((image, need_p, dets))

        # Doğrudan çağrıldığında da taban dedektörle bir takviye aynı anda bellekte kalmasın.
        if (notebook_frames or weak_frames) and self._detector is not None:
            self.unload_detector()
        size = self.s.detect_imgsz if imgsz is None else imgsz
        errors: list[str] = []  # burada ve günlükte yalnızca metin: istisnanın izi modeli VRAM'de canlı tutar
        weights = self.s.notebook_specialist_weights
        if notebook_frames and _weights_available(weights):
            model = None
            try:
                model = _load_detector(weights)
                for image, nb_prompt, dets in notebook_frames:
                    for det in _predict_detections(model, image, self.s.notebook_specialist_conf, size):
                        if det.prompt == "notebook":
                            dets.append(replace(det, prompt=nb_prompt))
            except JobTimeoutException:
                raise
            except Exception as exc:
                log.warning("Defter uzmanı çalışamadı, bu takviye atlanıyor:\n%s", traceback.format_exc())
                errors.append(repr(exc))
            finally:
                del model
                _free_cuda()

        weights = self.s.weak_openvocab_weights
        if weak_frames and _weights_available(weights):
            model = None
            pe_cache: dict[tuple[str, ...], object] = {}
            try:
                model = _load_detector(weights)
                for image, need_p, dets in weak_frames:
                    need_set = set(need_p)
                    classes = tuple(sorted(need_set.union(self.s.weak_openvocab_context_prompts)))
                    _set_classes(model, classes, pe_cache)
                    for det in _predict_detections(model, image, self.s.weak_openvocab_conf, size):
                        if det.prompt in need_set:
                            dets.append(det)
            except JobTimeoutException:
                raise
            except Exception as exc:
                log.warning("Açık sözlüklü takviye modeli çalışamadı, bu takviye atlanıyor:\n%s", traceback.format_exc())
                errors.append(repr(exc))
            finally:
                pe_cache.clear()
                del model
                _free_cuda()
        if errors:
            raise RuntimeError("H2+ takviyesi tamamlanamadı: " + "; ".join(errors))

    # --- görsel istem (YOLOE-26): kelime yerine eşyanın fotoğrafı ---
    def learn_references(self, references: dict[int, list[tuple[Image.Image, Box]]]) -> dict[int, list[Image.Image]]:
        """Referanslardan her eşyanın görsel istemini çıkar, arka planı silinmiş kesitleri döndür.
        Ardından `detect_references` bütün eşyaları tek geçişte arar."""
        import torch
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

        self.unload_detector()  # görsel istem yalnızca birleştirilmemiş (unfused) modelde çalışır
        self._detector = _load_detector(self.s.detector_weights)
        size = self.s.detect_imgsz
        predictor = YOLOEVPSegPredictor(overrides=dict(
            task="segment", mode="predict", save=False, batch=1, verbose=False, imgsz=size,
        ))
        predictor.setup_model(model=self._detector.model, verbose=False)
        prompts, pieces = {}, {}
        for item_id, photos in references.items():
            found = []
            for photo, own_box in photos:
                image, box = place_reference(photo, own_box, size)
                predictor.set_prompts({"bboxes": np.array([[box.x1, box.y1, box.x2, box.y2]]), "cls": np.array([0])})
                found.append(predictor.get_vpe(image))
                self._detector.set_classes(["0"], found[-1])
                own = [
                    d.box for d in _predict_detections(self._detector, image, PHOTO_CONF, size)
                    if box_iou(d.box, box) >= SAME_OBJECT_IOU
                ]
                mask = max(own, key=lambda b: box_iou(b, box)).mask if own else None
                if (piece := isolate(image, replace(box, mask=mask))) is not None:
                    pieces.setdefault(item_id, []).append(piece)
            if item_id in pieces:
                prompts[item_id] = torch.nn.functional.normalize(torch.cat(found, dim=1).mean(dim=1, keepdim=True), dim=-1)
        if prompts:
            self._detector.set_classes([str(item_id) for item_id in prompts], torch.cat(list(prompts.values()), dim=1))
        return pieces

    def detect_references(self, image: Image.Image) -> list[Detection]:
        """`learn_references` ile öğretilen eşyalar. `prompt` eşyanın kimliğidir. Aynı kutu birden çok eşyaya
        aday kalabilir, kararı yama karşılaştırması verir."""
        return _predict_detections(self._detector, image, PHOTO_CONF, self.s.detect_imgsz, agnostic_nms=False)

    # --- gömme (DINOv2): "benim termosum" eşleştirmesi ---
    def _load_embedder(self) -> None:
        if self._embedder is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        proc = _load_pretrained(AutoImageProcessor, self.s.embed_model)
        model = _load_pretrained(AutoModel, self.s.embed_model).to(device).eval()
        self._embedder = (proc, model, device)

    def embed(self, crops: list[Image.Image]) -> list[list[float]]:
        if not crops:
            return []
        import torch

        self._load_embedder()
        proc, model, device = self._embedder
        with torch.inference_mode():
            # Kare dolgu, DINOv2'nin merkez kırpmasında uzun ince eşyaların uçlarındaki kaybı azaltır.
            inputs = proc(images=[pad_square(c) for c in crops], return_tensors="pt").to(device)
            feats = model(**inputs).pooler_output
            feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.cpu().tolist()

    def object_features(self, pieces: list[Image.Image]) -> list[np.ndarray]:
        """Arka planı silinmiş kesitlerin yalnızca nesneye düşen, birim uzunluktaki DINOv2 yamaları."""
        import torch

        if not pieces:
            return []
        self._load_embedder()
        proc, model, device = self._embedder
        squares = [pad_square(piece) for piece in pieces]
        result = []
        for start in range(0, len(squares), PATCH_BATCH):
            batch = squares[start:start + PATCH_BATCH]
            with torch.inference_mode():
                inputs = proc(
                    images=batch, return_tensors="pt", size={"shortest_edge": PATCH_SIDE},
                    crop_size={"height": PATCH_SIDE, "width": PATCH_SIDE},
                ).to(device)
                tokens = torch.nn.functional.normalize(model(**inputs).last_hidden_state[:, 1:], dim=-1).cpu().numpy()
            grid = round(tokens.shape[1] ** 0.5)
            result.extend(rows[object_patches(square, grid)] for square, rows in zip(batch, tokens, strict=True))
        return result

    # --- derinlik (Depth Anything V2): önde/arkada ayrımı ---
    def depth_map(self, image: Image.Image) -> np.ndarray:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, pipeline

        if self._depth is None:
            device = 0 if torch.cuda.is_available() else -1
            proc = _load_pretrained(AutoImageProcessor, self.s.depth_model)
            model = _load_pretrained(AutoModelForDepthEstimation, self.s.depth_model)
            self._depth = pipeline("depth-estimation", model=model, image_processor=proc, device=device)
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


def detect_furniture(v: Vision, image: Image.Image, prompts: set[str]) -> list[Detection]:
    """Mobilyaları tek küçük geçişte ara. Halıları ele, kutu ve maskeleri çalışma boyutuna getir."""
    targets = prompts - RUG_PROMPTS
    if not targets:
        return []
    small, scale = resize_for_inference(image, LOW_RES_SIDE)
    return [
        replace(d, box=_enlarge(d.box, 1 / scale, image.size))
        for d in v.detect(small, sorted(targets | RUG_PROMPTS), imgsz=640) if d.prompt in targets
    ]


def without_rug_beds(primary: list[Detection], small: list[Detection]) -> list[Detection]:
    """Desenli halı büyük karede yatak sanılabiliyor. 65 salon karesinde küçük geçiş hiç yanlış yatak vermedi.
    Bu yüzden büyük karedeki yatak küçük karede onay ister, küçük karedeki yatak tek başına yeterlidir."""
    beds = [d.box for d in small if d.prompt == "bed"]
    return [
        d for d in primary if d.prompt != "bed" or any(box_iou(d.box, b) >= SAME_OBJECT_IOU for b in beds)
    ]


def without_headboards(detections: list[Detection]) -> list[Detection]:
    """Deri veya kumaş yatak başlığı 0,78 güvenle sandalye sanılabiliyor. "headboard" istemi puan almadığı için
    başlığı yatağa göre yerinden tanı."""
    beds = [d.box for d in detections if d.prompt == "bed" and d.conf >= HEADBOARD_BED_CONF]
    return [d for d in detections if d.prompt != "chair" or not any(is_headboard(d.box, bed) for bed in beds)]


def merge_furniture(
    primary: list[Detection], small: list[Detection], groups: list[set[str]],
) -> list[Detection]:
    """Her çapanın eşanlamlıları içinde en güvenli kutuları tut. Eşitlikte ilk geçiş önceliklidir."""
    groups = [group - RUG_PROMPTS for group in groups]
    prompts = set().union(*groups)
    # Yatak ikinci geçişe girmediyse (ör. eşya istemiyse) ilk tespitine dokunma.
    if "bed" in prompts:
        primary = without_rug_beds(primary, small)
    keep = {i for i, d in enumerate(primary) if d.prompt not in prompts}
    dets = primary + small
    for group in groups:
        candidates = [i for i, d in enumerate(dets) if d.prompt in group]
        chosen: list[Box] = []
        for i in sorted(candidates, key=lambda i: -dets[i].conf):
            if all(box_iou(dets[i].box, box) < SAME_OBJECT_IOU for box in chosen):
                chosen.append(dets[i].box)
                keep.add(i)
    # Ortak bir istem bir çapa için elense bile başka çapanın adayı olabilir.
    return without_headboards([d for i, d in enumerate(dets) if i in keep])


def second_look(
    v: Vision, image: Image.Image, primary: list[Detection], groups: list[set[str]],
) -> list[Detection]:
    """Taramada ve ölçümde yalnızca uygun çapa istemlerine ikinci kez bak."""
    small = detect_furniture(v, image, set().union(*groups))
    return merge_furniture(primary, small, groups)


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


def find_tv_stand(v: Vision, image: Image.Image, label: str) -> Detection | None:
    """TV ünitesini televizyonun altındaki mobilyadan çıkar. Güven televizyonunkidir: yeri belirleyen odur."""
    small, scale = resize_for_inference(image, LOW_RES_SIDE)
    dets = v.detect(small, [TV_PROMPT, *TV_DECOYS, *TV_FURNITURE, *DESK_SIGNS, "chair"], imgsz=640)
    screens = [
        d for d in dets
        if d.prompt == TV_PROMPT and d.conf >= TV_MIN_CONFIDENCE and d.box.w >= TV_MIN_WIDTH * small.width
    ]
    signs = [d.box for d in dets if d.conf >= DESK_SIGNS.get(d.prompt, 2)]
    chairs = [d.box for d in dets if d.prompt == "chair" and d.conf >= CHAIR_CONFIDENCE]
    furniture = [
        d for d in dets if d.prompt in TV_FURNITURE
        and not any(stands_on(s, d.box) for s in signs) and not any(stands_before(c, d.box) for c in chairs)
    ]
    for screen in sorted(screens, key=lambda d: -d.conf):
        if fits := furniture_under_tv(screen.box, [d.box for d in furniture]):
            best = max(fits, key=lambda i: furniture[i].conf)
            return Detection(label, _enlarge(furniture[best].box, 1 / scale, image.size), screen.conf)
    return None


def _enlarge(box: Box, factor: float, size: tuple[int, int]) -> Box:
    """scale_box gibi, ama destek kuralının gerektirdiği maskeyi de asıl görüntünün boyutuna getir."""
    if factor == 1.0:
        return box
    mask = box.mask
    if mask is not None:
        mask = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
    return replace(scale_box(box, factor), mask=mask)


def with_tv_stand(
    dets: list[Detection], stand: Detection | None, stand_prompts: set[str], other_anchors: set[str],
) -> list[Detection]:
    """Bulunan üniteyi tespitlere kat. Aynı mobilyaya verilen zayıf "cabinet" veya "desk" adı ünitenin yerini başka
    bir çapaya kaptırmasın. O ad güçlüyse mobilya gerçekten odur (üstünde ekran duran çalışma masası), ünite eklenmez."""
    if stand is None:
        return dets
    rivals = [d for d in dets if d.prompt in other_anchors and box_iou(d.box, stand.box) >= SAME_OBJECT_IOU]
    if any(d.conf >= TV_RIVAL_CONFIDENCE for d in rivals):
        return dets
    return [d for d in dets if d.prompt not in stand_prompts and all(d is not r for r in rivals)] + [stand]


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


def crop(image: Image.Image, box: Box) -> Image.Image | None:
    """Kutuyu görüntü sınırına kırp. Geriye alan kalmazsa None: çağıran bu kutuyu atlamalı."""
    x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
    x2, y2 = min(image.width, int(box.x2)), min(image.height, int(box.y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return image.crop((x1, y1, x2, y2))
