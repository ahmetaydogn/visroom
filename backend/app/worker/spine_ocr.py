"""Kitap sırtlarını PaddleOCR (PP-OCRv5, resmî ONNX modelleri) ile oku. Tamamen yereldir ve işlemcide çalışır.
Görsel modelin kaçırdığı kitaplar için ikinci okuyucudur: ikisi farklı sırtları kaçırır."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

log = logging.getLogger("visroom.worker")

# (depo, sürüm). Sürüm sabittir: eşikler bu ağırlıklarla ölçüldü.
DETECTOR = ("PaddlePaddle/PP-OCRv5_mobile_det_onnx", "e6f4fa85f00e168c862bc462aebca69eef9b3d3d")
RECOGNIZER = ("PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx", "89d3a50e2c27e2e7cceeab0e944c25c807d5db4f")
SIDE = 2560  # bandın uzun kenarı bu boya getirilir
MAX_UPSCALE = 3.0  # küçük bant daha fazla büyütülünce yeni ayrıntı çıkmaz
PIXEL_SCORE, BOX_SCORE, UNCLIP = 0.3, 0.6, 1.5  # modelin kendi ayarları (inference.yml)
READ_SCORE = 0.5
SURE_SCORE = 0.9  # bu yönde okunan yazı için ters yönü deneme
TEXT_HEIGHT = 48
# Görsel modelin 0,72'si burada dar gelir: "SARAN" Satranç'a, "Ca" Çan'a uyuyordu.
MATCH_RATIO = 0.84
# Süslü yazının bir kelimesi okunmayabilir: "Çarpık Aşk" sırtından yalnızca "AŞK" kaldı.
MIN_TITLE = 4
MAX_JOINED = 4


@dataclass(frozen=True)
class TextLine:
    """`direction`: yatay `flat`, dik yazı yukarıdan aşağıya `down`, aşağıdan yukarıya `up` okunur."""
    direction: str
    x1: float
    y1: float
    x2: float
    y2: float
    text: str


def searchable(titles: list[str]) -> list[str]:
    """Başka bir adın parçası olabilecek kadar kısa adları çıkar, onları yalnızca görsel model arar."""
    return [title for title in titles if sum(c.isalnum() for c in title) >= MIN_TITLE]


def _shared(a1: float, a2: float, b1: float, b2: float) -> float:
    """İki aralığın ortak kısmı / kısa aralık."""
    return (min(a2, b2) - max(a1, b1)) / max(min(a2 - a1, b2 - b1), 1e-6)


def _chains(lines: list[TextLine], follows) -> list[list[TextLine]]:
    chains: list[list[TextLine]] = []
    for line in lines:
        chain = next((c for c in chains if follows(c[-1], line)), None)
        if chain is None:
            chains.append([line])
        else:
            chain.append(line)
    return chains


def join_lines(lines: list[TextLine]) -> list[str]:
    """Tek tek satırlara, aynı sırtta bölünmüş başlıkların birleşik hâllerini ekle ("BEDEN" + "DİLİ")."""
    texts = [line.text for line in lines]
    flat = sorted((l for l in lines if l.direction == "flat"), key=lambda l: l.y1)

    def below(a: TextLine, b: TextLine) -> bool:
        height = max(a.y2 - a.y1, b.y2 - b.y1)
        return -0.5 * height < b.y1 - a.y2 < 0.9 * height and _shared(a.x1, a.x2, b.x1, b.x2) > 0.4

    chains = _chains(flat, below)
    for direction in ("down", "up"):
        up = direction == "up"
        spine = sorted((l for l in lines if l.direction == direction), key=lambda l: l.y1, reverse=up)
        chains += _chains(spine, lambda a, b: _shared(a.x1, a.x2, b.x1, b.x2) > 0.5)
        for a in spine:  # dik yazılmış iki satırlık başlık: satırlar yan yanadır
            for b in spine:
                step = ((a.x1 + a.x2) - (b.x1 + b.x2)) / 2 * (-1 if up else 1)
                width = max(a.x2 - a.x1, b.x2 - b.x1)
                if a is not b and 0 < step < 1.6 * width and _shared(a.y1, a.y2, b.y1, b.y2) > 0.5:
                    texts.append(f"{a.text} {b.text}")
    for chain in chains:
        for start in range(len(chain)):
            for end in range(start + 2, min(len(chain), start + MAX_JOINED) + 1):
                texts.append(" ".join(line.text for line in chain[start:end]))
    return texts


def decode(scores: np.ndarray, charset: list[str]) -> tuple[str, float]:
    """CTC çözümü: 0. sınıf boşluktur, art arda gelen aynı harf bir kez yazılır."""
    best = scores.argmax(axis=1)
    keep = [i for i, c in enumerate(best) if c and (i == 0 or c != best[i - 1])]
    if not keep:
        return "", 0.0
    text = "".join(charset[best[i]] for i in keep if best[i] < len(charset)).strip()
    return text, float(scores[keep, best[keep]].mean())


def text_quads(heat: np.ndarray, width: int, height: int) -> list[np.ndarray]:
    """Yazı olasılığı haritasından, özgün görüntü koordinatında dört köşeli yazı kutuları çıkar."""
    import cv2

    contours, _ = cv2.findContours((heat > PIXEL_SCORE).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    ratio = np.array([width / heat.shape[1], height / heat.shape[0]], np.float32)
    quads = []
    for contour in contours[:1000]:
        x, y, w, h = cv2.boundingRect(contour)
        inside = np.zeros((h, w), np.uint8)
        cv2.drawContours(inside, [contour - [x, y]], -1, 1, -1)
        if heat[y:y + h, x:x + w][inside > 0].mean() < BOX_SCORE:
            continue
        center, (rw, rh), angle = cv2.minAreaRect(contour)
        if min(rw, rh) < 3:
            continue
        grow = rw * rh * UNCLIP / (rw + rh)  # model yazının yalnızca çekirdeğini işaretler
        quads.append(cv2.boxPoints((center, (rw + grow, rh + grow), angle)) * ratio)
    return quads


def cut_quad(pixels: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    """Eğik yazı kutusunu düz bir dikdörtgene çevir."""
    import cv2

    total, diff = quad.sum(axis=1), quad[:, 1] - quad[:, 0]
    corners = np.float32([quad[total.argmin()], quad[diff.argmin()], quad[total.argmax()], quad[diff.argmax()]])
    a, b, c, d = corners
    w = int(max(np.linalg.norm(a - b), np.linalg.norm(c - d)))
    h = int(max(np.linalg.norm(a - d), np.linalg.norm(b - c)))
    if min(w, h) < 4:
        return None
    target = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    matrix = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(pixels, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _model_files(source: tuple[str, str]) -> tuple[str, str]:
    """Model diskteyse internete hiç çıkma."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo, revision = source

    def fetch(name: str) -> str:
        try:
            return hf_hub_download(repo, name, revision=revision, local_files_only=True)
        except LocalEntryNotFoundError:
            log.info("%s önbellekte yok, Hugging Face üzerinden indiriliyor.", repo)
            return hf_hub_download(repo, name, revision=revision)

    return fetch("inference.onnx"), fetch("inference.yml")


class SpineReader:
    """İki ONNX modelini bir kez yükler. Ekran kartı belleği kullanmaz."""

    def __init__(self, detector=None, recognizer=None, charset: list[str] | None = None) -> None:
        if detector is None:
            import yaml

            detector = self._session(_model_files(DETECTOR)[0])
            weights, config = _model_files(RECOGNIZER)
            recognizer = self._session(weights)
            with open(config, encoding="utf-8") as stream:
                charset = ["", *yaml.safe_load(stream)["PostProcess"]["character_dict"], " "]
        self._detector, self._recognizer, self._charset = detector, recognizer, charset or [""]

    @staticmethod
    def _session(path: str):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, (os.cpu_count() or 2) * 2 // 3)  # bilgisayar kullanılabilir kalsın
        options.log_severity_level = 3
        return onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    @staticmethod
    def _run(session, batch: np.ndarray) -> np.ndarray:
        return session.run(None, {session.get_inputs()[0].name: batch})[0]

    def _find(self, pixels: np.ndarray) -> list[np.ndarray]:
        import cv2

        height, width = pixels.shape[:2]
        scale = min(SIDE / max(height, width), MAX_UPSCALE)
        size = tuple(max(32, round(side * scale / 32) * 32) for side in (width, height))
        small = cv2.resize(pixels, size, interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        small = (small - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        return text_quads(self._run(self._detector, small.transpose(2, 0, 1)[None])[0, 0], width, height)

    def _recognize(self, piece: np.ndarray) -> tuple[str, float]:
        import cv2

        width = min(3200, max(16, round(piece.shape[1] * TEXT_HEIGHT / piece.shape[0])))
        line = cv2.resize(piece, (width, TEXT_HEIGHT), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 127.5 - 1
        return decode(self._run(self._recognizer, line.transpose(2, 0, 1)[None])[0], self._charset)

    def _read_piece(self, piece: np.ndarray) -> tuple[str, str, float]:
        """(yön, metin, güven). Sırt yazısı iki yönde de basılabilir, daha güvenli okunan yön kalır."""
        if piece.shape[0] < 1.5 * piece.shape[1]:
            return "flat", *self._recognize(piece)
        up = "up", *self._recognize(np.rot90(piece, -1).copy())
        if up[2] >= SURE_SCORE:
            return up
        return max(up, ("down", *self._recognize(np.rot90(piece).copy())), key=lambda r: r[2])

    def lines(self, image: Image.Image) -> list[TextLine]:
        pixels = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()  # modeller BGR bekler
        found = []
        for quad in self._find(pixels):
            piece = cut_quad(pixels, quad)
            if piece is None:
                continue
            direction, text, score = self._read_piece(piece)
            if score >= READ_SCORE and len(text) > 1:
                (x1, y1), (x2, y2) = quad.min(axis=0), quad.max(axis=0)
                found.append(TextLine(direction, float(x1), float(y1), float(x2), float(y2), text))
        return sorted(found, key=lambda l: (l.x1 + l.x2, l.y1))

    def read(self, image: Image.Image) -> list[str]:
        return join_lines(self.lines(image))
