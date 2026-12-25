"""Bulma ve kayıtta aynı istemleri kullan. places.js ile eşitliği test edilir."""

import re
from typing import NamedTuple

from .textmatch import normalize, prompt_list

DEFAULT_MIN_CONFIDENCE = 0.35


class Kind(NamedTuple):
    name: str
    detector_prompt: str
    type: str
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    preselect_confidence: float | None = 0.50


ITEM_KINDS = (
    Kind("Termos", "thermos, bottle, water bottle", "bottle"),
    Kind("Defter", "open notebook", "notebook"),
    Kind("Kulaklık kutusu", "earbuds case", "case"),
    Kind("Kulaklık", "headphones", "headphones"),
    Kind("Oyun kumandası", "game controller", "gamepad"),
    Kind("Cüzdan", "wallet", "wallet"),
    Kind("Kol saati", "wristwatch", "watch"),
    Kind("Dizüstü bilgisayar", "laptop", "laptop"),
    Kind("Telefon", "cell phone", "phone"),
    Kind("Tablet", "tablet", "tablet"),
    Kind("Anahtar", "keys", "key"),
    Kind("Bardak", "cup, mug", "cup"),
    Kind("Kalem", "pen, pencil", "pen"),
    Kind("Çanta", "backpack, bag", "bag"),
    Kind("Gözlük", "glasses", "glasses"),
    Kind("Klavye", "keyboard", "keyboard"),
    Kind("Fare", "mouse", "mouse"),
    Kind("Mikrofon", "microphone", "mic"),
    Kind("Kumanda", "remote control", "remote"),
    Kind("Kitap", "book", "book"),
)

ANCHOR_KINDS = (
    Kind("Çalışma masası", "desk, table", "desk"),
    # 32 karede bookshelf en çok 0,30, shelving unit 0,54 aldı. Tek başına shelf
    # şifonyer ve TV ünitesini de buluyordu.
    Kind("Kitaplık", "bookshelf, shelving unit", "shelf", 0.25, 0.40),
    Kind("Sandalye", "chair", "chair"),
    Kind("Yatak", "bed", "bed"),
    # En yüksek puanlı 8 koltuktan 7'si doğruydu.
    Kind("Koltuk", "sofa, couch", "sofa", 0.30),
    Kind("Sehpa", "stool", "stool"),
    # En yüksek puanlı 4 orta sehpanın 4'ü de doğruydu.
    Kind("Orta sehpa", "coffee table", "coffeetable"),
    Kind("Komodin", "nightstand, dresser, cabinet", "nightstand"),
    # TV ünitesi kendi adıyla neredeyse bulunmuyor (tek doğru örnek 0,43). worker/vision.py onu televizyonun altındaki
    # mobilyadan çıkarır: ayarda kullanılmayan 160 karede 5 öneriden 3'ü doğruydu, 2'si ekranlı masaydı.
    # Dolap perde ve balkon kapısıyla karışıyor. Bu iki türde puan ne olursa olsun kullanıcı seçsin.
    Kind("TV ünitesi", "tv stand, tv cabinet", "tvstand", 0.30, None),
    Kind("Dolap", "closet, wardrobe", "wardrobe", 0.40, None),
)

# YOLOE bu iki yeri bulamıyor (292 karede "floor" 2 kutu, "wall shelf" en çok 1 raf). Taramada aranmazlar,
# görsel modelin cevabıyla kullanılırlar (vlm.ask_surface). Kurulum önerilerine girmezler.
SURFACE_KINDS = (
    Kind("Zemin", "floor", "floor"),
    Kind("Duvar rafı", "wall shelf", "wallshelf"),
)


def surface_kind(prompt: str) -> Kind | None:
    """Çapa istemi yalnızca zemini veya duvar rafını anlatıyorsa türünü ver."""
    words = prompt_list(prompt)
    return next((kind for kind in SURFACE_KINDS if words == [kind.detector_prompt]), None)


# Taramada görsel olarak ayırt edilebilen ikiz mobilya türleri (kitaplık ve TV ünitesi hariç).
TWIN_KINDS = frozenset({"bed", "desk", "chair", "sofa", "stool", "coffeetable", "nightstand", "wardrobe"})


def anchor_entries(
    existing_anchors: tuple[str | tuple[str, bool], ...],
) -> list[tuple[frozenset[str], bool]]:
    """Kayıtlı çapaları (istem kelimeleri, fotoğrafı var mı) çiftlerine dönüştür."""
    entries = []
    for item in existing_anchors:
        prompt, has_photo = (item, False) if isinstance(item, str) else (item[0], bool(item[1]))
        entries.append((frozenset(prompt_list(prompt)), has_photo))
    return entries


def can_add_anchor(
    kind_type: str, prompt: str, existing: list[tuple[frozenset[str], bool]], *, twin_anchors_active: bool,
) -> bool:
    """Aynı türden ikinci mobilyaya yalnızca ayar açıkken, izinli türde ve ilkinin fotoğrafı varken izin ver."""
    words = frozenset(prompt_list(prompt))
    if not words:
        return False
    matches = [has_photo for occupied, has_photo in existing if occupied & words]
    if not matches:
        return True
    return twin_anchors_active and kind_type in TWIN_KINDS and len(matches) == 1 and matches[0]

# Denetimdeki açıklama, yerel dedektörün eşanlamlı istemlerinden bağımsızdır.
# Denetim doğrularsa hazır seçim eşiğinin altında kalsa da işaretli gelir. Eşik altındaki 10 onaylı sandalyenin 10'u da
# doğruydu, diğer türlerde ölçülmedi.
CHECK_SELECTS = {"chair"}
CHECK_LABELS = {
    "bottle": "drink bottle or thermos",
    "notebook": "paper notebook or notepad",
    "case": "earbud charging case",
    "headphones": "headphones or earphones",
    "gamepad": "game controller or gamepad",
    "wallet": "wallet or card holder",
    "watch": "wristwatch or smartwatch",
    "laptop": "laptop computer",
    "phone": "mobile phone",
    "tablet": "tablet computer",
    "key": "key or set of keys",
    "cup": "drinking cup, mug or glass",
    "pen": "pen or pencil",
    "bag": "bag or backpack",
    "glasses": "eyeglasses or sunglasses",
    "keyboard": "computer keyboard",
    "mouse": "computer mouse",
    "mic": "microphone",
    "remote": "remote control",
    "book": "book",
    "desk": "desk or table",
    "shelf": "bookshelf or shelving unit",
    "chair": "chair or desk chair",
    "bed": "bed",
    "sofa": "sofa or couch",
    "stool": "stool or small side table",
    "coffeetable": "coffee table",
    "nightstand": "nightstand, chest of drawers or small cabinet",
    "tvstand": "TV stand",
    "wardrobe": "closet or wardrobe",
}

# Denetimin reddettiği mobilyaya verdiği ad yalnızca ölçülen çiftlerde kullanılır: 200 karede 18 yeni adın 17'si gözle
# doğrulandı. Masada önündeki sandalyenin adını da söyleyebildiği için diğer çiftler kapalıdır.
CHECK_RENAMES = {
    "sofa": {"bed"}, "stool": {"chair"}, "nightstand": {"shelf", "wardrobe"}, "shelf": {"wardrobe"},
}
_CHECK_NAMES = {
    "bed": r"yatak( ve yorgan)?",
    "chair": r"(.* )?sandalye(si)?",
    "shelf": r"(.* )?(kitaplık|kitap rafı)( veya .*)?",
    "wardrobe": r"(.* )?(gard[ıi]?rop|wardrobe)",
}


def renamed_kind(kind_type: str, answer: str) -> Kind | None:
    """Denetimin yanıtındaki ad başka bir mobilya türüyse o türü döndür."""
    text = normalize(answer)
    return next((
        kind for kind in ANCHOR_KINDS
        if kind.type in CHECK_RENAMES.get(kind_type, ()) and re.fullmatch(_CHECK_NAMES[kind.type], text)
    ), None)
