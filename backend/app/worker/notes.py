"""Kurulum notunu çözümle, nesneleri bul ve yalnızca geçici önerilere uygula."""

import base64
import json
import logging
import math
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import NamedTuple

from PIL import Image, ImageDraw, ImageFont

from .. import cloud_ai
from ..config import Settings, get_settings
from ..drafts import MAX_NOTE_OBJECTS, Draft, DraftFiles, Sentence, Suggestion, similar_items
from ..kinds import ANCHOR_KINDS, CHECK_LABELS, ITEM_KINDS, anchor_entries, can_add_anchor
from ..media import open_media_image
from ..spatial import SAME_OBJECT_IOU, Box, box_iou
from ..textmatch import name_key, prompt_list
from . import video, vlm
from .vision import JobTimeoutException

log = logging.getLogger(__name__)
KINDS = {kind.type: kind for kind in (*ANCHOR_KINDS, *ITEM_KINDS)}
SPEECH_FPS = 4
# "Burası bizim odamız" ve "burası benim tarafım" cümlelerinden model `room`, `corner` ve `side` nesneleri çıkarıyor.
PLACES = {
    "room", "house", "home", "apartment", "flat", "dormitory", "dorm", "balcony", "kitchen", "bathroom", "hallway",
    "corridor", "entrance", "wall", "floor", "ceiling", "corner", "area", "side", "space", "section",
}

PARSE = """A user wrote this Turkish note about photos of their room: %s
List the separate physical objects the note talks about. Ignore a surface or place that is only used to say where something is, unless the note also says whose it is or names it.
Known types: %s.
Return ONLY a JSON array: [{"phrase": "exact words from the note", "name": "short Turkish name the user would use to ask for it, e.g. Saatim, Arkadaşımın yatağı", "type": "one known type, or other", "search": ["1 to 3 short common English nouns for this kind of object, without colour or owner"], "look": "English description with every colour, position and owner detail from the note", "furniture": true or false, "owner": "user" or "other" or "unknown", "track": false only if the note says it is rubbish or should not be added, otherwise true}]"""

FIND = """The photos show one room. Red numbered boxes were drawn by an automatic detector, many are wrong or missing.
Find ONE object the user described in Turkish: "%s". Meaning: %s. Kind of object: %s.
Look at the photos themselves. The kind of object must match, then the described position. The colour word can be slightly wrong.
Return ONLY JSON: {"visible": true or false, "photo": photo number where it is seen best, "bbox_2d": [x1, y1, x2, y2] tight box of the object in that photo scaled 0-1000, "boxes": [numbers of all red boxes, in any photo, drawn around exactly this same object, or an empty list]}
If you cannot see such an object in any photo, return {"visible": false}."""

SPEECH_PARSE = """A user filmed their room and talked in Turkish while filming. These are the numbered sentences from speech recognition, some words may be misheard:
%s
List the separate physical objects the user points out. Use earlier sentences to understand words like "bu", "onun", "üstünde". Ignore a surface or place that is only used to say where something is, unless the user also says whose it is or names it. Ignore talk that is not about objects in the room.
Known types: %s.
Return ONLY a JSON array: [{"sentence": number of the sentence, "phrase": "exact words from that sentence", "name": "short Turkish name the user would use to ask for it, e.g. Saatim, Arkadaşımın yatağı", "type": "one known type, or other", "search": ["1 to 3 short common English nouns for this kind of object, without colour or owner"], "look": "English description with every colour, position and owner detail from the speech", "furniture": true or false, "owner": "user" or "other" or "unknown", "track": false only if the user says it is rubbish or should not be added, otherwise true}]"""

SPEECH_FIND = """These photos are video frames in time order, taken while the user was saying in Turkish: "%s". The user points the camera at the object while talking about it.
Find the ONE object meant by: "%s". Meaning: %s. Kind of object: %s.
Look at the photos themselves. The kind of object must match, then the described position. The colour word can be slightly wrong. If several objects of that kind are visible, choose the one the camera is pointed at.
The photo number is written in the top left corner of each photo.
Return ONLY JSON: {"visible": true or false, "photo": number of the photo where it is seen best, "bbox_2d": [x1, y1, x2, y2] tight box of the object in that photo scaled 0-1000, "boxes": [numbers of all red boxes, in any photo, drawn around exactly this same object, or an empty list]}
If you cannot see such an object in any photo, return {"visible": false}."""

TIGHT = """The photo is a close-up of part of a room. Find this object: %s (%s).
Return ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]} with the tight box around the whole object, scaled 0-1000, or {"bbox_2d": null} if it is not in the photo."""


class NoteObject(NamedTuple):
    name: str
    type: str
    phrase: str
    look: str
    search: tuple[str, ...]
    furniture: bool
    owner: str
    track: bool
    sentence: int = 0  # Yazılı notta 0, konuşmada 1'den başlar.

    @property
    def category(self) -> str:
        return "anchor" if KINDS.get(self.type) in ANCHOR_KINDS else "item"

    @property
    def prompt(self) -> str:
        return ", ".join(self.search) if self.type == "other" else KINDS[self.type].detector_prompt

    @property
    def is_place(self) -> bool:
        """Oda, duvar veya köşe takip edilecek eşya değildir. "wall clock" ve "floor lamp" ise eşyadır."""
        word = self.search[0]
        return self.type == "other" and (word in PLACES or word.endswith(("room", " corner", " area", " side")))

    @property
    def supported(self) -> bool:
        # Eşya istemi veritabanında en çok 80 karakter olabilir.
        return self.type != "book" and not (self.type == "other" and self.furniture) and len(self.prompt) <= 80


class Found(NamedTuple):
    obj: NoteObject
    photo_index: int
    bbox: tuple[float, float, float, float]
    boxes: tuple[int, ...]
    check: tuple[bool, str] | None = None

    @property
    def accepted(self) -> bool:
        return self.check is None or self.check[0]


class Look(NamedTuple):
    """Bir bakışın sonucu. `boxes`, modelin bu nesneye ait dediği dedektör kutularının numaralarıdır."""
    found: Found | None
    boxes: tuple[int, ...] = ()


def _json(text: str):
    """Model yanıtı kod bloğuna veya açıklamaya sarabilir. İlk `[` veya `{` ile eşinin sonuncusu arasını oku."""
    start = min((i for i in map(text.find, "[{") if i >= 0), default=0)
    return json.loads(text[start:text.rfind("]" if text[start:start + 1] == "[" else "}") + 1])


def _search_words(value: object) -> tuple[str, ...]:
    """Geçerli dedektör kelimeleri. Model "Rubik's cube" gibi büyük harf ve kıvrık kesme işareti yazabiliyor."""
    words = [" ".join(w.replace("’", "'").lower().split()) for w in value if isinstance(w, str)] \
        if isinstance(value, list) else []
    valid = [w for w in words if re.fullmatch("[a-z0-9' -]{2,40}", w) and re.search("[a-z0-9]", w)]
    return tuple(dict.fromkeys(valid))[:3]


def parse_objects(text: str, sentence_count: int = 0) -> list[NoteObject]:
    rows = _json(text)
    if not isinstance(rows, list):
        return []
    objects = []
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip() for k in ("name", "type", "phrase", "look")
        ):
            continue
        name, kind, search = row["name"], row["type"], _search_words(row.get("search"))
        sentence = row.get("sentence") if sentence_count else 0
        if sentence_count and (type(sentence) is not int or not 1 <= sentence <= sentence_count):
            continue
        if (len(name) > 60 or not name.isprintable() or not name_key(name)
                or kind not in CHECK_LABELS and kind != "other"
                or row.get("owner") not in ("user", "other", "unknown")
                or type(row.get("furniture")) is not bool or type(row.get("track")) is not bool or not search):
            continue
        objects.append(NoteObject(name.strip(), kind, row["phrase"], row["look"], search,
                                  row["furniture"], row["owner"], row["track"], sentence))
        if len(objects) == MAX_NOTE_OBJECTS:
            break
    return objects


def scaled_box(data: object, region: tuple[int, int, int, int]) -> tuple[float, float, float, float] | None:
    """Binde ölçeğindeki kutuyu özgün karedeki kesitin sınırlarına taşı."""
    coords = data.get("bbox_2d") if isinstance(data, dict) else None
    if not isinstance(coords, list) or len(coords) != 4 or not all(
        type(n) in (int, float) and 0 <= n <= 1000 for n in coords
    ):
        return None
    x1, y1, x2, y2 = coords
    left, top, right, bottom = region
    w, h = right - left, bottom - top
    if x2 <= x1 or y2 <= y1:
        return None
    return left + x1 * w / 1000, top + y1 * h / 1000, left + x2 * w / 1000, top + y2 * h / 1000


def tight_region(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    pad = max(box.w, box.h) * 0.6
    return (max(0, math.floor(box.x1 - pad)), max(0, math.floor(box.y1 - pad)),
            min(width, math.ceil(box.x2 + pad)), min(height, math.ceil(box.y2 + pad)))


def _match(s: Suggestion, number: int, found: Found) -> tuple[bool, bool, float, bool] | None:
    obj = found.obj
    same = s.type == obj.type
    if s.category != obj.category or (not same and s.check == "ok"):
        return None
    overlap = box_iou(Box(*s.bbox), Box(*found.bbox)) if s.photo_index == found.photo_index else 0.0
    in_boxes = number in found.boxes
    direct = overlap >= SAME_OBJECT_IOU or in_boxes
    if direct or (same and s.category == "anchor"):
        return same, direct, overlap if direct else 0.0, in_boxes
    return None


def _suggestion(
    found: Found, old: Suggestion | None, key: str, existing_items, *, twin: bool = False, direct: bool = False,
) -> Suggestion:
    obj = found.obj
    anchor = obj.category == "anchor"
    similar = [] if anchor else similar_items(obj.prompt, existing_items)
    note = "skip" if not obj.track else "other" if obj.owner == "other" else "mine"
    check = None if found.check is None else "ok" if found.check[0] else "doubt"
    selected = check != "doubt" and not similar and (note == "mine" or (note == "other" and anchor))
    row = Suggestion(
        key=old.key if old else key, category=obj.category, type=obj.type, name=obj.name,
        detector_prompt=obj.prompt, similar_items=similar, photo_index=found.photo_index, bbox=found.bbox,
        confidence=old.confidence if old else 0, note=note, selected=selected, check=check,
        check_object=found.check[1] if found.check else None,
    )
    if anchor and old and old.type == obj.type:
        if not twin:
            row.seen_count, row.seen_photo_index = old.seen_count, old.seen_photo_index
        if (not twin or direct) and check != "ok":
            row.photo_index, row.bbox = old.photo_index, old.bbox
        elif row.seen_count > 1 and row.seen_photo_index is None and old.photo_index != row.photo_index:
            row.seen_photo_index = old.photo_index
    return row


def apply_objects(
    suggestions: list[Suggestion], found: list[Found],
    existing_anchors: tuple[str | tuple[str, bool], ...] = (), existing_items=(),
) -> tuple[list[Suggestion], list[str]]:
    """Önce özgün numaraları paylaştır. Birleşen veya yeni kutular başka bir nesneye aday olmasın."""
    occupied = anchor_entries(existing_anchors)
    twin_active = get_settings().twin_anchors_active
    accepted, missing = [], []
    # Aynı türde önce denetimin reddetmediği, sonra kullanıcının açıkça sahiplendiği nesne yer alır.
    for hit in sorted(found, key=lambda f: (
        f.obj.owner == "other", f.check is not None and not f.check[0], f.obj.owner != "user", f[:-1], f.check or (),
    )):
        obj = hit.obj
        if not obj.supported:
            missing.append(obj.name)
            continue
        if obj.category == "anchor":
            # Model aynı masaya bir yerde "Masa", bir yerde "Masam" diyor. Aynı sahibin aynı türü tek mobilyadır.
            if twin_active and any(
                prev.obj.type == obj.type and (prev.obj.owner == "other") == (obj.owner == "other") for prev in accepted
            ):
                continue
            same_box = any(
                prev.obj.type == obj.type and prev.photo_index == hit.photo_index
                and box_iou(Box(*prev.bbox), Box(*hit.bbox)) >= SAME_OBJECT_IOU
                for prev in accepted
            )
            if same_box or not can_add_anchor(obj.type, obj.prompt, occupied, twin_anchors_active=twin_active):
                missing.append(obj.name)
                continue
            occupied.append((frozenset(prompt_list(obj.prompt)), True))
        accepted.append(hit)

    matches = defaultdict(list)
    remaining = []
    # Çakışmada önce aynı türü, sonra doğrudan eşleşmeyi ve en yüksek örtüşmeyi seç. Eşitliği yukarıdaki sıra bozar.
    for number, s in enumerate(suggestions, 1):
        candidates = [(score, i) for i, hit in enumerate(accepted) if (score := _match(s, number, hit))]
        if candidates:
            score, index = max(candidates, key=lambda pair: pair[0])
            matches[index].append((score, s))
        else:
            remaining.append(s.model_copy())

    result = []
    added_types = set()
    anchor_counts = Counter(hit.obj.type for hit in accepted if hit.obj.category == "anchor")
    for i, hit in enumerate(accepted):
        best, old = max(matches[i], key=lambda pair: pair[0]) if matches[i] else (None, None)
        if old is None and hit.obj.category == "item":
            added_types.add(hit.obj.type)
        result.append(_suggestion(
            hit, old, f"note-{i + 1}", existing_items,
            twin=anchor_counts[hit.obj.type] > 1, direct=bool(best and best[1]),
        ))
    for s in remaining:
        if s.note is None and s.category == "item" and s.type in added_types:
            s.selected = False
    result.extend(remaining)
    names = set()
    for s in result:
        stem = re.sub(r" \d+$", "", s.name)
        base, suffix = (stem if name_key(stem) in names else s.name), 2
        while name_key(s.name) in names:
            s.name = f"{base} {suffix}"
            suffix += 1
        names.add(name_key(s.name))
    return result, missing


def _resize(image: Image.Image, side: int) -> Image.Image:
    scale = side / max(image.size)
    return image.resize(tuple(max(1, round(n * scale)) for n in image.size), Image.Resampling.LANCZOS)


def _jpeg(image: Image.Image) -> dict:
    stream = BytesIO()
    image.save(stream, "JPEG", quality=88)
    url = "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


class Frame(NamedTuple):
    index: int
    path: Path
    time: float = 0
    score: float = 0
    key: bool = True


def _speech_frames(paths: list[Path], photos: list[Frame], key_times: dict[float, int]) -> list[Frame]:
    # Aynı zamandaki iki kopyadan yalnızca dedektörün gördüğünü kullan.
    frames = {i / SPEECH_FPS: Frame(len(photos) + i, path, key=False) for i, path in enumerate(paths)}
    frames.update({time: photos[i] for time, i in key_times.items()})
    return [frame._replace(time=time, score=video.sharpness_score(video._thumbnail(frame.path)))
            for time, frame in sorted(frames.items())]


def select_speech_frames(frames: list[Frame], sentence: Sentence, retry: bool = False) -> list[Frame]:
    """Zaman sırasındaki net kareleri eşit gruplara ayır. Grupta anahtar kareye öncelik ver."""
    before, after, limit = (1.6, 1.8, 6) if retry else (0.4, 0.6, 4)
    window = [f for f in frames if sentence.start - before <= f.time <= sentence.end + after]
    if not window:
        return []
    cutoff = max(f.score for f in window) * 0.25
    sharp = [f for f in window if f.score >= cutoff]
    groups = min(limit, len(sharp))
    size, extra = divmod(len(sharp), groups)
    selected, start = [], 0
    for i in range(groups):
        stop = start + size + (i < extra)
        selected.append(max(sharp[start:stop], key=lambda f: (f.key, f.score)))
        start = stop
    return selected


@lru_cache(maxsize=64)
def _small_frame(path: Path) -> tuple[tuple[int, int], Image.Image]:
    """Özgün boyut ve FIND'a giden küçük kopya. Aynı 4K kare her nesne için yeniden açılmasın. Kopyaya çizme."""
    with open_media_image(path) as image:
        return image.size, _resize(image, 1024)


def _photos(frames: list[Frame], suggestions: list[Suggestion], *, numbered: bool = False) -> list[dict]:
    parts = []
    font = ImageFont.load_default(size=20)
    for position, photo in enumerate(frames, 1):
        (w, h), small = _small_frame(photo.path)
        frame = small.copy()
        draw = ImageDraw.Draw(frame)
        for number, s in enumerate(suggestions, 1):
            if s.photo_index != photo.index:
                continue
            x1, y1, x2, y2 = s.bbox
            x, y = round(x1 * frame.width / w), round(y1 * frame.height / h)
            draw.rectangle((x, y, round(x2 * frame.width / w), round(y2 * frame.height / h)),
                           outline="red", width=3)
            width = round(draw.textlength(str(number), font=font)) + 8
            x, y = min(x, frame.width - width), min(y, frame.height - 25)
            draw.rectangle((x, y, x + width, y + 25), fill="red")
            draw.text((x + 4, y + 1), str(number), fill="white", font=font)
        if numbered:
            draw.rectangle((0, 0, 47, 47), fill="black")
            draw.text((24, 24), str(position), fill="white", font=ImageFont.load_default(size=36), anchor="mm")
        parts.extend([{"type": "text", "text": f"Photo {position}:"}, _jpeg(frame)])
    return parts


def _ask(active, prompt: str, tokens: int, images: list[dict] | None = None, item: Settings | None = None) -> str:
    """`item` eşya modelinin ayarlarıdır, verilmezse ana modele sor."""
    settings = item or get_settings()
    content = [*images, {"type": "text", "text": prompt}] if images else prompt  # ölçümdeki sıra: görseller önce
    if not active() or vlm.vlm_budget_exhausted() or (timeout := vlm._request_timeout(item=item is not None)) <= 0:
        raise TimeoutError
    try:
        answer = cloud_ai.chat_completion(
            [{"role": "user", "content": content}], model=settings.cloud_vlm_model, settings=settings,
            temperature=0, max_tokens=tokens, timeout=timeout,
        )
    except JobTimeoutException:
        raise
    except Exception:
        if item is not None:
            vlm._record_item_result(False)
        raise
    if item is not None:
        vlm._record_item_result(True)
    if vlm.vlm_budget_exhausted():
        raise TimeoutError
    return answer


def _locate(
    obj: NoteObject, draft: Draft, frames: list[Frame], images, active, image_lock, check_crop,
    pointer: Settings | None = None,
) -> Look:
    """Kaba yeri `pointer` (verilmezse ana model) gösterir. Son kutuyu her zaman ana model çizer."""
    sentence = draft.speech[obj.sentence - 1] if obj.sentence else None
    args = (obj.phrase, obj.look, ", ".join(obj.search))
    prompt = SPEECH_FIND % (sentence.text, *args) if sentence else FIND % args
    photos = frames
    for retry in (False, True):
        if sentence:
            photos = select_speech_frames(frames, sentence, retry)
            if not photos:
                continue
            with image_lock:
                images = _photos(photos, draft.suggestions, numbered=True)
        data = _json(_ask(active, prompt, 300, images, pointer))
        if data.get("visible") is not False:
            break
    else:
        return Look(None)
    number = data.get("photo")
    if data.get("visible") is not True or type(number) is not int or not 1 <= number <= len(photos):
        raise ValueError("Geçersiz kare")
    photo = photos[number - 1]
    shown = {p.index for p in photos}
    boxes = tuple(n for n in data.get("boxes") or [] if type(n) is int and 1 <= n <= len(draft.suggestions)
                  and draft.suggestions[n - 1].photo_index in shown)
    # Büyük özgün fotoğrafları aynı anda belleğe alma. İstekler sırasında kilit tutulmaz.
    with image_lock, open_media_image(photo.path) as image:
        coarse = scaled_box(data, (0, 0, *image.size))
        if not coarse:
            raise ValueError("Geçersiz arama kutusu")
        region = tight_region(Box(*coarse), *image.size)
        piece = _resize(image.crop(region), 896)
    answer = _ask(active, TIGHT % (obj.search[0], obj.look), 150, [_jpeg(piece)])
    try:
        bbox = scaled_box(_json(answer), region)
    except (TypeError, ValueError, RecursionError):
        bbox = None
    if not bbox or min((box := Box(*bbox)).w, box.h) < 8:
        return Look(None, boxes)
    check = None
    if get_settings().setup_check_active:
        label = CHECK_LABELS.get(obj.type) or " or ".join(obj.search)
        with image_lock, open_media_image(photo.path) as image:
            crop = check_crop(image, box)
        check = vlm.check_suggestion(crop, label, active)  # Yanıt gelmezse öneri denetimsiz kalır.
    return Look(Found(obj, photo.index, bbox, boxes, check), boxes)


def group_mentions(objects: list[NoteObject]) -> list[list[NoteObject]]:
    """Aynı adla yeniden söylenen nesne tektir. Gerçek videoda "Masam" iki kez geçince ikinci masa yerini kapmıştı."""
    groups = defaultdict(list)
    for obj in objects:
        groups[obj.type, name_key(obj.name)].append(obj)
    return list(groups.values())


def _detected(obj: NoteObject, suggestions: list[Suggestion], numbers: set[int]) -> Found | None:
    """Kutu çizilemediyse modelin aynı nesne dediği, aynı türdeki tek dedektör kutusu. Denetim reddettiyse kullanma."""
    rows = [(n, s) for n in sorted(numbers) if (s := suggestions[n - 1]).type == obj.type and s.check != "doubt"]
    if obj.category != "item" or len(rows) != 1:
        return None
    number, s = rows[0]
    return Found(obj, s.photo_index, tuple(s.bbox), (number,), (True, s.check_object) if s.check == "ok" else None)


def _locate_mentions(mentions: list[NoteObject], draft: Draft, timed, photos, *args) -> Found | None:
    """Denetimin onayladığı ilk sonucu kullan. Önce bütün sözlere ana modelle bak. Ana model nesneyi tanıyıp yerini
    kaydırabiliyor (67 nesnenin 32'si), bu yüzden bulunamayana ikinci kez eşya modelinin gösterdiği yerde bak.
    O da olmazsa dedektör kutusunu, reddedilen ilk sonucu, hiç yanıt alınamadıysa hatayı ver."""
    # Ad ilk sözden gelir. Sahiplik herhangi birinde söylenmiş olabilir ("masam", sonra "masada").
    known = dict(name=mentions[0].name, track=all(m.track for m in mentions),
                 owner=next((m.owner for m in mentions if m.owner != "unknown"), "unknown"))
    objects = [m._replace(**known) for m in mentions]
    doubtful, error, answered, boxes = None, None, False, set()
    for second in (False, True):
        pointer = vlm._item_settings(get_settings()) if second else None
        if second and pointer is None:
            break
        for obj in objects:
            try:
                look = _locate(obj, draft, timed if obj.sentence else photos, *args, pointer)
            except JobTimeoutException:
                raise
            except Exception as exc:
                error = exc
                continue
            answered = True
            if look.found and look.found.accepted:
                return look.found
            doubtful = doubtful or look.found
            boxes.update(look.boxes)
    if hit := _detected(objects[0], draft.suggestions, boxes) or doubtful:
        return hit
    if not answered:
        raise error
    return None


def _parse_sources(draft: Draft, active) -> list[NoteObject]:
    labels = "; ".join(f"{kind} = {label}" for kind, label in CHECK_LABELS.items())
    sources = []
    if draft.note:
        sources.append((PARSE % (json.dumps(draft.note, ensure_ascii=False), labels), 2000, 0))
    if draft.use_speech and draft.speech:
        lines = "\n".join(f"{i}. {s.text}" for i, s in enumerate(draft.speech, 1))
        sources.append((SPEECH_PARSE % (lines, labels), 3500, len(draft.speech)))
    objects, error = [], None
    for prompt, tokens, count in sources:
        if len(objects) == MAX_NOTE_OBJECTS:
            break
        try:
            parsed = parse_objects(_ask(active, prompt, tokens), count)
            objects.extend(parsed[:MAX_NOTE_OBJECTS - len(objects)])
        except JobTimeoutException:
            raise
        except Exception as exc:
            error = exc
            log.warning("Notun bir bölümü çözümlenemedi (%s)", type(exc).__name__)
    if error and not objects:
        raise error
    return objects


def _keep_frames(files: DraftFiles, draft: Draft, frames: list[Frame], suggestions: list[Suggestion]) -> None:
    """Geçici indisleri, tüm aramalar bittikten sonra tek seferde taslak indislerine çevir."""
    paths = {f.index: f.path for f in frames if not f.key}
    saved, photos = {}, []
    with ExitStack() as rollback:
        for s in suggestions:
            if s.photo_index not in paths:
                continue
            if s.photo_index not in saved:
                with open_media_image(paths[s.photo_index]) as image:
                    saved[s.photo_index] = len(draft.photos) + len(photos)
                    photos.append(files.save_frame(image, rollback))
            s.photo_index = saved[s.photo_index]
        draft.photos.extend(photos)
        rollback.pop_all()


def process_note(files: DraftFiles, draft: Draft, anchors, items, check_crop, key_times, speech_frames) -> None:
    """Bütün istekler bitmeden önerileri değiştirme. Hata yanıtı ve not günlüğe girmesin."""
    if not get_settings().setup_note_active:
        draft.note_failed = True
        return
    active = (files.directory / "draft.json").is_file
    try:
        with vlm.vlm_budget(60), vlm.VlmPool(6) as pool:
            objects = _parse_sources(draft, active)
            if not objects:
                if draft.note:
                    raise ValueError("Notta geçerli nesne yok")
                return  # Videoda yalnızca arka plan sohbeti olabilir, bu bir hata değildir.
            candidates, missing = [], []
            for obj in objects:
                if obj.is_place:
                    continue
                if obj.supported:
                    candidates.append(obj)
                else:
                    missing.append(obj.name)
            if not active():
                return
            photos = [Frame(i, files.file(p.filename)) for i, p in enumerate(draft.photos)]
            images = _photos(photos, draft.suggestions) if any(not obj.sentence for obj in candidates) else []
            timed = []
            if any(obj.sentence for obj in candidates):
                timed = _speech_frames(speech_frames, photos, key_times)
            image_lock = Lock()
            pending = [(group[0], pool.submit(_locate_mentions, group, draft, timed, photos, images,
                                              active, image_lock, check_crop))
                       for group in group_mentions(candidates) if active()]
            found, errors = [], 0
            for obj, future in pending:
                try:
                    hit = pool.result(future)
                except JobTimeoutException:
                    raise
                except Exception as exc:  # Tek nesnedeki hata bütün notu silmesin.
                    log.warning("Nottaki bir nesne aranamadı (%s)", type(exc).__name__)
                    hit, errors = None, errors + 1
                if hit is None:
                    missing.append(obj.name)
                else:
                    found.append(hit)
            if not active():
                return
            if pending and errors == len(pending):
                raise RuntimeError("Hiçbir nesne aranamadı")
            suggestions, skipped = apply_objects(draft.suggestions, found, anchors, items)
            _keep_frames(files, draft, timed, suggestions)
            draft.suggestions, draft.note_missing = suggestions, sorted(missing + skipped)
    except JobTimeoutException:
        raise
    except Exception as exc:
        draft.note_failed = True
        log.warning("Kurulum notu işlenemedi (%s)", type(exc).__name__)
