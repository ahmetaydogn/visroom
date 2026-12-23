"""Keşif taraması: beklenen.json'u OLMAYAN büyük fotoğraf klasörlerini veritabanına yazmadan hızlıca tara.

Her fotoğrafta degerlendir.py ile aynı adımlar: YOLOE tespit (eşyalar + çapalar, destek istemleri ayrı geçişte)
-> derinlik -> masa seçimi ve birleştirme (select_anchor_parts) -> destek zinciri -> best_anchor -> vlm_candidate.

Kullanım (worker konteynerinde, GPU ile; Git Bash'te başa MSYS_NO_PATHCONV=1):
    docker compose exec -w /root/.cache/weights worker python -m app.kesfet /data/daginik_masalar [--limit 10] [--vlm] [--ciz-hepsi]
    docker compose exec -w /root/.cache/weights worker python -m app.kesfet /data/odalar --oda [--limit 15] [--vlm] [--ciz-hepsi]

Çıktılar (taranan klasörün içine):
    kesif_ozet.json        özet + tüm fotoğraf kayıtları
    beklenen_taslak.json   yalnızca masa modunda TASLAK etiketler (gözden geçirilmeden beklenen.json yapılmaz)
    kesif_gorsel/<ad>_kesif.jpg  seçilen fotoğrafların çizimleri (--ciz-hepsi: hepsi)

Fotoğraflar çıkarımdan önce `max_image_side`'a küçültülür (resize_for_inference); kayıttaki "boyut" orijinal,
"islenen_boyut" küçültülmüş boyuttur, "kutu" orijinal fotoğraf koordinatındadır. Çizimler işlenen boyuttadır.

--oda tüm klasörü tarar. Limit, kitaplıklı ve çok çapalı oda listelerinin her birine ayrı uygulanır.

İçinde veya üst dizinlerinden birinde _DOKUNMA.txt bulunan dokunulmamış test setleri taranmaz.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from .textmatch import prompt_list

if TYPE_CHECKING:
    from .spatial import Box

log = logging.getLogger("visroom.kesfet")

HOLDOUT_MARKER = "_DOKUNMA.txt"
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
# Araçların kendi çıktıları (degerlendir *_sonuc.jpg, kesfet *_kesif.jpg) yeniden taranmasın.
OUTPUT_SUFFIXES = ("_sonuc", "_kesif")

ANCHOR_PROMPTS = ["desk", "table"]
OTHER_ANCHORS = ["chair", "bed", "shelf", "bookshelf"]  # tespit edilsin ama zincire girmesin

ROOM_ANCHOR_GROUPS: dict[str, list[str]] = {
    "desk": ["desk"],
    "table": ["table", "coffee table", "nightstand"],
    "bed": ["bed"],
    "chair": ["chair"],
    "bookshelf": ["bookshelf", "bookcase", "shelf", "shelving unit"],
}
ROOM_SHELF_GROUPS = frozenset({"bookshelf"})

# Eşya anahtarı (beklenen.json'daki gibi İngilizce) -> Türkçe ad.
DEFAULT_ITEMS: dict[str, str] = {
    "laptop": "bilgisayar",
    "headphones": "kulaklık",
    "microphone": "mikrofon",
    "computer mouse": "fare",
    "water bottle": "su şişesi",
    "cup": "kupa",
    "cell phone": "telefon",
    "tablet": "tablet",
    "notebook": "defter",
    "book": "kitap",
    "pen": "kalem",
    "pencil case": "kalemlik",
    "earbuds case": "kulaklık kutusu",
    "game controller": "oyun kumandası",
    "backpack": "sırt çantası",
    "shoe": "ayakkabı",
    "wallet": "cüzdan",
}

# Eşya -> virgülle eşanlamlı istemler (beklenen.json "_istemler" biçimi). Yoksa eşyanın adı.
DEFAULT_SYNONYMS: dict[str, str] = {
    "headphones": "headphones, headset",
    "microphone": "microphone, studio microphone, condenser microphone, desk microphone, boom mic",
    "computer mouse": "computer mouse, mouse",
    "water bottle": "bottle, plastic bottle, water bottle, thermos",
    "cup": "cup, mug, coffee cup",
    "cell phone": "cell phone, smartphone, mobile phone",
    "tablet": "tablet, ipad",
    "notebook": "open notebook, spiral notebook, notebook",
    "pen": "pen, pencil",
    "pencil case": "pencil case, pouch",
    "earbuds case": "earbuds case, earbud, earphone case",
    "game controller": "game controller, gamepad",
}

DRAFT_STATUS = "TASLAK - KULLANICI ONAYI GEREKIR (beklenen.json yapmadan önce gözden geçir)"

# pick_informative puanları: öncelik sırası masa yok > not_on > çoklu VLM adayı > mikrofon > nadir eşya.
SCORE_NO_ANCHOR = 100  # diğer tüm nedenlerin toplamından büyük: masa yoksa hep önde
SCORE_NOT_ON = 10
SCORE_NOT_ON_MAX = 30
SCORE_VLM = 5           # aday başına, yalnızca 2+ aday varsa
SCORE_VLM_MAX = 20
SCORE_MICROPHONE = 15
SCORE_RARE = 8          # nadir eşya başına
RARE_FRACTION = 0.1     # eşya fotoğrafların en çok bu kadarında görüldüyse "nadir"


# ----------------------------------------------------------------------------- saf yardımcılar

def synonyms_for(items: list[str] | dict, synonyms: dict[str, str]) -> dict[str, list[str]]:
    """Eşya -> istem listesi. Eşanlamlı tanımı olmayan eşya kendi adıyla aranır."""
    return {k: prompt_list(synonyms.get(k, k)) for k in items}


def prompt_to_item(syn: dict[str, list[str]]) -> dict[str, str]:
    """İstem -> eşya. Aynı istem iki eşyada geçerse ilk eşya (sıralı) kazanır."""
    out: dict[str, str] = {}
    for item in sorted(syn):
        for p in syn[item]:
            out.setdefault(p, item)
    return out


def guard_holdout_dir(path: str | Path) -> None:
    """Dokunulmamış test setini ayar ve keşif araçlarına kapat. İşaret dosyası klasörün kendisinde veya herhangi
    bir üst dizininde olabilir; göreli yol ve sembolik bağ denetimi atlatamaz."""
    folder = Path(path).resolve()
    for directory in (folder, *folder.parents):
        if (directory / HOLDOUT_MARKER).is_file():
            raise ValueError(
                f"{path} dokunulmamış test setine ait ({directory / HOLDOUT_MARKER}). "
                "Bu araç ayar ve keşif içindir; test seti yalnızca son ölçümde kullanılabilir."
            )


def list_photos(folder: Path) -> list[Path]:
    """Klasördeki fotoğraflar (alt klasörler ve araç çıktıları hariç), ada göre sıralı."""
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in PHOTO_EXTS and not p.stem.endswith(OUTPUT_SUFFIXES)
    )


def _item_dets(record: dict) -> dict[str, dict]:
    return record.get("esyalar") or {}


def summarize_scan(records: list[dict], items: list[str] | None = None) -> dict:
    """Tarama kayıtlarından özet. `items` verilirse hiç bulunamayan eşyalar da 0 ile listelenir.

    Kayıt biçimi (scan_folder üretir):
      {"foto": ad, "capa": {"istem", "guven", "parca"} | None,
       "esyalar": {eşya: {"istem", "guven", "iliski": "on"|"not_on"|None, "vlm_aday": bool,
                          "vlm": True|False|None, "istem_sayilari": {istem: kutu sayısı}}}}
    """
    n = len(records)
    with_anchor = [r for r in records if r.get("capa")]
    no_anchor = [r["foto"] for r in records if not r.get("capa")]

    stats: dict[str, dict] = {}
    names = list(items or [])
    for r in records:
        for item in _item_dets(r):
            if item not in names:
                names.append(item)
    geo = Counter({"on": 0, "not_on": 0, "masasiz": 0, "vlm_aday": 0})
    vlm = Counter()
    for item in names:
        confs, best_prompt, all_prompts, rel = [], Counter(), Counter(), Counter()
        for r in records:
            d = _item_dets(r).get(item)
            if not d:
                continue
            confs.append(float(d["guven"]))
            best_prompt[d["istem"]] += 1
            all_prompts.update(d.get("istem_sayilari") or {d["istem"]: 1})
            key = d.get("iliski") or "masasiz"
            rel[key] += 1
            geo[key] += 1
            if d.get("vlm_aday"):
                rel["vlm_aday"] += 1
                geo["vlm_aday"] += 1
                if "vlm" in d:
                    vlm[{True: "evet", False: "hayir", None: "belirsiz"}[d["vlm"]]] += 1
        stats[item] = {
            "foto": len(confs),
            "oran": round(len(confs) / n, 3) if n else 0.0,
            "ortalama_guven": round(sum(confs) / len(confs), 3) if confs else None,
            # Fotoğraf başına en güvenli tespiti hangi istem verdi:
            "en_iyi_istem": dict(best_prompt.most_common()),
            # Tüm kutular (aynı fotoğrafta birden çok olabilir) istem bazında:
            "tum_istem_kutulari": dict(all_prompts.most_common()),
            "on": rel["on"],
            "not_on": rel["not_on"],
            "masasiz": rel["masasiz"],
            "vlm_aday": rel["vlm_aday"],
        }
    order = sorted(stats, key=lambda k: (-stats[k]["foto"], k))
    out = {
        "toplam_foto": n,
        "masa_bulunan": len(with_anchor),
        "masa_orani": round(len(with_anchor) / n, 3) if n else 0.0,
        "masa_yok": no_anchor,
        "capa_istemi": dict(Counter(r["capa"]["istem"] for r in with_anchor).most_common()),
        "geometri": dict(geo),
        "esyalar": {k: stats[k] for k in order},
    }
    if vlm:
        out["vlm"] = {"soruldu": sum(vlm.values()), **dict(vlm)}
    return out


def verdict_kind(item_record: dict) -> str:
    """Çizim rengi için eşyanın son kararı: "on" | "not_on" | "vlm" | "masasiz".
    VLM adayıysa VLM cevabı geometriyi geçer (True -> on, False -> not_on); cevap yoksa (sorulmadı ya da
    belirsiz) "vlm" kalır. Aday değilse geometri ("iliski"), masa yoksa "masasiz"."""
    if item_record.get("vlm_aday"):
        ans = item_record.get("vlm")
        if ans is True:
            return "on"
        if ans is False:
            return "not_on"
        return "vlm"
    return item_record.get("iliski") or "masasiz"


def informative_score(record: dict, rare_items: set[str]) -> tuple[int, list[str]]:
    """Bir fotoğrafın ayar/etiketleme için ne kadar öğretici olduğu (yüksek = daha öğretici) ve nedenleri."""
    score, why = 0, []
    dets = _item_dets(record)
    if not record.get("capa"):
        score += SCORE_NO_ANCHOR
        why.append("masa bulunamadı")
    not_on = sorted(k for k, d in dets.items() if d.get("iliski") == "not_on")
    if not_on:
        score += min(SCORE_NOT_ON_MAX, SCORE_NOT_ON * len(not_on))
        why.append("not_on: " + ", ".join(not_on))
    vlm = sorted(k for k, d in dets.items() if d.get("vlm_aday"))
    if len(vlm) >= 2:
        score += min(SCORE_VLM_MAX, SCORE_VLM * len(vlm))
        why.append(f"{len(vlm)} VLM adayı")
    if "microphone" in dets:
        score += SCORE_MICROPHONE
        why.append("mikrofon yakalandı")
    rare = sorted(k for k in dets if k in rare_items and k != "microphone")
    if rare:
        score += SCORE_RARE * len(rare)
        why.append("nadir: " + ", ".join(rare))
    return score, why


def pick_informative(records: list[dict], limit: int = 10) -> list[dict]:
    """En öğretici/zor `limit` fotoğraf: [{"foto", "puan", "nedenler"}], puana göre azalan, eşitlikte ada göre.
    Deterministik: kayıtların sırası sonucu değiştirmez."""
    n = len(records)
    seen = Counter(item for r in records for item in _item_dets(r))
    rare_items = {k for k, c in seen.items() if c <= max(1, int(RARE_FRACTION * n))}
    scored = []
    for r in records:
        score, why = informative_score(r, rare_items)
        scored.append({"foto": r["foto"], "puan": score, "nedenler": why})
    scored.sort(key=lambda x: (-x["puan"], x["foto"]))
    return scored[: max(0, limit)]


def build_draft_labels(
    records: list[dict], selected_photos: list[str], items_tr: dict[str, str], synonyms: dict[str, str]
) -> dict:
    """Seçilen fotoğraflar için degerlendir.py'nin beklenen.json biçiminde TASLAK.
    Etiket = modelin bugünkü tahmini (geometri "on" ya da VLM evet -> "on", yoksa "not_on").
    Masa bulunamayan / VLM adayı olan fotoğraflara "_notlar" altında uyarı yazılır: bunlar elle düzeltilmeli."""
    by_photo = {r["foto"]: r for r in records}
    draft: dict = {"_durum": DRAFT_STATUS}
    used: set[str] = set()
    photos: dict[str, dict] = {}
    notes: dict[str, str] = {}
    for photo in selected_photos:
        r = by_photo.get(photo)
        if r is None:
            continue
        labels, unsure = {}, []
        for item, d in sorted(_item_dets(r).items()):
            on = d.get("iliski") == "on" or d.get("vlm") is True
            labels[item] = "on" if on else "not_on"
            used.add(item)
            if d.get("vlm_aday") and d.get("vlm") is None:
                unsure.append(item)
        photos[photo] = labels
        msg = []
        if not r.get("capa"):
            msg.append("masa bulunamadı: tüm etiketler varsayılan not_on, elle kontrol et")
        if unsure:
            msg.append("geometri belirsiz (VLM adayı): " + ", ".join(unsure))
        if not labels:
            msg.append("hiç eşya bulunamadı: görünen eşyaları elle ekle")
        if msg:
            notes[photo] = "; ".join(msg)
    draft["_esyalar"] = {k: items_tr.get(k, k) for k in sorted(used)}
    draft["_istemler"] = {k: synonyms[k] for k in sorted(used) if k in synonyms}
    if notes:
        draft["_notlar"] = notes
    draft.update(photos)
    return draft


# ----------------------------------------------------------------------------- oda keşfi

def dedupe_room_anchors(
    anchors: dict[str, Box], confidences: dict[str, float], iou_threshold: float = 0.5,
) -> dict[str, Box]:
    """Farklı adlarla tespit edilen aynı çapanın en güvenli kutusunu tut. Eşitlikte ad belirleyici."""
    from .spatial import x_overlap, y_overlap

    kept = {}
    for key in sorted(anchors, key=lambda k: (-confidences[k], k)):
        box = anchors[key]
        for other in kept.values():
            intersection = x_overlap(box, other) * y_overlap(box, other)
            union = box.w * box.h + other.w * other.h - intersection
            if union > 0 and intersection / union >= iou_threshold:
                break
        else:
            kept[key] = box
    return kept


def _room_links(record: dict) -> list[tuple[str, str]]:
    """Her eşyanın son kararı. VLM onayında ham geometri kayıtta ayrıca korunur."""
    links = []
    for det in _item_dets(record).values():
        anchor = det.get("capa")
        relation = "on" if det.get("vlm") is True else det.get("iliski_ham", det.get("iliski"))
        if anchor and relation:
            links.append((anchor, relation))
    return links


def summarize_room_scan(records: list[dict], items: list[str] | None = None) -> dict:
    """Çapaları fotoğraf başına, ilişkileri eşya başına bir kez say."""
    anchors = [r.get("capalar") or {} for r in records]
    counts = Counter(key for groups in anchors for key in groups)
    linked = Counter(f"{key}:{rel}" for r in records for key, rel in _room_links(r))
    by_item = {item: [] for item in items or []}
    for record in records:
        for item, det in _item_dets(record).items():
            by_item.setdefault(item, []).append(det)
    stats = {}
    for item in sorted(by_item, key=lambda k: (-len(by_item[k]), k)):
        dets = by_item[item]
        confs = [d["guven"] for d in dets if "guven" in d]
        stats[item] = {
            "foto": len(dets),
            "oran": round(len(dets) / len(records), 3) if records else 0.0,
            "ortalama_guven": round(sum(confs) / len(confs), 3) if confs else None,
            "en_iyi_istem": dict(Counter(d["istem"] for d in dets if "istem" in d).most_common()),
        }
    with_anchor = sum(bool(groups) for groups in anchors)
    return {
        "toplam_foto": len(records),
        "capali_foto": with_anchor,
        "capasiz_foto": len(records) - with_anchor,
        "capa_sayilari": dict(counts.most_common()),
        "coklu_capa_foto": sum(len(groups) >= 2 for groups in anchors),
        "kitaplikli_foto": counts["bookshelf"],
        "raf_ici_kitapli_foto": sum(r.get("kitap_istatistik", {}).get("raf_ici_kitap", 0) > 0 for r in records),
        "iliski_dagilimi": dict(linked.most_common()),
        "esyalar": stats,
    }


def pick_room_subsets(records: list[dict], limit: int = 15) -> dict[str, list[dict]]:
    """Kitaplık ve çok çapalı oda adaylarını bağımsız sırala. Aynı fotoğraf ikisine de girebilir."""
    shelves, rooms = [], []
    for record in records:
        anchors = record.get("capalar") or {}
        if "bookshelf" in anchors:
            books = record.get("kitap_istatistik", {})
            total = books.get("toplam_kitap", 0)
            inside = books.get("raf_ici_kitap", 0)
            stacks = books.get("yigin_sayisi", 0)
            confidence = anchors["bookshelf"].get("guven", 0)
            score = round(inside + total + stacks + confidence, 3)
            reasons = [f"rafta {inside} kitap", f"toplam {total} kitap", f"{stacks} yığın",
                       f"kitaplık güveni {confidence:.3f}"]
            shelves.append({"foto": record["foto"], "puan": score, "nedenler": reasons})

        if len(anchors) < 2 or len(_item_dets(record)) < 2:
            continue
        links = _room_links(record)
        # Farklı çapa/ilişki çiftleri çeşitlilik getirir. Masa dışındaki hedeflere ek ağırlık ver.
        bonus = sum(key in {"bed", "table", "bookshelf"} and rel in {"on", "inside"} for key, rel in links)
        variety = len(set(links))
        score = len(anchors) + len(links) + 2 * bonus + variety
        reasons = [f"{len(anchors)} çapa", f"{len(links)} konumlu eşya", f"{bonus} masa dışı eşya",
                   f"{variety} farklı çapa/ilişki çifti"]
        rooms.append({"foto": record["foto"], "puan": score, "nedenler": reasons})

    def top(candidates):
        return sorted(candidates, key=lambda p: (-p["puan"], p["foto"]))[:max(0, limit)]

    return {"kitapliklar": top(shelves), "coklu_capa_odalar": top(rooms)}


def _book_stats(books: list[Box], shelf: Box | None) -> dict[str, int]:
    from .spatial import group_stacks, inside_shelf

    sizes = [len(group) for group in group_stacks(books) if len(group) >= 2]
    return {
        "toplam_kitap": len(books),
        "raf_ici_kitap": sum(inside_shelf(book, shelf) for book in books) if shelf is not None else 0,
        "yigin_sayisi": len(sizes),
        "en_buyuk_yigin": max(sizes, default=0),
    }


def _room_location(box: Box, anchors: dict[str, Box], depth, use_vlm: bool):
    """Worker ile aynı öncelik: raf içi, sonra geometri. Raf kutusunun içindeki eşya düzlemle doğrulanmış bir masanın
    da üstündeyse karar belirsizdir. Gerekirse en çok örtüşen yüzeyi VLM'e sor."""
    from .spatial import (
        best_anchor, inside_shelf, on_verified_surface, surface_undecided, vlm_candidate, x_overlap, y_overlap,
    )

    shelves = ROOM_SHELF_GROUPS.intersection(anchors)
    shelf = next((key for key in shelves if inside_shelf(box, anchors[key])), None)
    if shelf is None:
        found = best_anchor(box, anchors, depth, shelves=shelves)
        key, raw = (found[0], found[1].value) if found else (None, None)
        if raw in ("under", "next_to") and surface_undecided(box, anchors[key], depth):
            key, raw = None, None
    elif on_verified_surface(box, [b for k, b in anchors.items() if k not in shelves], depth):
        key, raw = None, None
    else:
        return shelf, "inside", None
    candidate = None
    if use_vlm and raw != "on":
        eligible = (k for k, b in anchors.items() if k not in shelves and vlm_candidate(box, b))
        candidate = max(eligible, key=lambda k: x_overlap(box, anchors[k]) * y_overlap(box, anchors[k]), default=None)
    return key, raw, candidate


# ----------------------------------------------------------------------------- GPU kısmı (ince)

def _coordinates(box: Box, to_orig: float) -> list[int]:
    return [round(c * to_orig) for c in (box.x1, box.y1, box.x2, box.y2)]


def _select_anchors(dets, boxes, depth, no_chain, room_mode, to_orig):
    from .spatial import select_anchor_parts, support_chain
    from .worker.vision import with_depth

    groups = ROOM_ANCHOR_GROUPS if room_mode else {"desk": ANCHOR_PROMPTS}
    anchors, metadata, confidences = {}, {}, {}
    for key, prompts in groups.items():
        candidates = {i: d.conf for i, d in enumerate(dets) if d.prompt in prompts}
        if not candidates:
            continue
        main, merged, taken = select_anchor_parts(boxes, candidates, depth, shelf=key in ROOM_SHELF_GROUPS)
        anchors[key] = with_depth(merged, depth) if taken else merged
        confidences[key] = dets[main].conf
        metadata[key] = {"istem": dets[main].prompt, "guven": round(dets[main].conf, 3), "parca": 1 + len(taken)}
        if room_mode:
            metadata[key]["kutu"] = _coordinates(merged, to_orig)

    if room_mode:
        anchors = dedupe_room_anchors(anchors, confidences)
        metadata = {key: metadata[key] for key in anchors}
    others = [boxes[i] for i, d in enumerate(dets) if d.prompt not in no_chain]
    for key, box in anchors.items():
        if key not in ROOM_SHELF_GROUPS and box.mask is not None:
            anchors[key] = replace(box, support=support_chain(box, others, depth))
    return anchors, metadata


def _locate_items(dets, boxes, depth, anchors, owner, to_orig, room_mode, use_vlm):
    """Tüm istemleri say, eşya başına en güvenli kutuyu konumlandır. Dışarıya maske taşıma."""
    from .models import Relation
    from .spatial import best_anchor, vlm_candidate

    desk = anchors.get("desk")

    counts: dict[str, Counter] = defaultdict(Counter)
    best: dict[str, int] = {}
    for i, d in enumerate(dets):
        item = owner.get(d.prompt)
        if item is None:
            continue
        counts[item][d.prompt] += 1
        if item not in best or d.conf > dets[best[item]].conf:
            best[item] = i

    item_out, marks = {}, {}
    for item, i in best.items():
        b = boxes[i]
        if room_mode:
            key, raw, vlm_key = _room_location(b, anchors, depth, use_vlm)
            rel = raw
            cand = vlm_key is not None
        else:
            found = best_anchor(b, {0: desk}, depth) if desk is not None else None
            raw = found[1].value if found else None
            rel = None if desk is None else ("on" if raw == Relation.on.value else "not_on")
            cand = rel == "not_on" and vlm_candidate(b, desk)
        item_out[item] = {
            "istem": dets[i].prompt,
            "guven": round(dets[i].conf, 3),
            # orijinal fotoğraf koordinatı ("boyut" ile tutarlı)
            "kutu": _coordinates(b, to_orig),
            "iliski": rel,
            "iliski_ham": raw,
            "vlm_aday": bool(cand),
            "istem_sayilari": dict(counts[item]),
        }
        if room_mode:
            item_out[item]["capa"] = key
            if cand:
                item_out[item]["vlm_capa"] = vlm_key
        marks[item] = (dets[i].prompt, dets[i].conf, replace(b, mask=None, support=None))
    # Masa modundaki gibi kayıt ve VLM sırası ada göre, çizim sırası tespit sırasına göre.
    return dict(sorted(item_out.items())), marks


def scan_folder(
    folder: Path, limit: int | None = None, use_vlm: bool = False, draw_all: bool = False, room_mode: bool = False,
) -> dict:
    guard_holdout_dir(folder)
    from .config import get_settings
    from .gpulock import unload_ollama_if_loaded
    from .worker.vision import JobTimeoutException, Vision, open_image, resize_for_inference, second_look, with_depth

    s = get_settings()
    if limit is None:
        limit = 15 if room_mode else 10

    def load(path: Path):
        """(işlenen görüntü, orijinal boyut, ölçek). Aynı dosya için deterministik: VLM ve çizim de aynı
        küçültülmüş görüntüyü kullanır, kutular (işlenen koordinatta) ona uyar."""
        orig = open_image(path)
        work, scale = resize_for_inference(orig, s.max_image_side)
        return work, orig.size, scale

    items = list(DEFAULT_ITEMS)
    syn = synonyms_for(items, DEFAULT_SYNONYMS)
    owner = prompt_to_item(syn)
    groups = ROOM_ANCHOR_GROUPS if room_mode else {"desk": ANCHOR_PROMPTS}
    furniture_groups = [set(words) - owner.keys() for key, words in groups.items() if key not in ROOM_SHELF_GROUPS]
    if room_mode:
        anchor_prompts = {p for group in ROOM_ANCHOR_GROUPS.values() for p in group}
    else:
        anchor_prompts = set(ANCHOR_PROMPTS + OTHER_ANCHORS)
    prompts = sorted(anchor_prompts | set(owner))
    # Çeldiriciler (monitör, lamba) eşyalarla aynı geçişte; çapa/eşya istemiyle çakışan çeldirici sayılmaz.
    distractors = sorted(set(s.distractor_prompts) - set(prompts))
    support_only = sorted(set(s.support_prompts) - set(prompts) - set(distractors))  # ayrı geçiş: eşyaları çalmasın
    no_chain = anchor_prompts | set(distractors)

    photos = list_photos(folder)
    print(f"{folder}: {len(photos)} fotoğraf, {len(prompts)} istem + {len(distractors)} çeldirici "
          f"+ {len(support_only)} destek istemi")
    records: list[dict] = []
    # foto -> (maskesiz çapa kutuları, {eşya: (istem, güven, maskesiz kutu)})
    geometry: dict[str, tuple] = {}
    vlm_queue: list[tuple[str, str, Box]] = []  # (foto, eşya, kutu)

    skipped: list[str] = []

    def scan_photo(path: Path) -> None:
        t0 = time.perf_counter()
        img, orig_size, scale = load(path)
        to_orig = 1.0 / scale
        dets = v.detect(img, prompts + distractors) + v.detect(img, support_only)
        dets = second_look(v, img, dets, furniture_groups)
        depth = v.depth_map(img) if dets else None
        boxes = [with_depth(d.box, depth) for d in dets]
        anchors, metadata = _select_anchors(dets, boxes, depth, no_chain, room_mode, to_orig)
        item_out, marks = _locate_items(dets, boxes, depth, anchors, owner, to_orig, room_mode, use_vlm)
        if room_mode:
            books = [boxes[i] for i, d in enumerate(dets) if d.prompt == "book"]
            details = {"capalar": metadata, "kitap_istatistik": _book_stats(books, anchors.get("bookshelf"))}
        else:
            others_found = Counter(d.prompt for d in dets if d.prompt in OTHER_ANCHORS)
            details = {"capa": metadata.get("desk"), "diger_capalar": dict(others_found)}
        rec = {
            "foto": path.name,
            "boyut": list(orig_size),
            "islenen_boyut": list(img.size),
            **details,
            "celdiriciler": dict(Counter(d.prompt for d in dets if d.prompt in distractors)),
            "destek_kutulari": sum(1 for d in dets if d.prompt in support_only),
            "esyalar": item_out,
            "sure_sn": round(time.perf_counter() - t0, 2),
        }
        if room_mode:
            capa = ", ".join(anchors) or "YOK"
        else:
            capa = f"{rec['capa']['istem']} {rec['capa']['guven']:.2f}" if rec["capa"] else "YOK"
        summary = ", ".join(f"{k}:{d['iliski'] or '-'}{'?' if d['vlm_aday'] else ''}" for k, d in item_out.items())
        print(f"  {path.name:22} çapa {capa:12} {rec['sure_sn']:5.1f} sn  {summary}", flush=True)

        # Sonuçları en sonda ekle: yarıda kalan fotoğraf rapora veya VLM kuyruğuna eksik girmesin.
        records.append(rec)
        # Çizim ve VLM için yalnızca işlenen görüntünün maskesiz kutularını sakla.
        light = {key: replace(box, mask=None, support=None) for key, box in anchors.items()}
        geometry[path.name] = (light, marks)
        if use_vlm:
            vlm_queue.extend((path.name, item, marks[item][2]) for item, det in item_out.items() if det["vlm_aday"])

    unload_ollama_if_loaded(s.ollama_url)  # 8 GB: Ollama'da duran model YOLOE/Depth ile çakışmasın
    v = Vision()
    try:
        for path in photos:
            try:
                scan_photo(path)
            except JobTimeoutException:
                raise
            except Exception as exc:  # tek bozuk dosya saatler süren taramayı düşürmesin
                log.warning("%s taranamadı, atlandı (%s: %s)", path.name, type(exc).__name__, exc)
                skipped.append(path.name)
    finally:
        v.unload()

    if use_vlm and vlm_queue:
        from .worker.vlm import ask_on

        print(f"\n--- VLM ({len(vlm_queue)} aday) ---")
        by_photo = {r["foto"]: r for r in records}
        loaded: tuple[str, object] | None = None  # sıra fotoğraf sırasında: aynı fotoğrafı bir kez yükle
        for photo, item, box in vlm_queue:
            t0 = time.perf_counter()
            if loaded is None or loaded[0] != photo:
                loaded = (photo, load(folder / photo)[0])  # kutu işlenen görüntü koordinatında
            img = loaded[1]
            rec_item = by_photo[photo]["esyalar"][item]
            anchor = (by_photo[photo]["capalar"][rec_item["vlm_capa"]]["istem"] if room_mode
                      else by_photo[photo]["capa"]["istem"])
            # D5: ilk eşanlamlı değil, bu fotoğrafta gerçekten yakalayan istem ("desk microphone", "ipad").
            ans = ask_on(img, box, rec_item["istem"], anchor)
            rec_item["vlm"] = ans
            if room_mode and ans is True:
                rec_item.update(capa=rec_item["vlm_capa"], iliski="on")
            print(f"  {photo:22} {item:16} VLM {ans!s:5} {time.perf_counter() - t0:4.1f} sn")

    if room_mode:
        summary = summarize_room_scan(records, items)
        subsets = pick_room_subsets(records, limit)
        selected = sorted({p["foto"] for picks in subsets.values() for p in picks})
        selection = {"mod": "oda", **subsets}
    else:
        summary = summarize_scan(records, items)
        picks = pick_informative(records, limit)
        selected = [p["foto"] for p in picks]
        draft = build_draft_labels(records, selected, DEFAULT_ITEMS, DEFAULT_SYNONYMS)
        selection = {"secilenler": picks}

    out_dir = folder / "kesif_gorsel"
    out_dir.mkdir(exist_ok=True)
    by_photo = {r["foto"]: r for r in records}
    for name in (list(geometry) if draw_all else selected):
        anchors, found = geometry[name]
        # O10: renk VLM sonrası güncel kayıttan (verdict_kind), tarama anındaki geometriden değil.
        dets_rec = by_photo[name]["esyalar"]
        target = out_dir / f"{Path(name).stem}_kesif.jpg"
        img = load(folder / name)[0]
        if room_mode:
            _draw_room(target, img, anchors, found, dets_rec)
            continue
        marks = [(item, verdict_kind(dets_rec[item]), prompt, conf, b) for item, (prompt, conf, b) in found.items()]
        _draw(target, img, anchors.get("desk"), marks)

    report = {
        "klasor": str(folder),
        "tarih": time.strftime("%Y-%m-%d %H:%M"),
        "ayarlar": {"vlm": use_vlm, "limit": limit, "istemler": prompts, "celdiriciler": distractors,
                    "destek_istemleri": support_only,
                    "esanlamlilar": DEFAULT_SYNONYMS},
        "ozet": summary,
        **selection,
        "kayitlar": records,
    }
    if skipped:
        report["atlananlar"] = skipped
        print(f"UYARI: {len(skipped)} fotoğraf taranamadı: {', '.join(skipped)}")
    (folder / "kesif_ozet.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    if room_mode:
        print(f"Çapalı fotoğraf {summary['capali_foto']}/{len(records)}, çok çapalı {summary['coklu_capa_foto']}, "
              f"kitaplıklı {summary['kitaplikli_foto']}, rafta kitap bulunan {summary['raf_ici_kitapli_foto']}")
        for title, rows in subsets.items():
            print(f"### {title} ({len(rows)})")
            for row in rows:
                print(f"  {row['puan']:6.2f}  {row['foto']:22} {', '.join(row['nedenler'])}")
    else:
        (folder / "beklenen_taslak.json").write_text(json.dumps(draft, ensure_ascii=False, indent=1), encoding="utf-8")
        _print_summary(summary, picks)
    return report


COLORS = {"on": "lime", "not_on": "red", "vlm": "orange", "masasiz": "gray"}
ROOM_COLORS = {"desk": "deepskyblue", "table": "orange", "bed": "hotpink", "chair": "gold", "bookshelf": "cyan"}


def _draw_room(path, img, anchors, found, dets_rec) -> None:
    """Her çapa ve ona bağlanan eşyalar aynı renkte. Etiketleri mümkünse kutunun üstüne koy."""
    from PIL import ImageDraw

    from .degerlendir import _font

    draw = ImageDraw.Draw(img)
    font = _font(max(16, img.width // 70))
    width = max(2, img.width // 500)

    def mark(box, label, color, stroke):
        draw.rectangle([box.x1, box.y1, box.x2, box.y2], outline=color, width=stroke)
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        w, h = right - left + 8, bottom - top + 6
        x = max(0, min(box.x1, img.width - w))
        y = max(0, box.y1 - h)
        draw.rectangle([x, y, x + w, y + h], fill=color)
        draw.text((x + 4 - left, y + 3 - top), label, fill="black", font=font)

    for key, box in anchors.items():
        mark(box, key, ROOM_COLORS[key], width + 2)
    for item, (_, conf, box) in found.items():
        det = dets_rec[item]
        key = det["capa"]
        location = f"{key}:{det['iliski']}" if key else "belirsiz"
        mark(box, f"{DEFAULT_ITEMS[item]} [{location}] {conf:.2f}", ROOM_COLORS.get(key, "white"), width)
    img.save(path, quality=85)


def _draw(path, img, desk, marks) -> None:
    """Çapa mavi; eşyalar: yeşil üstünde, kırmızı değil, turuncu VLM adayı, gri masasız.
    `marks`: [(eşya, tür, istem, güven, kutu)]."""
    from PIL import ImageDraw

    from .degerlendir import _font

    d = ImageDraw.Draw(img)
    font = _font(max(16, img.size[0] // 70))
    width = max(3, img.size[0] // 400)
    if desk is not None:
        d.rectangle([desk.x1, desk.y1, desk.x2, desk.y2], outline="deepskyblue", width=width + 2)
    for item, kind, prompt, conf, b in marks:
        color = COLORS[kind]
        d.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color, width=width)
        label = f"{DEFAULT_ITEMS.get(item, item)} [{prompt}] {conf:.2f}"
        tw = d.textlength(label, font=font)
        d.rectangle([b.x1, b.y1, b.x1 + tw + 8, b.y1 + font.size + 6], fill=color)
        d.text((b.x1 + 4, b.y1 + 2), label, fill="black", font=font)
    img.save(path, quality=85)


def _print_summary(summary: dict, picks: list[dict]) -> None:
    print(f"\n### Masa bulunan: {summary['masa_bulunan']}/{summary['toplam_foto']} "
          f"({100 * summary['masa_orani']:.0f}%)  çapa istemi: {summary['capa_istemi']}")
    if summary["masa_yok"]:
        print("    masa yok: " + ", ".join(summary["masa_yok"]))
    g = summary["geometri"]
    print(f"### Geometri: on {g['on']}  not_on {g['not_on']}  masasız {g['masasiz']}  VLM adayı {g['vlm_aday']}")
    if "vlm" in summary:
        print(f"### VLM: {summary['vlm']}")
    print("### Eşyalar (foto sayısı, ort. güven, en iyi istem dağılımı):")
    for item, st in summary["esyalar"].items():
        conf = f"{st['ortalama_guven']:.2f}" if st["ortalama_guven"] is not None else "  - "
        print(f"  {item:16} {st['foto']:3}  {conf}  on {st['on']:2} not_on {st['not_on']:2} "
              f"vlm? {st['vlm_aday']:2}  {st['en_iyi_istem']}")
    print("### En öğretici fotoğraflar:")
    for p in picks:
        print(f"  {p['puan']:3}  {p['foto']:22} {'; '.join(p['nedenler'])}")


if __name__ == "__main__":
    args = sys.argv[1:]
    limit = None
    if "--limit" in args:
        k = args.index("--limit")
        limit = int(args[k + 1])
        del args[k : k + 2]
    pos = [a for a in args if not a.startswith("--")]
    if not pos:
        sys.exit("Kullanım: python -m app.kesfet <klasör> [--oda] [--limit 10] [--vlm] [--ciz-hepsi]")
    scan_folder(Path(pos[0]), limit=limit, use_vlm="--vlm" in args, draw_all="--ciz-hepsi" in args,
                room_mode="--oda" in args)
