"""app.kesfet saf yardımcıları: GPU'suz."""

import json

from app.kesfet import (
    DEFAULT_ITEMS,
    DEFAULT_SYNONYMS,
    DRAFT_STATUS,
    SCORE_NO_ANCHOR,
    build_draft_labels,
    list_photos,
    pick_informative,
    prompt_to_item,
    summarize_scan,
    synonyms_for,
    verdict_kind,
)


def det(prompt, conf=0.5, rel="on", vlm_aday=False, counts=None, **extra):
    d = {"istem": prompt, "guven": conf, "iliski": rel, "vlm_aday": vlm_aday,
         "istem_sayilari": counts or {prompt: 1}}
    d.update(extra)
    return d


def rec(photo, anchor=True, **items):
    return {
        "foto": photo,
        "capa": {"istem": "desk", "guven": 0.8, "parca": 1} if anchor else None,
        "esyalar": items,
    }


def sample_records():
    return [
        rec("a.jpg", laptop=det("laptop", 0.9), cup=det("mug", 0.6)),
        rec("b.jpg", anchor=False, laptop=det("laptop", 0.7, rel=None)),
        rec("c.jpg", microphone=det("boom mic", 0.3, rel="not_on", vlm_aday=True,
                                    counts={"boom mic": 1, "microphone": 2}),
            cup=det("cup", 0.4, rel="not_on", vlm_aday=True)),
        rec("d.jpg", cup=det("mug", 0.8)),
    ]


# --- varsayılanlar ---

def test_default_synonyms_have_unique_prompts():
    syn = synonyms_for(DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    allp = [p for ps in syn.values() for p in ps]
    assert len(allp) == len(set(allp)), "bir istem iki eşyaya ait olmamalı"
    assert set(DEFAULT_SYNONYMS) <= set(DEFAULT_ITEMS)
    owner = prompt_to_item(syn)
    assert owner["boom mic"] == "microphone"
    assert owner["bottle"] == "water bottle"
    assert owner["wallet"] == "wallet"  # eşanlamlısı olmayan kendi adıyla


def test_prompt_to_item_first_sorted_item_wins():
    assert prompt_to_item({"b": ["bottle"], "a": ["bottle", "x"]}) == {"bottle": "a", "x": "a"}


def test_list_photos_skips_outputs_and_non_images(tmp_path):
    for name in ["b.jpg", "a.PNG", "c.webp", "d.jpeg", "kaynak.json", "a_sonuc.jpg", "b_kesif.jpg", "not.txt"]:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "kesif_gorsel").mkdir()
    (tmp_path / "kesif_gorsel" / "e.jpg").write_bytes(b"x")
    assert [p.name for p in list_photos(tmp_path)] == ["a.PNG", "b.jpg", "c.webp", "d.jpeg"]


# --- summarize_scan ---

def test_summarize_anchor_rate_and_missing_list():
    s = summarize_scan(sample_records())
    assert s["toplam_foto"] == 4
    assert s["masa_bulunan"] == 3
    assert s["masa_orani"] == 0.75
    assert s["masa_yok"] == ["b.jpg"]
    assert s["capa_istemi"] == {"desk": 3}


def test_summarize_synonym_breakdown():
    s = summarize_scan(sample_records())
    cup = s["esyalar"]["cup"]
    assert cup["foto"] == 3
    assert cup["en_iyi_istem"] == {"mug": 2, "cup": 1}
    assert cup["ortalama_guven"] == round((0.6 + 0.4 + 0.8) / 3, 3)
    mic = s["esyalar"]["microphone"]
    assert mic["en_iyi_istem"] == {"boom mic": 1}
    # Tüm kutular: hangi kelimenin kaç kez tuttuğu (en iyi olmasa da).
    assert mic["tum_istem_kutulari"] == {"microphone": 2, "boom mic": 1}


def test_summarize_geometry_counts():
    s = summarize_scan(sample_records())
    assert s["geometri"] == {"on": 3, "not_on": 2, "masasiz": 1, "vlm_aday": 2}
    lap = s["esyalar"]["laptop"]
    assert (lap["on"], lap["not_on"], lap["masasiz"], lap["vlm_aday"]) == (1, 0, 1, 0)
    assert "vlm" not in s  # VLM çalışmadıysa bölüm yok


def test_summarize_lists_undetected_items_with_zero():
    s = summarize_scan(sample_records(), items=["wallet", "laptop"])
    assert s["esyalar"]["wallet"]["foto"] == 0
    assert s["esyalar"]["wallet"]["ortalama_guven"] is None
    assert s["esyalar"]["wallet"]["en_iyi_istem"] == {}
    # foto sayısına göre azalan sıra: sıfırlar sonda
    assert list(s["esyalar"])[-1] == "wallet"
    assert list(s["esyalar"])[0] == "cup"


def test_summarize_vlm_answers_counted():
    records = [rec("x.jpg", cup=det("cup", rel="not_on", vlm_aday=True, vlm=True),
                   pen=det("pen", rel="not_on", vlm_aday=True, vlm=None))]
    s = summarize_scan(records)
    assert s["vlm"] == {"soruldu": 2, "evet": 1, "belirsiz": 1}


def test_summarize_empty():
    s = summarize_scan([])
    assert s["toplam_foto"] == 0 and s["masa_orani"] == 0.0 and s["esyalar"] == {}


def test_summary_is_json_serializable():
    json.dumps(summarize_scan(sample_records(), items=list(DEFAULT_ITEMS)), ensure_ascii=False)


# --- pick_informative ---

def test_pick_informative_priority_order():
    picks = pick_informative(sample_records(), limit=10)
    names = [p["foto"] for p in picks]
    assert names[0] == "b.jpg"  # masa yok en üstte
    assert picks[0]["puan"] >= SCORE_NO_ANCHOR
    assert "masa bulunamadı" in picks[0]["nedenler"]
    assert names[1] == "c.jpg"  # not_on + çoklu VLM + mikrofon
    reasons = " ".join(picks[1]["nedenler"])
    assert "not_on" in reasons and "VLM" in reasons and "mikrofon" in reasons
    assert set(names) == {"a.jpg", "b.jpg", "c.jpg", "d.jpg"}


def test_pick_informative_limit_and_determinism():
    records = sample_records()
    a = pick_informative(records, limit=2)
    b = pick_informative(list(reversed(records)), limit=2)
    assert a == b
    assert len(a) == 2
    assert pick_informative(records, limit=0) == []


def test_pick_informative_ties_broken_by_name():
    records = [rec(n, cup=det("cup")) for n in ["z.jpg", "m.jpg", "a.jpg"]]
    assert [p["foto"] for p in pick_informative(records, limit=3)] == ["a.jpg", "m.jpg", "z.jpg"]


def test_pick_informative_rare_item_bonus():
    records = [rec(f"{i:02}.jpg", cup=det("cup")) for i in range(20)]
    records.append(rec("99.jpg", cup=det("cup"), wallet=det("wallet")))
    top = pick_informative(records, limit=1)[0]
    assert top["foto"] == "99.jpg"
    assert any("nadir" in r and "wallet" in r for r in top["nedenler"])


def test_pick_informative_single_vlm_candidate_not_bonus():
    one = rec("one.jpg", cup=det("cup", rel="on", vlm_aday=True))
    two = rec("two.jpg", cup=det("cup", rel="on", vlm_aday=True), pen=det("pen", rel="on", vlm_aday=True))
    filler = [rec(f"f{i}.jpg", cup=det("cup"), pen=det("pen")) for i in range(10)]
    picks = {p["foto"]: p for p in pick_informative([one, two] + filler, limit=20)}
    assert picks["two.jpg"]["puan"] > picks["one.jpg"]["puan"] == 0


# --- build_draft_labels ---

def test_draft_format_and_status():
    records = sample_records()
    draft = build_draft_labels(records, ["c.jpg", "a.jpg"], DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    assert list(draft)[0] == "_durum"
    assert draft["_durum"] == DRAFT_STATUS
    assert "TASLAK" in draft["_durum"] and "ONAY" in draft["_durum"]
    assert draft["a.jpg"] == {"cup": "on", "laptop": "on"}
    assert draft["c.jpg"] == {"cup": "not_on", "microphone": "not_on"}
    assert draft["_esyalar"] == {"cup": "kupa", "laptop": "bilgisayar", "microphone": "mikrofon"}
    assert draft["_istemler"]["microphone"] == DEFAULT_SYNONYMS["microphone"]
    assert "laptop" not in draft["_istemler"]  # eşanlamlısı yok: degerlendir eşya adını kullanır
    assert "b.jpg" not in draft and "d.jpg" not in draft  # yalnızca seçilenler
    json.dumps(draft, ensure_ascii=False)


def test_draft_is_readable_by_degerlendir_conventions():
    """degerlendir.py: "_" ile başlayan anahtarları atlar, fotoğraf değerleri eşya -> on/not_on sözlüğüdür."""
    draft = build_draft_labels(sample_records(), ["a.jpg", "b.jpg", "c.jpg"], DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    for key, value in draft.items():
        if key.startswith("_"):
            continue
        assert isinstance(value, dict)
        assert set(value.values()) <= {"on", "not_on"}
        assert set(value) <= set(draft["_esyalar"])


def test_draft_notes_for_missing_anchor_and_vlm():
    draft = build_draft_labels(sample_records(), ["b.jpg", "c.jpg", "a.jpg"], DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    assert draft["b.jpg"] == {"laptop": "not_on"}
    assert "masa bulunamadı" in draft["_notlar"]["b.jpg"]
    assert "cup" in draft["_notlar"]["c.jpg"] and "microphone" in draft["_notlar"]["c.jpg"]
    assert "a.jpg" not in draft["_notlar"]


def test_draft_uses_vlm_yes_as_on():
    records = [rec("x.jpg", cup=det("cup", rel="not_on", vlm_aday=True, vlm=True),
                   pen=det("pen", rel="not_on", vlm_aday=True, vlm=False))]
    draft = build_draft_labels(records, ["x.jpg"], DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    assert draft["x.jpg"] == {"cup": "on", "pen": "not_on"}
    assert "_notlar" not in draft  # VLM cevap verdi: belirsiz değil


def test_draft_empty_photo_and_unknown_selection():
    records = [rec("bos.jpg")]
    draft = build_draft_labels(records, ["bos.jpg", "yok.jpg"], DEFAULT_ITEMS, DEFAULT_SYNONYMS)
    assert draft["bos.jpg"] == {}
    assert "hiç eşya" in draft["_notlar"]["bos.jpg"]
    assert "yok.jpg" not in draft


# --- O10: --vlm sonrası çizim rengi güncel karardan gelir ---

def test_verdict_kind_geometry_only():
    assert verdict_kind(det("cup", rel="on")) == "on"
    assert verdict_kind(det("cup", rel="not_on")) == "not_on"
    assert verdict_kind(det("cup", rel=None)) == "masasiz"


def test_verdict_kind_vlm_candidate_without_answer_stays_orange():
    assert verdict_kind(det("cup", rel="not_on", vlm_aday=True)) == "vlm"  # --vlm verilmedi: "vlm" anahtarı yok
    assert verdict_kind(det("cup", rel="not_on", vlm_aday=True, vlm=None)) == "vlm"  # VLM belirsiz


def test_verdict_kind_vlm_answer_overrides_geometry():
    assert verdict_kind(det("cup", rel="not_on", vlm_aday=True, vlm=True)) == "on"
    assert verdict_kind(det("cup", rel="not_on", vlm_aday=True, vlm=False)) == "not_on"


def test_verdict_kind_ignores_vlm_field_when_not_candidate():
    """Aday olmayan eşyada geometri geçerli (VLM'e hiç sorulmadı)."""
    assert verdict_kind(det("cup", rel="not_on", vlm_aday=False, vlm=True)) == "not_on"
