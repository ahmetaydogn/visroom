import pytest

from app.textmatch import find_items, parse_relation, parse_shelf_level

ITEMS = [(1, ["termos"]), (2, ["Karamazov Kardeşler", "karamazov"]), (3, ["Devlet"]), (4, ["İnce Memed"])]


def test_suffix_matching():
    assert find_items("Termosum nerede?", ITEMS) == [1]
    assert find_items("karamazov kardeşleri gördün mü", ITEMS) == [2]
    assert find_items("İNCE MEMED'i bulamıyorum", ITEMS) == [4]


def test_softening():
    assert find_items("kitaplığın en alt rafında", [(9, ["kitaplık"]), (8, ["masa"])]) == [9]


def test_no_match():
    assert find_items("bugün hava nasıl", ITEMS) == []


def test_relation_and_shelf():
    assert parse_relation("çalışma masamın üstünde") == "on"
    assert parse_relation("sandalyenin yanında") == "next_to"
    assert parse_relation("kitaplığın en alt rafında") == "inside"
    assert parse_shelf_level("kitaplığın en alt rafında", 5) == 1
    assert parse_shelf_level("en üst rafta", 5) == 5
    assert parse_shelf_level("üstten 2. rafta", 5) == 4
    assert parse_shelf_level("masanın üstünde", 5) is None


@pytest.mark.parametrize("text,levels,expected", [
    ("kitaplığın alttan ikinci rafına koydum", 5, 2),
    ("üstten üçüncü rafta", 5, 3),
    ("birinci rafta", None, 1),
    ("ilk rafta", 5, 1),
    ("dördüncü rafta", 5, 4),
    ("BEŞİNCİ RAFTA", 5, 5),
    ("üstten altıncı raf", 8, 3),
    ("yedinci rafta", 10, 7),
    ("rafların sekizincisinde", 10, 8),
    ("dokuzuncu raf", 10, 9),
    ("üstten onuncu raf", 10, 1),
    ("üstten onuncu raf", 5, None),
    ("ikinci kitabı alttan 3. rafa koydum", 5, 3),
    ("ikinci kitabı aldım", 5, None),
    ("kitaplığın rafında", 5, None),
])
def test_shelf_ordinal_words(text, levels, expected):
    assert parse_shelf_level(text, levels) == expected


def test_possessive_compound_names():
    anchors = [(1, ["çalışma masası"]), (2, ["sandalye"])]
    # Eşit puanda cümlede önce geçen önce gelir.
    assert find_items("çalışma masamın üstünde, sandalyenin yanında", anchors) == [1, 2]
    assert find_items("oyun kumandam nerede", [(5, ["oyun kumandası"])]) == [5]
    assert find_items("Devlet kitabım nerede", [(3, ["Devlet kitabı"])]) == [3]


def test_prompt_list_synonyms():
    from app.textmatch import prompt_list

    assert prompt_list("bottle, plastic bottle") == ["bottle", "plastic bottle"]
    assert prompt_list("  Desk ,table,  desk ") == ["desk", "table"]
    assert prompt_list("thermos") == ["thermos"]
