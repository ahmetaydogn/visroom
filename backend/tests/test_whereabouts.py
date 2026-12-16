from datetime import datetime, timezone

from app.whereabouts import local_time


NOW = datetime(2026, 12, 16, 17, 0, tzinfo=timezone.utc)  # İstanbul 20:00


def test_utc_shown_in_istanbul_time():
    seen = datetime(2026, 12, 16, 11, 0, tzinfo=timezone.utc)
    assert local_time(seen, "Europe/Istanbul", now=NOW) == "bugün 14:00"


def test_naive_datetime_treated_as_utc():
    assert local_time(datetime(2026, 12, 16, 11, 0), "Europe/Istanbul", now=NOW) == "bugün 14:00"


def test_yesterday_and_older():
    # 15 Aralık 22:30 UTC = 16 Aralık 01:30 İstanbul: UTC'de dün, yerelde bugün.
    assert local_time(datetime(2026, 12, 15, 22, 30, tzinfo=timezone.utc), "Europe/Istanbul", now=NOW) == "bugün 01:30"
    assert local_time(datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc), "Europe/Istanbul", now=NOW) == "dün 13:00"
    assert local_time(datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc), "Europe/Istanbul", now=NOW) == "01.12.2026 13:00"


def test_strip_thinking():
    from app.llm import strip_thinking

    assert strip_thinking("hmm, düşünelim...\n</think>\n\nTermosun masanın üstünde.") == "Termosun masanın üstünde."
    assert strip_thinking("Termosun masanın üstünde.") == "Termosun masanın üstünde."
