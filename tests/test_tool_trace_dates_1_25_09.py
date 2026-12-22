"""v1.25.09: a date the draft read from a tool reaches the rule checker
without a time and in any common format (Riyo 22 Dec 2026)."""

from syne import tool_trace as TT
from syne.rule_checker import TIME_EVIDENCE_NOTE, TRACE_EVIDENCE_NOTE

# The real case: IDN Times prints "04 Dec 2026, 12:40 WIB".
PAGE = "3 Kanda dalam Ramayana\n04 Dec 2026, 12:40 WIB\nKota Denpasar"


def _fetch(text=PAGE):
    return TT.entry("fetch_url", {"url": "https://bali.idntimes.com/x"}, text)


def test_page_date_reaches_checker_without_time():
    text, _ = TT.render([_fetch()], draft="Artikel itu terbit 2026-12-04.")
    assert "dates: 2026-12-04" in text


def test_indonesian_draft_matches_english_page():
    text, _ = TT.render([_fetch()], draft="terbit 4 Desember 2026")
    assert "dates: 2026-12-04" in text


def test_date_not_in_draft_not_shown():
    text, _ = TT.render([_fetch()], draft="tanpa tanggal")
    assert "dates:" not in text


def test_formats():
    assert TT._dates("Dec 4, 2026 dan 2026-11-21") == ["2026-11-21", "2026-12-04"]
    assert TT._dates("21 Nopember 2026, 1 Mei 2026") == ["2026-11-21", "2026-05-01"]


def test_invalid_date_skipped():
    assert TT._dates("31 Feb 2026") == []


def test_error_call_carries_no_dates():
    e = TT.entry("fetch_url", {"url": "https://a.b/x"}, "Error: 04 Dec 2026")
    assert e["dates"] == []


def test_history_search_keeps_hit_times_only():
    e = TT.entry("history_search", {},
                 '{"returned": 1, "hits": [{"created_at": "2026-12-04T05:40:00+00:00"}]}')
    assert e["dates"] == []


def test_old_entry_without_dates_still_renders():
    e = _fetch()
    e.pop("dates")
    text, _ = TT.render([e], draft="2026-12-04")
    assert "fetch_url [ok]" in text


def test_notes_name_dates_field():
    assert "dates:" in TIME_EVIDENCE_NOTE
    assert "dates:" in TRACE_EVIDENCE_NOTE
