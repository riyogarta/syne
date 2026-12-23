"""v1.25.10: tool calls of earlier turns (within security.source_reuse_minutes)
reach the rule checker; a value still needs a call this turn (Riyo 23 Dec 2026)."""
from datetime import datetime, timezone

from syne import tool_trace as TT
from syne.rule_checker import EARLIER_TRACE_NOTE, TRACE_EVIDENCE_NOTE, _build_prompt

PAGE = "3 Kanda dalam Ramayana, Sampai Penculikan Sita\n04 Dec 2026, 12:40 WIB"
AT = datetime(2026, 12, 22, 13, 8, 9, tzinfo=timezone.utc)
RULES = [{"code": "X", "name": "n", "description": "d"}]


def _rows():
    return [
        {"name": "fetch_url", "content": PAGE, "created_at": AT, "call_id": "c1"},
        {"name": "web_search", "content": "Error: down", "created_at": AT, "call_id": "c2"},
    ]


def test_earlier_entry_keeps_host_and_time_drops_errors():
    es = TT.earlier_entries(_rows(), {"c1": {"url": "https://bali.idntimes.com/x"}})
    assert len(es) == 1
    text, _ = TT.render(es, draft="Sita")
    assert "fetch_url [ok]" in text
    assert "host=bali.idntimes.com" in text
    assert "at: 2026-12-22" in text


def test_args_as_json_string():
    es = TT.earlier_entries(_rows()[:1], {"c1": '{"url": "https://bali.idntimes.com/x"}'})
    assert es[0]["args"] == "host=bali.idntimes.com"


def test_result_text_never_rendered():
    text, _ = TT.render(TT.earlier_entries(_rows()[:1], {}), draft="x")
    assert "Kanda" not in text and "Sita" not in text


def test_nothing_read_from_result_goes_along():
    rows = _rows()[:1] + [{"name": "web_search", "created_at": AT, "call_id": "c3",
                           "content": "1. **A**\n   https://a.com/x\n04 Dec 2026, 12:40"}]
    text, _ = TT.render(TT.earlier_entries(rows, {"c3": {"query": "sita"}}),
                        draft="4 Desember 2026 12:40")
    assert "dates:" not in text and "times:" not in text
    assert "sources:" not in text.split("web_search")[1]
    assert 'query="sita"' in text


def test_reuse_minutes_clamp():
    assert TT.reuse_minutes("720") == 720
    assert TT.reuse_minutes('"720"') == 720
    assert TT.reuse_minutes(None) == TT.REUSE_MINUTES_DEFAULT
    assert TT.reuse_minutes(-5) == 0
    assert TT.reuse_minutes(10 ** 9) == TT.REUSE_MINUTES_MAX


def test_prompt_block_only_when_given():
    p = _build_prompt("draft", "q", RULES, earlier_trace="1. fetch_url [ok]")
    assert "EARLIER TURNS OF THIS CHAT" in p and EARLIER_TRACE_NOTE in p
    assert "EARLIER TURNS" not in _build_prompt("draft", "q", RULES)


def test_value_exception_and_date_rule():
    assert "value of any kind" in EARLIER_TRACE_NOTE
    assert "only by a call THIS turn" in EARLIER_TRACE_NOTE
    assert "A date is not a value" in EARLIER_TRACE_NOTE


def test_this_turn_wording_removed():
    assert "came from a search this turn" not in TRACE_EVIDENCE_NOTE
