"""v1.24.84: history_search hit times reach the rule checker (Riyo 19 Dec 2026)."""

import json

from syne import tool_trace as TT
from syne.rule_checker import _build_prompt


def _hs(times):
    return json.dumps({"returned": len(times),
                       "hits": [{"anchor_id": i, "created_at": t} for i, t in enumerate(times)]})


def test_hit_times_in_sources():
    e = TT.entry("history_search", {"query": "q"},
                 _hs(["2026-11-25T03:12:09.123456+00:00", "2026-11-24T18:00:00+00:00"]))
    assert e["status"] == "ok" and e["count"] == 2
    assert e["sources"] == ["2026-11-25 03:12 UTC", "2026-11-24 18:00 UTC"]
    assert "2026-11-25 03:12 UTC" in TT.render([e])[0]


def test_offset_converted_dedup_and_capped():
    times = ["2026-11-25T10:12:00+07:00", "2026-11-25T03:12:00+00:00"]
    times += [f"2026-11-0{d}T00:00:00+00:00" for d in range(1, 9)]
    e = TT.entry("history_search", {}, _hs(times))
    assert e["sources"][0] == "2026-11-25 03:12 UTC"
    assert len(e["sources"]) == TT.MAX_HIT_TIMES
    assert len(set(e["sources"])) == len(e["sources"])


def test_bad_or_missing_times_skipped():
    text = json.dumps({"returned": 2, "hits": [{"created_at": None}, {"created_at": "x"}]})
    e = TT.entry("history_search", {}, text)
    assert e["count"] == 2 and e["sources"] == []


def test_empty_search():
    e = TT.entry("history_search", {}, json.dumps({"returned": 0, "hits": []}))
    assert e["status"] == "empty" and e["sources"] == []


def test_error_drops_times():
    e = TT.entry("history_search", {}, _hs(["2026-11-25T03:12:00+00:00"]), ok=False)
    assert e["status"] == "error" and e["sources"] == []


def test_prompt_mentions_hit_times():
    text, _ = TT.render([TT.entry("history_search", {"query": "q"},
                                  _hs(["2026-11-25T03:12:00+00:00"]))])
    p = _build_prompt("Pada 25 Nov kamu bilang...", "pesan",
                      [{"code": "DATE_VERIFY", "name": "n", "description": "d"}],
                      tools_ran=True,
                      time_context="SYNE (Asia/Jakarta, UTC+07:00): Sabtu, 19 Desember 2026",
                      tool_trace=text)
    assert "2026-11-25 03:12 UTC" in p
    assert "history_search hit times" in p
    assert "created_at times" in p
