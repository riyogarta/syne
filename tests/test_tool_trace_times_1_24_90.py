"""v1.24.90: timestamps printed by tools reach the rule checker (Riyo 21 Dec 2026)."""

import json

from syne import tool_trace as TT
from syne.rule_checker import _build_prompt

DATE_OUT = "stdout:\nMon Dec 21 00:55:33 WIB 2026\nexit_code: 0"
LOG_OUT = ("stdout:\n2026-12-21 00:56:24,496 [INFO] x\n"
           "2026-12-21 07:58:21,611 [INFO] y\nexit_code: 0")


def test_date_output_parsed():
    e = TT.entry("shell", {"command": "date"}, DATE_OUT)
    assert e["status"] == "ok"
    assert e["times"] == ["2026-12-21 00:55:33 WIB"]


def test_log_lines_parsed():
    e = TT.entry("shell", {}, LOG_OUT)
    assert e["times"] == ["2026-12-21 00:56:24", "2026-12-21 07:58:21"]


def test_only_times_in_draft_are_shown():
    text, _ = TT.render([TT.entry("shell", {}, LOG_OUT)],
                        draft="Selesai jam 00.56, lalu lanjut.")
    assert "times: 2026-12-21 00:56:24" in text
    assert "07:58" not in text


def test_no_draft_no_times():
    text, _ = TT.render([TT.entry("shell", {}, LOG_OUT)])
    assert "times:" not in text


def test_failed_or_held_call_drops_times():
    e = TT.entry("shell", {}, "stdout:\n2026-12-21 00:56:24\nexit_code: 1")
    assert e["status"] == "error" and e["times"] == []
    assert TT.entry("shell", {}, LOG_OUT, queued=True)["times"] == []


def test_history_search_keeps_hit_times_only():
    text = json.dumps({"returned": 1,
                       "hits": [{"created_at": "2026-11-25T03:12:00+00:00"}]})
    e = TT.entry("history_search", {}, text)
    assert e["times"] == [] and e["sources"] == ["2026-11-25 03:12 UTC"]


def test_shown_times_capped():
    out = "\n".join(f"2026-12-21 10:15:{s:02d} x" for s in range(20))
    text, _ = TT.render([TT.entry("shell", {}, out)], draft="pukul 10:15")
    assert text.count("2026-12-21 10:15:") == TT.MAX_TOOL_TIMES


def test_invalid_clock_ignored():
    assert TT.entry("shell", {}, "2026-12-21 25:61:00")["times"] == []


def test_prompt_explains_tool_times():
    p = _build_prompt("Jam 00:55", "pesan",
                      [{"code": "DATE_VERIFY", "name": "n", "description": "d"}],
                      tools_ran=True,
                      time_context="SYNE (Asia/Jakarta, UTC+07:00): Senin, 21 Desember 2026 00:54:14",
                      tool_trace="1. shell [ok] times: 2026-12-21 00:55:33 WIB")
    assert "times: field" in p
    assert "not a contradiction" in p
    assert "history_search hit times" in p
