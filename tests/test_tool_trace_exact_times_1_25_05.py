"""v1.25.05: times the draft quotes to the second always reach the checker
(Riyo 22 Dec 2026)."""

from syne import tool_trace as TT

# The real case: five same-minute times printed before the quoted ones.
LOG = "\n".join([
    "2026-12-22 14:36:01 a", "2026-12-22 14:36:02 b", "2026-12-22 14:36:03 c",
    "2026-12-22 14:36:04 d", "2026-12-22 14:36:06 e", "2026-12-22 14:36:07 f",
    "2026-12-22 14:36:05 restart", "2026-12-22 14:36:56 guard",
]) + "\nexit_code: 0"


def test_quoted_times_shown_even_after_cap():
    text, _ = TT.render([TT.entry("shell", {}, LOG)],
                        draft="Restart 2026-12-22 14:36:05 WIB, guard 14:36:56 WIB.")
    assert "2026-12-22 14:36:05" in text
    assert "2026-12-22 14:36:56" in text


def test_quoted_times_come_first_then_fill_to_cap():
    text, _ = TT.render([TT.entry("shell", {}, LOG)], draft="jam 14:36:05")
    times = text.split("times: ", 1)[1].split(" | ")
    assert times[0] == "2026-12-22 14:36:05"
    assert len(times) == TT.MAX_TOOL_TIMES


def test_exact_times_capped():
    out = "\n".join(f"2026-12-22 10:{m:02d}:{s:02d} x"
                    for m in range(2) for s in range(30))
    draft = " ".join(f"10:{m:02d}:{s:02d}" for m in range(2) for s in range(30))
    text, _ = TT.render([TT.entry("shell", {}, out)], draft=draft)
    assert text.count("2026-12-22 10:") == TT.MAX_EXACT_TIMES


def test_draft_hmss_parsing():
    assert TT._draft_hmss("pukul 9.05.07 dan 14:36:56") == {"09:05:07", "14:36:56"}
    assert TT._draft_hmss("jam 14:36 saja") == frozenset()
