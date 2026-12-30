"""v1.25.65: hour-and-minute times printed by a tool reach the rule checker (Riyo, 30 Dec 2026)."""

from syne import tool_trace as TT
from syne.rule_checker import TRACE_EVIDENCE_NOTE

SHOT = ("| 12 | Received | Tolol | 13:58 | - |\n"
        "| 13 | Sent | Tertawa aja | 13:58 | Single grey |\n"
        "**Status bar clock:** 14:02")


def test_screenshot_times_parsed():
    e = TT.entry("image_analysis_local", {}, SHOT)
    assert e["times"] == [f"13:58 {TT.HM_ONLY_LABEL}", f"14:02 {TT.HM_ONLY_LABEL}"]


def test_shown_when_draft_writes_it():
    text, _ = TT.render([TT.entry("image_analysis_local", {}, SHOT)],
                        draft="Pesan terakhir 2026-12-30 13.58 WIB.")
    assert f"times: 13:58 {TT.HM_ONLY_LABEL}" in text
    assert "14:02" not in text


def test_not_doubled_inside_full_timestamps():
    out = "stdout:\n2026-12-30 13:58:04 x\n13:59:10 y\nexit_code: 0"
    times = TT.entry("shell", {}, out)["times"]
    assert not any(TT.HM_ONLY_LABEL in t for t in times)


def test_not_matched_in_other_numbers():
    for txt in ("QS 2:255", "rasio 1:4", "skor 123:45", "v1.25:30"):
        assert TT.entry("web_search", {}, "1. **a**\n" + txt)["times"] == []


def test_note_explains_time_only():
    assert "time only, no date printed' verifies" in TRACE_EVIDENCE_NOTE


# Citation check: a digits-only mention that fails is only logged.
import syne.memory.kg_refs as R
from syne import citation_check as CC
from tests import quran_fixture as QF

IDX = R.target_index_from({2: "Al-Baqarah", 13: "Ar-Ra'd"}, {2: 286, 13: 43},
                          QF.quran_target())


async def _have(_t, names):
    return set(names)


async def test_bare_time_in_parens_not_failed():
    r = await CC.check_citations("Pesan terakhir (13:58) centang satu.", [IDX],
                                 {"ayah"}, _have)
    assert r.ok
    assert all(why == "item_out_of_range" for _raw, why in r.unknown)


async def test_qs_reference_still_fails():
    r = await CC.check_citations("Lihat QS 13:58.", [IDX], {"ayah"}, _have)
    assert r.failed == [("QS 13:58", "item_out_of_range")]
