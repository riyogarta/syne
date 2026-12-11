"""v1.24.11: writing follow-up (Riyo, 11 Dec 2026)."""
from syne.abilities import writing as W


def test_last_roundtrip_and_missing(tmp_path):
    assert W.load_last(None) is None
    assert W.load_last(str(tmp_path)) is None
    data = W.next_last(None, "news", "jadikan berita", "bahan mentah", "NASKAH")
    W.save_last(str(tmp_path), data)
    got = W.load_last(str(tmp_path))
    assert got["guide"] == "news" and got["material"] == "bahan mentah"
    assert got["turns"] == [{"request": "jadikan berita", "output": "NASKAH"}]


def test_next_last_keeps_material_and_caps_turns():
    last = W.next_last(None, "news", "t", "bahan", "out0")
    for i in range(1, 7):
        last = W.next_last(last, "other", "", f"req{i}", f"out{i}")
    assert last["guide"] == "news" and last["material"] == "bahan"
    assert len(last["turns"]) == W.MAX_TURNS
    assert last["turns"][-1] == {"request": "req6", "output": "out6"}


def test_followup_prompt_carries_material_results_and_reply():
    last = W.next_last(None, "news", "jadikan berita", "bahan mentah", "NASKAH FINAL")
    p = W.followup_prompt(last, "ya")
    assert "bahan mentah" in p and "NASKAH FINAL" in p
    assert p.rstrip().endswith("Answer that reply by the guide.")
    assert "The user's reply to your last result: ya" in p


def test_schema_has_followup():
    props = W.WritingAbility().get_schema()["function"]["parameters"]["properties"]
    assert props["followup"]["type"] == "boolean"
