from syne.conversation import held_turn_transcript_text, HELD_TURN_NOTE


def test_no_pending_keeps_draft():
    assert held_turn_transcript_text("hasil", "") == "hasil"


def test_pending_replaces_unsent_draft():
    draft = "Proyeksi masih ambang 0 kWh, menunggu persetujuanmu."
    assert held_turn_transcript_text(draft, "6ca4c58d3332") == HELD_TURN_NOTE


def test_pending_keeps_draft_that_carries_marker():
    sent = "Setuju? [[CONSENT_BUTTONS:hash=abc]]"
    assert held_turn_transcript_text(sent, "abc") == sent


def test_pending_empty_draft():
    assert held_turn_transcript_text("", "abc") == HELD_TURN_NOTE
