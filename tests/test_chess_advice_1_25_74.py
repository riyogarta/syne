"""v1.25.74 (Riyo, 31 Dec 2026): advice (the user's next move, before they
move) is a /chess switch apart from analysis (judging moves already played)."""
import pytest

chess = pytest.importorskip("chess")
import syne.abilities.chess as C  # noqa: E402
from tests.test_chess_1_25_28 import db, run  # noqa: F401,E402


def test_advice_line_names_the_move_and_draws_a_blue_arrow():
    board = chess.Board()
    text, marks = C.advice_line(board, "e2e4", 30)
    assert "e2-e4" in text and "Advice" in text
    assert marks == {"hint": (chess.E2, chess.E4)}


def test_advice_line_ignores_an_illegal_or_missing_move():
    board = chess.Board()
    assert C.advice_line(board, "", 0) == ("", {})
    assert C.advice_line(board, "e2e5", 0) == ("", {})


def test_advice_off_forbids_next_move_hints(db):
    db.state["analysis"] = True
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "e2e4"})
    assert r["success"] and C.NO_ADVICE_NOTE in r["result"]
    assert "Advice (on in /chess)" not in r["result"]


def test_advice_on_drops_the_ban(db):
    db.state["analysis"] = True
    db.state["advice"] = True
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "e2e4"})
    assert r["success"] and C.NO_ADVICE_NOTE not in r["result"]


def test_analyse_of_the_running_position_is_advice(db):
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "analyse"})
    assert not r["success"] and "Advice is off" in r["error"]


def test_comment_note_has_no_threat_hint():
    assert "threat" not in C.COMMENT_NOTE
