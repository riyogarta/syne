"""v1.25.75 (Riyo, 31 Dec 2026): /chess advice is the default; a user may
ask for advice (or none) in one game."""
import pytest

chess = pytest.importorskip("chess")
import syne.abilities.chess as C  # noqa: E402
from tests.test_chess_1_25_28 import db, run  # noqa: F401,E402


def test_game_asks_for_advice_when_default_is_off(db):
    db.state["advice"] = False
    r = run(db, {"action": "start", "color": "white", "advice": True})
    assert r["success"] and "Advice in this game: on" in r["result"]
    assert db.games[7]["advice"] is True
    r = run(db, {"action": "move", "move": "e2e4"})
    assert r["success"] and C.NO_ADVICE_NOTE not in r["result"]


def test_game_refuses_advice_when_default_is_on(db):
    db.state["advice"] = True
    run(db, {"action": "start", "color": "white", "advice": False})
    r = run(db, {"action": "move", "move": "e2e4"})
    assert r["success"] and C.NO_ADVICE_NOTE in r["result"]


def test_no_choice_follows_the_default(db):
    db.state["advice"] = False
    run(db, {"action": "start", "color": "white"})
    assert db.games[7].get("advice") is None
    r = run(db, {"action": "move", "move": "e2e4"})
    assert C.NO_ADVICE_NOTE in r["result"]


def test_advice_switched_during_the_game(db):
    db.state["advice"] = False
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "advice", "advice": True})
    assert r["success"] and "now on" in r["result"]
    r = run(db, {"action": "move", "move": "e2e4"})
    assert C.NO_ADVICE_NOTE not in r["result"]
    r = run(db, {"action": "advice", "advice": False})
    assert "now off" in r["result"]
    assert db.games[7]["advice"] is False


def test_restart_keeps_the_games_choice(db):
    db.state["advice"] = False
    run(db, {"action": "start", "color": "white", "advice": True})
    r = run(db, {"action": "restart", "color": "white"})
    assert r["success"] and db.games[7]["advice"] is True


def test_analyse_allowed_when_the_game_has_advice(db):
    db.state["advice"] = False
    run(db, {"action": "start", "color": "white", "advice": True})
    r = run(db, {"action": "analyse"})
    assert "Advice is off" not in (r.get("error") or "")
