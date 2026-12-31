"""v1.25.35 (Riyo, 28 Dec 2026): chess undo. Takes back the user's last move
and Syne's reply to it; the game counts the undos (result and PGN)."""

import asyncio
from types import SimpleNamespace

import pytest

chess = pytest.importorskip("chess")
import syne.abilities.chess as C


@pytest.fixture
def db(monkeypatch, tmp_path):
    games = {}
    state = {"opp": "stockfish", "level": 5, "next": 1}

    async def load_game(sid):
        g = games.get(int(sid))
        return dict(g) if g and g["status"] == "active" else None

    async def save_game(g):
        games[int(g["session_id"])] = dict(g)

    async def new_game(sid, color, opp, level):
        g = {"id": state["next"], "session_id": int(sid), "status": "active", "human_color": color,
             "opponent": opp, "level": level, "moves": "", "players": [], "result": None,
             "reason": None, "undos": 0}
        state["next"] += 1
        games[int(sid)] = g
        return dict(g)

    async def settings():
        return state["opp"], state["level"]

    async def analysis():
        return True

    async def undo():
        return state.get("undo", True)

    async def engine(board, level):
        return sorted(m.uci() for m in board.legal_moves)[0]

    monkeypatch.setattr(C, "load_game", load_game)
    monkeypatch.setattr(C, "save_game", save_game)
    monkeypatch.setattr(C, "new_game", new_game)
    monkeypatch.setattr(C, "get_settings", settings)
    monkeypatch.setattr(C, "get_analysis", analysis)
    async def advice():
        return state.get("advice", False)
    monkeypatch.setattr(C, "get_advice", advice)
    monkeypatch.setattr(C, "get_undo", undo)
    monkeypatch.setattr(C, "engine_move", engine)
    monkeypatch.setattr(C, "stockfish_path", lambda: "/usr/games/stockfish")
    monkeypatch.setattr(C, "open_engine", lambda: None)
    ab = C.ChessAbility()
    ab.node_dir = str(tmp_path)
    return SimpleNamespace(games=games, state=state, ab=ab)


def run(db, params, text=""):
    inb = SimpleNamespace(sender_name="Riyo")
    conv = SimpleNamespace(_turn_user_text=text or str(params.get("move", "")),
                           _inb=lambda: inb, user={"name": "Riyo"})
    return asyncio.run(db.ab.execute(params, {"session_id": 7, "conv": conv}))


def test_undo_words():
    for t in ("undo", "Undo dong", "batalkan langkah", "tarik langkah aku", "take back", "andu"):
        assert C._UNDO_RE.search(t), t
    assert not C._UNDO_RE.search("kuda ke f3")


def test_undo_takes_back_move_and_reply(db):
    run(db, {"action": "start", "color": "white"})
    run(db, {"action": "move", "move": "e2e4"})
    run(db, {"action": "move", "move": "d2d4"})
    g = db.games[7]
    assert len(g["moves"].split()) == 4 and len(g["players"]) == 2
    r = run(db, {"action": "undo"}, "undo langkah aku")
    assert r["success"] and "Undos in this game: 1" in r["result"] and r.get("media")
    g = db.games[7]
    assert g["moves"].split()[0] == "e2e4" and len(g["moves"].split()) == 2
    assert len(g["players"]) == 1 and g["undos"] == 1


def test_undo_model_mode(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    run(db, {"action": "move", "move": "e2e4"})
    r = run(db, {"action": "undo"}, "batalkan")
    assert r["success"] and "Syne's reply" not in r["result"]
    assert db.games[7]["moves"] == "" and db.games[7]["undos"] == 1
    run(db, {"action": "move", "move": "e2e4"})
    run(db, {"action": "reply", "move": "e7e5"})
    r = run(db, {"action": "undo"}, "undo")
    assert r["success"] and "Syne's reply e7e5" in r["result"]
    assert db.games[7]["moves"] == "" and db.games[7]["undos"] == 2


def test_undo_needs_the_users_word(db):
    run(db, {"action": "start", "color": "white"})
    run(db, {"action": "move", "move": "e2e4"})
    r = run(db, {"action": "undo"}, "kuda ke f3")
    assert not r["success"] and len(db.games[7]["moves"].split()) == 2


def test_undo_with_nothing_to_take_back(db):
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "undo"}, "undo")
    assert not r["success"]
    run(db, {"action": "restart", "color": "black"})
    assert len(db.games[7]["moves"].split()) == 1   # Syne opened
    r = run(db, {"action": "undo"}, "undo")
    assert not r["success"] and len(db.games[7]["moves"].split()) == 1


def test_undo_count_in_result_and_pgn(db):
    run(db, {"action": "start", "color": "white"})
    run(db, {"action": "move", "move": "e2e4"})
    run(db, {"action": "undo"}, "undo")
    run(db, {"action": "move", "move": "d2d4"})
    r = run(db, {"action": "resign"})
    assert "Undos in this game: 1" in r["result"] and '[Undos "1"]' in r["result"]


def test_guide_and_schema_offer_undo():
    ab = C.ChessAbility()
    assert "undo" in ab.get_schema()["function"]["parameters"]["properties"]["action"]["enum"]
    guide = ab.get_guide(True, {})
    assert "action='undo'" in guide and "Never undo" not in guide


# v1.25.36: undo on/off in /chess, default off
def test_undo_off_refused(db):
    db.state["undo"] = False
    run(db, {"action": "start", "color": "white"})
    run(db, {"action": "move", "move": "e2e4"})
    before = db.games[7]["moves"]
    r = run(db, {"action": "undo"}, "undo dong")
    assert not r["success"] and "Undo is off" in r["error"]
    assert db.games[7]["moves"] == before and int(db.games[7].get("undos") or 0) == 0


def test_get_undo_default_off(monkeypatch):
    import syne.db.models as M

    async def gc(key, default=None):
        return default
    monkeypatch.setattr(M, "get_config", gc)
    assert asyncio.run(C.get_undo()) is False


def test_undo_switch_wired():
    from pathlib import Path
    root = Path(C.__file__).resolve().parents[1]
    tg = (root / "communication/telegram.py").read_text()
    assert 'callback_data="chess:undo:on"' in tg and "UNDO_KEY" in tg
    assert "No undo." not in tg
    assert "_m87_chess_undo_toggle" in (root / "db/migrations.py").read_text()
    assert "'chess.undo', 'false'" in (root / "db/schema.sql").read_text()
