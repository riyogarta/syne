"""v1.25.71 (Riyo, 31 Dec 2026): Syne resigns a lost game, offers a draw in a
level or drawn ending and answers the user's draw offer, against every
opponent, as part of the analysis: analysis on, Stockfish judges with the
material left; analysis off (or no Stockfish), only the material left of an
ending decides. A mate counts only in one move. The results name the bot by
its name, the chat model by its /models label."""

import pytest

chess = pytest.importorskip("chess")
import syne.abilities.chess as C  # noqa: E402
from tests.test_chess_1_25_28 import db, run  # noqa: F401,E402


class _Eng:
    """Every evaluation gives cp for the side to move."""
    def __init__(self, cp):
        self.cp, self.calls = cp, 0
    async def __aenter__(self):
        return self
    async def __aexit__(self, *a):
        pass
    async def evaluate(self, board):
        self.calls += 1
        return self.cp, ""
    async def play(self, board, level):
        return sorted(m.uci() for m in board.legal_moves)[0]


RvB = "8/8/2b1k3/8/8/8/8/R3K3 w - - 0 1"
RvK = "8/8/4k3/8/8/8/8/R3K3 b - - 0 1"


def test_drawn_material():
    D = lambda fen: C.drawn_material(chess.Board(fen))
    assert D(RvB)                                          # rook v bishop
    assert D("8/8/4k3/8/8/8/8/1NN1K3 w - - 0 1")           # two knights v king
    assert D("1r6/8/4k3/8/8/8/8/R1B1K3 w - - 0 1")         # rook and bishop v rook
    assert not D("8/8/4k3/8/8/8/8/R3K3 w - - 0 1")         # rook v king wins
    assert not D("1r6/8/4k3/8/8/8/8/Q3K3 w - - 0 1")       # queen v rook wins
    assert not D("8/8/2b1k3/8/8/8/P7/R3K3 w - - 0 1")      # pawns: no verdict


def test_resign_streak_and_mates():
    b = chess.Board()
    b.push_uci("e2e4")
    g = {"human_color": "white", "evals": [[-4, 700], [-2, 800]]}     # White = user, +7, +8
    assert "lost" in C.resign_reason(g, b, -900)
    assert C.resign_reason(g, b, -300) == ""
    assert C.resign_reason({"human_color": "white", "evals": [[-2, 800]]}, b, -900) == ""
    assert "mates next move" in C.resign_reason({"human_color": "white"}, b, C.MATED_NEXT)
    assert C.resign_reason(g, b, -(100000 - 2)) == ""                  # mate in two: play on
    assert C.resign_reason(g, b, -(100000 - 3)) == ""
    assert C.resign_reason(g, b, None) == ""                           # no analysis: material only


def test_bare_king():
    b = chess.Board(RvK)                                   # Syne (Black) bare, the user a rook
    g = {"human_color": "white", "evals": []}
    assert "only its king" in C.resign_reason(g, b, -503)
    assert "only its king" in C.resign_reason(g, b, None)              # material alone
    assert C.resign_reason(g, b, 0) == ""
    hangs = chess.Board("8/8/8/8/8/8/3k4/2R1K3 b - - 0 1")             # the king takes the rook
    assert not C.bare_king_lost(hangs, False)
    assert not C.bare_king_lost(chess.Board("8/8/4k3/8/8/8/8/1NB1K3 b - - 0 1"), False)
    assert not C.bare_king_lost(b, True)


def test_draw_offer_reason():
    b = chess.Board(RvB)
    assert "material" in C.draw_offer_reason({"human_color": "black"}, b, 40)
    # without analysis only a certain draw: rook v bishop is not one, two knights are
    assert C.draw_offer_reason({"human_color": "black"}, b, None) == ""
    assert C.accept_reason(b, None) == ""
    nn = chess.Board("8/8/4k3/8/8/8/8/1NN1K3 w - - 0 1")
    assert "two knights" in C.draw_offer_reason({"human_color": "black"}, nn, None)
    assert "two knights" in C.accept_reason(nn, None)
    qbn = chess.Board("8/8/2bnk3/8/8/8/8/Q3K3 w - - 0 1")   # queen v bishop and knight
    assert C.accept_reason(qbn, None) == "" and C.draw_offer_reason({"human_color": "black"}, qbn, None) == ""
    assert C.draw_offer_reason({"human_color": "black"}, b, 400) == ""         # engine disagrees
    assert C.draw_offer_reason({"human_color": "black", "draw_offer": 0}, b, 40) == ""
    assert C.draw_offer_reason({"human_color": "black"}, chess.Board(), None) == ""


def test_syne_resigns_with_analysis(db, monkeypatch):
    async def name():
        return "Molt"
    monkeypatch.setattr(C, "bot_name", name)
    monkeypatch.setattr(C, "open_engine", lambda: _Eng(-900))
    run(db, {"action": "start", "color": "white"})
    db.games[7]["evals"] = [[-4, 800], [-2, 800]]
    r = run(db, {"action": "move", "move": "e2e4"})
    assert "Molt (Stockfish) resigns" in r["result"] and "The user wins (1-0" in r["result"]
    assert '[Black "Molt (Stockfish level' in r["result"] and "Syne" not in r["result"]
    assert db.games[7]["status"] == "done" and db.games[7]["moves"] == "e2e4"


def test_analysis_off_no_engine_judgement(db, monkeypatch):
    eng = _Eng(-900)
    monkeypatch.setattr(C, "open_engine", lambda: eng)
    db.state["analysis"] = False
    run(db, {"action": "start", "color": "white"})
    db.games[7]["evals"] = [[-4, 800], [-2, 800]]
    r = run(db, {"action": "move", "move": "e2e4"})
    assert "resigns" not in r["result"] and db.games[7]["status"] == "active" and eng.calls == 0
    r = run(db, {"action": "draw"})
    assert "declines the draw" in r["result"] and "without analysis" in r["result"]


def test_offer_accept_and_lapse(db, monkeypatch):
    monkeypatch.setattr(C, "open_engine", lambda: _Eng(0))
    monkeypatch.setattr(C, "draw_offer_reason", lambda g, b, cp: "level" if len(b.move_stack) == 1 else "")
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "e2e4"})
    assert "Syne (Stockfish) offers a draw" in r["result"] and db.games[7]["draw_offer"] == 2
    run(db, {"action": "move", "move": "d2d4"})
    r = run(db, {"action": "accept_draw"})
    assert not r["success"] and "no open draw offer" in r["error"]
    monkeypatch.setattr(C, "draw_offer_reason", lambda g, b, cp: "level")
    run(db, {"action": "move", "move": "g1f3"})
    r = run(db, {"action": "accept_draw"})
    assert r["success"] and "accepts Syne's draw offer" in r["result"]
    assert db.games[7]["result"] == "1/2-1/2"


def test_undo_clears_the_offer(db, monkeypatch):
    monkeypatch.setattr(C, "open_engine", lambda: _Eng(0))
    monkeypatch.setattr(C, "draw_offer_reason", lambda g, b, cp: "level")
    async def undo_on():
        return True
    monkeypatch.setattr(C, "get_undo", undo_on)
    run(db, {"action": "start", "color": "white"})
    run(db, {"action": "move", "move": "e2e4"})
    run(db, {"action": "undo"}, text="undo")
    assert db.games[7]["draw_offer"] is None


def test_user_draw_offer(db, monkeypatch):
    run(db, {"action": "start", "color": "white"})
    db.games[7]["moves"] = "e2e4 e7e5"
    monkeypatch.setattr(C, "open_engine", lambda: _Eng(200))      # user to move, +2: Syne worse
    r = run(db, {"action": "draw"})
    assert "Syne (Stockfish) accepts the draw (Syne stands worse" in r["result"]
    run(db, {"action": "start", "color": "white"})
    db.games[7]["moves"] = "e2e4 e7e5"
    monkeypatch.setattr(C, "open_engine", lambda: _Eng(0))        # level but move 2
    r = run(db, {"action": "draw"})
    assert "declines the draw" in r["result"] and db.games[7]["status"] == "active"


def _model_mode(db, monkeypatch, label="Claude Opus 5.5"):
    async def ml(conv=None):
        return label
    monkeypatch.setattr(C, "model_label", ml)
    db.state["opp"] = "model"


def test_model_opponent_named_and_answers_draw(db, monkeypatch):
    _model_mode(db, monkeypatch)
    r = run(db, {"action": "start", "color": "white"})
    assert "Claude Opus 5.5" in r["result"]
    monkeypatch.setattr(C, "open_engine", lambda: _Eng(200))
    db.games[7]["moves"] = "e2e4 e7e5"
    r = run(db, {"action": "draw"})
    assert "Syne (Claude Opus 5.5) accepts the draw" in r["result"]
    assert '"Syne (Claude Opus 5.5)"' in r["result"]                      # PGN


def test_model_opponent_resigns_and_offers(db, monkeypatch):
    _model_mode(db, monkeypatch)
    monkeypatch.setattr(C, "open_engine", lambda: _Eng(C.MATED_NEXT))
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "e2e4"})
    assert "Syne (Claude Opus 5.5) resigns: the user mates next move" in r["result"]
    run(db, {"action": "start", "color": "white"})
    monkeypatch.setattr(C, "open_engine", lambda: _Eng(0))
    monkeypatch.setattr(C, "draw_offer_reason", lambda g, b, cp: "level")
    run(db, {"action": "move", "move": "e2e4"})
    r = run(db, {"action": "reply", "move": "e7e5"})
    assert "Syne (Claude Opus 5.5) offers a draw" in r["result"] and db.games[7]["draw_offer"] == 2
    r = run(db, {"action": "accept_draw"})
    assert r["success"] and db.games[7]["result"] == "1/2-1/2"


def test_migration_and_schema():
    from pathlib import Path
    from syne.db import migrations as M
    assert (95, M._m95_chess_draw_offer, "transactional") in M.MIGRATIONS
    sql = Path("syne/db/schema.sql").read_text()
    assert "draw_offer INTEGER" in sql
    assert "ADD COLUMN IF NOT EXISTS draw_offer INTEGER" in sql


def test_guide_and_schema_name_no_syne():
    ab = C.ChessAbility()
    g = ab.get_guide(True, {})
    assert "Resigning and draws, every opponent" in g and "accept_draw" in g
    assert "Syne" not in g and "Syne" not in str(ab.get_schema())
