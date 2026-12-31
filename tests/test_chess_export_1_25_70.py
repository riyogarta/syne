"""v1.25.70 (Riyo, 31 Dec 2026): PGN and FEN of the running game on request
(action=export); the PGN names Maia with its Elo and carries the date."""

from datetime import datetime, timezone

import pytest

chess = pytest.importorskip("chess")
import chess.pgn  # noqa: E402
import io  # noqa: E402
import syne.abilities.chess as C  # noqa: E402
from tests.test_chess_1_25_28 import db, run  # noqa: F401,E402


def _game(opp, level, moves="e2e4 e7e5", color="white"):
    return {"id": 1, "session_id": 7, "status": "active", "human_color": color,
            "opponent": opp, "level": level, "moves": moves, "players": [],
            "created_at": datetime(2026, 12, 31, 3, 0, tzinfo=timezone.utc)}


def test_pgn_names_maia_and_date():
    pg = chess.pgn.read_game(io.StringIO(C.pgn_of(_game("maia", 1800))))
    assert pg.headers["Black"] == "Syne (Maia Elo 1800)" and pg.headers["White"] == "Player"
    assert pg.headers["Date"] == datetime(2026, 12, 31, 3, 0, tzinfo=timezone.utc).astimezone().strftime("%Y.%m.%d")
    assert pg.headers["Result"] == "*"
    assert [m.uci() for m in pg.mainline_moves()] == ["e2e4", "e7e5"]
    sf = chess.pgn.read_game(io.StringIO(C.pgn_of(_game("stockfish", 8, color="black"))))
    assert sf.headers["White"].startswith("Syne (Stockfish level")
    assert "[Date \"????.??.??\"]" in C.pgn_of({**_game("model", 5), "created_at": None})


def test_export_action(db):
    run(db, {"action": "start", "color": "white"})
    run(db, {"action": "move", "move": "e2e4"}, "e2e4")
    r = run(db, {"action": "export"})
    assert r["success"] and "media" not in r            # text only, no picture
    pgn, fen = r["result"].split("FEN of the current position:\n")
    game = chess.pgn.read_game(io.StringIO(pgn.split("\n", 1)[1]))
    board = game.end().board()
    assert fen.strip() == board.fen()
    assert [m.uci() for m in game.mainline_moves()][0] == "e2e4"


def test_export_without_game(db):
    r = run(db, {"action": "export"})
    assert not r["success"] and "no game is running" in r["error"]


def test_export_in_schema_and_guide():
    ab = C.ChessAbility()
    sch = ab.get_schema()["function"]
    assert "export" in sch["parameters"]["properties"]["action"]["enum"]
    assert "action=export" in sch["description"]
    guide = ab.get_guide(True, {})
    assert "chess(action='export')" in guide and "Never write a PGN or FEN" in guide


def test_analysis_note_has_no_evaluation_bar():
    import inspect
    assert "evaluation bar" not in inspect.getsource(C.ChessAbility._report)
