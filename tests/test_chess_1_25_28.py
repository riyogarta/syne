"""v1.25.28 (Riyo, 28 Dec 2026): chess ability. One board per chat, moves in
coordinates checked with python-chess, opponent picked with /chess."""

import asyncio
import os
from pathlib import Path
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
             "opponent": opp, "level": level, "moves": "", "players": [], "result": None, "reason": None}
        state["next"] += 1
        games[int(sid)] = g
        return dict(g)

    async def settings():
        return state["opp"], state["level"]

    async def engine(board, level):
        return sorted(m.uci() for m in board.legal_moves)[0]

    monkeypatch.setattr(C, "load_game", load_game)
    monkeypatch.setattr(C, "save_game", save_game)
    monkeypatch.setattr(C, "new_game", new_game)
    monkeypatch.setattr(C, "get_settings", settings)
    async def analysis():
        return state.get("analysis", True)
    monkeypatch.setattr(C, "get_analysis", analysis)
    async def advice():
        return state.get("advice", False)
    monkeypatch.setattr(C, "get_advice", advice)
    monkeypatch.setattr(C, "engine_move", engine)
    monkeypatch.setattr(C, "stockfish_path", lambda: "/usr/games/stockfish")
    monkeypatch.setattr(C, "open_engine", lambda: None)
    ab = C.ChessAbility()
    ab.node_dir = str(tmp_path)
    return SimpleNamespace(games=games, state=state, ab=ab)


def _conv(text, name="Riyo"):
    inb = SimpleNamespace(sender_name=name)
    return SimpleNamespace(_turn_user_text=text, _inb=lambda: inb, user={"name": name})


def run(db, params, text="", name="Riyo"):
    ctx = {"session_id": 7, "conv": _conv(text or str(params.get("move", "")), name)}
    return asyncio.run(db.ab.execute(params, ctx))


def test_parse_move_forms():
    assert C.parse_move("e2e4") == "e2e4"
    assert C.parse_move("Molt E2 E4 ya") == "e2e4"
    assert C.parse_move("e2-e4") == "e2e4"
    assert C.parse_move("e7e8q") == "e7e8q"
    assert C.parse_move("e7e8=N") == "e7e8n"
    assert C.parse_move("halo") is None


def test_stockfish_game_and_picture(db):
    r = run(db, {"action": "start", "color": "white"})
    assert r["success"] and os.path.isfile(r["media"])
    r = run(db, {"action": "move", "move": "e2e4"})
    assert r["success"] and "Syne played" in r["result"]
    moves = db.games[7]["moves"].split()
    assert moves[0] == "e2e4" and len(moves) == 2
    assert db.games[7]["players"] == ["Riyo"]


def test_illegal_move_refused_board_unchanged(db):
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "a1a5"})
    assert not r["success"] and "illegal" in r["error"] and "board did not change" in r["error"]
    assert db.games[7]["moves"] == ""
    r = run(db, {"action": "move", "move": "e7e5"})
    assert not r["success"] and "not White's" in r["error"]


def test_model_cannot_move_for_the_user(db):
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "e2e4"}, text="ayo jalan dong")
    assert not r["success"] and "does not ask for" in r["error"]


def test_one_board_per_chat(db):
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "start"})
    assert not r["success"] and "already running" in r["error"]


def test_model_mode_reply_checked(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "e2e4"})
    assert r["success"] and "chess(action='reply'" in r["result"] and "e7e5" in r["result"]
    assert "media" not in r   # Syne to move: the picture comes after its reply
    bad = run(db, {"action": "reply", "move": "e7e4"})
    assert not bad["success"] and "illegal" in bad["error"]
    ok = run(db, {"action": "reply", "move": "e7e5"})
    assert ok["success"] and "media" in ok
    assert db.games[7]["moves"] == "e2e4 e7e5"
    early = run(db, {"action": "reply", "move": "d7d5"})
    assert not early["success"] and "user's turn" in early["error"]


def test_checkmate_ends_game_with_pgn(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    for human, syne in (("f2f3", "e7e5"), ("g2g4", "d8h4")):
        run(db, {"action": "move", "move": human})
        r = run(db, {"action": "reply", "move": syne})
    assert "Syne wins" in r["result"] and "checkmate" in r["result"] and "PGN" in r["result"]
    assert db.games[7]["status"] == "done" and db.games[7]["result"] == "0-1"
    assert asyncio.run(C.load_game(7)) is None


def test_promotion_defaults_to_queen_and_resign(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    db.games[7]["moves"] = "a2a4 h7h6 a4a5 h6h5 a5a6 h5h4 a6b7 h4h3"
    r = run(db, {"action": "move", "move": "b7a8"})
    assert r["success"] and db.games[7]["moves"].endswith("b7a8q")
    r = run(db, {"action": "resign"})
    assert r["success"] and "Syne wins" in r["result"]


def test_off_refuses(db):
    db.state["opp"] = "off"
    r = run(db, {"action": "start"})
    assert not r["success"] and "/chess" in r["error"]


def test_stockfish_missing_tells_install(db, monkeypatch):
    monkeypatch.setattr(C, "stockfish_path", lambda: "")
    r = run(db, {"action": "start"})
    assert not r["success"] and C.INSTALL_HINT in r["error"]


def test_render_board_png(tmp_path):
    b = chess.Board()
    b.push_uci("e2e4")
    p = C.render_board(b, str(tmp_path / "b.png"), white_bottom=False)
    assert Path(p).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_wiring():
    root = Path(C.__file__).resolve().parent.parent
    assert '"syne.abilities.chess", "ChessAbility"' in (root / "abilities/loader.py").read_text()
    tg = (root / "communication/telegram.py").read_text()
    assert 'CommandHandler("chess", self._cmd_chess)' in tg and 'data.startswith("chess:")' in tg
    assert "self._turn_user_text = user_message" in (root / "conversation.py").read_text()
    assert "_m84_chess" in (root / "db/migrations.py").read_text()
    assert "chess_games" in (root / "db/schema.sql").read_text()


def test_restart_ends_the_game_and_starts_a_new_one(db):
    run(db, {"action": "start", "color": "white"})
    run(db, {"action": "move", "move": "e2e4"})
    r = run(db, {"action": "restart", "color": "white"})
    assert r["success"] and "ended without a result" in r["result"]
    assert db.games[7]["moves"] == "" and db.games[7]["status"] == "active"
    r = run(db, {"action": "restart"})          # also works with no game running
    assert r["success"]


def test_guide_tells_to_decline_when_off():
    for enabled in (False, True):
        g = C.ChessAbility().get_guide(enabled, {})
        assert "chess is off: decline" in g and "/chess" in g and "Do not play by text" in g


class _FakeEngine:
    """Scores: the user's best move keeps 30 cp, anything else loses 400."""
    def __init__(self):
        self.calls = []
    async def __aenter__(self):
        return self
    async def __aexit__(self, *a):
        pass
    async def evaluate(self, board):
        self.calls.append(board.fen())
        if not board.move_stack or len(board.move_stack) % 2 == 0:
            return 30, "e2e4" if not board.move_stack else sorted(m.uci() for m in board.legal_moves)[0]
        return (-30 if board.peek().uci() == "e2e4" else 370), ""
    async def play(self, board, level):
        return "e7e5"


def test_every_move_gets_analysis_and_comment(db, monkeypatch):
    eng = _FakeEngine()
    monkeypatch.setattr(C, "open_engine", lambda: eng)
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "e2e4"})
    assert "best move" in r["result"] and "Syne played e7-e5" in r["result"]
    assert "Evaluation now" in r["result"] and "Comment on this move" in r["result"]


def test_blunder_names_the_better_move(db, monkeypatch):
    monkeypatch.setattr(C, "open_engine", lambda: _FakeEngine())
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "a2a3"})
    assert "blunder" in r["result"] and "better was e2-e4" in r["result"]


def test_no_engine_still_asks_for_a_comment(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "e2e4"})
    assert "Comment on this move" in r["result"] and "No engine" in r["result"]


def test_engine_failure_falls_back(db, monkeypatch):
    class Broken(_FakeEngine):
        async def evaluate(self, board):
            raise OSError("engine died")
    monkeypatch.setattr(C, "open_engine", lambda: Broken())
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "e2e4"})
    assert r["success"] and db.games[7]["moves"].split()[0] == "e2e4"
    assert len(db.games[7]["moves"].split()) == 2 and db.games[7]["players"] == ["Riyo"]


def test_classify():
    assert C.classify(5, False) == "best move" and C.classify(300, True) == "best move"
    assert C.classify(40, False) == "good" and C.classify(80, False) == "inaccuracy"
    assert C.classify(200, False) == "mistake" and C.classify(500, False) == "blunder"


def test_analysis_drawn_on_the_board(db, monkeypatch, tmp_path):
    seen = {}
    real = C.render_board

    def spy(board, path, white_bottom=True, marks=None):
        seen["marks"] = marks
        return real(board, path, white_bottom, marks)

    monkeypatch.setattr(C, "render_board", spy)
    monkeypatch.setattr(C, "open_engine", lambda: _FakeEngine())
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "a2a3"})
    m = seen["marks"]
    assert m["badge"] == (chess.A3, "blunder")
    assert m["arrow"] == (chess.E2, chess.E4) and isinstance(m["eval"], int)
    assert "green arrow" in r["result"]
    from PIL import Image
    im = Image.open(r["media"])
    assert im.width >= round(im.height * C.WIDE_RATIO) and im.height == 596   # landscape (v1.25.56)


def test_model_mode_marks_wait_for_the_reply(db, monkeypatch):
    seen = []
    real = C.render_board
    monkeypatch.setattr(C, "render_board",
                        lambda b, p, white_bottom=True, marks=None: (seen.append(marks), real(b, p, white_bottom, marks))[1])
    monkeypatch.setattr(C, "open_engine", lambda: _FakeEngine())
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    run(db, {"action": "move", "move": "a2a3"})
    run(db, {"action": "reply", "move": "e7e5"})
    assert seen[-1] and seen[-1]["badge"] == (chess.A3, "blunder")



def test_annotate_draws_the_comment_on_the_same_picture(db, monkeypatch):
    seen = []
    real = C.render_board
    monkeypatch.setattr(C, "render_board",
                        lambda b, p, white_bottom=True, marks=None: (seen.append((p, marks)), real(b, p, white_bottom, marks))[1])
    monkeypatch.setattr(C, "open_engine", lambda: _FakeEngine())
    run(db, {"action": "start", "color": "white"})
    r1 = run(db, {"action": "move", "move": "a2a3"})
    assert "chess(action='annotate'" in r1["result"]
    r2 = run(db, {"action": "annotate", "arrows": ["c8f5", "e2-e4", "zz"], "squares": ["f7"]})
    assert r2["success"] and r2["media"] == r1["media"] and "Skipped" in r2["result"]
    p, m = seen[-1]
    assert m["ideas"] == [(chess.C8, chess.F5), (chess.E2, chess.E4)] and m["rings"] == [chess.F7]
    assert m["badge"] == (chess.A3, "blunder")      # the engine marks stay
    assert not run(db, {"action": "annotate"})["success"]



def test_castling_by_name(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    db.games[7]["moves"] = "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6"
    r = run(db, {"action": "move", "move": "rokade"}, text="Molt rokade")
    assert r["success"] and db.games[7]["moves"].endswith("e1g1")


def test_castle_resolution():
    b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    assert C.resolve_move(b, "rokade panjang") == "e1c1"
    assert C.resolve_move(b, "rokade pendek") == "e1g1"
    assert C.resolve_move(b, "O-O-O") == "e1c1" and C.resolve_move(b, "0-0") == "e1g1"
    assert C.resolve_move(b, "rokade") == "e1g1"
    only_long = chess.Board("r3k2r/8/8/8/8/8/8/R3K1NR w KQkq - 0 1")
    assert C.resolve_move(only_long, "rokade") == "e1c1"


def test_san_and_words(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    db.games[7]["moves"] = "e2e4 d7d5"
    r = run(db, {"action": "move", "move": "exd5"}, text="Molt exd5")
    assert r["success"] and db.games[7]["moves"].endswith("e4d5")
    run(db, {"action": "reply", "move": "g8f6"})
    r = run(db, {"action": "move", "move": "g1f3"}, text="kuda kanan maju ya")
    assert r["success"] and db.games[7]["moves"].endswith("g1f3")


def test_words_must_fit_the_move(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    db.games[7]["moves"] = "e2e4 d7d5"
    r = run(db, {"action": "move", "move": "e4d5"}, text="pion e4 makan pion")
    assert r["success"]
    run(db, {"action": "reply", "move": "d8d5"})
    r = run(db, {"action": "move", "move": "b1c3"}, text="gajah ke c4")   # the model swapped the piece
    assert not r["success"] and "does not ask for" in r["error"]



def test_analysis_off_moves_only(db, monkeypatch):
    eng = _FakeEngine()
    monkeypatch.setattr(C, "open_engine", lambda: eng)
    db.state["analysis"] = False
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "a2a3"})
    assert r["success"] and "Syne played e7-e5" in r["result"]       # Stockfish still plays
    assert "Engine on the user's move" not in r["result"] and "Analysis is off" in r["result"]
    assert "Comment on this move" not in r["result"] and eng.calls == []


def test_analysis_off_model_mode_opens_no_engine(db, monkeypatch):
    opened = []
    monkeypatch.setattr(C, "open_engine", lambda: opened.append(1) or _FakeEngine())
    db.state.update(opp="model", analysis=False)
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "e2e4"})
    assert r["success"] and opened == [] and "Analysis is off" in r["result"]
    r = run(db, {"action": "reply", "move": "e7e5"})
    assert "Analysis is off" in r["result"]


def test_analysis_switch_wired():
    root = Path(C.__file__).resolve().parent.parent
    tg = (root / "communication/telegram.py").read_text()
    assert 'callback_data="chess:ana:on"' in tg and "ANALYSIS_KEY" in tg
    assert "_m85_chess_analysis" in (root / "db/migrations.py").read_text()
    assert "'chess.analysis', 'false'" in (root / "db/schema.sql").read_text()   # off since v1.25.66


def test_piece_pictures_used(tmp_path, monkeypatch):
    for n in ("wK", "wQ", "wR", "wB", "wN", "wP", "bK", "bQ", "bR", "bB", "bN", "bP"):
        assert os.path.isfile(os.path.join(C.PIECES_DIR, f"{n}.png"))
    assert C._sprite("K", 64).size == (64, 64) and C._sprite("p", 64).mode == "RGBA"
    # a missing set falls back to the glyphs
    monkeypatch.setattr(C, "PIECES_DIR", str(tmp_path))
    monkeypatch.setattr(C, "_sprites", {})
    p = C.render_board(chess.Board(), str(tmp_path / "b.png"))
    assert os.path.isfile(p) and C._sprite("K", 64) is None



def test_levels_by_elo():
    assert C.level_elo(1) == 1350 and C.level_elo(6) == 1850 and C.level_elo(19) == 3150
    assert C.level_elo(20) is None
    assert C.level_label(6) == "6 (Elo 1850)" and C.level_label(20) == "20 (Max)"
    assert C.strength_options(6) == {"UCI_LimitStrength": True, "UCI_Elo": 1850}
    assert C.strength_options(20)["UCI_LimitStrength"] is False
    assert C.strength_options(None) == {"UCI_LimitStrength": False, "Skill Level": 20}
    assert all(1320 <= C.level_elo(lv) <= 3190 for lv in range(1, 20))   # Stockfish's UCI_Elo range


def test_session_switches_strength_between_judging_and_playing():
    sent = []

    class Eng:
        async def configure(self, opts):
            sent.append(opts)
        async def analyse(self, board, limit):
            from chess.engine import PovScore, Cp
            return {"score": PovScore(Cp(10), board.turn), "pv": [next(iter(board.legal_moves))]}
        async def play(self, board, limit):
            assert limit.time == C.MOVE_TIME
            return SimpleNamespace(move=next(iter(board.legal_moves)))

    s = C.EngineSession("x")
    s.engine = Eng()
    b = chess.Board()
    asyncio.run(s.evaluate(b))
    asyncio.run(s.evaluate(b))        # same strength: not sent again
    asyncio.run(s.play(b, 6))
    assert {"UCI_LimitStrength": False} in sent and {"UCI_Elo": 1850} in sent
    assert sent.index({"UCI_Elo": 1850}) > sent.index({"UCI_LimitStrength": False})
    assert sent.count({"UCI_LimitStrength": False}) == 1


def test_pgn_names_the_elo():
    g = {"human_color": "white", "opponent": "stockfish", "level": 6, "moves": "e2e4", "players": []}
    assert "Stockfish level 6 (Elo 1850)" in C.pgn_of(g)



def test_nearest_level():
    assert C.nearest_level(1870) == 6          # 1850
    assert C.nearest_level("1900") == 6        # tie 1850/1950: the weaker
    assert C.nearest_level(1200) == 1 and C.nearest_level(3150) == 19
    assert C.nearest_level(3400) == 20 and C.nearest_level("max") == 20
    assert C.nearest_level("abc") == C.LEVEL_DEFAULT


def test_elo_per_game_and_default(db):
    r = run(db, {"action": "start", "color": "white", "elo": "1870"}, text="main catur elo 1870")
    assert db.games[7]["level"] == 6 and "level 6 (Elo 1850)" in r["result"]
    r = run(db, {"action": "restart", "color": "white"}, text="ulang")
    assert db.games[7]["level"] == 6                       # restart keeps it
    r = run(db, {"action": "restart", "color": "white", "level": 12}, text="ulang level 12")
    assert db.games[7]["level"] == 12
    run(db, {"action": "resign"})
    r = run(db, {"action": "start", "color": "white"}, text="main catur")
    assert db.games[7]["level"] == db.state["level"]       # not named: the /chess default


def test_model_mode_has_no_level(db):
    db.state["opp"] = "model"
    r = run(db, {"action": "start", "color": "white", "opponent": "model", "elo": "2000"},
            text="lawan model elo 2000")
    assert r["success"] and "no level or Elo" in r["result"] and db.games[7]["opponent"] == "model"


def test_black_start_uses_the_games_level(db, monkeypatch):
    used = []

    async def engine(board, level):
        used.append(level)
        return "e2e4"

    monkeypatch.setattr(C, "engine_move", engine)
    run(db, {"action": "start", "color": "black", "elo": "2600"}, text="elo 2600, aku hitam")
    assert used == [13] and db.games[7]["level"] == 13



def test_long_notation():
    b = chess.Board()
    assert C.lan(b, "b1c3") == "Nb1-c3" and C.lan(b, "e2e4") == "e2-e4"
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 2 4")
    assert C.lan(b, "h5f7") == "Qh5xf7#"
    b = chess.Board("4k3/P7/8/8/8/8/8/4K2R w K - 0 1")
    assert C.lan(b, "e1g1") == "O-O" and C.lan(b, "a7a8q") == "a7-a8=Q+"


def test_described_move_played_when_only_one_fits(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    # after e4 e5 Qh5 Nc6 the queen checks on f7 and on e5: ask
    db.games[7]["moves"] = "e2e4 e7e5 d1h5 b8c6"
    r = run(db, {"action": "move", "piece": "queen", "check": True}, text="skak pakai mentri")
    assert not r["success"] and "Qh5xf7+" in r["error"] and "Qh5xe5+" in r["error"]
    # with Bc4 and Nf6 in, mate with the queen is one move only: played at once
    db.games[7]["moves"] = "e2e4 e7e5 d1h5 b8c6 f1c4 g8f6"
    r = run(db, {"action": "move", "piece": "queen", "mate": True}, text="skakmat pakai mentri")
    assert db.games[7]["moves"].endswith("h5f7") and "Qh5xf7#" in r["result"]


def test_described_move_lists_candidates_or_none(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "piece": "knight"}, text="jalankan kuda")
    assert not r["success"] and "4 legal moves fit" in r["error"] and "Nb1-c3" in r["error"]
    r = run(db, {"action": "move", "piece": "queen", "check": True}, text="skak pakai menteri")
    assert not r["success"] and "no legal move fits" in r["error"]
    assert db.games[7]["moves"] == ""


def test_described_capture(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    db.games[7]["moves"] = "e2e4 d7d5"
    r = run(db, {"action": "move", "piece": "pawn", "captures": "pawn"}, text="pion makan pion")
    assert r["success"] and db.games[7]["moves"].endswith("e4d5") and "e4xd5" in r["result"]


def test_comment_asks_for_long_notation(db):
    db.state["opp"] = "model"
    run(db, {"action": "start", "color": "white"})
    r = run(db, {"action": "move", "move": "b1c3"}, text="b1c3")
    assert "Nb1-c3" in r["result"] and "international" in r["result"] and "kuda" not in r["result"]



def test_engine_settings_defaults_and_clamps(monkeypatch):
    vals = {}

    async def get_config(key, default=None):
        return vals.get(key, default)

    import syne.db.models as M
    monkeypatch.setattr(M, "get_config", get_config)
    s = asyncio.run(C.get_engine_settings())
    assert s["judge_depth"] == 18 and s["hash_mb"] == 128 and s["max_time"] == 3.0
    assert 1 <= s["threads"] <= 4 and s["threads"] == C.auto_threads()
    vals.update({"chess.judge_depth": 99, "chess.threads": 6, "chess.hash_mb": "8", "chess.max_time": "x"})
    s = asyncio.run(C.get_engine_settings())
    assert s["judge_depth"] == 30 and s["threads"] == 6 and s["hash_mb"] == 16 and s["max_time"] == 3.0


def test_move_time_by_level():
    st = {"max_time": 3.0}
    assert C.move_time(6, st) == 1.0 and C.move_time(19, st) == 1.0 and C.move_time(20, st) == 3.0


def test_session_applies_resources_and_depth(monkeypatch):
    sent, limits = [], []

    class Eng:
        async def configure(self, opts):
            sent.append(opts)
        async def analyse(self, board, limit):
            from chess.engine import PovScore, Cp
            limits.append(limit.depth)
            return {"score": PovScore(Cp(0), board.turn), "pv": []}
        async def quit(self):
            pass

    async def popen(path):
        return None, Eng()

    async def settings():
        return {"judge_depth": 20, "threads": 3, "hash_mb": 256, "max_time": 5.0}

    import chess.engine
    monkeypatch.setattr(chess.engine, "popen_uci", popen)
    monkeypatch.setattr(C, "_engine_settings_safe", settings)

    async def go():
        async with C.EngineSession("x") as e:
            await e.evaluate(chess.Board())
    asyncio.run(go())
    assert {"Threads": 3} in sent and {"Hash": 256} in sent and limits == [20]


def test_captured_and_material():
    b = chess.Board()
    for m in "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 c7c6 g1f3 c8g4 f1e2 e7e6 c1d2 b8d7 c3e4 a5b6 e4c5 b6b2".split():
        b.push_uci(m)
    caps = C.captured(b)
    assert caps[chess.WHITE] == [chess.PAWN] and caps[chess.BLACK] == [chess.PAWN, chess.PAWN]
    assert C.material_lead(b) == -1
    promo = chess.Board("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1")   # a queen without missing a queen
    assert C.captured(promo)[chess.BLACK] == [chess.PAWN] * 7 or C.captured(promo)[chess.BLACK].count(chess.QUEEN) == 0


def test_trend_and_summary():
    g = {"human_color": "black", "evals": []}
    C.record_eval(g, 2, -30)          # White's view: -0.30 = user (Black) +0.30
    assert C.trend(g) is None
    C.record_eval(g, 4, -100)
    t = C.trend(g)
    assert "improved by 0.70" in t[0] and t[1][0].startswith("▲")
    C.record_eval(g, 6, 150)
    assert "worse by 2.50" in C.trend(g)[0]
    C.record_eval(g, 8, 160)
    assert "about the same" in C.trend(g)[0]
    s = C.eval_summary(g)
    assert "best +1.00 at move 3" in s and "worst -1.60 at move 5" in s and "biggest drop, 2.50" in s
    C.trim_evals(g, 4)
    assert C.evals_of(g) == [[2, -30], [4, -100]]
    C.record_eval(g, 4, -50)          # the same ply again replaces it
    assert C.evals_of(g) == [[2, -30], [4, -50]]


def test_turns_record_evals_and_draw_the_graph(db, monkeypatch):
    seen = []
    real = C.render_board
    monkeypatch.setattr(C, "render_board",
                        lambda b, p, white_bottom=True, marks=None: (seen.append(marks), real(b, p, white_bottom, marks))[1])
    class Eng(_FakeEngine):
        async def play(self, board, level):
            return sorted(m.uci() for m in board.legal_moves)[0]
    monkeypatch.setattr(C, "open_engine", lambda: Eng())
    run(db, {"action": "start", "color": "white"})
    run(db, {"action": "move", "move": "e2e4"})
    r = run(db, {"action": "move", "move": "a2a3"})
    assert len(C.evals_of(db.games[7])) == 2
    assert "since the user's previous turn" in r["result"]
    m = seen[-1]
    assert m["history"] and len(m["history"]) == 2 and m["trend"]
    from PIL import Image
    im = Image.open(r["media"])
    assert im.width >= round(im.height * C.WIDE_RATIO) and im.height == 596   # the graph sits in the side panel


def test_picture_has_capture_strips_without_analysis(tmp_path):
    from PIL import Image
    p = C.render_board(chess.Board(), str(tmp_path / "x.png"))
    im = Image.open(p)
    assert im.height == 568 + 28 and im.width == round(im.height * C.WIDE_RATIO)   # landscape



def test_opponent_per_game(db, monkeypatch):
    # default Stockfish, this game against the model
    r = run(db, {"action": "start", "color": "white", "opponent": "model"}, text="lawan model")
    assert db.games[7]["opponent"] == "model" and "the chat model" in r["result"]
    r = run(db, {"action": "restart", "color": "white"}, text="ulang")
    assert db.games[7]["opponent"] == "model"            # restart keeps it
    run(db, {"action": "resign"})
    run(db, {"action": "start", "color": "white"}, text="main lagi")
    assert db.games[7]["opponent"] == "stockfish"        # new game: the default
    run(db, {"action": "resign"})
    # default model, an Elo alone: no game, change the default (v1.25.66)
    db.state["opp"] = "model"
    r = run(db, {"action": "start", "color": "white", "elo": "1800"}, text="elo 1800")
    assert not r["success"] and "default" in r["error"] and db.games[7]["status"] == "done"
    monkeypatch.setattr(C, "stockfish_path", lambda: "")
    r = run(db, {"action": "start", "opponent": "stockfish"}, text="lawan stockfish")
    assert not r["success"] and C.INSTALL_HINT in r["error"]
    db.state["opp"] = "off"
    r = run(db, {"action": "start", "opponent": "model"}, text="lawan model")
    assert not r["success"] and "/chess" in r["error"]
