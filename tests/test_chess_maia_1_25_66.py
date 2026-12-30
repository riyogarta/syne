"""v1.25.66 (Riyo, 30 Dec 2026): Maia-3, the human-like chess opponent,
installed from /chess by chess_install_maia.sh; who plays an Elo asked for."""

import asyncio
import os
from pathlib import Path

import pytest

chess = pytest.importorskip("chess")
import syne.abilities.chess as C
from tests.test_chess_1_25_28 import db, run  # noqa: F401  (fixture and helper)


def test_pick_opponent_named():
    p = C.pick_opponent
    assert p("model", {"opponent": "maia"}, False, True) == ("maia", None)
    opp, err = p("model", {"opponent": "maia"}, True, False)
    assert opp is None and "/chess" in err
    opp, err = p("maia", {"opponent": "maia", "elo": "2800"}, True, True)
    assert opp is None and "2400" in err and "offer" in err
    opp, err = p("maia", {"opponent": "stockfish"}, False, True)
    assert opp is None and C.INSTALL_HINT in err
    assert p("maia", {"level": 6}, True, True) == ("stockfish", None)   # levels are Stockfish's


def test_pick_opponent_elo_follows_the_default():
    p = C.pick_opponent
    assert p("stockfish", {"elo": "2800"}, True, False) == ("stockfish", None)
    assert p("stockfish", {"elo": "1000"}, True, True) == ("stockfish", None)
    assert p("maia", {"elo": "1700"}, True, True) == ("maia", None)
    opp, err = p("maia", {"elo": "2800"}, True, True)
    assert opp is None and "up to Elo 2400" in err and "Stockfish is installed" in err
    opp, err = p("maia", {"elo": "max"}, False, True)
    assert opp is None and C.INSTALL_HINT in err
    opp, err = p("model", {"elo": "1800"}, False, False)
    assert opp is None and "No engine is installed" in err and "default" in err
    opp, err = p("model", {"elo": "1800"}, True, True)
    assert opp is None and "Installed: Maia" in err and "Stockfish" in err
    assert p("model", {}, False, False) == ("model", None)


def test_maia_path_needs_the_finished_install(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "MAIA_DIR", str(tmp_path))
    exe = tmp_path / "venv" / "bin" / "maia3-5m"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    assert C.maia_path() == ""                       # no marker: install not finished
    (tmp_path / "installed").write_text("abc")
    assert C.maia_path() == str(exe)


def test_elo_clamp_and_buttons():
    assert C.clamp_maia_elo(500) == 800 and C.clamp_maia_elo(9999) == 2400
    assert C.clamp_maia_elo("x") == 1500
    assert C.MAIA_BUTTONS[0] == 800 and C.MAIA_BUTTONS[-1] == 2400


def test_maia_game(db, monkeypatch):
    played = []

    async def maia(board, elo):
        played.append(elo)
        return sorted(m.uci() for m in board.legal_moves)[0]

    monkeypatch.setattr(C, "maia_move", maia)
    monkeypatch.setattr(C, "maia_path", lambda: "/x/maia3-5m")

    async def elo():
        return 1500
    monkeypatch.setattr(C, "get_maia_elo", elo)
    db.state["opp"] = "maia"
    r = run(db, {"action": "start", "color": "white", "elo": "600"}, text="main maia 600")
    assert r["success"] and "Maia Elo 800" in r["result"] and "lowest is 800" in r["result"]
    assert db.games[7]["opponent"] == "maia" and db.games[7]["level"] == 800
    r = run(db, {"action": "move", "move": "e2e4"})
    assert r["success"] and "Syne played" in r["result"] and played == [800]
    r = run(db, {"action": "restart", "color": "white"}, text="ulang")
    assert db.games[7]["opponent"] == "maia" and db.games[7]["level"] == 800   # kept
    run(db, {"action": "resign"})
    run(db, {"action": "start", "color": "white"}, text="main lagi")
    assert db.games[7]["level"] == 1500                                       # the default again
    run(db, {"action": "resign"})
    r = run(db, {"action": "start", "color": "white", "elo": "2600"}, text="elo 2600")
    assert not r["success"] and "2400" in r["error"]


def _script(tmp_path, body):
    p = tmp_path / "s.sh"
    p.write_text(body)
    return str(p)


def test_install_script_runner(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(C, "MAIA_SCRIPT", _script(tmp_path, (
        'echo "STEP 1/2: one"\necho noise\necho "STEP 2/2: two"\necho "MAIA_OK /x"\n')))
    seen = []

    async def progress(n, total, what):
        seen.append((n, total, what))

    ok, msg = asyncio.run(C.run_maia_script("install", progress))
    assert ok and msg == "MAIA_OK /x" and seen == [(1, 2, "one"), (2, 2, "two")]
    assert "noise" in (tmp_path / ".log-syne" / "maia-install.log").read_text()
    monkeypatch.setattr(C, "MAIA_SCRIPT", _script(tmp_path, 'echo "STEP 1/2: one"\necho "FAIL: no git"\nexit 1\n'))
    ok, msg = asyncio.run(C.run_maia_script("install"))
    assert not ok and msg == "no git"


def test_install_script_itself():
    src = Path(C.MAIA_SCRIPT).read_text()
    assert os.access(C.MAIA_SCRIPT, os.X_OK)
    assert "download.pytorch.org/whl/cpu" in src and 'MAIA_COMMIT="' in src
    assert src.index("installing PyTorch") < src.index("installing Maia-3")    # CPU torch first
    assert 'id -u)" = "0"' in src and "sudo" not in src.split("set -euo")[1].replace("with sudo", "")
    assert 'echo "$MAIA_COMMIT $MODEL_REVISION" > "$DIR/installed"' in src    # marker last
    # pinned: code, PyTorch, model weights (review 30 Dec 2026)
    assert '"torch==$TORCH_VERSION"' in src and '--revision "$MODEL_REVISION"' in src
    assert C.MAIA_MODEL_REVISION in src
    # the test sets the options Syne sets and checks the engine offers them
    assert "setoption name Elo value 1500" in src and "for opt in Elo Temperature" in src
    assert "--use-uci-history" in src


def test_engine_started_like_the_install_test():
    import inspect
    src = inspect.getsource(C._MaiaEngine._start)
    assert '"--revision", MAIA_MODEL_REVISION' in src and '"Temperature": MAIA_TEMPERATURE' in src
    assert '"maia"' in C.__doc__ and "chess_install_maia.sh" in C.__doc__


def test_wiring():
    root = Path(C.__file__).resolve().parent.parent
    tg = (root / "communication/telegram.py").read_text()
    for s in ('callback_data="chess:maia:install"', "chess:melo:", '"chess:maia:rm"',
              "Analysis needs Stockfish", "neither equals a FIDE"):
        assert s in tg
    assert "_m91_chess_maia" in (root / "db/migrations.py").read_text()
    assert "'chess.maia_elo', '1500'" in (root / "db/schema.sql").read_text()
