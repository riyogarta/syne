"""v1.25.38 (Riyo, 28 Dec 2026): /chess checks Stockfish before picking it."""

import asyncio
from pathlib import Path

import pytest

chess = pytest.importorskip("chess")
import syne.abilities.chess as C


def test_check_not_installed(monkeypatch):
    monkeypatch.setattr(C, "stockfish_path", lambda: "")
    assert asyncio.run(C.stockfish_check()) == (False, "not installed")


def test_check_binary_does_not_run(monkeypatch, tmp_path):
    bad = tmp_path / "stockfish"
    bad.write_text("#!/bin/sh\nexit 1\n")
    bad.chmod(0o755)
    monkeypatch.setattr(C, "stockfish_path", lambda: str(bad))
    ok, why = asyncio.run(C.stockfish_check(timeout=5))
    assert not ok and "does not start" in why


def test_check_ok(monkeypatch):
    import chess.engine

    class Eng:
        async def ping(self):
            return None

        async def quit(self):
            return None

    async def popen(path):
        return object(), Eng()
    monkeypatch.setattr(chess.engine, "popen_uci", popen)
    monkeypatch.setattr(C, "stockfish_path", lambda: "/usr/games/stockfish")
    assert asyncio.run(C.stockfish_check()) == (True, "/usr/games/stockfish")


def test_callback_wired():
    tg = (Path(C.__file__).resolve().parents[1] / "communication/telegram.py").read_text()
    i = tg.index("async def _handle_chess_callback")
    body = tg[i:i + 3000]
    assert "stockfish_check" in body
    # the check comes before the opponent is saved
    assert body.index("stockfish_check()") < body.index("set_config(OPPONENT_KEY, opp)")
