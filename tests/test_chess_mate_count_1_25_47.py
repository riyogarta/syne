"""v1.25.47 (Riyo, 28 Dec 2026): mate count in move feedback.

python-chess score(mate_score=100000) gives 100000 - moves, with moves already
counted in full moves. _pawns halved it again, so a mate in 2 showed as mate in 1.
"""

import pytest

chess = pytest.importorskip("chess")
import chess.engine
import syne.abilities.chess as C


@pytest.mark.parametrize("moves", [1, 2, 3, 5, 12])
def test_winning_mate_count(moves):
    cp = chess.engine.Mate(moves).score(mate_score=100000)
    assert C._pawns(cp) == f"winning: mate in {moves}"


@pytest.mark.parametrize("moves", [1, 2, 4])
def test_losing_mate_count(moves):
    cp = chess.engine.Mate(-moves).score(mate_score=100000)
    assert C._pawns(cp) == f"losing: mate in {moves}"


def test_centipawns_unchanged():
    assert C._pawns(752) == "+7.52"
    assert C._pawns(-62) == "-0.62"
