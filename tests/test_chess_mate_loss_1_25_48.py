"""v1.25.48 (Riyo, 28 Dec 2026): mate scores capped in differences.

Scores with a mate are +-100000 minus the distance; subtracting them gave a
loss of 993.46 pawns and a 'biggest drop' of 99.99. Differences now cap each
score at +-20 pawns first; the shown evaluation still says 'mate in N'.
"""

import pytest

chess = pytest.importorskip("chess")
import chess.engine
import syne.abilities.chess as C

M = lambda n: chess.engine.Mate(n).score(mate_score=100000)


def _judge(best_cp, after_cp, best_uci="e2e4", move="e2e4"):
    board = chess.Board()
    return C.judge(board, chess.Move.from_uci(move), (best_cp, best_uci), after_cp)[0]


def test_mate_kept_no_loss():
    line = _judge(M(2), M(1))
    assert "loss 0.00 pawns" in line and "mate in 1" in line


def test_mate_thrown_away_is_capped():
    line = _judge(M(2), 66, move="d2d4")
    assert "blunder" in line and "loss 19.34 pawns" in line


def test_normal_loss_unchanged():
    line = _judge(120, 40, move="d2d4")
    assert "loss 0.80 pawns" in line


def _game(cps_white):
    return {"human_color": "white", "evals": [[2 * i, cp] for i, cp in enumerate(cps_white)]}


def test_summary_drop_from_mate_is_capped():
    text = C.eval_summary(_game([50, M(1), 30]))
    assert "biggest drop, 19.70" in text


def test_summary_no_drop_between_mates():
    text = C.eval_summary(_game([300, M(3), M(1)]))
    assert "biggest drop" not in text


def test_trend_mate_to_normal_capped():
    t = C.trend(_game([M(2), 100]))
    assert t[0].startswith("worse by 19.00")
