"""Chess ability (v1.25.28, Riyo 28 Dec 2026).

One board per chat (session). Anyone may play; in a group every member plays
the human side of the same game. Moves are board coordinates (e2e4, e2 e4,
e2-e4, e7e8q for a promotion, e1g1 to castle) and every move is checked with
python-chess against the stored position. Undo (v1.25.35) takes back the
user's last move and Syne's reply to it; the game counts the undos.

The opponent is picked by the owner with /chess (config chess.opponent), or
named by the user for one game:
  - "stockfish": the stockfish binary on the server, level chess.level 1-20.
    Not installed by Syne: sudo apt install stockfish.
  - "maia" (v1.25.66): Maia-3, a human-like engine that plays the moves
    Lichess players of a rating play, Elo chess.maia_elo 800-2400. Installed
    from /chess by chess_install_maia.sh into ~/.syne-maia (no sudo).
  - "model": the chat model picks its move from the legal moves this ability
    lists, and sends it with action "reply"; an illegal pick is refused.
  - "off": the ability is disabled.

A human move must appear in the user's own message (both squares, in order),
so the model cannot move for the human. After every move a PNG of the board
is sent.
"""

from __future__ import annotations

import contextvars
import json
import asyncio
import logging
import os
import random
import re
import shutil
import time
from datetime import datetime
from typing import Optional

from .base import Ability

logger = logging.getLogger("syne.ability.chess")

OPPONENT_KEY = "chess.opponent"
ANALYSIS_KEY = "chess.analysis"
UNDO_KEY = "chess.undo"
# v1.25.74 (Riyo, 31 Dec 2026): advice = what the user should play BEFORE
# they move; analysis = judging moves already played. Separate switches.
ADVICE_KEY = "chess.advice"
LEVEL_KEY = "chess.level"
OPPONENTS = ("off", "model", "stockfish", "maia")
LEVEL_DEFAULT = 5
INSTALL_HINT = "sudo apt install stockfish"
MAIA_ELO_KEY = "chess.maia_elo"

# v1.25.30 (Riyo, 28 Dec 2026): a short analysis and comment after every move.
NOTATION_NOTE = (
    "Write every move in long algebraic notation with the international (English) "
    "piece letters, in every language, never as bare coordinates: K king, Q queen, "
    "R rook, B bishop, N knight, a pawn has no letter (Nb1-c3, Bc4xf7+, e2-e4, "
    "e4xd5, Qh5xf7#, O-O, e7-e8=Q), as the tool gives them."
)
COMMENT_NOTE = (
    "Comment on this move in 2-4 sentences, in the user's language: how good the "
    "user's move was (use the engine label when there is one, and say the better "
    "move when it names one), what your move aims at, and "
    "whether the user's position improved, got worse or stayed about the same (the note "
    "says it). "
    "Before you answer, draw on the picture what the comment names: "
    "chess(action='annotate', arrows=[...], squares=[...]), e.g. arrows=['c4f7','c5f2'], "
    "squares=['f7'] for 'your bishop eyes f7, mine eyes f2'. Draw every arrow or target "
    "the comment mentions, nothing it does not mention; at most 6 of each. "
    + NOTATION_NOTE
)
PLAIN_NOTE = (
    "Analysis is off (/chess): say the moves in one short line, no judgement of the "
    "moves, no comment, no annotate. "
    + NOTATION_NOTE
)
NO_ENGINE_NOTE = "No engine on the server: judge the moves from your own reading of the position."
NO_ADVICE_NOTE = (
    "Advice is off (/chess): judge only moves already played. Never say or hint which "
    "move the user should play next, and do not point out what they must defend or "
    "attack now; no arrow or ring for a move the user has not played. When the user "
    "asks for advice, call chess(action='advice', advice=true): it turns advice on for "
    "this game only."
)

_MOVE_RE = re.compile(r"\b([a-h][1-8])\s*[-x ]?\s*([a-h][1-8])\s*=?\s*([qrbn])?\b", re.I)
# v1.25.35: an undo is done only when the user's own message asks for it
_UNDO_RE = re.compile(r"\bundo|\bandu\b|\bbatal|\btarik\b|\bmundur|take\s*back|takeback", re.I)


_SYNE_WORD = re.compile(r"\bSyne\b")


async def bot_name() -> str:
    """The bot's name from identity (asked at syne init, changeable), else Syne."""
    try:
        from ..db.models import get_identity
        return str((await get_identity()).get("name") or "").strip() or "Syne"
    except Exception:
        return "Syne"


async def model_label(conv=None) -> str:
    """The chat model by its /models label: the one answering in this chat,
    else the default (provider.active_model), else 'the chat model'."""
    try:
        p = getattr(conv, "provider", None)
        from ..llm.hybrid import HybridProvider
        if isinstance(p, HybridProvider):
            p = p._chat
        label = (getattr(p, "entry_label", "") or "").strip() if p is not None else ""
        if label:
            return label
        from ..db.models import get_config
        from ..llm.drivers import get_model_from_list
        key = await get_config("provider.active_model", None)
        models = await get_config("provider.models", None)
        entry = get_model_from_list(models, key) if key and models else None
        if entry:
            return entry.get("label") or entry.get("model_id") or entry.get("key") or "the chat model"
    except Exception:
        pass
    return "the chat model"


def opponent_name(game: dict) -> str:
    if game["opponent"] == "stockfish":
        return "Stockfish"
    if game["opponent"] == "maia":
        return "Maia"
    return game.get("model_label") or "the chat model"


def stockfish_path() -> str:
    """Path of the stockfish binary, or "". Debian/Ubuntu install it in
    /usr/games, which a service's PATH often lacks."""
    p = shutil.which("stockfish")
    if p:
        return p
    for cand in ("/usr/games/stockfish", "/usr/local/bin/stockfish", "/usr/bin/stockfish"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return ""


async def stockfish_check(timeout: float = 10.0) -> tuple[bool, str]:
    """(ok, reason). Stockfish must be on the server and answer the UCI
    handshake (v1.25.38, /chess checks it before Stockfish is picked)."""
    import asyncio
    path = stockfish_path()
    if not path:
        return False, "not installed"
    try:
        import chess.engine
    except Exception as e:
        return False, f"python-chess is missing: {e}"
    transport = engine = None
    try:
        transport, engine = await asyncio.wait_for(chess.engine.popen_uci(path), timeout)
        await asyncio.wait_for(engine.ping(), timeout)
        return True, path
    except Exception as e:
        return False, f"{path} does not start: {type(e).__name__}: {e}"[:300]
    finally:
        try:
            if engine is not None:
                await asyncio.wait_for(engine.quit(), 5)
        except Exception:
            if transport is not None:
                transport.close()


# ── Maia-3 (v1.25.66, Riyo 30 Dec 2026) ──────────────────────────────────
# A human-like opponent: Maia-3 (CSSLab) plays the moves Lichess players of a
# given rating play, sampled from its move probabilities (MAIA_TEMPERATURE,
# set on every start; 0 would always pick the most likely move),
# so games vary and the mistakes are human ones. Not in the repo: /chess runs
# chess_install_maia.sh, which puts it in its own folder and venv (no sudo).
# One process serves every chat and stays up between moves (starting it takes
# about 2.5 s, a move about 0.1 s); it is stopped after MAIA_IDLE seconds
# without a move.
MAIA_DIR = os.environ.get("SYNE_MAIA_DIR") or os.path.expanduser("~/.syne-maia")
MAIA_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chess_install_maia.sh")
MAIA_MIN, MAIA_MAX, MAIA_DEFAULT = 800, 2400, 1500
MAIA_BUTTONS = (800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400)
MAIA_IDLE = 600.0
MAIA_TEMPERATURE = "1.0"
# the model weights the install script fetched (Hugging Face revision)
MAIA_MODEL_REVISION = "b6559de2398d7140b985f28fd2c19fb5e47ddabe"
MAIA_INSTALL_TIMEOUT = 1800.0
MAIA_HINT = ("the owner installs it from /chess (press Maia; it downloads about 1 GB "
             "and takes a few minutes, no sudo)")


def maia_path() -> str:
    """The Maia-3 engine when the install finished and passed its test, else ""."""
    exe = os.path.join(MAIA_DIR, "venv", "bin", "maia3-5m")
    if os.path.isfile(os.path.join(MAIA_DIR, "installed")) and os.access(exe, os.X_OK):
        return exe
    return ""


def clamp_maia_elo(v) -> int:
    try:
        n = int(float(str(v).strip().strip('"')))
    except Exception:
        return MAIA_DEFAULT
    return max(MAIA_MIN, min(MAIA_MAX, n))


def maia_label(elo: int) -> str:
    return f"Elo {clamp_maia_elo(elo)}"


async def get_maia_elo() -> int:
    from ..db.models import get_config
    return clamp_maia_elo(await get_config(MAIA_ELO_KEY, MAIA_DEFAULT))


class _MaiaEngine:
    """The one Maia process (see above). Moves are serialised; a failed
    process is restarted once."""

    def __init__(self):
        self.engine = None
        self.transport = None
        self.last = 0.0
        self._lock = None
        self._reaper = None

    async def _start(self):
        import chess.engine
        path = maia_path()
        if not path:
            raise RuntimeError(f"Maia is not installed on the server; {MAIA_HINT}")
        settings = await _engine_settings_safe()
        env = dict(os.environ, HF_HOME=os.path.join(MAIA_DIR, "hf"), HF_HUB_OFFLINE="1",
                   OMP_NUM_THREADS=str(settings["threads"]))
        self.transport, self.engine = await chess.engine.popen_uci(
            [path, "--device", "cpu", "--no-use-amp", "--use-uci-history",
             "--revision", MAIA_MODEL_REVISION], env=env)
        await self.engine.configure({"Temperature": MAIA_TEMPERATURE})

    async def stop(self):
        eng, tr = self.engine, self.transport
        self.engine = self.transport = None
        if eng is not None:
            try:
                await asyncio.wait_for(eng.quit(), 5)
            except Exception:
                if tr is not None:
                    tr.close()

    async def _reap(self):
        while self.engine is not None:
            await asyncio.sleep(60)
            if self.engine is not None and time.monotonic() - self.last > MAIA_IDLE:
                async with self._lock:
                    if time.monotonic() - self.last > MAIA_IDLE:
                        await self.stop()
        self._reaper = None

    async def play(self, board, elo: int) -> str:
        import chess.engine
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            for attempt in (1, 2):
                try:
                    if self.engine is None:
                        await self._start()
                    await self.engine.configure({"Elo": clamp_maia_elo(elo)})
                    result = await asyncio.wait_for(
                        self.engine.play(board, chess.engine.Limit(nodes=1)), 120)
                    self.last = time.monotonic()
                    if self._reaper is None:
                        self._reaper = asyncio.create_task(self._reap())
                    return result.move.uci()
                except RuntimeError:
                    raise
                except Exception as e:
                    logger.warning(f"Maia failed (attempt {attempt}): {type(e).__name__}: {e}")
                    await self.stop()
                    if attempt == 2:
                        raise RuntimeError(f"Maia does not answer: {type(e).__name__}: {e}")


_maia = _MaiaEngine()


async def maia_move(board, elo: int) -> str:
    """Maia's move as UCI. Raises RuntimeError when it is missing or fails."""
    return await _maia.play(board, elo)


# The install, run from /chess (one at a time). progress gets one line per
# step; the full output goes to ~/.log-syne/maia-install.log.
maia_install_state = {"running": False, "started": None}

_STEP_RE = re.compile(r"^STEP (\d+)/(\d+): (.*)$")


async def run_maia_script(action: str, progress=None) -> tuple[bool, str]:
    """(ok, message) of chess_install_maia.sh install|uninstall."""
    import sys
    log_dir = os.path.expanduser("~/.log-syne")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "maia-install.log")
    env = dict(os.environ, SYNE_MAIA_DIR=MAIA_DIR,
               SYNE_MAIA_PYTHON=getattr(sys, "_base_executable", "") or "python3")
    if action == "uninstall":
        await _maia.stop()
    tail: list = []
    try:
        proc = await asyncio.create_subprocess_exec(
            "bash", MAIA_SCRIPT, action, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    except Exception as e:
        return False, f"the install script did not start: {e}"
    ok_line = ""
    try:
        with open(log_path, "a") as log:
            log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {action} ===\n")

            async def read():
                nonlocal ok_line
                while True:
                    raw = await proc.stdout.readline()
                    if not raw:
                        break
                    line = raw.decode(errors="replace").rstrip()
                    log.write(line + "\n")
                    log.flush()
                    tail.append(line)
                    del tail[:-15]
                    m = _STEP_RE.match(line)
                    if m and progress is not None:
                        try:
                            await progress(int(m.group(1)), int(m.group(2)), m.group(3))
                        except Exception:
                            pass
                    if line.startswith(("MAIA_OK", "MAIA_REMOVED")):
                        ok_line = line

            await asyncio.wait_for(read(), MAIA_INSTALL_TIMEOUT)
            await proc.wait()
    except asyncio.TimeoutError:
        proc.kill()
        return False, f"timed out after {int(MAIA_INSTALL_TIMEOUT / 60)} minutes"
    if proc.returncode == 0 and ok_line:
        return True, ok_line
    fails = [l for l in tail if l.startswith("FAIL:")]
    return False, (fails[-1][5:].strip() if fails else "\n".join(tail[-6:]) or "no output")


# Levels by Elo (v1.25.39, Riyo 28 Dec 2026): level 1-19 = Elo 1350-3150 in
# steps of 100, played with UCI_LimitStrength + UCI_Elo (Stockfish's own Elo
# calibration, 1320-3190, against engines on the CCRL list, not human ratings).
# Level 20 = full strength. One second per move: the calibration used long
# time controls, much less thinking time plays below the Elo.
ELO_BASE, ELO_STEP = 1350, 100
MOVE_TIME = 1.0


def level_elo(level: int) -> Optional[int]:
    """Elo of a level; None for level 20 (full strength)."""
    level = clamp_level(level)
    return None if level >= 20 else ELO_BASE + (level - 1) * ELO_STEP


def level_label(level: int) -> str:
    """'6 (Elo 1850)', '20 (Max)'."""
    elo = level_elo(level)
    return f"{clamp_level(level)} (Max)" if elo is None else f"{clamp_level(level)} (Elo {elo})"


def strength_options(level: Optional[int]) -> dict:
    """UCI options for a level; None = full strength (analysis)."""
    elo = level_elo(level) if level is not None else None
    if elo is None:
        return {"UCI_LimitStrength": False, "Skill Level": 20}
    return {"UCI_LimitStrength": True, "UCI_Elo": elo}


async def _configure(engine, opts: dict) -> None:
    for k, v in opts.items():
        try:
            await engine.configure({k: v})
        except Exception as e:
            logger.debug(f"stockfish option {k}={v} refused: {e}")


# Elo asked for one game (v1.25.40, Riyo 28 Dec 2026): the nearest level.
# Above this, the request means full strength (level 20).
MAX_FROM_ELO = 3325


def nearest_level(elo) -> int:
    """The level whose Elo is nearest; a tie goes to the weaker level.
    'max' or an Elo above MAX_FROM_ELO is level 20."""
    if isinstance(elo, str) and elo.strip().lower() in ("max", "maximum", "maksimal", "full"):
        return 20
    try:
        e = int(float(str(elo).strip()))
    except Exception:
        return LEVEL_DEFAULT
    if e > MAX_FROM_ELO:
        return 20
    return min(range(1, 20), key=lambda lv: (abs(level_elo(lv) - e), lv))


def game_opponent(params: dict) -> Optional[str]:
    """The opponent the user named for this game: 'model', 'stockfish' or
    'maia'; a level alone means Stockfish (levels are Stockfish's).
    None = not named (an Elo alone is settled by pick_opponent)."""
    opp = str(params.get("opponent") or "").strip().lower()
    if opp in ("model", "stockfish", "maia"):
        return opp
    if params.get("level") not in (None, "") and params.get("elo") in (None, ""):
        return "stockfish"
    return None


def _elo_number(v) -> Optional[int]:
    """The Elo asked for; 'max' counts as above every Maia rating."""
    if v in (None, ""):
        return None
    if isinstance(v, str) and v.strip().lower() in ("max", "maximum", "maksimal", "full"):
        return 99999
    try:
        return int(float(str(v).strip()))
    except Exception:
        return None


def pick_opponent(default: str, params: dict, sf: bool, maia: bool) -> tuple:
    """(opponent, error) for start/restart (v1.25.66, Riyo 30 Dec 2026).
    error is a note for the model and means no game is started.

    Named opponent: that one, when it is installed (Maia up to MAIA_MAX).
    An Elo without a name follows the /chess default: Stockfish plays any
    Elo; Maia plays up to MAIA_MAX and above it the user is offered
    Stockfish; the chat model has no Elo, so the owner is told to change the
    default. Neither named nor an Elo: the default."""
    named = game_opponent(params)
    elo = _elo_number(params.get("elo"))
    sf_offer = ("Stockfish is installed: offer the user a game against Stockfish at that "
                "Elo (they name Stockfish)." if sf else
                f"Stockfish is not installed either; the owner can install it: {INSTALL_HINT}.")
    if named == "stockfish" and not sf:
        return None, f"Stockfish is not installed on the server. The owner installs it: {INSTALL_HINT}"
    if named == "maia":
        if not maia:
            return None, f"Maia is not installed on the server; {MAIA_HINT}."
        if elo is not None and elo > MAIA_MAX:
            return None, (f"Maia plays human ratings only up to Elo {MAIA_MAX}; "
                          f"no game was started. {sf_offer}")
        return "maia", None
    if named:
        return named, None
    if elo is None:
        return default, None
    if default == "stockfish":
        return ("stockfish", None) if sf else (
            None, f"Stockfish is not installed on the server. The owner installs it: {INSTALL_HINT}")
    if default == "maia":
        if elo > MAIA_MAX:
            return None, (f"The /chess default is Maia, which plays human ratings only up to "
                          f"Elo {MAIA_MAX}; no game was started. {sf_offer} The owner can also "
                          "make Stockfish the default in /chess.")
        return ("maia", None) if maia else (None, f"Maia is not installed on the server; {MAIA_HINT}.")
    # the chat model has no Elo
    have = [n for n, ok in (("Maia (human-like, Elo 800-2400)", maia),
                            ("Stockfish (any Elo)", sf)) if ok]
    if have:
        how = ("Installed: " + " and ".join(have) + ". Suggest the owner makes one of them "
               "the default in /chess (or the user names it: 'against Maia 1600').")
    else:
        how = ("No engine is installed: suggest installing Maia (from /chess, no sudo) for "
               f"human-like ratings up to {MAIA_MAX}, or Stockfish ({INSTALL_HINT}) for any "
               "rating, and making it the default in /chess.")
    return None, ("There is no opponent with an Elo rating right now: the /chess default is "
                  f"the chat model, which has none. No game was started. {how}")


def clamp_level(v) -> int:
    try:
        n = int(float(str(v).strip().strip('"')))
    except Exception:
        return LEVEL_DEFAULT
    return max(1, min(20, n))


def parse_move(text: str) -> Optional[str]:
    """The first coordinate move in text as UCI (e2e4, e7e8q), or None."""
    m = _MOVE_RE.search(text or "")
    if not m:
        return None
    return (m.group(1) + m.group(2) + (m.group(3) or "")).lower()


def move_in_text(uci: str, text: str) -> bool:
    """True when both squares of the move appear in text, in order."""
    t = (text or "").lower()
    a, b = uci[:2], uci[2:4]
    i = t.find(a)
    return i != -1 and t.find(b, i + 2) != -1


# ── natural moves (v1.25.32, Riyo 28 Dec 2026) ──
# Castling by name, SAN (Nf3, exd5, O-O), and moves said in words ("pion e4
# makan kuda"): the model turns words into coordinates; the tool checks that
# the user's message really asks for that move.
_LONG_CASTLE = re.compile(r"\b(o-o-o|0-0-0)\b|rokade\s+panjang|long\s+castl|castl\w*\s+long|queen\s*side", re.I)
_SHORT_CASTLE = re.compile(r"\b(o-o|0-0)\b|rokade\s+pendek|short\s+castl|castl\w*\s+short|king\s*side", re.I)
_ANY_CASTLE = re.compile(r"rokade|castl|\bo-o\b|\b0-0\b", re.I)
PIECE_WORDS = {
    1: ("pion", "pawn", "bidak"),
    2: ("kuda", "knight", "horse"),
    3: ("gajah", "bishop", "uskup", "peluncur"),
    4: ("benteng", "rook", "tower"),
    5: ("menteri", "mentri", "ratu", "queen", "permaisuri", "dame"),
    6: ("raja", "king"),
}
# A piece word may carry an ending (v1.25.68, Riyo 31 Dec 2026): "makan
# mentrinya" (take the queen) was refused five times because "mentrinya" is
# not "mentri". Plural and possessive endings: queens, kudanya, menterimu.
PIECE_SUFFIXES = ("", "s", "es", "nya", "mu", "ku")


def piece_words_in(text: str) -> set:
    """Piece types named in text, a piece word with or without an ending."""
    found = set()
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        for t, words in PIECE_WORDS.items():
            if any(w == p + s for p in words for s in PIECE_SUFFIXES):
                found.add(t)
    return found


def castle_move(board, text: str) -> Optional[str]:
    """The castling move asked for in text: long or short by name; plain
    'rokade' / 'castle' is short, or long when only long is legal."""
    import chess
    t = text or ""
    if not _ANY_CASTLE.search(t):
        return None
    king = board.king(board.turn)
    if king is None:
        return None
    rank = 0 if board.turn == chess.WHITE else 7
    short = chess.Move(king, chess.square(6, rank))
    long_ = chess.Move(king, chess.square(2, rank))
    if _LONG_CASTLE.search(t):
        return long_.uci()
    if _SHORT_CASTLE.search(t):
        return short.uci()
    if board.is_legal(short):
        return short.uci()
    if board.is_legal(long_):
        return long_.uci()
    return short.uci()   # neither is legal: refused later with the reason


def resolve_move(board, text: str) -> Optional[str]:
    """A move in any accepted form as UCI: castling by name, coordinates,
    or SAN (Nf3, exd5, e8=Q). None when nothing in text reads as a move."""
    c = castle_move(board, text)
    if c:
        return c
    uci = parse_move(text)
    if uci:
        return uci
    for tok in re.findall(r"[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=?[QRBNqrbn])?[+#]?", text or ""):
        try:
            return board.parse_san(tok).uci()
        except ValueError:
            continue
    return None


# ── long notation and described moves (v1.25.42, Riyo 28 Dec 2026) ──
_CHECK_WORDS = re.compile(r"\b(skak|sekak|schaak|check|cek|mat|skakmat|checkmate|mate)\b", re.I)
_LETTERS = {"p": 1, "n": 2, "b": 3, "r": 4, "q": 5, "k": 6}


def lan(board, move) -> str:
    """Long algebraic notation, English piece letters: Nb1-c3, e2-e4,
    e4xd5, Bc4xf7+, e7-e8=Q, O-O. board is the position before the move."""
    import chess
    if isinstance(move, str):
        move = chess.Move.from_uci(move)
    if board.is_castling(move):
        text = "O-O" if chess.square_file(move.to_square) == 6 else "O-O-O"
    else:
        piece = board.piece_at(move.from_square)
        letter = "" if piece is None or piece.piece_type == chess.PAWN else piece.symbol().upper()
        sep = "x" if board.is_capture(move) else "-"
        text = (f"{letter}{chess.square_name(move.from_square)}{sep}"
                f"{chess.square_name(move.to_square)}")
        if move.promotion:
            text += "=" + chess.piece_symbol(move.promotion).upper()
    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        text += "#"
    elif after.is_check():
        text += "+"
    return text


def piece_type_of(word) -> Optional[int]:
    """'queen', 'menteri', 'Q', ... as a python-chess piece type."""
    w = str(word or "").strip().lower()
    if not w:
        return None
    if w in _LETTERS:
        return _LETTERS[w]
    for t, words in PIECE_WORDS.items():
        if w in words:
            return t
    return None


def described_moves(board, params: dict) -> list:
    """Legal moves that fit a description: piece, from (square or file),
    to, captures (a piece or 'any'), check, mate. [] when none fit."""
    import chess
    piece = piece_type_of(params.get("piece"))
    frm = str(params.get("from") or "").strip().lower()
    to = str(params.get("to") or "").strip().lower()
    cap = params.get("captures")
    cap_t = piece_type_of(cap) if cap not in (None, "", True, "any") else None
    want_check, want_mate = bool(params.get("check")), bool(params.get("mate"))
    out = []
    for mv in board.legal_moves:
        p = board.piece_at(mv.from_square)
        if piece and p.piece_type != piece:
            continue
        name = chess.square_name(mv.from_square)
        if frm and not (name == frm or (len(frm) == 1 and name[0] == frm)):
            continue
        if to and chess.square_name(mv.to_square) != to:
            continue
        if cap not in (None, ""):
            if not board.is_capture(mv):
                continue
            if cap_t:
                taken = board.piece_at(mv.to_square)
                if (taken.piece_type if taken else chess.PAWN) != cap_t:
                    continue
        if mv.promotion and mv.promotion != chess.QUEEN:
            continue   # a described promotion is a queen
        if want_check or want_mate:
            b = board.copy(stack=False)
            b.push(mv)
            if want_mate and not b.is_checkmate():
                continue
            if want_check and not b.is_check():
                continue
        out.append(mv.uci())
    return out


DESCRIBE_KEYS = ("piece", "from", "to", "captures", "check", "mate")


def user_asked_for(board, uci: str, text: str) -> bool:
    """True when the user's message asks for this move: its coordinates, its
    SAN, a castling word for a castle, or words naming one of its squares or
    the moving (or taken) piece. The model may turn words into coordinates;
    it may not pick a move the user did not ask for."""
    import chess
    t = (text or "").lower()
    if not t:
        return False
    if move_in_text(uci, t):
        return True
    mv = chess.Move.from_uci(uci)
    if board.is_castling(mv):
        return bool(_ANY_CASTLE.search(t))
    try:
        if board.san(mv).lower().rstrip("+#") in t:
            return True
    except Exception:
        pass
    squares = re.findall(r"[a-h][1-8]", t)
    if uci[:2] in squares or uci[2:4] in squares:
        return True
    if _CHECK_WORDS.search(t):
        b = board.copy(stack=False)
        b.push(mv)
        if b.is_check():
            return True
    named = piece_words_in(t)
    piece = board.piece_at(mv.from_square)
    taken = board.piece_at(mv.to_square)
    return any(p is not None and p.piece_type in named for p in (piece, taken))


async def get_analysis() -> bool:
    """Analysis and comment after every move (v1.25.33, /chess). Default off
    since v1.25.66 (it needs Stockfish)."""
    from ..db.models import get_config
    v = await get_config(ANALYSIS_KEY, False)
    if isinstance(v, bool):
        return v
    return str(v).strip().strip('"').lower() not in ("false", "0", "no", "off", "")


async def get_advice() -> bool:
    """Advice before the user's move (v1.25.74, /chess). Default off."""
    from ..db.models import get_config
    v = await get_config(ADVICE_KEY, False)
    if isinstance(v, bool):
        return v
    return str(v).strip().strip('"').lower() in ("true", "1", "yes", "on")


def advice_line(board, best_uci: str, cp: int) -> tuple:
    """(the advice note for the user's next move, marks with the blue hint
    arrow). board is the position with the user to move; cp is for the user."""
    import chess
    if not best_uci:
        return "", {}
    mv = chess.Move.from_uci(best_uci)
    if mv not in board.legal_moves:
        return "", {}
    text = (f" Advice (on in this game): the engine's best move for the user now is "
            f"{lan(board, mv)} (evaluation for the user {_pawns(cp)}). Give it to the user "
            "as advice, with the threat it answers if there is one.")
    return text, {"hint": (mv.from_square, mv.to_square)}


def _truthy(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().strip('"').lower() in ("true", "1", "yes", "on", "ya")


async def game_advice(game: dict) -> bool:
    """Advice in this game (v1.25.75): what the user asked for this game,
    else the /chess default (chess.advice)."""
    v = (game or {}).get("advice")
    if v is not None:
        return bool(v)
    return await get_advice()


async def get_undo() -> bool:
    """Undo on request (v1.25.36, /chess). Default off."""
    from ..db.models import get_config
    v = await get_config(UNDO_KEY, False)
    if isinstance(v, bool):
        return v
    return str(v).strip().strip('"').lower() in ("true", "1", "yes", "on")


async def get_settings() -> tuple[str, int]:
    from ..db.models import get_config
    opp = await get_config(OPPONENT_KEY, "off")
    opp = opp.strip().lower() if isinstance(opp, str) else "off"
    if opp not in OPPONENTS:
        opp = "off"
    return opp, clamp_level(await get_config(LEVEL_KEY, LEVEL_DEFAULT))


# ── board picture ────────────────────────────────────────────────────────

_GLYPHS = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
           "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
_FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
)


# Piece pictures (v1.25.34, Riyo 28 Dec 2026): wK.png ... bP.png, 90 px with
# transparency. The text glyphs below are the fallback when a file is missing.
PIECES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chess_pieces")
_sprites: dict = {}


def _sprite(symbol: str, size: int):
    """The picture of a piece ('K', 'p', ...) at size px, or None."""
    key = (symbol, size)
    if key not in _sprites:
        name = ("w" if symbol.isupper() else "b") + symbol.upper()
        path = os.path.join(PIECES_DIR, f"{name}.png")
        img = None
        if os.path.isfile(path):
            try:
                from PIL import Image
                img = Image.open(path).convert("RGBA").resize((size, size), Image.LANCZOS)
            except Exception as e:
                logger.warning(f"chess piece {path} could not be read: {e}")
        _sprites[key] = img
    return _sprites[key]


def _font(size: int):
    from PIL import ImageFont
    for p in _FONT_PATHS:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size), True
            except Exception:
                continue
    return ImageFont.load_default(), False


# Badges for the user's move (v1.25.30): symbol and colour per engine label.
BADGES = {
    "best move": ("!", (46, 160, 67)),
    "good": ("\u2713", (120, 180, 80)),
    "inaccuracy": ("?!", (230, 180, 40)),
    "mistake": ("?", (235, 120, 40)),
    "blunder": ("??", (210, 50, 45)),
}


# Picture shape (v1.25.51-56, Riyo 29 Dec 2026): WhatsApp showed a square
# picture in a landscape bubble and cut the top and bottom off, even with its
# size sent. The picture is now landscape on every platform: the trays, trend
# and graph sit in a panel at the right of the board (_add_side_panel), at
# least WIDE_RATIO x its height. The square (_add_panels) stays for wide=False.
# _platform is the turn's platform, kept for a platform-specific shape.
WIDE_RATIO = 1.5
_platform: contextvars.ContextVar = contextvars.ContextVar("chess_platform", default="")


def _platform_of(conv) -> str:
    """The platform of this turn's chat ('telegram', 'whatsapp', ...), or ''."""
    try:
        inb = conv._inb() if conv is not None and hasattr(conv, "_inb") else None
    except Exception:
        inb = None
    return str(getattr(inb, "platform", "") or "").strip().lower()


def render_board(board, path: str, white_bottom: bool = True, marks: Optional[dict] = None,
                 wide: Optional[bool] = None) -> str:
    """Draw the position as a PNG at path (overwritten). The last move and a
    king in check are highlighted. Chess glyphs need a font that has them
    (DejaVu Sans); without one, pieces are drawn as lettered discs.

    marks (v1.25.30), the analysis drawn on the board:
      badge: (square, label) - the quality of the user's move, on its square
      arrow: (from_square, to_square) - the better move, green
      eval:  centipawns from White's side - the bar on the left"""
    import chess
    from PIL import Image, ImageDraw

    sq, margin = 64, 28
    size = sq * 8 + margin * 2
    img = Image.new("RGB", (size, size), (49, 46, 43))
    d = ImageDraw.Draw(img)
    light, dark = (240, 217, 181), (181, 136, 99)
    hl_light, hl_dark = (247, 236, 116), (218, 195, 74)
    check_col = (231, 76, 60)
    last = board.peek() if board.move_stack else None
    check_sq = board.king(board.turn) if board.is_check() else None
    piece_font, glyphs = _font(int(sq * 0.82))
    label_font, _ = _font(16)

    for rank in range(8):
        for file in range(8):
            square = chess.square(file, rank)
            col = file if white_bottom else 7 - file
            row = 7 - rank if white_bottom else rank
            x0, y0 = margin + col * sq, margin + row * sq
            is_light = (file + rank) % 2 == 1
            fill = light if is_light else dark
            if last and square in (last.from_square, last.to_square):
                fill = hl_light if is_light else hl_dark
            if check_sq is not None and square == check_sq:
                fill = check_col
            d.rectangle([x0, y0, x0 + sq - 1, y0 + sq - 1], fill=fill)
            piece = board.piece_at(square)
            if not piece:
                continue
            sym = piece.symbol()
            cx, cy = x0 + sq / 2, y0 + sq / 2
            sprite = _sprite(sym, sq)
            if sprite is not None:
                img.paste(sprite, (x0, y0), sprite)
            elif glyphs:
                # a filled glyph for both colours, outlined, reads best
                g = _GLYPHS[sym.lower()]
                white = piece.color == chess.WHITE
                d.text((cx, cy), g, font=piece_font, anchor="mm",
                       fill=(255, 255, 255) if white else (20, 20, 20),
                       stroke_width=2, stroke_fill=(20, 20, 20) if white else (230, 230, 230))
            else:
                r = sq * 0.36
                white = piece.color == chess.WHITE
                d.ellipse([cx - r, cy - r, cx + r, cy + r],
                          fill=(250, 250, 250) if white else (30, 30, 30),
                          outline=(0, 0, 0) if white else (220, 220, 220), width=2)
                d.text((cx, cy), sym.upper(), font=label_font, anchor="mm",
                       fill=(0, 0, 0) if white else (255, 255, 255))

    files = "abcdefgh" if white_bottom else "hgfedcba"
    for i in range(8):
        x = margin + i * sq + sq / 2
        d.text((x, margin / 2), files[i], font=label_font, anchor="mm", fill=(200, 200, 200))
        d.text((x, size - margin / 2), files[i], font=label_font, anchor="mm", fill=(200, 200, 200))
        rank_label = str(8 - i) if white_bottom else str(i + 1)
        y = margin + i * sq + sq / 2
        d.text((margin / 2, y), rank_label, font=label_font, anchor="mm", fill=(200, 200, 200))
        d.text((size - margin / 2, y), rank_label, font=label_font, anchor="mm", fill=(200, 200, 200))
    if wide is None:
        wide = True   # one layout on every platform (v1.25.56)
    if marks:
        # the landscape picture has no evaluation bar: the graph at the
        # right shows the same, and the number sits under it (v1.25.58)
        img = _draw_marks(img, marks, white_bottom, sq, margin, bar=not wide)
    if wide:
        img = _add_side_panel(img, board, white_bottom, marks or {}, margin, sq)
    else:
        img = _square(_add_panels(img, board, white_bottom, marks or {}, margin, sq))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img.save(path, "PNG")
    return path


def _add_side_panel(img, board, white_bottom: bool, marks: dict, margin: int, sq: int):
    """Landscape picture (v1.25.55, Riyo 29 Dec 2026): the board as drawn,
    with a panel at its right: the pieces the opponent took and the lead at
    the top, the trend and the evaluation graph in the middle, the pieces the
    user took and the lead at the bottom. Padded with the background to at
    least WIDE_RATIO x its height, so a bubble that crops a little at either
    side loses only background."""
    import chess
    from PIL import Image, ImageDraw, ImageFilter

    pad = 14
    side = 36           # background at the left and right, for a bubble that crops the sides
    panel_w = 230
    h = img.height + pad * 2
    gap = 22            # between the rank numbers and the panel (v1.25.60)
    content_w = img.width + gap + panel_w
    w = max(content_w + side * 2, round(h * WIDE_RATIO))
    out = Image.new("RGB", (w, h), (49, 46, 43))
    x_off = (w - content_w) // 2
    out.paste(img, (x_off, pad))
    d = ImageDraw.Draw(out)
    font, _ = _font(15)
    px0 = x_off + img.width + gap                  # the panel's left edge
    small = 22
    step = small * 0.72
    per_row = max(1, int((panel_w - 50) // step))
    caps = captured(board)
    lead = material_lead(board)
    bottom = chess.WHITE if white_bottom else chess.BLACK
    top_y = pad + margin + 4                       # level with rank 8
    low_y = pad + margin + sq * 8 - 4              # level with rank 1

    def tray(who, y, upward):
        """Rows of the taken pieces, growing away from the board's edge (down
        at the top, up at the bottom); the lead after the last row."""
        pieces = caps[who]
        rows = [pieces[i:i + per_row] for i in range(0, len(pieces), per_row)] or [[]]
        n = len(rows)
        x, ry = px0, y
        for r, row in enumerate(rows):
            ry = y + r * (small + 2) if not upward else y - (n - 1 - r) * (small + 2)
            x = px0
            for t in row:
                sym = chess.piece_symbol(t)
                sym = sym if who == chess.WHITE else sym.upper()   # the taken piece's colour
                sp = _sprite(sym, small)
                pos = (int(x), int(ry - small / 2))
                if sp is not None:
                    if sym.islower():
                        # a dark piece on the dark background: a thin light edge
                        edge = sp.getchannel("A").filter(ImageFilter.MaxFilter(3))
                        out.paste((170, 170, 170), pos, edge)
                    out.paste(sp, pos, sp)
                else:
                    d.text((x + small / 2, ry), sym, font=font, anchor="mm", fill=(220, 220, 220))
                x += step
        side_lead = lead if who == chess.WHITE else -lead
        if side_lead > 0:
            d.text((x + 8, ry), f"+{side_lead}", font=font, anchor="lm", fill=(255, 255, 255))

    tray(not bottom, top_y + small / 2, upward=False)
    tray(bottom, low_y - small / 2, upward=True)

    # the graph filling the panel between the two trays (room for two rows
    # of taken pieces at each end; v1.25.56), the trend under it (v1.25.58);
    # before a trend, the evaluation now from the user's side
    hist = marks.get("history") or []
    trend = marks.get("trend")
    tray_room = (small + 2) * 2 + 16
    g_top = pad + margin + tray_room
    g_bot = pad + margin + sq * 8 - tray_room - 30
    if trend:
        txt, col = trend
        d.text((px0, g_bot + 16), txt, font=font, anchor="lm", fill=col)
    elif marks.get("eval") is not None:
        ev = marks["eval"] if white_bottom else -marks["eval"]
        txt = _pawns(ev).replace("winning: mate in ", "M").replace("losing: mate in ", "-M")
        d.text((px0, g_bot + 16), txt, font=font, anchor="lm", fill=(200, 200, 200))
    # before two evaluations (or without analysis) the graph is drawn flat:
    # the box and a straight line at 0 (v1.25.57, Riyo 29 Dec 2026)
    _draw_graph(d, hist if len(hist) >= 2 else [0, 0], px0, g_top, panel_w - 10, g_bot - g_top)
    return out


def _square(img, wide: bool = False):
    """Pad the picture to a square (v1.25.46): chat apps crop a tall picture
    in the message bubble (the board's bottom rows or the graph went
    missing); a square is shown whole on Telegram.

    wide (v1.25.51, Riyo 29 Dec 2026): WhatsApp shows a square picture in a
    landscape bubble and cut the top and bottom off (file letters, rank 1,
    the graph). With wide the picture is padded
    further left and right to WIDE_RATIO x its height, so only background
    is lost there."""
    from PIL import Image
    side = max(img.width, img.height)
    width = max(img.width, round(side * WIDE_RATIO)) if wide else side
    if (img.width, img.height) == (width, side):
        return img
    out = Image.new("RGB", (width, side), (49, 46, 43))
    out.paste(img, ((width - img.width) // 2, (side - img.height) // 2))
    return out


# ── captured pieces, trend and evaluation graph (v1.25.43, Riyo 28 Dec 2026) ──
_START_COUNT = {1: 8, 2: 2, 3: 2, 4: 2, 5: 1}
_VALUE = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9}


def captured(board) -> dict:
    """{chess.WHITE: [piece types White took], chess.BLACK: [...]} from the
    material missing on the board (a promoted piece counts as a pawn gone)."""
    import chess
    out = {}
    for taker in (chess.WHITE, chess.BLACK):
        victim = not taker
        promoted = max(0, sum(max(0, len(board.pieces(t, victim)) - _START_COUNT[t])
                              for t in (2, 3, 4, 5)))
        taken = []
        for t in (5, 4, 3, 2, 1):
            have = len(board.pieces(t, victim))
            if t == 1:
                gone = max(0, _START_COUNT[1] - have - promoted)
            else:
                gone = max(0, _START_COUNT[t] - have)
            taken += [t] * gone
        out[taker] = taken
    return out


def material_lead(board) -> int:
    """Material of White minus Black, in pawns."""
    import chess
    total = 0
    for t, v in _VALUE.items():
        total += v * (len(board.pieces(t, chess.WHITE)) - len(board.pieces(t, chess.BLACK)))
    return total


def _add_panels(img, board, white_bottom: bool, marks: dict, margin: int, sq: int):
    """A strip above and below the board with the pieces each side took (the
    side at the bottom is the user) and the material lead; under it the
    trend since the user's last turn and the evaluation graph (user's side up)."""
    import chess
    from PIL import Image, ImageDraw

    strip = 34
    hist = marks.get("history") or []
    graph_h = 84 if len(hist) >= 2 else 0
    w = img.width
    out = Image.new("RGB", (w, img.height + strip * 2 + graph_h), (49, 46, 43))
    out.paste(img, (0, strip))
    d = ImageDraw.Draw(out)
    board_x0 = w - (margin * 2 + sq * 8) + margin   # the board, right of the bar
    font, _ = _font(15)
    small = 22
    caps = captured(board)
    lead = material_lead(board)
    bottom = chess.WHITE if white_bottom else chess.BLACK
    for side, y in ((not bottom, strip / 2), (bottom, strip + img.height + strip / 2)):
        x = board_x0 + 4
        for t in caps[side]:
            sym = chess.piece_symbol(t)
            sym = sym if side == chess.WHITE else sym.upper()   # the taken piece's colour
            sp = _sprite(sym, small)
            if sp is not None:
                pos = (int(x), int(y - small / 2))
                if sym.islower():
                    # a dark piece on the dark background: a thin light edge
                    from PIL import ImageFilter
                    edge = sp.getchannel("A").filter(ImageFilter.MaxFilter(3))
                    out.paste((170, 170, 170), pos, edge)
                out.paste(sp, pos, sp)
            else:
                d.text((x + small / 2, y), sym, font=font, anchor="mm", fill=(220, 220, 220))
            x += small * 0.72
        side_lead = lead if side == chess.WHITE else -lead
        if side_lead > 0:
            d.text((x + 8, y), f"+{side_lead}", font=font, anchor="lm", fill=(255, 255, 255))
    # trend since the user's last turn, at the right of the user's strip
    trend = marks.get("trend")
    if trend:
        txt, col = trend
        d.text((w - margin, strip + img.height + strip / 2), txt, font=font, anchor="rm", fill=col)
    if graph_h:
        _draw_graph(d, hist, board_x0, strip * 2 + img.height + 6, sq * 8, graph_h - 12)
    return out


def _draw_graph(d, hist: list, x0: float, y0: float, width: float, height: float) -> None:
    """Evaluation per user turn, from the user's side: up = better for the
    user. Green above the zero line, red below."""
    import math
    d.rectangle([x0, y0, x0 + width, y0 + height], fill=(38, 36, 33))
    mid = y0 + height / 2
    n = len(hist)
    pts = []
    for i, cp in enumerate(hist):
        v = math.tanh(max(-3000, min(3000, cp)) / 250)   # -1..1, 2.5 pawns ~ 3/4 of the way
        x = x0 + (width * i / (n - 1) if n > 1 else 0)
        pts.append((x, mid - v * (height / 2 - 2)))
    for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
        poly = [(xa, mid), (xa, ya), (xb, yb), (xb, mid)]
        up = (ya + yb) / 2 < mid
        d.polygon(poly, fill=(46, 125, 60) if up else (150, 50, 45))
    d.line([(x0, mid), (x0 + width, mid)], fill=(120, 120, 120), width=1)
    d.line(pts, fill=(235, 235, 235), width=2)


def _draw_marks(img, marks: dict, white_bottom: bool, sq: int, margin: int,
                bar: bool = True):
    import chess
    import math
    from PIL import Image, ImageDraw

    def center(square):
        f, r = chess.square_file(square), chess.square_rank(square)
        col = f if white_bottom else 7 - f
        row = 7 - r if white_bottom else r
        return margin + col * sq + sq / 2, margin + row * sq + sq / 2

    # the better move (green) and the advised next move (blue, v1.25.74):
    # see-through arrows over the pieces
    for key, col in (("arrow", (21, 120, 27, 170)), ("hint", (30, 100, 210, 170))):
        arrow = marks.get(key)
        if not arrow:
            continue
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        (x0, y0), (x1, y1) = center(arrow[0]), center(arrow[1])
        ang = math.atan2(y1 - y0, x1 - x0)
        head = sq * 0.42
        bx, by = x1 - head * 0.8 * math.cos(ang), y1 - head * 0.8 * math.sin(ang)
        ld.line([(x0, y0), (bx, by)], fill=col, width=int(sq * 0.18))
        left = (x1 - head * math.cos(ang - 0.5), y1 - head * math.sin(ang - 0.5))
        right = (x1 - head * math.cos(ang + 0.5), y1 - head * math.sin(ang + 0.5))
        ld.polygon([(x1, y1), left, right], fill=col)
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")

    # ideas the comment names (v1.25.31): orange arrows, red rings on targets
    ideas = marks.get("ideas") or []
    rings = marks.get("rings") or []
    if ideas or rings:
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        for a, b in ideas:
            (x0, y0), (x1, y1) = center(a), center(b)
            ang = math.atan2(y1 - y0, x1 - x0)
            # the tip stops short of the centre, so a ring on the target stays clear
            x1, y1 = x1 - sq * 0.22 * math.cos(ang), y1 - sq * 0.22 * math.sin(ang)
            head = sq * 0.5
            bx, by = x1 - head * 0.85 * math.cos(ang), y1 - head * 0.85 * math.sin(ang)
            col = (235, 130, 20, 190)
            ld.line([(x0, y0), (bx, by)], fill=col, width=int(sq * 0.15))
            ld.polygon([(x1, y1),
                        (x1 - head * math.cos(ang - 0.55), y1 - head * math.sin(ang - 0.55)),
                        (x1 - head * math.cos(ang + 0.55), y1 - head * math.sin(ang + 0.55))], fill=col)
        for sqr in rings:
            cx, cy = center(sqr)
            r = sq * 0.44
            ld.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(210, 40, 40, 220), width=5)
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")

    d = ImageDraw.Draw(img)
    # the user's move: a badge in the corner of its square
    badge = marks.get("badge")
    if badge and badge[1] in BADGES:
        sym, col = BADGES[badge[1]]
        cx, cy = center(badge[0])
        bx, by, r = cx + sq / 2 - 12, cy - sq / 2 + 12, 11
        d.ellipse([bx - r, by - r, bx + r, by + r], fill=col, outline=(255, 255, 255), width=2)
        f, _ = _font(13 if len(sym) > 1 else 15)
        d.text((bx, by), sym, font=f, anchor="mm", fill=(255, 255, 255))

    # evaluation bar on the left, the user's side at the bottom
    ev = marks.get("eval")
    if ev is None or not bar:
        return img
    bar_w = 22
    out = Image.new("RGB", (img.width + bar_w + 6, img.height), (49, 46, 43))
    out.paste(img, (bar_w + 6, 0))
    d = ImageDraw.Draw(out)
    top, h = margin, sq * 8
    white_share = 1 / (1 + math.exp(-max(-2000, min(2000, ev)) / 400))
    split = h * (1 - white_share) if white_bottom else h * white_share
    upper, lower = ((40, 40, 40), (245, 245, 245)) if white_bottom else ((245, 245, 245), (40, 40, 40))
    d.rectangle([4, top, 4 + bar_w, top + split], fill=upper)
    d.rectangle([4, top + split, 4 + bar_w, top + h], fill=lower)
    f, _ = _font(10)
    txt = _pawns(ev).replace("winning: mate in ", "M").replace("losing: mate in ", "-M")
    d.text((4 + bar_w / 2, margin / 2), txt, font=f, anchor="mm", fill=(220, 220, 220))
    return out


# ── Stockfish ────────────────────────────────────────────────────────────

# Engine resources (v1.25.43, Riyo 28 Dec 2026), install defaults measured on
# Stockfish 16: depth 18 is about 0.5 s per evaluation on one thread.
JUDGE_DEPTH_KEY, THREADS_KEY, HASH_KEY, MAX_TIME_KEY = (
    "chess.judge_depth", "chess.threads", "chess.hash_mb", "chess.max_time")
JUDGE_DEPTH_DEFAULT, HASH_DEFAULT, MAX_TIME_DEFAULT = 18, 128, 3.0


def auto_threads() -> int:
    """Half the CPU cores, at most 4: the rest stays for Syne, the database
    and Ollama."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def _num(v, default, lo, hi, cast=int):
    try:
        n = cast(float(str(v).strip().strip('"')))
    except Exception:
        return default
    return max(lo, min(hi, n))


async def get_engine_settings() -> dict:
    """judge_depth 8-30 (18), threads 0 = auto or 1-64, hash_mb 16-4096 (128),
    max_time 0.5-30 s (3) for level 20."""
    from ..db.models import get_config
    threads = _num(await get_config(THREADS_KEY, 0), 0, 0, 64)
    return {
        "judge_depth": _num(await get_config(JUDGE_DEPTH_KEY, JUDGE_DEPTH_DEFAULT),
                            JUDGE_DEPTH_DEFAULT, 8, 30),
        "threads": threads or auto_threads(),
        "hash_mb": _num(await get_config(HASH_KEY, HASH_DEFAULT), HASH_DEFAULT, 16, 4096),
        "max_time": _num(await get_config(MAX_TIME_KEY, MAX_TIME_DEFAULT), MAX_TIME_DEFAULT,
                         0.5, 30.0, float),
    }


async def _engine_settings_safe() -> dict:
    try:
        return await get_engine_settings()
    except Exception as e:
        logger.warning(f"chess engine settings unreadable, using defaults: {e}")
        return {"judge_depth": JUDGE_DEPTH_DEFAULT, "threads": auto_threads(),
                "hash_mb": HASH_DEFAULT, "max_time": MAX_TIME_DEFAULT}


def move_time(level: int, settings: dict) -> float:
    """1 s for the Elo levels (their calibration); max_time for level 20."""
    return settings.get("max_time", MAX_TIME_DEFAULT) if level_elo(level) is None else MOVE_TIME


async def _apply_resources(engine, settings: dict) -> None:
    await _configure(engine, {"Threads": settings["threads"], "Hash": settings["hash_mb"]})

async def engine_move(board, level: int) -> str:
    """Stockfish's move as UCI. Raises when the binary is missing or fails."""
    import chess.engine
    path = stockfish_path()
    if not path:
        raise RuntimeError(f"Stockfish is not installed on the server ({INSTALL_HINT})")
    settings = await _engine_settings_safe()
    transport, engine = await chess.engine.popen_uci(path)
    try:
        await _apply_resources(engine, settings)
        await _configure(engine, strength_options(level))
        result = await engine.play(board, chess.engine.Limit(time=move_time(level, settings)))
        return result.move.uci()
    finally:
        try:
            await engine.quit()
        except Exception:
            transport.close()


async def engine_analyse(board, depth: Optional[int] = None, lines: int = 3) -> list:
    """[(score text, best line in SAN)] for the position, best first."""
    import chess.engine
    path = stockfish_path()
    if not path:
        raise RuntimeError(f"Stockfish is not installed on the server ({INSTALL_HINT})")
    settings = await _engine_settings_safe()
    depth = depth or settings["judge_depth"]
    transport, engine = await chess.engine.popen_uci(path)
    try:
        await _apply_resources(engine, settings)
        infos = await engine.analyse(board, chess.engine.Limit(depth=depth), multipv=lines)
    finally:
        try:
            await engine.quit()
        except Exception:
            transport.close()
    out = []
    for info in infos if isinstance(infos, list) else [infos]:
        score = info.get("score")
        pv = info.get("pv") or []
        out.append((_score_text(score), board.variation_san(pv[:8]) if pv else ""))
    return out


class EngineSession:
    """One Stockfish process for all the work of one move: judging the
    user's move at full strength and playing Syne's move at its level."""

    def __init__(self, path: str):
        self.path = path
        self.engine = None
        self.transport = None
        self._strength = "unset"
        self.settings = {"judge_depth": JUDGE_DEPTH_DEFAULT, "threads": 1,
                         "hash_mb": HASH_DEFAULT, "max_time": MAX_TIME_DEFAULT}

    async def __aenter__(self):
        import chess.engine
        self.settings = await _engine_settings_safe()
        self.transport, self.engine = await chess.engine.popen_uci(self.path)
        await _apply_resources(self.engine, self.settings)
        return self

    async def __aexit__(self, *exc):
        try:
            await self.engine.quit()
        except Exception:
            if self.transport:
                self.transport.close()

    async def _set_strength(self, level: Optional[int]) -> None:
        """level None = full strength (judging moves)."""
        key = None if level is None else level_elo(level)
        if self._strength != key:
            await _configure(self.engine, strength_options(level))
            self._strength = key

    async def evaluate(self, board) -> tuple:
        """(centipawns for the side to move, best move UCI). Mate counts as
        +-100000 minus the distance."""
        import chess.engine
        await self._set_strength(None)
        info = await self.engine.analyse(board, chess.engine.Limit(depth=self.settings["judge_depth"]))
        score = info["score"].pov(board.turn).score(mate_score=100000)
        pv = info.get("pv") or []
        return score, (pv[0].uci() if pv else "")

    async def play(self, board, level: int) -> str:
        import chess.engine
        await self._set_strength(level)
        result = await self.engine.play(board, chess.engine.Limit(time=move_time(level, self.settings)))
        return result.move.uci()


def open_engine() -> Optional[EngineSession]:
    """An engine session, or None when Stockfish is not installed."""
    path = stockfish_path()
    return EngineSession(path) if path else None


def classify(loss: int, was_best: bool) -> str:
    """The user's move by the centipawns it lost against the best move."""
    if was_best or loss <= 10:
        return "best move"
    if loss <= 50:
        return "good"
    if loss <= 100:
        return "inaccuracy"
    if loss <= 250:
        return "mistake"
    return "blunder"


def _pawns(cp: int) -> str:
    if abs(cp) >= 90000:
        n = 100000 - abs(cp)
        return f"{'winning' if cp > 0 else 'losing'}: mate in {max(1, n)}"
    return f"{cp / 100:+.2f}"


MATE_CLIP = 2000   # centipawns: a mate counts as 20 pawns when scores are subtracted


def _clip(cp: int) -> int:
    """Mate scores (+-100000) capped so a difference between two scores stays in pawns."""
    return max(-MATE_CLIP, min(MATE_CLIP, cp))


def judge(board_before, mv, before: tuple, after_cp_for_user: int) -> tuple:
    """(one line on the user's move: quality, evaluation, the better move when
    it lost something; marks for the board picture)."""
    import chess
    best_cp, best_uci = before
    loss = max(0, _clip(best_cp) - _clip(after_cp_for_user))
    label = classify(loss, mv.uci() == best_uci)
    line = (f"Engine on the user's move {lan(board_before, mv)}: {label} (evaluation for the user "
            f"{_pawns(after_cp_for_user)}, loss {loss / 100:.2f} pawns)")
    marks = {"badge": (mv.to_square, label)}
    if label not in ("best move", "good") and best_uci:
        bm = chess.Move.from_uci(best_uci)
        line += f"; better was {lan(board_before, bm)}"
        marks["arrow"] = (bm.from_square, bm.to_square)
    return line + ".", marks


def judge_text(board_before, mv, before: tuple, after_cp_for_user: int) -> str:
    return judge(board_before, mv, before, after_cp_for_user)[0]


# marks waiting for the next picture of a chat (model mode draws after its reply)
_marks: dict = {}
# marks of the last picture per chat: annotate draws the ideas over them
_shown: dict = {}

_SQ_RE = re.compile(r"^[a-h][1-8]$")
_ARROW_RE = re.compile(r"^([a-h][1-8])\s*[-x ]?\s*([a-h][1-8])$")
IDEA_LIMIT = 6


def _score_text(score) -> str:
    if score is None:
        return "?"
    w = score.white()
    if w.is_mate():
        m = w.mate()
        return f"mate in {abs(m)} for {'White' if m > 0 else 'Black'}"
    cp = w.score() or 0
    return f"{cp / 100:+.2f} (from White's side)"


# ── storage ──────────────────────────────────────────────────────────────

async def load_game(session_id) -> Optional[dict]:
    from ..db.connection import get_connection
    async with get_connection() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM chess_games WHERE session_id = $1 AND status = 'active'",
            int(session_id))
    return dict(row) if row else None


async def save_game(game: dict) -> None:
    from ..db.connection import get_connection
    async with get_connection() as conn:
        await conn.execute(
            "UPDATE chess_games SET moves = $2, players = $3::jsonb, status = $4, "
            "result = $5, reason = $6, undos = $7, evals = $8::jsonb, draw_offer = $9, advice = $10, "
            "updated_at = NOW() WHERE id = $1",
            game["id"], game["moves"], json.dumps(_players(game)), game["status"],
            game.get("result"), game.get("reason"), int(game.get("undos") or 0),
            json.dumps(evals_of(game)), game.get("draw_offer"), game.get("advice"))


def evals_of(game: dict) -> list:
    """[[ply, centipawns from White's side], ...]: the evaluation at each of
    the user's turns (v1.25.43)."""
    e = game.get("evals") or []
    if isinstance(e, str):
        try:
            e = json.loads(e)
        except Exception:
            e = []
    return [list(x) for x in e if isinstance(x, (list, tuple)) and len(x) == 2]


def record_eval(game: dict, ply: int, cp_white: int) -> None:
    e = [x for x in evals_of(game) if x[0] < ply]
    e.append([ply, int(cp_white)])
    game["evals"] = e


def trim_evals(game: dict, ply: int) -> None:
    """Drop evaluations after ply (undo)."""
    game["evals"] = [x for x in evals_of(game) if x[0] <= ply]


TREND_FLAT = 15   # centipawns: less is 'about the same'


def user_cps(game: dict) -> list:
    sign = 1 if game["human_color"] == "white" else -1
    return [sign * cp for _, cp in evals_of(game)]


def trend(game: dict) -> Optional[tuple]:
    """(text for the note, (picture text, colour)) for the change since the
    user's previous turn, or None before the second evaluation."""
    cps = user_cps(game)
    if len(cps) < 2:
        return None
    delta = _clip(cps[-1]) - _clip(cps[-2])
    if abs(delta) < TREND_FLAT:
        return ("about the same as at the user's previous turn",
                (_pawns(cps[-1]), (180, 180, 180)))   # grey, no sign of change (v1.25.59)
    if delta > 0:
        return (f"improved by {min(delta, 9999) / 100:.2f} since the user's previous turn",
                (f"\u25b2 {min(delta, 9999) / 100:.2f}  {_pawns(cps[-1])}", (110, 200, 120)))
    return (f"worse by {min(-delta, 9999) / 100:.2f} since the user's previous turn",
            (f"\u25bc {min(-delta, 9999) / 100:.2f}  {_pawns(cps[-1])}", (230, 110, 100)))


def eval_summary(game: dict) -> str:
    """Highs, lows and the biggest swing of the game for the user."""
    ev = evals_of(game)
    cps = user_cps(game)
    if len(cps) < 2:
        return ""
    move_no = lambda ply: ply // 2 + 1
    hi = max(range(len(cps)), key=lambda i: cps[i])
    lo = min(range(len(cps)), key=lambda i: cps[i])
    drops = [(_clip(cps[i]) - _clip(cps[i + 1]), i + 1) for i in range(len(cps) - 1)]
    drop, at = max(drops)
    text = (f"Evaluation for the user over the game: best {_pawns(cps[hi])} at move "
            f"{move_no(ev[hi][0])}, worst {_pawns(cps[lo])} at move {move_no(ev[lo][0])}")
    if drop >= 100:
        text += f"; the biggest drop, {min(drop, 9999) / 100:.2f}, came at move {move_no(ev[at][0])}"
    return text + "."


# Syne resigns and offers draws like a player (v1.25.71, Riyo 31 Dec 2026),
# against every opponent, as part of the analysis: with analysis on, Stockfish
# at full strength judges with the material left; with analysis off (or no
# Stockfish) only the material left of an ending decides. Evaluations are
# Syne's, taken at its turns.
RESIGN_CP = 600          # lost: -6 pawns or worse (a mate counts only in one move) ...
RESIGN_TURNS = 3         # ... at three of its turns in a row
BARE_KING_CP = 400       # a bare king against a queen or rook: lost at once (Stockfish
                         # without tablebases rates king and rook v king only about +5)
DRAW_CP = 25             # level: within a quarter pawn ...
DRAW_TURNS = 6           # ... at six of its turns in a row ...
DRAW_FROM_PLY = 60       # ... from move 30 on
DRAW_MATERIAL_CP = 150   # pawnless material that does not win, when Stockfish agrees
DRAW_GAP = 20            # plies between two offers of Syne
ACCEPT_WORSE_CP = 100    # Syne takes the user's offer when it stands this much worse
ACCEPT_LEVEL_CP = 50     # ... or when the game is level after move 10
PIECE_VALUE = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9}   # chess.PAWN .. chess.QUEEN


def _sides(board) -> dict:
    import chess
    return {c: sorted(p.piece_type for p in board.piece_map().values()
                      if p.color == c and p.piece_type != chess.KING)
            for c in (chess.WHITE, chess.BLACK)}


def knights_v_bare_king(board) -> bool:
    """Two knights against a bare king: no forced mate. With the endings
    outcome() already ends (insufficient material), the only certain draw
    without an engine, so the only one the path without analysis uses."""
    import chess
    side = _sides(board)
    for strong, weak in ((chess.WHITE, chess.BLACK), (chess.BLACK, chess.WHITE)):
        if side[strong] == [chess.KNIGHT, chess.KNIGHT] and not side[weak]:
            return True
    return False


def drawn_material(board) -> bool:
    """Pawnless material the stronger side cannot normally force a win with:
    an edge smaller than a rook (rook against a minor piece, rook and minor
    piece against a rook, equal pieces) or two knights against a bare king.
    Usually, not always (queen against bishop and knight is mostly won):
    used only with analysis, where Stockfish must agree."""
    import chess
    if board.pieces(chess.PAWN, chess.WHITE) or board.pieces(chess.PAWN, chess.BLACK):
        return False
    if knights_v_bare_king(board):
        return True
    side = _sides(board)
    value = {c: sum(PIECE_VALUE[t] for t in side[c]) for c in side}
    return abs(value[chess.WHITE] - value[chess.BLACK]) < 4


def syne_history(game: dict, ply: int) -> list:
    """Syne's side of the stored evaluations before ply."""
    sign = -1 if game["human_color"] == "white" else 1
    return [sign * cp for p, cp in evals_of(game) if p < ply]


MATED_NEXT = -(100000 - 1)   # Syne to move and mated in one whatever it plays


def bare_king_lost(board, syne_white: bool) -> bool:
    """Syne has its king alone and the user a queen or a rook that the king
    cannot take now: a won mate. Needs no engine."""
    import chess
    syne = chess.WHITE if syne_white else chess.BLACK
    if any(p.color == syne and p.piece_type != chess.KING for p in board.piece_map().values()):
        return False
    heavy = board.pieces(chess.QUEEN, not syne) | board.pieces(chess.ROOK, not syne)
    if board.turn == syne:
        takes = {m.to_square for m in board.legal_moves}
        heavy = [q for q in heavy if q not in takes]
    return bool(heavy)


def _lost(v: int) -> bool:
    """A lost turn: -6 pawns or worse. A longer mate does not count, the
    user may not see it; mate in one does (resign_reason)."""
    return -90000 < v <= -RESIGN_CP


def resign_reason(game: dict, board, syne_cp: Optional[int]) -> str:
    """Why Syne resigns at its turn now, or '' to play on. syne_cp None:
    no evaluation (analysis off or no Stockfish), the material decides."""
    syne_white = game["human_color"] != "white"
    if syne_cp is None:
        return ("only its king is left against the user's queen or rook"
                if bare_king_lost(board, syne_white) else "")
    if syne_cp <= MATED_NEXT:
        return "the user mates next move whatever it plays"
    if bare_king_lost(board, syne_white) and syne_cp <= -BARE_KING_CP:
        return "only its king is left against the user's queen or rook"
    ply = len(board.move_stack)
    vals = syne_history(game, ply)[-(RESIGN_TURNS - 1):] + [syne_cp]
    if len(vals) == RESIGN_TURNS and all(_lost(v) for v in vals):
        return (f"its position is lost, {RESIGN_CP // 100} pawns or more behind for "
                f"{RESIGN_TURNS} turns in a row")
    return ""


def draw_offer_reason(game: dict, board, syne_cp: Optional[int]) -> str:
    """Why Syne offers a draw now, or '' for no offer. syne_cp None: no
    evaluation, only a certain draw (two knights against a bare king)."""
    ply = len(board.move_stack)
    last = game.get("draw_offer")
    if last is not None and ply - last < DRAW_GAP:
        return ""
    if syne_cp is None:
        return "two knights cannot force mate" if knights_v_bare_king(board) else ""
    if abs(syne_cp) >= 90000:
        return ""
    if drawn_material(board) and abs(syne_cp) <= DRAW_MATERIAL_CP:
        return "the material left does not win"
    if ply < DRAW_FROM_PLY:
        return ""
    vals = syne_history(game, ply)[-(DRAW_TURNS - 1):] + [syne_cp]
    if len(vals) == DRAW_TURNS and all(abs(v) <= DRAW_CP for v in vals):
        return f"the game has stayed level for {DRAW_TURNS} moves"
    return ""


def accept_reason(board, syne_cp: Optional[int]) -> str:
    """Why Syne takes the user's draw offer, or '' to decline. syne_cp None:
    no evaluation, only a certain draw (two knights against a bare king)."""
    if syne_cp is None:
        return "two knights cannot force mate" if knights_v_bare_king(board) else ""
    if syne_cp <= -ACCEPT_WORSE_CP:
        return "Syne stands worse"
    if drawn_material(board) and abs(syne_cp) <= DRAW_MATERIAL_CP:
        return "the material left does not win"
    if abs(syne_cp) <= ACCEPT_LEVEL_CP and len(board.move_stack) >= 20:
        return "the position is level"
    return ""


async def new_game(session_id, human_color: str, opponent: str, level: int) -> dict:
    from ..db.connection import get_connection
    async with get_connection() as conn:
        row = await conn.fetchrow(
            "INSERT INTO chess_games (session_id, human_color, opponent, level) "
            "VALUES ($1, $2, $3, $4) RETURNING *",
            int(session_id), human_color, opponent, level)
    return dict(row)


def _players(game: dict) -> list:
    p = game.get("players") or []
    if isinstance(p, str):
        try:
            p = json.loads(p)
        except Exception:
            p = []
    return list(p)


def board_of(game: dict):
    import chess
    b = chess.Board()
    for u in (game.get("moves") or "").split():
        b.push(chess.Move.from_uci(u))
    return b


def pgn_of(game: dict, board=None) -> str:
    import chess.pgn
    board = board or board_of(game)
    g = chess.pgn.Game.from_board(board)
    human = "Players" if _players(game) else "Player"
    # v1.25.70 (Riyo, 31 Dec 2026): Maia and its Elo, and the date the game began
    if game["opponent"] == "stockfish":
        syne = f"Syne (Stockfish level {level_label(game['level'])})"
    elif game["opponent"] == "maia":
        syne = f"Syne (Maia {maia_label(game['level'])})"
    else:
        syne = f"Syne ({game.get('model_label') or 'chat model'})"
    g.headers["White"] = human if game["human_color"] == "white" else syne
    g.headers["Black"] = syne if game["human_color"] == "white" else human
    g.headers["Event"] = "Syne chess"
    began = game.get("created_at")
    if isinstance(began, datetime):
        g.headers["Date"] = began.astimezone().strftime("%Y.%m.%d")
    if game.get("result"):
        g.headers["Result"] = game["result"]
    if game.get("undos"):
        g.headers["Undos"] = str(game["undos"])
    return str(g)


def _outcome(board) -> Optional[tuple]:
    """(result, reason) when the game is over, else None."""
    o = board.outcome(claim_draw=True)
    if o is None:
        return None
    reasons = {
        "CHECKMATE": "checkmate", "STALEMATE": "stalemate",
        "INSUFFICIENT_MATERIAL": "insufficient material",
        "SEVENTYFIVE_MOVES": "75-move rule", "FIVEFOLD_REPETITION": "fivefold repetition",
        "FIFTY_MOVES": "50-move rule", "THREEFOLD_REPETITION": "threefold repetition",
    }
    return o.result(), reasons.get(o.termination.name, o.termination.name.lower())


def _illegal_reason(board, uci: str) -> str:
    import chess
    try:
        mv = chess.Move.from_uci(uci)
    except ValueError:
        return f"'{uci}' is not a move in coordinates (example: e2e4)"
    piece = board.piece_at(mv.from_square)
    side = "White" if board.turn == chess.WHITE else "Black"
    if piece is None:
        return f"there is no piece on {uci[:2]}"
    if piece.color != board.turn:
        return f"the piece on {uci[:2]} is not {side}'s"
    if board.is_pseudo_legal(mv) and not board.is_legal(mv):
        return "it leaves your king in check" if not board.is_check() else "your king is in check: that move does not get it out"
    if piece.piece_type == chess.PAWN and chess.square_rank(mv.to_square) in (0, 7) and not mv.promotion:
        return "a pawn reaching the last rank needs a promotion piece (e7e8q)"
    return f"the {chess.piece_name(piece.piece_type)} on {uci[:2]} cannot move to {uci[2:4]}"


class ChessAbility(Ability):
    name = "chess"
    description = "Play chess with the user (you play through Stockfish, Maia or yourself) and analyse games"
    version = "1.0"
    # anyone may play (r); no consent prompt (no x)
    permission = 0o444
    # the games live in the server's database
    server_only = True

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "chess",
                "description": (
                    "Chess with the user, one board per chat. move takes coordinates "
                    "(e2e4, e7e8q), SAN (Nf3, exd5) or castling ('O-O', 'O-O-O', 'castle'); "
                    "turn the user's words into one of these. action=start begins a game; action=restart ends the "
                    "running game without a result and starts a new one; action=move plays "
                    "the USER's move, only one the user asked for in their message; action=reply plays "
                    "YOUR move when you are the opponent (model mode), picked from the legal moves "
                    "the tool listed; action=status shows the board; action=resign ends the game "
                    "for the user; action=undo takes back the user's last move (and your reply), "
                    "only when the user asks; action=annotate draws the ideas of your comment (arrows, ringed "
                    "squares) on this turn's board picture; action=draw is the user's draw offer (the tool answers it); "
                    "action=accept_draw accepts your open draw offer when the user agrees; action=analyse evaluates a PGN, FEN or move list; "
                    "action=export gives the PGN and FEN of the running game, as text. Every "
                    "other reply sends a picture of the board."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string",
                                   "enum": ["start", "restart", "move", "reply", "annotate", "status",
                                            "resign", "draw", "accept_draw", "analyse", "undo", "advice",
                                            "export"]},
                        "arrows": {"type": "array", "items": {"type": "string"},
                                   "description": "For annotate: arrows from-to, e.g. ['c4f7', 'c5f2']"},
                        "squares": {"type": "array", "items": {"type": "string"},
                                    "description": "For annotate: squares to ring, e.g. ['f7']"},
                        "move": {"type": "string", "description": "Coordinates, e.g. e2e4 or e7e8q"},
                        "piece": {"type": "string",
                                  "description": "For a move said in words: the piece (pawn, knight, "
                                                 "bishop, rook, queen, king)"},
                        "from": {"type": "string", "description": "For a move said in words: from square or file"},
                        "to": {"type": "string", "description": "For a move said in words: target square"},
                        "captures": {"type": "string",
                                     "description": "For a move said in words: the piece taken, or 'any'"},
                        "check": {"type": "boolean", "description": "For a move said in words: gives check"},
                        "mate": {"type": "boolean", "description": "For a move said in words: gives mate"},
                        "color": {"type": "string", "enum": ["white", "black", "random"],
                                  "description": "The user's colour for start/restart (default random)"},
                        "opponent": {"type": "string", "enum": ["model", "stockfish", "maia"],
                                     "description": "For start/restart, only when the user names "
                                                    "the opponent for this game: the chat model, "
                                                    "Stockfish or Maia. Omit to use the /chess default."},
                        "elo": {"type": "string",
                                "description": "For start/restart, only when the user names one: the "
                                               "Elo to play (e.g. '1870', or 'max'). Stockfish uses "
                                               "the nearest level, Maia plays it as is (800-2400). "
                                               "Omit to use the default."},
                        "level": {"type": "integer",
                                  "description": "Stockfish only, for start/restart, only when the user "
                                                 "names a level 1-20. Omit to use the default."},
                        "game": {"type": "string",
                                 "description": "For analyse: PGN, FEN, or moves in coordinates"},
                        "advice": {"type": "boolean",
                                   "description": "Only when the user asks: advice (the engine's "
                                                  "best next move for the user) on or off for this "
                                                  "game, with start/restart or action=advice. Omit "
                                                  "to use the /chess default."},
                    },
                    "required": ["action"],
                },
            },
        }

    def get_guide(self, enabled: bool, config: dict) -> str:
        # Written for both states: the prompt may be older than the last
        # /chess change, the tool list never is.
        off_rule = (
            "- When the `chess` tool is NOT in your tools, chess is off: decline an "
            "invitation to play (or a move, or a request to analyse a game) in one short "
            "line and say the owner turns it on with /chess. Do not play by text, do not "
            "keep a board in the chat, do not run an engine with other tools, do not "
            "enable the ability yourself.\n"
        )
        if not enabled:
            return "- Status: **off** (the owner turns it on with /chess)\n" + off_rule
        return off_rule + (
            "- One board per chat; in a group every member plays the same side.\n"            "- Notation: " + NOTATION_NOTE + "\n"
            "- Opponents: Stockfish (the engine, level 1-20, Elo 1350-3150 or max), Maia "
            "(human-like: plays the moves Lichess players of a rating play, Elo 800-2400) "
            "and the chat model (no rating).\n"
            "- Opponent per game: when the user names one ('play against the model', "
            "'against Stockfish', 'against Maia 1600'), pass opponent with start or restart. "
            "Not named: the /chess default; restart keeps the running game's opponent and "
            "strength. /chess off still means no chess at all.\n"
            "- Strength per game: when the user names an Elo ('play at Elo 1870') or a "
            "Stockfish level, pass elo / level with start or restart; the tool says what it "
            "plays. An Elo without a named opponent follows the /chess default; when the "
            "tool refuses (an engine is not installed, Maia above 2400, or the default is the "
            "chat model, which has no Elo), no game was started: tell the user what the tool "
            "says and pass on its suggestion (install an engine, name Stockfish, or change "
            "the default in /chess). Do not start another game on your own.\n"
            "- Everything goes by conversation, in any language: 'let's play chess' -> "
            "start; 'I resign' -> resign; 'restart', 'start over' -> restart (ask the "
            "colour only if the user cares); 'draw?' -> draw; 'show the board' -> status.\n"
            "- 'give me the PGN', 'the FEN' (any language) -> chess(action='export'): send "
            "what was asked (PGN, FEN, or both) exactly as the tool gives it, in a code block, "
            "so it can be pasted into another chess program. Never write a PGN or FEN "
            "yourself.\n"
            "- When a game runs and the user's message asks for a move, call "
            "chess(action='move', move=...). The user may write coordinates (e2e4), SAN "
            "(Nf3, exd5), castling (short / long, kingside / queenside, O-O; a plain "
            "'castle' is short, or long when only long is legal; pass move='O-O' / "
            "'O-O-O' / 'castle') or plain words in any language ('pawn e4 takes the "
            "knight', 'knight to f3'): turn words "
            "into coordinates from the current position (the FEN in the last chess "
            "result). When the words do not name both squares ('check with the queen', "
            "'knight takes the bishop', 'pawn to e5'), do not work it out yourself: pass "
            "piece / from / to / captures / check / mate instead of move. The tool plays "
            "the move when exactly one legal move fits, and lists the candidates when "
            "several fit (then ask which one) or says none fits.\n"
            "- 'undo', 'take back my move' (any language) -> chess(action='undo'): takes back "
            "the user's last move and your reply to it (only the user's move when you have "
            "not replied yet). Only when the user asks; never undo on your own. The game "
            "counts the undos; the count is in the result at the end and in the PGN.\n"
            "- Undo can be off (/chess, default off): then the tool refuses it; tell the "
            "user in one line that the owner turns it on with /chess.\n"
            "- Resigning and draws, every opponent (part of the analysis): the tool resigns a "
            "lost game for you, offers a draw with your move in a level or drawn ending, and "
            "answers the user's draw offer; with analysis off only a certain ending counts (a "
            "bare king against a queen or rook, two knights against a bare king). Tell the user what the tool says, naming the opponent it names "
            "(Stockfish, Maia, or the chat model by its name); never resign, offer or accept "
            "a draw yourself. After your offer: the user accepts (any language) -> "
            "chess(action='accept_draw'); a move declines it.\n"
            "- Stockfish and Maia mode: the tool plays your move itself. Model mode: after the "
            "user's move the tool lists the legal moves; pick one and call "
            "chess(action='reply', move=...) in the same turn.\n"
            "- Analysis can be off (/chess): then the chess result says so; say the moves "
            "in one line, no comment, no annotate. When it is on:\n"
            "- The tool sends the board picture. After every move comment in 2-4 "
            "sentences: the quality of the user's move (the engine label when the tool "
            "gives one, with the better move), the idea of your move. "
            "Then draw what the comment names with "
            "chess(action='annotate', arrows=['c4f7'], squares=['f7']) before you answer: "
            "the words and the picture must match.\n"
            "- Analysis judges moves already played; advice says what to play BEFORE the "
            "user moves. /chess sets the default (off unless the owner turns it on); the "
            "user may ask otherwise for one game: 'play with advice' -> start/restart with "
            "advice=true; 'give me advice' or 'no more advice' during a game -> "
            "chess(action='advice', advice=true / false). Restart keeps the game's choice. "
            "Off: never say or hint the user's next move or what they must defend. On: the tool "
            "gives the engine's best move for the user's next move (a blue arrow on the "
            "board); pass it on.\n"
            "- An illegal move is refused with the reason: tell the user, the board "
            "did not change."
        )

    def get_required_config(self) -> list[str]:
        return []

    # ── execute ──────────────────────────────────────────────────────────

    async def execute(self, params: dict, context: dict) -> dict:
        """The results name the bot by its name (identity), not "Syne"
        (v1.25.71, Riyo 31 Dec 2026): the notes, the verdict and the PGN."""
        out = await self._execute(params, context)
        name = await bot_name()
        if name != "Syne" and isinstance(out, dict):
            for k in ("result", "error"):
                if isinstance(out.get(k), str):
                    out[k] = _SYNE_WORD.sub(lambda _m: name, out[k])
        return out

    async def _execute(self, params: dict, context: dict) -> dict:
        try:
            import chess  # noqa: F401
        except ImportError:
            return {"success": False, "error": "python-chess is not installed (pip install chess)"}
        action = str(params.get("action") or "").strip().lower()
        session_id = context.get("session_id")
        if not session_id and action != "analyse":
            return {"success": False, "error": "no chat session"}
        opponent, level = await get_settings()
        if opponent == "off":
            return {"success": False, "error": "chess is turned off (the owner turns it on with /chess)"}
        conv = context.get("conv")
        _platform.set(_platform_of(conv))   # picture shape (v1.25.51)
        try:
            if action in ("start", "restart"):
                asked = (game_opponent(params) is not None
                         or params.get("elo") not in (None, ""))
                old = await load_game(session_id) if action == "restart" else None
                if old is not None and not asked:
                    # 'restart' plays the same opponent and strength unless new ones are named
                    opponent = old.get("opponent") or opponent
                    level = int(old.get("level") or level)
                    if opponent == "maia" and not maia_path():
                        return {"success": False,
                                "error": f"Maia is not installed on the server any more; {MAIA_HINT}."}
                else:
                    opponent, err = pick_opponent(opponent, params, bool(stockfish_path()),
                                                  bool(maia_path()))
                    if err:
                        return {"success": False, "error": err}
                    if opponent == "maia":
                        level = await get_maia_elo()
            if action == "start":
                return await self._start(session_id, params, opponent, level, conv)
            if action == "restart":
                if old is not None and params.get("advice") is None and old.get("advice") is not None:
                    params = dict(params, advice=old["advice"])
                if old is not None:
                    old["status"], old["result"], old["reason"] = "done", "*", "restarted"
                    await save_game(old)
                r = await self._start(session_id, params, opponent, level, conv)
                if r.get("success") and old is not None:
                    r["result"] = (f"The previous game ({len((old.get('moves') or '').split())} "
                                   "half-moves) was ended without a result. " + r["result"])
                return r
            if action == "analyse":
                return await self._analyse(params, session_id)
            game = await load_game(session_id)
            if game is None:
                return {"success": False, "error": "no game is running in this chat; start one with action=start"}
            if game["opponent"] == "model":
                game["model_label"] = await model_label(conv)
            if action == "move":
                return await self._move(game, params, conv)
            if action == "reply":
                return await self._reply(game, params)
            if action == "undo":
                return await self._undo(game, conv)
            if action == "annotate":
                return self._annotate(game, params)
            if action == "status":
                return self._report(game, board_of(game), "Current position.")
            if action == "export":
                return self._export(game)
            if action == "advice":
                return await self._set_advice(game, params)
            if action == "resign":
                return await self._finish(game, board_of(game),
                                          "0-1" if game["human_color"] == "white" else "1-0",
                                          "the player resigned")
            if action == "draw":
                return await self._draw_offer(game)
            if action == "accept_draw":
                board = board_of(game)
                if game.get("draw_offer") is not None and game["draw_offer"] == len(board.move_stack):
                    return await self._finish(game, board, "1/2-1/2", "draw agreed",
                                              played="The user accepts Syne's draw offer.")
                return {"success": False,
                        "error": "Syne has no open draw offer (an offer lapses when the user "
                                 "moves). The user can offer a draw: action=draw. The game "
                                 "goes on."}
        except RuntimeError as e:
            return {"success": False, "error": str(e)}
        return {"success": False, "error": f"unknown action '{action}'"}

    # ── actions ──────────────────────────────────────────────────────────

    async def _start(self, session_id, params, opponent, level, conv=None) -> dict:
        if await load_game(session_id):
            return {"success": False,
                    "error": "a game is already running in this chat (no new board until it ends; "
                             "the user can resign)"}
        if opponent == "stockfish" and not stockfish_path():
            return {"success": False,
                    "error": f"Stockfish is not installed on the server. The owner installs it: {INSTALL_HINT}"}
        if opponent == "maia" and not maia_path():
            return {"success": False, "error": f"Maia is not installed on the server; {MAIA_HINT}."}
        color = str(params.get("color") or "random").lower()
        if color not in ("white", "black"):
            color = random.choice(("white", "black"))
        # this game's strength (v1.25.40): the Elo or level the user named,
        # else the default from /chess; kept in chess_games.level
        asked = ""
        if opponent == "stockfish":
            if params.get("elo") not in (None, ""):
                level = nearest_level(params.get("elo"))
                asked = f" (asked: Elo {params.get('elo')}; the nearest level is used)"
            elif params.get("level") not in (None, ""):
                level = clamp_level(params.get("level"))
        elif opponent == "maia":
            # chess_games.level holds Maia's Elo (v1.25.66)
            e = _elo_number(params.get("elo"))
            if e is not None:
                level = clamp_maia_elo(e)
                if e < MAIA_MIN:
                    asked = f" (asked: Elo {e}; Maia's lowest is {MAIA_MIN})"
            else:
                level = clamp_maia_elo(level)
        game = await new_game(session_id, color, opponent, level)
        board = board_of(game)
        note = f"New game. The user plays {color}."
        if opponent == "stockfish":
            note += f" Opponent: Stockfish level {level_label(level)}{asked}."
        elif opponent == "maia":
            note += (f" Opponent: Maia {maia_label(level)}{asked}, a human-like engine that "
                     "plays like Lichess players of that rating.")
        else:
            note += (f" Opponent: the chat model, {await model_label(conv)} (no level or Elo; "
                     "those are for Stockfish and Maia).")
        if params.get("advice") is not None:
            want = _truthy(params.get("advice"))
            game["advice"] = want
            await save_game(game)
            note += (f" Advice in this game: {'on' if want else 'off'} (the user's choice; the "
                     "/chess default is unchanged).")
            if want and not stockfish_path():
                note += " Stockfish is not installed, so no advice can be given."
        if color == "black":
            if opponent in ("stockfish", "maia"):
                mv = await (maia_move(board, game["level"]) if opponent == "maia"
                            else engine_move(board, game["level"]))
                board.push_uci(mv)
                game["moves"] = mv
                await save_game(game)
                note += f" Syne (White) played {mv}."
                if await game_advice(game):
                    session = open_engine()
                    if session is not None:
                        try:
                            async with session as eng:
                                cp, best = await eng.evaluate(board)
                            tip, hm = advice_line(board, best, cp)
                            note += tip
                            _marks.setdefault(game["session_id"], {}).update(hm)
                        except Exception as e:
                            logger.warning(f"chess advice failed: {e}")
            else:
                return self._report(game, board, note + " You are White: " + self._your_turn(board))
        return self._report(game, board, note + " The user's move.")

    async def _move(self, game, params, conv) -> dict:
        import chess
        board = board_of(game)
        human_white = game["human_color"] == "white"
        if (board.turn == chess.WHITE) != human_white:
            return {"success": False, "error": "it is Syne's turn, not the user's"}
        described = any(params.get(k) not in (None, "", False) for k in DESCRIBE_KEYS)
        uci = None if described else resolve_move(board, str(params.get("move") or ""))
        if described:
            # the user said the move in words: the tool finds it (v1.25.42)
            fits = described_moves(board, params)
            if not fits:
                return {"success": False,
                        "error": "no legal move fits that description (" +
                                 ", ".join(f"{k}={params[k]}" for k in DESCRIBE_KEYS
                                           if params.get(k) not in (None, "", False)) +
                                 "). Tell the user; the board did not change."}
            if len(fits) > 1:
                return {"success": False,
                        "error": f"{len(fits)} legal moves fit: " +
                                 ", ".join(lan(board, u) for u in fits[:12]) +
                                 ". Ask the user which one; do not pick."}
            uci = fits[0]
        if not uci:
            return {"success": False, "error": "give the move in coordinates (e2e4), SAN (Nf3), "
                                               "'O-O' / 'O-O-O', or describe it with piece / to / "
                                               "captures / check"}
        said = getattr(conv, "_turn_user_text", "") if conv is not None else ""
        if conv is not None and not user_asked_for(board, uci, said):
            return {"success": False,
                    "error": f"the user's message does not ask for {uci}: only a move the user "
                             "asked for is played (by coordinates, SAN, castling, or words that "
                             "name its square or piece). Ask the user which move they mean."}
        piece = board.piece_at(chess.parse_square(uci[:2]))
        if (piece and piece.piece_type == chess.PAWN and len(uci) == 4
                and chess.square_rank(chess.parse_square(uci[2:4])) in (0, 7)):
            uci += "q"   # promotion without a piece: queen
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            return {"success": False, "error": f"illegal move {uci}: {_illegal_reason(board, uci)}. "
                                               "The board did not change."}
        analysis = await get_analysis()
        advice = await game_advice(game)
        # the engine is needed to judge (analysis on), to advise (advice on)
        # or to play (Stockfish)
        need = analysis or advice or game["opponent"] == "stockfish"
        session = open_engine() if need else None
        if session is None:
            return await self._after_user_move(game, board, mv, conv, None, analysis, advice)
        saved = dict(game)   # the move is not stored until the end
        try:
            async with session as eng:
                return await self._after_user_move(game, board, mv, conv, eng, analysis, advice)
        except Exception as e:
            logger.warning(f"chess engine failed, going on without analysis: {e}")
            return await self._after_user_move(saved, board_of(saved), mv, conv, None, analysis,
                                               advice)

    async def _after_user_move(self, game, board, mv, conv, eng, analysis: bool = True,
                               advice: bool = False) -> dict:
        uci = lan(board, mv)   # the notes name moves in long notation (v1.25.42)
        judged = ""
        before = await eng.evaluate(board) if (eng and analysis) else None
        board_before = board.copy()
        board.push(mv)
        game["moves"] = " ".join(m.uci() for m in board.move_stack)
        players = _players(game)
        inb = conv._inb() if conv is not None and hasattr(conv, "_inb") else None
        who = (getattr(inb, "sender_name", None) or (getattr(conv, "user", None) or {}).get("name")
               or "player")
        players.append(who)
        game["players"] = players
        done = _outcome(board)
        human_white = game["human_color"] == "white"
        _marks.pop(game["session_id"], None)
        after_cp = None
        if eng and before is not None and not done:
            after_cp, _ = await eng.evaluate(board)
            line, marks = judge(board_before, mv, before, -after_cp)
            judged = " " + line
            # after_cp is for Syne (to move); the bar is from White's side
            marks["eval"] = after_cp if not human_white else -after_cp
            _marks[game["session_id"]] = marks
        if analysis:
            comment = " " + COMMENT_NOTE + ("" if eng else " " + NO_ENGINE_NOTE)
            if not advice:
                comment += " " + NO_ADVICE_NOTE
        else:
            comment = " " + PLAIN_NOTE
        if done:
            return await self._finish(game, board, *done, played=f"The user played {uci}.{judged}")
        # Syne's turn (v1.25.71): resign a lost game, or offer a draw with its
        # move; analysis off or no engine: the material left alone decides
        syne_cp = after_cp if analysis else None
        why = resign_reason(game, board, syne_cp)
        if why:
            ev = f" (evaluation for Syne {_pawns(syne_cp)})" if syne_cp is not None else ""
            return await self._finish(
                game, board, "1-0" if human_white else "0-1", "Syne resigned",
                played=f"The user played {uci}.{judged} Syne ({opponent_name(game)}) "
                       f"resigns: {why}{ev}.")
        if game["opponent"] in ("stockfish", "maia"):
            offer = draw_offer_reason(game, board, syne_cp)
            if game["opponent"] == "maia":
                reply = await maia_move(board, game["level"])
            else:
                reply = await (eng.play(board, game["level"]) if eng else engine_move(board, game["level"]))
            reply_uci, reply = reply, lan(board, reply)
            board.push_uci(reply_uci)
            game["moves"] = " ".join(m.uci() for m in board.move_stack)
            done = _outcome(board)
            if done:
                return await self._finish(game, board, *done,
                                          played=f"The user played {uci}; Syne played {reply}.{judged}")
            check = " Check." if board.is_check() else ""
            if offer:
                game["draw_offer"] = len(board.move_stack)
                check += (f" Syne ({opponent_name(game)}) offers a draw ({offer}). Ask the "
                          "user: when they accept, chess(action='accept_draw'); their next "
                          "move declines it.")
            now = ""
            if eng and (analysis or advice):
                cp, best = await eng.evaluate(board)
                m = _marks.setdefault(game["session_id"], {})
                if analysis:
                    record_eval(game, len(board.move_stack), cp if human_white else -cp)
                    now = f" Evaluation now for the user: {_pawns(cp)}"
                    tr = trend(game)
                    now += f" ({tr[0]})." if tr else "."
                    m["eval"] = cp if human_white else -cp
                    m["history"] = user_cps(game)
                    if tr:
                        m["trend"] = tr[1]
                if advice:
                    tip, hm = advice_line(board, best, cp)
                    now += tip
                    m.update(hm)
            await save_game(game)
            return self._report(game, board, f"The user played {uci}; Syne played {reply}.{check}"
                                             f"{judged}{now} The user's move.{comment}")
        await save_game(game)
        return self._report(game, board, f"The user played {uci}.{judged} " + self._your_turn(board)
                            + comment)

    async def _reply(self, game, params) -> dict:
        import chess
        if game["opponent"] != "model":
            return {"success": False, "error": "reply is for model mode only; Stockfish and Maia play by themselves"}
        board = board_of(game)
        human_white = game["human_color"] == "white"
        if (board.turn == chess.WHITE) == human_white:
            return {"success": False, "error": "it is the user's turn: wait for their move"}
        uci = resolve_move(board, str(params.get("move") or ""))
        if not uci or chess.Move.from_uci(uci) not in board.legal_moves:
            return {"success": False,
                    "error": f"illegal move {uci or params.get('move')!r}. " + self._your_turn(board)}
        played = lan(board, uci)
        board.push_uci(uci)
        game["moves"] = " ".join(m.uci() for m in board.move_stack)
        uci = played
        done = _outcome(board)
        if done:
            return await self._finish(game, board, *done, played=f"Syne played {uci}.")
        check = " Check." if board.is_check() else ""
        analysis = await get_analysis()
        advice = await game_advice(game)
        now = ""
        cp_user = None
        session = open_engine() if (analysis or advice) else None
        if session is not None:
            try:
                async with session as eng:
                    cp, best = await eng.evaluate(board)
                m = _marks.setdefault(game["session_id"], {})
                if analysis:
                    cp_user = cp
                    human_white = game["human_color"] == "white"
                    record_eval(game, len(board.move_stack), cp if human_white else -cp)
                    tr = trend(game)
                    now = f" Evaluation now for the user: {_pawns(cp)}" + (f" ({tr[0]})." if tr else ".")
                    m["eval"] = cp if human_white else -cp
                    m["history"] = user_cps(game)
                    if tr:
                        m["trend"] = tr[1]
                if advice:
                    tip, hm = advice_line(board, best, cp)
                    now += tip
                    m.update(hm)
            except Exception as e:
                logger.warning(f"chess evaluation after the reply failed: {e}")
        # a draw offer with the move (v1.25.71): the evaluation is the user's
        syne_cp = -cp_user if cp_user is not None else None
        offer = draw_offer_reason(game, board, syne_cp)
        if offer:
            game["draw_offer"] = len(board.move_stack)
            check += (f" Syne ({opponent_name(game)}) offers a draw ({offer}). Ask the user: "
                      "when they accept, chess(action='accept_draw'); their next move declines it.")
        await save_game(game)
        tail = ("Say in the comment what this move aims at." if analysis else PLAIN_NOTE)
        if analysis and not advice:
            tail += " " + NO_ADVICE_NOTE
        return self._report(game, board, f"Syne played {uci}.{check}{now} The user's move. " + tail)

    async def _undo(self, game, conv) -> dict:
        """Take back the user's last move (v1.25.35, Riyo 28 Dec 2026): with
        Syne's reply when it was played, alone when Syne has not replied yet.
        The game counts the undos; the count goes into the result and the PGN."""
        import chess
        if not await get_undo():
            return {"success": False,
                    "error": "Undo is off (/chess): tell the user in one line that the owner "
                             "turns it on with /chess. The board did not change."}
        said = getattr(conv, "_turn_user_text", "") if conv is not None else ""
        if conv is not None and not _UNDO_RE.search(said or ""):
            return {"success": False,
                    "error": "the user's message does not ask for an undo: undo only when the "
                             "user asks for it. The board did not change."}
        board = board_of(game)
        human = chess.WHITE if game["human_color"] == "white" else chess.BLACK
        # the user's turn: Syne's reply is on top and comes off with the user's move
        n = 2 if board.turn == human else 1
        if len(board.move_stack) < n:
            return {"success": False,
                    "error": "there is no move of the user to undo. The board did not change."}
        taken = [board.pop().uci() for _ in range(n)][::-1]
        game["moves"] = " ".join(m.uci() for m in board.move_stack)
        players = _players(game)
        if players:
            players.pop()
        game["players"] = players
        game["undos"] = int(game.get("undos") or 0) + 1
        game["draw_offer"] = None
        trim_evals(game, len(board.move_stack))
        await save_game(game)
        _marks.pop(game["session_id"], None)
        _shown.pop(game["session_id"], None)
        what = f"the user's move {taken[0]}"
        if n == 2:
            what += f" and Syne's reply {taken[1]}"
        return self._report(game, board, f"Undone: {what}. Undos in this game: "
                                         f"{game['undos']}. The user's move.")

    def _annotate(self, game, params) -> dict:
        """Draw the ideas of the comment on the last picture (v1.25.31): the
        picture of this turn is redrawn in place, so one picture is sent."""
        import chess
        ideas, rings, bad = [], [], []
        for a in (params.get("arrows") or [])[:IDEA_LIMIT]:
            m = _ARROW_RE.match(str(a).strip().lower())
            if m and m.group(1) != m.group(2):
                ideas.append((chess.parse_square(m.group(1)), chess.parse_square(m.group(2))))
            else:
                bad.append(str(a))
        for q in (params.get("squares") or [])[:IDEA_LIMIT]:
            q = str(q).strip().lower()
            if _SQ_RE.match(q):
                rings.append(chess.parse_square(q))
            else:
                bad.append(q)
        if not ideas and not rings:
            return {"success": False, "error": "give arrows like 'c4f7' and/or squares like 'f7'"}
        board = board_of(game)
        marks = dict(_shown.get(game["session_id"]) or {})
        marks["ideas"], marks["rings"] = ideas, rings
        path = os.path.join(self.get_output_dir(session_id=str(game["session_id"])),
                            f"chess_{game['session_id']}.png")
        render_board(board, path, white_bottom=game["human_color"] == "white", marks=marks)
        note = f"Drawn: {len(ideas)} arrow(s), {len(rings)} square(s)."
        if bad:
            note += f" Skipped (not coordinates): {', '.join(bad)}."
        return {"success": True, "result": note, "media": path}

    async def _draw_offer(self, game) -> dict:
        """The user offers a draw (v1.25.71): Syne answers for every opponent.
        Analysis on: Stockfish judges; analysis off or no Stockfish: only a
        drawn ending by the material left is taken."""
        import chess
        board = board_of(game)
        who = opponent_name(game)
        syne_cp = None
        session = open_engine() if await get_analysis() else None
        if session is not None:
            try:
                async with session as eng:
                    cp, _ = await eng.evaluate(board)
                human = chess.WHITE if game["human_color"] == "white" else chess.BLACK
                syne_cp = -cp if board.turn == human else cp
            except Exception as e:
                logger.warning(f"chess evaluation for a draw offer failed: {e}")
        why = accept_reason(board, syne_cp)
        ev = f"; evaluation for Syne {_pawns(syne_cp)}" if syne_cp is not None else ""
        if why:
            return await self._finish(game, board, "1/2-1/2", "draw agreed",
                                      played=f"Syne ({who}) accepts the draw ({why}{ev}).")
        if syne_cp is None:
            rule = ("without analysis only a certain draw, two knights against a bare king, is "
                    "agreed")
        else:
            rule = (f"it accepts when it stands {ACCEPT_WORSE_CP / 100:g} pawn or more worse, in "
                    "a drawn ending, or in a level game after move 10")
        return self._report(game, board, f"Syne ({who}) declines the draw ({rule}{ev}). "
                                         "The game goes on.")

    async def _finish(self, game, board, result, reason, played: str = "") -> dict:
        game["moves"] = " ".join(m.uci() for m in board.move_stack)
        game["status"], game["result"], game["reason"] = "done", result, reason
        await save_game(game)
        human_white = game["human_color"] == "white"
        if result == "1/2-1/2":
            verdict = "Draw"
        elif (result == "1-0") == human_white:
            verdict = "The user wins"
        else:
            verdict = "Syne wins"
        undos = int(game.get("undos") or 0)
        summary = eval_summary(game)
        text = (f"{played} Game over: {verdict} ({result}, {reason}). Undos in this game: "
                f"{undos}." + (f" {summary}" if summary else "") +
                f"\n\nPGN:\n{pgn_of(game, board)}")
        return self._report(game, board, text.strip(), final=True)

    async def _analyse(self, params, session_id) -> dict:
        import chess
        import chess.pgn
        import io
        src = str(params.get("game") or "").strip()
        board = None
        if not src and session_id:
            g = await load_game(session_id)
            board = board_of(g) if g else None
        elif src:
            try:
                board = chess.Board(src)            # FEN
            except ValueError:
                pg = chess.pgn.read_game(io.StringIO(src))
                if pg is not None and (pg.mainline_moves() and list(pg.mainline_moves())):
                    board = pg.end().board()
                else:
                    board = chess.Board()
                    for tok in re.findall(r"[a-h][1-8][a-h][1-8][qrbn]?", src.lower()):
                        mv = chess.Move.from_uci(tok)
                        if mv not in board.legal_moves:
                            return {"success": False, "error": f"illegal move {tok} in the list"}
                        board.push(mv)
        if board is None:
            return {"success": False, "error": "give a PGN, FEN or moves in coordinates"}
        if session_id:
            g = await load_game(session_id)
            if g is not None and not await game_advice(g):
                cur = board_of(g)
                user_turn = (cur.turn == chess.WHITE) == (g["human_color"] == "white")
                if user_turn and board.board_fen() == cur.board_fen() and board.turn == cur.turn:
                    return {"success": False,
                            "error": "Advice is off (/chess): the running game's position is not "
                                     "analysed before the user moves; that would be advice. Tell "
                                     "the user in one line: they can ask for advice in this game "
                                     "(action='advice', advice=true), or analyse after the game."}
        head = f"Position (FEN): {board.fen()}\nSide to move: {'White' if board.turn else 'Black'}"
        try:
            lines = await engine_analyse(board)
            body = "\n".join(f"{i + 1}. {s}: {pv}" for i, (s, pv) in enumerate(lines))
            text = f"{head}\nStockfish, best lines:\n{body}"
        except RuntimeError as e:
            legal = " ".join(sorted(m.uci() for m in board.legal_moves))
            text = f"{head}\n{e}. Analyse it yourself. Legal moves: {legal}"
        path = os.path.join(self.get_output_dir(session_id=str(session_id or "analyse")),
                            f"chess_analyse_{session_id or 'x'}.png")
        render_board(board, path, white_bottom=board.turn)
        return {"success": True, "result": text, "media": path}

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _your_turn(board) -> str:
        legal = " ".join(sorted(m.uci() for m in board.legal_moves))
        return ("Your move (you are the opponent): pick one of these legal moves and call "
                f"chess(action='reply', move=...) now: {legal}")

    async def _set_advice(self, game, params) -> dict:
        """Advice on or off for the running game only (v1.25.75)."""
        import chess
        if params.get("advice") is None:
            on = await game_advice(game)
            return {"success": True, "result": f"Advice in this game is {'on' if on else 'off'}."}
        want = _truthy(params.get("advice"))
        game["advice"] = want
        await save_game(game)
        text = (f"Advice in this game is now {'on' if want else 'off'} (the user's choice; the "
                "/chess default is unchanged).")
        if not want:
            return {"success": True, "result": text + " " + NO_ADVICE_NOTE}
        board = board_of(game)
        user_turn = (board.turn == chess.WHITE) == (game["human_color"] == "white")
        session = open_engine()
        if session is None:
            return {"success": True,
                    "result": text + " Stockfish is not installed, so no advice can be given."}
        if not user_turn:
            return {"success": True, "result": text + " Advice comes with the user's next turn."}
        try:
            async with session as eng:
                cp, best = await eng.evaluate(board)
        except Exception as e:
            logger.warning(f"chess advice failed: {e}")
            return {"success": True, "result": text + " The engine failed; no advice now."}
        tip, hm = advice_line(board, best, cp)
        _marks.setdefault(game["session_id"], {}).update(hm)
        return self._report(game, board, text + tip)

    def _export(self, game) -> dict:
        """PGN and FEN of the running game, as text, no picture (v1.25.70)."""
        board = board_of(game)
        return {"success": True,
                "result": (f"PGN of the running game (result * = not finished):\n"
                           f"{pgn_of(game, board)}\n\nFEN of the current position:\n"
                           f"{board.fen()}")}

    def _report(self, game, board, note: str, final: bool = False) -> dict:
        text = note
        if not final:
            text += f"\nMove {board.fullmove_number}; FEN: {board.fen()}"
        out = {"success": True, "result": text}
        # model mode, Syne to move: no picture yet; the one after its reply
        # shows both moves (one picture per turn, the file is overwritten)
        import chess
        syne_to_move = (board.turn == chess.WHITE) != (game["human_color"] == "white")
        if final or not (game["opponent"] == "model" and syne_to_move):
            path = os.path.join(self.get_output_dir(session_id=str(game["session_id"])),
                                f"chess_{game['session_id']}.png")
            marks = _marks.pop(game["session_id"], None) or {}
            if "history" not in marks and len(evals_of(game)) >= 2:
                marks["history"] = user_cps(game)
            _shown[game["session_id"]] = dict(marks)
            render_board(board, path, white_bottom=game["human_color"] == "white",
                         marks=marks or None)
            out["media"] = path
            if "Engine on the user's move" in text or "better was" in text:
                text += ("\nThe picture shows the analysis: a badge on the user's move "
                         "(! best, \u2713 good, ?! inaccuracy, ? mistake, ?? blunder), a green "
                         "arrow for the better move when there was one; beside the board the "
                         "pieces each side took, the evaluation graph (up = better for the "
                         "user) and under it the change since the user's previous turn.")
                out["result"] = text
            if "Advice (on in this game)" in text:
                out["result"] = out["result"] + (
                    "\nThe blue arrow on the board is the advised next move for the user.")
        return out
