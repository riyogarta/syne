"""Chess ability (v1.25.28, Riyo 28 Dec 2026).

One board per chat (session). Anyone may play; in a group every member plays
the human side of the same game. Moves are board coordinates (e2e4, e2 e4,
e2-e4, e7e8q for a promotion, e1g1 to castle) and every move is checked with
python-chess against the stored position. No undo.

The opponent is picked by the owner with /chess (config chess.opponent):
  - "stockfish": the stockfish binary on the server, level chess.level 1-20.
    Not installed by Syne: sudo apt install stockfish.
  - "model": the chat model picks its move from the legal moves this ability
    lists, and sends it with action "reply"; an illegal pick is refused.
  - "off": the ability is disabled.

A human move must appear in the user's own message (both squares, in order),
so the model cannot move for the human. After every move a PNG of the board
is sent.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import shutil
from typing import Optional

from .base import Ability

logger = logging.getLogger("syne.ability.chess")

OPPONENT_KEY = "chess.opponent"
LEVEL_KEY = "chess.level"
OPPONENTS = ("off", "model", "stockfish")
LEVEL_DEFAULT = 5
INSTALL_HINT = "sudo apt install stockfish"

_MOVE_RE = re.compile(r"\b([a-h][1-8])\s*[-x ]?\s*([a-h][1-8])\s*=?\s*([qrbn])?\b", re.I)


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


def _font(size: int):
    from PIL import ImageFont
    for p in _FONT_PATHS:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size), True
            except Exception:
                continue
    return ImageFont.load_default(), False


def render_board(board, path: str, white_bottom: bool = True) -> str:
    """Draw the position as a PNG at path (overwritten). The last move and a
    king in check are highlighted. Chess glyphs need a font that has them
    (DejaVu Sans); without one, pieces are drawn as lettered discs."""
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
            if glyphs:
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
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img.save(path, "PNG")
    return path


# ── Stockfish ────────────────────────────────────────────────────────────

async def engine_move(board, level: int) -> str:
    """Stockfish's move as UCI. Raises when the binary is missing or fails."""
    import chess.engine
    path = stockfish_path()
    if not path:
        raise RuntimeError(f"Stockfish is not installed on the server ({INSTALL_HINT})")
    transport, engine = await chess.engine.popen_uci(path)
    try:
        try:
            await engine.configure({"Skill Level": max(0, min(20, level))})
        except Exception:
            pass
        limit = chess.engine.Limit(time=0.05 + level * 0.05)
        result = await engine.play(board, limit)
        return result.move.uci()
    finally:
        try:
            await engine.quit()
        except Exception:
            transport.close()


async def engine_analyse(board, depth: int = 16, lines: int = 3) -> list:
    """[(score text, best line in SAN)] for the position, best first."""
    import chess.engine
    path = stockfish_path()
    if not path:
        raise RuntimeError(f"Stockfish is not installed on the server ({INSTALL_HINT})")
    transport, engine = await chess.engine.popen_uci(path)
    try:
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
            "result = $5, reason = $6, updated_at = NOW() WHERE id = $1",
            game["id"], game["moves"], json.dumps(_players(game)), game["status"],
            game.get("result"), game.get("reason"))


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
    syne = "Syne (Stockfish level %d)" % game["level"] if game["opponent"] == "stockfish" else "Syne"
    g.headers["White"] = human if game["human_color"] == "white" else syne
    g.headers["Black"] = syne if game["human_color"] == "white" else human
    g.headers["Event"] = "Syne chess"
    if game.get("result"):
        g.headers["Result"] = game["result"]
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
    description = "Play chess against Syne (Stockfish or the chat model) and analyse games"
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
                    "Chess with the user, one board per chat. Moves are board coordinates "
                    "(e2e4, e7e8q, e1g1 castles). action=start begins a game; action=restart ends the "
                    "running game without a result and starts a new one; action=move plays "
                    "the USER's move, only one the user wrote in their message; action=reply plays "
                    "YOUR move when you are the opponent (model mode), picked from the legal moves "
                    "the tool listed; action=status shows the board; action=resign ends the game "
                    "for the user; action=draw is the user's draw offer; action=accept_draw accepts "
                    "it (model mode); action=analyse evaluates a PGN, FEN or move list. Every reply "
                    "sends a picture of the board."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string",
                                   "enum": ["start", "restart", "move", "reply", "status", "resign",
                                            "draw", "accept_draw", "analyse"]},
                        "move": {"type": "string", "description": "Coordinates, e.g. e2e4 or e7e8q"},
                        "color": {"type": "string", "enum": ["white", "black", "random"],
                                  "description": "The user's colour for start/restart (default random)"},
                        "game": {"type": "string",
                                 "description": "For analyse: PGN, FEN, or moves in coordinates"},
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
            "- One board per chat; in a group every member plays the same side.\n"
            "- Everything goes by conversation: 'main catur' -> start; 'aku menyerah' / "
            "'resign' -> resign; 'ulang', 'main lagi dari awal' -> restart (ask the colour "
            "only if the user cares); 'remis?' -> draw; 'posisinya gimana' -> status.\n"
            "- When a game runs and the user's message has a move in coordinates "
            "(e2e4, e2 e4), call chess(action='move', move=...). Never invent a move "
            "for the user; never undo.\n"
            "- Stockfish mode: the tool plays Syne's move itself. Model mode: after the "
            "user's move the tool lists the legal moves; pick one and call "
            "chess(action='reply', move=...) in the same turn.\n"
            "- The tool sends the board picture; say the moves in coordinates and keep "
            "the comment short.\n"
            "- An illegal move is refused with the reason: tell the user, the board "
            "did not change."
        )

    def get_required_config(self) -> list[str]:
        return []

    # ── execute ──────────────────────────────────────────────────────────

    async def execute(self, params: dict, context: dict) -> dict:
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
        try:
            if action == "start":
                return await self._start(session_id, params, opponent, level)
            if action == "restart":
                old = await load_game(session_id)
                if old is not None:
                    old["status"], old["result"], old["reason"] = "done", "*", "restarted"
                    await save_game(old)
                r = await self._start(session_id, params, opponent, level)
                if r.get("success") and old is not None:
                    r["result"] = (f"The previous game ({len((old.get('moves') or '').split())} "
                                   "half-moves) was ended without a result. " + r["result"])
                return r
            if action == "analyse":
                return await self._analyse(params, session_id)
            game = await load_game(session_id)
            if game is None:
                return {"success": False, "error": "no game is running in this chat; start one with action=start"}
            if action == "move":
                return await self._move(game, params, conv)
            if action == "reply":
                return await self._reply(game, params)
            if action == "status":
                return self._report(game, board_of(game), "Current position.")
            if action == "resign":
                return await self._finish(game, board_of(game),
                                          "0-1" if game["human_color"] == "white" else "1-0",
                                          "the player resigned")
            if action == "draw":
                return await self._draw_offer(game)
            if action == "accept_draw":
                if game["opponent"] != "model":
                    return {"success": False, "error": "accept_draw is for model mode only"}
                return await self._finish(game, board_of(game), "1/2-1/2", "draw agreed")
        except RuntimeError as e:
            return {"success": False, "error": str(e)}
        return {"success": False, "error": f"unknown action '{action}'"}

    # ── actions ──────────────────────────────────────────────────────────

    async def _start(self, session_id, params, opponent, level) -> dict:
        if await load_game(session_id):
            return {"success": False,
                    "error": "a game is already running in this chat (no new board until it ends; "
                             "the user can resign)"}
        if opponent == "stockfish" and not stockfish_path():
            return {"success": False,
                    "error": f"Stockfish is not installed on the server. The owner installs it: {INSTALL_HINT}"}
        color = str(params.get("color") or "random").lower()
        if color not in ("white", "black"):
            color = random.choice(("white", "black"))
        game = await new_game(session_id, color, opponent, level)
        board = board_of(game)
        note = f"New game. The user plays {color}."
        if color == "black":
            if opponent == "stockfish":
                mv = await engine_move(board, level)
                board.push_uci(mv)
                game["moves"] = mv
                await save_game(game)
                note += f" Syne (White) played {mv}."
            else:
                return self._report(game, board, note + " You are White: " + self._your_turn(board))
        return self._report(game, board, note + " The user's move.")

    async def _move(self, game, params, conv) -> dict:
        import chess
        board = board_of(game)
        human_white = game["human_color"] == "white"
        if (board.turn == chess.WHITE) != human_white:
            return {"success": False, "error": "it is Syne's turn, not the user's"}
        uci = parse_move(str(params.get("move") or ""))
        if not uci:
            return {"success": False, "error": "give the move in coordinates, e.g. e2e4"}
        said = getattr(conv, "_turn_user_text", "") if conv is not None else ""
        if conv is not None and not move_in_text(uci, said):
            return {"success": False,
                    "error": f"{uci} is not in the user's message: only a move the user wrote is played"}
        piece = board.piece_at(chess.parse_square(uci[:2]))
        if (piece and piece.piece_type == chess.PAWN and len(uci) == 4
                and chess.square_rank(chess.parse_square(uci[2:4])) in (0, 7)):
            uci += "q"   # promotion without a piece: queen
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            return {"success": False, "error": f"illegal move {uci}: {_illegal_reason(board, uci)}. "
                                               "The board did not change."}
        board.push(mv)
        game["moves"] = " ".join(m.uci() for m in board.move_stack)
        players = _players(game)
        inb = conv._inb() if conv is not None and hasattr(conv, "_inb") else None
        who = (getattr(inb, "sender_name", None) or (getattr(conv, "user", None) or {}).get("name")
               or "player")
        players.append(who)
        game["players"] = players
        done = _outcome(board)
        if done:
            return await self._finish(game, board, *done, played=f"The user played {uci}.")
        if game["opponent"] == "stockfish":
            reply = await engine_move(board, game["level"])
            board.push_uci(reply)
            game["moves"] = " ".join(m.uci() for m in board.move_stack)
            done = _outcome(board)
            if done:
                return await self._finish(game, board, *done,
                                          played=f"The user played {uci}; Syne played {reply}.")
            await save_game(game)
            check = " Check." if board.is_check() else ""
            return self._report(game, board, f"The user played {uci}; Syne played {reply}.{check} "
                                             "The user's move.")
        await save_game(game)
        return self._report(game, board, f"The user played {uci}. " + self._your_turn(board))

    async def _reply(self, game, params) -> dict:
        import chess
        if game["opponent"] != "model":
            return {"success": False, "error": "reply is for model mode only; Stockfish plays by itself"}
        board = board_of(game)
        human_white = game["human_color"] == "white"
        if (board.turn == chess.WHITE) == human_white:
            return {"success": False, "error": "it is the user's turn: wait for their move"}
        uci = parse_move(str(params.get("move") or ""))
        if not uci or chess.Move.from_uci(uci) not in board.legal_moves:
            return {"success": False,
                    "error": f"illegal move {uci or params.get('move')!r}. " + self._your_turn(board)}
        board.push_uci(uci)
        game["moves"] = " ".join(m.uci() for m in board.move_stack)
        done = _outcome(board)
        if done:
            return await self._finish(game, board, *done, played=f"Syne played {uci}.")
        await save_game(game)
        check = " Check." if board.is_check() else ""
        return self._report(game, board, f"Syne played {uci}.{check} The user's move.")

    async def _draw_offer(self, game) -> dict:
        board = board_of(game)
        if game["opponent"] == "model":
            return self._report(game, board, "The user offers a draw. Decide: accept with "
                                             "action=accept_draw, or decline and go on.")
        try:
            lines = await engine_analyse(board, depth=12, lines=1)
        except RuntimeError as e:
            return {"success": False, "error": str(e)}
        score = lines[0][0] if lines else "?"
        m = re.match(r"([+-]\d+\.\d+)", score)
        balanced = bool(m) and abs(float(m.group(1))) <= 0.5 and len(board.move_stack) >= 20
        if balanced:
            return await self._finish(game, board, "1/2-1/2", "draw agreed",
                                      played=f"Stockfish accepts the draw (evaluation {score}).")
        return self._report(game, board, f"Stockfish declines the draw (evaluation {score}, "
                                         "or too early). The game goes on.")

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
        text = f"{played} Game over: {verdict} ({result}, {reason}).\n\nPGN:\n{pgn_of(game, board)}"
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
        head = f"Position (FEN): {board.fen()}\nSide to move: {'White' if board.turn else 'Black'}"
        try:
            lines = await engine_analyse(board)
            body = "\n".join(f"{i + 1}. {s}: {pv}" for i, (s, pv) in enumerate(lines))
            text = f"{head}\nStockfish (depth 16), best lines:\n{body}"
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
            render_board(board, path, white_bottom=game["human_color"] == "white")
            out["media"] = path
        return out
