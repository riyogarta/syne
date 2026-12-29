"""Syne CLI — Interactive terminal chat, Pi-style fixed prompt at bottom.

Uses ANSI scroll regions: content scrolls in the upper area, prompt is
fixed at the bottom. Modeled after Pi's TUI (../pi) component ordering
where the editor always renders last and stays at the bottom.
"""

import asyncio
import getpass
import logging
import os
import re
import select
import shutil
import signal
import sys
import time
import termios
import tty

from ..agent import SyneAgent
from ..config import load_settings
from ..db.models import get_or_create_user, get_identity
from ..llm.provider import StreamCallbacks

logger = logging.getLogger("syne.cli_channel")

# ── ANSI helpers ──
_DIM = "\033[2m"
_DIM_ITALIC = "\033[2;3m"
_ITALIC = "\033[3m"
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM_GREEN = "\033[2;32m"
_DIM_RED = "\033[2;31m"
_DIM_YELLOW = "\033[2;33m"
_DIM_CYAN = "\033[2;36m"
_CODE = "\033[38;5;80m"   # code in answers: light cyan (dim cyan read as dark green, v1.24.56)
# Pi dark theme tool backgrounds
_BG_TOOL_PENDING = "\033[48;2;40;40;50m"   # #282832
_BG_TOOL_SUCCESS = "\033[48;2;40;50;40m"   # #283228
_BG_TOOL_ERROR = "\033[48;2;60;40;40m"     # #3c2828
_BG_RESET = "\033[49m"
# Pi accent color for paths
_ACCENT = "\033[38;2;138;190;183m"         # #8abeb7
_FG_ERROR = "\033[38;2;204;102;102m"       # #cc6666
_FG_WARNING = "\033[38;2;255;255;0m"       # #ffff00
_FG_SUCCESS = "\033[38;2;181;189;104m"     # #b5bd68

# ── Terminal state ──
_term_rows = 38
_term_cols = 125
_sr_end = 36      # last row of scroll region
_sep_row = 37     # separator ────
_input_row = 38   # > prompt
_footer_left = ""   # last footer stats (left side)
_footer_right = ""  # last footer stats (right side)

# ── Spinner ──
_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_spinner_task: asyncio.Task | None = None


import threading as _threading
# Reentrant: _on_resize holds it across its whole redraw (review 28 Dec
# 2026), so the key reader thread never draws with half-updated rows.
_write_lock = _threading.RLock()


def _write(text: str):
    # one write at a time: the key reader thread and the event loop both
    # draw (v1.24.59: a notice can now come while you type)
    with _write_lock:
        sys.stdout.write(text)
        sys.stdout.flush()


# True while the CLI waits for you to type (the key reader runs)
_at_prompt = False


def _notice_at_prompt(text: str) -> None:
    """Put text at the end of the conversation while the prompt is in use,
    in one write, and come back to where you were typing."""
    global _out_row
    row = _sr_end if _out_row is None else min(_out_row, _sr_end)
    _write(f"\0337\033[{row};1H\033[2K{text}\0338")
    if _out_row is not None:
        _out_row = min(row + text.count("\n"), _sr_end)


# Output of a node CLI command, kept to be saved in the conversation
# (v1.24.47). Only text written with _out() is kept: prompts, the busy
# indicator and typed input (a token) never are.
_cmd_rec: list | None = None
_REC_ANSI = re.compile(r"\x1b(?:\[[0-9;?]*[A-Za-z]|[78])")


def _out(text: str) -> None:
    _write(text)
    if _cmd_rec is not None:
        _cmd_rec.append(text)


def _recorded_text(parts: list) -> str:
    text = _REC_ANSI.sub("", "".join(parts))
    lines = [ln.rstrip() for ln in text.split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(ln[2:] if ln.startswith("  ") else ln for ln in lines)


def _term_width() -> int:
    return shutil.get_terminal_size((80, 24)).columns


def _term_height() -> int:
    try:
        import fcntl, struct
        result = fcntl.ioctl(sys.stdin.fileno(), termios.TIOCGWINSZ, b'\x00' * 8)
        rows = struct.unpack('HHHH', result)[0]
        if rows > 0:
            return rows
    except Exception:
        pass
    return shutil.get_terminal_size((80, 24)).lines


# Keys typed while the cursor position was asked for (v1.24.55): kept
# here and read before the terminal.
_typeahead = b""


def _in_ready(fd: int, timeout: float) -> bool:
    return bool(_typeahead) or bool(select.select([fd], [], [], timeout)[0])


def _in_read(fd: int, n: int) -> bytes:
    global _typeahead
    if _typeahead:
        data, _typeahead = _typeahead[:n], _typeahead[n:]
        return data
    return os.read(fd, n)


# Where the conversation goes on (v1.24.55): the row the cursor was on
# when output last stopped. Output used to always continue at the bottom
# of the area, so a fresh screen was filled from the bottom and its empty
# top rows, and the rows freed by command hints, ended up as blank stretches
# in the terminal's scrollback. None: unknown (the terminal did not answer),
# the bottom is used as before.
_out_row = None


def _cursor_row() -> int | None:
    """Ask the terminal where the cursor is (ESC[6n); None without an answer.
    Only from the main thread while no key reader runs."""
    global _typeahead
    try:
        fd = sys.stdin.fileno()
        if not os.isatty(fd) or not sys.stdout.isatty():
            return None
        old = termios.tcgetattr(fd)
    except Exception:
        return None
    try:
        tty.setcbreak(fd)   # no echo, no line buffering, Ctrl+C still works
        _write("\033[6n")
        data = b""
        deadline = time.time() + 0.3
        while time.time() < deadline:
            if not select.select([fd], [], [], max(0.0, deadline - time.time()))[0]:
                break
            data += os.read(fd, 64)
            m = re.search(rb"\x1b\[(\d+);(\d+)R", data)
            if m:
                _typeahead += data[:m.start()] + data[m.end():]
                return int(m.group(1))
        _typeahead += data
        return None
    except Exception:
        return None
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except Exception:
            pass


def _note_output_row() -> None:
    """Remember where the conversation goes on, when the cursor is in it."""
    global _out_row
    r = _cursor_row()
    if r is not None and r <= _sr_end:
        _out_row = r


# While the CLI restarts itself after /update (v1.24.57): the separator
# keeps saying "Restarting…" with a spinner, from the old process until the
# new one draws its screen, so it does not look hung.
_restart_stop = None


def _start_restart_spinner(started: float) -> None:
    global _restart_stop
    import threading
    stop = threading.Event()
    _restart_stop = stop
    row = max(1, _term_height() - 1)
    cols = _term_width()

    def spin():
        i = 0
        while not stop.is_set():
            frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
            text = f"Restarting… {int(time.time() - started)}s"
            label = f" {_DIM_CYAN}{frame}{_RESET} {_DIM}{text}{_RESET} "
            fill = max(0, cols - _visible_len(label) - 2)
            sys.stdout.write(f"\0337\033[{row};1H\033[2K{_DIM}──{_RESET}{label}{_DIM}{'─' * fill}{_RESET}\0338")
            sys.stdout.flush()
            i += 1
            stop.wait(0.1)

    threading.Thread(target=spin, daemon=True).start()


def _stop_restart_spinner() -> None:
    global _restart_stop
    if _restart_stop is not None:
        _restart_stop.set()
        time.sleep(0.12)   # let a frame being written finish
        _restart_stop = None


def _setup_screen():
    """Clear screen and set up scroll region with fixed prompt at bottom."""
    global _term_rows, _term_cols, _sr_end, _sep_row, _input_row
    _term_rows = _term_height()
    _term_cols = _term_width()
    _sr_end = _term_rows - 2     # scroll region: rows 1.._sr_end
    _sep_row = _term_rows - 1    # separator line
    _input_row = _term_rows      # prompt "> " line
    global _out_row
    _stop_restart_spinner()
    _write("\033[?25l\033[2J\033[H")        # hide cursor, clear screen + home
    _write(f"\033[1;{_sr_end}r")             # set scroll region
    # Fill from the top like a terminal (v1.24.55); before, from the bottom,
    # and the empty rows above went into the scrollback.
    _write("\033[1;1H")
    _out_row = 1



def _on_resize() -> None:
    """The terminal window changed size (v1.25.21). xterm, VTE, kitty and
    alacritty reset the scroll region to the whole screen on a resize, so a
    long answer then scrolled the separator and the prompt up with it and
    the busy indicator was drawn over the answer's lines. Measure again, set
    the region again and draw the prompt area at the new bottom."""
    with _write_lock:
        _on_resize_locked()


def _on_resize_locked() -> None:
    global _term_rows, _term_cols, _sr_end, _sep_row, _input_row, _out_row, _prev_editor_height
    rows, cols = _term_height(), _term_width()
    if rows < 4:
        return
    old_rows = _term_rows
    # rows the prompt area took (separator, editor lines, command hints):
    # cleared at the new bottom, so no hint or editor line stays behind
    old_area = max(2, (old_rows or rows) - _sr_end)
    _term_rows, _term_cols = rows, cols
    _sr_end = rows - 2
    _sep_row = rows - 1
    _input_row = rows
    _prev_editor_height = 1
    if _out_row is not None:
        _out_row = min(_out_row, _sr_end)
    # DECSTBM moves the cursor home, so keep it around the call
    _write(f"\0337\033[1;{_sr_end}r\0338")
    _write("\0337")
    _write("".join(f"\033[{r};1H\033[2K" for r in range(max(1, rows - old_area + 1), rows + 1)))
    _draw_separator()
    _write(f"\033[{_input_row};1H\033[2K")
    if _at_prompt:
        _write(_prompt())
    _write("\0338")
    if _at_prompt:
        # the typed text comes back with the next key
        _write(f"\033[{_input_row};{_pw() + 1}H")
    elif rows < old_rows:
        # the cursor may now be below the area: go on inside it
        _write(f"\033[{_sr_end};1H\n")


def _set_region_bottom(new_end: int) -> None:
    """Move the bottom of the conversation area, taking its text along
    (v1.24.50). When the prompt area grows (command hints, more input
    lines) the text scrolls up first instead of being drawn over; when it
    shrinks the text scrolls back down, so no blank band is left between
    the last message and the prompt."""
    global _sr_end, _out_row
    old = _sr_end
    if new_end == old:
        return
    if _out_row is not None:
        # v1.24.55: the text moves up only as far as needed to keep the
        # last line above the prompt, and never back down (that left empty
        # rows at the top, which later went into the scrollback as blank
        # stretches); the rows freed below it are filled by the next output.
        if new_end < old and _out_row > new_end:
            d = _out_row - new_end
            _write(f"\0337\033[1;{old}r\033[{old};1H" + "\n" * d + f"\033[1;{new_end}r\0338")
            _out_row -= d
        else:
            # rows given back to the conversation still show the hints
            clear = "".join(f"\033[{r};1H\033[2K" for r in range(old + 1, new_end + 1))
            _write(f"\0337{clear}\033[1;{new_end}r\0338")
        _sr_end = new_end
        return
    if new_end < old:
        d = old - new_end
        _write(f"\0337\033[1;{old}r\033[{old};1H" + "\n" * d + f"\033[1;{new_end}r\0338")
    else:
        d = new_end - old
        # insert d lines at the top of the area: everything moves down
        _write(f"\0337\033[1;{new_end}r\033[1;1H\033[{d}L\0338")
    _sr_end = new_end


def _draw_prompt(buf="", cursor_col=0, status_left="", status_right="", buf_lines=None, cursor_line=0):
    """Draw the fixed prompt area: separator + multiline input.

    Like Pi's editor: input area grows with content (up to 30% of terminal),
    scroll region shrinks to accommodate. Separator line has footer stats.

    Args:
        buf: Current line text (for single-line compat)
        cursor_col: Cursor column in current line
        status_left/right: Footer stats
        buf_lines: All input lines (multiline). If None, uses buf as single line.
        cursor_line: Which line the cursor is on (0-based)
    """
    global _sr_end, _sep_row, _input_row, _footer_left, _footer_right

    _note_output_row()
    if status_left or status_right:
        _footer_left = status_left
        _footer_right = status_right

    w = _term_cols
    h = _term_rows

    # Calculate editor height (Pi: 30% terminal, min 1, max based on content)
    if buf_lines and len(buf_lines) > 1:
        max_editor = max(5, h * 3 // 10)
        editor_lines = min(len(buf_lines), max_editor)
    else:
        editor_lines = 1

    # Layout: scroll_region (1..sr_end) | separator | editor lines
    new_sr_end = h - 1 - editor_lines  # 1 for separator + N for editor
    new_sep_row = new_sr_end + 1
    new_input_start = new_sep_row + 1

    # Update scroll region if it changed
    if new_sr_end != _sr_end:
        _set_region_bottom(new_sr_end)
        _sep_row = new_sep_row
        _input_row = new_input_start

    _write("\0337")  # save cursor

    _draw_separator()

    # Editor area
    if buf_lines and len(buf_lines) > 1:
        # Scroll within editor if more lines than visible
        max_vis = max(5, h * 3 // 10)
        if len(buf_lines) > max_vis:
            # Keep cursor visible
            start = max(0, min(cursor_line - max_vis + 1, len(buf_lines) - max_vis))
            if cursor_line < start:
                start = cursor_line
            visible = buf_lines[start:start + max_vis]
            vis_cursor_line = cursor_line - start
        else:
            visible = buf_lines
            vis_cursor_line = cursor_line

        for i, line in enumerate(visible):
            row = new_input_start + i
            prefix = _prompt() if i == 0 and (not buf_lines or len(buf_lines) <= max_vis or start == 0) else _pad()
            if i > 0 or (buf_lines and len(buf_lines) > max_vis and start > 0):
                prefix = _pad()  # continuation
            if i == 0 and start == 0:
                prefix = _prompt()
            _write(f"\033[{row};1H\033[2K{prefix}{line}")

        # Position cursor on the right line and column
        cursor_row = new_input_start + vis_cursor_line
        _write(f"\033[{cursor_row};{cursor_col + _pw() + 1}H")
    else:
        _write(f"\033[{new_input_start};1H\033[2K{_prompt()}{buf}")
        _write(f"\033[{new_input_start};{cursor_col + _pw() + 1}H")

    _write("\0338")  # restore cursor


def _move_to_input(buf="", cursor_col=0):
    """Move cursor to the input line for typing."""
    _note_output_row()
    _write(f"\033[{_input_row};{cursor_col + _pw() + 1}H")


def _scroll_print(text: str):
    """Print text in the scroll region (auto-scrolls when full)."""
    _write("\0337")                          # save cursor
    _write(f"\033[{_sr_end};1H")             # move to bottom of scroll region
    _write("\n")                             # scroll up one line
    _write(f"\033[{_sr_end};1H")             # back to bottom
    _write(text)
    _write("\0338")                          # restore cursor


# ── Spinner (in scroll region) ──

async def _start_spinner(message: str = "Working..."):
    global _spinner_task
    _stop_spinner()

    async def _spin():
        i = 0
        try:
            while True:
                frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
                _write(f"\033[{_sr_end};1H\033[2K  {_DIM_CYAN}{frame}{_RESET} {_DIM}{message}{_RESET} {_DIM}(Ctrl+C to interrupt){_RESET}")
                i += 1
                await asyncio.sleep(0.08)
        except asyncio.CancelledError:
            pass

    _spinner_task = asyncio.create_task(_spin())


# ── Busy indicator in the separator line (v1.24.40) ──
# The scroll-region spinner goes away at the first output; this one stays
# on the separator for the whole turn (thinking, tools, long silences),
# like "typing..." in Telegram. Drawn with save/restore cursor, so the
# streamed text is not disturbed.
_busy_task = None


def _start_busy(label: str = "Working…") -> None:
    global _busy_task
    _stop_busy(redraw=False)
    started = time.time()

    async def _spin():
        i = 0
        try:
            while True:
                frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
                secs = int(time.time() - started)
                text = f"{label} {secs}s · Ctrl+C to interrupt"
                label_s = f" {_DIM_CYAN}{frame}{_RESET} {_DIM}{text}{_RESET} "
                fill = max(0, _term_cols - _visible_len(label_s) - 2)
                _write(f"\0337\033[{_sep_row};1H\033[2K{_DIM}──{_RESET}{label_s}{_DIM}{'─' * fill}{_RESET}\0338")
                i += 1
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            pass

    try:
        _busy_task = asyncio.get_running_loop().create_task(_spin())
    except RuntimeError:
        _busy_task = None


def _stop_busy(redraw: bool = True) -> None:
    global _busy_task
    if _busy_task and not _busy_task.done():
        _busy_task.cancel()
    _busy_task = None
    if redraw:
        _write("\0337")
        _draw_separator()
        _write("\0338")


def _stop_spinner():
    global _spinner_task
    if _spinner_task and not _spinner_task.done():
        _spinner_task.cancel()
        _write(f"\033[{_sr_end};1H\033[2K")  # clear spinner line
    _spinner_task = None


# ── Markdown stream ──
_MD_BOLD = re.compile(r'\*\*(.+?)\*\*')
_MD_ITALIC = re.compile(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)')
_MD_CODE = re.compile(r'`([^`]+)`')
_MD_HEADING = re.compile(r'^(#{1,3})\s+(.+)$')
_MD_BULLET = re.compile(r'^(\s*)([-*+]|\d+[.)]) (.*)$')
_ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')
_BASE_INDENT = "  "  # 2 spaces — matches Pi's paddingX=1
# v1.24.39: the first line of each answer block starts with this marker
# (Claude Code style); the user's message starts with "> ".
_ANSWER_MARK = f"{_BOLD}●{_RESET} "
_answer_mark_pending = False


# The cursor sits on the blank line left after the echoed message: the
# first tool box goes right there instead of adding another blank line
# (v1.24.54; there was a double gap between the message and the box).
_after_echo = False


def _clear_echo_gap() -> None:
    global _after_echo
    _after_echo = False


def _mark_answer_block() -> None:
    """The next answer text line opens a new block and gets the marker
    (at the start of an answer and after each tool box)."""
    global _answer_mark_pending
    _answer_mark_pending = True


def _lead(prefix: str) -> str:
    """Put the answer marker in place of the base indent, once per block."""
    global _answer_mark_pending
    _clear_echo_gap()
    if _answer_mark_pending and prefix.startswith(_BASE_INDENT):
        _answer_mark_pending = False
        return _ANSWER_MARK + prefix[len(_BASE_INDENT):]
    return prefix


def _visible_len(s: str) -> int:
    """Length of string without ANSI escape codes."""
    return len(_ANSI_RE.sub('', s))


def _wrap_line(text: str, width: int, hang_indent: str = "") -> list[str]:
    """Word-wrap text to width, with hanging indent for continuation lines.

    First line is returned as-is (caller adds its own prefix).
    Continuation lines get hang_indent prepended.
    ANSI codes are preserved but not counted toward width.
    """
    if _visible_len(text) <= width:
        return [text]

    # Split into words, preserving ANSI codes attached to words
    words = text.split(' ')
    lines = []
    current = ""
    current_vis = 0
    hang_width = len(hang_indent)

    for word in words:
        word_vis = _visible_len(word)
        if not current:
            current = word
            current_vis = word_vis
        elif current_vis + 1 + word_vis <= width:
            current += " " + word
            current_vis += 1 + word_vis
        else:
            lines.append(current)
            current = word
            current_vis = word_vis
            width = _term_cols - hang_width  # continuation lines have less space

    if current:
        lines.append(current)

    # Add hanging indent to continuation lines
    return [lines[0]] + [hang_indent + ln for ln in lines[1:]] if len(lines) > 1 else lines


class _MarkdownStream:
    """Streaming markdown renderer with proper indentation and word wrap.

    Follows Pi's approach: base indent for all content, structured list
    indentation with depth tracking, wrapped continuation lines aligned
    to content start (not margin).
    """

    def __init__(self):
        self._buf = ""
        self._in_code_block = False
        self._list_depth = 0
        self._in_list = False
        self._last_was_blank = False
        self._blank_pending = False

    # Blank lines are held back until text follows (v1.24.56): whitespace
    # the model sends between tool calls, blank lines at the start or end
    # of an answer and runs of them showed as big empty stretches.
    def feed(self, chunk: str) -> None:
        self._buf += chunk
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if not line.strip() and not self._in_code_block:
                if not _answer_mark_pending:
                    self._blank_pending = True
                self._emit_line(line)        # list state only, writes nothing
                continue
            self._put_pending_blank()
            self._emit_line(line)
            _write("\n")

    def _put_pending_blank(self) -> None:
        if self._blank_pending:
            _write("\n")
            self._blank_pending = False

    def flush(self) -> None:
        if self._buf.strip():
            self._put_pending_blank()
            self._emit_line(self._buf)
        self._buf = ""

    def end_line(self) -> None:
        """Before a tool box: end a line still being written, drop held
        blank lines; the cursor is then at the start of an empty line."""
        if self._buf.strip():
            self._put_pending_blank()
            self._emit_line(self._buf)
            _write("\n")
        self._buf = ""
        self._blank_pending = False

    def reset(self) -> None:
        self._blank_pending = False
        self._buf = ""
        self._in_code_block = False
        self._list_depth = 0
        self._in_list = False
        self._last_was_blank = False

    def _style_inline(self, text: str) -> str:
        """Apply inline markdown styling (bold, code, italic)."""
        text = _MD_BOLD.sub(f'{_BOLD}\\1{_RESET}', text)
        text = _MD_CODE.sub(f'{_CODE}\\1{_RESET}', text)
        text = _MD_ITALIC.sub(f'{_ITALIC}\\1{_RESET}', text)
        return text

    def _write_wrapped(self, prefix: str, text: str, hang_indent: str) -> None:
        """Write text with prefix, word-wrapped with hanging indent."""
        styled = self._style_inline(text)
        prefix = _lead(prefix)
        first_width = _term_cols - _visible_len(prefix)
        wrapped = _wrap_line(styled, first_width, hang_indent)
        _write(prefix + wrapped[0])
        for cont_line in wrapped[1:]:
            _write("\n" + cont_line)

    def _emit_line(self, line: str) -> None:
        # Code blocks — no wrap
        if line.strip().startswith("```"):
            self._in_code_block = not self._in_code_block
            if self._in_code_block:
                lang = line.strip()[3:].strip()
                if lang:
                    _write(f"{_lead(_BASE_INDENT)}{_DIM}[{lang}]{_RESET}")
            return
        if self._in_code_block:
            _write(f"{_lead(_BASE_INDENT)}{_CODE}{line}{_RESET}")
            return

        # Headings
        m = _MD_HEADING.match(line)
        if m:
            self._in_list = False
            self._list_depth = 0
            prefix = _BASE_INDENT
            self._write_wrapped(f"{prefix}{_BOLD}", m.group(2) + _RESET, prefix)
            return

        # Horizontal rules
        if line.strip() in ("---", "***", "___"):
            self._in_list = False
            self._list_depth = 0
            return

        # Blank lines
        if not line.strip():
            if self._last_was_blank:
                self._in_list = False
                self._list_depth = 0
            self._last_was_blank = True
            _write("")
            return
        after_blank = self._last_was_blank
        self._last_was_blank = False

        # List items
        bm = _MD_BULLET.match(line)
        if bm:
            leading = bm.group(1)
            marker = bm.group(2)
            content = bm.group(3)
            depth = len(leading) // 2
            self._in_list = True
            self._list_depth = depth

            indent = _BASE_INDENT + "  " * depth
            if marker in ("-", "*", "+"):
                bullet = "• "
            else:
                bullet = f"{marker} "
            # Hanging indent = indent + spaces matching bullet width
            hang = indent + " " * len(bullet)
            prefix = f"{indent}{_DIM_CYAN}{bullet}{_RESET}"
            self._write_wrapped(prefix, content, hang)
            return

        # Text after a blank line that is not indented ends the list
        # (v1.24.39: it was kept at the list's indent until a second blank).
        if self._in_list and after_blank and not line[:1].isspace():
            self._in_list = False
            self._list_depth = 0

        # Continuation text inside a list
        if self._in_list:
            indent = _BASE_INDENT + "  " * self._list_depth + "  "
            # The line's own leading spaces are replaced by the list indent
            self._write_wrapped(indent, line.lstrip(), indent)
            return

        # Regular paragraph text
        self._write_wrapped(_BASE_INDENT, line, _BASE_INDENT)


# ── Slash commands ──
_SLASH_COMMANDS = [
    "/help", "/models", "/status", "/memory",
    "/clear", "/cost", "/context", "/exit",
]
# syne node cli (v1.24.38): only these work there. run_cli swaps the list
# in place so Tab completion offers what the mode really has.
_REMOTE_SLASH_COMMANDS = ["/help", "/new", "/cd", "/copy", "/update", "/token", "/server", "/cost", "/exit"]
# Set by run_cli in node mode: "!" and "@" work there (v1.24.49).
_remote_cli = False
# /server (v1.25.16): tools, abilities and @files go to the server until
# /exit, like ssh. The prompt shows [server] the whole time.
_server_mode = False
_SERVER_MARK = "[server]"


def _prompt() -> str:
    """The prompt mark: "> ", or "[server] > " in server mode."""
    return f"\033[1;33m{_SERVER_MARK}\033[0m > " if _server_mode else "> "


def _pw() -> int:
    """Visible width of the prompt mark."""
    return len(_SERVER_MARK) + 3 if _server_mode else 2


def _pad() -> str:
    return " " * _pw()


# v1.25.19 (Riyo, 23 Dec 2026): in server mode the only command is /exit;
# the others act on this machine and would blur where the user works.
_SERVER_COMMANDS = ["/exit"]
_SERVER_ONLY_EXIT = "In server mode only /exit works. /exit first for other commands."


def _commands() -> list:
    """The /commands of the current mode."""
    return _SERVER_COMMANDS if _server_mode else _SLASH_COMMANDS


def _cmd_hint(cmd: str) -> str:
    """One-line description of a command (or of "!" / "@") in this mode."""
    if _server_mode and cmd == "/exit":
        return "Back to this machine"
    return _COMMAND_HINTS.get(cmd, "")

# One-line descriptions, shown above the prompt while a /command is typed.
_COMMAND_HINTS = {
    "/help": "Show all commands and keys",
    "/status": "Show agent status",
    "/models": "Switch model",
    "/memory": "Search memories",
    "/clear": "Clear conversation history",
    "/context": "Show context usage",
    "/new": "Start a new conversation in this folder",
    "/cd": "Move to another folder and its conversation (/cd ~/project)",
    "/copy": "Copy the last answer (/copy 2 = its second code block)",
    "!": "Run a command here; Syne sees the output with your next message",
    "@": "Attach one file: type part of its name (a folder leads to its files)",
    "/update": "Update Syne on this machine",
    "/token": "Replace this machine's node token and address",
    "/cost": "Show token usage of this session",
    "/server": "Work on the server: tools, abilities and @files go there (/exit comes back)",
    "/exit": "Exit the CLI (in server mode: back to this machine)",
}


def _complete_path(typed: str, dirs_only: bool) -> str:
    """Complete a path as typed (relative, ~ or absolute): one match gives
    the whole name ("/" after a folder, " " after a file), several their
    common start. Hidden entries only when the name typed starts with a dot."""
    head, part = os.path.split(typed)
    base = os.path.expanduser(head) if head else "."
    try:
        entries = [(e.name, e.is_dir()) for e in os.scandir(base)
                   if e.name.startswith(part)
                   and (part.startswith(".") or not e.name.startswith("."))]
    except OSError:
        return typed
    if dirs_only:
        entries = [x for x in entries if x[1]]
    if not entries:
        return typed
    entries.sort()
    if len(entries) == 1:
        name, is_dir = entries[0]
        done = name + ("/" if is_dir else " ")
    else:
        done = os.path.commonprefix([n for n, _ in entries])
    return os.path.join(head, done) if head else done


def _complete_dir(buf: str) -> str:
    """Tab after "/cd ": complete the folder name."""
    return "/cd " + _complete_path(buf[4:], dirs_only=True)


def _complete_mention(buf: str) -> str:
    """Tab on a word starting with "@": complete the file or folder path."""
    cut = max(buf.rfind(" "), buf.rfind("\n")) + 1
    word = buf[cut:]
    if not word.startswith("@"):
        return buf
    return buf[:cut] + "@" + _complete_path(word[1:], dirs_only=False)


# ── "@" file suggestions, like Claude Code (v1.24.51) ──
_HINT_GRAY = "\033[38;5;242m"   # hint text that should not compete with the prompt
_HINT_SEL = "\033[48;5;237m\033[38;5;252m"   # chosen hint: dark grey bar, light text
_SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache",
              ".pytest_cache", ".tox", "dist", "build", ".idea", ".cache"}
_project_cache: dict[str, tuple[float, list[str]]] = {}
_MENTION_AT_END = re.compile(r'(?:^|\s)@([^\s"]*)$')
# "@" keeps this many matches (v1.24.62; 8 before): the list scrolls, more
# than this means typing more of the name.
_MENTION_LIMIT = 100


def _project_files(cwd: str) -> list[str]:
    """Files and folders under cwd, relative ("a/b.py", folders end with
    "/"), for "@" suggestions. git's list when cwd is in a repository
    (ignored files left out), otherwise a walk without hidden and build
    folders; at most 20000 files, kept for 15 seconds."""
    import subprocess
    now = time.time()
    hit = _project_cache.get(cwd)
    if hit and now - hit[0] < 15:
        return hit[1]
    files: list[str] = []
    try:
        r = subprocess.run(["git", "-C", cwd, "ls-files", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, text=True, timeout=3)
        if r.returncode == 0:
            files = [f for f in r.stdout.splitlines() if f][:20000]
    except Exception:
        files = []
    if not files:
        for root, dirs, names in os.walk(cwd):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
            rel = os.path.relpath(root, cwd)
            for n in sorted(names):
                if not n.startswith("."):
                    files.append(n if rel == "." else os.path.join(rel, n))
            if len(files) >= 20000:
                break
    folders = sorted({os.path.dirname(f) + "/" for f in files if os.path.dirname(f)})
    # every parent folder too ("a/b/c.py" gives "a/" and "a/b/")
    more = set()
    for d in folders:
        parts = d.rstrip("/").split("/")
        for i in range(1, len(parts)):
            more.add("/".join(parts[:i]) + "/")
    entries = sorted(set(folders) | more) + files
    _project_cache[cwd] = (now, entries)
    return entries


def _path_suggestions(typed: str, cwd: str, limit: int = _MENTION_LIMIT) -> list[str]:
    """What "@typed" may mean. With a "/" or "~" in it: the entries of that
    folder starting with the rest (like a shell). Otherwise every file and
    folder of the project whose path contains it, best first: name starts
    with it, then name contains it, then path contains it; shorter first."""
    if "/" in typed or typed.startswith("~"):
        head, part = os.path.split(typed)
        base = os.path.join(cwd, os.path.expanduser(head)) if head else cwd
        try:
            entries = [(e.name, e.is_dir()) for e in os.scandir(base)
                       if e.name.lower().startswith(part.lower())
                       and (part.startswith(".") or not e.name.startswith("."))
                       and not (e.name in _SKIP_DIRS and e.name != part)]
        except OSError:
            return []
        entries.sort(key=lambda x: (not x[1], x[0].lower()))
        return [os.path.join(head, n) + ("/" if d else "") for n, d in entries[:limit]]
    entries = _project_files(cwd)
    if not typed:
        top = [e for e in entries if "/" not in e.rstrip("/")]
        return sorted(top, key=lambda e: (not e.endswith("/"), e.lower()))[:limit]
    q = typed.lower()
    scored = []
    for e in entries:
        low = e.lower()
        if q not in low:
            continue
        name = os.path.basename(low.rstrip("/"))
        rank = 0 if name.startswith(q) else 1 if q in name else 2
        scored.append((rank, len(e), e))
    scored.sort()
    return [e for _, _, e in scored[:limit]]


def _mention_choices(buf: str, cursor: int, limit: int = _MENTION_LIMIT) -> list[str]:
    """Suggestions for the "@word" being typed at the cursor (node mode)."""
    if not _remote_cli or cursor != len(buf):
        return []
    m = _MENTION_AT_END.search(buf)
    if not m:
        return []
    return _path_suggestions(m.group(1), os.getcwd(), limit)


def _insert_mention(buf: str, choice: str) -> str:
    """Put the chosen path in place of the "@word" at the end; a file gets
    a space after it, a folder does not (to go on into it)."""
    m = _MENTION_AT_END.search(buf)
    start = m.start(1) - 1 if m else len(buf)
    if any(c.isspace() for c in choice):
        return buf[:start] + f'@"{choice}" '
    return buf[:start] + "@" + choice + ("" if choice.endswith("/") else " ")


def _cd_choices(buf: str, cursor: int) -> list[str]:
    """Folders for the "/cd path" being typed (v1.24.53), like "@": the
    folders of the typed parent starting with the rest of the name."""
    if not _remote_cli or cursor != len(buf) or not buf.startswith("/cd ") or "\n" in buf:
        return []
    typed = buf[4:]
    if typed.startswith(('"', "'")):
        return []
    head, part = os.path.split(typed)
    base = os.path.join(os.getcwd(), os.path.expanduser(head)) if head else os.getcwd()
    try:
        names = sorted((e.name for e in os.scandir(base)
                        if e.is_dir() and e.name.lower().startswith(part.lower())
                        and (part.startswith(".") or not e.name.startswith("."))
                        and not (e.name in _SKIP_DIRS and e.name != part)),
                       key=str.lower)
    except OSError:
        return []
    return [os.path.join(head, n) + "/" for n in names]   # every one (v1.24.62)


def _insert_cd(choice: str) -> str:
    return f'/cd "{choice}"' if any(c.isspace() for c in choice) else "/cd " + choice


def _cd_target(arg: str, cwd: str) -> str:
    """Folder /cd goes to: ~ expanded, relative to the current folder,
    no argument = home."""
    arg = arg.strip()
    if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in "'\"":
        arg = arg[1:-1]
    path = os.path.expanduser(arg or "~")
    return os.path.normpath(os.path.join(cwd, path))


def _short_path(path: str) -> str:
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if path == home or path.startswith(home + os.sep) else path


# Hint list selection (v1.24.50): Up/Down move it, Enter runs the command,
# Tab puts it in the input. Reset whenever the list changes.
_hint_sel = 0
_hint_last: list[str] = []
_hint_moved = False   # an arrow was pressed in the current list
_hint_top = 0         # first row of the list on screen (v1.24.62: the list scrolls)
# Commands that want an argument: Enter fills "/cd " instead of running it.
_ARG_COMMANDS = {"/cd"}


def _slash_hints(buf: str) -> list[str]:
    """The /command hints that can be chosen with the arrows."""
    # all of them (v1.24.62): the list scrolls
    return _command_hints(buf) if buf.startswith("/") else []


def _command_hints(buf: str) -> list[str]:
    """Commands matching what is typed: shown while the input is a single
    word starting with "/" (v1.24.38); in node mode also a lone "!" and a
    word that is just "@" (v1.24.49)."""
    if _remote_cli and buf == "!":
        return ["!"]
    if _remote_cli and "\n" not in buf and (buf == "@" or buf.endswith(" @")):
        return ["@"]
    if not buf.startswith("/") or " " in buf or "\n" in buf:
        return []
    return [c for c in _commands() if c.startswith(buf.lower())]

# ── Token usage ──
class _SessionUsage:
    __slots__ = ("total_in", "total_out")
    def __init__(self):
        self.total_in = 0
        self.total_out = 0

_session_usage = _SessionUsage()


def _short_model_name(model: str) -> str:
    name = model
    name = re.sub(r'-preview(-\d{2}-\d{2})?$', '', name)
    name = re.sub(r'-\d{6,}$', '', name)
    name = re.sub(r'-\d{4}$', '', name)
    return name


def _format_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1_000:.1f}K"
    return f"{n:,}"


# ── Tool activity labels ──
_TOOL_LABELS = {
    "read_source": "Read", "file_read": "Read", "file_write": "Write",
    "exec": "Run", "db_query": "Query", "fetch_url": "Fetch",
    "web_search": "Search", "send_message": "Send", "send_file": "SendFile",
    "send_voice": "Voice", "send_reaction": "React",
    "manage_schedule": "Schedule", "update_config": "Config",
    "update_ability": "Ability", "memory_search": "MemSearch",
    "memory_add": "MemAdd",
}

_last_tool_key = ""


def _format_tool_activity(name: str, args: dict, result_preview: str) -> None:
    """Display tool call in Pi style: bold title, accent path, background tint."""
    global _last_tool_key
    _stop_spinner()

    dedup_key = f"{name}:{list(args.values())[:1]}"
    if dedup_key == _last_tool_key:
        return
    _last_tool_key = dedup_key

    # Build Pi-style tool header: "bold_label accent_arg"
    label = _TOOL_LABELS.get(name, name)
    arg_hint = ""
    if args:
        for key in ("path", "file_path", "file", "command", "query", "action", "url", "name", "key"):
            if key in args:
                v = str(args[key])
                if len(v) > 80:
                    v = v[:77] + "..."
                arg_hint = v
                break
        if not arg_hint:
            v = str(list(args.values())[0])
            if len(v) > 80:
                v = v[:77] + "..."
            arg_hint = v

    # Determine result state and background (Pi: pending/success/error)
    preview = result_preview.strip().replace("\n", " ")
    if len(preview) > 100:
        preview = preview[:97] + "..."
    is_error = preview.lower().startswith("error") if preview else False
    bg = _BG_TOOL_ERROR if is_error else _BG_TOOL_SUCCESS

    w = _term_width()
    pad = w - 4  # content area width

    # Pi style: shell → "$ command", read → "read path"
    if name in ("exec", "shell") and arg_hint:
        header_text = f" {_BOLD}$ {arg_hint}{_RESET}"
    elif arg_hint:
        header_text = f" {_BOLD}{label.lower()}{_RESET} {_ACCENT}{arg_hint}{_RESET}"
    else:
        header_text = f" {_BOLD}{label.lower()}{_RESET}"

    # Render with background tint (Pi: toolSuccessBg / toolErrorBg)
    global _after_echo
    lead = "" if _after_echo else "\n"
    _after_echo = False
    _write(f"{lead}  {bg}{' ' * pad}{_BG_RESET}\n")  # top padding line
    _write(f"  {bg}{header_text}{' ' * max(0, pad - _visible_len(header_text))}{_BG_RESET}\n")
    if preview:
        preview_color = _FG_ERROR if is_error else _DIM
        preview_text = f" {preview_color}{preview}{_RESET}"
        _write(f"  {bg}{preview_text}{' ' * max(0, pad - _visible_len(preview_text))}{_BG_RESET}\n")
    _write(f"  {bg}{' ' * pad}{_BG_RESET}\n")  # bottom padding line
    _mark_answer_block()  # text after a tool starts a new answer block


# ══════════════════════════════════════════════════════════════════════════════
# Raw terminal input — reads keys in the fixed prompt area
# ══════════════════════════════════════════════════════════════════════════════

# Bracketed paste (v1.24.38): with \x1b[?2004h the terminal wraps pasted
# text in these markers, so a multi-line paste is inserted as text instead
# of each newline acting as Enter.
_PASTE_START = b"\x1b[200~"
_PASTE_END = b"\x1b[201~"


def _read_paste(fd: int) -> str:
    """Read pasted bytes up to the end marker; newlines are kept as text."""
    data = b""
    while _PASTE_END not in data:
        if not _in_ready(fd, 2.0):
            break  # end marker never came: keep what arrived
        chunk = _in_read(fd, 4096)
        if not chunk:
            break
        data += chunk
    data = data.split(_PASTE_END, 1)[0]
    text = data.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _clipboard_text() -> str:
    """The desktop clipboard for Ctrl+V. Terminals paste with Ctrl+Shift+V
    (or right click); Ctrl+V reaches the program, so it is read here with
    whatever tool the system has. Empty over SSH / without a desktop."""
    import shutil
    import subprocess
    for cmd in (["wl-paste", "-n"], ["xclip", "-selection", "clipboard", "-o"],
                ["xsel", "-b", "-o"], ["pbpaste"]):
        if shutil.which(cmd[0]):
            try:
                out = subprocess.run(cmd, capture_output=True, timeout=2).stdout
            except Exception:
                continue
            if out:
                return out.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return ""


# ── Pasting images and files (v1.24.49) ──
_IMAGE_MIMES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".gif": "image/gif", ".webp": "image/webp"}
_DOC_MIMES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".doc": "application/msword",
    ".xls": "application/vnd.ms-excel",
    ".ppt": "application/vnd.ms-powerpoint",
}
_pasted_images: list[tuple[bytes, str]] = []   # [Image #N] -> (bytes, mime)


def _clip_run(cmd: list[str]) -> bytes:
    import subprocess
    try:
        return subprocess.run(cmd, capture_output=True, timeout=3).stdout or b""
    except Exception:
        return b""


def _clipboard_types() -> tuple[list[str], str]:
    """Types offered by the clipboard and the tool that reads them."""
    import shutil
    if shutil.which("wl-paste"):
        return _clip_run(["wl-paste", "--list-types"]).decode(errors="replace").split(), "wl-paste"
    if shutil.which("xclip"):
        return (_clip_run(["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"])
                .decode(errors="replace").split(), "xclip")
    return [], ""


def _clipboard_get(tool: str, mime: str) -> bytes:
    if tool == "wl-paste":
        return _clip_run(["wl-paste", "-n", "-t", mime])
    return _clip_run(["xclip", "-selection", "clipboard", "-t", mime, "-o"])


def _clipboard_tool_missing() -> str:
    """The package to install when no clipboard tool is there, else ""."""
    import shutil
    if any(shutil.which(t) for t in ("wl-paste", "xclip", "xsel", "pbpaste")):
        return ""
    return "wl-clipboard" if os.environ.get("WAYLAND_DISPLAY") else "xclip"


_clip_hint_shown = False


def _mention_for(path: str) -> str:
    shown = _short_path(path)
    return f'@"{shown}"' if any(c.isspace() for c in shown) else f"@{shown}"


def _clipboard_paste() -> str:
    """Ctrl+V. In node mode an image on the clipboard becomes [Image #N]
    (a screenshot copied with Ctrl+PrtSc), files copied in a file manager
    become @mentions; otherwise the clipboard's text."""
    if _remote_cli:
        types, tool = _clipboard_types()
        for mime in ("image/png", "image/jpeg", "image/webp", "image/gif"):
            if mime in types:
                data = _clipboard_get(tool, mime)
                if data:
                    _pasted_images.append((data, mime))
                    return f"[Image #{len(_pasted_images)}]"
        if "text/uri-list" in types:
            mentions = _uris_to_mentions(_clipboard_get(tool, "text/uri-list").decode(errors="replace"))
            if mentions:
                return mentions
    return _clipboard_text()


def _uris_to_mentions(text: str) -> str:
    from urllib.parse import unquote, urlparse
    paths = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("file://"):
            path = unquote(urlparse(line).path)
            if os.path.isfile(path):
                paths.append(path)
    return " ".join(_mention_for(p) for p in paths)


def _paste_paths_as_mentions(text: str) -> str:
    """A file dragged onto the terminal arrives as a pasted path (maybe
    quoted, or as file://); in node mode it becomes an @mention."""
    if not _remote_cli:
        return text
    t = text.strip()
    if not t or "\n" in t:
        return _uris_to_mentions(t) or text if t.startswith("file://") else text
    if t.startswith("file://"):
        return _uris_to_mentions(t) or text
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        t = t[1:-1]
    t = t.replace("\\ ", " ")
    path = os.path.expanduser(t)
    if os.path.isabs(path) and os.path.isfile(path):
        return _mention_for(path) + " "
    return text


def _read_key(fd: int) -> tuple[str, str]:
    """Read one key press from raw fd. Returns (key_name, char_data)."""
    ch = _in_read(fd, 1)
    if not ch:
        return ("eof", "")
    b = ch[0]

    if b == 0x1b:  # ESC — start of escape sequence
        # Check for more bytes (timeout 50ms)
        if _in_ready(fd, 0.05):
            seq = ch
            while _in_ready(fd, 0.01):
                seq += _in_read(fd, 1)
                if seq == _PASTE_START:
                    return ("paste", _paste_paths_as_mentions(_read_paste(fd)))
            s = seq.decode("utf-8", errors="ignore")
            if s == "\x1b[A": return ("up", "")
            if s == "\x1b[B": return ("down", "")
            if s == "\x1b[C": return ("right", "")
            if s == "\x1b[D": return ("left", "")
            if s == "\x1b[H": return ("home", "")
            if s == "\x1b[F": return ("end", "")
            if s == "\x1b[3~": return ("delete", "")
            # Shift+Enter — all formats (Pi keys.ts):
            # Kitty CSI u: \x1b[13;2u
            # Kitty functional: \x1b[13;2~
            # xterm modifyOtherKeys: \x1b[27;2;13~
            # Kitty custom map: \x1b\r (ESC + CR)
            if s == "\x1b[13;2u": return ("shift-enter", "")
            if s == "\x1b[13;2~": return ("shift-enter", "")
            if s == "\x1b[27;2;13~": return ("shift-enter", "")
            if s == "\x1b\r": return ("shift-enter", "")
            return ("esc-seq", s)
        return ("escape", "")

    if b == 0x0d:  # Enter (CR)
        return ("enter", "")
    if b == 0x0a:  # LF — Ghostty shift+enter mapping
        return ("shift-enter", "")
    if b == 0x7f or b == 0x08:  # Backspace
        return ("backspace", "")
    if b == 0x03:  # Ctrl+C
        return ("ctrl-c", "")
    if b == 0x04:  # Ctrl+D
        return ("ctrl-d", "")
    if b == 0x09:  # Tab
        return ("tab", "")
    if b == 0x01:  # Ctrl+A (home)
        return ("home", "")
    if b == 0x05:  # Ctrl+E (end)
        return ("end", "")
    if b == 0x0b:  # Ctrl+K (kill to end)
        return ("ctrl-k", "")
    if b == 0x15:  # Ctrl+U (kill line)
        return ("ctrl-u", "")
    if b == 0x16:  # Ctrl+V: paste from the clipboard (v1.24.38)
        return ("paste", _clipboard_paste())

    # Multi-byte UTF-8
    if b >= 0x80:
        needed = 1 if b < 0xe0 else (2 if b < 0xf0 else 3)
        more = _in_read(fd, needed)
        return ("char", (ch + more).decode("utf-8", errors="ignore"))

    if b >= 0x20:
        return ("char", chr(b))

    return ("unknown", "")


def _buf_cursor_info(buf: str, cursor: int):
    """Get logical line cursor info: (lines, line_index, col_in_line)."""
    lines = buf.split("\n")
    pos = 0
    for i, ln in enumerate(lines):
        if pos + len(ln) >= cursor:
            return lines, i, cursor - pos
        pos += len(ln) + 1
    return lines, len(lines) - 1, len(lines[-1]) if lines else 0


def _layout_visual_lines(buf: str, wrap_width: int):
    """Build visual lines from buffer with word wrapping.

    Returns list of (text, logical_line_idx, col_start) tuples and
    a mapping from buffer cursor position to (visual_line, visual_col).
    """
    logical_lines = buf.split("\n")
    visual = []  # (text, logical_idx, col_start_in_logical)

    for li, line in enumerate(logical_lines):
        if not line or wrap_width <= 0:
            visual.append(("", li, 0))
            continue
        col = 0
        while col < len(line):
            chunk = line[col:col + wrap_width]
            visual.append((chunk, li, col))
            col += len(chunk)
        if col == 0:
            visual.append(("", li, 0))

    return visual, logical_lines


def _find_visual_cursor(visual_lines, logical_lines, cursor: int):
    """Find (visual_line_idx, visual_col) for a buffer cursor position."""
    # Find logical line and col
    pos = 0
    cur_logical = 0
    cur_col = 0
    for i, ln in enumerate(logical_lines):
        if pos + len(ln) >= cursor:
            cur_logical = i
            cur_col = cursor - pos
            break
        pos += len(ln) + 1
    else:
        cur_logical = len(logical_lines) - 1
        cur_col = len(logical_lines[-1]) if logical_lines else 0

    # Find matching visual line
    for vi, (text, li, col_start) in enumerate(visual_lines):
        if li == cur_logical and col_start <= cur_col < col_start + max(len(text), 1):
            return vi, cur_col - col_start
        if li == cur_logical and col_start <= cur_col and col_start + len(text) == cur_col:
            # Cursor at end of this visual line segment
            # Check if next visual line is a continuation of same logical line
            if vi + 1 < len(visual_lines) and visual_lines[vi + 1][1] == li:
                continue  # cursor belongs to next visual line
            return vi, cur_col - col_start

    # Fallback: last visual line
    if visual_lines:
        last = visual_lines[-1]
        return len(visual_lines) - 1, cur_col - last[2]
    return 0, 0


def _draw_separator():
    """Draw separator line with cached footer stats."""
    w = _term_cols
    if _footer_left or _footer_right:
        _fr = _footer_right or ""
        _fr_vis = _visible_len(_fr) if _fr else 0
        if _footer_left:
            _fl_vis = _visible_len(_footer_left)
            _mid = w - _fl_vis - _fr_vis - 4
            if _mid < 4:
                _mid = 4
            _sep = f"{_DIM}──{_RESET} {_footer_left} {_DIM}{'─' * _mid}{_RESET} {_DIM}{_fr}{_RESET}"
        else:
            _fill = w - _fr_vis - 2
            if _fill < 1:
                _fill = 1
            _sep = f"{_DIM}{'─' * _fill}{_RESET} {_DIM}{_fr}{_RESET}"
        _write(f"\033[{_sep_row};1H\033[2K{_sep}")
    else:
        _write(f"\033[{_sep_row};1H\033[2K{_DIM}{'─' * w}{_RESET}")


_prev_editor_height = 1  # track for clearing leftover rows


def _redraw_input(buf: str, cursor: int):
    """Redraw the editor area with word wrapping (Pi-style)."""
    global _sr_end, _sep_row, _input_row, _prev_editor_height

    h = _term_rows
    w = _term_cols
    wrap_width = max(1, w - _pw())  # width of the prompt mark

    visual, logical = _layout_visual_lines(buf, wrap_width)
    vis_cursor, vis_col = _find_visual_cursor(visual, logical, cursor)

    max_editor = max(5, h * 3 // 10)
    editor_lines = min(len(visual), max_editor)
    if editor_lines < 1:
        editor_lines = 1

    # Hints sit between the separator and the input: /commands (v1.24.38),
    # the "!" / "@" explanation, "@" file suggestions (v1.24.51)
    info = _command_hints(buf)
    paths = _mention_choices(buf, cursor, _MENTION_LIMIT + 1)
    paths_more = len(paths) > _MENTION_LIMIT
    paths = paths[:_MENTION_LIMIT]
    folders = _cd_choices(buf, cursor)
    if folders:
        rows = [(f, "", "dir") for f in folders]
        choices = folders
    elif buf.startswith("/"):
        rows = [(c, _cmd_hint(c), "cmd") for c in info]
        choices = info if len(info) > 1 else []
    else:
        rows = [(c, _cmd_hint(c), "info") for c in info]
        rows += [(pth, "folder" if pth.endswith("/") else "", "path") for pth in paths]
        choices = paths
    # The list scrolls (v1.24.62; before, it was cut at a third of the
    # screen and the arrows could choose rows that were not shown): a
    # window of at most a third of the screen follows the chosen row, and
    # a grey line below it tells how many rows are above and below.
    global _hint_sel, _hint_last, _hint_moved, _hint_top
    if choices != _hint_last:
        _hint_sel, _hint_last, _hint_moved, _hint_top = 0, list(choices), False, 0
    _hint_sel = min(_hint_sel, max(0, len(choices) - 1))
    pad = max((len(c) for c, _, k in rows if k != "path"), default=0) + 2
    room = max(0, h // 3)
    more_line = ""
    if room and (len(rows) > room or (paths_more and choices is paths)):
        at = len(rows) - len(choices) + _hint_sel if choices else 0
        top = min(max(_hint_top, at - room + 1), at)
        top = max(0, min(top, len(rows) - room))
        _hint_top = top
        above, below = top, max(0, len(rows) - top - room)
        rows = rows[top:top + room]
        parts = ([f"↑ {above} more"] if above else []) + ([f"↓ {below} more"] if below else [])
        if paths_more and choices is paths:
            parts.append(f"over {_MENTION_LIMIT} matches, type more to narrow")
        more_line = "  " + "  ".join(parts)
    else:
        rows = rows[:room]
    n_hints = len(rows) + (1 if more_line else 0)

    new_sr_end = h - 1 - editor_lines - n_hints
    new_sep_row = new_sr_end + 1
    new_input_start = new_sep_row + 1 + n_hints

    # Update scroll region if changed
    if new_sr_end != _sr_end or new_input_start != _input_row:
        # The conversation moves with the prompt area's top edge: up when
        # hints or input lines appear, back down when they go (v1.24.50;
        # the hints were drawn over the last lines and left a blank band).
        _set_region_bottom(new_sr_end)
        _sep_row = new_sep_row
        _input_row = new_input_start

    _draw_separator()

    for i, (label, desc, kind) in enumerate(rows):
        row = new_sep_row + 1 + i
        chosen = bool(choices) and kind != "info" and label == choices[_hint_sel]
        if kind == "path":
            line = f"  @{label}" + (f"  {desc}" if desc else "")
        elif kind == "dir":
            line = f"  {label}"
        else:
            line = f"  {label:<{pad}}{desc}"
        line = line[:max(1, w - 1)]
        if chosen:
            # the chosen one: marker on a dark grey background (v1.24.52;
            # inverted colours gave a white bar that fought the prompt)
            sel = ("› " + line[2:])[:max(1, w - 1)]
            _write(f"\033[{row};1H\033[2K{_HINT_SEL}{sel}{_RESET}")
        else:
            # Hints in dark grey so they do not compete with the prompt:
            # "!"/"@" and file suggestions (v1.24.51), /commands too (v1.24.52)
            _write(f"\033[{row};1H\033[2K{_HINT_GRAY}{line}{_RESET}")

    if more_line:
        _write(f"\033[{new_sep_row + 1 + len(rows)};1H\033[2K{_HINT_GRAY}{more_line[:max(1, w - 1)]}{_RESET}")

    # Scroll to keep cursor visible
    if len(visual) > max_editor:
        start = max(0, min(vis_cursor - max_editor + 1, len(visual) - max_editor))
        if vis_cursor < start:
            start = vis_cursor
        visible = visual[start:start + max_editor]
        vis_cursor_row = vis_cursor - start
    else:
        visible = visual
        vis_cursor_row = vis_cursor
        start = 0

    for i, (text, li, col_start) in enumerate(visible):
        row = new_input_start + i
        # First visual line of first logical line gets "> ", rest get "  "
        if li == 0 and col_start == 0 and (start == 0 or i == 0 and start == 0):
            prefix = _prompt()
        else:
            prefix = _pad()
        # Only show "> " for the very first visual line
        if start + i == 0:
            prefix = _prompt()
        else:
            prefix = _pad()
        _write(f"\033[{row};1H\033[2K{prefix}{text}")

    # Clear leftover rows from previous taller editor
    clear_from = new_input_start + len(visible)
    clear_to = new_input_start + _prev_editor_height
    for row in range(clear_from, min(clear_to, h) + 1):
        _write(f"\033[{row};1H\033[2K")

    _prev_editor_height = editor_lines

    cursor_row = new_input_start + vis_cursor_row
    _write(f"\033[{cursor_row};{vis_col + _pw() + 1}H")


def _reset_editor_to_single():
    """Reset scroll region back to single-line prompt layout."""
    global _sr_end, _sep_row, _input_row
    h = _term_rows
    w = _term_cols
    # The rows the taller editor / command hints used go back to the
    # conversation, which scrolls down into them (v1.24.50: they were
    # blanked, leaving a gap above the next message).
    _set_region_bottom(h - 2)
    _sep_row = h - 1
    _input_row = h
    # Clear the prompt area rows
    _write(f"\033[{_sep_row};1H\033[2K{_DIM}{'─' * w}{_RESET}")
    _write(f"\033[{_input_row};1H\033[2K")
    # Clear any extra rows that were part of the multiline editor
    for row in range(_input_row + 1, h + 1):
        _write(f"\033[{row};1H\033[2K")
    _to_output()


# ── Typing while an answer runs (v1.25.27, Riyo 28 Dec 2026) ──
# The key reader only ran at the prompt, so keys typed during a turn were
# echoed by the terminal in the middle of the answer. Now, during a turn,
# keys go to the prompt line; Enter queues the message, and queued messages
# are sent one by one when the answer is done. Text not sent yet comes back
# in the prompt.
_queued: list[str] = []
_typed_ahead = ""


class _TypeAhead:
    """Key reader for the prompt line while a turn runs. cbreak mode: no
    echo, keys one by one, Ctrl+C still interrupts the turn."""

    def __init__(self) -> None:
        self._thread = None
        self._stop = _threading.Event()
        self._old = None

    def start(self) -> None:
        if self._thread is not None:
            return
        try:
            fd = sys.stdin.fileno()
            if not os.isatty(fd):
                return
            self._old = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            # Enter stays CR, so Ctrl+J (LF) is a new line as at the prompt
            mode = termios.tcgetattr(fd)
            mode[0] &= ~termios.ICRNL
            termios.tcsetattr(fd, termios.TCSANOW, mode)
        except Exception:
            self._old = None
            return
        _write("\033[?2004h")
        self._stop.clear()
        self._draw()
        self._thread = _threading.Thread(target=self._run, args=(fd,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        t, self._thread = self._thread, None
        if t is None:
            return
        self._stop.set()
        t.join(timeout=1.0)
        if self._old is not None:
            try:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old)
            except Exception:
                pass
            self._old = None

    def _draw(self) -> None:
        global _typed_ahead
        n = len(_queued)
        tag = f"{_DIM}[{n} queued]{_RESET} " if n else ""
        tag_w = (len(f"[{n} queued]") + 1) if n else 0
        room = max(1, _term_cols - _pw() - tag_w - 1)
        shown = _typed_ahead.replace("\n", "\u23ce")[-room:]
        _write(f"\0337\033[{_input_row};1H\033[2K{tag}{_prompt()}{shown}\0338")

    def _run(self, fd: int) -> None:
        global _typed_ahead
        import codecs
        dec = codecs.getincrementaldecoder("utf-8")(errors="ignore")
        pending = b""
        in_paste = False
        while not self._stop.is_set():
            try:
                if not select.select([fd], [], [], 0.1)[0]:
                    continue
                data = os.read(fd, 1024)
            except Exception:
                return
            if not data:
                return
            pending += data
            changed = False
            while pending:
                if pending.startswith(b"\x1b[200~"):
                    in_paste, pending = True, pending[6:]
                    continue
                if pending.startswith(b"\x1b[201~"):
                    in_paste, pending = False, pending[6:]
                    continue
                b = pending[0]
                if pending.startswith(b"\x1b\r"):
                    # Alt+Enter: a new line, as at the prompt
                    pending = pending[2:]
                    _typed_ahead += "\n"
                    changed = True
                    continue
                if b == 0x1b:
                    # an escape sequence (arrows and the like): skipped
                    if re.fullmatch(rb"\x1b(\[[0-9;?]*[ -/]*)?", pending):
                        break   # incomplete: wait for the rest
                    m = re.match(rb"\x1b(\[[0-9;?]*[ -/]*[@-~]|O.|.)", pending, re.S)
                    pending = pending[m.end():]
                    continue
                pending = pending[1:]
                if b == 0x0a or (b == 0x0d and in_paste):
                    # Ctrl+J (and a line break in a paste): a new line
                    if b == 0x0d and pending.startswith(b"\n"):
                        pending = pending[1:]   # CRLF in a paste is one break
                    _typed_ahead += "\n"
                    changed = True
                elif b == 0x0d:
                    if _typed_ahead.strip():
                        _queued.append(_typed_ahead)
                        _typed_ahead = ""
                    changed = True
                elif b in (0x7f, 0x08):
                    _typed_ahead = _typed_ahead[:-1]
                    changed = True
                elif b == 0x15:   # Ctrl+U: clear the line
                    _typed_ahead = ""
                    changed = True
                elif b >= 0x20 or b == 0x09:
                    ch = dec.decode(bytes([b]))
                    if ch:
                        _typed_ahead += " " if ch == "\t" else ch
                        changed = True
            if changed:
                self._draw()


_type_ahead = _TypeAhead()


def _unqueue() -> None:
    """Ctrl+C stops the turn: queued messages are not sent on their own;
    they come back in the prompt with the text typed, to send or delete."""
    global _typed_ahead
    if _queued:
        parts = _queued + ([_typed_ahead] if _typed_ahead else [])
        _queued.clear()
        _typed_ahead = "\n".join(parts)


def _blocking_read_line(history: list[str], initial: str = "") -> str | None:
    """Read a line with editing in the fixed prompt area. Blocking.
    initial: text typed while the last answer was running (type-ahead)."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    buf = initial or ""
    cursor = len(buf)
    hist_idx = -1
    hist_save = ""

    # Draw clean prompt; bracketed paste on while reading (off in finally).
    # The cursor shows only while it is the user's turn to type (v1.24.53).
    # v1.25.18: the mode's own mark, so [server] shows before anything is typed
    _write(f"\033[{_input_row};1H\033[2K{_prompt()}\033[?2004h\033[?25h")
    if buf:
        _redraw_input(buf, cursor)

    try:
        tty.setraw(fd)
        while True:
            key, data = _read_key(fd)

            if key == "paste":
                if data:
                    buf = buf[:cursor] + data + buf[cursor:]
                    cursor += len(data)
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)
                elif not _clip_hint_shown and (pkg := _clipboard_tool_missing()):
                    # Ctrl+V did nothing: say why, once (v1.24.51)
                    globals()["_clip_hint_shown"] = True
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _write(f"\0337\033[{_sr_end if _out_row is None else min(_out_row, _sr_end)};1H\n  {_DIM_YELLOW}Ctrl+V needs a clipboard tool: "
                           f"sudo apt install {pkg}{_RESET}\n\0338")
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)
                continue

            # A message called back with Up is sent as it is and the arrows
            # go on through the history, also when it looks like "/cd x",
            # "/c" or "@word" (v1.24.56: the suggestion lists took over).
            browsing = hist_idx >= 0 and hist_idx < len(history) and buf == history[hist_idx]

            if key == "enter" and not browsing and (folders := _cd_choices(buf, cursor)):
                # "/cd": Enter goes into the chosen folder's name while one
                # was picked with the arrows, nothing is typed yet, or what
                # is typed is not a folder; otherwise it runs (v1.24.53)
                arg = buf[4:]
                if _hint_moved or not arg.strip() or not os.path.isdir(_cd_target(arg, os.getcwd())):
                    buf = _insert_cd(folders[min(_hint_sel, len(folders) - 1)])
                    cursor = len(buf)
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)
                    continue

            if key == "enter" and not browsing and (paths := _mention_choices(buf, cursor)):
                # Enter takes the chosen file suggestion (v1.24.51)
                buf = _insert_mention(buf, paths[min(_hint_sel, len(paths) - 1)])
                cursor = len(buf)
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                _redraw_input(buf, cursor)
                tty.setraw(fd)
                continue

            if key == "enter":
                hints = [] if browsing else _slash_hints(buf)
                if len(hints) > 1 or (hints and hints[0] != buf):
                    # Enter takes the chosen command (v1.24.50); one that
                    # wants an argument is put in the input to finish.
                    chosen = hints[min(_hint_sel, len(hints) - 1)]
                    if chosen in _ARG_COMMANDS:
                        buf = chosen + " "
                        cursor = len(buf)
                        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                        _redraw_input(buf, cursor)
                        tty.setraw(fd)
                        continue
                    buf = chosen
                if buf.endswith("\\"):
                    buf = buf[:-1] + "\n"
                    cursor = len(buf)
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)
                    continue
                # Reset to single-line layout before returning
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                _reset_editor_to_single()
                _write("\033[?25l")   # hidden while Syne works (v1.24.53)
                return buf

            elif key == "shift-enter":
                buf = buf[:cursor] + "\n" + buf[cursor:]
                cursor += 1
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                _redraw_input(buf, cursor)
                tty.setraw(fd)

            elif key == "ctrl-c":
                raise KeyboardInterrupt

            elif key == "ctrl-d":
                if not buf:
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _reset_editor_to_single()
                    return None  # EOF

            elif key == "backspace":
                if cursor > 0:
                    buf = buf[:cursor - 1] + buf[cursor:]
                    cursor -= 1
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)

            elif key == "delete":
                if cursor < len(buf):
                    buf = buf[:cursor] + buf[cursor + 1:]
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)

            elif key == "left":
                if cursor > 0:
                    cursor -= 1
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)

            elif key == "right":
                if cursor < len(buf):
                    cursor += 1
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)

            elif key == "home":
                # Go to start of current visual line
                wrap_w = max(1, _term_cols - _pw())
                vis, logic = _layout_visual_lines(buf, wrap_w)
                vi, vc = _find_visual_cursor(vis, logic, cursor)
                _text, _li, _cs = vis[vi]
                cursor = sum(len(logic[j]) + 1 for j in range(_li)) + _cs
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                _redraw_input(buf, cursor)
                tty.setraw(fd)

            elif key == "end":
                # Go to end of current visual line
                wrap_w = max(1, _term_cols - _pw())
                vis, logic = _layout_visual_lines(buf, wrap_w)
                vi, vc = _find_visual_cursor(vis, logic, cursor)
                _text, _li, _cs = vis[vi]
                cursor = min(sum(len(logic[j]) + 1 for j in range(_li)) + _cs + len(_text), len(buf))
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                _redraw_input(buf, cursor)
                tty.setraw(fd)

            elif key == "ctrl-u":
                # Kill from cursor to start of current line
                lines, cur_line, col = _buf_cursor_info(buf, cursor)
                line_start = sum(len(lines[j]) + 1 for j in range(cur_line))
                buf = buf[:line_start] + buf[cursor:]
                cursor = line_start
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                _redraw_input(buf, cursor)
                tty.setraw(fd)

            elif key == "ctrl-k":
                # Kill from cursor to end of current line
                lines, cur_line, col = _buf_cursor_info(buf, cursor)
                line_end = sum(len(lines[j]) + 1 for j in range(cur_line)) + len(lines[cur_line])
                buf = buf[:cursor] + buf[line_end:]
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                _redraw_input(buf, cursor)
                tty.setraw(fd)

            elif key in ("up", "down") and not browsing and (
                    _cd_choices(buf, cursor) or len(_slash_hints(buf)) > 1 or _mention_choices(buf, cursor)):
                # Choose in the /cd folders, the /command list (v1.24.50) or
                # the "@" files
                n = (len(_cd_choices(buf, cursor)) or
                     (len(_slash_hints(buf)) if buf.startswith("/") else len(_mention_choices(buf, cursor))))
                globals()["_hint_moved"] = True
                globals()["_hint_sel"] = (_hint_sel + (1 if key == "down" else -1)) % n
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                _redraw_input(buf, cursor)
                tty.setraw(fd)

            elif key == "up":
                # Navigate visual lines (including wrapped), history at top
                wrap_w = max(1, _term_cols - _pw())
                vis, logic = _layout_visual_lines(buf, wrap_w)
                vi, vc = _find_visual_cursor(vis, logic, cursor)
                if vi > 0:
                    # Move to previous visual line, same column
                    prev_text, prev_li, prev_cs = vis[vi - 1]
                    new_col = min(vc, len(prev_text))
                    # Convert back to buffer position
                    buf_pos = sum(len(logic[j]) + 1 for j in range(prev_li)) + prev_cs + new_col
                    cursor = min(buf_pos, len(buf))
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)
                elif history:
                    if hist_idx == -1:
                        hist_save = buf
                        hist_idx = len(history) - 1
                    elif hist_idx > 0:
                        hist_idx -= 1
                    buf = history[hist_idx]
                    cursor = len(buf)
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)

            elif key == "down":
                # Navigate visual lines (including wrapped), history at bottom
                wrap_w = max(1, _term_cols - _pw())
                vis, logic = _layout_visual_lines(buf, wrap_w)
                vi, vc = _find_visual_cursor(vis, logic, cursor)
                if vi < len(vis) - 1:
                    # Move to next visual line, same column
                    next_text, next_li, next_cs = vis[vi + 1]
                    new_col = min(vc, len(next_text))
                    buf_pos = sum(len(logic[j]) + 1 for j in range(next_li)) + next_cs + new_col
                    cursor = min(buf_pos, len(buf))
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)
                elif hist_idx >= 0:
                    hist_idx += 1
                    if hist_idx >= len(history):
                        hist_idx = -1
                        buf = hist_save
                    else:
                        buf = history[hist_idx]
                    cursor = len(buf)
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)

            elif key == "tab":
                if (folders := _cd_choices(buf, cursor)):
                    # The chosen "/cd" folder (v1.24.53)
                    buf = _insert_cd(folders[min(_hint_sel, len(folders) - 1)])
                    cursor = len(buf)
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)
                elif (paths := _mention_choices(buf, cursor)):
                    # The chosen "@" suggestion (v1.24.51)
                    buf = _insert_mention(buf, paths[min(_hint_sel, len(paths) - 1)])
                    cursor = len(buf)
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _redraw_input(buf, cursor)
                    tty.setraw(fd)
                elif _remote_cli and cursor == len(buf) and re.search(r"(^|\s)@\S*$", buf):
                    # File and folder names after "@" (v1.24.49)
                    new_buf = _complete_mention(buf)
                    if new_buf != buf:
                        buf = new_buf
                        cursor = len(buf)
                        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                        _redraw_input(buf, cursor)
                        tty.setraw(fd)
                elif buf.startswith("/cd ") and "\n" not in buf:
                    # Folder names after /cd (v1.24.48)
                    new_buf = _complete_dir(buf)
                    if new_buf != buf:
                        buf = new_buf
                        cursor = len(buf)
                        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                        _redraw_input(buf, cursor)
                        tty.setraw(fd)
                # Simple slash command completion
                elif buf.startswith("/") and "\n" not in buf:
                    matches = [c for c in _commands() if c.startswith(buf)]
                    if matches:
                        # The chosen one of the list (v1.24.50; the first
                        # until an arrow moves it). "/cd" gets its space.
                        buf = matches[min(_hint_sel, len(matches) - 1)]
                        if buf in _ARG_COMMANDS:
                            buf += " "
                        cursor = len(buf)
                        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                        _redraw_input(buf, cursor)
                        tty.setraw(fd)

            elif key == "char":
                buf = buf[:cursor] + data + buf[cursor:]
                cursor += len(data)
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                _redraw_input(buf, cursor)
                tty.setraw(fd)

    finally:
        _write("\033[?2004l")
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


# ══════════════════════════════════════════════════════════════════════════════
# Node CLI commands (v1.24.38)
# ══════════════════════════════════════════════════════════════════════════════

def _syne_bin() -> str:
    import shutil
    for cand in (os.path.expanduser("~/.local/bin/syne"),
                 os.path.join(os.path.dirname(sys.executable), "syne"),
                 shutil.which("syne") or ""):
        if cand and os.path.exists(cand):
            return cand
    return "syne"


def _installed_version() -> str:
    """Version in the files on disk now (the running process keeps the old
    one in memory after an update)."""
    try:
        import syne as _pkg
        src = open(os.path.join(os.path.dirname(_pkg.__file__), "__init__.py")).read()
        m = re.search(r'__version__\s*=\s*"([^"]+)"', src)
        return m.group(1) if m else ""
    except Exception:
        return ""


# Node CLI commands saved in the conversation (all but /new and /exit).
_RECORDED_COMMANDS = {"/help", "/cost", "/update", "/token"}


async def _record_command(node_client, command: str, cwd: str) -> None:
    """Save a node CLI command and its output in the folder's conversation
    (v1.24.47); the server keeps it out of the model's context."""
    global _cmd_rec
    parts, _cmd_rec = _cmd_rec, None
    if parts is None and not command.startswith("/"):
        return
    try:
        await node_client.record_command(command.split("\n")[0][:200],
                                         _recorded_text(parts or []), cwd)
    except Exception:
        pass


# ── "!" commands, "@" attachments, /copy (v1.24.49) ──
# What the model gets is wrapped in these tags; the history shows the
# message without them (the "!" output is shown as its own entry).
_TERM_BLOCK_RE = re.compile(r'<syne-terminal command="[^"\n]*" exit="-?\d+">\n.*?\n</syne-terminal>\n\n', re.S)
_FILE_BLOCK_RE = re.compile(r'\n\n<syne-file path="[^"\n]*">\n.*?\n</syne-file>', re.S)
_MENTION_RE = re.compile(r'(?<![\w@/])@(?:"([^"\n]+)"|(\S+))')
_IMAGE_TAG_RE = re.compile(r"\[Image #(\d+)\]")
_NOTE_LINES_RE = re.compile(r"^(?:\[(?:Attachment(?: missing| skipped)?|Server mode): [^\n]*\]\n)+\n?")
_IMAGE_SEND_MAX = int(7.5 * 1024 * 1024)   # the API takes 10 MB of base64 per image
_IMAGE_MAX_PX = 8000                       # and at most 8000 px a side
_SHELL_CTX_MAX = 10_000        # "!" output given to the model (the end of it)
_FILE_MAX = 100_000            # characters of one attached file
_FILES_TOTAL_MAX = 150_000     # all attachments of one message
_last_answer = ""              # for /copy


def _strip_attachments(text: str) -> str:
    text = _NOTE_LINES_RE.sub("", text)   # the server's [Attachment: ...] lines
    return _FILE_BLOCK_RE.sub("", _TERM_BLOCK_RE.sub("", text))


def _attr(value: str) -> str:
    return value.replace('"', "'").replace("\n", " ")


def _terminal_block(command: str, exit_code: int, output: str) -> str:
    if len(output) > _SHELL_CTX_MAX:
        output = "… (earlier output cut)\n" + output[-_SHELL_CTX_MAX:]
    return (f'<syne-terminal command="{_attr(command)}" exit="{exit_code}">\n'
            f"{output}\n</syne-terminal>\n\n")


def _human_size(n: int) -> str:
    return f"{n} B" if n < 1024 else f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / 1048576:.1f} MB"


def _resolve_mention(token: str, cwd: str, quoted: bool = False):
    """(as typed, full path) of an @mention that exists; trailing
    punctuation ("see @a.py.") is dropped until it does."""
    if quoted:
        path = os.path.normpath(os.path.join(cwd, os.path.expanduser(token)))
        return (token, path) if os.path.exists(path) else None
    cand = token
    while cand:
        path = os.path.normpath(os.path.join(cwd, os.path.expanduser(cand)))
        if os.path.exists(path):
            return cand, path
        if cand[-1] in ".,;:!?)]}'\"":
            cand = cand[:-1]
            continue
        return None
    return None


def _prepare_image(data: bytes, mime: str) -> tuple[bytes, str, str]:
    """An image as the model may take it: sent as it is up to 7.5 MB and
    8000 px; only a larger one is made smaller (the owner's rule: no
    detail is lost when it is not needed). Returns (data, mime, note) or
    (b"", "", reason)."""
    import io
    try:
        from PIL import Image
    except ImportError:
        if len(data) <= _IMAGE_SEND_MAX:
            return data, mime, ""
        return b"", "", "larger than 7.5 MB and Pillow is not installed to make it smaller"
    try:
        im = Image.open(io.BytesIO(data))
        w, h = im.size
    except Exception:
        return (data, mime, "") if len(data) <= _IMAGE_SEND_MAX else (b"", "", "not a readable image")
    if len(data) <= _IMAGE_SEND_MAX and max(w, h) <= _IMAGE_MAX_PX:
        return data, mime, ""
    fmt = im.format if im.format in ("JPEG", "WEBP") else "PNG"
    scale = min(1.0, _IMAGE_MAX_PX / max(w, h))
    for _ in range(10):
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        frame = im.resize(size, Image.LANCZOS) if scale < 1.0 else im.copy()
        buf = io.BytesIO()
        if fmt == "JPEG":
            frame.convert("RGB").save(buf, "JPEG", quality=92)
        elif fmt == "WEBP":
            frame.save(buf, "WEBP", quality=92)
        else:
            frame.save(buf, "PNG", optimize=True)
        out = buf.getvalue()
        if len(out) <= _IMAGE_SEND_MAX:
            new_mime = {"JPEG": "image/jpeg", "WEBP": "image/webp"}.get(fmt, "image/png")
            return out, new_mime, f"made smaller: {w}x{h} → {size[0]}x{size[1]}"
        scale *= min(0.9, (_IMAGE_SEND_MAX / len(out)) ** 0.5)
    return b"", "", "could not be made small enough"


_UPLOAD_MAX_FILES = 8   # files one message carries (the server keeps 8)


def _location_block(shown: str, path: str) -> str:
    """Laptop mode (v1.25.16): an @file's location goes, not its content;
    the model reads it on this machine with file_read / shell."""
    return (f'\n\n<syne-file path="{_attr(shown)}">\n'
            f"[on the user's machine at {path}; content not sent, read it with file_read]"
            "\n</syne-file>")


def _file_attachments(text: str, cwd: str, max_file: int = 0,
                      upload: bool = False) -> tuple[str, list[str], list[dict]]:
    """What a message's "@" mentions and [Image #N] tags attach (v1.25.16).
    "@" picks ONE file: a folder only leads to its files and is never
    attached; several files are mentioned one by one (or dragged here).
    - laptop mode: images go beside the text (the model sees them), a
      PDF/Office file goes as a file the caller turns into its location,
      any other file as its location only;
    - server mode (upload=True): every file is uploaded as it is.
    Returns (blocks, one note per item for the screen, files)."""
    import mimetypes
    blocks, notes, files, seen = [], [], [], set()
    verb = "uploaded" if upload else "attached"

    def _add_file(label, name, data, mime, kind, path):
        if not max_file:
            notes.append(f"{label}: not sent, the server is too old for files (run syne update there)")
            return
        if len(files) >= _UPLOAD_MAX_FILES:
            notes.append(f"{label}: not sent, at most {_UPLOAD_MAX_FILES} files per message")
            return
        if len(data) > max_file:
            notes.append(f"{label}: too large ({_human_size(len(data))}, at most {_human_size(max_file)})")
            return
        note = ""
        if kind == "image":
            data, mime, note = _prepare_image(data, mime)
            if not data:
                notes.append(f"{label}: not sent, {note}")
                return
        files.append({"name": name, "mime": mime, "kind": kind, "path": path, "data": data})
        notes.append(f"{label}: {verb} ({_human_size(len(data))}{', ' + note if note else ''})")

    for m in _IMAGE_TAG_RE.finditer(text):
        n = int(m.group(1))
        if not 1 <= n <= len(_pasted_images) or f"img{n}" in seen:
            continue
        seen.add(f"img{n}")
        data, mime = _pasted_images[n - 1]
        ext = {"image/jpeg": "jpg"}.get(mime, mime.split("/")[-1])
        _add_file(f"[Image #{n}]", f"pasted-image-{n}.{ext}", data, mime, "image", "")

    for m in _MENTION_RE.finditer(text):
        quoted = m.group(1) is not None
        found = _resolve_mention(m.group(1) if quoted else m.group(2), cwd, quoted)
        if not found:
            continue
        shown, path = found
        if path in seen:
            continue
        seen.add(path)
        if os.path.isdir(path):
            notes.append(f"@{shown}: folder, not attached (@ takes one file)")
            continue
        if not os.path.isfile(path):
            continue
        ext = os.path.splitext(path)[1].lower()
        if upload or ext in _IMAGE_MIMES or ext in _DOC_MIMES:
            if not max_file:
                notes.append(f"@{shown}: not sent, the server is too old for files (run syne update there)")
                continue
            try:
                size = os.path.getsize(path)
                if size > max_file:
                    notes.append(f"@{shown}: too large ({_human_size(size)}, at most {_human_size(max_file)})")
                    continue
                with open(path, "rb") as f:
                    data = f.read()
            except OSError as e:
                notes.append(f"@{shown}: cannot be read ({e.strerror})")
                continue
            if ext in _IMAGE_MIMES:
                kind, mime = "image", _IMAGE_MIMES[ext]
            elif ext in _DOC_MIMES:
                kind, mime = "document", _DOC_MIMES[ext]
            else:
                kind, mime = "file", mimetypes.guess_type(path)[0] or "application/octet-stream"
            _add_file(f"@{shown}", os.path.basename(path), data, mime, kind, path)
            continue
        blocks.append(_location_block(shown, path))
        notes.append(f"@{shown}: location sent, the file stays here")
    return "".join(blocks), notes, files


def _document_paths(files: list[dict]) -> str:
    """v1.24.70: abilities run on this machine, so a PDF/Office file is not
    sent and not read here: only its location goes. The model reads it when
    needed with office/pdf (path=...) or hands the path to a tool (idealis)."""
    blocks = []
    for f in files:
        if f.get("kind") != "document":
            continue
        blocks.append(
            f'\n\n<syne-file path="{_attr(f.get("path", ""))}" location="user-machine">'
            "This file is on the user's machine; its content was not sent. Read it with "
            "office (read_docx/read_xlsx/read_pptx, path=...) or pdf (read_from_base64, "
            "path=...), or pass this path to a tool such as idealis.</syne-file>")
    return "".join(blocks)


async def _run_bang(command: str, cwd: str) -> tuple[int, str]:
    """Run a "!" command on this machine, its output shown as it comes.
    Ctrl+C stops it. Returns (exit code, output)."""
    lines: list[str] = []
    _start_busy("Running…")
    proc = None
    try:
        proc = await asyncio.create_subprocess_shell(
            command, cwd=cwd, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, "NO_COLOR": "1"}, limit=1 << 20,
        )
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "",
                          raw.decode("utf-8", errors="replace")).rstrip("\n")
            line = line.rsplit("\r", 1)[-1] if "\r" in line else line
            lines.append(line)
            _out(f"  {line}\n")
        code = await proc.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        if proc and proc.returncode is None:
            proc.kill()
        _out(f"  {_DIM_YELLOW}(stopped){_RESET}\n")
        lines.append("(stopped)")
        code = 130
    except Exception as e:
        _out(f"  {_FG_ERROR}{e}{_RESET}\n")
        lines.append(str(e))
        code = 127
    finally:
        _stop_busy()
    return code, "\n".join(lines)


def _code_blocks(text: str) -> list[tuple[str, str]]:
    return [(m.group(1).strip(), m.group(2).rstrip("\n"))
            for m in re.finditer(r"```([^\n`]*)\n(.*?)```", text, re.S)]


def _copy_to_clipboard(text: str) -> str:
    """Put text on the clipboard; returns how, or "" when nothing worked.
    Desktop tools first, then OSC 52 (the terminal's own clipboard)."""
    import base64
    import shutil
    import subprocess
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard", "-i"],
                ["xsel", "-b", "-i"], ["pbcopy"]):
        if shutil.which(cmd[0]):
            try:
                r = subprocess.run(cmd, input=text.encode(), stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=3)
                if r.returncode == 0:
                    return cmd[0]
            except Exception:
                continue
    data = base64.b64encode(text.encode()).decode()
    if len(data) <= 100_000:
        _write(f"\033]52;c;{data}\a")
        return "terminal"
    return ""


def _node_cli_copy(arg: str) -> None:
    """/copy: the last answer, or /copy N: its Nth code block."""
    if not _last_answer.strip():
        _write(f"  {_DIM}Nothing to copy yet.{_RESET}\n\n")
        return
    blocks = _code_blocks(_last_answer)
    arg = arg.strip()
    if arg:
        if not arg.isdigit() or not 1 <= int(arg) <= len(blocks):
            have = f"1 to {len(blocks)}" if blocks else "none"
            _write(f"  {_FG_ERROR}No code block {arg} in the last answer (code blocks: {have}).{_RESET}\n\n")
            return
        lang, text = blocks[int(arg) - 1]
        what = f"code block {arg}" + (f" ({lang})" if lang else "")
    else:
        text, what = _last_answer.strip(), "the last answer"
    how = _copy_to_clipboard(text)
    if not how:
        _write(f"  {_FG_ERROR}No clipboard available (install wl-clipboard or xclip).{_RESET}\n\n")
        return
    _write(f"  {_DIM_GREEN}✓{_RESET} Copied {what} ({len(text):,} characters)\n")
    if not arg and blocks:
        listed = " · ".join(f"/copy {i} ({lang or 'text'}, {code.count(chr(10)) + 1} lines)"
                            for i, (lang, code) in enumerate(blocks[:9], 1))
        _write(f"  {_DIM}Code blocks only: {listed}{_RESET}\n")
    _write("\n")


def _remote_header(meta: dict, cwd: str) -> None:
    """Node CLI header: name, motto, versions, model, and the folder whose
    conversation this is (v1.24.48)."""
    from .. import __version__ as _local_v
    agent_name = meta.get("agent_name", "Syne")
    motto = meta.get("motto", "")
    model_short = _short_model_name(meta.get("model", "unknown"))
    tool_count = meta.get("tool_count", 0)
    _write(f"\n  {_BOLD}{agent_name}{_RESET}\n")
    if motto:
        _clear_echo_gap(); _write(f"  {_DIM_ITALIC}{motto}{_RESET}\n")
    _server_v = meta.get("version", "")
    _ver = f"v{_local_v}"
    if _server_v and _server_v != _local_v:
        _ver += f" (server v{_server_v})"
    _write(f"  {_DIM}Remote | {_ver} | Model: {model_short} | Tools: {tool_count} | /help{_RESET}\n")
    _write(f"  {_DIM}Folder: {_short_path(cwd)}{_RESET}\n")


def _render_history(rows: list, total: int, history: list) -> None:
    """Show the conversation being resumed (v1.24.45): the user's messages
    with "> ", answers rendered as markdown with "● ", like a live turn.
    Fills the Up-arrow history with the user's messages."""
    global _last_answer
    rows = [r for r in rows if (r.get("content") or "").strip() or r.get("role") == "command"]
    if not rows:
        return
    _write(f"\n  {_DIM}── conversation resumed ──{_RESET}\n")
    if total > len(rows):
        _write(f"  {_DIM}... {total - len(rows)} earlier messages ...{_RESET}\n")
    md = _MarkdownStream()
    for r in rows:
        content = r["content"].strip()
        if r.get("role") == "command":
            # A node CLI command (v1.24.47): shown as typed, then its output.
            history.append(r.get("command") or "/")
            _write(f"\n{_DIM}>{_RESET} \033[48;2;52;53;65m{r.get('command') or '/'} \033[49m\n\n")
            for line in content.split("\n"):
                _write(f"  {line}\n" if line else "\n")
            continue
        if r.get("role") == "user":
            content = _strip_attachments(content).strip() or content
            if not content.startswith("/"):
                history.append(content)
            for i, line in enumerate(content.split("\n")):
                mark = f"{_DIM}>{_RESET} " if i == 0 else "  "
                _write(f"\n{mark}\033[48;2;52;53;65m{line} \033[49m")
            _write("\n\n")
        else:
            _last_answer = content
            _mark_answer_block()
            md.feed(content + "\n")
            md.flush()
            md.reset()
            _write(_RESET)
    _write(f"\n  {_DIM}── end of history ──{_RESET}\n\n")


# v1.25.20 (Riyo, 23 Dec 2026): a dropped connection no longer closes the
# CLI, and an answer the server finished meanwhile is shown afterwards.
_missed_turn = ""   # the message whose answer a dropped connection cut off


def _conn_errors() -> tuple:
    """Exceptions that mean the server cannot be reached."""
    errs = (ConnectionError, OSError, asyncio.TimeoutError)
    try:
        import websockets
        errs += (websockets.exceptions.WebSocketException,)
    except Exception:
        pass
    return errs


def _missed_answer(rows: list, sent: str) -> tuple:
    """(found, answer) for the message `sent` in the server history rows:
    found=False when the message is not there, answer="" when the server
    has not finished it."""
    sent = (sent or "").strip()
    if not sent:
        return False, ""
    for i in range(len(rows) - 1, -1, -1):
        r = rows[i]
        if r.get("role") == "user" and sent in (r.get("content") or ""):
            for later in rows[i + 1:]:
                if later.get("role") == "user":
                    # The next turn began without an answer to this one
                    # (error or cancelled): never show the next turn's
                    # answer as this one's (review 28 Dec 2026).
                    return True, None
                if later.get("role") == "assistant" and (later.get("content") or "").strip():
                    return True, later["content"]
            return True, ""
    return False, ""


async def _show_missed(node_client, cwd: str) -> None:
    """Show the answer cut off by the dropped connection, once the server
    has it; asked again with the next message while it is not finished."""
    global _missed_turn, _last_answer
    sent = _missed_turn
    if not sent:
        return
    hist = await node_client.fetch_history(cwd=cwd, limit=20)
    if hist is None:
        return   # no reply: asked again with the next message
    found, text = _missed_answer(hist.get("messages") or [], sent)
    if text is None:
        _missed_turn = ""
        _write(f"  {_DIM_YELLOW}Your earlier message got no answer (it failed or was "
               f"cancelled on the server).{_RESET}\n")
    elif text:
        _missed_turn = ""
        _write(f"  {_DIM}── answer missed while disconnected ──{_RESET}\n")
        _last_answer = text
        _mark_answer_block()
        md = _MarkdownStream()
        md.feed(text.strip() + "\n")
        md.flush()
        md.reset()
        _write(f"{_RESET}\n  {_DIM}── end of missed answer ──{_RESET}\n\n")
    elif found:
        _write(f"  {_DIM_YELLOW}The server is still working on your earlier message; "
               f"its answer is shown with your next message.{_RESET}\n")
    else:
        _missed_turn = ""
        _write(f"  {_DIM_YELLOW}Your earlier message did not reach the server.{_RESET}\n")


def _to_output() -> None:
    """Put the cursor where the conversation goes on: the row noted when
    output last stopped (v1.24.55), else the bottom of the area."""
    row = _sr_end if _out_row is None else min(_out_row, _sr_end)
    _write(f"\033[{row};1H")


async def _run_step(label: str, *cmd, cwd: str = None, timeout: int = 600) -> tuple[bool, str]:
    """Run one update step with the busy indicator; returns (ok, output)."""
    _start_busy(label)
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=cwd, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, "NO_COLOR": "1", "TERM": "dumb", "GIT_TERMINAL_PROMPT": "0"},
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", (out or b"").decode("utf-8", errors="replace")).strip()
        return proc.returncode == 0, text
    except Exception as e:
        return False, str(e)
    finally:
        _stop_busy()


def _version_tuple(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


async def _check_node_update() -> str:
    """The newer version on GitHub, or "" (v1.24.54). Quiet: no busy
    indicator, any failure (offline, not a git checkout) gives ""."""
    from .. import __version__ as current
    syne_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}

    async def _git(*args, timeout=20) -> tuple[bool, str]:
        proc = await asyncio.create_subprocess_exec(
            "git", *args, cwd=syne_dir, env=env, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            return False, ""
        return proc.returncode == 0, (out or b"").decode("utf-8", errors="replace")

    try:
        ok, _ = await _git("fetch", "-q", "origin", "main")
        if not ok:
            return ""
        ok, src = await _git("show", "origin/main:syne/__init__.py", timeout=5)
        m = re.search(r'__version__\s*=\s*"([^"]+)"', src) if ok else None
        if m and _version_tuple(m.group(1)) > _version_tuple(current):
            return m.group(1)
    except Exception:
        pass
    return ""


def _update_notice_line(remote: str) -> str:
    from .. import __version__ as current
    return f"  {_DIM_YELLOW}Update available: v{current} → v{remote} · /update{_RESET}\n\n"


async def _node_cli_update() -> bool:
    """/update, laid out like Telegram's /update (v1.24.44): one short line
    per stage (checking, updating vA -> vB, updated), no commit list; the
    separator only shows a spinner while a step runs. True when a new
    version was installed: the CLI then restarts itself."""
    from .. import __version__ as current
    syne_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def _say(text: str) -> None:
        # \r: always from the first column (a line was seen two columns in)
        _out(f"\r\033[2K  {text}\n")

    def _fail(text: str, out: str = "") -> bool:
        _say(f"{_FG_ERROR}✗{_RESET} {text}")
        for line in out.splitlines()[-6:]:
            _say(f"  {_DIM}{line[:max(10, _term_cols - 8)]}{_RESET}")
        _write("\n")
        return False

    _say(f"{_DIM}Checking for updates...{_RESET}")
    ok, out = await _run_step("Working…", "git", "fetch", "-q", "origin", cwd=syne_dir, timeout=120)
    if not ok:
        return _fail("Cannot reach GitHub", out)
    ok, src = await _run_step("Working…", "git", "show", "origin/main:syne/__init__.py", cwd=syne_dir)
    m = re.search(r'__version__\s*=\s*"([^"]+)"', src) if ok else None
    remote = m.group(1) if m else ""
    if not remote or remote == current:
        _say(f"{_DIM_GREEN}✓{_RESET} Already up to date (v{current})")
        _write("\n")
        return False

    _say(f"{_DIM}Updating v{current} → v{remote}...{_RESET}")
    ok, out = await _run_step("Working…", "git", "pull", "--ff-only", "origin", "main",
                              cwd=syne_dir, timeout=300)
    if not ok:
        return _fail("Git pull failed", out)
    # What changed, as `syne update` and Telegram show it (v1.24.58)
    for line in out.splitlines():
        if line.strip() and not line.startswith("From "):
            _say(f"  {_DIM}{line.rstrip()[:max(10, _term_cols - 6)]}{_RESET}")
    ok, out = await _run_step("Working…", sys.executable, "-m", "pip", "install", "-q", "-e", ".",
                              cwd=syne_dir, timeout=600)
    if not ok:
        return _fail("Install failed", out)

    import subprocess
    if subprocess.run(["systemctl", "--user", "is-enabled", "syne-node"],
                      capture_output=True).returncode == 0:
        r = subprocess.run(["systemctl", "--user", "restart", "syne-node"], capture_output=True, text=True)
        if r.returncode != 0:
            _say(f"{_DIM_YELLOW}Node service restart failed: {r.stderr.strip()[:120]}{_RESET}")

    new = _installed_version() or remote
    _say(f"{_DIM_GREEN}✓{_RESET} Updated to v{new}, restarting...")
    await asyncio.sleep(1.0)
    return True


async def _node_cli_token(node_client, listen_task, loop):
    """/token: ask the address (Enter keeps it) and the new token, check and
    save them like `syne node token`, restart the node service and reconnect
    this CLI. Returns the listen task in use afterwards."""
    from ..node.client import load_node_config, setup_with_token
    from ..cli.cmd_node import _normalize_gateway_url, _pairing_hints

    cfg = load_node_config() or {}
    current = cfg.get("gateway") or node_client.gateway_url
    _write(f"  Gateway URL [{current}] — Enter keeps it:\n")
    try:
        _move_to_input()
        url = await loop.run_in_executor(None, _blocking_read_line, [])
        _to_output()
        if url is None:
            return listen_task
        _write(f"  New node token:\n")
        _move_to_input()
        token = await loop.run_in_executor(None, _blocking_read_line, [])
        _to_output()
    except KeyboardInterrupt:
        _out(f"  {_DIM}Token not changed.{_RESET}\n\n")
        return listen_task
    url = _normalize_gateway_url(url.strip() or current)
    token = (token or "").strip()
    if not token:
        _out(f"  {_DIM}Token not changed.{_RESET}\n\n")
        return listen_task
    _out(f"  {_DIM}Checking the token with {url}...{_RESET}\n")
    _start_busy("Checking the token…")
    try:
        new = await setup_with_token(url, token)
        _stop_busy()
    except Exception as e:
        _stop_busy()
        _out(f"  {_FG_ERROR}Token not changed: {e}{_RESET}\n")
        for line in _pairing_hints(url, e):
            _out(f"  {_DIM}{line}{_RESET}\n")
        _write("\n")
        return listen_task
    _out(f"  {_BOLD}✓ Token saved{_RESET} (node '{new.get('display_name') or '?'}')\n")
    import subprocess
    if subprocess.run(["systemctl", "--user", "is-enabled", "syne-node"],
                      capture_output=True).returncode == 0:
        r = subprocess.run(["systemctl", "--user", "restart", "syne-node"], capture_output=True, text=True)
        _out(f"  {_DIM}{'Node daemon restarted.' if r.returncode == 0 else 'Node daemon restart failed: ' + r.stderr.strip()}{_RESET}\n")
    # Reconnect this CLI with the new token / address.
    node_client.token = token
    node_client.gateway_url = url
    node_client.config = {**node_client.config, "token": token, "gateway": url}
    if listen_task:
        listen_task.cancel()
    try:
        await node_client.disconnect()
    except Exception:
        pass
    try:
        await node_client.connect()
        listen_task = asyncio.create_task(node_client.listen())
        _out(f"  {_DIM}CLI reconnected as '{node_client.display_name}'.{_RESET}\n\n")
    except Exception as e:
        _out(f"  {_FG_ERROR}Reconnect failed: {e} — it is retried with your next message.{_RESET}\n\n")
    return listen_task


# ══════════════════════════════════════════════════════════════════════════════
# Main CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

async def run_cli(debug: bool = False, yolo: bool = False, fresh: bool = False, node_client=None):
    remote_mode = node_client is not None
    # The cursor stays hidden across a self-restart (v1.24.55); whatever
    # ends this process normally shows it again.
    import atexit
    atexit.register(lambda: sys.stdout.isatty() and _write("\033[?25h"))
    restarted = os.environ.pop("SYNE_CLI_RESTARTED", "")
    if restarted and sys.stdout.isatty():
        try:
            _start_restart_spinner(float(restarted))
        except Exception:
            pass
    if remote_mode:
        _SLASH_COMMANDS[:] = _REMOTE_SLASH_COMMANDS
        global _remote_cli
        _remote_cli = True
    if debug:
        logging.getLogger("syne").setLevel(logging.DEBUG)
    else:
        logging.getLogger("syne").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("asyncpg").setLevel(logging.WARNING)

    agent = None
    if not remote_mode:
        settings = load_settings()
        agent = SyneAgent(settings)

    listen_task = None
    restart_cli = False

    try:
        # ── Remote mode setup ──
        if remote_mode:
            await node_client.connect()
            listen_task = asyncio.create_task(node_client.listen())
        # ── Local mode setup ──
        else:
            await agent.start(background=False)
            agent._cli_cwd = os.getcwd()
            from ..tools.file_ops import set_workspace
            set_workspace(os.getcwd())

            username = getpass.getuser()
            user = await get_or_create_user(
                name=username, platform="cli",
                platform_id=f"cli:{username}",
                display_name=username, is_dm=True,
            )
            if user.get("access_level") != "owner":
                from ..db.models import update_user
                await update_user("cli", f"cli:{username}", access_level="owner")
                user = dict(user)
                user["access_level"] = "owner"

        # ── Callbacks & approval (local mode) ──
        if not remote_mode:
            if agent.conversations:
                agent.conversations.add_status_callback(_cli_status_callback)
                agent.conversations.add_delivery_callback(_cli_subagent_callback)

            if not yolo:
                _always_allowed: set[str] = set()

                async def _approval_callback(tool_name: str, args: dict) -> tuple[bool, str]:
                    if tool_name != "file_write":
                        return True, ""
                    file_path = args.get("path", "?")
                    resolved = os.path.abspath(file_path)
                    if resolved in _always_allowed:
                        return True, ""

                    content = args.get("content", "")
                    lines_count = content.count("\n") + 1
                    size = len(content.encode("utf-8"))

                    if os.path.isfile(resolved):
                        try:
                            import difflib
                            with open(resolved, "r", encoding="utf-8", errors="replace") as f:
                                old_lines = f.readlines()
                            new_lines = content.splitlines(keepends=True)
                            diff = list(difflib.unified_diff(old_lines, new_lines, fromfile=file_path, tofile=file_path, lineterm=""))
                            if diff:
                                _write(f"\n  {_BOLD}Edit file{_RESET} {file_path}\n")
                                shown = 0
                                for dline in diff:
                                    if dline.startswith("@@"):
                                        _write(f"  {_DIM_CYAN}{dline.rstrip()}{_RESET}\n")
                                    elif dline.startswith("-") and not dline.startswith("---"):
                                        _write(f"  {_DIM_RED}{dline.rstrip()}{_RESET}\n")
                                    elif dline.startswith("+") and not dline.startswith("+++"):
                                        _write(f"  {_DIM_GREEN}{dline.rstrip()}{_RESET}\n")
                                    else:
                                        _write(f"  {_DIM}{dline.rstrip()}{_RESET}\n")
                                    shown += 1
                                    if shown >= 30:
                                        remaining = len(diff) - shown
                                        if remaining > 0:
                                            _write(f"  {_DIM}  ... {remaining} more lines{_RESET}\n")
                                        break
                            else:
                                _write(f"\n  {_BOLD}Write to{_RESET} {file_path} {_DIM}(no changes){_RESET}\n")
                        except Exception:
                            _write(f"\n  {_BOLD}Write to{_RESET} {file_path} ({lines_count} lines, {size:,} bytes)\n")
                    else:
                        _write(f"\n  {_BOLD}New file{_RESET} {file_path} ({lines_count} lines, {size:,} bytes)\n")
                        preview_lines = content.split("\n")[:10]
                        for pline in preview_lines:
                            _write(f"  {_DIM_GREEN}+ {pline}{_RESET}\n")
                        if lines_count > 10:
                            _write(f"  {_DIM}  ... {lines_count - 10} more lines{_RESET}\n")

                    _write(f"\n  {_BOLD}Allow edit to {os.path.basename(file_path)}?{_RESET} (y/a/n): \033[?25h")
                    loop = asyncio.get_running_loop()
                    # the question needs the keyboard: type-ahead pauses
                    _ta_on = _type_ahead._thread is not None
                    _type_ahead.stop()
                    try:
                        resp = await loop.run_in_executor(None, lambda: input().strip().lower())
                    finally:
                        if _ta_on:
                            _type_ahead.start()
                    if resp in ("y", "yes"):
                        return True, ""
                    elif resp in ("a", "always"):
                        _always_allowed.add(resolved)
                        return True, ""
                    else:
                        return False, "User declined file write."

                agent.tools.set_approval_callback(_approval_callback)

        # ── Set up screen with scroll region ──
        _setup_screen()
        # v1.25.21: set the scroll region again when the window is resized
        try:
            asyncio.get_running_loop().add_signal_handler(signal.SIGWINCH, _on_resize)
        except (NotImplementedError, RuntimeError, ValueError, AttributeError):
            pass

        # ── Print header in scroll region ──
        if remote_mode:
            _remote_header(node_client.server_meta, os.getcwd())
        else:
            identity = await get_identity()
            agent_name = identity.get("name", "Syne")
            motto = identity.get("motto", "")
            model_short = _short_model_name(getattr(agent.provider, 'chat_model', 'unknown'))
            tool_count = len(agent.tools.list_tools('owner'))
            _write(f"\n  {_BOLD}{agent_name}{_RESET}\n")
            if motto:
                _clear_echo_gap(); _write(f"  {_DIM_ITALIC}{motto}{_RESET}\n")
            from .. import __version__ as _local_v
            _write(f"  {_DIM}v{_local_v} | Model: {model_short} | Tools: {tool_count} | /help{_RESET}\n")
            try:
                from ..update_checker import get_pending_update_notice
                update_notice = await get_pending_update_notice()
                if update_notice:
                    _write(f"  {_BOLD}{_DIM_YELLOW}{update_notice}{_RESET}\n")
            except Exception:
                pass

        # ── REPL setup ──
        cwd = os.getcwd()
        chat_id = ""

        if remote_mode:
            chat_id = f"node:{node_client.node_id}:{cwd}"
            from ..node.executor import execute_tool
            _r_streamed_text = False
            _r_streamed_thinking = False
            _r_in_thinking = False
            _r_thinking_done = False
            _r_reasoning_visible = node_client.server_meta.get("reasoning_visible", False)
            _r_md = _MarkdownStream()

            def _remote_on_response(text: str, done: bool):
                nonlocal _r_streamed_text, _r_in_thinking, _r_thinking_done
                _stop_spinner()
                if not text and done:
                    return
                if not _r_streamed_text:
                    _r_streamed_text = True
                    if _r_streamed_thinking and not _r_thinking_done:
                        _r_thinking_done = True
                        _write(f"{_RESET}\n\n")
                    _r_in_thinking = False
                _r_md.feed(text)

            def _remote_on_thinking(text: str):
                nonlocal _r_streamed_thinking, _r_in_thinking
                _stop_spinner()
                if not _r_reasoning_visible:
                    if not _r_streamed_thinking:
                        _r_streamed_thinking = True
                        _clear_echo_gap(); _write(f"  {_DIM_ITALIC}Thinking...{_RESET}")
                    return
                if not _r_streamed_thinking:
                    _r_streamed_thinking = True
                    _r_in_thinking = True
                    _clear_echo_gap(); _write(f"  {_DIM_ITALIC}")
                if not _r_in_thinking:
                    _r_in_thinking = True
                    _clear_echo_gap(); _write(f"  {_DIM_ITALIC}")
                _write(text)

            def _remote_on_tool_activity(name: str, args: dict, result_preview: str):
                nonlocal _r_streamed_text
                if _r_streamed_text:
                    _r_md.end_line()   # one blank line before the box, not two (v1.24.56)
                    _r_streamed_text = False
                _format_tool_activity(name, args, result_preview)

            def _remote_on_status(message: str):
                nonlocal _r_streamed_text, _r_in_thinking, _r_thinking_done
                _stop_spinner()
                if _r_streamed_text:
                    _write("\n")
                    _r_streamed_text = False
                if _r_in_thinking and not _r_thinking_done:
                    _r_thinking_done = True
                    _write(f"{_RESET}\n")
                    _r_in_thinking = False

            node_client._on_response = _remote_on_response
            node_client._on_thinking = _remote_on_thinking
            node_client._on_tool_activity = _remote_on_tool_activity
            node_client._on_status = _remote_on_status

            def _remote_on_file(path: str, name: str, error: str):
                _remote_on_status("")
                if path:
                    _write(f"\n  \U0001f4ce Saved: {path}\n")
                else:
                    _write(f"\n  \U0001f4ce {name} not saved: {error}\n")

            node_client._on_file = _remote_on_file
            node_client._on_tool_request = execute_tool
        else:
            cwd = agent._cli_cwd or os.getcwd()
            username = user.get("name", getpass.getuser())
            import hashlib
            cwd_hash = hashlib.sha256(cwd.encode()).hexdigest()[:8]
            chat_id = f"{username}:{cwd_hash}"

        # Handle fresh start
        if fresh and remote_mode:
            # Remote mode: send /new to gateway to clear session in DB
            _write(f"  {_DIM}Starting fresh conversation...{_RESET}\n")
            await node_client.send_message("/new", cwd=os.getcwd())
        elif fresh:
            from ..db.connection import get_connection
            async with get_connection() as conn:
                result = await conn.fetch("""
                    UPDATE sessions SET status = 'closed'
                    WHERE platform = 'cli' AND platform_chat_id = $1 AND status = 'active'
                    RETURNING id
                """, chat_id)
                if result:
                    session_ids = [r["id"] for r in result]
                    await conn.execute("DELETE FROM messages WHERE session_id = ANY($1::int[])", session_ids)
            key = f"cli:{chat_id}"
            if key in agent.conversations._active:
                del agent.conversations._active[key]
            _write(f"  {_DIM}Starting fresh conversation...{_RESET}\n")

        # Load conversation history
        _history: list[str] = []
        _pending_terminal: list[str] = []   # "!" output for the next message
        if remote_mode:
            # Is there a newer Syne? Checked while the history loads
            # (v1.24.54); shown before the first prompt, or after the first
            # answer when GitHub is slow.
            async def _no_update() -> str:
                return ""
            # just updated and restarted: nothing to check (no 3 s wait)
            _update_check = asyncio.create_task(_no_update() if restarted else _check_node_update())
            # The laptop has no database: ask the server (v1.24.45).
            if not fresh:
                hist = await node_client.fetch_history(cwd=cwd)
                if hist:
                    _render_history(hist["messages"], hist.get("total", 0), _history)
        else:
            try:
                from ..db.connection import get_connection
                async with get_connection() as conn:
                    rows = await conn.fetch("""
                        SELECT m.role, m.content FROM messages m
                        JOIN sessions s ON m.session_id = s.id
                        WHERE s.platform = 'cli' AND s.platform_chat_id = $1 AND s.status = 'active'
                          AND m.role IN ('user', 'assistant')
                        ORDER BY m.created_at ASC
                    """, chat_id)
                if rows:
                    rows = [{"role": r["role"], "content": r["content"]} for r in rows]
                    _render_history(rows[-20:], len(rows), _history)
                else:
                    async with get_connection() as conn:
                        user_rows = await conn.fetch("""
                            SELECT m.content FROM messages m
                            JOIN sessions s ON m.session_id = s.id
                            WHERE s.platform = 'cli' AND s.platform_chat_id = $1 AND m.role = 'user'
                            ORDER BY m.created_at ASC
                        """, chat_id)
                    for row in user_rows:
                        content = row["content"].strip()
                        if content and not content.startswith("/"):
                            _history.append(content)
            except Exception:
                pass

        if remote_mode:
            # No waiting for GitHub (v1.24.59: a slow fetch, 15 s on a
            # laptop, missed the 3 s wait and the notice only came after the
            # first answer). Done already: shown now; else shown the moment
            # it is done if you are at the prompt, or before the next one.
            await asyncio.sleep(0)
            if _update_check.done():
                if not _update_check.cancelled() and _update_check.result():
                    _out(_update_notice_line(_update_check.result()))
                _update_check = None
            else:
                def _update_done(task):
                    nonlocal _update_check
                    if _update_check is not task or not _at_prompt:
                        return
                    if not task.cancelled() and task.exception() is None and task.result():
                        _notice_at_prompt(_update_notice_line(task.result()))
                    _update_check = None
                _update_check.add_done_callback(_update_done)
        else:
            _update_check = None

        # ── Draw initial prompt area ──
        _draw_prompt()

        # ── REPL loop ──
        global _last_tool_key
        _last_ctrl_c = 0.0
        loop = asyncio.get_running_loop()

        while True:
            try:
                # A late update check: its notice goes before the next prompt
                if _update_check is not None and _update_check.done():
                    if not _update_check.cancelled() and _update_check.result():
                        _to_output()
                        _out(_update_notice_line(_update_check.result()))
                    _update_check = None
                # Move cursor to input area and read
                _move_to_input()
                if _queued:
                    # typed while the last answer ran (v1.25.27)
                    user_input = _queued.pop(0)
                else:
                    globals()["_at_prompt"] = True
                    _initial, globals()["_typed_ahead"] = _typed_ahead, ""
                    try:
                        user_input = await loop.run_in_executor(
                            None, _blocking_read_line, _history, _initial)
                    finally:
                        globals()["_at_prompt"] = False
            except KeyboardInterrupt:
                now = time.time()
                if now - _last_ctrl_c < 0.5:
                    break
                _last_ctrl_c = now
                # Show warning in scroll region
                _to_output()
                _write("\033[2K")
                _write(f"  {_DIM}Press Ctrl+C again to exit.{_RESET}")
                _draw_prompt()
                continue

            if user_input is None:  # EOF
                break

            user_input = user_input.strip()
            if not user_input:
                _draw_prompt()
                continue

            _last_ctrl_c = 0.0
            _last_tool_key = ""
            _history.append(user_input)

            # Echo user message in scroll region (Pi style: subtle bg #343541)
            _to_output()
            _write("\033[2K")
            _bg_user = "\033[48;2;52;53;65m"
            _bg_off = "\033[49m"
            _user_lines = user_input.split("\n")
            for _i, _ul in enumerate(_user_lines):
                _mark = f"{_DIM}>{_RESET} " if _i == 0 else "  "   # v1.24.39
                _write(f"\n{_mark}{_bg_user}{_ul} {_bg_off}")
            _write("\n\n")
            _mark_answer_block()
            globals()["_after_echo"] = True
            # The conversation goes on below the message (v1.24.64): the
            # row noted before it was kept, and _to_output() below sent the
            # answer back there, over the message, whenever the screen was
            # not full yet (after /new, a new folder). Counted, then asked
            # from the terminal (which also knows about wrapped lines).
            _echo_row = _sr_end if _out_row is None else min(_out_row, _sr_end)
            globals()["_out_row"] = min(_echo_row + len(_user_lines) + 2, _sr_end)
            _note_output_row()

            # Clear input line (the cursor comes back to the output, which
            # may not reach the bottom yet: v1.24.55)
            _write(f"\0337\033[{_input_row};1H\033[2K{_prompt()}\0338")
            # Everything that follows (answers, tool boxes, command output)
            # goes to the conversation area, not onto the "> " line the
            # cursor was just left on. The old scroll-region spinner moved
            # the cursor there as a side effect; without it (v1.24.46) the
            # answer was written over and over on the prompt line (v1.24.49).
            _to_output()

            # ── "!" runs a command on this machine (v1.24.49) ──
            if remote_mode and user_input.startswith("!"):
                command = user_input[1:].strip()
                if not command:
                    _write(f"  {_DIM}Type a command after !, e.g. ! git status{_RESET}\n\n")
                    _draw_prompt()
                    continue
                globals()["_cmd_rec"] = []
                code, output = await _run_bang(command, cwd)
                if code != 0:
                    _out(f"  {_DIM}exit {code}{_RESET}\n")
                _write("\n")
                _pending_terminal.append(_terminal_block(command, code, output))
                await _record_command(node_client, "!" + command, cwd)
                _draw_prompt()
                continue

            # ── Slash commands ──
            if user_input.startswith("/"):
                cmd_word = user_input.split()[0].lower()
                if cmd_word in ("/exit", "/quit", "/q"):
                    if remote_mode and _server_mode:
                        # like leaving ssh (v1.25.16): back to this machine
                        globals()["_server_mode"] = False
                        _out(f"  {_DIM}Back on this machine: {_short_path(cwd)}{_RESET}\n\n")
                        _draw_prompt()
                        continue
                    break

                if remote_mode and _server_mode:
                    # v1.25.19: nothing else runs in server mode, and it is
                    # not sent to the model either
                    _out(f"  {_DIM_YELLOW}{_SERVER_ONLY_EXIT}{_RESET}\n\n")
                    _draw_prompt()
                    continue

                if remote_mode and cmd_word in _RECORDED_COMMANDS:
                    # Saved in this folder's conversation, so it shows in
                    # the history like any message (v1.24.47).
                    globals()["_cmd_rec"] = []

                if remote_mode:
                    if cmd_word == "/help":
                        _out(f"\n  {_BOLD}Node CLI commands{_RESET}\n\n"
                               f"  /help    — Show this help\n"
                               f"  /new     — Start a new session (clears this folder's conversation)\n"
                               f"  /cd      — Move to another folder and its conversation (Tab completes)\n"
                               f"  /copy    — Copy the last answer (/copy 2 = its second code block)\n"
                               f"  /update  — Update Syne on this machine (syne update)\n"
                               f"  /token   — Replace this machine's node token (and address)\n"
                               f"  /cost    — Show session token usage\n"
                               f"  /server  — Work on the server (tools, abilities, @file uploads)\n"
                               f"  /exit    — Exit CLI (in server mode: back to this machine)\n\n"
                               f"\n  ! command — Run it on this machine; Syne sees the output with your next message\n"
                               f"  @file     — Attach one file (Tab completes; a folder only leads to its files)\n"
                               f"  Ctrl+V    — Paste a screenshot from the clipboard as [Image #1]; dragging a file here attaches it\n\n"
                               f"  {_DIM}Shift+Enter or \\+Enter for new line. Paste with Ctrl+Shift+V or Ctrl+V.{_RESET}\n\n")
                        await _record_command(node_client, user_input, cwd)
                        _draw_prompt()
                        continue
                    elif cmd_word == "/cost":
                        _out(f"\n  {_BOLD}Session token usage{_RESET}\n"
                               f"  Input:  {_format_tokens(_session_usage.total_in)}\n"
                               f"  Output: {_format_tokens(_session_usage.total_out)}\n"
                               f"  Total:  {_format_tokens(_session_usage.total_in + _session_usage.total_out)}\n\n")
                        await _record_command(node_client, user_input, cwd)
                        _draw_prompt()
                        continue
                    elif cmd_word == "/copy":
                        _node_cli_copy(user_input[5:])
                        _draw_prompt()
                        continue
                    elif cmd_word == "/server":
                        # Server mode (v1.25.16): tools and abilities run on
                        # the server, @files are uploaded; /exit comes back.
                        if _server_mode:
                            _out(f"  {_DIM}Already in server mode; /exit goes back to this machine{_RESET}\n\n")
                        elif not node_client.server_meta.get("server_mode"):
                            _out(f"  {_DIM_YELLOW}Server mode is not available here (owner only; "
                                 f"an older server needs syne update){_RESET}\n\n")
                        else:
                            globals()["_server_mode"] = True
                            _out(f"  {_DIM}Server mode: tools and abilities run on the server, "
                                 f"@file is uploaded there. /exit comes back to this machine.{_RESET}\n\n")
                        _draw_prompt()
                        continue
                    elif cmd_word == "/cd":
                        # Another folder = its own conversation, like
                        # starting the CLI there (v1.24.48).
                        target = _cd_target(user_input[3:], cwd)
                        if not os.path.isdir(target):
                            _write(f"  {_FG_ERROR}No such folder: {_short_path(target)}{_RESET}\n\n")
                            _draw_prompt()
                            continue
                        try:
                            os.chdir(target)
                        except OSError as e:
                            _write(f"  {_FG_ERROR}Cannot open {_short_path(target)}: {e.strerror}{_RESET}\n\n")
                            _draw_prompt()
                            continue
                        cwd = target
                        _pending_terminal.clear()   # "!" output belonged to the old folder
                        _setup_screen()
                        _remote_header(node_client.server_meta, cwd)
                        _history.clear()
                        hist = await node_client.fetch_history(cwd=cwd)
                        if hist and hist.get("messages"):
                            _render_history(hist["messages"], hist.get("total", 0), _history)
                        else:
                            _write(f"\n  {_DIM}New conversation in this folder.{_RESET}\n\n")
                        _draw_prompt()
                        continue
                    elif cmd_word == "/update":
                        restarting = await _node_cli_update()
                        await _record_command(node_client, user_input, cwd)
                        if restarting:
                            restart_cli = True   # exec'd in finally, after cleanup
                            break
                        _draw_prompt()
                        continue
                    elif cmd_word == "/token":
                        listen_task = await _node_cli_token(node_client, listen_task, loop)
                        await _record_command(node_client, user_input, cwd)
                        _draw_prompt()
                        continue
                    elif cmd_word == "/new":
                        # Like starting the CLI again (v1.24.63): the server
                        # closes the session, the screen shows only the
                        # header, nothing of the old conversation is kept.
                        await node_client.send_message("/new", cwd=cwd)
                        _history.clear()
                        _pending_terminal.clear()
                        _pasted_images.clear()
                        globals()["_last_answer"] = ""
                        _session_usage.total_in = _session_usage.total_out = 0
                        _setup_screen()
                        _remote_header(node_client.server_meta, cwd)
                        _draw_prompt()
                        continue
                    else:
                        # Unknown here: say so instead of sending it to the model.
                        _out(f"  {_DIM_YELLOW}Unknown command {cmd_word} — see /help{_RESET}\n\n")
                        await _record_command(node_client, user_input, cwd)
                        _draw_prompt()
                        continue
                else:
                    handled = await _handle_cli_command(user_input, agent, user, chat_id)
                    if handled == "exit":
                        break
                    if handled:
                        _draw_prompt()
                        continue

            # ── Process message ──
            # Only the separator shows "Working…" (v1.24.46); the old
            # scroll-region spinner showed the same text a second time.
            _start_busy()

            if remote_mode:
                _r_streamed_text = False
                _r_streamed_thinking = False
                _r_in_thinking = False
                _r_thinking_done = False

                try:
                    if not node_client._connected.is_set():
                        _stop_spinner()
                        _write(f"  {_DIM_YELLOW}Reconnecting...{_RESET}\n")
                        if listen_task:
                            listen_task.cancel()   # the dead socket's loop (v1.25.20)
                        await node_client.connect()
                        listen_task = asyncio.create_task(node_client.listen())
                        _write(f"  {_DIM_GREEN}Reconnected.{_RESET}\n")
                    if _server_mode and not node_client.server_meta.get("server_mode"):
                        # Owner access is gone (seen at reconnect): back to
                        # this machine instead of every message being refused.
                        globals()["_server_mode"] = False
                        _stop_spinner()
                        _write(f"  {_DIM_YELLOW}Server mode ended: it is for the owner only. "
                               f"Not sent; press \u2191 to send it on this machine.{_RESET}\n\n")
                        _draw_prompt()
                        continue
                    if _missed_turn:
                        await _show_missed(node_client, cwd)

                    # "@" mentions attach files; earlier "!" output goes
                    # first (v1.24.49). The screen shows what was attached.
                    attached, notes, files = _file_attachments(user_input, cwd, node_client.max_file_size,
                                                              upload=_server_mode)
                    if node_client.server_meta.get("abilities_on_node") and not _server_mode:
                        # v1.24.70: the document stays here, only its location goes
                        attached += _document_paths(files)
                        files = [f for f in files if f.get("kind") != "document"]
                    if notes:
                        # Right under the message (v1.24.52): the echo left
                        # one blank line after it, the notes go there.
                        _write("\033[1A")
                        for note in notes:
                            _write(f"  {_HINT_GRAY}⎿  {note}{_RESET}\n")
                        _write("\n")
                    outgoing = "".join(_pending_terminal) + user_input + attached
                    node_client.server_mode_refused = False
                    _type_ahead.start()
                    try:
                        await node_client.send_message(outgoing, cwd=cwd, attachments=files, server=_server_mode)
                    finally:
                        _type_ahead.stop()
                    # Cleared only once sent (review 28 Dec 2026): a send that
                    # fails keeps the "!" output and the pasted images for ↑.
                    _pending_terminal.clear()
                    _pasted_images.clear()   # [Image #N] counts again from 1
                    if _server_mode and getattr(node_client, "server_mode_refused", False):
                        globals()["_server_mode"] = False
                        _write(f"\n  {_DIM_YELLOW}Server mode ended: it is for the owner only. "
                               f"Back on this machine.{_RESET}\n\n")
                    _stop_spinner()
                    _r_md.flush()
                    _r_md.reset()
                    _write(_RESET)
                    if _r_streamed_text:
                        _write("\n")
                    if node_client._last_response.strip():
                        globals()["_last_answer"] = node_client._last_response
                    if getattr(node_client, "timed_out", False):
                        # v1.25.61: the server was silent too long; it may still
                        # be working, its answer comes with the next message
                        from ..node.client import RESPONSE_IDLE_TIMEOUT
                        globals()["_missed_turn"] = user_input
                        _write(f"\n  {_DIM_YELLOW}No word from the server for "
                               f"{RESPONSE_IDLE_TIMEOUT // 60} minutes. It may still be working; "
                               f"the answer is shown with your next message.{_RESET}\n\n")
                    if not node_client._connected.is_set():
                        # v1.25.20: the connection dropped during the answer
                        globals()["_missed_turn"] = user_input
                        _write(f"\n  {_DIM_YELLOW}Connection lost during the answer. The server goes on; "
                               f"the rest is shown with your next message.{_RESET}\n\n")
                except (KeyboardInterrupt, asyncio.CancelledError):
                    _stop_spinner()
                    _write(f"{_RESET}\n  {_DIM_YELLOW}Cancelled{_RESET}\n")
                    _unqueue()
                except Exception as e:
                    # v1.25.20: no connection no longer closes the CLI; the
                    # mode ([server] or not) stays as it was
                    if not isinstance(e, _conn_errors()):
                        raise
                    _stop_spinner()
                    if listen_task:
                        listen_task.cancel()
                    node_client._connected.clear()
                    _write(f"{_RESET}\n  {_FG_ERROR}Not sent, the server cannot be reached ({e or type(e).__name__}). "
                           f"Press \u2191 to send it again.{_RESET}\n\n")

            else:
                # ── Local mode message handling ──
                _streamed_any_text = False
                _streamed_any_thinking = False
                _in_thinking = False
                _thinking_done = False
                _md = _MarkdownStream()

                _reasoning_visible = False
                _active_conv = agent.conversations._active.get(f"cli:{chat_id}")
                if _active_conv:
                    _reasoning_visible = _active_conv.reasoning_visible

                def _on_text(chunk: str):
                    nonlocal _streamed_any_text, _in_thinking, _thinking_done
                    _stop_spinner()
                    if not _streamed_any_text:
                        _streamed_any_text = True
                        if _streamed_any_thinking and not _thinking_done:
                            _thinking_done = True
                            _write(f"{_RESET}\n\n")
                        _in_thinking = False
                    _md.feed(chunk)

                def _on_thinking(chunk: str):
                    nonlocal _streamed_any_thinking, _in_thinking
                    _stop_spinner()
                    if not _reasoning_visible:
                        if not _streamed_any_thinking:
                            _streamed_any_thinking = True
                            _clear_echo_gap(); _write(f"  {_DIM_ITALIC}Thinking...{_RESET}")
                        return
                    if not _streamed_any_thinking:
                        _streamed_any_thinking = True
                        _in_thinking = True
                        _clear_echo_gap(); _write(f"  {_DIM_ITALIC}")
                    if not _in_thinking:
                        _in_thinking = True
                        _clear_echo_gap(); _write(f"  {_DIM_ITALIC}")
                    _write(chunk)

                try:
                    stream_cbs = StreamCallbacks(on_text=_on_text, on_thinking=_on_thinking)
                    agent.conversations.set_stream_callbacks(stream_cbs)

                    async def _on_tool_detail(name: str, args: dict, result_preview: str):
                        nonlocal _streamed_any_text
                        if _streamed_any_text:
                            _write("\n")
                            _streamed_any_text = False
                        _format_tool_activity(name, args, result_preview)

                    agent.conversations.set_tool_detail_callback(_on_tool_detail)

                    async def _on_tool(name: str):
                        pass

                    agent.conversations.set_tool_callback(_on_tool)

                    from ..communication.inbound import InboundContext
                    cli_inbound = InboundContext(
                        channel="cli", platform="cli", chat_type="direct",
                        conversation_label=user.get("display_name") or user.get("name", "user"),
                        chat_id=chat_id,
                    )
                    _type_ahead.start()
                    try:
                        response = await agent.conversations.handle_message(
                            platform="cli", chat_id=chat_id, user=user,
                            message=user_input,
                            message_metadata={"cwd": agent._cli_cwd, "inbound": cli_inbound},
                        )
                    finally:
                        _type_ahead.stop()

                    _stop_spinner()
                    _md.flush()
                    _md.reset()
                    _write(_RESET)

                    _active_conv_final = agent.conversations._active.get(f"cli:{chat_id}")
                    _revised = bool(getattr(_active_conv_final, "_last_reply_revised", False))
                    if _streamed_any_text and not _revised:
                        _write("\n")
                    elif _streamed_any_text and response:
                        # The streamed text was the first draft; the checks
                        # rewrote or tagged it. Show what was actually sent.
                        _write(f"\n\n  {_DIM_YELLOW}Revised reply (after checks):{_RESET}\n")
                        _write(f"  {response}\n")
                    elif response:
                        _write(f"  {response}\n")

                    in_tok = 0
                    out_tok = 0
                    if _active_conv_final:
                        last_resp = getattr(_active_conv_final, '_last_chat_response', None)
                        if last_resp:
                            in_tok = last_resp.input_tokens
                            out_tok = last_resp.output_tokens

                    if in_tok or out_tok:
                        _session_usage.total_in += in_tok
                        _session_usage.total_out += out_tok

                except (KeyboardInterrupt, asyncio.CancelledError):
                    _stop_spinner()
                    _write(f"{_RESET}\n  {_DIM_YELLOW}Cancelled{_RESET}\n")
                    _unqueue()

            _stop_busy()

            # Redraw prompt with Pi-style footer stats
            # Left: context %, Right: token usage + model name
            ctx_pct = ""
            if remote_mode:
                _model_name = _short_model_name(node_client.server_meta.get("model", ""))
            else:
                _model_name = _short_model_name(getattr(agent.provider, 'chat_model', ''))
                _conv_key = f"cli:{chat_id}"
                _conv = agent.conversations._active.get(_conv_key)
                if _conv and _conv.context_mgr and _conv._message_cache:
                    _usage = _conv.context_mgr.get_usage(_conv._message_cache)
                    _pct = _usage.get("usage_percent", 0)
                    if _pct > 90:
                        ctx_pct = f"{_FG_ERROR}{_pct}%{_RESET}"
                    elif _pct > 70:
                        ctx_pct = f"{_FG_WARNING}{_pct}%{_RESET}"
                    else:
                        ctx_pct = f"{_pct}%"

            stat_left = ctx_pct
            _tokens = f"↑{_format_tokens(_session_usage.total_in)} ↓{_format_tokens(_session_usage.total_out)}"
            stat_right = f"{_tokens}  {_model_name}"
            _draw_prompt(status_left=stat_left, status_right=stat_right)

    except Exception as e:
        _write(f"\n  {_DIM_RED}Error: {e}{_RESET}\n")
        if debug:
            import traceback
            _write(traceback.format_exc() + "\n")

    finally:
        # No resize redraw on the user's shell after the reset below (review
        # 28 Dec 2026): the handler set the scroll region again while the
        # disconnect was still awaited.
        try:
            asyncio.get_running_loop().remove_signal_handler(signal.SIGWINCH)
        except (NotImplementedError, RuntimeError, ValueError, AttributeError):
            pass
        _stop_spinner()
        _stop_busy(redraw=False)
        # Reset scroll region and clean up; the cursor shows again, except
        # when the CLI restarts itself (v1.24.55: it flashed until the new
        # one was ready)
        _stop_restart_spinner()
        if restart_cli:
            # the screen stays; the separator says it is restarting
            # (v1.24.57), the new process animates it until it is ready
            label = f" {_DIM_CYAN}{_SPINNER_FRAMES[0]}{_RESET} {_DIM}Restarting…{_RESET} "
            fill = max(0, _term_cols - _visible_len(label) - 2)
            _write(f"\033[{_sep_row};1H\033[2K{_DIM}──{_RESET}{label}{_DIM}{'─' * fill}{_RESET}"
                   f"\033[{_input_row};1H\033[2K")
        else:
            # The prompt area goes, "● Goodbye!" follows the conversation
            # like an answer (v1.24.58: it came under a leftover "> " line,
            # without the marker), and the shell carries on below it.
            clear = "".join(f"\033[{r};1H\033[2K" for r in range(_sr_end + 1, _term_rows + 1))
            _write(clear)
            _to_output()
            _write(f"\033[2K\n{_ANSWER_MARK}Goodbye!\n\n")
            _write("\0337\033[r\0338\033[?25h")
        if remote_mode:
            if listen_task:
                listen_task.cancel()
            await node_client.disconnect()
        elif agent:
            await agent.stop()
        if restart_cli:
            # v1.24.38: start the new version in this terminal. The session
            # lives on the server (per folder and machine), so the
            # conversation continues.
            _bin = _syne_bin()
            os.environ["SYNE_CLI_RESTARTED"] = str(time.time())
            try:
                os.execv(_bin, [_bin, "node", "cli"] + (["--debug"] if debug else []))
            except OSError:
                _write("\033[?25h\033[r")
                raise


async def _cli_status_callback(session_id: int, message: str):
    _write(f"\n  {_DIM_ITALIC}{message}{_RESET}\n")


async def _cli_subagent_callback(message: str, parent_session_id: int):
    """Render sub-agent notifications (start/resume/complete/incomplete/fail) in the CLI.

    Delivery callback signature is (message, parent_session_id) — note the
    argument order differs from status callbacks (session_id, message).
    CLI runs a single local session, so no per-session filtering is needed.
    """
    _write(f"\n  {_DIM_ITALIC}{message}{_RESET}\n")


async def _handle_cli_command(command: str, agent: SyneAgent, user: dict, chat_id: str) -> str | bool:
    cmd = command.split()[0].lower()

    if cmd in ("/exit", "/quit", "/q"):
        return "exit"

    elif cmd == "/help":
        _write(f"\n  {_BOLD}CLI Commands{_RESET}\n\n"
               f"  /help     — Show this help\n"
               f"  /status   — Show agent status\n"
               f"  /models   — Switch model\n"
               f"  /memory   — Search memories\n"
               f"  /clear    — Clear conversation history\n"
               f"  /cost     — Show session token usage\n"
               f"  /context  — Show context usage\n"
               f"  /exit     — Exit CLI\n\n"
               f"  {_DIM}Shift+Enter or \\+Enter for new line.{_RESET}\n\n")
        return True

    elif cmd == "/cost":
        _write(f"\n  {_BOLD}Session token usage{_RESET}\n"
               f"  Input:  {_format_tokens(_session_usage.total_in)}\n"
               f"  Output: {_format_tokens(_session_usage.total_out)}\n"
               f"  Total:  {_format_tokens(_session_usage.total_in + _session_usage.total_out)}\n\n")
        return True

    elif cmd == "/context":
        conv = agent.conversations._active.get(f"cli:{chat_id}")
        if conv:
            msg_count = len(conv._message_cache)
            from ..context import estimate_messages_tokens
            est_tokens = estimate_messages_tokens(conv._message_cache)
            ctx_window = conv.provider.context_window
            pct = min(100, int(est_tokens / ctx_window * 100)) if ctx_window else 0
            _write(f"\n  {_BOLD}Context usage{_RESET}\n"
                   f"  Messages: {msg_count}\n"
                   f"  Estimated tokens: ~{_format_tokens(est_tokens)}\n"
                   f"  Context window: {_format_tokens(ctx_window)}\n"
                   f"  Usage: ~{pct}%\n\n")
        else:
            _write(f"  {_DIM}No active conversation.{_RESET}\n\n")
        return True

    elif cmd == "/status":
        from ..db.models import get_config
        identity = await get_identity()
        model_name = getattr(agent.provider, 'chat_model', 'unknown')
        provider_name = agent.provider.name
        from ..db.connection import get_connection
        async with get_connection() as conn:
            mem_count = await conn.fetchval("SELECT COUNT(*) FROM memory")
            user_count = await conn.fetchval("SELECT COUNT(*) FROM users WHERE active = true")
            group_count = await conn.fetchval("SELECT COUNT(*) FROM groups WHERE enabled = true")
            session_count = await conn.fetchval("SELECT COUNT(*) FROM sessions WHERE status = 'active'")
            total_messages = await conn.fetchval("SELECT COUNT(*) FROM messages")
        tool_count = len(agent.tools.list_tools("owner"))
        ability_count = len(agent.abilities.list_all()) if agent.abilities else 0
        models = await get_config("provider.models", [])
        active_key = await get_config("provider.active_model", "gemini-pro")
        _active_entry = next((m for m in models if m.get("key") == active_key), {})
        _model_params = _active_entry.get("params") or {}
        thinking = _model_params.get("thinking_budget", "default")
        from .. import __version__ as syne_version
        _write(f"\n  {_BOLD}{identity.get('name', 'Syne')}{_RESET} · Syne v{syne_version}\n"
               f"  Model: {model_name} ({provider_name})\n"
               f"  Memories: {mem_count}\n"
               f"  Users: {user_count} | Groups: {group_count}\n"
               f"  Sessions: {session_count} active · {total_messages} messages\n"
               f"  Tools: {tool_count} | Abilities: {ability_count}\n"
               f"  Thinking: {thinking}\n\n")
        return True

    elif cmd == "/clear":
        key = f"cli:{chat_id}"
        if key in agent.conversations._active:
            conv = agent.conversations._active[key]
            from ..db.connection import get_connection
            async with get_connection() as conn:
                await conn.execute("DELETE FROM messages WHERE session_id = $1", conv.session_id)
            conv._message_cache.clear()
            _write(f"  {_DIM_GREEN}Conversation cleared.{_RESET}\n\n")
        else:
            _write(f"  {_DIM}No active conversation.{_RESET}\n\n")
        return True

    elif cmd == "/memory":
        parts = command.split(maxsplit=1)
        query = parts[1].strip() if len(parts) > 1 else ""
        if not query:
            _write(f"  {_DIM}Usage: /memory <search query>{_RESET}\n\n")
            return True
        from ..db.connection import get_connection
        async with get_connection() as conn:
            rows = await conn.fetch("""
                SELECT content, metadata, created_at FROM memory
                ORDER BY embedding <=> (
                    SELECT embedding FROM memory
                    WHERE content ILIKE '%' || $1 || '%'
                    LIMIT 1
                )
                LIMIT 5
            """, query)
        if not rows:
            async with get_connection() as conn:
                rows = await conn.fetch("""
                    SELECT content, metadata, created_at FROM memory
                    WHERE content ILIKE '%' || $1 || '%'
                    ORDER BY created_at DESC LIMIT 5
                """, query)
        if rows:
            _write(f"\n  {_BOLD}Memory search: {query}{_RESET}\n\n")
            for row in rows:
                content = row["content"]
                date = row["created_at"].strftime("%Y-%m-%d") if row["created_at"] else ""
                _write(f"  {_DIM}{date}{_RESET} {content}\n")
            _write("\n")
        else:
            _write(f"  {_DIM}No memories found for '{query}'.{_RESET}\n\n")
        return True

    elif cmd == "/models":
        from ..db.models import get_config, set_config
        models = await get_config("provider.models", [])
        active_key = await get_config("provider.active_model", "")
        if not models:
            _write(f"  {_DIM}No models registered.{_RESET}\n\n")
            return True
        _write(f"\n  {_BOLD}Select model:{_RESET}\n")
        for i, m in enumerate(models):
            key = m.get("key", "")
            label = m.get("label", key)
            model_id = m.get("model_id", "")
            active = " (active)" if key == active_key else ""
            _write(f"  {i+1}. {label} [{model_id}]{active}\n")
        _write(f"\n  {_DIM}Type number to select, or press Enter to cancel:{_RESET} \033[?25h")
        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(None, lambda: input().strip())
        if resp and resp.isdigit():
            idx = int(resp) - 1
            if 0 <= idx < len(models):
                new_key = models[idx].get("key", "")
                if new_key != active_key:
                    # Same behaviour as Telegram /models: the choice is kept;
                    # if the model cannot load, its original error is shown.
                    await set_config("provider.active_model", new_key)
                    await set_config("provider.chat_model", models[idx].get("model_id", ""))
                    conv_key = f"cli:{chat_id}"
                    if conv_key in agent.conversations._active:
                        del agent.conversations._active[conv_key]
                    try:
                        await agent.reload_provider()
                        _write(f"  {_DIM_GREEN}Switched to {models[idx].get('label', new_key)}{_RESET}\n\n")
                    except Exception as e:
                        _write(f"  {_DIM_RED}Default set to {models[idx].get('label', new_key)}, but it failed to load: {type(e).__name__}: {e}{_RESET}\n\n")
                else:
                    _write(f"  {_DIM}Already using {models[idx].get('label', new_key)}.{_RESET}\n\n")
        return True

    return False


# ── Arrow-key selector ──
async def cli_select(options: list[str], default: int = 0) -> int:
    selected = default
    total = len(options)
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    def _draw(first: bool = False):
        if not first:
            sys.stdout.write(f"\033[{total}A")
        for i, label in enumerate(options):
            sys.stdout.write(f"\033[2K\r")
            if i == selected:
                sys.stdout.write(f"  \033[1;36m> {label}\033[0m")
            else:
                sys.stdout.write(f"    {label}")
            sys.stdout.write("\n")
        sys.stdout.flush()

    def _read_selection() -> int:
        nonlocal selected
        _draw(first=True)
        try:
            tty.setraw(fd)
            while True:
                ch = sys.stdin.read(1)
                if ch == "\r" or ch == "\n":
                    return selected
                elif ch == "\x03":
                    return default
                elif ch == "\x1b":
                    seq = sys.stdin.read(2)
                    if seq == "[A":
                        selected = (selected - 1) % total
                    elif seq == "[B":
                        selected = (selected + 1) % total
                    else:
                        continue
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    _draw(first=False)
                    tty.setraw(fd)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _read_selection)
    return result
