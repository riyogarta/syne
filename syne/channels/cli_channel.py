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


def _write(text: str):
    sys.stdout.write(text)
    sys.stdout.flush()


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


def _setup_screen():
    """Clear screen and set up scroll region with fixed prompt at bottom."""
    global _term_rows, _term_cols, _sr_end, _sep_row, _input_row
    _term_rows = _term_height()
    _term_cols = _term_width()
    _sr_end = _term_rows - 2     # scroll region: rows 1.._sr_end
    _sep_row = _term_rows - 1    # separator line
    _input_row = _term_rows      # prompt "> " line
    _write("\033[2J\033[H")                  # clear screen + home
    _write(f"\033[1;{_sr_end}r")             # set scroll region
    _write(f"\033[{_sr_end};1H")             # cursor at bottom of scroll region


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
        _sr_end = new_sr_end
        _sep_row = new_sep_row
        _input_row = new_input_start
        _write(f"\033[1;{_sr_end}r")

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
            prefix = "> " if i == 0 and (not buf_lines or len(buf_lines) <= max_vis or start == 0) else "  "
            if i > 0 or (buf_lines and len(buf_lines) > max_vis and start > 0):
                prefix = "  "  # continuation
            if i == 0 and start == 0:
                prefix = "> "
            _write(f"\033[{row};1H\033[2K{prefix}{line}")

        # Position cursor on the right line and column
        cursor_row = new_input_start + vis_cursor_line
        _write(f"\033[{cursor_row};{cursor_col + 3}H")
    else:
        _write(f"\033[{new_input_start};1H\033[2K> {buf}")
        _write(f"\033[{new_input_start};{cursor_col + 3}H")

    _write("\0338")  # restore cursor


def _move_to_input(buf="", cursor_col=0):
    """Move cursor to the input line for typing."""
    _write(f"\033[{_input_row};{cursor_col + 3}H")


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


def _mark_answer_block() -> None:
    """The next answer text line opens a new block and gets the marker
    (at the start of an answer and after each tool box)."""
    global _answer_mark_pending
    _answer_mark_pending = True


def _lead(prefix: str) -> str:
    """Put the answer marker in place of the base indent, once per block."""
    global _answer_mark_pending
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

    def feed(self, chunk: str) -> None:
        self._buf += chunk
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit_line(line)
            _write("\n")

    def flush(self) -> None:
        if self._buf:
            self._emit_line(self._buf)
            self._buf = ""

    def reset(self) -> None:
        self._buf = ""
        self._in_code_block = False
        self._list_depth = 0
        self._in_list = False
        self._last_was_blank = False

    def _style_inline(self, text: str) -> str:
        """Apply inline markdown styling (bold, code, italic)."""
        text = _MD_BOLD.sub(f'{_BOLD}\\1{_RESET}', text)
        text = _MD_CODE.sub(f'{_DIM_CYAN}\\1{_RESET}', text)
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
            _write(f"{_lead(_BASE_INDENT)}{_DIM_CYAN}{line}{_RESET}")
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
_REMOTE_SLASH_COMMANDS = ["/help", "/new", "/cd", "/update", "/token", "/cost", "/exit"]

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
    "/update": "Update Syne on this machine",
    "/token": "Replace this machine's node token and address",
    "/cost": "Show token usage of this session",
    "/exit": "Exit the CLI",
}


def _complete_dir(buf: str) -> str:
    """Tab after "/cd ": complete the folder name (one match: the whole
    name and "/"; several: their common start). Hidden folders only when
    the typed name starts with a dot."""
    typed = buf[4:]
    head, part = os.path.split(typed)
    base = os.path.expanduser(head) if head else "."
    try:
        names = sorted(e.name for e in os.scandir(base)
                       if e.is_dir() and e.name.startswith(part)
                       and (part.startswith(".") or not e.name.startswith(".")))
    except OSError:
        return buf
    if not names:
        return buf
    done = names[0] + "/" if len(names) == 1 else os.path.commonprefix(names)
    return "/cd " + os.path.join(head, done) if head else "/cd " + done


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


def _command_hints(buf: str) -> list[str]:
    """Commands matching what is typed: shown while the input is a single
    word starting with "/" (v1.24.38)."""
    if not buf.startswith("/") or " " in buf or "\n" in buf:
        return []
    return [c for c in _SLASH_COMMANDS if c.startswith(buf.lower())]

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
    _write(f"\n  {bg}{' ' * pad}{_BG_RESET}\n")  # top padding line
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
        if not select.select([fd], [], [], 2.0)[0]:
            break  # end marker never came: keep what arrived
        chunk = os.read(fd, 4096)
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


def _read_key(fd: int) -> tuple[str, str]:
    """Read one key press from raw fd. Returns (key_name, char_data)."""
    ch = os.read(fd, 1)
    if not ch:
        return ("eof", "")
    b = ch[0]

    if b == 0x1b:  # ESC — start of escape sequence
        # Check for more bytes (timeout 50ms)
        if select.select([fd], [], [], 0.05)[0]:
            seq = ch
            while select.select([fd], [], [], 0.01)[0]:
                seq += os.read(fd, 1)
                if seq == _PASTE_START:
                    return ("paste", _read_paste(fd))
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
        return ("paste", _clipboard_text())

    # Multi-byte UTF-8
    if b >= 0x80:
        needed = 1 if b < 0xe0 else (2 if b < 0xf0 else 3)
        more = os.read(fd, needed)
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
    wrap_width = max(1, w - 2)  # 2 for "> " prefix

    visual, logical = _layout_visual_lines(buf, wrap_width)
    vis_cursor, vis_col = _find_visual_cursor(visual, logical, cursor)

    max_editor = max(5, h * 3 // 10)
    editor_lines = min(len(visual), max_editor)
    if editor_lines < 1:
        editor_lines = 1

    # /command hints sit between the separator and the input (v1.24.38)
    hints = _command_hints(buf)[:max(0, h // 3)]
    n_hints = len(hints)

    new_sr_end = h - 1 - editor_lines - n_hints
    new_sep_row = new_sr_end + 1
    new_input_start = new_sep_row + 1 + n_hints

    # Update scroll region if changed
    if new_sr_end != _sr_end or new_input_start != _input_row:
        old_sep = _sep_row
        _sr_end = new_sr_end
        _sep_row = new_sep_row
        _input_row = new_input_start
        _write(f"\033[1;{_sr_end}r")
        # Rows given back to the scroll region (hints gone, editor smaller)
        for row in range(old_sep, new_sep_row):
            _write(f"\033[{row};1H\033[2K")

    _draw_separator()

    # Command and its description, both readable (v1.24.48: the
    # description was dim and easy to miss).
    pad = max((len(c) for c in hints), default=0) + 2
    for i, cmd in enumerate(hints):
        desc = _COMMAND_HINTS.get(cmd, "")
        line = f"  {cmd:<{pad}}{desc}"[:max(1, w - 1)]
        _write(f"\033[{new_sep_row + 1 + i};1H\033[2K{_BOLD}{line[:pad + 2]}{_RESET}{line[pad + 2:]}")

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
            prefix = "> "
        else:
            prefix = "  "
        # Only show "> " for the very first visual line
        if start + i == 0:
            prefix = "> "
        else:
            prefix = "  "
        _write(f"\033[{row};1H\033[2K{prefix}{text}")

    # Clear leftover rows from previous taller editor
    clear_from = new_input_start + len(visible)
    clear_to = new_input_start + _prev_editor_height
    for row in range(clear_from, min(clear_to, h) + 1):
        _write(f"\033[{row};1H\033[2K")

    _prev_editor_height = editor_lines

    cursor_row = new_input_start + vis_cursor_row
    _write(f"\033[{cursor_row};{vis_col + 3}H")


def _reset_editor_to_single():
    """Reset scroll region back to single-line prompt layout."""
    global _sr_end, _sep_row, _input_row
    h = _term_rows
    w = _term_cols
    # Rows the taller editor / command hints used go back to the scroll
    # region: blank them so they do not scroll up as leftovers.
    for row in range(_sep_row, h - 1):
        _write(f"\033[{row};1H\033[2K")
    _sr_end = h - 2
    _sep_row = h - 1
    _input_row = h
    _write(f"\033[1;{_sr_end}r")
    # Clear the prompt area rows
    _write(f"\033[{_sep_row};1H\033[2K{_DIM}{'─' * w}{_RESET}")
    _write(f"\033[{_input_row};1H\033[2K")
    # Clear any extra rows that were part of the multiline editor
    for row in range(_input_row + 1, h + 1):
        _write(f"\033[{row};1H\033[2K")
    _write(f"\033[{_sr_end};1H")


def _blocking_read_line(history: list[str]) -> str | None:
    """Read a line with editing in the fixed prompt area. Blocking."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    buf = ""
    cursor = 0
    hist_idx = -1
    hist_save = ""

    # Draw clean prompt; bracketed paste on while reading (off in finally)
    _write(f"\033[{_input_row};1H\033[2K> \033[?2004h")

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
                continue

            if key == "enter":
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
                wrap_w = max(1, _term_cols - 2)
                vis, logic = _layout_visual_lines(buf, wrap_w)
                vi, vc = _find_visual_cursor(vis, logic, cursor)
                _text, _li, _cs = vis[vi]
                cursor = sum(len(logic[j]) + 1 for j in range(_li)) + _cs
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                _redraw_input(buf, cursor)
                tty.setraw(fd)

            elif key == "end":
                # Go to end of current visual line
                wrap_w = max(1, _term_cols - 2)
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

            elif key == "up":
                # Navigate visual lines (including wrapped), history at top
                wrap_w = max(1, _term_cols - 2)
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
                wrap_w = max(1, _term_cols - 2)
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
                if buf.startswith("/cd ") and "\n" not in buf:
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
                    matches = [c for c in _SLASH_COMMANDS if c.startswith(buf)]
                    if matches:
                        # One match: complete it; several: their common start.
                        buf = matches[0] if len(matches) == 1 else os.path.commonprefix(matches)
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
        _write(f"  {_DIM_ITALIC}{motto}{_RESET}\n")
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
            if not content.startswith("/"):
                history.append(content)
            for i, line in enumerate(content.split("\n")):
                mark = f"{_DIM}>{_RESET} " if i == 0 else "  "
                _write(f"\n{mark}\033[48;2;52;53;65m{line} \033[49m")
            _write("\n\n")
        else:
            _mark_answer_block()
            md.feed(content + "\n")
            md.flush()
            md.reset()
            _write(_RESET)
    _write(f"\n  {_DIM}── end of history ──{_RESET}\n\n")


def _to_output() -> None:
    """Put the cursor at the bottom of the conversation area, where the next
    line of output is written (and scrolls the area up)."""
    _write(f"\033[{_sr_end};1H")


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


async def _node_cli_update() -> bool:
    """/update, laid out like Telegram's /update (v1.24.44): one short line
    per stage (checking, updating vA -> vB, updated), no commit list; the
    separator only shows a spinner while a step runs. True when a new
    version was installed: the CLI then restarts itself."""
    from .. import __version__ as current
    syne_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def _say(text: str) -> None:
        _out(f"\033[2K  {text}\n")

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
    ok, out = await _run_step("Working…", "git", "pull", "--ff-only", "-q", "origin", "main",
                              cwd=syne_dir, timeout=300)
    if not ok:
        return _fail("Git pull failed", out)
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
    if remote_mode:
        _SLASH_COMMANDS[:] = _REMOTE_SLASH_COMMANDS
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

                    _write(f"\n  {_BOLD}Allow edit to {os.path.basename(file_path)}?{_RESET} (y/a/n): ")
                    loop = asyncio.get_running_loop()
                    resp = await loop.run_in_executor(None, lambda: input().strip().lower())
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
                _write(f"  {_DIM_ITALIC}{motto}{_RESET}\n")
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
                        _write(f"  {_DIM_ITALIC}Thinking...{_RESET}")
                    return
                if not _r_streamed_thinking:
                    _r_streamed_thinking = True
                    _r_in_thinking = True
                    _write(f"  {_DIM_ITALIC}")
                if not _r_in_thinking:
                    _r_in_thinking = True
                    _write(f"  {_DIM_ITALIC}")
                _write(text)

            def _remote_on_tool_activity(name: str, args: dict, result_preview: str):
                nonlocal _r_streamed_text
                if _r_streamed_text:
                    _write("\n")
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
        if remote_mode:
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

        # ── Draw initial prompt area ──
        _draw_prompt()

        # ── REPL loop ──
        global _last_tool_key
        _last_ctrl_c = 0.0
        loop = asyncio.get_running_loop()

        while True:
            try:
                # Move cursor to input area and read
                _move_to_input()
                user_input = await loop.run_in_executor(None, _blocking_read_line, _history)
            except KeyboardInterrupt:
                now = time.time()
                if now - _last_ctrl_c < 0.5:
                    break
                _last_ctrl_c = now
                # Show warning in scroll region
                _write(f"\033[{_sr_end};1H\033[2K")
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
            _write(f"\033[{_sr_end};1H\033[2K")
            _bg_user = "\033[48;2;52;53;65m"
            _bg_off = "\033[49m"
            _user_lines = user_input.split("\n")
            for _i, _ul in enumerate(_user_lines):
                _mark = f"{_DIM}>{_RESET} " if _i == 0 else "  "   # v1.24.39
                _write(f"\n{_mark}{_bg_user}{_ul} {_bg_off}")
            _write("\n\n")
            _mark_answer_block()

            # Clear input line
            _write(f"\033[{_input_row};1H\033[2K> ")

            # ── Slash commands ──
            if user_input.startswith("/"):
                # Command output goes to the conversation area, not onto the
                # "> " input line the cursor was just left on (v1.24.43).
                _to_output()
                cmd_word = user_input.split()[0].lower()
                if cmd_word in ("/exit", "/quit", "/q"):
                    break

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
                               f"  /update  — Update Syne on this machine (syne update)\n"
                               f"  /token   — Replace this machine's node token (and address)\n"
                               f"  /cost    — Show session token usage\n"
                               f"  /exit    — Exit CLI\n\n"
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
                    elif cmd_word != "/new":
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
                        await node_client.connect()
                        listen_task = asyncio.create_task(node_client.listen())
                        _write(f"  {_DIM_GREEN}Reconnected.{_RESET}\n")

                    await node_client.send_message(user_input, cwd=cwd)
                    _stop_spinner()
                    _r_md.flush()
                    _r_md.reset()
                    _write(_RESET)
                    if _r_streamed_text:
                        _write("\n")
                except (KeyboardInterrupt, asyncio.CancelledError):
                    _stop_spinner()
                    _write(f"{_RESET}\n  {_DIM_YELLOW}Cancelled{_RESET}\n")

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
                            _write(f"  {_DIM_ITALIC}Thinking...{_RESET}")
                        return
                    if not _streamed_any_thinking:
                        _streamed_any_thinking = True
                        _in_thinking = True
                        _write(f"  {_DIM_ITALIC}")
                    if not _in_thinking:
                        _in_thinking = True
                        _write(f"  {_DIM_ITALIC}")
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
                    response = await agent.conversations.handle_message(
                        platform="cli", chat_id=chat_id, user=user,
                        message=user_input,
                        message_metadata={"cwd": agent._cli_cwd, "inbound": cli_inbound},
                    )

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
        _stop_spinner()
        _stop_busy(redraw=False)
        # Reset scroll region and clean up
        _write("\033[r")  # reset scroll region to full screen
        _write(f"\033[{_term_rows};1H\n")  # move to bottom
        if not restart_cli:
            _write(f"  {_DIM}Goodbye!{_RESET}\n")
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
            os.execv(_bin, [_bin, "node", "cli"] + (["--debug"] if debug else []))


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
        _write(f"\n  {_DIM}Type number to select, or press Enter to cancel:{_RESET} ")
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
