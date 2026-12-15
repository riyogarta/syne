"""v1.24.39: CLI layout — answer marker, list end after a blank line."""
import re

from syne.channels import cli_channel as C


def _render(monkeypatch, text, width=80):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_term_cols", width)
    C._mark_answer_block()
    md = C._MarkdownStream()
    md.feed(text)
    md.flush()
    return re.sub(r"\x1b\[[0-9;]*m", "", "".join(out)).split("\n")


def test_paragraph_after_list_back_at_base_indent(monkeypatch):
    lines = _render(monkeypatch, "Intro.\n\n- satu\n- dua\n\nPenutup di sini.\n")
    assert lines[0] == "● Intro."
    assert "  • satu" in lines and "  • dua" in lines
    assert "  Penutup di sini." in lines          # not "    Penutup..."


def test_indented_continuation_stays_in_list(monkeypatch):
    lines = _render(monkeypatch, "- item\n\n  lanjutan item\n")
    assert "    lanjutan item" in lines


def test_marker_once_per_block(monkeypatch):
    lines = _render(monkeypatch, "Satu.\nDua.\n")
    assert lines[0] == "● Satu." and lines[1] == "  Dua."


def test_tool_box_starts_new_block_and_shell_label(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_term_width", lambda: 80)
    monkeypatch.setattr(C, "_last_tool_key", "")
    C._answer_mark_pending = False
    C._format_tool_activity("shell", {"command": "ls -la"}, "total 8")
    assert C._answer_mark_pending is True
    assert "$ ls -la" in re.sub(r"\x1b\[[0-9;]*m", "", "".join(out))


def test_user_message_gets_prompt_mark():
    import inspect
    src = inspect.getsource(C.run_cli)
    assert '_mark = f"{_DIM}>{_RESET} " if _i == 0 else "  "' in src


def test_busy_indicator_on_separator(monkeypatch):
    import asyncio
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_term_cols", 80)
    monkeypatch.setattr(C, "_sep_row", 29)

    async def go():
        C._start_busy()
        await asyncio.sleep(0.25)
        assert C._busy_task is not None and not C._busy_task.done()
        C._stop_busy()
        assert C._busy_task is None
    asyncio.run(go())
    text = "".join(out)
    assert "\0337\033[29;1H" in text and "Working…" in text and "Ctrl+C to interrupt" in text
    # stopped: the plain separator is drawn back
    assert text.rstrip().endswith("\0338")


def test_busy_runs_for_the_whole_turn():
    import inspect
    src = inspect.getsource(C.run_cli)
    assert src.index("_start_busy()") < src.index("_stop_busy()") < src.index("# Redraw prompt with Pi-style footer stats")


def test_header_shows_versions():
    import inspect
    from syne.gateway.protocol import MetaMsg
    assert "version" in MetaMsg.__dataclass_fields__
    src = inspect.getsource(C._remote_header)
    assert 'f"  {_DIM}Remote | {_ver} | Model:' in src
    assert '_ver += f" (server v{_server_v})"' in src


def test_command_output_goes_to_conversation_area(monkeypatch):
    import asyncio
    import inspect
    src = inspect.getsource(C.run_cli)
    i = src.index('# Clear input line')
    assert src.index("_to_output()", i) < src.index('if user_input.startswith("/"):', i)
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_sr_end", 20)
    C._to_output()
    assert out == ["\033[20;1H"]
    # the busy label is the only "Checking for updates" (no duplicate line)
    upd = inspect.getsource(C._node_cli_update)
    assert '_write(f"  {_DIM}Checking for updates...' not in upd


def test_turn_shows_working_only_on_separator():
    # v1.24.46: no second "Working..." in the conversation area
    import inspect
    src = inspect.getsource(C.run_cli)
    assert "await _start_spinner()" not in src
    assert "_start_busy()" in src


def test_answer_goes_to_conversation_area_not_prompt_line():
    # v1.24.49: chat answers too, not only /commands; with the scroll-region
    # spinner gone nothing else moved the cursor off the prompt line
    import inspect
    src = inspect.getsource(C.run_cli)
    i = src.index('# Clear input line')
    j = src.index("_to_output()", i)
    assert j < src.index("# ── Process message ──", i)
    assert j < src.index("_start_busy()", i)


def test_region_bottom_moves_text_with_it(monkeypatch):
    # v1.24.50: growing prompt area scrolls the text up first (it was drawn
    # over); shrinking scrolls it back down (it left a blank band)
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_sr_end", 18)
    C._set_region_bottom(12)
    assert out[-1] == "\0337\033[1;18r\033[18;1H" + "\n" * 6 + "\033[1;12r\0338"
    assert C._sr_end == 12
    C._set_region_bottom(18)
    assert out[-1] == "\0337\033[1;18r\033[1;1H\033[6L\0338"
    assert C._sr_end == 18
    out.clear()
    C._set_region_bottom(18)
    assert out == []


def test_reset_editor_does_not_blank_rows(monkeypatch):
    import inspect
    src = inspect.getsource(C._reset_editor_to_single)
    assert "_set_region_bottom(h - 2)" in src
    assert "for row in range(_sep_row, h - 1)" not in src
