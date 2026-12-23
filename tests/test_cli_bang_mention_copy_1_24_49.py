"""v1.24.49: node CLI "!" commands, "@" attachments and /copy."""
import asyncio
import inspect
import os
import re

from syne.channels import cli_channel as C


def _plain(parts):
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b[78]", "", "".join(parts))


# ── "!" ──

def test_run_bang_streams_output_and_exit_code(monkeypatch, tmp_path):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_start_busy", lambda *a: None)
    monkeypatch.setattr(C, "_stop_busy", lambda *a, **k: None)
    (tmp_path / "a.txt").write_text("x")
    code, output = asyncio.run(C._run_bang("ls; echo oops >&2; exit 3", str(tmp_path)))
    assert code == 3
    assert output.splitlines() == ["a.txt", "oops"]
    assert "  a.txt\n" in _plain(out)


def test_terminal_block_and_strip():
    block = C._terminal_block('git status "x"', 0, "On branch main")
    assert block.startswith("<syne-terminal command=\"git status 'x'\" exit=\"0\">\nOn branch main\n")
    msg = block + "kenapa begitu?"
    assert C._strip_attachments(msg) == "kenapa begitu?"
    long = C._terminal_block("x", 1, "a" * (C._SHELL_CTX_MAX + 50))
    assert "… (earlier output cut)" in long and len(long) < C._SHELL_CTX_MAX + 200


def test_bang_wired_in_run_cli():
    src = inspect.getsource(C.run_cli)
    i = src.index('if remote_mode and user_input.startswith("!"):')
    block = src[i:i + 1200]
    for part in ("_run_bang(command, cwd)", "_pending_terminal.append(_terminal_block(command, code, output))",
                 'await _record_command(node_client, "!" + command, cwd)'):
        assert part in block, part
    # before the slash commands and before anything is sent to the model
    assert i < src.index("# ── Slash commands ──") < src.index("# ── Process message ──")
    assert 'outgoing = "".join(_pending_terminal) + user_input + attached' in src
    assert "_pending_terminal.clear()" in src


# ── "@" ──

def test_file_attachments(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("x = 1\n")
    text = "lihat @app.py, @src juga @nope.py serta email a@b.com"
    blocks, notes, files = C._file_attachments(text, str(tmp_path))
    assert files == []
    # laptop mode (v1.25.16): the location goes, not the content
    assert "print('hi')" not in blocks and "m.py" not in blocks
    assert '<syne-file path="app.py">' in blocks and str(tmp_path / "app.py") in blocks
    assert notes == ["@app.py: location sent, the file stays here",
                     "@src: folder, not attached (@ takes one file)"]
    assert C._strip_attachments(text + blocks) == text


def test_file_attachment_count_limit(tmp_path):
    for i in range(10):
        (tmp_path / f"f{i}.txt").write_text("x")
    text = " ".join(f"@f{i}.txt" for i in range(10))
    _, notes, files = C._file_attachments(text, str(tmp_path), 1000, upload=True)
    assert len(files) == C._UPLOAD_MAX_FILES
    assert notes[-1] == f"@f9.txt: not sent, at most {C._UPLOAD_MAX_FILES} files per message"


def test_complete_mention(tmp_path, monkeypatch):
    (tmp_path / "agent.py").write_text("")
    (tmp_path / "agents").mkdir()
    (tmp_path / "readme.md").write_text("")
    monkeypatch.chdir(tmp_path)
    assert C._complete_mention("lihat @rea") == "lihat @readme.md "
    assert C._complete_mention("lihat @age") == "lihat @agent"
    assert C._complete_mention("lihat @agents") == "lihat @agents/"
    assert C._complete_mention("tanpa mention") == "tanpa mention"
    # /cd still offers folders only
    assert C._complete_dir("/cd a") == "/cd agents/"


def test_hints_for_bang_and_at(monkeypatch):
    monkeypatch.setattr(C, "_remote_cli", True)
    assert C._command_hints("!") == ["!"]
    assert C._command_hints("lihat @") == ["@"]
    assert C._command_hints("lihat @x") == []
    monkeypatch.setattr(C, "_remote_cli", False)
    assert C._command_hints("!") == []


def test_render_history_hides_attachments(monkeypatch):
    out, hist = [], []
    monkeypatch.setattr(C, "_write", out.append)
    stored = C._terminal_block("ls", 0, "a.txt") + "cek @a.txt" + '\n\n<syne-file path="a.txt">\nISI\n</syne-file>'
    C._render_history([{"role": "user", "content": stored},
                       {"role": "assistant", "content": "Oke"}], 2, hist)
    text = _plain(out)
    assert "> cek @a.txt" in text and "ISI" not in text and "syne-terminal" not in text
    assert hist == ["cek @a.txt"]
    assert C._last_answer == "Oke"


# ── /copy ──

def test_code_blocks():
    t = "Ini:\n```bash\nls -la\n```\ndan\n```\nx\ny\n```"
    assert C._code_blocks(t) == [("bash", "ls -la"), ("", "x\ny")]


def test_copy_answer_and_block(monkeypatch):
    out, copied = [], []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_copy_to_clipboard", lambda t: copied.append(t) or "wl-copy")
    monkeypatch.setattr(C, "_last_answer", "Jalankan:\n```bash\nls -la\n```\nSelesai.")
    C._node_cli_copy("")
    assert copied[-1].startswith("Jalankan:") and copied[-1].endswith("Selesai.")
    text = _plain(out)
    assert "✓ Copied the last answer" in text and "/copy 1 (bash, 1 lines)" in text
    C._node_cli_copy("1")
    assert copied[-1] == "ls -la"
    out.clear()
    C._node_cli_copy("5")
    assert "No code block 5" in _plain(out)


def test_copy_nothing_yet(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_last_answer", "")
    C._node_cli_copy("")
    assert "Nothing to copy yet" in _plain(out)


def test_copy_falls_back_to_osc52(monkeypatch):
    import shutil
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert C._copy_to_clipboard("halo") == "terminal"
    assert out == ["\033]52;c;aGFsbw==\a"]


def test_answer_remembered_after_turn():
    src = inspect.getsource(C.run_cli)
    assert 'globals()["_last_answer"] = node_client._last_response' in src
    assert 'elif cmd_word == "/copy":' in src and "/copy" in C._REMOTE_SLASH_COMMANDS


def test_server_records_bang_commands():
    from syne.gateway.server import Gateway
    src = inspect.getsource(Gateway._record_command)
    assert 'command.startswith(("/", "!"))' in src
