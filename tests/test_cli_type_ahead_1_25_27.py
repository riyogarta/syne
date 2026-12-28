"""v1.25.27 (Riyo, 28 Dec 2026): syne cli reads keys while an answer runs.
They go to the prompt line, Enter queues the message, queued messages are
sent one by one when the answer is done."""

import os
import threading
import time
from pathlib import Path

import syne.channels.cli_channel as cli


def _feed(monkeypatch, chunks):
    """Run the type-ahead reader on a pipe fed with `chunks`."""
    r, w = os.pipe()
    drawn = []
    monkeypatch.setattr(cli, "_write", lambda t: drawn.append(t))
    monkeypatch.setattr(cli, "_queued", [])
    monkeypatch.setattr(cli, "_typed_ahead", "")
    ta = cli._TypeAhead()
    t = threading.Thread(target=ta._run, args=(r,), daemon=True)
    t.start()
    for c in chunks:
        os.write(w, c)
        time.sleep(0.05)
    time.sleep(0.15)
    ta._stop.set()
    t.join(1)
    os.close(w)
    os.close(r)
    return cli._queued, cli._typed_ahead, drawn


def test_enter_queues_and_rest_stays_typed(monkeypatch):
    q, typed, drawn = _feed(monkeypatch, [b"halo\r", "cek lagi ".encode(), b"ya"])
    assert q == ["halo"] and typed == "cek lagi ya"
    assert any("[1 queued]" in d for d in drawn)
    assert all(d.startswith("\0337") and d.endswith("\0338") for d in drawn)


def test_backspace_arrows_and_ctrl_u(monkeypatch):
    q, typed, _ = _feed(monkeypatch, [b"abc\x7f", b"\x1b[A\x1b[D", b"d", b"\x15xy"])
    assert q == [] and typed == "xy"


def test_paste_keeps_newlines(monkeypatch):
    q, typed, _ = _feed(monkeypatch, [b"\x1b[200~satu\r\ndua\x1b[201~", b"\r"])
    assert q == ["satu\ndua"] and typed == ""


def test_empty_enter_queues_nothing(monkeypatch):
    q, typed, _ = _feed(monkeypatch, [b"\r", b"   \r"])
    assert q == []


def test_utf8_split_across_reads(monkeypatch):
    raw = "café".encode()
    q, typed, _ = _feed(monkeypatch, [raw[:4], raw[4:]])
    assert typed == "café"


def test_ctrl_c_brings_queued_back_to_the_prompt(monkeypatch):
    monkeypatch.setattr(cli, "_queued", ["satu", "dua"])
    monkeypatch.setattr(cli, "_typed_ahead", "tiga")
    cli._unqueue()
    assert cli._queued == [] and cli._typed_ahead == "satu\ndua\ntiga"


def test_wired_into_the_loop():
    src = (Path(cli.__file__)).read_text()
    assert "user_input = _queued.pop(0)" in src
    assert src.count("_type_ahead.start()") >= 3   # remote turn, local turn, after approval
    assert src.count("_type_ahead.stop()") >= 3
    assert "_blocking_read_line, _history, _initial" in src


def test_ctrl_j_and_alt_enter_make_a_new_line(monkeypatch):
    q, typed, _ = _feed(monkeypatch, [b"satu", b"\n", b"dua", b"\x1b\r", b"tiga", b"\r"])
    assert q == ["satu\ndua\ntiga"] and typed == ""
