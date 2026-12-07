"""Fixes from review v1.23.38-77 (backup/restore validation, session lock
race, account links)."""
import asyncio
import bz2
import os
import shutil

import pytest

import syne.cli.cmd_backup as CB


# ── backup / restore ──────────────────────────────────────────────────────

def test_compression_read_from_magic_bytes(tmp_path):
    p = tmp_path / "mislabelled.sql.gz"
    p.write_bytes(bz2.compress(b"SELECT 1;\n"))
    assert CB._compression(str(p)) == "bzip2"
    assert CB._decompress_cmd(str(p))[0] == "bunzip2"


@pytest.mark.skipif(not shutil.which("bzip2"), reason="bzip2 not installed")
def test_damaged_backup_is_refused(tmp_path):
    good = tmp_path / "g.sql.bz2"
    good.write_bytes(bz2.compress(b"SELECT 1;\n" * 1000))
    assert CB._check_backup_file(str(good)) == ""
    bad = tmp_path / "b.sql.bz2"
    bad.write_bytes(good.read_bytes()[:40])
    assert "damaged" in CB._check_backup_file(str(bad))
    empty = tmp_path / "e.sql"
    empty.write_bytes(b"")
    assert "empty" in CB._check_backup_file(str(empty))


@pytest.mark.skipif(not shutil.which("bzip2"), reason="bzip2 not installed")
def test_restore_refuses_before_drop(tmp_path, monkeypatch):
    bad = tmp_path / "b.sql.bz2"
    bad.write_bytes(b"BZh91AY&SY" + b"\x00" * 20)
    calls = []
    real_run = CB.subprocess.run

    def fake_run(cmd, *a, **k):
        if cmd[0] == "docker":
            calls.append(cmd)
            return type("R", (), {"returncode": 0, "stdout": "running", "stderr": ""})()
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(CB.subprocess, "run", fake_run)
    monkeypatch.setattr(CB, "_read_env_value", lambda *a: "syne")
    monkeypatch.setattr(CB, "_get_syne_dir", lambda: str(tmp_path))
    ok, msg = CB.run_restore(str(bad))
    assert not ok and "Nothing was changed" in msg
    assert not any("DROP DATABASE" in " ".join(c) for c in calls)


def test_backup_output_always_named_bz2(tmp_path, monkeypatch):
    seen = {}

    def fake_dump(output, user, name):
        seen["out"] = output
        open(output, "wb").close()
        return True, ""

    monkeypatch.setattr(CB, "_dump_to", fake_dump)
    monkeypatch.setattr(CB, "_read_env_value", lambda *a: "syne")
    monkeypatch.setattr(CB, "_get_syne_dir", lambda: str(tmp_path))
    monkeypatch.setattr(CB, "_list_backups", lambda: [])
    monkeypatch.setattr(CB.subprocess, "run", lambda *a, **k: type(
        "R", (), {"returncode": 0, "stdout": "running"})())
    CB.run_backup(str(tmp_path / "x.sql.gz"))
    assert seen["out"].endswith("x.sql.bz2")


def test_backup_exception_leaves_no_file(tmp_path, monkeypatch):
    def boom(output, user, name):
        open(output, "wb").close()
        raise FileNotFoundError("bzip2")

    monkeypatch.setattr(CB, "_dump_to", boom)
    monkeypatch.setattr(CB, "_read_env_value", lambda *a: "syne")
    monkeypatch.setattr(CB, "_get_syne_dir", lambda: str(tmp_path))
    monkeypatch.setattr(CB.subprocess, "run", lambda *a, **k: type(
        "R", (), {"returncode": 0, "stdout": "running"})())
    out = tmp_path / "y.sql.bz2"
    ok, _, _ = CB.run_backup(str(out))
    assert not ok and not out.exists()


# ── session lock ──────────────────────────────────────────────────────────

def test_waiter_on_replaced_lock_queues_on_new_lock(monkeypatch):
    """H idle -> W1 replaces the lock; H releases the old one before W2's
    next poll; W2 must not run beside W1."""
    import syne.conversation as C
    monkeypatch.setattr(C, "_LOCK_POLL_S", 0.01)
    monkeypatch.setattr(C, "_LOCK_IDLE_S", 0.05)

    class Fake:
        _drop_acquire = staticmethod(C.Conversation._drop_acquire)
        _lock_stuck = C.Conversation._lock_stuck
        _acquire_turn_lock = C.Conversation._acquire_turn_lock
        session_id = 1

    conv = Fake()
    running: set = set()
    overlap: list = []

    async def turn(name, hold):
        lock = await conv._acquire_turn_lock()
        running.add(name)
        if len(running) > 1:
            overlap.append(set(running))
        await asyncio.sleep(hold)
        running.discard(name)
        lock.release()

    async def runner():
        conv._lock = asyncio.Lock()
        conv._inflight = 0
        conv._last_activity = C._ts_time.monotonic()
        orig = conv._lock
        await orig.acquire()          # H holds the lock and goes idle
        w1 = asyncio.create_task(turn("W1", 0.03))
        await asyncio.sleep(0.002)
        w2 = asyncio.create_task(turn("W2", 0.01))
        while conv._lock is orig:     # W1 replaces the stuck lock
            await asyncio.sleep(0.001)
        orig.release()                # H finishes right after
        await asyncio.gather(w1, w2)

    asyncio.run(runner())
    assert overlap == []


# ── account links ─────────────────────────────────────────────────────────

class _Key(frozenset):
    pass


def _key(names, accounts):
    k = _Key(names)
    k.accounts = frozenset(accounts)
    k.canon = None
    return k


class _Conn:
    def __init__(self, rows):
        self.rows = rows
        self.deleted = None

    async def fetchval(self, sql, *a):
        return True

    async def fetch(self, sql, *a):
        return [dict(entity_id=e, platform=p, account_id=c) for e, p, c in self.rows]

    async def execute(self, sql, *a):
        self.deleted = list(zip(a[0], a[1]))
        return "DELETE"


def test_links_not_backed_by_directory_are_removed():
    from syne.memory.kg_extract import sync_account_links
    riyo = _key({"riyo"}, {("telegram", "1"), ("whatsapp", "62811")})
    yuli = _key({"yuli"}, {("telegram", "2"), ("whatsapp", "62822")})
    groups = {"riyo": riyo, "yuli": yuli}
    conn = _Conn([
        (10, "telegram", "1"),
        (10, "whatsapp", "62811"),
        (10, "whatsapp", "62822"),   # Yuli's number, once typed into Riyo's entry
        (10, "whatsapp", "62899"),   # a typo nobody has now
        (20, "telegram", "2"),
    ])
    n = asyncio.run(sync_account_links(conn, groups))
    assert n == 2
    assert sorted(conn.deleted) == [("whatsapp", "62822"), ("whatsapp", "62899")]


def test_account_in_two_entries_belongs_to_neither(monkeypatch):
    import json
    from syne.memory import kg_extract as K
    d = [{"names": ["Riyo"], "access": "owner", "platform": "telegram", "chat_id": "1",
          "accounts": [{"platform": "whatsapp", "chat_id": "62811"}]},
         {"names": ["Yuli"], "platform": "telegram", "chat_id": "2",
          "accounts": [{"platform": "whatsapp", "chat_id": "62811"}]}]

    class C:
        async def fetchval(self, sql, *a):
            return json.dumps(d)

        async def fetch(self, sql, *a):
            return []

    people, _ = asyncio.run(K._people(C()))
    for per in people:
        assert ("whatsapp", "62811") not in per["accounts"]


# ── citation pattern and tag ──────────────────────────────────────────────

def _idx():
    import syne.memory.kg_refs as R
    return R.target_index_from(
        {2: "Al-Baqarah", 3: "Ali 'Imran", 112: "Al-Ikhlas", 114: "An-Nas"},
        {2: 286, 3: 200, 112: 4, 114: 6}, R.quran_target())


async def _have(_t, names):
    return set(names)


@pytest.mark.parametrize("text,failed", [
    ("QS 2:255-3:5", []),                       # cross-surah range: start checked only
    ("QS. Al-Ikhlas: 112:1", []),               # name: surah:ayah
    ("QS An-Nas: 114:1", []),
    ("QS al-Baqarah: 2:300", ["ayah_out_of_range"]),
    ("QS. Al-Baqarah: 255", []),
    ("QS 2:286-287", ["bad_range"]),
    ("QS. Al-Ikhlas: 2:1", ["surah_conflict"]),
])
def test_qs_mentions(text, failed):
    from syne import citation_check as CC
    r = asyncio.run(CC.check_citations(text, [_idx()], {"ayah"}, _have, 50))
    assert r.checked == 1
    assert [w for _, w in r.failed] == failed


def test_previous_pattern_is_kept_for_migration_72():
    import syne.memory.kg_refs as R
    assert R.PREVIOUS_QS_PATTERN != R.DEFAULT_QS_PATTERN


def test_migration_72_swaps_only_the_previous_default():
    import json
    import syne.memory.kg_refs as R
    from syne.db.migrations import _m72_qs_mention_pattern
    src = {"alquran": {"target": {"mention": R.PREVIOUS_QS_PATTERN}},
           "mine": {"target": {"mention": "custom"}}}

    class C:
        out = None

        async def fetchval(self, sql, *a):
            return json.dumps(src)

        async def execute(self, sql, *a):
            C.out = json.loads(a[0])

    asyncio.run(_m72_qs_mention_pattern(C()))
    assert C.out["alquran"]["target"]["mention"] == R.DEFAULT_QS_PATTERN
    assert C.out["mine"]["target"]["mention"] == "custom"


def test_unverified_tag_not_in_code_url_or_decimal():
    from syne.citation_check import mark_unverified as M, MARK
    assert M("`QS 2:300` x", ["QS 2:300"]) == "`QS 2:300` x"
    out = M("[QS 2:300](https://q.com/QS 2:300)", ["QS 2:300"])
    assert out == f"[QS 2:300 {MARK}](https://q.com/QS 2:300)"
    assert M("QS 2:30.5", ["QS 2:30"]) == "QS 2:30.5"
    assert M("QS 2:30.", ["QS 2:30"]) == f"QS 2:30 {MARK}."


# ── PDF ───────────────────────────────────────────────────────────────────

def test_pdf_config_rejects_nan_and_bool():
    from syne.abilities.pdf import PdfAbility
    a = PdfAbility()
    a._apply_config({"vision_retry_delay": "nan", "mixed_min_image_cover": float("nan"),
                     "vision_retries": True})
    assert a._VISION_RETRY_DELAY == PdfAbility._VISION_RETRY_DELAY
    assert a._MIXED_MIN_IMAGE_COVER == PdfAbility._MIXED_MIN_IMAGE_COVER
    assert a._VISION_RETRIES == PdfAbility._VISION_RETRIES


def test_page_image_path_only_inside_pdfpages(tmp_path, monkeypatch):
    import syne.abilities.base as B
    from syne.abilities.image_analysis import page_image_b64
    monkeypatch.setattr(B, "_get_workspace_root", lambda: str(tmp_path))
    d = tmp_path / "temp" / "pdfpages_x_1"
    d.mkdir(parents=True)
    (d / "page2.png").write_bytes(b"\x89PNG")
    assert page_image_b64(str(d / "page2.png"))
    (tmp_path / "secret.png").write_bytes(b"x")
    for bad in (str(tmp_path / "secret.png"), str(d / ".." / ".." / "secret.png"),
                "/etc/passwd"):
        with pytest.raises(ValueError):
            page_image_b64(bad)


def test_pdf_vision_total_time_limit_keeps_finished_pages(monkeypatch):
    fitz = pytest.importorskip("fitz")
    from syne.abilities import pdf as P
    import syne.abilities.image_analysis as IA

    async def execute(self, params, context):
        if "SLOW" in params["prompt"]:
            await asyncio.sleep(5)
        return {"success": True, "result": "ok"}

    monkeypatch.setattr(IA.ImageAnalysisAbility, "execute", execute)
    doc = fitz.open()
    for _ in range(2):
        doc.new_page()
    a = P.PdfAbility()
    a._VISION_TOTAL_TIMEOUT = 0.5
    a._PROMPT_DRAWING = "SLOW"
    out = asyncio.run(a._describe_pages_via_vision(doc, [(0, "image"), (1, "drawing")]))
    assert out[0] == "ok"
    assert "time limit" in out[1]


# ── OpenAI: tool calls left without results by a cancelled turn ───────────

def test_unanswered_tool_calls_dropped():
    from syne.llm.openai import _drop_unanswered_tool_calls as D
    msgs = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1"}, {"id": "c2"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "user", "content": "b"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c3"}]},
        {"role": "user", "content": "c"},
    ]
    out = D(msgs)
    assert out[1]["tool_calls"] == [{"id": "c1"}]
    assert [m["role"] for m in out] == ["user", "assistant", "tool", "user", "user"]


# ── web search ────────────────────────────────────────────────────────────

def test_retry_after_bounded():
    from syne.tools import web_search_providers as W

    class R:
        def __init__(self, v):
            self.headers = {"retry-after": v}
    assert W._retry_after_seconds(R("inf")) is None
    assert W._retry_after_seconds(R("1e400")) is None
    assert W._retry_after_seconds(R("1e9")) == W._MAX_COOLDOWN
    assert W._retry_after_seconds(R("Fri, 31 Dec 2099 23:59:59 GMT")) == W._MAX_COOLDOWN
    assert W._retry_after_seconds(R("12")) == 12.0


def test_search_stops_waiting_past_total_limit(monkeypatch):
    from syne.tools import web_search_providers as W
    slept = []

    async def fake_sleep(d):
        slept.append(d)

    class Resp:
        status_code = 429
        text = ""
        headers = {"retry-after": "30"}

    class Client:
        async def request(self, *a, **k):
            return Resp()

    async def no_throttle():
        return None

    monkeypatch.setattr(W.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(W, "_throttle", no_throttle)

    async def go():
        tok = W._deadline.set(W.time.monotonic() + 5)
        try:
            return await W._request(Client(), "GET", "https://x")
        finally:
            W._deadline.reset(tok)
    r = asyncio.run(go())
    assert r.status_code == 429 and slept == []


# ── fetch_url challenge detection ─────────────────────────────────────────

def test_challenge_needs_challenge_markup():
    from syne.tools.fetch_url import _is_challenge_html as C
    contact = "<html><body><form>Name Email Please verify you are human. Submit</form></body></html>"
    assert C(contact) is False
    cf = ("<html><head><title>Just a moment...</title></head><body>Just a moment..."
          "<script src='/cdn-cgi/challenge-platform/h/b/orchestrate/chl_page/v1'></script>"
          "</body></html>")
    assert C(cf) is True
    anubis = ("<html><body><h1>Making sure you're not a bot!</h1>"
              "<script id=\"anubis_challenge\" type=\"application/json\">{}</script></body></html>")
    assert C(anubis) is True


# ── edit before the original turn registered ──────────────────────────────

def test_edit_marks_stop_only_the_original():
    from syne.communication.turns import EditMarks
    m = EditMarks()
    m.mark("c", 5)
    assert m.replaced("c", 5, edited=True) is False   # the edit itself runs
    assert m.replaced("c", 6, edited=False) is False  # other messages untouched
    assert m.replaced("c", 5, edited=False) is True   # the original stops
    assert m.replaced("c", 5, edited=False) is False  # mark used once


def test_telegram_edit_without_turn_leaves_mark():
    from syne.communication.telegram import TelegramChannel
    from syne.communication.turns import EditMarks
    ch = TelegramChannel.__new__(TelegramChannel)
    ch._active_tasks = {}
    ch._edit_marks = EditMarks()
    assert ch._cancel_turn_for_edit(1, 10) is False
    assert ch._edit_marks.replaced(1, 10, edited=False) is True


def test_edit_marks_bounded():
    from syne.communication.turns import EditMarks
    m = EditMarks()
    for i in range(EditMarks._MAX + 50):
        m.mark("c", i)
    assert len(m._marks) == EditMarks._MAX
