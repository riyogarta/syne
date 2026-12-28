"""v1.25.26 (Riyo, 28 Dec 2026): review fixes of v1.25.09-25.

1. reply pause keyed per chat and sender
2. /cancel forgets held messages
3. a draft running tools or sending is not cancelled by a newer message
4. media of every held message is kept
5. node gateway: mode and machine in the key, a failed turn is not replayed
6. consent follow-up: work done in the forced round is reported
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from syne.communication import reply_wait as rw
from syne.conversation import Conversation, is_all_done, CONSENT_OUTCOME_NOTE
from syne.llm.provider import ChatResponse

ROOT = Path(__file__).resolve().parent.parent


def _src(rel):
    return (ROOT / rel).read_text()


# ── 1. per sender ───────────────────────────────────────────────────────

def test_channels_key_the_pause_per_sender():
    assert "_wait_key = (chat.id, user.id)" in _src("syne/communication/telegram.py")
    assert "_wait_key = (chat_jid, inbound.sender_id or sender_pn)" in _src("syne/communication/whatsapp.py")
    assert "_wait_key = (message.channel.id, message.author.id)" in _src("syne/communication/discord.py")


def test_two_senders_are_not_joined():
    async def run():
        w = rw.ReplyWait(pause_s=0.03)
        a = asyncio.create_task(w.collect(("g", "public"), 1, "ingat: X adalah Y"))
        await asyncio.sleep(0.01)
        b = asyncio.create_task(w.collect(("g", "owner"), 2, "Molt cek"))
        return await a, await b
    a, b = asyncio.run(run())
    assert a == [(1, "ingat: X adalah Y")] and b == [(2, "Molt cek")]


# ── 2. /cancel ──────────────────────────────────────────────────────────

def test_drop_forgets_held_and_ends_the_waiting_turn():
    async def run():
        w = rw.ReplyWait(pause_s=0.05)
        t = asyncio.create_task(w.collect(("c", 1), 1, "hapus file X"))
        await asyncio.sleep(0.01)
        n = w.drop(lambda k: k[0] == "c")
        r = await t
        nxt = await w.collect(("c", 1), 2, "halo")
        return n, r, nxt
    n, r, nxt = asyncio.run(run())
    assert n == 1 and r is None
    assert nxt == [(2, "halo")]  # the cancelled request does not come back


def test_cancel_command_drops_the_senders_held_messages():
    src = _src("syne/communication/telegram.py")
    i = src.index("async def _cmd_cancel")
    assert "_rw.drop(" in src[i:i + 2500]


def test_cancelled_by_takeover_keeps_messages_for_the_next_turn():
    async def run():
        w = rw.ReplyWait(pause_s=0.02)

        async def turn(mid, text):
            held = await w.collect("c", mid, text)
            if held is None:
                return None
            me = asyncio.current_task()
            try:
                await asyncio.sleep(0.2)
                return held
            finally:
                w.finish("c", held, me)

        t1 = asyncio.create_task(turn(1, "satu"))
        await asyncio.sleep(0.05)
        t2 = asyncio.create_task(turn(2, "dua"))
        r2 = await t2
        with pytest.raises(asyncio.CancelledError):
            await t1
        return r2, w._held
    r2, held = asyncio.run(run())
    assert r2 == [(1, "satu"), (2, "dua")] and held == {}


# ── 3. committed drafts ─────────────────────────────────────────────────

def test_committed_draft_is_not_cancelled_and_not_answered_twice():
    async def run():
        w = rw.ReplyWait(pause_s=0.02)
        out = {}

        async def turn(mid, text, commit_after):
            held = await w.collect("c", mid, text)
            if held is None:
                return None
            me = asyncio.current_task()
            try:
                await asyncio.sleep(commit_after)
                rw.commit_current()  # tools start / sending
                await asyncio.sleep(0.1)
                out[mid] = held
                return held
            finally:
                w.finish("c", held, me)

        t1 = asyncio.create_task(turn(1, "kirim email", 0.0))
        await asyncio.sleep(0.05)   # t1 committed and running
        t2 = asyncio.create_task(turn(2, "dan satu lagi", 0.0))
        r1, r2 = await t1, await t2
        return r1, r2, w._held, w._owned, w._committed
    r1, r2, held, owned, committed = asyncio.run(run())
    assert r1 == [(1, "kirim email")]          # not cut off
    assert r2 == [(2, "dan satu lagi")]        # without message 1
    assert held == {} and owned == {} and committed == {}


def test_commit_outside_a_held_turn_is_a_noop():
    rw.commit_current()


def test_tool_loop_and_channels_commit_before_acting():
    conv = _src("syne/conversation.py")
    i = conv.index("tool_calls_list = current.tool_calls")
    assert "commit_current()" in conv[i:i + 500]
    for rel in ("syne/communication/telegram.py", "syne/communication/whatsapp.py",
                "syne/communication/discord.py"):
        assert "commit_current()" in _src(rel), rel


# ── 4. media ────────────────────────────────────────────────────────────

def test_media_of_every_held_message_is_merged():
    async def run():
        w = rw.ReplyWait(pause_s=0.03)
        img1 = {"mime_type": "image/jpeg", "base64": "A"}
        img2 = {"mime_type": "image/jpeg", "base64": "B"}
        doc = {"path": "/w/u/a.pdf", "mime_type": "application/pdf"}
        a = asyncio.create_task(w.collect("c", 1, "ini apa", extra={"image": img1}))
        await asyncio.sleep(0.01)
        b = asyncio.create_task(w.collect("c", 2, "sama ini", extra={
            "image": img2, "document": doc, "_temp_upload_paths": ["/w/u/a.pdf"]}))
        await a
        held = await b
        return w.media("c", held), img1, img2, doc
    m, img1, img2, doc = asyncio.run(run())
    assert m["images"] == [img1, img2] and "image" not in m
    assert m["document"] == doc and m["_temp_upload_paths"] == ["/w/u/a.pdf"]


def test_single_image_stays_image():
    w = rw.ReplyWait()
    w._extra["c"] = {1: {"image": {"x": 1}}}
    assert w.media("c", [(1, "t")]) == {"image": {"x": 1}}


# ── 5. node gateway ─────────────────────────────────────────────────────

def test_gateway_key_has_mode_and_machine_and_always_finishes():
    src = _src("syne/gateway/server.py")
    assert "_wait_key = (node.node_id, node.host or \"\", cwd, server_mode)" in src
    assert "self._reply_wait.finish(_wait_key, _held, _me)" in src
    assert "extra_meta = self._reply_wait.media(_wait_key, _held)" in src


def test_failed_turn_is_not_replayed():
    async def run():
        w = rw.ReplyWait(pause_s=0.01)
        held = await w.collect("n", 1, "gagal")
        w.finish("n", held, asyncio.current_task())  # error path, not cancelled
        return await w.collect("n", 2, "berikutnya")
    assert asyncio.run(run()) == [(2, "berikutnya")]


# ── 6. consent follow-up ────────────────────────────────────────────────

def test_all_done_variants():
    for t in ("ALL_DONE", "ALL_DONE.", "**ALL_DONE**", "`ALL_DONE`", " all_done "):
        assert is_all_done(t), t
    for t in ("Semua sudah selesai. ALL_DONE", "Sudah diperbarui.", ""):
        assert not is_all_done(t), t


def _followup_fake(first_tool_calls, after_tools, outcome):
    calls = [ChatResponse(content="" if first_tool_calls else after_tools, model="m",
                          tool_calls=first_tool_calls)]
    if outcome is not None:
        calls.append(ChatResponse(content=outcome, model="m"))
    fake = SimpleNamespace(
        _llm_call=AsyncMock(side_effect=calls),
        _handle_tool_calls=AsyncMock(return_value=ChatResponse(content=after_tools, model="m")),
        _pending_consent_hash="",
    )
    return fake


async def _followup(fake):
    first = ChatResponse(content="Sudah diperbarui.", model="m")
    return await Conversation._consent_followup(
        fake, first, [], None, "owner", {})


async def test_tools_then_all_done_reports_what_was_done():
    tc = [{"id": "1", "function": {"name": "file_write", "arguments": "{}"}}]
    fake = _followup_fake(tc, "**ALL_DONE**", "Dua file lain juga sudah diperbarui.")
    out = await _followup(fake)
    assert out.content == "Dua file lain juga sudah diperbarui."
    note = fake._llm_call.call_args_list[1].kwargs["messages"][-1].content
    assert note.startswith(CONSENT_OUTCOME_NOTE)
    assert fake._llm_call.call_args_list[1].kwargs["tools"] is None


async def test_no_tools_and_all_done_keeps_first_reply():
    fake = _followup_fake(None, "ALL_DONE.", None)
    out = await _followup(fake)
    assert out.content == "Sudah diperbarui."
    assert fake._llm_call.await_count == 1


# ── minor review findings ───────────────────────────────────────────────

def test_failed_approved_action_reads_as_error_in_earlier_trace():
    from datetime import datetime, timezone
    from syne import tool_trace as tt
    from syne.conversation import consent_approved_result
    row = {"name": "update_config", "call_id": "a",
           "created_at": datetime(2026, 12, 28, 3, 0, tzinfo=timezone.utc),
           "content": consent_approved_result("abc", "Error: key is protected")}
    assert tt.earlier_entries([row], {"a": {"action": "set", "key": "x"}}) == []
    row["content"] = consent_approved_result("abc", "Config updated: `x` = 1")
    assert tt.earlier_entries([row], {"a": {"action": "set", "key": "x"}})[0]["status"] == "ok"


def test_duplicate_call_ids_get_no_args():
    from syne import tool_trace as tt
    out = tt.unique_call_args([("call_fetch_url", {"url": "https://a.com"}),
                               ("call_fetch_url", {"url": "https://b.com"}),
                               ("x", '{"url": "https://c.com"}'), (None, {})])
    assert out == {"x": {"url": "https://c.com"}}


def test_earlier_query_reads_heads_and_only_needed_calls():
    src = _src("syne/conversation.py")
    i = src.index("async def _earlier_trace_text")
    body = src[i:i + 4000]
    assert "left(content, $5)" in body and "c->>'id' = ANY($4::text[])" in body


def test_earlier_calls_alone_carry_status_definitions():
    from syne.rule_checker import _build_prompt_parts, EARLIER_STATUS_NOTE
    _, user = _build_prompt_parts("x", "y", [], earlier_trace="1. web_search [ok] at: 10:00 WIB")
    assert EARLIER_STATUS_NOTE in user
    _, user2 = _build_prompt_parts("x", "y", [], tool_trace="1. a [ok]",
                                   earlier_trace="1. web_search [ok] at: 10:00 WIB")
    assert EARLIER_STATUS_NOTE not in user2


def test_bare_yes_skips_the_pause():
    for t in ("ya", "Ya", " yes ", "ya.", "/status"):
        assert rw.is_command(t), t
    for t in ("ya tolong", "iya dong", "halo"):
        assert not rw.is_command(t), t


def test_wa_proxy_sending_mark_belongs_to_its_turn():
    from syne.communication import wa_proxy as wp

    async def run():
        async def draft():
            await asyncio.sleep(1)
        old = asyncio.create_task(asyncio.sleep(0))
        await old
        new = asyncio.create_task(draft())
        wp._sending[77] = old          # left by a finished sending turn
        wp._drafts[77] = new
        try:
            assert wp.cancel_draft(77) is True   # the stale mark does not block
        finally:
            wp._sending.pop(77, None)
            wp._drafts.pop(77, None)
    asyncio.run(run())


def test_missed_answer_never_shows_the_next_turns_answer():
    from syne.channels import cli_channel as cli
    rows = [{"role": "user", "content": "halo"}, {"role": "user", "content": "lain"},
            {"role": "assistant", "content": "jawaban untuk lain"}]
    assert cli._missed_answer(rows, "halo") == (True, None)


def test_cli_send_clears_attachments_only_after_sending():
    src = _src("syne/channels/cli_channel.py")
    i = src.index("outgoing = \"\".join(_pending_terminal) + user_input + attached")
    block = src[i:i + 900]
    assert block.index("await node_client.send_message(") < block.index("_pending_terminal.clear()")
    assert "remove_signal_handler(signal.SIGWINCH)" in src


def test_cli_leaves_server_mode_when_refused():
    from syne.node.client import NodeClient
    c = NodeClient.__new__(NodeClient)
    c.server_meta = {"server_mode": True}
    c._last_response = ""
    c._on_response = None
    c._response_done = asyncio.Event()
    import inspect
    src = inspect.getsource(NodeClient)
    assert 'self.server_mode_refused = msg.get("code") == "forbidden"' in src


def test_node_mode_recorded_before_the_turn():
    src = _src("syne/gateway/conversation_remote.py")
    assert src.index("_conv0._node_server_mode = server_mode") < src.index(
        "response = await agent.conversations.handle_message(")
    assert "do not cd into it" in _src("syne/gateway/server.py")
