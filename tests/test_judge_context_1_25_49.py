"""v1.25.49 (Riyo, 29 Dec 2026): the rule checker and the memory guard get
the earlier conversation of the chat within one character budget; the draft
and the last user message are no longer cut at 4000 / 1500."""

from pathlib import Path
from types import SimpleNamespace as M

import syne.memory_guard as mg
import syne.rule_checker as rc


def msgs(*pairs):
    return [M(role=r, content=c, metadata=None) for r, c in pairs]


def test_current_turn_left_out_and_order_kept():
    conv = msgs(("user", "harga emas?"), ("assistant", "Rp 1,2 juta per gram."),
                ("user", "yang kedua"), ("assistant", "draft in progress"))
    out = rc.render_conversation(conv, 20000)
    assert out == "[USER] harga emas?\n[ASSISTANT] Rp 1,2 juta per gram."


def test_tool_messages_and_empty_skipped():
    conv = [M(role="user", content="a", metadata=None),
            M(role="assistant", content="calling", metadata={"tool_calls": [{"id": "1"}]}),
            M(role="tool", content="result", metadata=None),
            M(role="assistant", content="", metadata=None),
            M(role="assistant", content="done", metadata=None),
            M(role="user", content="now", metadata=None)]
    assert rc.render_conversation(conv, 20000) == "[USER] a\n[ASSISTANT] done"


def test_budget_keeps_newest_and_cuts_head_tail():
    old = "x" * 5000
    new = "A" * 3000 + "MIDDLE" + "Z" * 3000
    conv = msgs(("user", old), ("assistant", new), ("user", "current"))
    out = rc.render_conversation(conv, 4000)
    assert out.startswith("[ASSISTANT] AAA") and out.endswith("ZZZ")
    assert "characters cut" in out and "x" not in out          # the older one did not fit
    assert len(out) <= 4000 + 60
    assert rc.render_conversation(conv, 0) == ""


def test_checker_prompt_has_conversation_and_long_draft():
    system, user = rc._build_prompt_parts(
        "D" * 20000, "U" * 9000, [{"code": "X", "name": "x", "description": "d"}],
        conversation="[USER] earlier")
    assert "EARLIER CONVERSATION OF THIS CHAT" in user and "[USER] earlier" in user
    assert "not evidence for the draft" in user
    assert "D" * 20000 in user and "U" * 9000 in user
    _, user2 = rc._build_prompt_parts("d", "u", [{"code": "X", "name": "x", "description": "d"}])
    assert "EARLIER CONVERSATION" not in user2


def test_guard_prompt_has_conversation():
    p = mg.build_prompt("draft text", "msg", [{"id": 1, "category": "fact", "content": "c"}],
                        conversation="[USER] bukan Selasa, Rabu")
    assert "bukan Selasa, Rabu" in p and "newer than the stored memories" in p
    assert mg._USER_CHARS == 30000 and mg._DRAFT_CHARS == 30000 and mg._EMBED_CHARS == 4000


def test_clamp_and_wiring():
    assert rc.clamp_context_chars("abc") == 20000 and rc.clamp_context_chars(-5) == 0
    assert rc.clamp_context_chars(10 ** 9) == rc.JUDGE_CONTEXT_MAX
    root = Path(rc.__file__).resolve().parent
    conv = (root / "conversation.py").read_text()
    assert conv.count("conversation=await _judge_conversation(self)") == 2
    assert "_m90_judge_context" in (root / "db/migrations.py").read_text()
    assert "security.judge_context_chars" in (root / "db/schema.sql").read_text()



def test_judge_conversation_reads_the_cache(monkeypatch):
    import asyncio
    import syne.conversation as C
    import syne.db.models as models

    async def get_config(key, default=None):
        return 50 if key == rc.JUDGE_CONTEXT_KEY else default

    monkeypatch.setattr(models, "get_config", get_config)
    fake = M(_message_cache=msgs(("user", "first question"), ("assistant", "an answer"),
                                 ("user", "current")))
    assert asyncio.run(C._judge_conversation(fake)) == ""            # 50 chars: nothing fits whole enough
    monkeypatch.setattr(models, "get_config", lambda k, d=None: asyncio.sleep(0, 20000))
    assert asyncio.run(C._judge_conversation(fake)) == "[USER] first question\n[ASSISTANT] an answer"
    assert asyncio.run(C._judge_conversation(M())) == ""
