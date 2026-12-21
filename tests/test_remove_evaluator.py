"""Evaluator removal (1.24.93) and the agent name taken from identity."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from syne.db import migrations as M

ROOT = Path(__file__).resolve().parent.parent


def test_migration_81_registered():
    assert (81, M._m81_remove_evaluator, "transactional") in M.MIGRATIONS
    assert M.CURRENT_SCHEMA_VERSION >= 81


async def test_migration_81_sql():
    conn = MagicMock()
    conn.execute = AsyncMock()
    await M._m81_remove_evaluator(conn)
    sqls = [c.args[0] for c in conn.execute.call_args_list]
    assert "security.rule_checker_driver" in sqls[0] and '"provider"' in sqls[0]
    for key in ("memory.evaluator_driver", "memory.evaluator_model",
                "memory.evaluator_models", "memory.active_evaluator"):
        assert key in sqls[1]
    assert "evaluator" not in conn.execute.call_args_list[2].args[1].replace(
        "The Ollama evaluator option was removed", "")


def test_no_evaluator_wiring_left():
    tg = (ROOT / "syne/communication/telegram.py").read_text()
    for needle in ("_cmd_evaluator", "_handle_eval_callback", "eval_add",
                   "memory.evaluator", '"evaluator"'):
        assert needle not in tg, needle
    for path in ("syne/cli/helpers.py", "syne/cli/cmd_init.py"):
        src = (ROOT / path).read_text()
        assert "_ensure_evaluator_model" not in src, path
        assert "memory.evaluator" not in src, path
    schema = (ROOT / "syne/db/schema.sql").read_text()
    assert "memory.evaluator" not in schema and "memory.active_evaluator" not in schema
    assert not (ROOT / "syne/memory/evaluator.py").exists()


def test_update_keeps_old_entry_point():
    from syne.cli import helpers as H
    assert H._ensure_evaluator_if_enabled is H._ensure_ollama_models


def test_wa_proxy_uses_agent_name():
    from syne.tools.wa_proxy import WA_PROXY_TOOL, wa_proxy_tool
    t = wa_proxy_tool("Nova")
    assert "Nova chats from" in t["description"]
    assert "Nova may share" in t["parameters"]["properties"]["goal"]["description"]
    assert "{agent}" in WA_PROXY_TOOL["description"]
    assert "the assistant chats from" in wa_proxy_tool("")["description"]
    assert "Molt" not in (ROOT / "syne/tools/wa_proxy.py").read_text()
