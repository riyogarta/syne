"""v1.24.09: octal permissions read like Linux (Riyo, 11 Dec 2026)."""
import pytest

from syne.consent import is_always_gate, is_taint_gate
from syne.security import (
    TOOL_PERMISSIONS, check_tool_access, has_permission, needs_consent,
    register_action_bits, required_flag,
)

PLANNED = {
    "web_search": 0o444, "fetch_url": 0o444, "read_source": 0o400,
    "file_read": 0o400, "file_write": 0o400, "send_message": 0o440,
    "send_file": 0o440, "send_voice": 0o440, "send_reaction": 0o444,
    "check_auth": 0o400, "node_status": 0o400, "db_query": 0o400,
    "memory_search": 0o444, "memory_get_file": 0o444,
    "memory_analyze_file": 0o444, "history_search": 0o444,
    "history_expand": 0o444, "subagent_status": 0o440,
    "memory_store": 0o660, "memory_store_file": 0o660, "memory_update": 0o660,
    "memory_delete": 0o600, "history_judge": 0o666, "manage_schedule": 0o660,
    "update_config": 0o600, "update_soul": 0o600, "update_ability": 0o600,
    "manage_group": 0o600, "manage_user": 0o600, "wa_proxy": 0o660,
    "shell": 0o700, "exec": 0o700, "spawn_subagent": 0o700,
}


def test_planned_values():
    assert TOOL_PERMISSIONS == PLANNED


def test_digit_reads_like_linux():
    assert has_permission(5, "r") and has_permission(5, "x") and not has_permission(5, "w")
    assert has_permission(6, "r") and has_permission(6, "w") and not has_permission(6, "x")
    assert not any(has_permission(0, f) for f in "rwx")


def test_writing_640_family_reads_owner_writes():
    register_action_bits("t_writing", {"guide_save": "w", "guide_delete": "w"})
    try:
        perm = 0o640
        assert check_tool_access("t_writing", "family", perm, args={"action": "write"})[0]
        assert check_tool_access("t_writing", "family", perm, args={"action": "guide_list"})[0]
        ok, reason = check_tool_access("t_writing", "family", perm, args={"action": "guide_save"})
        assert not ok and "'w'" in reason
        assert check_tool_access("t_writing", "owner", perm, args={"action": "guide_save"})[0]
        assert not check_tool_access("t_writing", "public", perm, args={})[0]
        assert not needs_consent("owner", perm, "t_writing", {"action": "guide_save"})
    finally:
        register_action_bits("t_writing", None)


def test_invalid_action_bits_rejected():
    with pytest.raises(ValueError):
        register_action_bits("t_bad", {"a": "q"})


def test_action_bits_of_core_tools():
    assert required_flag("update_config", {"action": "get"}) == "r"
    assert required_flag("update_config", {"action": "set"}) == "w"
    assert required_flag("manage_schedule", {"action": "list"}) == "r"
    assert required_flag("manage_schedule", {"action": "create"}) == "w"
    assert required_flag("memory_store", {}) == "w"
    assert required_flag("shell", {"command": "ls"}) == "x"
    assert required_flag("web_search", {"query": "a"}) == "r"


def test_family_cannot_write_without_w():
    # subagent_status 440: family may read; a w action would be refused
    register_action_bits("t_ro", {"*": "w"})
    try:
        assert not check_tool_access("t_ro", "family", 0o440, args={})[0]
    finally:
        register_action_bits("t_ro", None)


def test_listing_checks_digit_only():
    assert check_tool_access("update_config", "owner")[0]
    assert not check_tool_access("update_config", "family")[0]


def test_consent_only_for_x_actions():
    assert needs_consent("owner", TOOL_PERMISSIONS["shell"], "shell", {"command": "ls"})
    for name in ("file_write", "update_config", "send_message", "memory_delete"):
        assert not needs_consent("owner", TOOL_PERMISSIONS[name], name, {"action": "set"})


def test_gate_lists():
    assert is_always_gate("memory_delete", {"memory_ids": "1"})
    assert is_always_gate("memory_update", {})
    for name in ("file_write", "send_message", "update_config", "update_soul", "manage_group"):
        assert is_taint_gate(name, {})
    assert not is_taint_gate("web_search", {})


def test_registry_uses_single_source():
    from syne.tools.registry import ToolRegistry
    r = ToolRegistry()
    r.register(name="file_write", description="", parameters={}, handler=lambda: None,
               permission=0o777)
    assert r.get("file_write").permission == 0o400
    r.register(name="t_other", description="", parameters={}, handler=lambda: None,
               permission=0o444)
    assert r.get("t_other").permission == 0o444


def test_tool_dicts_read_the_table():
    from syne.tools import history as H
    from syne.tools.file_ops import FILE_WRITE_TOOL
    assert FILE_WRITE_TOOL["permission"] == 0o400
    assert H.HISTORY_JUDGE_TOOL["permission"] == 0o666
