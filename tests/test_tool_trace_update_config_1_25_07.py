"""v1.25.07: update_config calls show action and key, never the value
(Riyo 22 Dec 2026)."""

from syne import tool_trace as TT


def test_get_shows_action_and_key():
    e = TT.entry("update_config",
                 {"action": "get", "key": "security.keep_rejected_drafts"},
                 "`security.keep_rejected_drafts` = True")
    text, _ = TT.render([e])
    assert "update_config [ok] action=get key=security.keep_rejected_drafts" in text


def test_set_never_shows_value():
    e = TT.entry("update_config",
                 {"action": "set", "key": "x.secret", "value": "SUPERSECRET"},
                 "ok")
    text, _ = TT.render([e])
    assert "action=set key=x.secret" in text
    assert "SUPERSECRET" not in text


def test_list_without_key():
    e = TT.entry("update_config", {"action": "list"}, "a = 1")
    assert e["args"] == "action=list"
