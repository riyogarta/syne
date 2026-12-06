from syne.conversation import scripted_consent_reply


def test_memory_update_success_names_content_not_id():
    out = scripted_consent_reply(
        "memory_update", "Memory id 63291 updated.",
        {"memory_id": 63291, "content": "[LISTRIK CH6] Token Rp1 juta, 502,98 kWh"},
    )
    assert out == "✅ Memory updated: [LISTRIK CH6] Token Rp1 juta, 502,98 kWh"
    assert "63291" not in out


def test_memory_update_long_content_truncated():
    out = scripted_consent_reply("memory_update", "Memory id 1 updated.", {"content": "x" * 300})
    assert out.endswith(" …") and len(out) < 160


def test_memory_update_error():
    out = scripted_consent_reply("memory_update", "Error: memory 5 not found")
    assert out.startswith("❌ Memory update failed")


def test_other_tools_keep_llm_continuation():
    assert scripted_consent_reply("shell", "ok") is None
    assert scripted_consent_reply("file_write", "written") is None


def test_memory_update_refused_is_failure():
    out = scripted_consent_reply(
        "memory_update",
        "Refused: memory id 7 is category 'rules', which is protected and cannot be overwritten via memory_update.",
    )
    assert out.startswith("❌ Memory update failed")


def test_memory_update_empty_or_unexpected_is_failure():
    assert scripted_consent_reply("memory_update", "").startswith("❌")
    assert scripted_consent_reply("memory_update", "something odd").startswith("❌")
