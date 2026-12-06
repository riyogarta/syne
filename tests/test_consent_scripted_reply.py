from syne.conversation import scripted_consent_reply


def test_memory_update_success_names_content_not_id():
    out = scripted_consent_reply(
        "memory_update", "Memory id 63291 updated.",
        {"memory_id": 63291, "content": "[LISTRIK CH6] Token Rp1 juta, 502,98 kWh"},
    )
    assert out == "✅ Memori sudah diperbarui: [LISTRIK CH6] Token Rp1 juta, 502,98 kWh"
    assert "63291" not in out


def test_memory_update_long_content_truncated():
    out = scripted_consent_reply("memory_update", "Memory id 1 updated.", {"content": "x" * 300})
    assert out.endswith(" …") and len(out) < 160


def test_memory_update_error():
    out = scripted_consent_reply("memory_update", "Error: memory 5 not found")
    assert out.startswith("❌ Memori gagal diperbarui")


def test_other_tools_keep_llm_continuation():
    assert scripted_consent_reply("shell", "ok") is None
    assert scripted_consent_reply("file_write", "written") is None
