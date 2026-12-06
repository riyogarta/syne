from syne.conversation import scripted_consent_reply


def test_memory_update_success():
    assert scripted_consent_reply("memory_update", "Memory id 63291 updated.") == \
        "✅ Memori #63291 sudah diperbarui."


def test_memory_update_error():
    out = scripted_consent_reply("memory_update", "Error: memory 5 not found")
    assert out.startswith("❌ Memori gagal diperbarui")


def test_other_tools_keep_llm_continuation():
    assert scripted_consent_reply("shell", "ok") is None
    assert scripted_consent_reply("file_write", "written") is None
