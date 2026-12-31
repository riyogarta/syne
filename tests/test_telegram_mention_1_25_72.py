"""v1.25.72: the trigger name is stripped only as a leading address (Riyo, 31 Dec 2026).

"Eh maksudnya ke Molt pull ya" reached the model as "Eh maksudnya ke pull ya":
every occurrence of the name was stripped.
"""
import pytest

tg = pytest.importorskip("syne.communication.telegram")


def _check(text):
    ch = tg.TelegramChannel.__new__(tg.TelegramChannel)
    return ch._check_and_strip_mention(text, "molt_bot", "Molt")


@pytest.mark.parametrize("text,mentioned,expected", [
    ("Eh maksudnya ke Molt pull ya", True, "Eh maksudnya ke Molt pull ya"),
    ("Coba tanya Molt", True, "Coba tanya Molt"),
    ("Molt, pull ya", True, "pull ya"),
    ("molt: cek log", True, "cek log"),
    ("Molt ya", True, "ya"),
    ("ya Molt", True, "ya Molt"),
    ("Molt", True, "Molt"),
    ("logam molten panas", False, "logam molten panas"),
    ("@molt_bot pull ya", True, "pull ya"),
    ("@molt_bot Molt, pull ya", True, "pull ya"),
    ("pesan biasa", False, "pesan biasa"),
])
def test_check_and_strip_mention(text, mentioned, expected):
    assert _check(text) == (mentioned, expected)
