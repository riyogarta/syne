"""WhatsApp numbers per user (v1.24.78, Riyo 17 Dec 2026)."""

from pathlib import Path

from syne.communication import wa_numbers as wn


def test_normalize():
    assert wn.normalize_phone("0811-1681-624") == "628111681624"
    assert wn.normalize_phone("+62 811 1681 624") == "628111681624"


def test_device_parts():
    assert wn.device_parts("628111681624:54@s.whatsapp.net") == ("628111681624", 54, "s.whatsapp.net")
    assert wn.device_parts("628111681624@s.whatsapp.net") == ("628111681624", 0, "s.whatsapp.net")
    assert wn.device_parts("") == ("", 0, "")
    assert wn.device_parts("abc:1@x") == ("", 0, "")


NUMS = [
    {"id": 3, "phone": "62811", "label": "kantor", "is_primary": False},
    {"id": 7, "phone": "62822", "label": None, "is_primary": True},
]


def test_choose_primary_by_default():
    assert wn.choose_number(NUMS)["id"] == 7


def test_choose_by_hint():
    assert wn.choose_number(NUMS, "0811")["id"] == 3
    assert wn.choose_number(NUMS, "3")["id"] == 3
    assert wn.choose_number(NUMS, "Kantor")["id"] == 3


def test_unknown_hint_never_falls_back():
    assert wn.choose_number(NUMS, "0899") is None


def test_no_numbers():
    assert wn.choose_number([]) is None


def test_oldest_when_no_primary():
    assert wn.choose_number([{"id": 1, "phone": "1", "is_primary": False}])["id"] == 1


def test_schema_and_migration():
    from syne.db.migrations import CURRENT_SCHEMA_VERSION, MIGRATIONS
    assert CURRENT_SCHEMA_VERSION >= 79
    assert any(v == 79 for v, _, _ in MIGRATIONS)
    sql = Path(__file__).resolve().parents[1].joinpath("syne/db/schema.sql").read_text()
    assert "CREATE TABLE IF NOT EXISTS wa_numbers" in sql
    assert "idx_wa_numbers_one_primary" in sql
