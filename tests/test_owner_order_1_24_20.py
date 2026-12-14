"""v1.24.20: a lookup of one owner always picks the first owner.

With more than one owner on Telegram, "WHERE access_level = 'owner' LIMIT 1"
without ORDER BY lets PostgreSQL return any of them, so notifications and
approvals could land at a different owner from one call to the next.
"""
import re
from pathlib import Path

SYNE = Path(__file__).resolve().parents[1] / "syne"


def test_owner_limit_one_is_ordered():
    bad = []
    for path in SYNE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"LIMIT 1\b", text):
            window = text[max(0, m.start() - 250):m.start()]
            i = window.rfind("access_level = 'owner'")
            if i == -1:
                continue
            if "ORDER BY" not in window[i:]:
                line = text.count("\n", 0, m.start()) + 1
                bad.append(f"{path.relative_to(SYNE.parent)}:{line}")
    assert not bad, bad
