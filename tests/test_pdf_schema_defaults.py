import json
import pathlib
import re

from syne.abilities.pdf import PdfAbility

SCHEMA = pathlib.Path(__file__).resolve().parents[1] / "syne" / "db" / "schema.sql"


def _seeded() -> dict:
    s = SCHEMA.read_text()
    m = re.search(r"SET config = '(\{.*?\})'::jsonb \|\| COALESCE\(config, '\{\}'::jsonb\)\s*WHERE name = 'pdf'", s)
    assert m, "pdf defaults UPDATE missing from schema.sql"
    return json.loads(m.group(1))


def test_schema_seeds_every_pdf_key():
    assert set(_seeded()) == set(PdfAbility._CONFIG_KEYS)


def test_schema_defaults_match_code():
    seeded = _seeded()
    for key, (attr, typ, lo, hi, scale) in PdfAbility._CONFIG_KEYS.items():
        code = getattr(PdfAbility, attr)
        assert seeded[key] * scale == code, key
        assert lo <= seeded[key] <= hi, key


def test_seeded_defaults_apply_unchanged():
    ab = PdfAbility()
    ab._apply_config(_seeded())
    for key, (attr, *_rest) in PdfAbility._CONFIG_KEYS.items():
        assert getattr(ab, attr) == getattr(PdfAbility, attr), key
