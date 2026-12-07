"""Sample corpus for the KG tests: the Qur'an rules Syne shipped as code
defaults until v1.23.80. Since then corpus config lives in the database only
(kg.ref_sources); core code knows no corpus. The tests keep this one as a
realistic fixture, built only through the generic target API of kg_refs."""

import re

from syne.memory import kg_refs as R
from syne.memory.kg_refs import Normalizer

# Arabic article as a separate first word ("Al-Baqarah", "Asy Syams").
_ARTICLES = frozenset({
    "al", "an", "ar", "as", "ash", "asy", "at", "ath", "ats",
    "ad", "adh", "adz", "az", "el",
})

# Transliteration variants folded to one form, applied in this order
# (digraphs before y->i so "sy"/"sh" are seen first).
_FOLDS = (
    ("sy", "s"), ("sh", "s"), ("ts", "s"), ("th", "s"),
    ("dz", "z"), ("dh", "z"), ("gh", "g"), ("w", "u"), ("y", "i"), ("o", "a"),
)

# Names that folding cannot join (a different name, or a vowel change).
# Code fallback: used only when the Qur'an entry in config kg.ref_sources
# has no aliases (the config list, when present, replaces this one).
DEFAULT_SURAH_ALIASES: dict[str, int] = {
    "Al-Kahfi": 18,
    "Thaha": 20,
    "Al-Mujadalah": 58,
    "Al-Insyirah": 94,
    "Alam Nasyrah": 94,
    "Bani Israil": 17,
    "Ad-Dahr": 76,
    "Al-Lahab": 111,
    "Ath-Thur": 52,
    "Adhdhuha": 93,
    "Adh-Dhuha": 93,
    "Al-Mu'min": 40,
    "Alu 'Imran": 3,
    "Qn-Nisa": 4,
    "Lukman": 31,
    "As Sajadah": 32,
    "Al Hujarat": 49,
    "At Taqwir": 81,
    "At Thaghobun": 64,
}

_L = r"A-Za-z\u00C0-\u024F\u1E00-\u1EFF"

# "QS. Al-Baqarah: 190-193", "QS Al Lail; 5", "QS. Ibrahim (14): 48",
# "QS al-Kahfi ayat 71 - 73", "QS. An-Nisa' 4:43", "QS. 2:255",
# "QS surat an-Naml ayat 39", "QS an-Nisaa' ayat; 6", "QS Al Ma'idah ayat: 3",
# "QS. As-Saff, 61:4" / "QS. Al-Ikhlas: 112:1" (name, surah:ayah).
# A range into another surah ("QS 2:255-3:5") is not read as 2:255-3: only
# its start is matched (review v1.23.38-77).
DEFAULT_QS_PATTERN = (
    r"\bQ\.?\s?S\.?\s*"
    r"(?:(?i:surat|surah)\s+)?"
    rf"(?P<name>[{_L}][{_L}'\u2019\u2018\u02bf\u02be`\- ]{{0,38}}?)?"
    r"\s*(?:[(\[]\s*(?P<snum>\d{1,3})\s*[)\]])?"
    r"\s*(?:[,:]?\s*(?P<snum2>\d{1,3})\s*:\s*)?"
    r"\s*(?:(?i:ayat|ayah)\s*[:;,.]?|[:;,.]\s*(?i:ayat|ayah)?)?"
    r"\s*(?P<a1>\d{1,3})(?:\s*[-\u2013\u2014]\s*(?P<a2>\d{1,3})(?!\s*:\s*\d))?(?!\d)"
)

# The default before review v1.23.38-77 ("QS. Al-Ikhlas: 112:1" read as
# ayah 112, "QS 2:255-3:5" as 2:255-3). Migration 72 swaps a stored mention
# still equal to it for DEFAULT_QS_PATTERN; an owner's own pattern is kept.
PREVIOUS_QS_PATTERN = (
    r"\bQ\.?\s?S\.?\s*"
    r"(?:(?i:surat|surah)\s+)?"
    rf"(?P<name>[{_L}][{_L}'\u2019\u2018\u02bf\u02be`\- ]{{0,38}}?)?"
    r"\s*(?:[(\[]\s*(?P<snum>\d{1,3})\s*[)\]])?"
    r"\s*(?:,?\s*(?P<snum2>\d{1,3})\s*:\s*)?"
    r"\s*(?:(?i:ayat|ayah)\s*[:;,.]?|[:;,.]\s*(?i:ayat|ayah)?)?"
    r"\s*(?P<a1>\d{1,3})(?:\s*[-\u2013\u2014]\s*(?P<a2>\d{1,3}))?(?!\d)"
)

# "Al-Quran - Al-Kahf (الكهف) - ...\nSurat ke-18, Makkiyah, Ayat 91-110"
_QURAN_HEAD_PATTERN = (
    r"^Al-Quran - (?P<name>.+?) \([^\n]*\n\s*Surat ke-(?P<unit>\d+),[^\n]*?"
    r"Ayat (?P<a1>\d+)(?:\s*-\s*(?P<a2>\d+))?"
)
_QURAN_HEAD = re.compile(_QURAN_HEAD_PATTERN)

# A whole entity name may start with "QS"/"Q.S." or not; it is stripped and
# "QS " put back so DEFAULT_QS_PATTERN can match the whole name.
_QS_PREFIX_PATTERN = r"^\s*(?i:q\.?\s?s\.?)\s*"
_QS_PREFIX = re.compile(_QS_PREFIX_PATTERN)

_QURAN_NODE_TYPE = "ayah"
_QURAN_NODE_FORMAT = "QS {unit}:{item}"
_QURAN_NODE_REGEX = r"QS (\d{1,3}):(\d{1,3})"

QURAN_NORMALIZER = Normalizer(_ARTICLES, _FOLDS, True, True)


def surah_keys(name):
    return QURAN_NORMALIZER.keys(name)


def quran_target(mention=None, aliases=None) -> dict:
    """The Qur'an's target rules, as an owner would store them in kg.ref_sources."""
    return {
        "node_type": _QURAN_NODE_TYPE,
        "node_format": _QURAN_NODE_FORMAT,
        "node_regex": _QURAN_NODE_REGEX,
        "head": _QURAN_HEAD_PATTERN,
        "mention": mention or DEFAULT_QS_PATTERN,
        "whole_prefix": "QS ",
        "whole_strip": _QS_PREFIX_PATTERN,
        "normalize": {"articles": sorted(_ARTICLES), "folds": [list(f) for f in _FOLDS],
                      "squeeze": True, "drop_final_h": True},
        "aliases": dict(DEFAULT_SURAH_ALIASES if aliases is None else aliases),
        "complete": True,
    }


DEFAULT_TITLE_PATTERNS = {
    "ibnukatsir": (
        r"^Tafsir Ibnu Katsir \u2014 (?P<name>.+?) Ayat (?P<a1>\d+)"
        r"(?:\s*-\s*(?P<a2>\d+))?(?:\s*\((?:bagian|part) \d+/\d+\))?\s*$"
    ),
    "asbabnuzul": (
        r"^Asbab Nuzul \u2014 QS\.? (?P<name>.+?) (?P<surah>\d+):(?P<a1>\d+)"
        r"(?:\s*-\s*(?P<a2>\d+))?\s*$"
    ),
}

# kg.ref_sources as an owner with this corpus would have it.
REF_SOURCES = {
    "alquran": {"target": quran_target()},
    "ibnukatsir": {"title": DEFAULT_TITLE_PATTERNS["ibnukatsir"],
                   "title_predicate": "explains", "title_target": "alquran",
                   "mentions": True},
    "asbabnuzul": {"title": DEFAULT_TITLE_PATTERNS["asbabnuzul"],
                   "title_predicate": "asbab_of", "title_target": "alquran",
                   "mentions": True},
    "bukhari": {"mentions": True},
    "muslim": {"mentions": True},
    "riyadhus": {"mentions": True},
    "aqidah": {"mentions": True},
    "fiqih": {"mentions": True},
    "fiqih_ext": {"mentions": True},
    "sirah": {"mentions": True},
    "kaidah": {"mentions": True},
}


def parse_quran_chunk(content):
    return R.parse_head(content, _QURAN_HEAD_PATTERN)


def build_surah_index(quran_chunks, aliases=None):
    return R.build_target_index(quran_chunks, {**quran_target(), "aliases": {}}, aliases)


def surah_index_from(names, ayah_counts, aliases=None):
    return R.target_index_from(names, ayah_counts, {**quran_target(), "aliases": aliases or {}})


def ayah_entity_name(surah, ayah):
    return _QURAN_NODE_FORMAT.format(unit=surah, item=ayah)


def index():
    """Empty Qur'an index (rules only)."""
    return R.target_index_from({}, {}, quran_target())
