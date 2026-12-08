"""Written-reference recognition for the rule-built KG (no AI).

Pure functions, no database access:
  * name normalization (spelling variants fold to one key; rules per target),
  * an index of a link target built from its stored chunks,
  * parsers for references written in chunk titles and text:
    mentions, reference titles, "(bagian i/n)" parts.

A link target is a reference whose chunks hold numbered items (unit:item,
e.g. a book's chapter:verse or a policy's section:article). Its rules live
in the 'target' object of its kg.ref_sources entry (v1.23.02). Corpus rules
are configuration in the database only: since v1.23.80 the code carries no
corpus of its own (Riyo, 7 Dec 2026).
Anything that cannot be resolved with certainty is returned as a reject
(with a reason) instead of being linked (Riyo, 14 Nov 2026).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Optional




# ── Name normalization ───────────────────────────────────────────────────

@dataclass(frozen=True)
class Normalizer:
    """Folds spelling variants of a unit name to lookup keys.

    Empty (the default): lowercase, accents and non-letters removed. A
    target's 'normalize' rules can add leading articles, letter folds,
    doubled letters squeezed and a final 'h' after a vowel dropped.
    """
    articles: frozenset = frozenset()
    folds: tuple = ()
    squeeze: bool = False
    drop_final_h: bool = False

    def fold(self, s: str) -> str:
        for a, b in self.folds:
            s = s.replace(a, b)
        if self.squeeze:
            s = re.sub(r"(.)\1+", r"\1", s)
        if self.drop_final_h and len(s) > 3 and s.endswith("h") and s[-2] in "aiu":
            s = s[:-1]
        return s

    def keys(self, name: str) -> list[str]:
        """Whole name, then without a leading article."""
        toks = _tokens(name)
        if not toks:
            return []
        keys = [self.fold("".join(toks))]
        if len(toks) > 1 and toks[0] in self.articles:
            stripped = self.fold("".join(toks[1:]))
            if stripped and stripped not in keys:
                keys.append(stripped)
        return keys




def normalizer_from(cfg) -> Normalizer:
    """Normalizer from a target's 'normalize' object (missing = empty)."""
    if not isinstance(cfg, dict):
        return Normalizer()
    arts = frozenset(str(a).lower() for a in (cfg.get("articles") or [])
                     if isinstance(a, str) and a)
    folds = tuple((p[0].lower(), p[1].lower()) for p in (cfg.get("folds") or [])
                  if isinstance(p, (list, tuple)) and len(p) == 2
                  and isinstance(p[0], str) and isinstance(p[1], str) and p[0])
    return Normalizer(arts, folds, bool(cfg.get("squeeze")), bool(cfg.get("drop_final_h")))


def _tokens(name: str) -> list[str]:
    s = unicodedata.normalize("NFKD", name or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return [t for t in re.split(r"[^a-z]+", s) if t]




# ── Link targets (config) ────────────────────────────────────────────────

_TARGET_KEYS = ("node_type", "node_format", "node_regex", "head", "mention")




def target_config(entry) -> Optional[dict]:
    """Full target rules of one kg.ref_sources entry, or None (not a target).

    An entry is a link target only with a complete 'target' object. Other
    fields of the entry (e.g. an old 'kind') are ignored. Invalid rules
    give None.
    """
    if not isinstance(entry, dict):
        return None
    t = entry.get("target") if isinstance(entry.get("target"), dict) else None
    if t is None:
        return None
    base = {"whole_prefix": "", "whole_strip": "", "normalize": {}, "aliases": {}}
    base.update(t)
    if not all(isinstance(base.get(k), str) and base.get(k) for k in _TARGET_KEYS):
        return None
    try:
        for k in ("node_regex", "head", "mention"):
            re.compile(base[k])
        if base.get("whole_strip"):
            re.compile(base["whole_strip"])
        base["node_format"].format(unit=1, item=1)
    except (re.error, KeyError, IndexError, ValueError, TypeError):
        return None
    if not isinstance(base.get("aliases"), dict):
        base["aliases"] = {}
    if not isinstance(base.get("whole_prefix"), str):
        base["whole_prefix"] = ""
    if not isinstance(base.get("whole_strip"), str):
        base["whole_strip"] = ""
    return base


def target_configs(sources) -> dict[str, dict]:
    """{category: target rules} for every link target in kg.ref_sources."""
    out: dict[str, dict] = {}
    for cat, entry in (sources or {}).items() if isinstance(sources, dict) else ():
        t = target_config(entry)
        if t:
            out[cat] = t
    return out


def target_node_types(sources) -> list[str]:
    """Node types of the link targets, in order."""
    out: list[str] = []
    for t in target_configs(sources).values():
        if t["node_type"] not in out:
            out.append(t["node_type"])
    return out


# ── Index ────────────────────────────────────────────────────────────────

def parse_head(content: str, pattern: str) -> Optional[tuple[int, str, int, int]]:
    """(unit, name, first_item, last_item) from a target chunk's head, else None.

    Groups: unit, a1, optional a2, optional name.
    """
    m = re.match(pattern, content or "")
    if not m:
        return None
    g = m.groupdict()
    unit = g.get("unit")
    if not unit or not g.get("a1"):
        return None
    a1 = int(g["a1"])
    a2 = int(g["a2"]) if g.get("a2") else a1
    return int(unit), (g.get("name") or "").strip(), a1, a2




@dataclass
class RefIndex:
    """Index of one link target: unit names, item counts and lookup keys,
    plus the target's rules (empty = matches nothing)."""
    names: dict[int, str] = field(default_factory=dict)
    item_counts: dict[int, int] = field(default_factory=dict)
    keys: dict[str, int] = field(default_factory=dict)
    ambiguous: set[str] = field(default_factory=set)
    norm: Normalizer = field(default_factory=Normalizer)
    node_type: str = ""
    node_format: str = ""
    node_regex: str = ""
    head: str = ""
    mention: str = ""
    whole_prefix: str = ""
    whole_strip: str = ""

    def resolve(self, name: str) -> Optional[int]:
        for k in self.norm.keys(name):
            if k in self.keys:
                return self.keys[k]
        return None

    def node_name(self, unit: int, item: int) -> str:
        return self.node_format.format(unit=unit, item=item)

    def node_desc(self, unit: int, item: int) -> str:
        return f"{self.names.get(unit, '')} {item}".strip()


def _empty_index(cfg: Optional[dict]) -> RefIndex:
    if cfg is None:
        return RefIndex()
    return RefIndex(
        norm=normalizer_from(cfg.get("normalize")),
        node_type=cfg["node_type"], node_format=cfg["node_format"],
        node_regex=cfg["node_regex"], head=cfg["head"], mention=cfg["mention"],
        whole_prefix=cfg.get("whole_prefix") or "", whole_strip=cfg.get("whole_strip") or "",
    )


def build_target_index(chunks: Iterable[str], cfg: dict,
                       extra_aliases: Optional[dict] = None) -> RefIndex:
    """Index of a target from its stored chunks (heads) + its aliases."""
    idx = _empty_index(cfg)
    for content in chunks:
        p = parse_head(content, idx.head)
        if not p:
            continue
        unit, name, _a1, a2 = p
        if name:
            idx.names.setdefault(unit, name)
        else:
            idx.names.setdefault(unit, "")
        idx.item_counts[unit] = max(idx.item_counts.get(unit, 0), a2)
    return _index_keys(idx, {**(cfg.get("aliases") or {}), **(extra_aliases or {})})


def target_index_from(names: dict, counts: dict, cfg: dict) -> RefIndex:
    """Index of a target from known unit names and item counts (read back
    from its node entities)."""
    idx = _empty_index(cfg)
    idx.names, idx.item_counts = dict(names), dict(counts)
    return _index_keys(idx, cfg.get("aliases") or {})


def _index_keys(idx: RefIndex, aliases: Optional[dict]) -> RefIndex:
    """Lookup keys from idx.names, then aliases. A key claimed by two
    different units is dropped (ambiguous) unless an alias pins it."""
    claims: dict[str, set] = {}
    for unit, name in idx.names.items():
        for k in idx.norm.keys(name):
            claims.setdefault(k, set()).add(unit)
    for k, owners in claims.items():
        if len(owners) == 1:
            idx.keys[k] = next(iter(owners))
        else:
            idx.ambiguous.add(k)

    for alias, unit in (aliases or {}).items():
        try:
            unit = int(unit)
        except (TypeError, ValueError):
            continue
        if unit not in idx.names:
            continue
        for k in idx.norm.keys(alias):
            idx.keys[k] = unit
            idx.ambiguous.discard(k)
    return idx


# ── References ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Ref:
    unit: int    # e.g. a chapter
    start: int
    end: int

    def item_range(self) -> range:
        return range(self.start, self.end + 1)


def make_ref(index: RefIndex, name: Optional[str], unit_num,
             a1, a2=None) -> tuple[Optional[Ref], str]:
    """Validated Ref, or (None, reason). Never guesses."""
    by_name = index.resolve(name) if name and name.strip() else None
    snum = int(unit_num) if unit_num else None
    if name and name.strip() and by_name is None and snum is None:
        return None, "unknown_unit"
    if snum and by_name and snum != by_name:
        return None, "unit_conflict"
    unit = snum or by_name
    if not unit:
        return None, "no_unit"
    count = index.item_counts.get(unit)
    if not count:
        return None, "unknown_unit"
    start = int(a1)
    end = int(a2) if a2 else start
    if start < 1 or start > count:
        return None, "item_out_of_range"
    if end < start or end > count:
        return None, "bad_range"
    return Ref(unit, start, end), "ok"


def _unit_num(g: dict):
    return g.get("snum") or g.get("snum2") or g.get("unit")


DEFAULT_PART_PATTERN = r"\s*\((?:bagian|part)\s+(?P<i>\d+)\s*/\s*(?P<n>\d+)\)"


def parse_mentions(text: str, index: RefIndex,
                   pattern: Optional[str] = None
                   ) -> tuple[list[Ref], list[tuple[str, str]]]:
    """Mentions of the index's target in text -> (refs, rejects[(raw, reason)]).

    pattern defaults to the target's mention pattern.
    """
    refs: list[Ref] = []
    rejects: list[tuple[str, str]] = []
    if not (pattern or index.mention):
        return refs, rejects
    for m in re.finditer(pattern or index.mention, text or ""):
        g = m.groupdict()
        name = (g.get("name") or "").strip(" -'")
        ref, why = make_ref(index, name or None, _unit_num(g), g.get("a1"), g.get("a2"))
        if ref is None:
            rejects.append((m.group(0).strip(), why))
        elif ref not in refs:
            refs.append(ref)
    return refs, rejects


def parse_title(title: str, pattern: str,
                index: RefIndex) -> tuple[Optional[Ref], str]:
    """Ref written in a chunk title, or (None, reason)."""
    m = re.match(pattern, (title or "").strip())
    if not m:
        return None, "no_match"
    if not ({"unit", "name"} & set(m.re.groupindex)):
        # v1.23.92: e.g. an old seed with another group name: say so instead of
        # every title failing as no_unit.
        return None, "pattern_no_unit_group"
    g = m.groupdict()
    return make_ref(index, (g.get("name") or "").strip() or None,
                    g.get("unit"), g.get("a1"), g.get("a2"))


def parse_part(title: str, pattern: str = DEFAULT_PART_PATTERN
               ) -> Optional[tuple[str, int, int]]:
    """(base_title, i, n) for "... (bagian i/n)", else None."""
    t = (title or "").strip()
    m = re.search(pattern, t)
    if not m:
        return None
    i, n = int(m["i"]), int(m["n"])
    if i < 1 or n < 1 or i > n:
        return None
    base = (t[:m.start()] + t[m.end():]).strip()
    return base, i, n


def parse_ref(name: str, index: RefIndex,
                   pattern: Optional[str] = None) -> Optional[Ref]:
    """Ref when the WHOLE name is one item or one range of the target, else None.

    An unknown unit, an item out of range or any other text gives None.
    """
    s = (name or "").strip()
    if not s or not re.search(r"\d", s) or not (pattern or index.mention):
        return None
    body = re.sub(index.whole_strip, "", s) if index.whole_strip else s
    m = re.fullmatch(pattern or index.mention, index.whole_prefix + body)
    if not m:
        return None
    g = m.groupdict()
    nm = (g.get("name") or "").strip(" -'")
    ref, _why = make_ref(index, nm or None, _unit_num(g), g.get("a1"), g.get("a2"))
    return ref


def parse_single_item(name: str, index: RefIndex,
                      pattern: Optional[str] = None) -> Optional[tuple[int, int]]:
    """(unit, item) when the WHOLE name is exactly one item, else None."""
    ref = parse_ref(name, index, pattern)
    if ref is None or ref.end != ref.start:
        return None
    return ref.unit, ref.start
