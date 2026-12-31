"""Citation check: first step of the verification loop (Riyo, 30 Nov 2026).

Deterministic, no LLM. On by default; the owner can switch it off with
/citation (citation.enabled) for evaluation runs. Every reference in a draft that
matches a link target's mention pattern in kg.ref_sources (the owner's
corpus config, e.g. a book's chapter:verse or a regulation's article) is
checked against the KG:

- the unit exists,
- the item or range exists and is within bounds,
- the item's node exists in kg_entities (ranges up to kg.max_mention_range).

A target is complete when its target sets "complete": true (v1.23.80: no
node type is complete by default). A reference that fails in a
complete target is FAILED (draft rewritten, shared security.rewrite_budget).
In any other target it is UNKNOWN (only logged): the collection may simply
not hold that document yet.

Text inside code spans and fenced code is ignored, so an invalid reference
can be discussed on purpose by writing it inside backticks.

Not covered: whether quoted text matches the stored text, whether a
reference is still in force, and whether its interpretation is right.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Iterable, Optional

from .memory import kg_refs as _R

_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
MARK = "[unverified]"
ENABLED_KEY = "citation.enabled"
ENABLED_DESC = 'Citation check on/off (first step of the rewrite loop, no LLM). When true, references in a draft that match a link target in kg.ref_sources are checked against the KG; a bad reference in a complete target triggers a rewrite from security.rewrite_budget. Turn off only for evaluation (capstone ablation). Set via /citation.'


async def is_enabled(get_config) -> bool:
    """citation.enabled, default on; an unreadable value keeps it on."""
    try:
        v = await get_config(ENABLED_KEY, True)
    except Exception:
        return True
    if isinstance(v, str):
        return v.strip().lower() not in ("false", "0", "no", "off")
    return bool(v)

_REASONS = {
    "unknown_unit": "this unit does not exist",
    "unit_conflict": "the name and the number point to different units",
    "no_unit": "no unit given",
    "pattern_no_unit_group": "title pattern has no unit/name group",
    "item_out_of_range": "this item number does not exist in that unit",
    "bad_range": "the range is invalid or runs past the end of the unit",
    "item_not_in_kg": "this item is not in the stored reference",
}

ExistingFn = Callable[[str, list], Awaitable[set]]


@dataclass
class CitationResult:
    checked: int = 0
    passed: int = 0
    failed: list = field(default_factory=list)    # [(raw, reason)]
    unknown: list = field(default_factory=list)   # [(raw, reason)]

    @property
    def ok(self) -> bool:
        return not self.failed

    def summary(self) -> dict:
        return {
            "checked": self.checked,
            "passed": self.passed,
            "failed": [list(x) for x in self.failed],
            "unknown": [list(x) for x in self.unknown],
        }


def _digits_only(raw: str) -> bool:
    """True when a mention has no letter (no book abbreviation, no name): "(13:58)"."""
    return not re.search(r"[^\W\d_]", raw or "")


def strip_code(text: str) -> str:
    return _CODE.sub(" ", text or "")


def complete_types(targets: dict) -> set:
    """Node types of the targets that set "complete": true."""
    out = set()
    for cfg in (targets or {}).values():
        if cfg.get("complete") is True:
            out.add(cfg["node_type"])
    return out


async def check_citations(draft: str, indexes: Iterable, complete: set,
                          existing: Optional[ExistingFn] = None,
                          max_range: int = 50) -> CitationResult:
    """Check every reference in draft against the target indexes."""
    text = strip_code(draft)
    res = CitationResult()
    for index in indexes:
        is_complete = index.node_type in complete
        valid: list = []   # (raw, ref)
        seen: set = set()
        for m in re.finditer(index.mention, text):
            raw = m.group(0).strip()
            if raw in seen:
                continue
            seen.add(raw)
            g = m.groupdict()
            name = (g.get("name") or "").strip(" -'")
            ref, why = _R.make_ref(index, name or None, _R._unit_num(g),
                                   g.get("a1"), g.get("a2"))
            res.checked += 1
            # v1.25.65 (Riyo, 30 Dec 2026): a mention of digits only, such as
            # "(13:58)", may be a clock time, not a reference: when it fails
            # it is only logged (UNKNOWN). A reply quoting "13:58" from a chat
            # screenshot was rewritten as a wrong "chapter 13 verse 58".
            bucket = res.failed if is_complete and not _digits_only(raw) else res.unknown
            if ref is None:
                bucket.append((raw, why))
            else:
                valid.append((raw, ref))
        if not valid:
            continue
        names = []
        for _raw, ref in valid:
            if ref.end - ref.start + 1 <= max_range:
                names.extend(index.node_name(ref.unit, a) for a in ref.item_range())
        have = set(names)
        if existing is not None and names:
            have = await existing(index.node_type, sorted(set(names)))
        for raw, ref in valid:
            bucket = res.failed if is_complete and not _digits_only(raw) else res.unknown
            if ref.end - ref.start + 1 <= max_range and any(
                index.node_name(ref.unit, a) not in have for a in ref.item_range()
            ):
                bucket.append((raw, "item_not_in_kg"))
            else:
                res.passed += 1
    return res


def build_nudge(res: CitationResult) -> str:
    lines = [f"- {raw}: {_REASONS.get(why, why)}" for raw, why in res.failed]
    return (
        "Your previous draft cites references that do not exist in the stored "
        "reference collection:\n" + "\n".join(lines) + "\n"
        "Rewrite the response. Correct each citation (search memory to find the "
        "right one) or remove it. Never invent a replacement."
    )


# Spans where a tag would break the text: code, and link targets / URLs.
_NO_MARK = re.compile(r"```.*?```|`[^`\n]*`|\]\([^)\n]*\)|https?://\S+", re.S)


def mark_unverified(text: str, raws: Iterable[str]) -> str:
    """Tag each failed reference in text with MARK (used when the budget is spent).

    Not inside code or a URL (review v1.23.38-77: "`REF 2:300 [unverified]`",
    and the tag inside a link target), and not in front of a decimal part
    ("REF 2:30 [unverified].5")."""
    out = text or ""
    for raw in sorted(set(raws), key=len, reverse=True):
        spans = [m.span() for m in _NO_MARK.finditer(out)]

        def tag(m, spans=spans):
            if any(a <= m.start() < b for a, b in spans):
                return m.group(0)
            return f"{m.group(0)} {MARK}"
        # (?!\d): "REF 2:30" must not match the start of "REF 2:300";
        # (?!\s*[-\u2013]\s*\d): nor the start of the range "REF 2:30-35".
        # v1.23.93: a cross-unit range ("REF 2:300-3:5") or a list
        # ("REF 2:300,301") continuing the failed reference is part of it:
        # the tag goes after the whole of it (atomic, so a tagged longer
        # reference is not tagged again through its prefix).
        out = re.sub(re.escape(raw)
                     + r"(?!\d)(?!\.\d)"
                     + r"(?>(?:\s*[-\u2013]\s*\d+:\d+(?!\d)|,\s?\d+(?![\d:]))*)"
                     + r"(?![.,]\d)(?!\s*[-\u2013]\s*\d)(?!\s*"
                     + re.escape(MARK) + ")", tag, out)
    return out
