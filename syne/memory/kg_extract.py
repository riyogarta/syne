"""KG ingestion path (Riyo, 18 Nov 2026) - KG-RAG stage 2.

Gambar 1, "Jalur KG": pick the chunk -> LLM extracts entities and relations
-> entity resolution (name normalisation + name embedding, duplicates
joined) -> Graph DB (kg_entities / kg_relations, every relation keeps its
source chunk ID in kg_relation_sources).

Only NEW chunks are processed (Riyo, 18 Nov 2026, memory #57758): memory
rows and chat messages created at or after config kg.extract_era_start.
Old chunks are never extracted again. The era date is set once by
migration 53; relations from the old AI extraction are told apart from the
new ones by the created_at of their kg_relation_sources rows.

A chunk is one memory row or one chat message (user = layer 1, assistant
= layer 2, memory = layer 0). A message shorter than kg.extract_min_words
words is skipped only when no entity is detected in it, without an LLM:
a capitalised word inside the sentence, a word with digits, or a phrase
that already is an entity in the graph ("Anakku lulus Paket C" is kept,
"ya, yang kedua saja" is skipped). A message is extracted together with
the message before it, which only serves to resolve words like "ya" or
"dia"; facts are taken from the message itself.

A memory of the era changed by memory_update (content or category) loses
its LLM relations and its log row in the same transaction
(reset_extraction) and is extracted again; a worker round that read the
old content writes nothing (status stale). Rule links are kept.

Runs in the background (run_worker), polling the tables, so memory_store
and replies are never slowed down and nothing is lost on a restart. Every
processed chunk gets one kg_extract_log row (done / skipped / error);
errors are retried up to kg.extract_max_attempts times.

Chat rows follow the memory_store access rule (Riyo, 18 Nov 2026): a
message is extracted only when metadata.access (the sender's level when
it was written, set by save_message) may write memory; any other row,
or one without the field, is logged as skipped. The speaker is named from
metadata.speaker (users table / member registry), never from the display
names inside the message.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable, Optional

from .. import maintenance as _maint
from ..anchor_text import split_context_prefix
from ..db.connection import get_connection
from ..db.models import get_config, set_config
from . import kg_refs as _refs

logger = logging.getLogger("syne.memory.kg_extract")

# Entities of the rule-built reference graph: never resolution targets,
# except the nodes of a link target: a name that is exactly one item joins
# the existing node (resolve_ref). Core knows only 'chunk'; the node types of
# the link targets and config kg.protected_entity_types (the owner's corpus,
# v1.23.80) are added at runtime by reference_types(). v1.23.93: the SQL
# that filters by them also adds kg_protected_types(), so a call before the
# target cache is loaded (just after a restart) does not see only 'chunk'.
REFERENCE_TYPES = ["chunk"]
PROTECTED_TYPES_KEY = "kg.protected_entity_types"
PROTECTED_TYPES_DESC = ("KG entity types never pruned when a memory is deleted and never "
                        "resolution targets (besides chunk and link-target node types).")

DEFAULT_ENTITY_TYPES = ["person", "place", "org", "project", "item",
                        "concept", "event", "date", "role"]

# Fixed relation list (decision 1, #57757). Names match the predicates
# already in kg_relations; the meaning line goes into the prompt.
DEFAULT_PREDICATES = {
    "part_of": "A is part of B",
    "member_of": "A is a member of group/organisation B",
    "has_role": "A has role/position B",
    "located_in": "A is located in / lives in B",
    "works_at": "A works at B",
    "owns": "A owns B",
    "uses": "A uses B",
    "studies": "A studies / attends / takes B",
    "created": "A made / built / wrote B",
    "child_of": "A is a child of B",
    "parent_of": "A is a parent of B",
    "sibling_of": "A is a sibling of B",
    "married_to": "A is married to B",
    "friend_of": "A is a friend / colleague of B",
    "prefers": "A likes / prefers B",
    "decided": "A decided / agreed on B",
    "explains": "A explains / is about B",
    "mentions": "A mentions B",
    "cites": "A quotes / cites B",
    "narrated_from": "A (narrator) narrates from B",
    "happened_on": "A happened on date B",
}

# key -> (default, description). Seeded by migration 53 and schema.sql
# (kg.extract_era_start is seeded there from now(), not from this table).
DEFAULTS: dict = {
    "kg.extract_enabled": (
        True,
        "KG ingestion (KG-RAG stage 2): extract entities and relations with an LLM from new memories and chat messages (created at or after kg.extract_era_start), in the background. false = stop.",
    ),
    "kg.extract_model": (
        "",
        "Model that extracts entities and relations: a key from /models, empty = the default model (provider.active_model).",
    ),
    "kg.extract_min_words": (
        10,
        "Chat messages shorter than this many words are skipped by KG extraction, but only when no entity is detected in them (capitalised word, word with digits, or a phrase already in the graph). Clamped 0-100.",
    ),
    "kg.extract_max_chars": (6000, "Characters of one chunk sent to KG extraction; the rest is cut. Clamped 500-50000."),
    "kg.extract_batch": (5, "Chunks extracted per round of the KG worker. Clamped 1-50."),
    "kg.extract_interval": (30, "Seconds the KG worker waits between rounds when nothing is pending. Clamped 5-3600."),
    "kg.extract_timeout": (120, "Seconds one KG extraction call may take. Clamped 10-600."),
    "kg.extract_max_attempts": (3, "Attempts per chunk before a failed KG extraction is given up (kg_extract_log status error). Clamped 1-10."),
    "kg.extract_skip_categories": ([], "Memory categories KG extraction skips, e.g. [\"docs\"]."),
    "kg.extract_skip_scheduled": (True, "Skip messages of reminder / scheduled-task sessions (scheduled:...) in KG extraction."),
    "kg.extract_max_entities": (15, "Most entities kept from one chunk. Clamped 1-50."),
    "kg.extract_max_relations": (20, "Most relations kept from one chunk. Clamped 1-50."),
    "kg.extract_entity_types": (DEFAULT_ENTITY_TYPES, "Entity types KG extraction may use; anything else becomes concept."),
    "kg.extract_predicates": (DEFAULT_PREDICATES, "Fixed relation list for KG extraction: {predicate: meaning}. Relations with another predicate are dropped."),
    "kg.resolve_min_similarity": (
        0.92,
        "Entity resolution: a new name joins an existing entity of the same type by name embedding only at this cosine similarity or higher (after normalisation found nothing). Clamped 0.5-1.",
    ),
    "kg.resolve_min_trgm": (
        0.4,
        "Entity resolution: the embedding match must also share this much spelling (pg_trgm similarity of the normalised names), so different people with similar-sounding names are not joined. Clamped 0-1.",
    ),
}

_CLAMPS = {
    "kg.extract_min_words": (0, 100),
    "kg.extract_max_chars": (500, 50000),
    "kg.extract_batch": (1, 50),
    "kg.extract_interval": (5, 3600),
    "kg.extract_timeout": (10, 600),
    "kg.extract_max_attempts": (1, 10),
    "kg.extract_max_entities": (1, 50),
    "kg.extract_max_relations": (1, 50),
    "kg.resolve_min_similarity": (0.5, 1.0),
    "kg.resolve_min_trgm": (0.0, 1.0),
}
_FLOATS = {"kg.resolve_min_similarity", "kg.resolve_min_trgm"}


def _clamp(key: str, v):
    default = DEFAULTS[key][0]
    try:
        x = float(v)
    except (TypeError, ValueError):
        x = float(default)
    if math.isnan(x):
        x = float(default)
    lo, hi = _CLAMPS[key]
    x = max(lo, min(hi, x))
    return x if key in _FLOATS else int(x)


async def load_settings() -> dict:
    out = {}
    for key, (default, _) in DEFAULTS.items():
        try:
            v = await get_config(key, default)
        except Exception:
            v = default
        if key in _CLAMPS:
            v = _clamp(key, v)
        elif isinstance(default, bool):
            v = v if isinstance(v, bool) else str(v).strip().lower() not in ("false", "0", "no", "off", "")
        elif isinstance(default, list):
            v = [str(x).strip().lower() for x in (v if isinstance(v, list) else default) if str(x).strip()]
        elif isinstance(default, dict):
            v = {str(k).strip().lower(): str(d) for k, d in (v if isinstance(v, dict) else default).items() if str(k).strip()}
            v = v or dict(default)
        else:
            v = "" if v is None else str(v)
        out[key] = v
    try:
        out["kg.extract_era_start"] = parse_era(await get_config("kg.extract_era_start", None))
    except Exception:
        out["kg.extract_era_start"] = None
    return out


def parse_era(raw) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).strip())
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# ── Name normalisation (from workspace/workspace/kg_entity_merge.py) ──────
# Decision 13 (#57757): Arabic-name normalisation for now; the Indonesian
# (KPU) approach is postponed.

_TITLE_SUFFIX = re.compile(
    r"\s+(saw\.?|r\.a\.?|ra\.?|rahimahullah|radhiallahu.+|alaihissalam|as\.?)$")
_ARTICLE = re.compile(r"^(al[- ]|an[- ]|asy[- ]|ath[- ]|at[- ]|ar[- ]|adh[- ]|ad[- ]|ash[- ])")


def normalize_name(name: str) -> str:
    n = (name or "").strip().lower()
    n = _TITLE_SUFFIX.sub("", n)
    n = re.sub(r"\s*\u2642\s*", " ", n)
    n = _ARTICLE.sub("", n)
    n = re.sub(r"^(al[- ])?imam ", "", n)
    n = re.sub(r"\b(ibnu?|bin)\b", "ibn", n)
    n = re.sub(r"['\u2018\u2019`\u02BB\u02BF]", "'", n)
    for c in ("yy", "ff", "ll", "mm", "nn", "ss", "tt", "dd"):
        n = n.replace(c, c[0])
    n = n.replace("dz", "z").replace("zh", "z").replace("sy", "sh")
    n = re.sub(r"[\"“”()\[\]{}.,;:!?]+", " ", n)
    return re.sub(r"\s+", " ", n).strip()


# ── Chunk selection (decision 9, #57757) ──────────────────────────────────

_WORD = re.compile(r"[^\W_][\w'’\-]*", re.U)


def words(text: str) -> list:
    return _WORD.findall(text or "")


def cheap_entities(text: str) -> list:
    """Entity candidates found without an LLM: a capitalised word that does
    not start a sentence, an all-caps word, or a word with digits."""
    out = []
    start = True
    for m in re.finditer(r"[^\W_][\w'’\-]*|[.!?\n]", text or "", re.U):
        tok = m.group(0)
        if tok in ".!?\n":
            start = True
            continue
        if any(ch.isdigit() for ch in tok) and any(ch.isalpha() for ch in tok):
            out.append(tok)
        elif len(tok) >= 2 and tok.isupper():
            out.append(tok)
        elif not start and tok[0].isupper():
            out.append(tok)
        start = False
    return out


def ngrams(text: str, n_max: int = 3) -> list:
    ws = [w.lower() for w in words(text)]
    out = []
    for n in range(1, n_max + 1):
        for i in range(len(ws) - n + 1):
            g = normalize_name(" ".join(ws[i:i + n]))
            if len(g) >= 3:
                out.append(g)
    return list(dict.fromkeys(out))


async def select_chunk(conn, text: str, min_words: int,
                       groups: Optional[dict] = None) -> tuple:
    """(extract?, reason). groups (person_groups): a short message naming an
    owner/family person by any of their names is a known entity (v1.23.32)."""
    if not (text or "").strip():
        return False, "empty"
    if len(words(text)) >= min_words:
        return True, "long"
    if cheap_entities(text):
        return True, "entity"
    grams = ngrams(text)
    if grams and groups:
        grams = list(dict.fromkeys(
            grams + [n for g in grams for n in sorted(person_key(g, groups) or ())]))
    if grams:
        hit = await conn.fetchval(
            "SELECT 1 FROM kg_entities WHERE norm_name = ANY($1::text[]) "
            "AND entity_type <> ALL($2::text[]) LIMIT 1",
            grams, await loaded_reference_types(conn),
        )
        if hit:
            return True, "known_entity"
    return False, "short_no_entity"


# ── Extraction ────────────────────────────────────────────────────────────

PROMPT = """Extract a knowledge graph from TARGET.
Return JSON only, no prose:
{{"entities":[{{"name":"...","type":"..."}}],"relations":[{{"subject":"...","predicate":"...","object":"..."}}]}}

Rules:
- Only facts stated in TARGET. CONTEXT is the message before it and only helps to understand words like "ya", "itu", "dia"; never extract a fact that appears only in CONTEXT.
- "aku", "saya", "I", "my", "-ku" in TARGET refer to the SPEAKER.
- Entity types: {types}.
- Predicates, use exactly one of these; when none fits, leave the relation out:
{predicates}
- Names as written in the text, in their original language, without titles of respect added. At most {max_e} entities and {max_r} relations.
- Every entity name must point to ONE specific thing. A person known only by a relation word (anakku, istrinya, "my son") is named "<relation> <name of that person>", e.g. "anak Riyogarta Pratikto", never just "Anak".
- A label in square brackets at the start of TARGET (e.g. "[KEPUTUSAN RIYO - 18 Nov 2026]") is a title, not an entity; its date may be used with happened_on.
- Examples, illustrations, quotations and hypothetical scenarios ("misalnya", "contoh", "seandainya", "for example", "suppose") are not facts: extract nothing from them.
- Subject and object of every relation must be in entities. Leave out greetings, opinions about the conversation itself, and anything uncertain.
- Never make an entity of a commit hash, an ID or record number (memory #123, message 456), a file path, a URL, or a chat command (/models).
- Nothing worth storing: {{"entities":[],"relations":[]}}

SPEAKER: {speaker}
CONTEXT:
{context}

TARGET:
{target}
"""


def build_prompt(target: str, *, speaker: str, context: str, s: dict) -> str:
    preds = "\n".join(f"  {k}: {v}" for k, v in s["kg.extract_predicates"].items())
    return PROMPT.format(
        types=", ".join(s["kg.extract_entity_types"]),
        predicates=preds,
        max_e=s["kg.extract_max_entities"],
        max_r=s["kg.extract_max_relations"],
        speaker=speaker or "unknown",
        context=(context or "(none)").strip(),
        target=target.strip(),
    )


def _json_object(raw: str):
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    i, j = raw.find("{"), raw.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("no JSON object in extraction reply")
    return json.loads(raw[i:j + 1])


# Names that are technical references, not things (Riyo, 18 Nov 2026):
# commit hashes, IDs / record numbers, file paths, URLs, chat commands.
_NOT_ENTITY = [
    re.compile(r"^(?=[0-9a-f]*\d)[0-9a-f]{7,40}$", re.I),
    re.compile(r"^#\d+$"),
    re.compile(r"^(memori|memory|pesan|message|msg|commit|id|row|baris)\s*#?\s*\d+$", re.I),
    re.compile(r"^(https?://|www\.)", re.I),
    re.compile(r"^/[a-z_][a-z0-9_]*$", re.I),
    re.compile(r"^(~|\.{1,2})?/?([\w.-]+/)+[\w.-]*$"),
    re.compile(r"^[\w-]+\.(py|sql|md|json|ya?ml|toml|txt|log|sh|js|ts|html|css)$", re.I),
]


def technical_name(name: str) -> bool:
    n = (name or "").strip()
    return any(p.search(n) for p in _NOT_ENTITY)


def parse_extraction(raw: str, s: dict) -> dict:
    """Validated {entities: [{name, type}], relations: [{subject, predicate, object}]}."""
    data = _json_object(raw)
    types = set(s["kg.extract_entity_types"])
    preds = set(s["kg.extract_predicates"])
    ents: dict = {}
    for e in data.get("entities") or []:
        if not isinstance(e, dict):
            continue
        name = re.sub(r"\s+", " ", str(e.get("name") or "")).strip(" \"'")
        if not name or len(name) > 120 or not normalize_name(name) or technical_name(name):
            continue
        t = str(e.get("type") or "").strip().lower()
        key = name.lower()
        if key not in ents:
            ents[key] = {"name": name, "type": t if t in types else "concept"}
        if len(ents) >= s["kg.extract_max_entities"]:
            break
    rels = []
    seen = set()
    for r in data.get("relations") or []:
        if not isinstance(r, dict):
            continue
        sub = str(r.get("subject") or "").strip().lower()
        obj = str(r.get("object") or "").strip().lower()
        p = str(r.get("predicate") or "").strip().lower()
        if p not in preds or sub not in ents or obj not in ents or sub == obj:
            continue
        k = (sub, p, obj)
        if k in seen:
            continue
        seen.add(k)
        rels.append({"subject": ents[sub]["name"], "predicate": p, "object": ents[obj]["name"]})
        if len(rels) >= s["kg.extract_max_relations"]:
            break
    used = {x for r in rels for x in (r["subject"].lower(), r["object"].lower())}
    return {"entities": [e for k, e in ents.items() if k in used], "relations": rels}


# ── Entity resolution + Graph DB write ────────────────────────────────────

Embedder = Callable[[str], Awaitable[Optional[list]]]


_TARGET_CACHE: dict = {"at": 0.0, "index": None, "pattern": None, "max_range": 50,
                     "types": [], "protected": []}
_TARGET_CACHE_TTL = 3600.0


async def _target_rules() -> tuple:
    """(target rules {category: cfg}, max range, protected types) from
    kg.ref_sources, kg.max_mention_range and kg.protected_entity_types."""
    sources, max_range, protected = {}, 50, []
    try:
        src = await get_config("kg.ref_sources", None)
        if isinstance(src, dict):
            sources = src
        mr = await get_config("kg.max_mention_range", None)
        if mr:
            max_range = max(1, int(mr))
        pt = await get_config(PROTECTED_TYPES_KEY, None)
        if isinstance(pt, list):
            protected = [t for t in pt if isinstance(t, str) and t]
        _TARGET_CACHE["rules_ok"] = True
    except Exception as e:
        # v1.23.92: remembered so target_indexes() does not cache an empty
        # result for an hour after one failed config read (a pool timeout).
        _TARGET_CACHE["rules_ok"] = False
        logger.warning(f"KG target rules could not be read: {e}")
    return _refs.target_configs(sources), max_range, protected


async def target_indexes(conn) -> list:
    """One index per link target (v1.23.02), built from the target's node
    entities (unit names from their descriptions, "Al-Qamar 46") and its
    rules in kg.ref_sources. Cached for an hour."""
    now = time.monotonic()
    if _TARGET_CACHE["index"] is not None and now - _TARGET_CACHE["at"] < _TARGET_CACHE_TTL:
        return _TARGET_CACHE["index"]
    targets, max_range, protected = await _target_rules()
    if not _TARGET_CACHE.get("rules_ok", True):
        # Keep serving the last good indexes (or none) and retry next call.
        return _TARGET_CACHE["index"] or []
    out: list = []
    for cfg in targets.values():
        rows = await conn.fetch(
            "SELECT name, description FROM kg_entities WHERE entity_type = $1",
            cfg["node_type"])
        node_re = re.compile(cfg["node_regex"])
        names: dict = {}
        counts: dict = {}
        for r in rows:
            m = node_re.fullmatch(r["name"] or "")
            if not m:
                continue
            unit, item = int(m.group(1)), int(m.group(2))
            counts[unit] = max(counts.get(unit, 0), item)
            desc = (r["description"] or "").strip()
            head, _, tail = desc.rpartition(" ")
            nm = head if tail.isdigit() else desc
            if nm:
                names.setdefault(unit, nm)
        out.append(_refs.target_index_from(names, counts, cfg))
    _TARGET_CACHE.update(at=now, index=out, pattern=None, max_range=max_range,
                       types=[i.node_type for i in out], protected=protected)
    return out


def reference_types() -> list:
    """REFERENCE_TYPES plus the node types of the link targets and the
    protected types (config) loaded so far by target_indexes()."""
    out = list(REFERENCE_TYPES)
    for t in (_TARGET_CACHE.get("types") or []) + (_TARGET_CACHE.get("protected") or []):
        if t not in out:
            out.append(t)
    return out


async def loaded_reference_types(conn) -> list:
    """reference_types() after making sure the targets are loaded."""
    try:
        await target_indexes(conn)
    except Exception as e:
        logger.debug(f"KG target load failed: {e}")
    return reference_types()


async def resolve_ref(conn, name: str) -> Optional[int]:
    """ID of the target node when the whole name is exactly one item of a
    link target."""
    for index in await target_indexes(conn):
        ref = _refs.parse_single_item(name, index)
        if not ref:
            continue
        return await conn.fetchval(
            "SELECT id FROM kg_entities WHERE name = $1 AND entity_type = $2 LIMIT 1",
            index.node_name(*ref), index.node_type,
        )
    return None


async def resolve_ref_span(conn, name: str) -> list:
    """Target node IDs when the whole name is one item or one range of a link
    target. A range becomes one ID per item (decision 14 Nov 2026); a range
    longer than kg.max_mention_range gives []."""
    for index in await target_indexes(conn):
        ref = _refs.parse_ref(name, index)
        if ref is None:
            continue
        if ref.end - ref.start + 1 > _TARGET_CACHE["max_range"]:
            return []
        names = [index.node_name(ref.unit, a) for a in ref.item_range()]
        rows = await conn.fetch(
            "SELECT id, name FROM kg_entities WHERE name = ANY($1::text[]) AND entity_type = $2",
            names, index.node_type,
        )
        by = {r["name"]: int(r["id"]) for r in rows}
        return [by[n] for n in names if n in by]
    return []


async def resolve_entity(conn, name: str, etype: str, embed: Optional[Embedder],
                         s: dict, scope: Optional[str] = None) -> tuple:
    """(entity id, how): how = target | person | norm | embedding | new.

    A name that is exactly one item of a link target joins
    that target's node of the reference graph (not for persons: "Yusuf 12"
    may be a name).

    v1.23.15: a name joins only an entity of the same type and the same
    scope (person_scope): "Al Azhar" the org and "Azhar" the person stay
    apart, and a person named in one chat is not merged with a namesake
    from another chat.
    """
    if etype != "person" and re.search(r"\d", name or ""):
        try:
            aid = await resolve_ref(conn, name)
        except Exception as e:
            logger.debug(f"KG target link skipped ({name!r}): {e}")
            aid = None
        if aid:
            return aid, "target"
    norm = entity_norm(name, etype)        # v1.23.31: titles off for persons
    if etype == "person" and scope is None:
        # v1.23.32: every name of an owner/family person is one entity.
        # v1.23.38: found by their accounts first (kg_entity_accounts).
        key = person_key(norm, s.get("_person_groups") or {})
        pid = await anchored_person(conn, key) if key else None
        if pid:
            await conn.execute(
                "UPDATE kg_entities SET aliases = array_append(aliases, $2), updated_at = now() "
                "WHERE id = $1 AND NOT (lower($2) = ANY (SELECT lower(a) FROM unnest(aliases) a)) "
                "AND lower(name) <> lower($2)", pid, name)
            return pid, "person"
        canon = getattr(key, "canon", None) if key else None
        if canon:
            # v1.23.33: the first entity of a known person is named as in
            # family.directory; the name used here becomes an alias.
            eid = await conn.fetchval(
                "INSERT INTO kg_entities (name, entity_type, norm_name, scope, aliases) "
                "VALUES ($1, 'person', $2, NULL, CASE WHEN lower($1) = lower($3) "
                "THEN '{}'::text[] ELSE ARRAY[$3] END) "
                "ON CONFLICT (LOWER(name), entity_type, coalesce(scope, '')) "
                "DO UPDATE SET updated_at = now() RETURNING id",
                canon, person_norm(canon), name)
            await link_accounts(conn, eid, getattr(key, "accounts", None) or ())
            return eid, "person"
    row = await conn.fetchrow(
        "SELECT id FROM kg_entities WHERE norm_name = $1 AND entity_type <> ALL($2::text[] || kg_protected_types()) "
        "AND entity_type = $3 AND scope IS NOT DISTINCT FROM $4 ORDER BY id LIMIT 1",
        norm, reference_types(), etype, scope,
    )
    if row:
        return row["id"], "norm"
    vec = None
    if embed is not None:
        try:
            vec = await embed(name)
        except Exception as e:
            logger.debug(f"KG entity name not embedded ({name!r}): {e}")
            vec = None
    if vec:
        row = await conn.fetchrow(
            "SELECT id, norm_name, 1 - (embedding <=> $1::vector) AS sim, "
            "coalesce(similarity(norm_name, $2), 0) AS trgm "
            "FROM kg_entities WHERE entity_type = $3 AND embedding IS NOT NULL "
            "AND vector_dims(embedding) = $4 AND scope IS NOT DISTINCT FROM $5 "
            "ORDER BY embedding <=> $1::vector LIMIT 1",
            str(vec), norm, etype, len(vec), scope,
        )
        if (row and row["sim"] is not None
                and row["sim"] >= s["kg.resolve_min_similarity"]
                and row["trgm"] >= s["kg.resolve_min_trgm"]
                and same_numbers(row.get("norm_name") or "", norm)):
            await conn.execute(
                "UPDATE kg_entities SET aliases = array_append(aliases, $2), updated_at = now() "
                "WHERE id = $1 AND NOT (lower($2) = ANY (SELECT lower(a) FROM unnest(aliases) a)) "
                "AND lower(name) <> lower($2)",
                row["id"], name,
            )
            return row["id"], "embedding"
    eid = await conn.fetchval(
        "INSERT INTO kg_entities (name, entity_type, norm_name, embedding, scope) "
        "VALUES ($1, $2, $3, $4::vector, $5) "
        "ON CONFLICT (LOWER(name), entity_type, coalesce(scope, '')) DO UPDATE SET updated_at = now(), "
        "norm_name = coalesce(kg_entities.norm_name, EXCLUDED.norm_name), "
        "embedding = coalesce(kg_entities.embedding, EXCLUDED.embedding) "
        "RETURNING id",
        name, etype, norm, str(vec) if vec else None, scope,
    )
    return eid, "new"


_NUM = re.compile(r"\d+")


def same_numbers(a: str, b: str) -> bool:
    """True when both names carry the same numbers in the same order.

    v1.23.18: an embedding match joined "v1.23.02" with "v1.23.06", "Migrasi
    44" with "Migrasi 45" and "18 Nov 2026" with "19 Nov 2026": the vectors
    and the spelling are close, the numbers are what tells them apart.
    """
    return _NUM.findall(a or "") == _NUM.findall(b or "")


# v1.23.23 (review v1.23.16-19 bug 5, Riyo #57775 option B): titles of
# address are dropped before a name is compared and are never a name word.
_HONORIFICS_RAW = (
    "pak", "bapak", "bpk", "bp", "bu", "ibu", "mas", "mbak", "mba", "kak", "kakak",
    "bang", "abang", "dik", "adik", "dek", "om", "tante", "mbah", "eyang", "oma",
    "opa", "pakde", "bude", "budhe", "paklik", "bulik", "cak", "ning", "gus", "teh",
    "akang", "kang", "aa", "uda", "uni", "koh", "cik", "ci", "sdr", "saudara",
    "saudari", "tuan", "nyonya", "nona", "ustadz", "ustaz", "ustadzah", "ustazah",
    "ust", "kyai", "kiai", "habib", "syaikh", "syekh", "sheikh", "haji", "hajjah",
    "hj", "h", "dr", "drs", "prof", "ir", "mr", "mrs", "ms", "miss", "sir",
)
HONORIFICS = frozenset(t for h in _HONORIFICS_RAW for t in [normalize_name(h)] if t)


def strip_honorifics(norm: str) -> str:
    """Normalised name without leading titles: 'pak dr budi' -> 'budi'.
    A name that is only a title gives ''."""
    toks = (norm or "").split()
    while toks and toks[0] in HONORIFICS:
        toks.pop(0)
    return " ".join(toks)


def person_norm(name: str) -> str:
    """norm_name of a person (v1.23.31): leading titles dropped, so "Pak
    Riyo" and "Riyo" are one entity. A name that is only a title keeps it."""
    n = normalize_name(name)
    return strip_honorifics(n) or n


def entity_norm(name: str, etype: Optional[str]) -> str:
    """norm_name stored and matched for an entity of this type."""
    return person_norm(name) if etype == "person" else normalize_name(name)


async def merge_entity(conn, drop: int, keep: int) -> int:
    """Move every relation of entity `drop` to `keep`, then delete `drop`
    (v1.23.31). A relation that would duplicate one `keep` already has
    hands its sources to that one; one that would link `keep` to itself is
    dropped. The name and aliases of `drop` become aliases of `keep`.
    Returns the number of relations kept (moved or folded)."""
    d = await conn.fetchrow(
        "SELECT name, aliases FROM kg_entities WHERE id = $1 FOR UPDATE", drop)
    if d is None or drop == keep:
        return 0
    await conn.execute("SELECT 1 FROM kg_entities WHERE id = $1 FOR UPDATE", keep)
    kept = 0
    rels = await conn.fetch(
        "SELECT id, subject_id, predicate, object_id FROM kg_relations "
        "WHERE subject_id = $1 OR object_id = $1 ORDER BY id", drop)
    for rel in rels:
        s = keep if rel["subject_id"] == drop else rel["subject_id"]
        o = keep if rel["object_id"] == drop else rel["object_id"]
        if s == o:
            await conn.execute("DELETE FROM kg_relations WHERE id = $1", rel["id"])
            continue
        dup = await conn.fetchval(
            "SELECT id FROM kg_relations WHERE subject_id = $1 AND predicate = $2 "
            "AND object_id = $3 AND id <> $4", s, rel["predicate"], o, rel["id"])
        if dup:
            await conn.execute(
                "INSERT INTO kg_relation_sources (relation_id, source_type, source_id, origin, created_at) "
                "SELECT $1, source_type, source_id, origin, created_at FROM kg_relation_sources "
                "WHERE relation_id = $2 ON CONFLICT DO NOTHING", dup, rel["id"])
            await conn.execute("UPDATE kg_relations SET updated_at = now() WHERE id = $1", dup)
            await conn.execute("DELETE FROM kg_relations WHERE id = $1", rel["id"])
        else:
            await conn.execute(
                "UPDATE kg_relations SET subject_id = $2, object_id = $3, updated_at = now() "
                "WHERE id = $1", rel["id"], s, o)
        kept += 1
    names = [d["name"], *(d["aliases"] or [])]
    await conn.execute(
        "UPDATE kg_entities k SET updated_at = now(), aliases = k.aliases || ARRAY("
        "SELECT DISTINCT n FROM unnest($2::text[]) n WHERE lower(n) <> lower(k.name) "
        "AND NOT lower(n) = ANY (SELECT lower(a) FROM unnest(k.aliases) a)) "
        "WHERE k.id = $1", keep, names)
    if await _has_accounts_table(conn):
        # v1.23.38: the account links of `drop` follow it into `keep`.
        await conn.execute(
            "UPDATE kg_entity_accounts SET entity_id = $2 WHERE entity_id = $1", drop, keep)
    await conn.execute("DELETE FROM kg_entities WHERE id = $1", drop)
    return kept


# ── Owner/family people: one entity per person (v1.23.32) ─────────────────

PERSON_GROUPS_TTL = 60.0
_PG_CACHE: dict = {"at": 0.0, "val": None}


def _as_json(v, default):
    # v1.23.38 (review H): decoded while still text, at most 3 times, so a
    # family.directory saved as a JSON string inside JSON is still a list.
    for _ in range(3):
        if not isinstance(v, str):
            break
        try:
            v = json.loads(v)
        except ValueError:
            return default
    if isinstance(v, str):
        return default
    return default if v is None else v


class PersonNames(frozenset):
    """All names of one owner/family person. canon: the entity name, the
    first name of their family.directory entry (v1.23.33); None when the
    person has no entry. accounts: their (platform, id) pairs (v1.23.36)."""
    canon: Optional[str] = None
    accounts: frozenset = frozenset()


class KnownPeople(frozenset):
    """Names that are owner/family people (v1.23.36). owner_of: name ->
    accounts of the one person holding it (the assistant's name is not in
    it: shared everywhere). members: (platform, group id) -> member accounts."""
    owner_of: dict = {}
    members: dict = {}
    person_of: dict = {}    # name -> index of the person (v1.23.38)


def _person_norms(names) -> set:
    out = set()
    for x in names:
        if isinstance(x, str):
            n = strip_honorifics(normalize_name(x))
            if n:
                out.add(n)
    return out


def _entry_names(p: dict) -> list:
    n = p.get("names") or []
    return [n] if isinstance(n, str) else (n if isinstance(n, list) else [])


def _user_names(u) -> list:
    names = [u.get("name"), u.get("display_name")]
    al = _as_json(u.get("aliases"), {})
    if isinstance(al, dict):
        names.append(al.get("default"))
        if isinstance(al.get("groups"), dict):
            names.extend(al["groups"].values())
    return names


def _account_id(platform: str, cid: str) -> str:
    """WhatsApp ids are bare numbers everywhere Syne stores them (users,
    group members): '628..@s.whatsapp.net' / '628..:51@..' -> '628..'."""
    cid = str(cid).strip()
    if platform == "whatsapp":
        cid = cid.split("@", 1)[0].split(":", 1)[0]
    return cid


def entry_accounts(p: dict) -> list:
    """(platform, id) of one family.directory entry: its platform + chat_id,
    plus (v1.23.37) every {"platform", "chat_id"} in its "accounts" list -
    one person on several platforms (Yuli on WhatsApp, Agha on Discord)."""
    out = []
    if p.get("chat_id"):
        pf = str(p.get("platform") or "telegram")
        out.append((pf, _account_id(pf, p["chat_id"])))
    extra = p.get("accounts")
    for a in extra if isinstance(extra, list) else []:
        if isinstance(a, dict) and a.get("chat_id"):
            pf = str(a.get("platform") or "telegram")
            out.append((pf, _account_id(pf, a["chat_id"])))
    return list(dict.fromkeys(out))



def _owner_entry(people: list, by_chat: dict, users) -> Optional[dict]:
    """v1.23.38 (bug 1): the directory person of the owner user rows when no
    entry has access "owner": the entry holding one of their accounts, else
    the only entry sharing one of their names. None when neither."""
    owners = [u for u in users if u.get("access_level") == "owner"
              and str(u.get("platform")) != "cli"]
    for u in owners:
        per = by_chat.get((str(u.get("platform")), str(u.get("platform_id"))))
        if per is not None:
            return per
    names: set = set()
    for u in owners:
        names |= _person_norms(_user_names(u))
    hits = [per for per in people if per["names"] & names]
    return hits[0] if len(hits) == 1 else None


async def _people(conn) -> tuple:
    """([person], ambiguous keys) for owner/family people (v1.23.36).

    One person = one family.directory entry plus the user rows linked to it
    by platform + chat_id. Every owner user row is the owner: the first
    entry with access "owner" ("Pak Riyo" on WhatsApp). Any other user row
    with no entry is a person of its own. Entries are never joined by a
    shared name (review G: two people called "Mama" became one).
    person: {"names": normalised names, "keys": names + words of their
    multi-word names, "canon": first entry name, "accounts": {(platform, id)}}.
    A key held by more than one person is ambiguous (review E)."""
    d = _as_json(await conn.fetchval(
        "SELECT value FROM config WHERE key = 'family.directory'"), [])

    def new(canon=None):
        return {"names": set(), "canon": canon, "accounts": set()}
    people: list = []
    by_chat: dict = {}
    claimed: dict = {}
    owner = None
    for p in d if isinstance(d, list) else []:
        if not isinstance(p, dict):
            continue
        n = _entry_names(p)
        per = new(next((x.strip() for x in n if isinstance(x, str)
                        and strip_honorifics(normalize_name(x))), None))
        per["names"] |= _person_norms(n)
        for acc in entry_accounts(p):
            per["accounts"].add(acc)
            by_chat.setdefault(acc, per)
            claimed[acc] = claimed.get(acc, 0) + 1
        if owner is None and str(p.get("access") or "") == "owner":
            owner = per
        people.append(per)
    # An account listed in two entries belongs to neither: it would anchor
    # two people to one entity (and merge them).
    for acc, c in claimed.items():
        if c > 1:
            logger.warning(f"family.directory: account {acc[0]}:{acc[1]} is listed in "
                           f"{c} entries; ignored until only one entry has it")
            by_chat.pop(acc, None)
            for per in people:
                per["accounts"].discard(acc)
    users = list(await conn.fetch(
        "SELECT platform, platform_id, name, display_name, aliases, access_level "
        "FROM users WHERE access_level IN ('owner', 'family')"))
    if owner is None:
        owner = _owner_entry(people, by_chat, users)
    for u in users:
        acc = (str(u.get("platform")), str(u.get("platform_id")))
        if acc[0] == "cli":
            # the local console account is named after the system user
            # ("syne"), not a name anyone calls the owner by
            continue
        per = by_chat.get(acc)
        if per is None and u.get("access_level") == "owner":
            if owner is None:
                owner = new()
                people.append(owner)
            per = owner
        if per is None:
            per = new()
            people.append(per)
        per["names"] |= _person_norms(_user_names(u))
        per["accounts"].add(acc)
    seen: dict = {}
    for per in people:
        per["keys"] = per["names"] | {t for n in per["names"] for t in n.split()
                                      if len(t) >= 3 and t not in HONORIFICS}
        for k in per["keys"]:
            seen[k] = seen.get(k, 0) + 1
    return people, {k for k, c in seen.items() if c > 1}


async def person_groups(conn=None, fresh: bool = False) -> dict:
    """{name: all names of that person} for owner/family people (v1.23.32).

    People as in _people() (v1.23.36: no longer joined by a shared name; a
    name held by two people belongs to neither, and is not their canon).
    Titles are dropped. Cached PERSON_GROUPS_TTL seconds; without a
    connection a failure gives {} (recall must not break)."""
    now = time.monotonic()
    if not fresh and _PG_CACHE["val"] is not None and now - _PG_CACHE["at"] < PERSON_GROUPS_TTL:
        return _PG_CACHE["val"]
    if conn is None:
        try:
            async with get_connection() as own:
                return await person_groups(own, fresh=True)
        except Exception as e:
            logger.debug(f"KG person groups unavailable: {e}")
            return {}
    people, amb = await _people(conn)
    # One PersonNames per person, shared by all their names.
    out: dict = {}
    for per in people:
        st = per["names"] - amb
        if not st:
            continue
        f = PersonNames(st)
        canon = per["canon"]
        f.canon = canon if canon and person_norm(canon) not in amb else None
        f.accounts = frozenset(per["accounts"])
        out.update((n, f) for n in f)
    _PG_CACHE["val"], _PG_CACHE["at"] = out, now
    return out


def person_key(norm: str, groups: dict) -> Optional[frozenset]:
    """All names of the owner/family person this name is, or None. A name of
    several words counts when every word is a name of the same person
    ("agha gamitra")."""
    if not groups or not norm:
        return None
    n = strip_honorifics(norm) or norm
    if n in groups:
        return groups[n]
    ws = n.split()
    if len(ws) > 1:
        keys = {groups.get(w) for w in ws}
        if len(keys) == 1 and None not in keys:
            return keys.pop()
    return None


async def person_entity(conn, key: frozenset) -> Optional[int]:
    """The shared person entity of one owner/family person."""
    return await conn.fetchval(
        "SELECT id FROM kg_entities WHERE entity_type = 'person' AND scope IS NULL "
        "AND (norm_name = ANY($1::text[]) OR string_to_array(norm_name, ' ') <@ $1::text[]) "
        "ORDER BY (norm_name = ANY($1::text[])) DESC, id LIMIT 1", sorted(key))



# ── Account anchor (v1.23.38, Riyo 20 Nov 2026) ───────────────────────────
# The shared entity of an owner/family person is linked to their account ids
# (family.directory chat_id + accounts, owner/family user rows). A name
# finds an entity only when no account does, and never one anchored to
# another person.

_ACCOUNTS_TABLE_SQL = "SELECT to_regclass('kg_entity_accounts') IS NOT NULL"


async def _has_accounts_table(conn) -> bool:
    try:
        return bool(await conn.fetchval(_ACCOUNTS_TABLE_SQL))
    except Exception:
        return False


def _accs(accounts) -> list:
    out = set()
    for a in accounts or ():
        try:
            pf, cid = a
        except (TypeError, ValueError):
            continue
        if pf and cid:
            out.add((str(pf), _account_id(str(pf), str(cid))))
    return sorted(out)


async def account_entity(conn, accounts) -> Optional[int]:
    """The entity linked to any of these (platform, id) accounts, or None.
    Accounts of one person linked to two entities: merged into the oldest."""
    accs = _accs(accounts)
    if not accs or not await _has_accounts_table(conn):
        return None
    rows = await conn.fetch(
        "SELECT DISTINCT entity_id FROM kg_entity_accounts "
        "WHERE (platform, account_id) IN (SELECT * FROM unnest($1::text[], $2::text[])) "
        "ORDER BY entity_id", [p for p, _ in accs], [c for _, c in accs])
    ids = [int(r["entity_id"]) for r in rows]
    if not ids:
        return None
    for drop in ids[1:]:
        await merge_entity(conn, drop, ids[0])
        logger.info(f"KG: person entity {drop} merged into {ids[0]} (same accounts)")
    return ids[0]


async def link_accounts(conn, eid, accounts) -> int:
    """Link these accounts to entity eid. An account already linked stays
    where it is. Returns the number of new links."""
    accs = _accs(accounts)
    if not eid or not accs or not await _has_accounts_table(conn):
        return 0
    res = await conn.execute(
        "INSERT INTO kg_entity_accounts (entity_id, platform, account_id) "
        "SELECT $1, p, c FROM unnest($2::text[], $3::text[]) AS t(p, c) "
        "ON CONFLICT (platform, account_id) DO NOTHING",
        int(eid), [p for p, _ in accs], [c for _, c in accs])
    try:
        return int(str(res).split()[-1])
    except (ValueError, IndexError):
        return 0


async def anchored_person(conn, key) -> Optional[int]:
    """The shared entity of one owner/family person (key: PersonNames).
    Their accounts first; then their names, skipping entities anchored to
    another person. An entity found by name gets their accounts."""
    accs = getattr(key, "accounts", None) or frozenset()
    pid = await account_entity(conn, accs)
    if pid:
        await link_accounts(conn, pid, accs)
        return pid
    if not await _has_accounts_table(conn):
        return await person_entity(conn, key)
    pid = await conn.fetchval(
        "SELECT e.id FROM kg_entities e WHERE e.entity_type = 'person' AND e.scope IS NULL "
        "AND (e.norm_name = ANY($1::text[]) OR string_to_array(e.norm_name, ' ') <@ $1::text[]) "
        "AND NOT EXISTS (SELECT 1 FROM kg_entity_accounts k WHERE k.entity_id = e.id) "
        "ORDER BY (e.norm_name = ANY($1::text[])) DESC, e.id LIMIT 1", sorted(key))
    if pid:
        await link_accounts(conn, pid, accs)
    return pid


async def sync_account_links(conn, groups) -> int:
    """Drop account links the directory no longer backs (review v1.23.38-77).

    A link is removed when its account belongs to no owner/family person
    now (a typo corrected, an account removed), or when its entity also
    carries accounts of another person (an account moved from Riyo's entry
    to Yuli's): only the person with most links on that entity keeps it.
    Without this, the first link stayed forever and account_entity() merged
    two people's entities. Returns the number of links removed."""
    if not await _has_accounts_table(conn):
        return 0
    owner_of: dict = {}
    for key in {id(v): v for v in (groups or {}).values()}.values():
        for acc in getattr(key, "accounts", None) or ():
            owner_of[(str(acc[0]), _account_id(str(acc[0]), str(acc[1])))] = id(key)
    # v1.23.93: a person whose names are all ambiguous is not in `groups`,
    # but their accounts are still backed by the directory (their links
    # used to be dropped on every worker cycle).
    try:
        people, _amb = await _people(conn)
        for i, per in enumerate(people):
            for acc in per.get("accounts") or ():
                owner_of.setdefault(
                    (str(acc[0]), _account_id(str(acc[0]), str(acc[1]))), ("person", i))
    except Exception as e:
        logger.debug(f"KG account sync: directory people unavailable: {e}")
    rows = await conn.fetch(
        "SELECT entity_id, platform, account_id, created_at FROM kg_entity_accounts")
    drop: list = []
    by_entity: dict = {}
    for r in rows:
        acc = (r["platform"], r["account_id"])
        who = owner_of.get(acc)
        if who is None:
            drop.append(acc)
        else:
            by_entity.setdefault(r["entity_id"], []).append((acc, who, r.get("created_at")))
    for links in by_entity.values():
        counts: dict = {}
        first: dict = {}
        for _, who, at in links:
            counts[who] = counts.get(who, 0) + 1
            if at is not None and (who not in first or at < first[who]):
                first[who] = at
        if len(counts) > 1:
            # Most links wins; on a tie the person linked first keeps the
            # entity (v1.23.93: was decided by the SELECT's row order).
            keep = max(counts, key=lambda w: (
                counts[w], -(first[w].timestamp()) if w in first else float("-inf")))
            drop.extend(acc for acc, who, _at in links if who != keep)
    if not drop:
        return 0
    await conn.execute(
        "DELETE FROM kg_entity_accounts WHERE (platform, account_id) IN "
        "(SELECT * FROM unnest($1::text[], $2::text[]))",
        [p for p, _ in drop], [c for _, c in drop])
    logger.info(f"KG: {len(drop)} account link(s) no longer backed by family.directory removed")
    return len(drop)


async def link_known_people(conn) -> int:
    """Migration 67: every owner/family person with accounts gets their
    entity linked. Idempotent. Returns the number of people linked."""
    groups = await person_groups(conn, fresh=True)
    n = 0
    for key in {id(v): v for v in groups.values()}.values():
        if getattr(key, "accounts", None) and await anchored_person(conn, key):
            n += 1
    return n


def speaker_person(item: dict, groups) -> Optional[frozenset]:
    """The owner/family person who sent this chat row, known by account
    (metadata.sender_id in groups, the session owner in a DM), or None."""
    if item.get("role") != "user" or not groups:
        return None
    pf, acc = item.get("sender_platform"), item.get("sender_account")
    if not pf or not acc:
        return None
    a = (str(pf), _account_id(str(pf), str(acc)))
    for key in {id(v): v for v in groups.values()}.values():
        if a in (getattr(key, "accounts", None) or ()) and getattr(key, "canon", None):
            return key
    return None



UNLINKED_KEY = "kg.unlinked_accounts_notified"
_UNLINKED_DESC = ("Fingerprint of the family accounts that look like another known person "
                  "the owner was last told about (KG worker, v1.23.39). Set by Syne.")
UNLINKED_EVERY = 3600.0
UNLINKED_RETRY = 60.0
_unlinked_retry_at = 0.0


async def unlinked_accounts(conn) -> list:
    """[(platform, id, name, like)] of family accounts in no family.directory
    entry that share a name with another owner/family person (`like`: that
    person's first name). v1.23.39: only these need the owner. Owner
    accounts join the owner on their own; a family member with one account,
    or with names nobody else has, is one person already."""
    d = _as_json(await conn.fetchval(
        "SELECT value FROM config WHERE key = 'family.directory'"), [])
    listed: set = set()
    others: list = []              # (accounts, names, label)
    for p in d if isinstance(d, list) else []:
        if isinstance(p, dict):
            accs = entry_accounts(p)
            listed.update(accs)
            names = _entry_names(p)
            label = next((x.strip() for x in names if isinstance(x, str) and x.strip()), "")
            others.append((set(accs), _person_norms(names), label))
    rows = []
    for u in await conn.fetch(
            "SELECT platform, platform_id, name, display_name, aliases, access_level "
            "FROM users WHERE access_level IN ('owner', 'family')"):
        pf = str(u.get("platform"))
        if pf == "cli" or not u.get("platform_id"):
            continue
        acc = (pf, _account_id(pf, str(u.get("platform_id"))))
        rows.append((u, acc))
        if acc not in listed:
            others.append(({acc}, _person_norms(_user_names(u)),
                           str(u.get("display_name") or u.get("name") or "")))
    out: set = set()
    for u, acc in rows:
        if u.get("access_level") != "family" or acc in listed:
            continue
        mine = _person_norms(_user_names(u))
        like = next((lb for accs, names, lb in others
                     if acc not in accs and names & mine), None)
        if like is not None:
            out.add((acc[0], acc[1], str(u.get("display_name") or u.get("name") or ""), like))
    return sorted(out)


def unlinked_text(rows: list) -> str:
    lines = "\n".join(f"- {pf} {cid}" + (f" ({nm})" if nm else "") + f", looks like {like}"
                      for pf, cid, nm, like in rows)
    return ("Knowledge graph: these family accounts are not in family.directory and "
            "share a name with another person:\n" + lines + "\n\nIf it is the same "
            "person, add the account to the \"accounts\" list of their entry (ask me "
            "to do it). Until then the graph keeps them as two people.")


async def maybe_notify_unlinked() -> bool:
    """Tell the owner once per distinct set of unlinked accounts. Checked at
    most once an hour; with no Telegram channel yet (the first check runs
    while channels still start) or a failed send, again after
    UNLINKED_RETRY seconds (v1.23.39). Never raises (except cancellation).
    True when a notice was sent."""
    global _unlinked_retry_at
    if time.monotonic() < _unlinked_retry_at:
        return False
    _unlinked_retry_at = time.monotonic() + UNLINKED_EVERY
    try:
        async with get_connection() as conn:
            rows = await unlinked_accounts(conn)
        digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16] if rows else ""
        if digest == (await get_config(UNLINKED_KEY, "") or ""):
            return False
        if rows:
            from ..communication.registry import CHANNEL_TELEGRAM, get_channel
            ch = get_channel(CHANNEL_TELEGRAM)
            if ch is None or not hasattr(ch, "notify_owner"):
                _unlinked_retry_at = time.monotonic() + UNLINKED_RETRY
                logger.debug("KG: unlinked accounts found, no Telegram channel yet")
                return False
            if not await ch.notify_owner(unlinked_text(rows)):
                _unlinked_retry_at = time.monotonic() + UNLINKED_RETRY
                logger.warning("KG: unlinked accounts notice not delivered; retried later")
                return False
        await set_config(UNLINKED_KEY, digest, _UNLINKED_DESC)
        return bool(rows)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.warning(f"KG: unlinked accounts check failed: {e}")
        return False


async def merge_known_people(conn) -> dict:
    """v1.23.32: the shared person entities of one owner/family person become
    one. Kept: a name of the person itself, then the most relations, then
    the oldest. Idempotent. {"merged": n, "people": n}."""
    groups = await person_groups(conn, fresh=True)
    rows = await conn.fetch(
        "SELECT e.id, e.norm_name, (SELECT count(*) FROM kg_relations r "
        "WHERE r.subject_id = e.id OR r.object_id = e.id) AS rels FROM kg_entities e "
        "WHERE e.entity_type = 'person' AND e.scope IS NULL AND e.norm_name IS NOT NULL")
    by: dict = {}
    for r in rows:
        key = person_key(r["norm_name"], groups)
        if key:
            by.setdefault(key, []).append(r)
    merged = people = 0
    for key, ents in by.items():
        if len(ents) < 2:
            continue
        ents.sort(key=lambda r: ((strip_honorifics(r["norm_name"]) or r["norm_name"]) not in key,
                                 -int(r["rels"]), r["id"]))
        keep = ents[0]["id"]
        people += 1
        for r in ents[1:]:
            await merge_entity(conn, r["id"], keep)
            merged += 1
            logger.info(f"KG: person entity {r['id']} ({r['norm_name']}) merged into {keep}")
    return {"merged": merged, "people": people}


async def name_known_people(conn) -> int:
    """v1.23.33 (Riyo, option A): the entity of an owner/family person takes
    the first name of their family.directory entry; the old name becomes an
    alias. A shared person entity already holding that name is merged in
    first. Idempotent. Returns the number renamed."""
    groups = await person_groups(conn, fresh=True)
    renamed = 0
    for key in {id(v): v for v in groups.values()}.values():
        canon = getattr(key, "canon", None)
        if not canon:
            continue
        eid = await person_entity(conn, key)
        if not eid:
            continue
        old = await conn.fetchval("SELECT name FROM kg_entities WHERE id = $1 FOR UPDATE", eid)
        if old == canon:
            continue
        clash = await conn.fetchval(
            "SELECT id FROM kg_entities WHERE lower(name) = lower($1) AND entity_type = 'person' "
            "AND scope IS NULL AND id <> $2", canon, eid)
        if clash:
            await merge_entity(conn, clash, eid)
        await conn.execute(
            "UPDATE kg_entities SET name = $2, norm_name = $3, updated_at = now(), aliases = ARRAY("
            "SELECT DISTINCT a FROM unnest(aliases || $4::text) a WHERE lower(a) <> lower($2)) "
            "WHERE id = $1", eid, canon, person_norm(canon), old)
        renamed += 1
        logger.info(f"KG: person entity {eid} renamed {old!r} -> {canon!r}")
    return renamed


async def merge_titled_people(conn) -> dict:
    """v1.23.31 (Riyo #57775 option B): a person entity whose name starts
    with a title joins the entity with the same name without it, same scope
    ("Pak Riyo" -> "Riyo"). With no such entity only its norm_name drops
    the title. Idempotent. {"merged": n, "renamed": n}."""
    rows = await conn.fetch(
        "SELECT id, norm_name, scope FROM kg_entities "
        "WHERE entity_type = 'person' AND norm_name IS NOT NULL ORDER BY id")
    merged = renamed = 0
    for r in rows:
        target = strip_honorifics(r["norm_name"]) or r["norm_name"]
        if target == r["norm_name"]:
            continue
        keep = await conn.fetchval(
            "SELECT id FROM kg_entities WHERE entity_type = 'person' AND norm_name = $1 "
            "AND scope IS NOT DISTINCT FROM $2 AND id <> $3 ORDER BY id LIMIT 1",
            target, r["scope"], r["id"])
        if keep is None:
            await conn.execute(
                "UPDATE kg_entities SET norm_name = $2, updated_at = now() WHERE id = $1",
                r["id"], target)
            renamed += 1
        else:
            await merge_entity(conn, r["id"], keep)
            merged += 1
            logger.info(f"KG: person entity {r['id']} ({r['norm_name']}) merged into {keep}")
    return {"merged": merged, "renamed": renamed}


def group_of(chat_scope: Optional[str]) -> Optional[tuple]:
    """'chat:telegram:-100' -> ('telegram', '-100'); a group reminder
    'chat:telegram:scheduled:-100:12' -> ('telegram', '-100')."""
    parts = (chat_scope or "").split(":", 2)
    if len(parts) < 3 or parts[0] != "chat":
        return None
    cid = parts[2]
    if cid.startswith("scheduled:"):
        cid = cid[len("scheduled:"):].rsplit(":", 1)[0]
    return parts[1], cid


def person_scope(name: str, etype: str, chat_scope: Optional[str], known) -> Optional[str]:
    """Scope of an entity extracted from a chunk (v1.23.15).

    A person named in a group message belongs to that group ('chat:<platform>:
    <chat id>'), so two people called Budi in two groups stay two entities.
    DM messages carry no chat_scope (v1.23.16), so their people are shared.
    Shared (None): every other type, memory chunks, and people who are
    registered owner/family users or listed in family.directory (their name,
    or, v1.23.38, every word of it, e.g. "Pak Riyo", "Agha Gamitra").
    """
    if etype != "person" or not chat_scope:
        return None
    norm = strip_honorifics(normalize_name(name))
    hit = norm if norm in known else None
    toks = norm.split()
    if hit is None and len(toks) > 1:
        # v1.23.38 (review E, option a): a name of several words is a known
        # person only when EVERY word is a name of that same person ("Agha
        # Gamitra"); "Riyogarta Hadi" is someone else.
        po = getattr(known, "person_of", None) or {}
        who = {po.get(t) for t in toks}
        if len(who) == 1 and None not in who:
            hit = toks[0]
    if hit is None:
        return chat_scope
    # v1.23.36 (review F): in a group the name is that person only when they
    # are a member of the group; a colleague "Gamitra" elsewhere is not Agha.
    owner_of = getattr(known, "owner_of", None)
    if owner_of is None or hit not in owner_of:
        return None         # the assistant's name (or no membership known)
    members = getattr(known, "members", {}).get(group_of(chat_scope)) or frozenset()
    return None if owner_of[hit] & members else chat_scope


async def known_people(conn) -> KnownPeople:
    """Normalised names of owner/family people (family.directory names,
    owner/family user names and aliases; titles dropped) and the assistant's
    own name. Each word of a multi-word name too ("Riyogarta" alone is the
    owner), v1.23.36: only when no other person has it, and a name of two
    people belongs to neither. owner_of / members: see KnownPeople."""
    people, amb = await _people(conn)
    owner_of: dict = {}
    person_of: dict = {}
    for i, per in enumerate(people):
        for k in per["keys"] - amb:
            owner_of[k] = frozenset(per["accounts"])
            person_of[k] = i
    members: dict = {}
    try:
        rows = await conn.fetch("SELECT platform, platform_group_id, settings FROM groups")
    except Exception as e:
        logger.debug(f"KG extract: group members unavailable: {e}")
        rows = []
    for g in rows:
        st = _as_json(g.get("settings"), {})
        m = st.get("members") if isinstance(st, dict) else None
        if isinstance(m, dict):
            pf = str(g.get("platform"))
            members[(pf, str(g.get("platform_group_id")))] = frozenset((pf, str(k)) for k in m)
    names = set(owner_of)
    try:
        me = strip_honorifics(normalize_name(await conn.fetchval(
            "SELECT value FROM identity WHERE key = 'name' AND active = true") or ""))
        if me:
            names.add(me)
            owner_of.pop(me, None)
            person_of.pop(me, None)
    except Exception:
        pass
    out = KnownPeople(names)
    out.owner_of = owner_of
    out.members = members
    out.person_of = person_of
    return out


def _rel_pairs(subs: list, objs: list) -> list:
    """Entity pairs for one extracted relation. One side a single entity:
    every item of the other side. Range to range: item by item when both
    have the same length, else nothing - a cross product would turn one
    stated fact into up to range^2 relations."""
    if len(subs) <= 1 or len(objs) <= 1:
        return [(a, b) for a in subs for b in objs]
    if len(subs) == len(objs):
        return list(zip(subs, objs))
    logger.debug(f"KG range relation skipped: {len(subs)} x {len(objs)} items")
    return []


async def write_graph(conn, extracted: dict, source_type: str, source_id: int,
                      embed: Optional[Embedder], s: dict,
                      chat_scope: Optional[str] = None,
                      speaker: Optional[frozenset] = None) -> tuple:
    """Resolve entities, upsert relations with their source. (entities, relations).

    A link-target reference resolves to its node entities; a
    range gives one relation per item.
    """
    ids: dict = {}
    for e in extracted["entities"]:
        span: list = []
        if e["type"] != "person" and re.search(r"\d", e["name"] or ""):
            try:
                span = await resolve_ref_span(conn, e["name"])
            except Exception as ex:
                logger.debug(f"KG target link skipped ({e['name']!r}): {ex}")
                span = []
        if span:
            ids[e["name"].lower()] = span
            continue
        scope = person_scope(e["name"], e["type"], chat_scope, s.get("_known_people") or frozenset())
        if scope and speaker is not None and e["type"] == "person" and person_key(
                entity_norm(e["name"], "person"), s.get("_person_groups") or {}) is speaker:
            scope = None    # v1.23.38: the sender, known by account
        eid, _how = await resolve_entity(conn, e["name"], e["type"], embed, s, scope)
        ids[e["name"].lower()] = [eid]
    n_rel = 0
    for r in extracted["relations"]:
        for a, b in _rel_pairs(ids.get(r["subject"].lower()) or [],
                               ids.get(r["object"].lower()) or []):
            if not a or not b or a == b:
                continue
            rel_id = await conn.fetchval(
                "INSERT INTO kg_relations (subject_id, predicate, object_id, source_memory_id) "
                "VALUES ($1, $2, $3, $4) ON CONFLICT (subject_id, predicate, object_id) "
                "DO UPDATE SET updated_at = now() RETURNING id",
                a, r["predicate"], b, source_id if source_type == "memory" else None,
            )
            await conn.execute(
                "INSERT INTO kg_relation_sources (relation_id, source_type, source_id, origin) "
                "VALUES ($1, $2, $3, 'llm') ON CONFLICT DO NOTHING",
                rel_id, source_type, source_id,
            )
            n_rel += 1
    return len({i for v in ids.values() for i in v}), n_rel


# ── Worker ────────────────────────────────────────────────────────────────

def writer_levels() -> frozenset:
    """Access levels that may write memory: the memory_store permission in
    security.py. Chat rows written at another level never reach the graph,
    so a chat cannot write the KG where it could not store a memory."""
    from ..security import TOOL_PERMISSIONS, get_permission_digit, has_permission
    perm = TOOL_PERMISSIONS.get("memory_store", 0)
    return frozenset(lvl for lvl in ("owner", "family", "public")
                     if has_permission(get_permission_digit(perm, lvl), "w"))


_AGENT_NAME = None


async def agent_name() -> str:
    """The agent's own name (identity.name), read once. Assistant turns are
    labelled with it, so the graph names the agent as its owner named it."""
    global _AGENT_NAME
    if _AGENT_NAME is None:
        try:
            from ..db.models import get_identity
            _AGENT_NAME = str((await get_identity()).get("name") or "").strip()
        except Exception:
            return ""
    return _AGENT_NAME


def speaker_of(content: str, role: str, name: str = "", agent: str = "") -> tuple:
    """(speaker label, text without the channel header).

    name must come from a trusted source (metadata.speaker). The sender and
    conversation blocks inside the message carry display names anyone can
    set, so they are stripped and never read.
    """
    if role == "assistant":
        agent = (agent or "").strip()
        return (f"{agent} (the assistant)" if agent else "the assistant"), (content or "").strip()
    _prefix, body = split_context_prefix(content or "")
    name = (name or "").strip()
    return (f"{name} (the user)" if name else "the user"), body or (content or "").strip()


_LOG_UPSERT = """
    INSERT INTO kg_extract_log (source_type, source_id, layer, session_id, status,
                                reason, model, n_entities, n_relations, latency_ms)
    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
    ON CONFLICT (source_type, source_id) DO UPDATE SET
        status = EXCLUDED.status, reason = EXCLUDED.reason, model = EXCLUDED.model,
        n_entities = EXCLUDED.n_entities, n_relations = EXCLUDED.n_relations,
        latency_ms = EXCLUDED.latency_ms, attempts = kg_extract_log.attempts + 1,
        updated_at = now()
"""

# A row is pending unless it has a log row that is final (done / skipped /
# error with no attempts left) or an error still waiting: 10 min after the
# first attempt, doubling per attempt up to 640 min (v1.23.13).
_PENDING = """
    NOT EXISTS (SELECT 1 FROM kg_extract_log l
                WHERE l.source_type = '{t}' AND l.source_id = x.id
                  AND NOT (l.status = 'error' AND l.attempts < $3
                           AND l.updated_at < now() - interval '10 minutes'
                               * power(2, least(l.attempts - 1, 6))))
"""


async def era_floor(conn, table: str, era: datetime) -> int:
    """Largest id created before the era (rows above it are candidates)."""
    return int(await conn.fetchval(
        f"SELECT coalesce(max(id), 0) FROM {table} WHERE created_at < $1", era) or 0)


async def pending(conn, floors: dict, era: datetime, s: dict, extra: int = 0) -> list:
    """Chunks to extract, lowest id first: kg.extract_batch plus `extra`
    (v1.23.35: the worker asks one more per suspect chunk, so suspects
    cannot fill the batch and hide the chunks behind them)."""
    from ..tools.history import group_session_sql
    n = s["kg.extract_batch"] + max(0, int(extra))
    out = []
    rows = await conn.fetch(
        "SELECT x.id, x.content, x.category, x.updated_at FROM memory x "
        "WHERE x.id > $1 AND x.created_at >= $2 AND " + _PENDING.format(t="memory") +
        " AND NOT (lower(coalesce(x.category, '')) = ANY($5::text[])) "
        "ORDER BY x.id LIMIT $4",
        floors["memory"], era, s["kg.extract_max_attempts"], n,
        s["kg.extract_skip_categories"],
    )
    out += [{"type": "memory", **dict(r)} for r in rows]
    if len(out) >= n:
        return out
    skip_sched = "AND coalesce(se.platform_chat_id, '') NOT LIKE 'scheduled:%' " if s["kg.extract_skip_scheduled"] else ""
    rows = await conn.fetch(
        "SELECT x.id, x.content, x.role, x.session_id, u.name AS owner_name, "
        # v1.23.16: people are scoped to the chat only in groups. A DM is
        # written by one owner/family user, so a person named there is the
        # same person when that user asks from another chat or platform.
        "CASE WHEN " + group_session_sql("se") + " THEN "
        "'chat:' || se.platform || ':' || coalesce(se.platform_chat_id, '') END AS chat_scope, "
        "x.metadata->>'access' AS access, x.metadata->>'speaker' AS speaker, "
        # v1.23.38: the sender account (group rows carry sender_id; a DM
        # is written by the session owner).
        "se.platform AS sender_platform, CASE WHEN x.role = 'user' THEN "
        "coalesce(x.metadata->>'sender_id', CASE WHEN NOT " + group_session_sql("se") +
        " THEN u.platform_id END) END AS sender_account FROM messages x "
        "LEFT JOIN sessions se ON se.id = x.session_id "
        "LEFT JOIN users u ON u.id = se.user_id "
        "WHERE x.id > $1 AND x.created_at >= $2 AND x.role IN ('user', 'assistant') "
        "AND btrim(coalesce(x.content, '')) <> '' " + skip_sched + "AND " +
        _PENDING.format(t="message") + " ORDER BY x.id LIMIT $4",
        floors["messages"], era, s["kg.extract_max_attempts"], n - len(out),
    )
    out += [{"type": "message", **dict(r)} for r in rows]
    return out


MAX_SUSPECT_EXTRA = 50


def order_batch(items: list, suspects, batch: int) -> list:
    """The chunks of one round (v1.23.35, review C): chunks that failed as
    "model unavailable" (suspects) go last, THEN the batch is cut. Before,
    the cut came first, so suspects could fill the round."""
    return sorted(items, key=lambda it: (it["type"], it["id"]) in suspects)[:max(1, batch)]


async def previous_message(conn, session_id: int, message_id: int) -> str:
    """The message before, as context for words like 'ya' or 'dia'. Left out
    when it was not written with write access: text from a sender who may
    not write memory must not steer what is stored."""
    row = await conn.fetchrow(
        "SELECT role, content, metadata->>'access' AS access, "
        "metadata->>'speaker' AS speaker FROM messages WHERE session_id = $1 AND id < $2 "
        "AND role IN ('user', 'assistant') AND btrim(coalesce(content, '')) <> '' "
        "ORDER BY id DESC LIMIT 1", session_id, message_id)
    if not row or row["access"] not in writer_levels():
        return ""
    who, body = speaker_of(row["content"], row["role"], row["speaker"] or "",
                           agent=await agent_name())
    return f"[{who}] {body[-1500:]}"


async def process_one(item: dict, judge, embed: Optional[Embedder], s: dict) -> dict:
    """Extract one chunk and write its graph. Returns the log fields."""
    t0 = time.monotonic()
    label = getattr(judge, "label", "")
    st, sid = item["type"], item["id"]
    layer = 0 if st == "memory" else (1 if item.get("role") == "user" else 2)
    log = {"layer": layer, "session_id": item.get("session_id"), "model": label,
           "n_entities": 0, "n_relations": 0}
    anchor = None
    if st == "memory":
        speaker, text, context = f"stored memory, category {item.get('category')}", (item["content"] or "").strip(), ""
    else:
        if item.get("access") not in writer_levels():
            return {**log, "status": "skipped",
                    "reason": f"access {item.get('access') or 'unknown'}", "model": None,
                    "latency_ms": int((time.monotonic() - t0) * 1000)}
        # v1.23.38: an owner/family sender is named by account, not by name.
        anchor = speaker_person(item, s.get("_person_groups"))
        speaker, text = speaker_of(item["content"], item.get("role"),
                                   anchor.canon if anchor is not None
                                   else (item.get("speaker") or ""),
                                   agent=await agent_name())
        context = ""
    async with get_connection() as conn:
        if st == "message":
            ok, reason = await select_chunk(conn, text, s["kg.extract_min_words"],
                                            s.get("_person_groups"))
            if not ok:
                return {**log, "status": "skipped", "reason": reason, "model": None,
                        "latency_ms": int((time.monotonic() - t0) * 1000)}
            context = await previous_message(conn, item["session_id"], sid)
        else:
            reason = "memory"
    prompt = build_prompt(text[: s["kg.extract_max_chars"]], speaker=speaker, context=context, s=s)
    try:
        raw = await judge(prompt, float(s["kg.extract_timeout"]))
    except asyncio.CancelledError:
        raise
    except Exception as e:
        kind = down_kind(e)
        if kind:
            raise ProviderDown(f"{type(e).__name__}: {e}", kind) from e
        raise
    extracted = parse_extraction(raw, s)
    vecs = await prepare_embeddings(extracted, embed, item.get("chat_scope"),
                                    s.get("_known_people") or frozenset(),
                                    s.get("_person_groups"))

    async def _cached(name: str):
        return vecs.get(name)

    async with get_connection() as conn:
        async with conn.transaction():
            # The graph and the log row are written together, and only for the
            # content that was read: a memory changed (memory_update) or
            # deleted meanwhile is left to the next round.
            if st == "memory" and "updated_at" in item:
                cur = await conn.fetchrow(
                    "SELECT updated_at FROM memory WHERE id = $1 FOR UPDATE", sid)
                if cur is None or cur["updated_at"] != item["updated_at"]:
                    return {**log, "status": "stale", "_logged": True,
                            "reason": "memory changed or deleted during extraction",
                            "latency_ms": int((time.monotonic() - t0) * 1000)}
            n_e, n_r = await write_graph(conn, extracted, st, sid,
                                         _cached if embed is not None else None, s,
                                         chat_scope=item.get("chat_scope"), speaker=anchor)
            res = {**log, "status": "done", "reason": reason, "n_entities": n_e,
                   "n_relations": n_r, "latency_ms": int((time.monotonic() - t0) * 1000)}
            await _write_log(conn, item, res)
    return {**res, "_logged": True}


async def _write_log(conn, item: dict, res: dict) -> None:
    await conn.execute(
        _LOG_UPSERT, item["type"], item["id"], res.get("layer"), res.get("session_id"),
        res["status"], (res.get("reason") or "")[:500], res.get("model"),
        res.get("n_entities", 0), res.get("n_relations", 0), res.get("latency_ms"),
    )


async def write_log(item: dict, res: dict) -> None:
    async with get_connection() as conn:
        await _write_log(conn, item, res)


# ── memory_update (Riyo, 19 Nov 2026) - v1.23.08 ─────────────────────────

async def current_era() -> Optional[datetime]:
    return parse_era(await get_config("kg.extract_era_start", None))


def needs_reextract(old, content: str, category: str, era: Optional[datetime]) -> bool:
    """True when an update changes what the KG worker read from a memory of
    the era (content or category). Older memories are never re-extracted."""
    if old is None or era is None or old["created_at"] is None:
        return False
    created = old["created_at"]
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    if created < era:
        return False
    return ((old["content"] or "") != (content or "")
            or (old["category"] or "") != (category or ""))


async def reset_extraction(conn, memory_id: int) -> int:
    """Remove what the KG worker extracted from one memory, so it is
    extracted again. Run inside the caller's transaction."""
    return await reset_source(conn, "memory", memory_id)


async def reset_source(conn, source_type: str, source_id: int) -> int:
    """Remove what the KG worker extracted from one chunk (memory or
    message), so it is extracted again. Run inside the caller's transaction.

    Drops its kg_extract_log row and its LLM sources (rule links stay), the
    relations left with no source, and the entities those touched that are
    left with no relation (reference types kept). A relation kept by another
    source points source_memory_id at a living memory source, or NULL.
    Returns the number of sources removed.
    """
    assert source_type in ("memory", "message")
    await conn.execute(
        "DELETE FROM kg_extract_log WHERE source_type = $1 AND source_id = $2",
        source_type, source_id)
    rows = await conn.fetch(
        "DELETE FROM kg_relation_sources WHERE source_type = $1 AND source_id = $2 "
        "AND origin = 'llm' RETURNING relation_id", source_type, source_id)
    rels = sorted({r["relation_id"] for r in rows})
    if not rels:
        return 0
    ends = await conn.fetch(
        "DELETE FROM kg_relations r WHERE r.id = ANY($1::int[]) "
        "AND NOT EXISTS (SELECT 1 FROM kg_relation_sources s WHERE s.relation_id = r.id) "
        "RETURNING r.subject_id, r.object_id", rels)
    if source_type == "memory":
        await conn.execute(
            "UPDATE kg_relations r SET source_memory_id = ("
            " SELECT max(s.source_id) FROM kg_relation_sources s JOIN memory m ON m.id = s.source_id"
            " WHERE s.relation_id = r.id AND s.source_type = 'memory') "
            "WHERE r.id = ANY($1::int[]) AND r.source_memory_id = $2 "
            "AND NOT EXISTS (SELECT 1 FROM kg_relation_sources s WHERE s.relation_id = r.id "
            "AND s.source_type = 'memory' AND s.source_id = $2)", rels, source_id)
    ents = sorted({e for r in ends for e in (r["subject_id"], r["object_id"]) if e})
    if ents:
        await conn.execute(
            "DELETE FROM kg_entities e WHERE e.id = ANY($1::int[]) "
            "AND COALESCE(e.entity_type, '') <> ALL($2::text[] || kg_protected_types()) "
            "AND NOT EXISTS (SELECT 1 FROM kg_relations r "
            "WHERE r.subject_id = e.id OR r.object_id = e.id)", ents, reference_types())
    return len(rows)


async def split_bad_merges(conn) -> dict:
    """Drop aliases an embedding match added across different numbers
    (v1.23.18, review #10): "v1.23.02" holding "v1.23.06", "Migrasi 44"
    holding "Migrasi 45". Later mentions of those names resolve to their own
    entity (same_numbers).

    No chunk is extracted again (Riyo's decision #57758): relations already
    attached stay as they are. Run inside the caller's transaction.
    """
    n = 0
    for r in await conn.fetch(
            "SELECT id, name, norm_name, aliases FROM kg_entities "
            "WHERE cardinality(aliases) > 0"):
        base = r["norm_name"] or normalize_name(r["name"])
        keep = [x for x in r["aliases"] if same_numbers(normalize_name(x), base)]
        if len(keep) != len(r["aliases"]):
            await conn.execute("UPDATE kg_entities SET aliases = $2::text[], updated_at = now() "
                               "WHERE id = $1", r["id"], keep)
            n += 1
    return {"entities": n}


async def backfill_norm_names(batch: int = 2000) -> int:
    """Fill kg_entities.norm_name of old entities (reference types excluded)."""
    done = 0
    while True:
        async with get_connection() as conn:
            rows = await conn.fetch(
                "SELECT id, name, entity_type FROM kg_entities WHERE norm_name IS NULL "
                "AND entity_type <> ALL($1::text[]) ORDER BY id LIMIT $2",
                await loaded_reference_types(conn), batch)
            if not rows:
                return done
            await conn.execute(
                "UPDATE kg_entities k SET norm_name = v.n "
                "FROM unnest($1::int[], $2::text[]) AS v(id, n) WHERE k.id = v.id",
                [r["id"] for r in rows],
                [entity_norm(r["name"], r["entity_type"]) for r in rows])
        done += len(rows)
        await asyncio.sleep(0.2)


# ── Monthly prune (Riyo, 18 Nov 2026) - v1.23.05 ──────────────────────────
# The delete triggers (migration 56) clean the graph of a deleted memory or
# message at once. What they can miss - a prune that failed (WARNING, the
# delete went through) or a message deleted while it was being extracted -
# is cleaned here: once every PRUNE_EVERY, the last run kept in config
# kg.prune_last_run so a restart does not run it again. A failed run is
# retried an hour later and not recorded.

PRUNE_EVERY = timedelta(days=30)
PRUNE_RETRY_SECONDS = 3600
PRUNE_KEY = "kg.prune_last_run"
_PRUNE_DESC = ("Last monthly KG prune by the KG worker (ISO, UTC): graph sources whose memory or "
               "chat message is gone are removed every 30 days. Set by the worker; delete the key "
               "to run it again on the next round.")
_prune_retry_at = 0.0


async def maybe_prune(now: Optional[datetime] = None) -> Optional[dict]:
    """Prune orphan graph sources when the last run is PRUNE_EVERY old.

    Returns {source type: ids pruned} when it ran, None when not due or
    failed. Never raises (except cancellation). Checks the config at most
    once an hour per process.
    """
    global _prune_retry_at
    if time.monotonic() < _prune_retry_at:
        return None
    now = now or datetime.now(timezone.utc)
    try:
        last = parse_era(await get_config(PRUNE_KEY, None))
        if last is not None and now - last < PRUNE_EVERY:
            _prune_retry_at = time.monotonic() + PRUNE_RETRY_SECONDS
            return None
        from ..db.kg_prune_ddl import prune_orphan_sources
        async with get_connection() as conn:
            res = await prune_orphan_sources(conn)
        await set_config(PRUNE_KEY, now.isoformat(timespec="seconds"), _PRUNE_DESC)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        _prune_retry_at = time.monotonic() + PRUNE_RETRY_SECONDS
        logger.warning(f"KG prune failed, retried in an hour: {e}")
        return None
    _prune_retry_at = time.monotonic() + PRUNE_RETRY_SECONDS
    logger.info(f"KG prune: {res.get('memory', 0)} memories and {res.get('message', 0)} "
                f"messages that are gone removed from the graph")
    return res


class ProviderDown(Exception):
    """The extraction model is unreachable (timeout, 429, 5xx, connection)
    or rejects the credentials (v1.23.25). The chunk is kept: no log row, no
    attempt used (v1.23.13). kind: "timeout", "down" or "auth"."""

    def __init__(self, msg: str = "", kind: str = "down"):
        super().__init__(msg)
        self.kind = kind


# Rounds the same chunk may hit ProviderDown before it counts as an attempt
# anyway (a chunk that always breaks the provider must not stall the worker).
PROVIDER_DOWN_STRIKES = 6
PROVIDER_DOWN_MAX_WAIT = 1800
# v1.23.16: a "model unavailable" failure costs the chunk an attempt only
# when the model answered another chunk after this one first failed (the
# chunk itself is the problem, e.g. too slow for a local model), or after
# PROVIDER_DOWN_STRIKES failures spread over at least this long (a daily
# quota resets within it). A plain outage never costs attempts.
PROVIDER_DOWN_GIVE_UP = 24 * 3600
# v1.23.25 (review v1.23.16-19 #7 partial): only a timeout points at the
# chunk (too slow for the model), and only after it timed out this many
# times while the model answered other chunks. A 429, 5xx or connection
# error says nothing about the chunk - before, one answered chunk in a rate
# limit (or an Ollama shared with chat) cost every failing chunk an attempt.
CHUNK_FAULT_STRIKES = 2


def spends_attempt(kind: str, first: float, strikes: int, last_ok: float, now: float) -> bool:
    """Whether this "model unavailable" failure costs the chunk an attempt.
    Credentials rejected ("auth") do not, unless the same chunk keeps
    getting it while other chunks are answered (v1.23.30)."""
    if kind in ("timeout", "auth") and last_ok > first and strikes >= CHUNK_FAULT_STRIKES:
        # v1.23.30: an "auth" error on this chunk while the model answers
        # others is not about the credentials (e.g. an error text that only
        # mentions 401 / forbidden): the chunk is at fault.
        return True
    if kind == "auth":
        return False
    return strikes >= PROVIDER_DOWN_STRIKES and now - first >= PROVIDER_DOWN_GIVE_UP


_AUTH_TEXT = re.compile(
    r"\b(401|403)\b|unauthori[sz]ed|forbidden|authentication_error|permission_error"
    r"|invalid api key|invalid x-api-key|incorrect api key|api key not valid"
    r"|token expired or invalid|auth error")


def auth_failure(err: BaseException) -> bool:
    """The provider rejects the credentials (401/403, expired OAuth)."""
    from ..llm.provider import LLMAuthError
    if isinstance(err, LLMAuthError):
        return True
    status = getattr(err, "status_code", None) or getattr(
        getattr(err, "response", None), "status_code", None)
    if isinstance(status, int):
        return status in (401, 403)
    return bool(_AUTH_TEXT.search(str(err).lower()))


_TIMEOUT_TEXT = re.compile(r"readtimeout|writetimeout|timed out|timeout\b")


def down_kind(err: BaseException) -> Optional[str]:
    """"auth", "timeout", "down" (429 / 5xx / connection) or None (an error
    of the chunk itself, which costs an attempt as before)."""
    if auth_failure(err):
        return "auth"
    if not provider_down(err):
        return None
    try:
        import httpx
        if isinstance(err, (httpx.ReadTimeout, httpx.WriteTimeout)):
            return "timeout"
        if isinstance(err, httpx.TimeoutException):
            return "down"       # connect / pool timeout: unreachable
    except ImportError:
        pass
    if isinstance(err, (asyncio.TimeoutError, TimeoutError)):
        return "timeout"
    text = str(err).lower()
    if "connecttimeout" in text or "pooltimeout" in text:
        return "down"
    return "timeout" if _TIMEOUT_TEXT.search(text) else "down"


def provider_down(err: BaseException) -> bool:
    from ..embed_health import is_soft_failure
    if is_soft_failure(err) or isinstance(err, (ConnectionError, OSError)):
        return True
    try:
        import httpx
        if isinstance(err, httpx.TransportError):
            return True
    except ImportError:
        pass
    status = getattr(err, "status_code", None) or getattr(
        getattr(err, "response", None), "status_code", None)
    if isinstance(status, int):
        return status >= 500
    text = str(err).lower()
    if (re.search(r"\b(500|502|503|504|529)\b", text)
            or "overloaded" in text or "unavailable" in text):
        return True
    # Syne's drivers (anthropic / openai / codex) end their own retries with
    # a RuntimeError that has no status code, e.g. "Anthropic stream failed
    # after 3 attempts: ConnectError" (v1.23.16).
    return bool(_DRIVER_DOWN.search(text))


_DRIVER_DOWN = re.compile(
    r"stream failed after|transient error after|api failed after"
    r"|connecterror|connecttimeout|readtimeout|writetimeout|pooltimeout|readerror"
    r"|remoteprotocolerror|timed out|connection (?:refused|reset|closed|error)")


async def _nap(seconds: float) -> None:
    """Sleep up to ``seconds``; wake early when /restore starts or
    kg.extract_enabled turns false (v1.23.16: a 30-minute outage wait used
    to ignore both)."""
    end = time.monotonic() + seconds
    while True:
        left = end - time.monotonic()
        if left <= 0:
            return
        await asyncio.sleep(min(30.0, left))
        if _maint.active():
            return
        try:
            v = await get_config("kg.extract_enabled", True)
        except Exception:
            continue
        if v is False or str(v).strip().lower() in ("false", "0", "no", "off", ""):
            return


async def prepare_embeddings(extracted: dict, embed: Optional[Embedder],
                             chat_scope: Optional[str] = None,
                             known: frozenset = frozenset(),
                             groups: Optional[dict] = None) -> dict:
    """{entity name: vector} for names write_graph may need to embed.

    Done before the write transaction opens (v1.23.13): with embedding
    retries the transaction stayed open for minutes holding entity and
    relation locks. Names that resolve without a vector (a reference item,
    a known norm_name of the same type AND scope) are not embedded. v1.23.16:
    the scope was missing, so a person scoped to a group never got a vector
    when a shared namesake existed.
    """
    if embed is None or not extracted.get("entities"):
        return {}
    need: list = []
    async with get_connection() as conn:
        for e in extracted["entities"]:
            name = e["name"]
            if name in need:
                continue
            if e["type"] != "person" and re.search(r"\d", name or ""):
                try:
                    if await resolve_ref_span(conn, name) or await resolve_ref(conn, name):
                        continue
                except Exception:
                    pass
            scope = person_scope(name, e["type"], chat_scope, known)
            if e["type"] == "person" and scope is None and groups:
                key = person_key(entity_norm(name, "person"), groups)
                if key and (getattr(key, "canon", None) or await person_entity(conn, key)):
                    continue
            hit = await conn.fetchval(
                "SELECT 1 FROM kg_entities WHERE norm_name = $1 "
                "AND entity_type <> ALL($2::text[] || kg_protected_types()) AND entity_type = $3 "
                "AND scope IS NOT DISTINCT FROM $4 LIMIT 1",
                entity_norm(name, e["type"]), reference_types(), e["type"], scope)
            if not hit:
                need.append(name)
    vecs: dict = {}
    for name in need:
        try:
            vec = await embed(name)
        except asyncio.CancelledError:
            raise
        except Exception as ex:
            logger.debug(f"KG entity name not embedded ({name!r}): {ex}")
            continue
        if vec:
            vecs[name] = vec
    return vecs


async def advance_floor(conn, floor: int, era: datetime, s: dict) -> int:
    """New message floor: every candidate row at or below it is final.

    The queue scan starts above the floor; before v1.23.13 it stayed at the
    era start and every round rescanned all rows since. Rows of the last
    five minutes are never passed (a row may commit after a higher id).
    Only messages: a memory row is extracted again after memory_update.
    """
    skip_sched = ("AND coalesce(se.platform_chat_id, '') NOT LIKE 'scheduled:%' "
                  if s["kg.extract_skip_scheduled"] else "")
    first = await conn.fetchval(
        "SELECT x.id FROM messages x LEFT JOIN sessions se ON se.id = x.session_id "
        "WHERE x.id > $1 AND x.created_at >= $2 AND x.role IN ('user', 'assistant') "
        "AND btrim(coalesce(x.content, '')) <> '' " + skip_sched +
        "AND NOT EXISTS (SELECT 1 FROM kg_extract_log l WHERE l.source_type = 'message' "
        "AND l.source_id = x.id AND (l.status <> 'error' OR l.attempts >= $3)) "
        "ORDER BY x.id LIMIT 1",
        floor, era, s["kg.extract_max_attempts"])
    settled = int(await conn.fetchval(
        "SELECT coalesce(max(id), 0) FROM messages "
        "WHERE id > $1 AND created_at < now() - interval '5 minutes'", floor) or 0)
    new = settled if first is None else min(int(first) - 1, settled)
    return max(floor, new)


async def judge_fingerprint(model_key: str) -> Optional[str]:
    """Digest of the /models entry of kg.extract_model and of its API key
    (v1.23.37, review D: a key fixed in config was used only after a
    restart). None for the default model. The key itself is never kept."""
    if not model_key:
        return None
    import hashlib
    models = await get_config("provider.models", []) or []
    entry = next((m for m in models if isinstance(m, dict) and m.get("key") == model_key), None)
    if entry is None:
        return "missing"
    cred = entry.get("credential_key")
    secret = await get_config(cred, None) if cred else None
    raw = json.dumps(entry, sort_keys=True, default=str) + "\0" + str(secret or "")
    return hashlib.sha256(raw.encode()).hexdigest()


def judge_cache_key(model_key: str, default_provider, fingerprint: Optional[str] = None) -> tuple:
    """Rebuild the judge when this changes. An empty kg.extract_model
    follows the default provider, which /models replaces (v1.23.13); a
    picked model also when its entry or API key changes (v1.23.37)."""
    if model_key:
        return (model_key, fingerprint)
    return ("", default_provider, getattr(default_provider, "chat_model", None))


def _error_result(item: dict, judge, reason: str) -> dict:
    return {"status": "error", "reason": reason,
            "layer": 0 if item["type"] == "memory" else (1 if item.get("role") == "user" else 2),
            "session_id": item.get("session_id"), "model": getattr(judge, "label", "")}


# One KG worker per database (v1.23.15): a session advisory lock held on a
# dedicated pool connection. A second process (syne cli, repair --fix, a
# second service) stays idle instead of extracting the same chunks.
WORKER_LOCK_KEY = 7311603215


class GateClosed(Exception):
    """/restore started: the gated step did not run (or was cancelled)."""


async def gated(coro):
    """Run one DB step of the worker as a tracked task (v1.23.17).

    maintenance.begin() cancels it (its transaction rolls back) like a chat
    turn. Before, only process_one was tracked; write_log, maybe_prune,
    advance_floor and pending still wrote or read while a restore ran.
    No await between the active() check and track().
    """
    if _maint.active():
        coro.close()
        raise GateClosed()
    task = asyncio.create_task(coro)
    _maint.track(task)
    try:
        await asyncio.wait({task})
    except asyncio.CancelledError:
        task.cancel()
        raise
    finally:
        _maint.untrack(task)
    if task.cancelled():
        raise GateClosed()
    return task.result()


async def take_worker_lock():
    """The connection holding the worker lock, or None when it is taken."""
    from ..db.connection import get_pool
    pool = get_pool()
    conn = await pool.acquire()
    try:
        if await conn.fetchval("SELECT pg_try_advisory_lock($1::bigint)", WORKER_LOCK_KEY):
            return conn
    except asyncio.CancelledError:
        # v1.23.16: the connection went back to the pool on errors only; a
        # cancellation here leaked it and Pool.close() then hung at shutdown.
        # Releasing resets it (asyncpg unlocks advisory locks on reset).
        try:
            await pool.release(conn)
        except BaseException:
            pass
        raise
    except Exception as e:
        logger.debug(f"KG extract: worker lock not taken: {e}")
    await pool.release(conn)
    return None


async def drop_worker_lock(conn) -> None:
    if conn is None:
        return
    from ..db.connection import get_pool
    try:
        if not conn.is_closed():
            await conn.execute("SELECT pg_advisory_unlock($1::bigint)", WORKER_LOCK_KEY)
    except Exception:
        pass
    try:
        await get_pool().release(conn)
    except Exception:
        pass


def make_embedder(embed_provider_getter: Optional[Callable[[], object]]):
    """Embedder that asks `embed_provider_getter` for the provider on EVERY
    call (v1.23.29). The worker used to keep the provider object it got at
    start: after /embedding (reload_provider builds a new MemoryEngine) it
    went on embedding entity names with the old model until restart."""
    async def embed(text: str):
        p = embed_provider_getter() if embed_provider_getter else None
        if p is None:
            return None
        resp = await p.embed(text)
        return getattr(resp, "vector", None) or None
    return embed


async def run_worker(default_provider_getter: Callable[[], object],
                     embed_provider_getter: Optional[Callable[[], object]] = None) -> None:
    """Background loop. Never raises (except cancellation)."""
    from ..judge_model import build_judge

    embed = make_embedder(embed_provider_getter)

    try:
        n = await backfill_norm_names()
        if n:
            logger.info(f"KG extract: normalised names of {n} existing entities")
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.warning(f"KG extract: name normalisation backfill failed: {e}")

    floors: dict = {}
    floors_key = None
    judge, judge_key = None, None
    # (type, id) -> (monotonic time of first "model unavailable", strikes)
    down_wait, suspects, last_ok = 0, {}, 0.0
    auth_logged = False
    lock_conn, lock_idle_logged = None, False
    try:
        while True:
            try:
                if _maint.active():
                    await asyncio.sleep(5)
                    continue
                if lock_conn is None or lock_conn.is_closed():
                    await drop_worker_lock(lock_conn)
                    lock_conn = await take_worker_lock()
                    if lock_conn is None:
                        if not lock_idle_logged:
                            logger.info("KG extract: another Syne process runs the KG worker; "
                                        "this one stays idle")
                            lock_idle_logged = True
                        await asyncio.sleep(60)
                        continue
                    lock_idle_logged = False
                await gated(maybe_prune())
                await gated(maybe_notify_unlinked())
                s = await gated(load_settings())
                era = s["kg.extract_era_start"]
                if not s["kg.extract_enabled"] or era is None:
                    await asyncio.sleep(s["kg.extract_interval"])
                    continue
                # Settings that decide what is final restart the floors.
                fkey = (era, s["kg.extract_max_attempts"], s["kg.extract_skip_scheduled"])
                if floors_key != fkey:
                    async def _floors():
                        async with get_connection() as conn:
                            return {"memory": await era_floor(conn, "memory", era),
                                    "messages": await era_floor(conn, "messages", era)}
                    floors = await gated(_floors())
                    floors_key = fkey

                async def _queue():
                    async with get_connection() as conn:
                        fl = await advance_floor(conn, floors["messages"], era, s)
                        got = await pending(conn, dict(floors, messages=fl), era, s,
                                            extra=min(len(suspects), MAX_SUSPECT_EXTRA))
                        known = await known_people(conn) if got else frozenset()
                        groups = await person_groups(conn, fresh=True) if got else {}
                        if got:
                            await sync_account_links(conn, groups)
                        return fl, got, known, groups
                floors["messages"], items, known, groups = await gated(_queue())
                if items:
                    s["_known_people"] = known
                    s["_person_groups"] = groups
                if not items:
                    await asyncio.sleep(s["kg.extract_interval"])
                    continue
                fp = await gated(judge_fingerprint(s["kg.extract_model"]))
                key = judge_cache_key(s["kg.extract_model"], default_provider_getter(), fp)
                if judge is None or judge_key != key:
                    judge = await build_judge(
                        s["kg.extract_model"], default_provider=default_provider_getter(),
                        get_config=get_config, who="KG extract")
                    judge_key = key
                    if judge is None:
                        logger.warning("KG extract: no usable model (kg.extract_model); waiting")
                        await asyncio.sleep(max(60, s["kg.extract_interval"]))
                        continue
                # Chunks that failed as "model unavailable" go last: if another
                # chunk gets an answer first, the model is up. v1.23.35: sorted
                # before the batch is cut.
                items = order_batch(items, suspects, s["kg.extract_batch"])
                round_ok = False
                for item in items:
                    if _maint.active():
                        break
                    # Tracked like a chat turn (v1.23.13): maintenance.begin()
                    # cancels this chunk - its transaction rolls back - and the
                    # worker waits at the gate. No await between check and track.
                    task = asyncio.create_task(process_one(item, judge, embed, s))
                    _maint.track(task)
                    try:
                        await asyncio.wait({task})
                    except asyncio.CancelledError:
                        task.cancel()
                        raise
                    finally:
                        _maint.untrack(task)
                    if task.cancelled():
                        break
                    try:
                        res = task.result()
                    except ProviderDown as e:
                        this = (item["type"], item["id"])
                        now = time.monotonic()
                        first, strikes = suspects.get(this, (now, 0))
                        strikes += 1
                        kind = getattr(e, "kind", "down")
                        if spends_attempt(kind, first, strikes, last_ok, now):
                            # The chunk times out while the model answers
                            # others (or it has failed for a day): it costs
                            # an attempt and waits its normal error backoff.
                            suspects.pop(this, None)
                            res = _error_result(item, judge, f"model unavailable: {e}")
                            logger.warning(f"KG extract {item['type']} {item['id']} failed: {res['reason'][:200]}")
                        elif round_ok:
                            # v1.23.35: another chunk of this round was just
                            # answered, so the model is up: skip this one
                            # without a nap; it stays a suspect and goes last.
                            suspects[this] = (first, strikes)
                            logger.info(f"KG extract {item['type']} {item['id']}: model unavailable "
                                        f"for this chunk only ({str(e)[:120]}); skipped this round")
                            continue
                        else:
                            # v1.23.30: auth failures too - the chunk goes
                            # last, so an error that is really about the chunk
                            # cannot stall the whole queue.
                            suspects[this] = (first, strikes)
                            down_wait = min(max(60, down_wait * 2), PROVIDER_DOWN_MAX_WAIT)
                            if kind == "auth":
                                # v1.23.37: built again next round, so fixed
                                # credentials are read without a restart.
                                judge, judge_key = None, None
                                msg = (f"KG extract: the extraction model rejects the credentials "
                                       f"({str(e)[:200]}); extraction paused, no chunk loses an "
                                       f"attempt. Fix the key or OAuth of kg.extract_model "
                                       f"(or the default model). Trying again in {down_wait}s")
                                if auth_logged:
                                    logger.warning(msg)
                                else:
                                    logger.error(msg)
                                    auth_logged = True
                            else:
                                logger.warning(f"KG extract: model unavailable ({str(e)[:200]}); "
                                               f"chunks kept, trying again in {down_wait}s")
                            await _nap(down_wait)
                            break
                    except Exception as e:
                        res = _error_result(item, judge, f"{type(e).__name__}: {e}")
                        logger.warning(f"KG extract {item['type']} {item['id']} failed: {res['reason'][:200]}")
                    else:
                        down_wait = 0
                        auth_logged = False
                        suspects.pop((item["type"], item["id"]), None)
                        if res.get("status") in ("done", "stale"):
                            last_ok = time.monotonic()
                            round_ok = True
                    if not res.get("_logged"):
                        await gated(write_log(item, res))
                    if res["status"] == "stale":
                        logger.info(f"KG extract memory {item['id']}: changed during extraction, "
                                    "extracted again next round")
                    if res["status"] == "done":
                        logger.info(
                            f"KG extract {item['type']} {item['id']}: {res['n_entities']} entities, "
                            f"{res['n_relations']} relations ({res['latency_ms']} ms)")
            except asyncio.CancelledError:
                raise
            except GateClosed:
                continue        # the top of the loop waits for the gate
            except Exception as e:
                logger.warning(f"KG extract round failed: {e}")
                await asyncio.sleep(60)
    finally:
        await drop_worker_lock(lock_conn)
