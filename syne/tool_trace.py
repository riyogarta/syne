"""Tool trace for the rule checker (Riyo, 30 Nov 2026).

The rule checker used to see only the draft, the user message, a yes/no
"a tool ran" flag and the time block. Rules about HOW an answer was built
(search every collection first, cite only what a search returned, do not
claim an action that did not run) could not be judged. This module keeps a
compact record of every tool call in the turn and renders it for the
checker. The checker is still a model; nothing here decides a verdict.

Per call: tool name, status, result count, the agent's own arguments that
matter (query, categories, URL host) and a few source labels. Status:

- ok      ran and returned something
- empty   ran, 0 results
- error   failed, refused or blocked: nothing was done
- held    waiting for the user's approval (consent gate or queued): NOT run
- skipped not run (tool loop detected)

External text is reduced to hostnames, and every field is flattened to one
short line, so a search result cannot carry instructions to the checker.

Limits: MAX_CALLS calls and MAX_CHARS characters. Retrieval calls
(RETRIEVAL) are kept first; the rest is summarised as "N more calls".
Size per turn goes to turn_stats["tool_trace"].

Times (v1.24.90): a call that ran also carries the timestamps printed in its
own output (log lines, `date`). The checker sees only those whose hour:minute
appears in the draft, so a time the draft read from a tool is not flagged as
unverified.

v1.25.01: a UTC timestamp (+00:00, Z, UTC) is also listed in the server's
local zone, and a bare clock (date '+%H:%M:%S') gets today's local date.

v1.25.65: a clock with hour and minute only (13:57, e.g. read from a chat
screenshot) is listed as "13:57 (time only, no date printed)".

Errors and cited links (v1.25.68, Riyo 31 Dec 2026): the checker saw only
"[error]" and three hostnames per search, so a reply that quoted a refusal of
the chess ability, or cited the fourth link of a search, was failed as
unverified and failed again after every rewrite. Now:

- a failed call of a tool whose output is Syne's own (not ERROR_TEXT_EXTERNAL:
  web pages, files, shell output) carries its error text, one short line;
- a link the draft cites that a web_search of this turn returned, or that a
  fetch_url opened, is listed as "cited:". Only links the draft also writes
  travel, so the list stays short and no other result text goes along.

Dates (v1.25.09): a call that ran also carries the calendar dates printed in
its output in any common form (2026-12-04, 04 Dec 2026, 4 Desember 2026,
Dec 4, 2026). The checker sees those the draft also writes, without the
hour:minute condition of times, so a date read from a page is not flagged.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urlparse

MAX_CALLS = 30
MAX_CHARS = 2500
MAX_ERROR_CHARS = 240
MAX_CITED = 10
# Tools whose output (and so their error text) may be written by others:
# web pages, uploaded files, command output. Their error text never travels.
ERROR_TEXT_EXTERNAL = frozenset({
    "web_search", "fetch_url", "website_screenshot", "image_analysis",
    "file_read", "pdf", "office", "shell", "exec", "read_source",
})
_URL = re.compile(r"https?://[^\s<>\"'`\])]+")
MAX_SOURCES = 3
MAX_HIT_TIMES = 5
RETRIEVAL = ("memory_search", "history_search", "web_search", "fetch_url")
MAX_TOOL_TIMES = 5
# v1.25.05: times the draft quotes to the second always travel, up to this.
MAX_EXACT_TIMES = 20
MAX_TIME_CANDIDATES = 200

_CONSENT_MARK = "[[CONSENT_BUTTONS:hash="
_PENDING_BLOCK = "\u26d4 BLOCKED: a prior action is still pending"
_ERROR_PREFIXES = ("Error", "\u26d4", "Cancelled")
_MEM_HIT = re.compile(r"^- \[id=\d+\] \[([^\]]+)\](?: \[[^\]]*\])? (.*)$")
_WEB_HIT = re.compile(r"^\d+\. \*\*")
_WEB_URL = re.compile(r"^\s+(https?://\S+)")
_EXIT = re.compile(r"exit_code:\s*(\d+)")
_ISO_TIME = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})[ T](\d{2}):(\d{2})(?::(\d{2}))?(?!\d)")
_DATE_TIME = re.compile(
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) "
    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) +(\d{1,2}) "
    r"(\d{2}):(\d{2}):(\d{2}) (?:([A-Za-z][A-Za-z0-9+-]{0,5}) )?(\d{4})\b")
_MONTHS = {m: i for i, m in enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}
_UTC_SUFFIX = re.compile(r"(?:[.,]\d+)?(?:\+00(?::?00)?|Z|\s?UTC)(?![\w+-])")
_BARE_TIME = re.compile(
    r"(?<![\d:.,-])([01]\d|2[0-3]):([0-5]\d):([0-5]\d)(?:[.,]\d+)?(?![\d:])")
# v1.25.65 (Riyo, 30 Dec 2026): a clock with hour and minute only (13:57),
# as image_analysis prints the times read from a chat screenshot. Before, such
# a time never reached the checker and DATE_VERIFY failed the reply.
_BARE_HM = re.compile(r"(?<![\d:.,-])([01]\d|2[0-3]):([0-5]\d)(?![\d:])")
HM_ONLY_LABEL = "(time only, no date printed)"
_HM_ONLY = re.compile(r"^\d{2}:\d{2} ")
_DRAFT_HM = re.compile(r"(?<!\d)([01]?\d|2[0-3])[:.]([0-5]\d)(?!\d)")
_DRAFT_HMS = re.compile(
    r"(?<!\d)([01]?\d|2[0-3])[:.]([0-5]\d)[:.]([0-5]\d)(?!\d)")

# v1.25.09: calendar dates without a time (English and Indonesian month names).
MAX_TOOL_DATES = 5
MAX_DATE_CANDIDATES = 200
_MONTH_NAMES = {
    "jan": 1, "january": 1, "januari": 1,
    "feb": 2, "february": 2, "februari": 2,
    "mar": 3, "march": 3, "maret": 3,
    "apr": 4, "april": 4,
    "may": 5, "mei": 5,
    "jun": 6, "june": 6, "juni": 6,
    "jul": 7, "july": 7, "juli": 7,
    "aug": 8, "august": 8, "agu": 8, "agt": 8, "agustus": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "okt": 10, "oktober": 10,
    "nov": 11, "november": 11, "nop": 11, "nopember": 11,
    "dec": 12, "december": 12, "des": 12, "desember": 12,
}
_MON_RE = "|".join(sorted(_MONTH_NAMES, key=len, reverse=True))
_ISO_DATE = re.compile(r"(?<![\d-])(\d{4})-(\d{2})-(\d{2})(?![\d-])")
_DMY = re.compile(r"(?<!\d)(\d{1,2})\.? (" + _MON_RE + r")\.?,? (\d{4})(?!\d)",
                  re.IGNORECASE)
_MDY = re.compile(r"\b(" + _MON_RE + r")\.? (\d{1,2}),? (\d{4})(?!\d)",
                  re.IGNORECASE)


def _dates(text) -> list:
    """Calendar dates written in text (v1.25.09) as 'YYYY-MM-DD': ISO,
    '04 Dec 2026', '4 Desember 2026', 'Dec 4, 2026'. Distinct, valid dates
    only, at most MAX_DATE_CANDIDATES. Digits only reach the checker."""
    seen: dict = {}

    def add(y, mo, d) -> bool:
        try:
            seen.setdefault(datetime(int(y), int(mo), int(d)).strftime("%Y-%m-%d"), None)
        except ValueError:
            pass
        return len(seen) >= MAX_DATE_CANDIDATES

    s = str(text or "")
    for m in _ISO_DATE.finditer(s):
        if add(*m.groups()):
            return list(seen)
    for m in _DMY.finditer(s):
        d, mon, y = m.groups()
        if add(y, _MONTH_NAMES[mon.lower()], d):
            return list(seen)
    for m in _MDY.finditer(s):
        mon, d, y = m.groups()
        if add(y, _MONTH_NAMES[mon.lower()], d):
            return list(seen)
    return list(seen)


def _clean(value, limit: int) -> str:
    s = re.sub(r"[`<>\r\n\t]+", " ", str(value or ""))
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= limit else s[: limit - 1] + "..."


def _host(url) -> str:
    try:
        return _clean(urlparse(str(url)).hostname or "", 60)
    except Exception:
        return ""


def _hit_times(hits) -> list:
    """created_at of history_search hits as 'YYYY-MM-DD HH:MM UTC' (v1.24.84),
    distinct, at most MAX_HIT_TIMES. The rule checker judges a date the
    draft took from the chat log against these; without them DATE_VERIFY
    failed every such draft. Unreadable values are skipped."""
    out: list = []
    for h in hits if isinstance(hits, list) else []:
        raw = h.get("created_at") if isinstance(h, dict) else None
        if not raw:
            continue
        try:
            dt = datetime.fromisoformat(str(raw))
        except (TypeError, ValueError):
            continue
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
        s = dt.strftime("%Y-%m-%d %H:%M UTC")
        if s not in out:
            out.append(s)
        if len(out) >= MAX_HIT_TIMES:
            break
    return out


def _tool_times(text: str) -> list:
    """Timestamps printed in a tool's output (v1.24.90), as written: server
    local time, with the zone label when `date` prints one. Distinct, valid
    clock only, at most MAX_TIME_CANDIDATES. Digits and a short zone label
    only, so nothing from the output reaches the checker as instructions."""
    seen: dict = {}
    spans: list = []

    def add(s) -> bool:
        seen.setdefault(s, None)
        return len(seen) >= MAX_TIME_CANDIDATES

    for m in _ISO_TIME.finditer(text):
        spans.append(m.span())
        day, hh, mi, ss = m.groups()
        if int(hh) > 23 or int(mi) > 59 or (ss and int(ss) > 59):
            continue
        if add(f"{day} {hh}:{mi}" + (f":{ss}" if ss else "")):
            return list(seen)
        if _UTC_SUFFIX.match(text, m.end()):
            try:
                dt = datetime.strptime(f"{day} {hh}:{mi}:{ss or '00'}",
                                       "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if add(_local(dt)):
                return list(seen)
    for m in _DATE_TIME.finditer(text):
        spans.append(m.span())
        mon, day, hh, mi, ss, tz, year = m.groups()
        if int(hh) > 23 or int(mi) > 59 or int(ss) > 59:
            continue
        s = f"{year}-{_MONTHS[mon]:02d}-{int(day):02d} {hh}:{mi}:{ss}"
        if add(s + (f" {tz}" if tz else "")):
            return list(seen)
    now = datetime.now().astimezone()
    label = now.strftime("%Z").strip()
    for m in _BARE_TIME.finditer(text):
        if any(a <= m.start() < b for a, b in spans):
            continue
        spans.append(m.span())
        hh, mi, ss = m.groups()
        if add(f"{now:%Y-%m-%d} {hh}:{mi}:{ss}" + (f" {label}" if label else "")):
            return list(seen)
    for m in _BARE_HM.finditer(text):
        if any(a <= m.start() < b for a, b in spans):
            continue
        if add(f"{m.group(1)}:{m.group(2)} {HM_ONLY_LABEL}"):
            break
    return list(seen)


def _hm_key(t: str) -> str:
    """'HH:MM' of a times entry, dated or hour-and-minute only."""
    return t[:5] if _HM_ONLY.match(t) else t[11:16]


def _local(dt: datetime) -> str:
    """An aware datetime in the server's local zone, 'YYYY-MM-DD HH:MM:SS ZONE'."""
    loc = dt.astimezone()
    label = loc.strftime("%Z").strip() or loc.strftime("UTC%z")
    return loc.strftime("%Y-%m-%d %H:%M:%S") + f" {label}"


def _draft_hms(draft) -> frozenset:
    """Every HH:MM written in the draft (00:55 or 00.55), as 'HH:MM'."""
    return frozenset(f"{int(h):02d}:{m}"
                     for h, m in _DRAFT_HM.findall(str(draft or "")))


def _draft_hmss(draft) -> frozenset:
    """Every HH:MM:SS written in the draft (14:36:05 or 14.36.05)."""
    return frozenset(f"{int(h):02d}:{m}:{sec}"
                     for h, m, sec in _DRAFT_HMS.findall(str(draft or "")))


def _url_key(url) -> str:
    """A link without scheme, www., fragment and trailing slash or dot, so
    the same page matches however it is written."""
    u = str(url or "").strip().rstrip(".,;:!?")
    u = re.sub(r"^https?://", "", u, flags=re.I)
    u = re.sub(r"^www\.", "", u, flags=re.I)
    u = u.split("#", 1)[0].rstrip("/")
    return u.lower()


def _draft_urls(draft) -> frozenset:
    return frozenset(k for k in (_url_key(u) for u in _URL.findall(str(draft or ""))) if k)


def _args_text(name: str, args: dict) -> str:
    args = args if isinstance(args, dict) else {}
    if name == "memory_search":
        cats = args.get("categories") or []
        if isinstance(cats, str):
            cats = [cats]
        cat = ",".join(_clean(c, 30) for c in cats) if cats else "(all)"
        return f'categories={cat} query="{_clean(args.get("query"), 60)}"'
    if name == "history_search":
        return f'query="{_clean(args.get("query"), 60)}"'
    if name == "web_search":
        return f'query="{_clean(args.get("query"), 60)}"'
    if name == "fetch_url":
        return f"host={_host(args.get('url'))}"
    if name == "update_config":
        # v1.25.07 (Riyo, 22 Dec 2026): action and key only, never the value.
        # Without them a plain read looked like a change to the checker, which
        # failed a reply under ONE_CONFIRM for an action=get call.
        out = f"action={_clean(args.get('action'), 10)}"
        if args.get("key"):
            out += f" key={_clean(args.get('key'), 60)}"
        return out
    return ""


def entry(name: str, args: Optional[dict], content, ok: bool = True,
          queued: bool = False) -> dict:
    """One trace entry from a finished (or held) call."""
    text = str(content or "")
    head = text.lstrip()
    count: Optional[int] = None
    sources: list = []
    urls: list = []

    if name == "memory_search":
        hits = [m for m in (_MEM_HIT.match(l) for l in text.splitlines()) if m]
        count = len(hits)
        sources = [f"{_clean(m.group(1), 20)}: {_clean(m.group(2), 50)}"
                   for m in hits[:MAX_SOURCES]]
    elif name == "web_search":
        if head.startswith("No results found"):
            count = 0
        else:
            lines = text.splitlines()
            count = sum(1 for l in lines if _WEB_HIT.match(l))
            hosts = []
            for l in lines:
                m = _WEB_URL.match(l)
                if m:
                    urls.append(m.group(1))
                if m and (h := _host(m.group(1))) and h not in hosts:
                    hosts.append(h)
            sources = hosts[:MAX_SOURCES]
    elif name == "history_search":
        try:
            data = json.loads(text)
            count = int(data.get("returned"))
            sources = _hit_times(data.get("hits"))
        except Exception:
            count = None
    elif name == "fetch_url":
        h = _host((args or {}).get("url"))
        sources = [h] if h else []
        if (args or {}).get("url"):
            urls = [str(args["url"])]

    if queued or _CONSENT_MARK in text or head.startswith(_PENDING_BLOCK):
        status = "held"
    elif head.startswith("Skipped: tool loop"):
        status = "skipped"
    elif not ok or head.startswith(_ERROR_PREFIXES):
        status = "error"
    elif name in ("shell", "exec") and (m := _EXIT.search(text)) and m.group(1) != "0":
        status = "error"
    elif count == 0 or not head or head.startswith("No relevant memories found"):
        status = "empty"
    else:
        status = "ok"
    error = ""
    if status == "error" and name not in ERROR_TEXT_EXTERNAL:
        error = _clean(text, MAX_ERROR_CHARS)
    if status in ("held", "skipped", "error"):
        count, sources, urls = None, [], []
    # history_search dates travel as hit times (sources); any other call
    # carries the timestamps printed in its own output, only when it ran.
    times = (_tool_times(text)
             if status == "ok" and name != "history_search" else [])
    dates = (_dates(text)
             if status == "ok" and name != "history_search" else [])

    return {"name": _clean(name, 40), "status": status, "count": count,
            "args": _args_text(name, args or {}), "sources": sources,
            "times": times, "dates": dates, "urls": urls, "error": error}


def record(conv, name: str, args, result, queued: bool = False) -> None:
    """Append one call to conv._tool_trace (a ToolResult or a plain string)."""
    trace = getattr(conv, "_tool_trace", None)
    if not isinstance(trace, list):
        return
    trace.append(entry(name, args, getattr(result, "content", result),
                       ok=getattr(result, "ok", True), queued=queued))


def _line(no: int, e: dict, hms=frozenset(), hmss=frozenset(),
          draft_dates=frozenset(), draft_urls=frozenset()) -> str:
    st = e["status"]
    if e.get("count") is not None:
        st += f", {e['count']} results"
    out = f"{no}. {e['name']} [{st}]"
    if e.get("args"):
        out += f" {e['args']}"
    if e.get("error"):
        out += f' error: "{e["error"]}"'
    if e.get("sources"):
        out += " sources: " + " | ".join(e["sources"])
    if draft_urls and e.get("urls"):
        cited, seen = [], set()
        for u in e["urls"]:
            k = _url_key(u)
            if k in draft_urls and k not in seen:
                seen.add(k)
                cited.append(_clean(re.sub(r"^https?://", "", str(u).strip(), flags=re.I), 120))
        if cited:
            out += " cited: " + " | ".join(cited[:MAX_CITED])
    if hms and e.get("times"):
        # v1.25.05 (Riyo, 22 Dec 2026): a time the draft quotes to the second
        # comes first and is never cut by the cap of same-minute times. Before,
        # the first 5 same-minute times in output order filled the list, so a
        # quoted time printed later never reached the checker (DATE_VERIFY
        # failed one reply 5 times on 14:36:05 and 14:36:56).
        exact = [t for t in e["times"]
                 if not _HM_ONLY.match(t) and t[11:19] in hmss][:MAX_EXACT_TIMES]
        near = [t for t in e["times"] if _hm_key(t) in hms and t not in exact]
        shown = exact + near[:max(0, MAX_TOOL_TIMES - len(exact))]
        if shown:
            out += " times: " + " | ".join(shown)
    if draft_dates and e.get("dates"):
        # v1.25.09: a date the draft also writes, with or without a time.
        days = [d for d in e["dates"] if d in draft_dates][:MAX_TOOL_DATES]
        if days:
            out += " dates: " + " | ".join(days)
    if e.get("at"):
        # v1.25.10: when a call of an earlier turn ran.
        out += f" at: {e['at']}"
    return out


def render(trace, draft: str = "") -> tuple[str, dict]:
    """(text for the checker, size stats). Empty trace -> ("", stats).

    draft (v1.24.90): a call's printed timestamps are shown only when their
    hour:minute also appears in the draft, so the list stays short."""
    trace = list(trace or [])
    by_status = dict(Counter(e.get("status", "?") for e in trace))
    if not trace:
        return "", {"calls": 0, "shown": 0, "chars": 0, "truncated": False,
                    "status": by_status}

    hms = _draft_hms(draft)
    hmss = _draft_hmss(draft)
    ddays = frozenset(_dates(draft))
    durls = _draft_urls(draft)
    lines = {i: _line(i + 1, e, hms, hmss, ddays, durls) for i, e in enumerate(trace)}
    order = ([i for i, e in enumerate(trace) if e["name"] in RETRIEVAL]
             + [i for i, e in enumerate(trace) if e["name"] not in RETRIEVAL])
    chosen, used = set(), 0
    for i in order:
        if len(chosen) >= MAX_CALLS:
            break
        cost = len(lines[i]) + 1
        if used + cost > MAX_CHARS:
            continue
        chosen.add(i)
        used += cost

    out = [lines[i] for i in sorted(chosen)]
    dropped = [trace[i]["name"] for i in range(len(trace)) if i not in chosen]
    if dropped:
        names = ", ".join(f"{n} x{c}" for n, c in Counter(dropped).most_common())
        out.append(f"... and {len(dropped)} more calls not shown: {_clean(names, 200)}")
    text = "\n".join(out)
    return text, {"calls": len(trace), "shown": len(chosen), "chars": len(text),
                  "truncated": bool(dropped), "status": by_status}


def note_stats(conv, stats: dict) -> None:
    """turn_stats["tool_trace"]: size of the last summary sent, the largest,
    and how many checker calls carried it. Never raises."""
    ts = getattr(conv, "_ts", None)
    if not isinstance(ts, dict):
        return
    try:
        prev = ts.get("tool_trace") or {}
        ts["tool_trace"] = {
            **stats,
            "checks": int(prev.get("checks", 0)) + 1,
            "chars_max": max(int(prev.get("chars_max", 0)), int(stats.get("chars", 0))),
        }
    except Exception:
        pass


# ── Earlier turns (v1.25.10, Riyo 23 Dec 2026) ─────────────────────────
# A source opened in an earlier turn of the same chat counts as checked for
# security.source_reuse_minutes (default 720 = 12 hours). The checker gets the
# compact line per call (name, status, args: URL host or query) plus when it
# ran; nothing read from the result text reaches it (no times, dates, hits). Values (price, rate, score,
# count, ...) still need a call this turn: that is told to the checker in
# rule_checker.EARLIER_TRACE_NOTE.
REUSE_MINUTES_DEFAULT = 720
REUSE_MINUTES_MAX = 10080
EARLIER_MAX_ROWS = 60


def reuse_minutes(value) -> int:
    """security.source_reuse_minutes as an int, clamped 0-REUSE_MINUTES_MAX.
    Unreadable -> the default. 0 = off."""
    try:
        n = int(float(str(value).strip().strip('"')))
    except Exception:
        return REUSE_MINUTES_DEFAULT
    return max(0, min(REUSE_MINUTES_MAX, n))


# conversation.CONSENT_APPROVED_PREFIX: an approved held call's row starts
# with this note; the real result follows its closing "]\n".
_APPROVED_PREFIX = "[Consent: the user pressed Yes on the confirmation button"
# How much of an earlier tool row is read: enough for the status line.
EARLIER_CONTENT_CHARS = 4000


def _strip_approved_note(content):
    """The result of an approved call without the consent note in front, so
    a failed approved action reads as error, not ok (review 28 Dec 2026)."""
    text = content if isinstance(content, str) else ("" if content is None else str(content))
    if text.startswith(_APPROVED_PREFIX):
        i = text.find("]\n")
        if i != -1:
            return text[i + 2:]
    return text


def unique_call_args(pairs) -> dict:
    """{call_id: args} from (call_id, args) pairs. An id seen twice is left
    out: providers that send no id get a made-up one shared by every call of
    that tool (call_fetch_url), and the last call's host would be shown for
    all of them (review 28 Dec 2026)."""
    out: dict = {}
    dup: set = set()
    for cid, args in pairs:
        if not cid:
            continue
        if cid in out:
            dup.add(cid)
            continue
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        out[cid] = args or {}
    for cid in dup:
        out.pop(cid, None)
    return out


def earlier_entries(tool_rows, call_args=None) -> list:
    """Trace entries for tool rows of earlier turns, oldest first.

    tool_rows: dicts with name, content, created_at (aware datetime), call_id.
    call_args: {call_id: args} taken from the assistant rows that made the
    calls (args may be a dict or a JSON string). Calls that did not run
    (error, held, skipped) are left out: they verified nothing."""
    call_args = call_args or {}
    floor = datetime.min.replace(tzinfo=timezone.utc)
    out = []
    for r in sorted(tool_rows or [], key=lambda r: r.get("created_at") or floor):
        name = str(r.get("name") or "").strip()
        if not name:
            continue
        args = call_args.get(r.get("call_id")) or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        e = entry(name, args, _strip_approved_note(r.get("content")))
        if e["status"] in ("held", "skipped", "error"):
            continue
        # Decision #63346 (Riyo, 23 Dec 2026): only name, URL/query, status
        # and when it ran. Nothing read from the result text goes along.
        e["sources"] = [] if name != "fetch_url" else e["sources"]
        e["urls"] = [] if name != "fetch_url" else e["urls"]   # fetch_url: its own URL argument
        e["times"], e["dates"] = [], []
        at = r.get("created_at")
        if isinstance(at, datetime):
            s = _local(at)
            e["at"] = s[:16] + s[19:]
        out.append(e)
    return out
