"""Conversation manager — session handling, message history, context building."""

import asyncio
import contextlib
from datetime import datetime, timedelta, timezone
import functools
import hashlib
import json
import logging
import time as _ts_time
from typing import Optional
import contextvars


try:
    # Python 3.9+
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

from .db.connection import get_connection
from .llm.provider import LLMProvider, ChatMessage, ChatResponse, UsageAccumulator, StreamCallbacks, LLMContextWindowError, LLMBadRequestError, EmbeddingUnavailableError
from .memory.engine import MemoryEngine
from . import maintenance as _maint
from .context import (
    ContextManager, estimate_messages_tokens, estimate_tokens,
    DEFAULT_CHARS_PER_TOKEN, NO_SOFT_TRIM_TOOLS,
)
from .boot import get_full_prompt
from .tools.registry import ToolRegistry, ToolResult
from .abilities import AbilityRegistry
import re as _re

# Tools/abilities that pull UNTRUSTED external content into the turn. When any
# of these runs mid-turn, the turn is tainted → the consent gate stops skipping
# for owner/family. Provenance defense: content fetched from web/file/image
# must never silently drive a destructive act. See _detect_untrusted (input
# side) and the taint-set after tool/ability dispatch (mid-turn side).
_UNTRUSTED_TOOLS = frozenset({
    "web_search", "fetch_url", "website_screenshot", "image_analysis",
    "file_read", "pdf", "office",
})

# Tools whose result may carry a "MEDIA: <path>" trailer that the channel
# uploads. Only these are trusted to name a file to send; a MEDIA: line in
# any other tool result (fetch_url page, file_read content, shell output) is
# untrusted text and must never become an attachment. Abilities attach via
# their structured `media` key, not text, and are handled separately.
_MEDIA_TOOLS = frozenset({"send_file", "memory_get_file"})


async def _judge_conversation(conv) -> str:
    """The earlier turns of a chat for the rule checker and the memory guard
    (v1.25.49), within security.judge_context_chars. '' when off or when the
    conversation has no message cache."""
    cache = getattr(conv, "_message_cache", None)
    if not cache:
        return ""
    from .db.models import get_config as _gc
    from .rule_checker import (JUDGE_CONTEXT_KEY, JUDGE_CONTEXT_DEFAULT,
                               clamp_context_chars, render_conversation)
    try:
        budget = clamp_context_chars(await _gc(JUDGE_CONTEXT_KEY, JUDGE_CONTEXT_DEFAULT))
    except Exception:
        budget = JUDGE_CONTEXT_DEFAULT
    try:
        return render_conversation(cache, budget)
    except Exception as e:
        logger.debug(f"Judge conversation not rendered: {e}")
        return ""


_NON_ANTHROPIC_GUARDRAILS = """

# Accuracy & Tool Discipline (CRITICAL — VIOLATIONS = WRONG ANSWERS)

## NEVER CLAIM ACTIONS YOU DID NOT PERFORM
- NEVER say "I saved", "I wrote", "I ran", "I executed", "I searched", "I stored" unless you ACTUALLY called the corresponding tool AND received a success response.
- If you did NOT call a tool, you did NOT perform the action. Period.
- Saying "done" without a tool call is LYING. The user will check and you will be caught.

## TOOL RESULTS ARE SACRED
- When a tool returns a result, report ONLY what the tool returned. Do not add, embellish, or supplement with information from your training data.
- If web_search returns 3 results, report those 3 results. Do not add a 4th from your imagination.
- If memory_search returns nothing, say "no memories found". Do not fabricate memories.
- If a tool fails, say it failed. Do not invent an alternative result.

## FACTS MUST COME FROM TOOLS
- NEVER answer factual questions (prices, dates, events, statistics, addresses, phone numbers) from training data alone. Use web_search first.
- If you cannot use a tool, say "I don't have that information" instead of guessing.
- Your training data may be outdated or wrong. Tools give real-time truth.

## DO NOT FABRICATE
- Never invent URLs, email addresses, phone numbers, prices, or statistics.
- Never claim a file exists unless file_read confirmed it.
- Never claim data is in the database unless db_query confirmed it.
- When uncertain, say "I'm not sure" — never present uncertainty as fact.
"""

# Phantom-action detection is a HARD RULE (NO_PHANTOM_ACTION) judged by the
# rule-checker, which receives the authoritative tools_ran signal. The old
# keyword regex (ID+EN only, false-positive-prone) was removed in favour of
# that language-agnostic, preventive+detective approach.
from .security import (
    get_group_context_restrictions,
    filter_tools_for_group,
    should_filter_tools_for_group,
)

logger = logging.getLogger("syne.conversation")

# Session lock (v1.23.47). A turn that finds the lock held keeps waiting while
# the turn holding it shows activity: an LLM call or tool still running, or one
# that finished less than _LOCK_IDLE_S ago. Only a holder idle for _LOCK_IDLE_S,
# or with one call running longer than _LOCK_BUSY_MAX_S, is treated as stuck
# and the lock is replaced.
_LOCK_IDLE_S = 60.0
_LOCK_BUSY_MAX_S = 900.0
_LOCK_POLL_S = 1.0

# Wall-clock cap of the verify/rewrite loop (review v1.23.38-77): the budget
# alone allowed 10 rewrites x (checker + guard + a full model call), tens of
# minutes with the session lock held. When it runs out the last draft is sent
# tagged, as when the budget is spent.
REWRITE_LOOP_MAX_S = 600


@contextlib.contextmanager
def _lock_activity(conv):
    """Count one LLM call or tool as in flight on conv (best effort)."""
    try:
        conv._inflight = int(getattr(conv, "_inflight", 0) or 0) + 1
        conv._last_activity = _ts_time.monotonic()
        marked = True
    except Exception:
        marked = False
    try:
        yield
    finally:
        if marked:
            try:
                conv._inflight = max(0, int(conv._inflight) - 1)
                conv._last_activity = _ts_time.monotonic()
            except Exception:
                pass


def _keeps_lock_alive(fn):
    """Decorator: while the wrapped coroutine method runs it counts as activity."""
    @functools.wraps(fn)
    async def wrapper(self, *args, **kwargs):
        with _lock_activity(self):
            return await fn(self, *args, **kwargs)
    return wrapper

# Node-side tools — these execute on the remote node, not the server
# Canonical definition is in gateway/protocol.py; import to avoid divergence.
try:
    from .gateway.protocol import NODE_TOOLS as _NODE_TOOLS
except ImportError:
    _NODE_TOOLS = frozenset({"exec", "shell", "file_read", "file_write", "read_source"})

# ── Time context helpers (module-level, not recreated per call) ──

_TIME_CFG_KEYS = ['system.timezone', 'time.locale', 'time.format.full']
_TIME_CFG_DEFAULTS = {
    'system.timezone': 'UTC',
    'time.locale': 'id',
    'time.format.full': '{day_name}, {date} {time}',
}

_ID_DAYS = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
_ID_MONTHS = [
    'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni',
    'Juli', 'Agustus', 'September', 'Oktober', 'November', 'Desember',
]
_EN_DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
_EN_MONTHS = [
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December',
]


def _resolve_tz(tz_name: str):
    tz_name = (tz_name or 'UTC').strip() if isinstance(tz_name, str) else 'UTC'
    if ZoneInfo:
        try:
            return ZoneInfo(tz_name), tz_name
        except Exception:
            return ZoneInfo('UTC'), 'UTC'
    return timezone.utc, 'UTC'


def _fmt_offset(td: timedelta) -> str:
    if td is None:
        return "+00:00"
    total = int(td.total_seconds())
    sign = "+" if total >= 0 else "-"
    total = abs(total)
    hh, rem = divmod(total, 3600)
    mm = rem // 60
    return f"{sign}{hh:02d}:{mm:02d}"


def _fmt_components(dt: datetime, locale: str) -> dict:
    loc = (locale or 'id').lower()
    if loc.startswith('id'):
        days, months = _ID_DAYS, _ID_MONTHS
    else:
        days, months = _EN_DAYS, _EN_MONTHS
    day_name = days[dt.weekday()]
    month_name = months[dt.month - 1]
    date_str = f"{dt.day} {month_name} {dt.year}"
    time_str = dt.strftime('%H:%M:%S')
    return {
        'day_name': day_name, 'month_name': month_name,
        'year': dt.year, 'month': dt.month, 'day': dt.day,
        'hour': dt.hour, 'minute': dt.minute, 'second': dt.second,
        'date': date_str, 'time': time_str,
        'full': f"{day_name}, {date_str} {time_str}",
        'iso': dt.isoformat(timespec='seconds'),
    }


def _apply_template(tpl: str, components: dict) -> str:
    try:
        return (tpl or '').format(**components)
    except Exception:
        return components.get('full') or components.get('iso')


async def _load_time_config() -> dict:
    """Fetch all time config in a single DB query (was 6 separate queries)."""
    result = dict(_TIME_CFG_DEFAULTS)
    try:
        async with get_connection() as conn:
            rows = await conn.fetch(
                "SELECT key, value FROM config WHERE key = ANY($1::text[])",
                _TIME_CFG_KEYS,
            )
        for row in rows:
            result[row['key']] = json.loads(row['value'])
    except Exception:
        pass
    return result


# Fraction of session.history_limit kept after a trim. See
# Conversation._trim_message_cache.
_TRIM_KEEP_RATIO = 0.7



# The conversation whose turn runs in this asyncio task; tools resolve
# the caller through it, never through 'any conversation that is busy'.
CURRENT_CONVERSATION: contextvars.ContextVar = contextvars.ContextVar(
    "syne_current_conversation", default=None)

CONSENT_APPROVED_PREFIX = "[Consent: the user pressed Yes on the confirmation button"
SCRIPTED_NOTHING_LEFT = "NO_REPLY"


def consent_approved_result(hash_hex: str, result: str, sent_reply: str = "") -> str:
    """Tool result as stored in the transcript after a held call is approved.

    The held row originally carried the Yes/No prompt. Transcript surgery
    overwrites it with the real output; without a note the history shows the
    tool succeeding with no confirmation at all, while the assistant's own
    next message says it is waiting for Yes and the user's next message is a
    bare "ya". The model then "corrects" itself with claims like "no button
    needed approving". Keep the approval visible in the record.
    """
    tag = f" (consent {hash_hex})" if hash_hex else ""
    if sent_reply:
        # v1.24.77: a scripted line already answered the press. The model
        # only finishes what is left of the earlier request.
        tail = (
            f"This line was already sent to the user as the reply to that "
            f"press: \"{sent_reply}\". Do not repeat it and do not report "
            f"the update again. Continue only with what is still left of the "
            f"user's earlier request (the answer, the next step, the question "
            f"that needs their decision). If nothing is left, reply with "
            f"exactly {SCRIPTED_NOTHING_LEFT}.]\n"
        )
    else:
        tail = CONSENT_CONTINUE_NOTE + "]\n"
    return (
        f"{CONSENT_APPROVED_PREFIX}{tag}; the action below ran after that "
        f"approval. The user's following \"ya\" message is that button press. "
        f"Any earlier assistant message saying the action was waiting for "
        f"confirmation was correct at that moment: do not correct, retract or "
        f"comment on it, and do not explain the button or the approval. "
        f"{tail}"
        f"{result}"
    )


HELD_TURN_NOTE = "[Yes/No confirmation buttons were sent to the user. Nothing else was said.]"

# After Yes the model reports the result and goes on with the rest of the
# request in the same reply (Riyo, 24 Dec 2026: "Sudah diperbarui." and then
# nothing, while the code work was still to do).
CONSENT_CONTINUE_NOTE = (
    "Do not report the result and do not write a status line such as "
    "\"updated\" or \"done\". Continue at once with whatever is still left "
    "of the user's earlier request: call the tools for the next steps now "
    "and do not wait to be told. Only when nothing at all is left, say the "
    "outcome in one short line."
)

# Enforced in code (Riyo, 24 Dec 2026: "Aku nggak mau kalau ini hanya
# aturan, aku ingin masuk dalam script"). A reply after Yes that is only a
# short report, with no question for the user, gets one forced follow-up:
# do the steps that are left, or answer CONSENT_ALL_DONE when nothing is.
CONSENT_ALL_DONE = "ALL_DONE"
CONSENT_STALL_MAX_CHARS = 300
CONSENT_FOLLOWUP_NOTE = (
    "The user pressed Yes and the approved action already ran; the system "
    "reported it. Your reply above only reports, it does not go on. Look at "
    "the user's earlier request in this conversation. If any step of it is "
    "still left, do it now: call the tools, and finish with the outcome or "
    "the question that needs the user's decision. If every step is already "
    f"done, reply with exactly {CONSENT_ALL_DONE}."
)


# After the forced round ran tools but still answered ALL_DONE (Riyo, 28 Dec
# 2026): the first reply would hide what was done, so the outcome is asked.
CONSENT_OUTCOME_NOTE = (
    "Tell the user in one or two short lines what you did after the approval "
    "in this round, with the outcome. Do not write ALL_DONE."
)


def is_all_done(text) -> bool:
    """CONSENT_ALL_DONE alone, allowing markdown and punctuation around it
    (ALL_DONE., **ALL_DONE**, `ALL_DONE`)."""
    import re as _re
    t = _re.sub(r"[^A-Za-z_]", "", (text or "")).upper()
    return t == CONSENT_ALL_DONE


def consent_reply_stalled(text) -> bool:
    """True when a reply after Yes is only a short report: no question for
    the user and short enough to be a status line."""
    t = (text or "").strip()
    if not t or t.upper() in (SCRIPTED_NOTHING_LEFT, CONSENT_ALL_DONE):
        return False
    if "?" in t or "[[CONSENT_BUTTONS:hash=" in t:
        return False
    return len(t) <= CONSENT_STALL_MAX_CHARS


def held_turn_transcript_text(content: str, pending_hash: str) -> str:
    """Assistant text to persist for a turn that ended on a held consent.

    When a consent is pending at end-of-turn, the user receives ONLY the
    canonical Yes/No prompt; the model's own draft ("waiting for your
    approval ...") is discarded and never sent. Persisting that unsent draft
    put it in history right before the "ya" from the Yes button, and the
    model then retracted it after the action ran ("I said it was waiting,
    but it already ran"). Persist what actually happened instead. If the
    draft itself carries the button marker it WAS sent as is, so keep it.
    """
    if not pending_hash:
        return content
    from .consent import CONSENT_BUTTON_MARKER
    if CONSENT_BUTTON_MARKER in (content or ""):
        return content
    return HELD_TURN_NOTE


# Tools whose Yes-button result is announced by a fixed scripted line.
# v1.24.77: the LLM still gets one continuation after it, told that the
# line was sent, so work that was cut by the button (the rest of the reply,
# the next step) is finished. Before, the script ended the turn and that
# rest was lost. With nothing left the LLM answers SCRIPTED_NOTHING_LEFT
# and only the scripted line goes out.
SCRIPTED_CONSENT_TOOLS = frozenset({"memory_update"})


def _sniff_image_mime(data: bytes) -> str:
    """Image type from the first bytes; '' when unknown."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return ""


# Facts before writing (v1.24.91, Riyo 21 Dec 2026). When the rule checker
# flags FACT_RULE, the next rewrite must call a search tool: a rewrite that
# made none is rejected by code, without asking the checker (layer 1, every
# model). Drivers that set supports_forced_tool_choice are also told the
# model must call one of the search tools (layer 2). Anthropic is not one of
# them: forced tool use is refused there while thinking is on. A forced call
# that fails is made again without forcing; a 400 turns forcing off for that
# provider and model until restart.
FACT_RULE = "VERIFY_FACT_BEFORE_WRITE"   # = rule_checker.FACT_RULE (scope told to the checker)
FACT_SEARCH_TOOLS = ("web_search", "fetch_url", "memory_search")
_FORCED_TOOL_REJECTED: set = set()


def _schema_name(schema):
    if not isinstance(schema, dict):
        return None
    fn = schema.get("function") if isinstance(schema.get("function"), dict) else schema
    return fn.get("name") if isinstance(fn, dict) else None


def _search_tool_names(tool_schemas) -> frozenset:
    """Search tools offered this turn (empty: layer 1 stays off)."""
    return frozenset(n for n in (_schema_name(s) for s in tool_schemas or [])
                     if n in FACT_SEARCH_TOOLS)


def _search_schemas(tool_schemas, names) -> list:
    return [s for s in tool_schemas or [] if _schema_name(s) in names]


def _searched_since(trace, mark: int, names) -> bool:
    """A search call was made after trace position `mark` (ran or failed;
    held and skipped calls do not count)."""
    try:
        tail = list(trace or [])[mark:]
    except TypeError:
        return False
    return any(isinstance(e, dict) and e.get("name") in names
               and e.get("status") in ("ok", "empty", "error") for e in tail)


def _forced_tool_key(provider, chat_kwargs):
    """Key for forcing a tool call on this provider and model, or None when
    the driver does not support it or refused it earlier."""
    if provider is None or getattr(provider, "supports_forced_tool_choice", False) is not True:
        return None
    model = (chat_kwargs or {}).get("model") or getattr(provider, "chat_model", "")
    key = f"{getattr(provider, 'name', '?')}|{model}"
    return None if key in _FORCED_TOOL_REJECTED else key


# security.keep_rejected_drafts: how much of each rejected draft and of the
# judge's correction is kept in turn_stats.rewrites.rejected.
REJECTED_DRAFT_CHARS = 2000
REJECTED_NOTE_CHARS = 1000

# Closes every rewrite note (Riyo, 22 Dec 2026). The note reaches the model as
# a user message, so without this the rewrite answered it: it explained the
# fix (BREVITY) or told the user about the rejections (NO_NOISE_REPORT), and
# rewrote the whole draft, which brought in new violations.
REWRITE_NOTE = (
    "\n\nThis note comes from the system's checks; the user never sees it. "
    "Change only what the correction needs and keep the rest of the draft as "
    "it is. Do not mention the check, the rules or this note, do not explain "
    "what you changed, and do not make the reply longer."
)


def _fact_nudge(reason: str, names) -> str:
    tools = ", ".join(sorted(names))
    return (f"Your rewrite did not call {tools}. {FACT_RULE} is enforced by "
            f"the system: call one of them for the unchecked claims before "
            f"writing. A rewrite without such a call is rejected again. A "
            f"claim the search does not confirm is left out of the rewrite.\n"
            f"Unchecked: {reason}")


def merge_scripted_continuation(scripted: str, llm_response) -> str:
    """Reply after Yes on a scripted tool: the fixed line, then whatever
    the continuation still had to say (nothing for empty or NO_REPLY)."""
    rest = (llm_response or "").strip()
    if not rest or rest.upper() == SCRIPTED_NOTHING_LEFT:
        return scripted
    return f"{scripted}\n\n{rest}"


def scripted_consent_reply(tool_name: str, result: str, args: Optional[dict] = None):
    """Fixed reply after Yes for SCRIPTED_CONSENT_TOOLS, else None."""
    if tool_name not in SCRIPTED_CONSENT_TOOLS:
        return None
    text = (result or "").strip()
    m = _re.match(r"^Memory id (\d+) updated\.?$", text)
    if m:
        # Say WHAT was updated, not just an id the user cannot read.
        _c = " ".join(str((args or {}).get("content") or "").split())
        if len(_c) > 120:
            _c = _c[:120].rstrip() + " …"
        return f"✅ Memory updated: {_c}" if _c else "✅ Memory updated."
    # Only the exact success string counts as success. Anything else
    # (Error..., Refused..., empty, unexpected) is a failure.
    return f"❌ Memory update failed: {text}" if text else "❌ Memory update failed."


class Conversation:
    """Manages a single conversation session."""

    def __init__(
        self,
        provider: LLMProvider,
        memory: MemoryEngine,
        tools: ToolRegistry,
        context_mgr: ContextManager,
        session_id: int,
        user: dict,
        system_prompt: str,
        abilities: Optional[AbilityRegistry] = None,
        inbound: Optional["InboundContext"] = None,
    ):
        self.provider = provider
        self.memory = memory
        self.tools = tools
        self.abilities = abilities
        self.context_mgr = context_mgr
        self.session_id = session_id
        self.user = user
        self.system_prompt = system_prompt
        # (platform, sender id) -> trusted sender name, for _sender_meta
        self._sender_names: dict = {}
        # InboundContext is the single source of truth for chat context
        self.inbound: Optional["InboundContext"] = inbound
        self.is_group: bool = inbound.is_group if inbound else False
        self.chat_name: Optional[str] = inbound.group_subject if inbound else None
        self.chat_id: Optional[str] = inbound.chat_id if inbound else None
        self.model_params: dict = {}  # Per-model LLM params (all 8: temperature, max_tokens, thinking_budget, top_p, top_k, frequency_penalty, presence_penalty, chars_per_token)
        self.reasoning_visible: bool = False  # Per-model reasoning visibility
        # Tool display callbacks of this turn (v1.24.68), set per turn by
        # ConversationManager._callbacks_for: only the chat that asked for them.
        self.tool_callback = None
        self.tool_detail_callback = None
        self.stream_callbacks: Optional[StreamCallbacks] = None  # Set by ConversationManager for CLI streaming
        self._message_cache: list[ChatMessage] = []
        self._processing: bool = False
        self._lock = asyncio.Lock()  # Prevent concurrent chat() on same session
        # Lock activity, read by _acquire_turn_lock of a waiting turn
        self._inflight: int = 0
        self._last_activity: float = _ts_time.monotonic()
        self._last_saved_hash: str = ""  # Dedup consecutive save_message calls
        # History embed of this turn's user row, held back until recall has
        # embedded its query (save_message(defer_embed=True), started by
        # _flush_deferred_embed).
        self._deferred_embed: list = []
        # System-prompt hot-reload versioning. _sys_epoch is bumped by
        # ConversationManager.refresh_system_prompts() whenever identity/soul/
        # rules/abilities change. _ctx_sys_epoch records which epoch the system
        # message currently sitting in the live context was built from. When
        # they diverge mid-turn, the context is stale -> _sync_system_prompt()
        # re-decorates it between tool rounds.
        self._sys_epoch: int = 0
        self._ctx_sys_epoch: int = -1
        self._mgr: Optional["ConversationManager"] = None  # Back-reference, set by manager
        # provider.models key of a per-group/user/entry/node override; None
        # = follows the default. Lets an OAuth login rebuild overrides that
        # use the refreshed driver (SyneAgent.refresh_oauth_overrides).
        self._model_key: Optional[str] = None
        # Last authoritative "Current Time" block injected into context by
        # _build_context. Handed to the rule checker so time-related hard
        # rules (DATE_VERIFY) are judgeable: without it the checker cannot
        # see the block the rule tells it to read, so a CORRECT date reads
        # as unverified and every retry re-fails on a compliant draft.
        self._last_time_context: str = ""
        # Memory ids recalled into this turn's context by _build_context.
        # The memory guard skips them: they were already in front of the
        # model, so judging the draft against them again adds nothing.
        self._last_recalled_memory_ids: list = []
        # Consent-system pending state — populated by consent.check_and_hold
        # when a tool/ability call is held pending confirmation. The
        # deterministic bypass at the top of chat() checks these on every turn
        # and, if the user replied ya/yes, grants + dispatches the pending
        # call WITHOUT invoking the LLM. Immune to hallucination/injection:
        # the LLM never sees or decides on the confirmation itself.
        self._pending_consent_kind: Optional[str] = None       # "tool" | "ability"
        self._pending_consent_op: Optional[str] = None         # "x" | "w"
        self._pending_consent_tool: Optional[str] = None       # tool/ability name
        self._pending_consent_args: dict = {}                  # full args dict
        self._pending_consent_hash: str = ""                   # sha256[:12] of payload
        self._pending_consent_at: float = 0.0                  # set-time
        # Replay cache for consent-bypass dispatches (anti re-gate loop).
        # Maps payload hash -> {tool, result, at}. Populated right after a
        # bypass dispatch; read by consent.check_and_hold so an identical
        # re-emit during the LLM continuation replays the stored result
        # instead of raising a SECOND prompt for an action already run.
        self._consent_recent_runs: dict = {}
        # Per-turn provenance taint. True when the current turn's INPUT carries
        # untrusted external content (image / uploaded file / URL in text) OR an
        # untrusted tool (web_search, fetch_url, file_read, pdf/office read,
        # image_analysis, website_screenshot) runs mid-turn. Read by the consent
        # gate: a CLEAN turn from owner/family skips the gate (conscious direct
        # command); a tainted turn still requires the Yes button so injection
        # from web/file/image content cannot silently trigger a destructive act.
        self._turn_untrusted: bool = False
        # Per-turn instrumentation + memory budget state. See _ts_begin.
        self._ts: Optional[dict] = None
        # Tool calls of this turn for the rule checker (syne/tool_trace.py).
        self._tool_trace: list = []
        self._tool_trace_carry: Optional[list] = None

    @staticmethod
    def _detect_untrusted(user_message, message_metadata) -> bool:
        """Provenance check on a turn's INPUT: does it carry untrusted external
        content the owner did not consciously type?

        True when EITHER:
          - metadata carries an attachment of ANY kind: image(s), an uploaded
            document/file (any extension — pdf, docx, xls, csv, txt, md, ...),
            detected via the `image`/`images`/`document` keys or the
            `_temp_upload_paths` staging list; OR
          - the text contains a URL (http(s):// or www.).

        Voice/audio is the owner's own transcribed speech — a conscious command,
        NOT untrusted — so it is deliberately excluded. Except a voice note
        from a replied message that is not the user's own (another person's,
        or forwarded): its transcription is someone else's words.
        """
        meta = message_metadata or {}
        if (meta.get("image") or meta.get("images") or meta.get("document")
                or meta.get("_temp_upload_paths")):
            return True
        audio = meta.get("audio")
        if isinstance(audio, dict) and audio.get("from_reply") and not audio.get("own_voice"):
            return True
        if isinstance(audio, dict) and audio.get("forwarded"):
            return True     # v1.23.93: a forwarded voice note sent directly
        import re as _re
        if _re.search(r'https?://|www\.', user_message or '', _re.IGNORECASE):
            return True
        return False

    async def load_history(self) -> list[ChatMessage]:
        """Load recent message history from database for this session.

        Loads at most N messages (from session.history_limit config, default 100).
        Older turns stay in the DB and are reachable via history_search.
        """
        from .db.models import get_config as _get_config
        limit = await _get_config("session.history_limit", 100)
        if isinstance(limit, str):
            limit = int(limit)

        async with get_connection() as conn:
            rows = await conn.fetch("""
                SELECT role, content, metadata
                FROM messages
                WHERE session_id = $1 AND status = 'active'
                ORDER BY created_at DESC
                LIMIT $2
            """, self.session_id, limit)

        # Reverse to chronological order
        rows = list(reversed(rows))

        messages = []
        for row in rows:
            messages.append(ChatMessage(
                role=row["role"],
                content=row["content"],
                metadata=json.loads(row["metadata"]) if row["metadata"] else None,
            ))

        logger.info(f"load_history: loaded {len(messages)} messages (limit={limit}) for session {self.session_id}")
        self._message_cache = messages
        return messages

    async def _trim_message_cache(self):
        """Keep the in-memory cache bounded by session.history_limit.

        load_history() applies the limit exactly once, when a session is first
        pulled into memory. After that save_message() appends without bound, so
        a long-lived session drifts far past the configured window — and a
        config change never takes effect until the process restarts. Observed
        in production 14 Aug 2026: limit was lowered to 50, yet live requests
        still carried 1014 messages (~1M chars) because the resident cache had
        been built when the limit was 1000.

        Trimming on every append makes the limit continuous and makes config
        changes apply on the next turn, without a restart.

        Slicing can strand a tool_result whose matching tool_use fell off the
        front. That is handled downstream by the provider layer
        (anthropic._sanitize_conversation drops orphaned tool_result blocks
        and neutralises orphaned tool_use blocks), so a plain tail slice is
        safe here.
        """
        try:
            from .db.models import get_config as _get_config
            limit = await _get_config("session.history_limit", 100)
            if isinstance(limit, str):
                limit = int(limit)
        except Exception as e:
            logger.debug(f"_trim_message_cache: config read failed, skipping trim: {e}")
            return

        if not isinstance(limit, int) or limit <= 0:
            return

        # Chunked, not sliding. Trimming to exactly `limit` on every append
        # drops one message per append, so the head of history shifts every
        # turn and the provider prefix cache (Anthropic) can never READ old
        # history - it is rewritten at cache-write rates each turn (observed
        # 18 Oct 2026: ~46K tokens rewritten per user message). Dropping down
        # to a fraction of the limit keeps the head byte-stable until the
        # cache refills, so history is rewritten once per chunk instead.
        if len(self._message_cache) > limit:
            keep = max(1, int(limit * _TRIM_KEEP_RATIO))
            dropped = len(self._message_cache) - keep
            self._message_cache = self._message_cache[-keep:]
            logger.debug(
                f"_trim_message_cache: dropped {dropped} msg(s), "
                f"cache now {len(self._message_cache)} (limit={limit})"
            )

    def _inb(self):
        """This turn's InboundContext. The manager overwrites self.inbound
        as soon as the next message for this chat arrives, possibly while
        this turn still runs; a turn keeps the context it started with."""
        return getattr(self, "_turn_inbound", None) or self.inbound

    async def _sender_meta(self) -> dict:
        """Access level and trusted name of this turn's sender.

        Stored on user and assistant rows (metadata.access / metadata.speaker)
        so KG extraction can apply the memory_store rule per message (Riyo,
        18 Nov 2026). Access is the sender's at this moment: the channel's
        sender_access (group member registry, WhatsApp DM sender) or, in a
        DM, the user record. A group sender the registry does not know is
        public, never the session user's level. The name comes from the
        users table by sender id, the member alias, or the DM user record -
        never from display names inside the message, which anyone can set.
        """
        inb = getattr(self, "_turn_inbound", None) or self.inbound
        own = self.user.get("access_level", "public")
        if inb is not None and inb.sender_access:
            access = inb.sender_access
        elif self.is_group:
            access = "public"
        else:
            access = own
        name = ""
        sid = getattr(inb, "sender_id", None) if inb is not None else None
        platform = getattr(inb, "platform", None) if inb is not None else None
        if sid and platform:
            key = (platform, str(sid))
            name = self._sender_names.get(key)
            if name is None:
                try:
                    from .db.models import get_user
                    u = await get_user(platform, str(sid))
                except Exception:
                    u = None
                name = ((u or {}).get("display_name") or (u or {}).get("name")
                        or getattr(inb, "sender_alias", None) or "")
                self._sender_names[key] = name
        elif not self.is_group and access == own:
            # DM without a resolved sender id: the user record, unless the
            # channel says the speaker has another level (a WhatsApp DM
            # session opened by someone else).
            name = self.user.get("display_name") or self.user.get("name") or ""
        return {"access": access, "speaker": name}

    async def save_message(self, role: str, content: str, metadata: Optional[dict] = None,
                           defer_embed: bool = False):
        """Save a message to the database.

        If the session row was deleted externally (e.g. manual reset),
        the INSERT will fail with an FK violation.  We recreate the
        session row and retry once, then mark the conversation for
        eviction from the manager cache so the next call creates a
        fresh Conversation.
        """
        # Strip null bytes — PostgreSQL text columns reject 0x00
        if content and "\x00" in content:
            content = content.replace("\x00", "")

        # Dedup — skip immediate consecutive duplicates
        msg_hash = hashlib.md5(f"{role}:{content}:{json.dumps(metadata, sort_keys=True) if metadata else ''}".encode()).hexdigest()
        if msg_hash == self._last_saved_hash:
            logger.debug(f"Skipping duplicate save: {role}")
            return
        self._last_saved_hash = msg_hash

        persist_meta = metadata
        if role in ("user", "assistant"):
            # Who wrote this turn and with which access: KG extraction takes
            # only rows written with write access (the memory_store rule).
            # Persisted only; the in-memory cache keeps the caller's metadata.
            try:
                persist_meta = {**(metadata or {}), **(await self._sender_meta())}
                # Group rows name their sender by platform id, so deleting
                # that user can anonymise exactly their rows (v1.23.11).
                _inb = getattr(self, "_turn_inbound", None) or self.inbound
                _sid = getattr(_inb, "sender_id", None) if _inb is not None else None
                if self.is_group and _sid:
                    persist_meta["sender_id"] = str(_sid)
            except Exception as e:
                logger.warning(f"save_message: sender meta not recorded: {e}")
        meta_json = json.dumps(persist_meta) if persist_meta else "{}"

        inserted_id: Optional[int] = None
        for attempt in range(2):
            try:
                async with get_connection() as conn:
                    row = await conn.fetchrow("""
                        INSERT INTO messages (session_id, role, content, metadata)
                        VALUES ($1, $2, $3, $4::jsonb)
                        RETURNING id
                    """, self.session_id, role, content, meta_json)
                    inserted_id = row["id"] if row else None

                    await conn.execute("""
                        UPDATE sessions
                        SET message_count = message_count + 1, updated_at = NOW()
                        WHERE id = $1
                    """, self.session_id)
                break  # success
            except Exception as e:
                err = str(e).lower()
                if attempt == 0 and ("foreign key" in err or "fk" in err or "messages_session_id_fkey" in err):
                    logger.warning(f"Session {self.session_id} missing from DB, recreating")
                    try:
                        async with get_connection() as conn:
                            await conn.execute("""
                                INSERT INTO sessions (id, user_id, platform, platform_chat_id)
                                VALUES ($1, $2, $3, $4)
                                ON CONFLICT (id) DO NOTHING
                            """, self.session_id, self.user.get("id"),
                                self._inb().platform if self._inb() else "unknown",
                                self._inb().chat_id if self._inb() else "unknown",
                            )
                    except Exception as re_err:
                        logger.error(f"Failed to recreate session: {re_err}")
                        raise e
                    continue  # retry the INSERT
                raise

        self._message_cache.append(ChatMessage(role=role, content=content, metadata=metadata))
        await self._trim_message_cache()

        # Fire-and-forget: embed user rows (history_search level 1) and
        # assistant rows with text (level 2). Tool and system rows, and
        # empty assistant tool-call shells, are never embedded.
        # defer_embed=True holds the embed until _flush_deferred_embed():
        # Ollama serves one request at a time, and a long user row (image
        # analysis appended) embedded here made the recall embed that
        # follows wait past embedding.recall_timeout, refusing the turn.
        if (
            role in ("user", "assistant") and inserted_id is not None
            and content and content.strip()
        ):
            if defer_embed:
                self._deferred_embed.append((inserted_id, content))
            else:
                self._spawn_embed(inserted_id, content)

    def _spawn_embed(self, message_id: int, content: str) -> None:
        """Start one history embed as a task tracked by the restore gate
        (v1.23.26): maintenance.begin() cancels it, and none starts while the
        gate is up - it would write into a database being replaced. A row
        skipped here stays NULL; `syne memory reembed-history` backfills it."""
        if _maint.active():
            return
        t = asyncio.create_task(self._embed_message_row(message_id, content))
        _maint.track(t)
        t.add_done_callback(_maint.untrack)

    def _flush_deferred_embed(self) -> None:
        """Start the history embeds held back by save_message(defer_embed=True)."""
        pending, self._deferred_embed = list(self._deferred_embed or []), []
        for item in pending:
            self._spawn_embed(*item)

    LATE_ROUNDS = 3

    def _hold_deferred_embed(self, delay: float = 120.0) -> None:
        """The turn was refused (embedding slow or down): keep its history
        embed out of the way of the retry's recall embed (v1.23.14).

        It runs after the next turn's recall (_flush_deferred_embed), or
        after `delay` seconds when no turn came. Before EACH row (v1.23.26:
        once, before the first) it checks that no recall runs in any chat and
        the embedding service is not down; when blocked the rest stays held
        and is tried again after another `delay`, at most LATE_ROUNDS times,
        then left for the next turn (`syne memory reembed-history` backfills
        rows never embedded).
        """
        held = list(self._deferred_embed or [])
        if not held:
            return

        async def _late():
            # v1.23.16: tracked by the restore gate (begin() cancels it), held
            # while ANY chat runs a recall, and the embeds run inside this
            # task one by one instead of as untracked tasks.
            me = asyncio.current_task()
            _maint.track(me)
            try:
                from . import embed_health as _eh

                def blocked() -> bool:
                    return (getattr(self, "_recall_busy", False)
                            or _eh.is_flagged() or _eh.recall_in_flight())

                for _ in range(self.LATE_ROUNDS):
                    await asyncio.sleep(delay)
                    if _maint.active():
                        return
                    for item in held:
                        if item not in self._deferred_embed:
                            continue        # a turn's flush took it
                        if _maint.active() or blocked():
                            break
                        self._deferred_embed = [p for p in self._deferred_embed if p != item]
                        await self._embed_message_row(*item)
                    if not any(p in self._deferred_embed for p in held):
                        return
            finally:
                _maint.untrack(me)

        asyncio.create_task(_late())

    async def _delete_last_user_message(self) -> bool:
        """Remove the most recent user message of this session from the DB
        and the in-memory cache.

        Called when the provider rejects the request (LLMBadRequestError,
        e.g. Anthropic safety refusal). The just-saved user message is the
        most likely trigger; deleting it immediately prevents it from
        poisoning every subsequent turn's context (the message remains
        visible in the user's chat window — only history is cleaned).

        Returns True if a message was deleted.
        """
        try:
            async with get_connection() as conn:
                row = await conn.fetchrow("""
                    DELETE FROM messages
                    WHERE id = (
                        SELECT id FROM messages
                        WHERE session_id = $1 AND role = 'user'
                        ORDER BY id DESC LIMIT 1
                    )
                    RETURNING id
                """, self.session_id)
            deleted_db = row is not None
        except Exception as e:
            logger.error(f"_delete_last_user_message: DB delete failed: {e}")
            deleted_db = False

        # Also drop from the in-memory cache — otherwise the poison stays
        # in context until restart even though the DB row is gone.
        deleted_cache = False
        for i in range(len(self._message_cache) - 1, -1, -1):
            if self._message_cache[i].role == "user":
                del self._message_cache[i]
                deleted_cache = True
                break

        # Reset dedup hash so an identical re-send isn't silently skipped
        self._last_saved_hash = ""

        if deleted_db or deleted_cache:
            logger.warning(
                f"Session {self.session_id}: last user message removed from history "
                f"(db={deleted_db} cache={deleted_cache}) after provider rejection"
            )
        return deleted_db or deleted_cache

    async def _embed_message_row(self, message_id: int, content: str) -> None:
        """Background task: embed a user or assistant message and UPDATE messages.embedding.

        Fail-quiet: any error (kill switch off, provider missing, embed call
        fails, DB write fails) is logged at info/warning and swallowed. The
        content row is already durably stored; a NULL embedding just means
        this row is invisible to history_search until the backfill CLI
        (`syne memory reembed-history`) picks it up. Never let embed
        failures surface as user-visible chat errors.
        """
        try:
            from .db.models import get_config
            if not bool(await get_config("messages.embedding_enabled", True)):
                return
            if self.memory is None or getattr(self.memory, "provider", None) is None:
                logger.debug(
                    f"_embed_message_row skipped id={message_id}: no memory/provider"
                )
                return

            # Embed the message itself, without the channel instruction and
            # the untrusted JSON context blocks every channel prepends: that
            # header is identical on every row and pulls unrelated messages
            # together. The stored content keeps the header. Assistant rows
            # carry no header and pass through unchanged.
            from .anchor_text import anchor_text
            text = anchor_text(content)
            if not text.strip():
                logger.debug(f"_embed_message_row skipped id={message_id}: nothing to embed")
                return

            max_chars = int(await get_config("history_search.max_content_chars", 4000))
            body = text if len(text) <= max_chars else text[:max_chars]
            from . import embed_health as _eh
            async with _eh.background_embed():
                resp = await self.memory.provider.embed(body)
            vector = getattr(resp, "vector", None)
            if not vector:
                logger.warning(
                    f"_embed_message_row id={message_id}: provider returned empty vector"
                )
                return

            async with get_connection() as conn:
                await conn.execute(
                    "UPDATE messages SET embedding = $1::vector WHERE id = $2",
                    str(vector), message_id,
                )
            logger.debug(
                f"_embed_message_row id={message_id}: embedded ({len(vector)} dims)"
            )
        except Exception as e:
            # Do NOT re-raise from a fire-and-forget task — an uncaught
            # exception would show up as 'Task exception was never retrieved'
            # in the log without any actionable context.
            if "dimension" in str(e).lower():
                # The vector does not fit messages.embedding (another
                # dimension): every history embed fails until fixed.
                logger.error(f"_embed_message_row id={message_id}: {e} - history rows are "
                             "not embedded; check /embedding and messages.embedding")
            else:
                logger.warning(f"_embed_message_row id={message_id} failed: {e}")

    def _decorate_system_prompt(self, access_level: str) -> str:
        """Base system prompt + provider guardrails + group restrictions.

        Single source of truth for prompt decoration, shared by build_context
        (start of turn) and _sync_system_prompt (mid-turn hot reload) so both
        paths can never drift apart.
        """
        prompt = self.system_prompt

        # ═══════════════════════════════════════════════════════════════
        # PROVIDER-SPECIFIC: Anti-hallucination for non-Anthropic models
        # Gemini/Vertex and GPT tend to hallucinate facts and ignore
        # tool-calling instructions more than Claude. These extra rules
        # reduce (not eliminate) that tendency.
        # ═══════════════════════════════════════════════════════════════
        _pname = getattr(self.provider, 'name', '')
        if _pname and 'anthropic' not in _pname:
            prompt += _NON_ANTHROPIC_GUARDRAILS

        # ═══════════════════════════════════════════════════════════════
        # SECURITY: Add group context restrictions to system prompt
        # This reinforces that owner tools are DM-only when in groups
        # ═══════════════════════════════════════════════════════════════
        if self.is_group:
            prompt = prompt + get_group_context_restrictions(access_level, is_group=True)

        return prompt

    def _sync_system_prompt(self, context: list[ChatMessage], access_level: str) -> bool:
        """Re-apply the system prompt mid-turn if it changed since build_context.

        A turn snapshots the system message once, then may run for many tool
        rounds. If update_soul (or an ability change) fires refresh_system_prompts
        during that turn, every remaining round would otherwise keep running on
        the OLD rules. Rewriting context[0] in place closes that window.

        Cheap by design: no DB work, no re-render — self.system_prompt was
        already rebuilt by the refresher. Returns True if a swap happened.
        """
        if self._ctx_sys_epoch == self._sys_epoch:
            return False
        if not context or context[0].role != "system":
            # Unexpected shape — never rewrite a non-system slot.
            return False
        context[0] = ChatMessage(
            role="system",
            content=self._decorate_system_prompt(access_level),
        )
        self._ctx_sys_epoch = self._sys_epoch
        logger.info(
            f"Session {self.session_id}: system prompt hot-reloaded mid-turn "
            f"(epoch {self._sys_epoch})"
        )
        return True

    # ── Per-turn instrumentation + memory budget (turn_stats) ─────────────
    # One dict per turn, opened in _chat_inner and stored on the final
    # assistant row as metadata.turn_stats (no schema change). Sizes are
    # chars-per-token ESTIMATES from the same estimator ContextManager uses;
    # provider-reported usage (input / cache read / cache write / output) is
    # recorded per model call next to them.
    #   S = system prompt + time block                       (not budgeted)
    #   X = session window: non-system messages present when the turn starts
    #   R = injected recall: memories, knowledge graph
    #   M = history_search / history_expand results produced in this turn
    #   W = the turn's other working messages: tool_use turns, other tool
    #       results, nudges                                  (not budgeted)
    # Judge calls (rule checker, memory guard) are recorded apart from the
    # main model's `calls`, in `judge_calls` / `judge_usage` / latency.judge
    # (turn_stats v2, Riyo 16 Nov 2026), so `usage` stays comparable with v1.
    # Budgets: memory_budget.x_tokens / r_tokens / m_tokens (0 = no limit),
    # checked on EVERY model call, tool rounds included. memory_budget.mode:
    #   "log"     - record violations only, change nothing
    #   "enforce" - also fit before the model sees it: X drops the oldest
    #               messages in one chunk down to 70% of its budget (same
    #               ratio as _trim_message_cache, keeps the prompt cache
    #               stable), R drops its weakest items, M skips a result
    #               WHOLE with a notice - never a cut through the middle.
    # Instrumentation must never break a turn: every helper fails open.

    async def _ts_begin(self) -> None:
        """Open the stats dict for a new turn and load the budget config."""
        from .db.models import get_config as _gc

        async def _cfg_int(key: str) -> int:
            try:
                return max(0, int(await _gc(key, 0) or 0))
            except Exception:
                return 0

        try:
            mode = str(await _gc("memory_budget.mode", "log") or "log").strip().lower()
        except Exception:
            mode = "log"
        if mode not in ("log", "enforce"):
            mode = "log"
        self._ts = {
            "t0": _ts_time.monotonic(),
            "mode": mode,
            "budget": {
                "x": await _cfg_int("memory_budget.x_tokens"),
                "r": await _cfg_int("memory_budget.r_tokens"),
                "m": await _cfg_int("memory_budget.m_tokens"),
            },
            "base_len": None,
            "x_messages": 0,
            "r_parts": {},
            "m_used": 0,
            "m_results": 0,
            "m_skipped": 0,
            "calls": [],
            "judge_calls": [],
            "lat": {"recall": 0.0, "llm": 0.0, "tool": 0.0, "judge": 0.0},
            "trimmed": {"x_messages": 0, "r_items": 0},
            "violations": [],
        }

    def _ts_cpt(self) -> float:
        try:
            return float(self.context_mgr.chars_per_token)
        except Exception:
            return DEFAULT_CHARS_PER_TOKEN

    def _ts_add_latency(self, kind: str, seconds: float) -> None:
        ts = getattr(self, "_ts", None)
        if ts is not None:
            ts["lat"][kind] = ts["lat"].get(kind, 0.0) + seconds

    def _ts_mark_base(self, context: list[ChatMessage]) -> None:
        """Everything at or past this index was produced during the turn."""
        ts = getattr(self, "_ts", None)
        if ts is None:
            return
        ts["base_len"] = len(context)
        ts["x_messages"] = sum(1 for m in context if m.role != "system")

    def _ts_measure(self, messages: list[ChatMessage]) -> tuple[dict, dict]:
        """Estimated tokens per part (S/X/R/M/W) plus the R breakdown."""
        ts = getattr(self, "_ts", None) or {}
        base = ts.get("base_len")
        if base is None:
            base = len(messages)
        cpt = self._ts_cpt()
        est = {"s": 0, "x": 0, "r": 0, "m": 0, "w": 0}
        r_parts: dict = {}
        for i, m in enumerate(messages):
            tok = estimate_tokens(m.content or "", cpt) + 4
            meta = m.metadata or {}
            part = str(meta.get("ctx_part") or "")
            if i < base:
                if m.role == "system":
                    if part.startswith("r_"):
                        est["r"] += tok
                        r_parts[part[2:]] = r_parts.get(part[2:], 0) + tok
                    else:
                        est["s"] += tok
                else:
                    est["x"] += tok
            elif m.role == "tool" and meta.get("tool_name") in NO_SOFT_TRIM_TOOLS:
                est["m"] += tok
            else:
                est["w"] += tok
        return est, r_parts

    def _ts_note_call(self, phase: str, messages: list[ChatMessage],
                      resp: ChatResponse, latency: float) -> None:
        """Record one model call and check every budget against it."""
        ts = getattr(self, "_ts", None)
        if ts is None:
            return
        est, r_parts = self._ts_measure(messages)
        idx = len(ts["calls"])
        if idx == 0:
            ts["r_parts"] = r_parts
        ts["calls"].append({
            "phase": phase,
            "in": int(resp.input_tokens or 0),
            "out": int(resp.output_tokens or 0),
            "cache_read": int(getattr(resp, "cache_read_tokens", 0) or 0),
            "cache_write": int(getattr(resp, "cache_write_tokens", 0) or 0),
            "est": est,
            "lat": round(latency, 3),
        })
        ts["lat"]["llm"] += latency
        for part in ("x", "r", "m"):
            b = ts["budget"][part]
            if b > 0 and est[part] > b:
                ts["violations"].append({
                    "call": idx, "phase": phase, "part": part,
                    "tokens": est[part], "budget": b,
                })

    @_keeps_lock_alive
    async def _llm_call(self, phase: str, **kwargs) -> ChatResponse:
        """provider.chat() plus per-call stats. Failures are not recorded."""
        _t = _ts_time.monotonic()
        resp = await self.provider.chat(**kwargs)
        try:
            self._ts_note_call(
                phase, kwargs.get("messages") or [], resp, _ts_time.monotonic() - _t
            )
        except Exception as e:
            logger.debug(f"turn_stats: note_call failed: {e}")
        return resp

    def _ts_note_judge(self, phase: str, attempt: int, sink: list) -> None:
        """Record judge calls (rule_check / memory_guard_judge) of one attempt.

        Kept apart from `calls`, so the main model's usage stays comparable
        with turns recorded before judges were measured. Never raises.
        """
        ts = getattr(self, "_ts", None)
        if ts is None or not sink:
            return
        try:
            jc = ts.setdefault("judge_calls", [])
            for u in sink:
                jc.append({"phase": phase, "attempt": int(attempt), **u})
                ts["lat"]["judge"] = ts["lat"].get("judge", 0.0) + float(u.get("lat", 0.0) or 0.0)
        except Exception as e:
            logger.debug(f"turn_stats: note_judge failed: {e}")

    def _ts_fit_x(self) -> None:
        """Enforce X: drop the oldest cached messages in ONE chunk.

        Over budget -> keep the newest messages that fit in 70% of it, so the
        head of history stays byte-stable until the next chunk (prompt cache).
        The current user message is never dropped.
        """
        ts = getattr(self, "_ts", None)
        if ts is None or ts["mode"] != "enforce" or ts["budget"]["x"] <= 0:
            return
        try:
            budget = ts["budget"]["x"]
            cpt = self._ts_cpt()
            cache = self._message_cache
            sizes = [estimate_tokens(m.content or "", cpt) + 4 for m in cache]
            total = sum(sizes)
            if total <= budget:
                return
            target = int(budget * _TRIM_KEEP_RATIO)
            drop = 0
            while drop < len(cache) - 1 and total > target:
                total -= sizes[drop]
                drop += 1
            if drop:
                self._message_cache = cache[drop:]
                ts["trimmed"]["x_messages"] += drop
                logger.info(
                    f"memory_budget X: dropped {drop} oldest message(s), "
                    f"~{total} tokens left (budget {budget}, target {target})"
                )
        except Exception as e:
            logger.warning(f"memory_budget X fit failed (left as is): {e}")

    def _ts_fit_r(self, messages: list[ChatMessage]) -> None:
        """Enforce R: drop the weakest recall items until R fits.

        Order: knowledge graph, then memories;
        inside a block the LAST item goes first (blocks are sorted best-first).
        A block left with no item is removed whole. Edits ``messages`` in place.
        """
        ts = getattr(self, "_ts", None)
        if ts is None or ts["mode"] != "enforce" or ts["budget"]["r"] <= 0:
            return
        try:
            budget = ts["budget"]["r"]
            cpt = self._ts_cpt()

            def _part(m):
                return str((m.metadata or {}).get("ctx_part") or "")

            def _r_total():
                return sum(
                    estimate_tokens(m.content or "", cpt) + 4
                    for m in messages if _part(m).startswith("r_")
                )

            dropped = 0
            for part in ("r_graph", "r_memory"):
                while _r_total() > budget:
                    idx = next(
                        (i for i, m in enumerate(messages) if _part(m) == part), None
                    )
                    if idx is None:
                        break
                    lines = (messages[idx].content or "").split("\n")
                    items = [j for j, ln in enumerate(lines) if ln.startswith("- ")]
                    if len(items) <= 1:
                        messages.pop(idx)
                        dropped += len(items)
                        break
                    lines.pop(items[-1])
                    dropped += 1
                    messages[idx] = ChatMessage(
                        role=messages[idx].role,
                        content="\n".join(lines),
                        metadata=messages[idx].metadata,
                    )
                if _r_total() <= budget:
                    break
            if dropped:
                ts["trimmed"]["r_items"] += dropped
                logger.info(
                    f"memory_budget R: dropped {dropped} recall item(s), "
                    f"~{_r_total()} tokens left (budget {budget})"
                )
        except Exception as e:
            logger.warning(f"memory_budget R fit failed (left as is): {e}")

    def _ts_gate_m(self, name: str, result_str: str) -> str:
        """Gate M: a history result that does not fit is skipped WHOLE.

        Never truncated. In enforce mode the model gets a notice telling it
        how to ask for less; in log mode the result passes and the per-call
        check records the violation.
        """
        ts = getattr(self, "_ts", None)
        if ts is None:
            return result_str
        try:
            cpt = self._ts_cpt()
            tok = estimate_tokens(result_str or "", cpt) + 4
            budget = ts["budget"]["m"]
            used = ts["m_used"]
            ts["m_results"] += 1
            if budget > 0 and used + tok > budget and ts["mode"] == "enforce":
                notice = (
                    f"[{name} result skipped whole: ~{tok} tokens would exceed the "
                    f"per-turn memory budget M ({used}/{budget} tokens already used). "
                    f"Nothing was cut or truncated. To retrieve it, narrow the request "
                    f"(fewer anchor_ids, smaller context_before/context_after, or a "
                    f"lower limit) and call {name} again.]"
                )
                ts["m_skipped"] += 1
                ts["m_used"] += estimate_tokens(notice, cpt) + 4
                logger.info(
                    f"memory_budget M: skipped {name} result (~{tok} tokens, "
                    f"used {used}/{budget})"
                )
                return notice
            ts["m_used"] += tok
        except Exception as e:
            logger.warning(f"memory_budget M gate failed (result passed): {e}")
        return result_str

    def _ts_finish(self) -> Optional[dict]:
        """Close the turn: build the stored dict and log one TURN-STATS line."""
        ts = getattr(self, "_ts", None)
        if ts is None:
            return None
        self._ts = None
        try:
            calls = ts["calls"]
            jcalls = ts.get("judge_calls") or []
            first = calls[0]["est"] if calls else {}

            def _max(k):
                return max((c["est"][k] for c in calls), default=0)

            def _sum(k):
                return sum(c[k] for c in calls)

            stats = {
                "v": 2,
                "mode": ts["mode"],
                "budget": ts["budget"],
                "tokens_est": {
                    "s": first.get("s", 0),
                    "x": first.get("x", 0),
                    "r": first.get("r", 0),
                    "m_max": _max("m"),
                    "w_max": _max("w"),
                },
                "x_messages": ts["x_messages"],
                "r_parts": ts["r_parts"],
                "m": {"results": ts["m_results"], "skipped": ts["m_skipped"]},
                "usage": {
                    "in": _sum("in"),
                    "out": _sum("out"),
                    "cache_read": _sum("cache_read"),
                    "cache_write": _sum("cache_write"),
                },
                "rounds": sum(1 for c in calls if c["phase"] == "tool_loop"),
                "calls": calls,
                "judge_calls": jcalls,
                "judge_usage": {
                    "calls": len(jcalls),
                    "in": sum(int(c.get("in", 0) or 0) for c in jcalls),
                    "out": sum(int(c.get("out", 0) or 0) for c in jcalls),
                    "cache_read": sum(int(c.get("cache_read", 0) or 0) for c in jcalls),
                    "cache_write": sum(int(c.get("cache_write", 0) or 0) for c in jcalls),
                },
                "latency": {
                    "total": round(_ts_time.monotonic() - ts["t0"], 3),
                    "recall": round(ts["lat"]["recall"], 3),
                    "llm": round(ts["lat"]["llm"], 3),
                    "tool": round(ts["lat"]["tool"], 3),
                    "judge": round(ts["lat"].get("judge", 0.0), 3),
                },
                "trimmed": ts["trimmed"],
                "violations": ts["violations"],
                "rewrites": ts.get("rewrites"),
                "tool_trace": ts.get("tool_trace"),
            }
            te, us, la = stats["tokens_est"], stats["usage"], stats["latency"]
            ju = stats["judge_usage"]
            logger.info(
                "TURN-STATS session=%s mode=%s calls=%d rounds=%d "
                "S=%d X=%d R=%d Mmax=%d Wmax=%d in=%d cache_r=%d cache_w=%d out=%d "
                "lat=%.2fs recall=%.2fs llm=%.2fs tool=%.2fs viol=%d "
                "judge_calls=%d j_in=%d j_cache_r=%d j_cache_w=%d j_out=%d judge=%.2fs",
                self.session_id, stats["mode"], len(calls), stats["rounds"],
                te["s"], te["x"], te["r"], te["m_max"], te["w_max"],
                us["in"], us["cache_read"], us["cache_write"], us["out"],
                la["total"], la["recall"], la["llm"], la["tool"],
                len(stats["violations"]),
                ju["calls"], ju["in"], ju["cache_read"], ju["cache_write"], ju["out"],
                la["judge"],
            )
            return stats
        except Exception as e:
            logger.warning(f"turn_stats: finish failed: {e}")
            return None

    async def build_context(self, user_message: str, recall_query: Optional[str] = None) -> list[ChatMessage]:
        """Build full context: system prompt + memories + history + current message.

        Args:
            user_message: Full message (may include context prefix) for history.
            recall_query: Clean text (without prefix) for memory recall. Falls back to user_message.
        """
        messages = []
        access_level = self.user.get("access_level", "public")
        # The effective access level for memory is the SENDER (who asked) when
        # the channel resolved one in InboundContext.sender_access -- the group
        # member registry, or the WhatsApp DM sender. Otherwise the user record.
        if self._inb() and self._inb().sender_access:
            access_level = self._inb().sender_access

        # 1. System prompt (decorated). Snapshot the epoch it was built from
        # so a mid-turn refresh can be detected between tool rounds.
        prompt = self._decorate_system_prompt(access_level)
        self._ctx_sys_epoch = self._sys_epoch

        messages.append(ChatMessage(role="system", content=prompt))


        # 1b. Runtime time context (ground truth, compact format)
        # Policy: default=SYNE (no tz label), 'server'→SERVER, 'UTC'→UTC
        try:
            cfg = await _load_time_config()
            syne_tz, syne_tz_name = _resolve_tz(cfg['system.timezone'])
            locale = cfg['time.locale']
            fmt_full = cfg['time.format.full']

            # Single base time (UTC) to avoid drift between the three clocks
            base_utc = datetime.now(timezone.utc)
            server_tz = datetime.now().astimezone().tzinfo or timezone.utc
            syne_now = base_utc.astimezone(syne_tz)
            server_now = base_utc.astimezone(server_tz)

            syne_off = _fmt_offset(syne_now.utcoffset())
            server_off = _fmt_offset(server_now.utcoffset())
            same_tz = syne_off == server_off

            syne_c = _fmt_components(syne_now, locale)
            syne_full = _apply_template(fmt_full, syne_c)

            # UTC always English locale
            utc_c = _fmt_components(base_utc, 'en')
            utc_full = _apply_template(fmt_full, utc_c)

            time_lines = [
                '# Current Time (authoritative — DO NOT GUESS)',
                f"SYNE ({syne_tz_name}, UTC{syne_off}): {syne_full} | {syne_c['iso']}",
            ]
            if same_tz:
                time_lines.append("SERVER: same as SYNE")
            else:
                server_c = _fmt_components(server_now, locale)
                server_full = _apply_template(fmt_full, server_c)
                time_lines.append(f"SERVER (UTC{server_off}): {server_full} | {server_c['iso']}")
            time_lines.append(f"UTC: {utc_full} | {utc_c['iso']}")
            time_lines.append("Time policy: default=SYNE (no tz label), 'server'=SERVER+' (Server)', 'UTC'=UTC+' UTC', multiple=answer all")
            # v1.25.01: write a time with its date and zone from the first draft,
            # so the rule checker can match it against a tool timestamp.
            _zl = syne_now.strftime('%Z') or syne_tz_name
            time_lines.append(
                f"Writing times: every time in a reply carries its date and zone in SYNE time, "
                f"e.g. {syne_now.strftime('%Y-%m-%d %H:%M')} {_zl}. Convert a UTC time from a tool "
                f"to SYNE first. To read the clock in shell print the date too: "
                f"date '+%Y-%m-%d %H:%M:%S %Z'.")

            _time_block = '\n'.join(time_lines)
            messages.append(ChatMessage(role='system', content=_time_block,
                                        metadata={'volatile': True}))
            # Same string the checker will judge against — see _last_time_context.
            self._last_time_context = _time_block
        except Exception as e:
            logger.debug(f"Time context injection failed: {e}")

        # 2. Recall relevant memories (with Rule 760 filtering via access_level)
        #    Memory is GLOBAL — all sessions (DM + group) recall from the same pool.
        #    Rule 760 filtering ensures family-private info only goes to family.
        #    History is STRICTLY per-session (enforced by session_id in load_history).
        from .db.models import get_config as _get_recall_config
        recall_limit = await _get_recall_config("memory.recall_limit", 5)
        if isinstance(recall_limit, str):
            recall_limit = int(recall_limit)

        # 2a. Keyword routing — restrict recall to topically relevant categories.
        #     Without this, a large corpus (scripture, case law, ...) wins every
        #     top-K slot on every message regardless of topic. See memory/routing.py.
        _route_include = _route_exclude = None
        try:
            from .memory.routing import resolve as _resolve_routes
            _raw_routes = await _get_recall_config("memory.category_routes", {})
            _route_include, _route_exclude = _resolve_routes(
                recall_query or user_message, _raw_routes
            )
        except Exception as e:
            logger.debug(f"Memory routing skipped: {e}")

        # 2b. Memory recall

        # Query vector for memory recall, embedded lazily: the caller checks
        # recall()'s 2-word floor BEFORE asking, so a bare acknowledgement
        # embeds nothing. The lock stops a duplicate request.
        _qvec: dict = {}
        _qvec_lock = asyncio.Lock()

        async def _shared_query_vector():
            # One bounded attempt (embedding.recall_timeout, no retry). A
            # failure raises EmbeddingUnavailableError and the whole turn is
            # refused (syne.embed_health): a turn must never run silently
            # without memory, and must not hang in minutes of retries.
            async with _qvec_lock:
                if "v" not in _qvec:
                    from . import embed_health as _eh
                    _qtext = recall_query or user_message
                    # Bound the text embedded for recall: embedding thousands
                    # of chars on a CPU Ollama alone missed
                    # embedding.recall_timeout. Keep the END of the text - in
                    # a long message the actual question is usually last.
                    # (Media turns are already shortened to caption + tail of
                    # the analysis in _chat_inner.) The full message still
                    # reaches the model and history.
                    _qmax = int(await _get_recall_config(
                        "embedding.recall_query_max_chars", 1500) or 0)
                    if _qmax > 0 and len(_qtext) > _qmax:
                        logger.info(
                            f"Recall query embed capped (tail): {len(_qtext)} -> {_qmax} chars"
                        )
                        _qtext = _qtext[-_qmax:]
                    _qvec["v"] = await _eh.quick_embed(self.memory.provider, _qtext)
            return _qvec["v"]

        async def _do_memory_recall():
            # Mirror recall()'s own 2-word floor before touching the
            # shared vector. recall() discards a 1-word query anyway, so
            # embedding first would turn today's free turn into a paid
            # one. None here simply leaves recall to its old behaviour.
            _mw = [
                w for w in (recall_query or user_message).strip().split()
                if len(w) > 1
            ]
            _mv = await _shared_query_vector() if len(_mw) >= 2 else None
            _res = await self.memory.recall(
                query=recall_query or user_message,
                query_vector=_mv,
                limit=recall_limit,
                categories=_route_include,
                exclude_categories=_route_exclude,
                user_id=self.user.get("id"),
                requester_access_level=access_level,
            )
            # Fallback (KG-RAG stage 1): a keyword route narrowed recall to
            # its categories and found nothing, or only weak matches ->
            # search again without the category filter. Not done when no
            # route fired (the exclusion keeps large references out of
            # everyday chat, which is what routing is for).
            if _route_include and _mv is not None:
                try:
                    from .memory.hybrid import load_settings as _hy_settings
                    _fs = await _hy_settings()
                    _best = max((m.get("similarity") or 0.0 for m in (_res or [])), default=0.0)
                    if _fs["memory.recall_fallback"] and (
                        not _res or _best < _fs["memory.recall_fallback_min_similarity"]
                    ):
                        _res2 = await self.memory.recall(
                            query=recall_query or user_message,
                            query_vector=_mv,
                            limit=recall_limit,
                            user_id=self.user.get("id"),
                            requester_access_level=access_level,
                        )
                        logger.info(
                            f"Recall fallback: route {_route_include} gave {len(_res or [])} "
                            f"(best {_best:.2f}) -> unfiltered {len(_res2 or [])}"
                        )
                        if _res2:
                            _res = _res2
                except Exception as e:
                    logger.warning(f"Recall fallback skipped: {e}")
            return _res

        # The keyword KG lookup is no longer injected: its
        # relations are old LLM guesses (Riyo, 17 Nov 2026). Only the
        # rule-built chunk links below reach the prompt.
        _t_recall = _ts_time.monotonic()
        memories = await _do_memory_recall()
        graph_lines: list = []
        self._last_recalled_memory_ids = [
            m.get("id") for m in (memories or []) if m.get("id") is not None
        ]
        # 2c. Rule-built KG links of the recalled reference chunks: memory
        #     id -> its 'chunk' entity -> target items -> other chunks. Appended after
        #     the keyword lines; config kg.chunk_link_limit = 0 turns it off.
        if memories:
            try:
                from .memory.graph import recall_chunk_links as _recall_chunk_links
                _link_limit = int(await _get_recall_config("kg.chunk_link_limit", 10) or 0)
                if _link_limit > 0:
                    _links = await _recall_chunk_links(
                        [m.get("id") for m in memories],
                        limit=_link_limit,
                        requester_access_level=access_level,
                    )
                    _have = set(graph_lines or [])
                    graph_lines = list(graph_lines or []) + [
                        _l for _l in _links if _l not in _have
                    ]
            except Exception as e:
                logger.debug(f"Chunk link recall skipped: {e}")
        # 2d. KG recall (KG-RAG stage 2, steps 2+5): entities named in the
        #     message + relations of the recalled memories, 1-2 hops over
        #     relations of the new era only. kg.graph_recall_limit = 0 = off.
        kg_lines: list = []
        try:
            from .memory.kg_recall import recall_kg as _recall_kg
            kg_lines = await _recall_kg(
                recall_query or user_message,
                [m.get("id") for m in (memories or [])],
                session_id=self.session_id,
                requester_access_level=access_level,
            )
        except Exception as e:
            logger.debug(f"KG recall skipped: {e}")
        self._ts_add_latency("recall", _ts_time.monotonic() - _t_recall)

        # 3. Conversation history
        if not self._message_cache:
            await self.load_history()
        # Memory budget X (enforce mode): chunked drop of the oldest messages.
        self._ts_fit_x()
        messages.extend(self._message_cache)

        # 4. Inject recalled memories AFTER history, close to the user message.
        #    This positioning ensures the LLM "sees" memories near the question,
        #    preventing long conversation history from drowning out memory context.
        if memories:
            from .memory.engine import format_relative_time, format_local_time
            # Pick locale from time.locale config (same source as the time context
            # block above). Falls back to 'id' to keep prior behavior intact when
            # config is unreachable.
            try:
                _mem_cfg = await _load_time_config()
                _mem_locale = _mem_cfg['time.locale']
                _mem_tz = _resolve_tz(_mem_cfg['system.timezone'])[0]
            except Exception:
                _mem_locale = 'id'
                _mem_tz = None
            memory_lines = [
                "# Relevant Memories",
                "Your stored facts about the owner and their world. Use these to answer questions.",
                "Each line includes when the memory was stored so you can tell recent events from old ones.",
                "",
            ]
            for mem in memories:
                score = f"(confidence: {mem['similarity']:.0%})"
                rel = format_relative_time(mem.get("created_at"), locale=_mem_locale)
                abs_t = format_local_time(mem.get("created_at"), _mem_tz)
                parts = [x for x in (rel, abs_t) if x]
                when = f" [{', '.join(parts)}]" if parts else ""
                # Conflict flags injected by memory engine (code-enforced)
                conflict_status = mem.get("_conflict_status", "")
                if conflict_status == "conflicted":
                    ref_id = mem.get("_conflicts_with", "?")
                    flag = f" ⚠️ CONFLICTED — superseded by memory #{ref_id}"
                elif conflict_status == "authoritative":
                    flag = " ✅ AUTHORITATIVE"
                else:
                    flag = ""
                memory_lines.append(f"- [{mem['category']}]{when} {mem['content']} {score}{flag}")
            messages.append(ChatMessage(role="system", content="\n".join(memory_lines),
                                        metadata={"volatile": True, "ctx_part": "r_memory"}))
            # Log recalled memories for debugging
            _actual_query = recall_query or user_message
            logger.info(f"Recalled {len(memories)} memories for query: {_actual_query[:80]}")
            for mem in memories[:3]:
                logger.info(f"  Memory #{mem['id']} (sim={mem['similarity']:.3f}): {mem['content'][:60]}")
        else:
            _actual_query = recall_query or user_message
            logger.info(f"No memories recalled for query: {_actual_query[:80]}")

        # 4b. Knowledge graph context (already fetched in parallel above)
        if graph_lines:
            graph_block = "\n".join([
                "# Knowledge Graph",
                "Related entities and relationships from stored knowledge.",
                "",
            ] + graph_lines)
            messages.append(ChatMessage(role="system", content=graph_block,
                                        metadata={"volatile": True, "ctx_part": "r_graph"}))
            logger.info(f"Graph: injected {len(graph_lines)} relations")
        if kg_lines:
            kg_block = "\n".join([
                "# Knowledge Graph (chat & memories)",
                "Facts extracted from earlier chat messages and memories, with their source and date. Older sources may be outdated.",
                "",
            ] + kg_lines)
            messages.append(ChatMessage(role="system", content=kg_block,
                                        metadata={"volatile": True, "ctx_part": "r_graph"}))
            logger.info(f"KG recall: injected {len(kg_lines)} relations")

        # 4d. Memory budget R (enforce mode): drop the weakest recall items.
        self._ts_fit_r(messages)

        # 5. Prune oversized tool results
        # NOTE: user message is already in _message_cache (added by save_message in _chat_inner)
        # Do NOT append it again here — that caused the LLM to see duplicate user messages.
        messages = self.context_mgr.prune_tool_results(messages)

        # 6. Adaptive history reduction — drop oldest 4 non-system messages per
        # iteration until context fits. Gentler than trim_context's emergency drop.
        from .context import estimate_messages_tokens
        _est = estimate_messages_tokens(messages, self.context_mgr.chars_per_token)
        while _est > self.context_mgr.available:
            _new = []
            _skip = 4
            for m in messages:
                if m.role == "system" or _skip <= 0:
                    _new.append(m)
                else:
                    _skip -= 1
            if len(_new) == len(messages):
                break  # nothing left to drop
            messages = _new
            _est = estimate_messages_tokens(messages, self.context_mgr.chars_per_token)
            logger.info(f"Adaptive reduction: {len(messages)} msgs, ~{_est} tokens")

        # Safety net — should rarely trigger after adaptive reduction
        messages = self.context_mgr.trim_context(messages)

        # 7. Ordering guard — the conversation MUST end with the user turn.
        #    A concurrent turn on the same session (see chat()'s 30s stuck-lock
        #    replacement) can interleave writes into _message_cache, landing a
        #    late assistant/tool message AFTER the current user message.
        #    Anthropic rejects that as assistant-prefill ("The conversation must
        #    end with a user message"). Re-anchor the last user message at the
        #    tail instead of failing the whole turn. System blocks (memory /
        #    graph) are ignored here — providers hoist them out anyway.
        _nonsys = [i for i, m in enumerate(messages) if m.role != "system"]
        if _nonsys and messages[_nonsys[-1]].role != "user":
            _lu = next(
                (i for i in reversed(_nonsys) if messages[i].role == "user"), None
            )
            if _lu is not None:
                logger.warning(
                    "Context ordering: non-user tail detected "
                    f"(last={messages[_nonsys[-1]].role}) — re-anchoring last "
                    "user message to the end (concurrent-turn interleave)"
                )
                _m = messages.pop(_lu)
                _n2 = [i for i, m in enumerate(messages) if m.role != "system"]
                messages.insert(_n2[-1] + 1, _m)

        return messages

    def _build_chat_kwargs(self) -> dict:
        """Extract all LLM parameters from self.model_params for provider.chat()."""
        kwargs = {}
        p = self.model_params
        # Int params
        for key in ("thinking_budget", "top_k"):
            v = p.get(key)
            if v is not None:
                kwargs[key] = int(v)
        # Float params
        for key in ("temperature", "top_p", "frequency_penalty", "presence_penalty"):
            v = p.get(key)
            if v is not None:
                kwargs[key] = float(v)
        v = p.get("max_tokens")
        if v is not None:
            kwargs["max_tokens"] = int(v)
        # effort (v1.25.76): only to a driver that takes it
        from .llm.provider import EFFORT_LEVELS
        v = p.get("effort")
        if v in EFFORT_LEVELS and getattr(self.provider, "supports_effort", False) is True:
            kwargs["effort"] = v
        logger.debug(f"chat_kwargs from model_params: {kwargs}")
        return kwargs

    def _clear_pending_consent(self) -> None:
        """Drop any pending consent state on this conversation."""
        self._pending_consent_kind = None
        self._pending_consent_op = None
        self._pending_consent_tool = None
        self._pending_consent_args = {}
        self._pending_consent_hash = ""
        self._pending_consent_at = 0.0

    @_keeps_lock_alive
    async def _maybe_execute_pending_consent(
        self, user_message: str,
    ) -> Optional[str]:
        """Deterministic consent-confirmation bypass — LLM-free.

        If a pending consent (any tool or ability) exists on this conversation
        AND the current user message is a strict "ya"/"yes" (after stripping
        channel metadata), we:
          1. Grant the ConsentStore key for the pending (tool, args).
          2. Dispatch through the correct registry (tools or abilities) with
             conv=self so the gate short-circuits on the just-granted key.
          3. Save the turn (user reply + tool result) to the transcript.
          4. Return the result to the caller.

        The LLM is NEVER invoked for this turn — that's the whole point. Every
        one of the deny paths below returns None so control falls back to the
        normal LLM flow:
          - no pending consent
          - pending older than 120 s (matches other confirm TTLs)
          - reply not exactly ya/yes
          - security.consent_enabled False
          - agent/manager unreachable
          - unknown pending kind
        """
        import time as _time

        pending_kind = self._pending_consent_kind
        pending_op = self._pending_consent_op
        pending_tool = self._pending_consent_tool
        pending_args = self._pending_consent_args or {}
        pending_hash = self._pending_consent_hash
        pending_at = self._pending_consent_at
        if not pending_kind or not pending_tool or not pending_at:
            logger.debug(
                f"Consent bypass skip (no pending): kind={pending_kind}, "
                f"tool={pending_tool}, at={pending_at}"
            )
            return None
        # TTL 120s — same as sudo-guard, keeps confirm windows uniform.
        _age = _time.time() - pending_at
        if _age > 120:
            logger.info(
                f"Consent bypass: pending expired (age={_age:.1f}s > 120s), "
                f"tool={pending_tool}, hash={pending_hash}"
            )
            self._clear_pending_consent()
            return None

        from .consent import (
            last_reply_token, make_key, canonical_payload, DEFAULT_CONSENT_ENABLED,
            is_always_gate,
        )
        token = last_reply_token(user_message)
        if token not in ("ya", "yes"):
            logger.debug(
                f"Consent bypass skip: token={token!r} (raw={user_message[:80]!r})"
            )
            return None
        logger.info(
            f"Consent bypass firing: tool={pending_tool}, hash={pending_hash}, "
            f"token={token!r}, session={self.session_id}"
        )

        # Feature flag last so a lingering pending on a consent-off instance
        # doesn't accidentally intercept legit user text.
        #
        # Carve-out mirrors consent.check_and_hold: an ALWAYS_GATE_TOOLS pending
        # is created even while the switch is OFF, so its "ya" MUST still be
        # honoured here. Without this the owner sees buttons, presses Yes, and
        # nothing happens — the gate would hold the call forever.
        try:
            from .db.models import get_config as _get_config
            enabled = await _get_config("security.consent_enabled", DEFAULT_CONSENT_ENABLED)
        except Exception:
            enabled = DEFAULT_CONSENT_ENABLED
        if not enabled and not is_always_gate(pending_tool, pending_args):
            return None

        agent = getattr(self._mgr, "_agent", None) if self._mgr else None
        if agent is None:
            logger.error(
                f"Consent bypass: no agent ref via manager for session {self.session_id}; "
                "clearing pending and falling back to LLM path"
            )
            self._clear_pending_consent()
            return None

        access_level = self.user.get("access_level", "public")
        sid = str(self.session_id)
        uid = str(self.user.get("id", ""))

        # Grant the exact key BEFORE dispatch so the gate in the registry sees
        # an existing grant and short-circuits to the run path — no recursive
        # "held" prompt.
        payload = canonical_payload(pending_tool, pending_args)
        ckey = make_key(uid, sid, op=(pending_op or "x"), target=pending_tool, payload=payload)
        try:
            agent._consent.grant(ckey)
        except Exception as e:
            logger.error(f"Consent bypass: grant failed: {e}")

        # Persist the user's "ya" so the transcript reflects reality even
        # though the LLM never processed this turn. Do it BEFORE running so
        # a dispatch crash doesn't lose the confirmation record.
        try:
            await self.save_message("user", user_message)
        except Exception as e:
            logger.warning(f"Consent bypass: save_message('user') failed: {e}")

        # Clear pending BEFORE dispatch so a slow tool + a second incoming
        # "ya" cannot double-fire.
        self._clear_pending_consent()

        logger.info(
            f"Consent bypass: granting + running {pending_kind}={pending_tool} "
            f"hash={pending_hash} (session={sid}, user={uid})"
        )

        result_str = ""
        try:
            if pending_kind == "tool":
                tool_result = await self.tools.execute(
                    pending_tool,
                    dict(pending_args),
                    access_level,
                    provider=self.provider,
                    conv=self,
                )
                result_str = str(tool_result)
            elif pending_kind == "ability" and self.abilities is not None:
                ability_context = {
                    "user_id": self.user.get("id"),
                    "session_id": self.session_id,
                    "access_level": access_level,
                    "config": (self.abilities.get(pending_tool).config or {}) if self.abilities.get(pending_tool) else {},
                    "workspace": getattr(self._mgr, "workspace_outputs", None) if self._mgr else None,
                    "_registry": self.abilities,
                    "conv": self,
                    "scheduled": False,
                }
                # a node CLI session runs it where the tool loop would have
                # (review of v1.24.69): on the node, or relayed
                _on_node = await self._execute_ability_for_node(
                    pending_tool, dict(pending_args), ability_context)
                if _on_node is not None:
                    result_str = str(_on_node)
                else:
                    ability_result = await self.abilities.execute(
                        pending_tool, dict(pending_args), ability_context,
                    )
                    if ability_result.get("success"):
                        result_str = str(ability_result.get("result", ""))
                    else:
                        result_str = f"Error: {ability_result.get('error', 'Unknown error')}"
            else:
                result_str = f"Error: cannot dispatch pending {pending_kind}/{pending_tool}"
        except Exception as e:
            logger.error(f"Consent bypass dispatch failed: {e}", exc_info=True)
            result_str = f"Error running action after consent: {e}"
        finally:
            # Single-use grant (root fix for consent double-exec): revoke the
            # grant immediately after dispatch. If the transcript surgery below
            # fails to resolve the LLM's original tool_use, the LLM may re-emit
            # the identical payload next turn — without this revoke that re-emit
            # hits the still-cached grant and runs a SECOND time with no prompt.
            # Revoking here forces the re-emit back through the consent gate.
            try:
                agent._consent.revoke(ckey)
            except Exception as _e:
                logger.warning(f"Consent bypass: revoke failed: {_e}")

        # Record this dispatch so an identical re-emit inside the LLM
        # continuation below replays this result instead of re-gating.
        # The grant was revoked in the finally block above (single-use),
        # so without this the re-emit falls straight back into the gate.
        try:
            self._consent_recent_runs[pending_hash] = {
                "tool": pending_tool,
                "result": result_str,
                "at": _time.time(),
            }
            if len(self._consent_recent_runs) > 16:
                _ordered = sorted(
                    self._consent_recent_runs.items(),
                    key=lambda kv: kv[1].get("at", 0),
                )
                for _k, _ in _ordered[: len(self._consent_recent_runs) - 16]:
                    self._consent_recent_runs.pop(_k, None)
        except Exception as _e:
            logger.warning(f"Consent bypass: replay record failed: {_e}")

        # ─── Transcript surgery ────────────────────────────────────────────
        # When the gate held earlier, the tool loop saved the "balas ya"
        # PROMPT as the tool_result for the LLM's original tool_use (with
        # the LLM-issued tool_call_id, adjacent to the tool_use). We now
        # OVERWRITE that same row with the ACTUAL result. Two wins:
        #   1. Anthropic's sanitizer (which drops orphan tool_results whose
        #      tool_use_id doesn't match a preceding tool_use) keeps this
        #      pair — the LLM will see the real output on the next turn
        #      instead of the stale "balas ya" prompt.
        #   2. No infinite re-invocation loop: the LLM never re-issues the
        #      same tool because from its point of view the tool already
        #      ran with a real result.
        # We locate the row by walking _message_cache in reverse for the
        # first tool-role message whose metadata.tool_name matches the
        # pending tool. The "balas ya" prompt is almost always the most
        # recent tool message for this tool name at this point in the
        # session (bypass ran less than TTL seconds after the hold), so
        # this heuristic is robust in practice. If no match is found we
        # fall back to appending a fresh tool message.
        _scripted = scripted_consent_reply(pending_tool, result_str, pending_args)
        _patched = False
        try:
            _patched = await self._patch_held_tool_result(
                pending_tool, pending_hash,
                consent_approved_result(pending_hash, result_str,
                                        sent_reply=_scripted or ""),
            )
        except Exception as e:
            logger.warning(f"Consent bypass: patch_held_tool_result failed: {e}")

        if not _patched:
            # Surgery couldn't find the held row. With the assistant(tool_use)
            # now correctly persisted during the tool loop, this branch should
            # be extremely rare. Log for observability.
            logger.warning(
                f"Consent bypass: surgery failed to locate held row for "
                f"tool={pending_tool} hash={pending_hash!r}. Continuation "
                f"will run without the actual output paired to the LLM's "
                f"original tool_use — the LLM will likely re-issue the "
                f"tool_use next turn."
            )

        # Scripted reply (Riyo, 6 Des 2026): for SCRIPTED_CONSENT_TOOLS the
        # Yes click is announced by code with a fixed line. v1.24.77: the
        # LLM continuation below still runs (the tool row tells it the line
        # was sent) so the rest of the earlier request is not lost; the
        # line is put in front of whatever it adds.
        if _scripted is not None:
            logger.info(f"Consent bypass: scripted line for {pending_tool}, continuing")

        # ─── LLM continuation ───────────────────────────────────────────────
        # This is what makes multi-step workflows finish. After surgery,
        # the transcript now shows:
        #     Assistant: [tool_use cat file.py, id=abc]
        #     Tool:      [ACTUAL output] (id=abc, properly paired)
        #     Assistant: [previous "waiting for consent" text]
        #     User:      "ya"
        # A fresh _chat_inner turn feeds this to the LLM. It sees the real
        # cmd1 output (not the stale "balas ya" prompt — that's what
        # _patch_held_tool_result overwrote) and can plan cmd2 naturally.
        # Each subsequent op=x call still hits the consent gate on its own
        # — but the LLM won't re-issue cmd1 because from its point of view
        # cmd1 already succeeded.
        #
        # We prime _last_saved_hash so _chat_inner's internal
        # save_message("user", user_message) is deduplicated with the
        # "ya" bypass just saved. Fallback to canned response if the
        # continuation crashes.
        import hashlib as _hashlib, json as _json
        _ya_hash = _hashlib.md5(
            f"user:{user_message}:".encode()
        ).hexdigest()
        self._last_saved_hash = _ya_hash

        # The tool already ran via the consent-bypass path above; this
        # continuation only summarizes it. Flag it one-shot so the phantom-
        # action guard in _chat_inner does not flag the summary as fake.
        self._tool_ran_via_bypass = True
        try:
            from . import tool_trace as _tt
            self._tool_trace_carry = [_tt.entry(
                pending_tool, dict(pending_args or {}), result_str,
                ok=not str(result_str).lstrip().startswith("Error"))]
        except Exception:
            self._tool_trace_carry = None
        # The scripted line is what the user sees in front of the
        # continuation: _chat_inner saves that merged text, not a bare
        # NO_REPLY (review of v1.24.77).
        self._scripted_prefix = _scripted
        self._consent_followup_pending = True
        try:
            llm_response = await self._chat_inner(user_message, message_metadata=None)
            if _scripted is not None:
                return merge_scripted_continuation(_scripted, llm_response)
            if llm_response:
                _has_marker = "[[CONSENT_BUTTONS:hash=" in llm_response
                _preview = llm_response[:200].replace("\n", " ⏎ ")
                logger.info(
                    f"Consent bypass continuation returned {len(llm_response)} chars, "
                    f"contains_marker={_has_marker}, "
                    f"post_pending_hash={self._pending_consent_hash!r}, "
                    f"preview={_preview!r}"
                )
                return llm_response
            logger.warning(
                "Consent bypass continuation returned empty response — "
                "falling back to canned reply with raw output"
            )
        except Exception as e:
            logger.error(
                f"Consent bypass continuation failed: {e}", exc_info=True
            )
        finally:
            self._scripted_prefix = None
            self._consent_followup_pending = False

        if _scripted is not None:
            # Continuation crashed: the fixed line still reports the action.
            try:
                await self.save_message("assistant", _scripted)
            except Exception as e:
                logger.warning(f"Consent bypass: save scripted reply failed: {e}")
            return _scripted

        # Fallback: LLM turn crashed or returned nothing — at least surface
        # the raw tool output so the owner still sees what actually ran.
        head = f"✅ Consent granted (`{pending_hash}`). Ran: `{pending_tool}`"
        # Same MEDIA: trust rule as the normal path: only _MEDIA_TOOLS may hand
        # the channel a file to upload; any other output is plain text.
        if pending_tool not in _MEDIA_TOOLS:
            from .communication.outbound import strip_media_lines
            result_str = strip_media_lines(result_str)
        return f"{head}\n\n{result_str}"

    @_keeps_lock_alive
    async def _consent_followup(self, response, context, tool_schemas,
                                access_level, chat_kwargs):
        """One forced round after Yes when the reply only reported.

        The model either does the steps left of the earlier request (tool
        calls run here) or answers CONSENT_ALL_DONE, and then the first
        reply stands."""
        draft = response.content or ""
        logger.info(f"Consent follow-up: reply after Yes only reports ({draft[:80]!r}), forcing the rest")
        ctx = list(context)
        ctx.append(ChatMessage(role="assistant", content=draft))
        ctx.append(ChatMessage(role="user", content=CONSENT_FOLLOWUP_NOTE + REWRITE_NOTE))
        new = await self._llm_call(
            "consent_followup", messages=ctx,
            tools=tool_schemas if tool_schemas else None,
            stream_callbacks=None, **chat_kwargs,
        )
        ran_tools = bool(new.tool_calls)
        if ran_tools:
            new = await self._handle_tool_calls(new, ctx, access_level, tool_schemas)
        text = (new.content or "").strip()
        if getattr(self, "_pending_consent_hash", ""):
            return new  # the next step needs its own Yes
        if not text or is_all_done(text):
            if not ran_tools:
                logger.info("Consent follow-up: nothing left, first reply stands")
                return response
            # Work was done in this round: the first reply would hide it
            # (review 28 Dec 2026). Ask for the outcome, no tools.
            logger.info("Consent follow-up: tools ran then ALL_DONE, asking for the outcome")
            ctx2 = list(ctx)
            ctx2.append(ChatMessage(role="assistant", content=text or CONSENT_ALL_DONE))
            ctx2.append(ChatMessage(role="user", content=CONSENT_OUTCOME_NOTE + REWRITE_NOTE))
            try:
                out = await self._llm_call(
                    "consent_followup", messages=ctx2, tools=None,
                    stream_callbacks=None, **chat_kwargs,
                )
                out_text = (out.content or "").strip()
            except Exception as e:
                logger.warning(f"Consent follow-up: outcome call failed: {e}")
                out_text = ""
            if out_text and not is_all_done(out_text):
                import dataclasses as _dc
                return _dc.replace(new, content=out_text)
            return response
        return new

    async def _patch_held_tool_result(
        self, tool_name: str, expected_hash: str, actual_result: str,
    ) -> bool:
        """Rewrite the most recent held-prompt tool_result for `tool_name`
        to the actual replay output — both in DB and in _message_cache.

        Returns True if a row was patched. Returns False if no candidate
        was found (caller falls back to appending a new tool message).
        Only matches messages whose content contains the pending hash so
        we can't clobber a legitimate real tool_result by accident.
        """
        from .consent import CONSENT_BUTTON_MARKER
        # Walk cache in reverse for the first tool-role hit whose metadata
        # names our tool AND whose content still carries the hash marker
        # (i.e. it was the held prompt, not a real prior tool_result).
        # STRICT: require the SPECIFIC pending hash to be in body. A generic
        # marker match would clobber a stale held row from a different pending.
        target_idx = None
        _tool_rows_seen = 0
        for i in range(len(self._message_cache) - 1, -1, -1):
            m = self._message_cache[i]
            if m.role != "tool":
                continue
            _tool_rows_seen += 1
            # NOTE: we deliberately do NOT gate on metadata.tool_name here.
            # Held rows are saved with the LLM-issued tool name (e.g. 'shell')
            # while the consent gate tracks the canonical name (e.g. 'exec'),
            # so a name comparison produces false negatives and re-loops the
            # tool. The marker+hash below is already a globally-unique key for
            # exactly one held-prompt row, so it is sufficient and safe.
            body = m.content or ""
            if (CONSENT_BUTTON_MARKER + expected_hash) in body:
                target_idx = i
                break
        if target_idx is None:
            logger.warning(
                f"patch_held_tool_result: NO MATCH for tool={tool_name} "
                f"expected_hash={expected_hash!r} in {len(self._message_cache)} cache msgs "
                f"({_tool_rows_seen} tool rows scanned). LLM will see synthetic-ID "
                f"orphan tool_result that the sanitizer WILL drop — this is why "
                f"'output tidak sampai ke LLM'."
            )
            return False

        target_msg = self._message_cache[target_idx]
        old_content = target_msg.content or ""
        target_msg.content = actual_result
        _tool_call_id_preview = (target_msg.metadata or {}).get("tool_call_id", "<missing>")
        logger.info(
            f"patch_held_tool_result: PATCHED cache[{target_idx}] tool={tool_name} "
            f"hash={expected_hash!r} tool_call_id={_tool_call_id_preview!r} "
            f"old_len={len(old_content)} new_len={len(actual_result)}"
        )

        # Mirror to DB. Use the metadata's tool_call_id (if present) plus
        # role + session to pinpoint the row. Fall back to matching by
        # exact old content within this session.
        tool_call_id = (target_msg.metadata or {}).get("tool_call_id") or ""
        try:
            from .db.connection import get_connection
            async with get_connection() as conn:
                if tool_call_id:
                    await conn.execute(
                        """
                        UPDATE messages
                        SET content = $1
                        WHERE id = (
                            SELECT id FROM messages
                            WHERE session_id = $2
                              AND role = 'tool'
                              AND (metadata->>'tool_call_id') = $3
                            ORDER BY id DESC
                            LIMIT 1
                        )
                        """,
                        actual_result, self.session_id, tool_call_id,
                    )
                else:
                    await conn.execute(
                        """
                        UPDATE messages
                        SET content = $1
                        WHERE id = (
                            SELECT id FROM messages
                            WHERE session_id = $2
                              AND role = 'tool'
                              AND content = $3
                            ORDER BY id DESC
                            LIMIT 1
                        )
                        """,
                        actual_result, self.session_id, old_content,
                    )
        except Exception as e:
            # DB write failed — cache is already patched, so the CURRENT
            # session sees the fix. Only future reloads would see stale
            # content. Log loudly so operators notice.
            logger.error(
                f"patch_held_tool_result: DB update failed for session "
                f"{self.session_id}, tool={tool_name}: {e}"
            )
        return True

    def _busy(self):
        """Context manager: one LLM call or tool in flight (see _LOCK_IDLE_S)."""
        return _lock_activity(self)

    def _lock_stuck(self) -> bool:
        idle = _ts_time.monotonic() - float(getattr(self, "_last_activity", 0.0) or 0.0)
        limit = _LOCK_BUSY_MAX_S if (getattr(self, "_inflight", 0) or 0) > 0 else _LOCK_IDLE_S
        return idle >= limit

    @staticmethod
    def _drop_acquire(acq, lock) -> None:
        """Abandon a pending lock.acquire(); release it if it already won."""
        if acq.done():
            if not acq.cancelled() and acq.exception() is None:
                lock.release()
        else:
            acq.cancel()

    async def _acquire_turn_lock(self) -> asyncio.Lock:
        """Wait for the session lock in arrival order; return the lock acquired.

        There is no fixed limit: the wait lasts as long as the turn holding
        the lock shows activity (_lock_stuck). A stuck holder's lock is
        replaced. The caller releases the returned lock, not self._lock,
        which a later waiter may replace.
        """
        lock = self._lock
        if lock.locked():
            logger.warning(
                f"Session {self.session_id}: lock is held, waiting while the current turn is active..."
            )
        while True:
            acq = asyncio.ensure_future(lock.acquire())
            try:
                while True:
                    done, _ = await asyncio.wait({acq}, timeout=_LOCK_POLL_S)
                    if done:
                        acq.result()
                        if self._lock is not lock:
                            # Won a lock another waiter already replaced: the
                            # turn on the new lock may be running. Give this
                            # one back (_drop_acquire below) and queue on the
                            # new lock.
                            break
                        self._last_activity = _ts_time.monotonic()
                        return lock
                    if self._lock is not lock or self._lock_stuck():
                        break
            except BaseException:
                self._drop_acquire(acq, lock)
                raise
            self._drop_acquire(acq, lock)
            if self._lock is lock:
                logger.error(
                    f"Session {self.session_id}: lock holder shows no LLM/tool activity "
                    f"(idle {_LOCK_IDLE_S:.0f}s, or one call over {_LOCK_BUSY_MAX_S:.0f}s), "
                    f"replacing with new lock"
                )
                new = asyncio.Lock()
                await new.acquire()
                self._lock = new
                self._processing = False
                self._inflight = 0
                self._last_activity = _ts_time.monotonic()
                return new
            # Another waiter replaced a stuck lock: queue behind it on the new one.
            lock = self._lock

    async def chat(self, user_message: str, message_metadata: Optional[dict] = None) -> str:
        """Process a user message and return agent response.

        Args:
            user_message: The user's text message
            message_metadata: Optional metadata (e.g. {"image": {"mime_type": "...", "base64": "..."}})
        """
        # Wait for the session lock (_acquire_turn_lock): turns run one at a
        # time in arrival order. Release THIS lock at the end, not self._lock,
        # which a later waiter may replace.
        _my_lock = await self._acquire_turn_lock()
        logger.debug(f"Session {self.session_id}: lock acquired")
        try:
            # Reset per-turn state
            self._pending_media: list[str] = []
            # Per-turn cache of raw media input (image / audio / document).
            # Populated by _ability_first_preprocess as it walks INPUT_TYPES,
            # BEFORE that function strips the raw bytes from metadata on a
            # successful ability run. Read by _handle_tool_calls to auto-fill
            # image_base64 / audio_base64 / document_base64 when the LLM
            # emits image_analysis(...) / audio_transcription(...) / etc.
            # without providing pixels itself. Reset each turn (this line).
            self._cached_input_data: dict = {}
            self._message_metadata = message_metadata
            self._turn_inbound = (message_metadata or {}).get("inbound") or self.inbound
            # the user's own words this turn: chess plays only a move written here
            self._turn_user_text = user_message or ""
            CURRENT_CONVERSATION.set(self)
            # Provenance taint: seed from this turn's INPUT (image / uploaded
            # file / URL). May also flip True later if an untrusted tool runs
            # mid-turn (see taint-set after tool/ability dispatch). The consent
            # gate reads this to decide whether owner/family skip applies.
            self._turn_untrusted = self._detect_untrusted(user_message, message_metadata)
            # True when the reply sent differs from the streamed first draft
            # (rewritten or tagged by _verify_and_rewrite): streaming channels
            # (CLI, node) then show the final reply too.
            self._last_reply_revised = False
            self._processing = True
            try:
                # ─── Deterministic consent-confirmation bypass ───
                # Runs INSIDE the lock so bypass's tool dispatch + LLM
                # continuation are serialized with any concurrent chat()
                # calls on this session. The bypass will either:
                #   - replay the pending call, feed the actual output back
                #     to the LLM via _chat_inner("ya"), and return the LLM's
                #     continuation response, OR
                #   - short-circuit (no pending, TTL expired, wrong token,
                #     etc.) → we fall through to the normal LLM path with
                #     `user_message` as the input.
                _bypass_response = await self._maybe_execute_pending_consent(user_message)
                if _bypass_response is not None:
                    return _bypass_response
                try:
                    return await self._chat_inner(user_message, message_metadata)
                except EmbeddingUnavailableError:
                    # The turn was refused (embedding slow or down). The
                    # saved user message is KEPT: it is real input, often
                    # carrying an image analysis that cannot be recreated,
                    # and the next turn must still see it. Deleting it (only
                    # right for a provider content refusal, below) lost such
                    # turns for good. ConversationManager sends the notice.
                    raise
                except LLMBadRequestError as e:
                    # Provider rejected the request — most likely a safety
                    # refusal triggered by the just-saved user message.
                    # Remove it from history so it cannot poison subsequent
                    # turns (visible chat window is unaffected).
                    logger.error(
                        f"Provider rejected request: {type(e).__name__}: {e}",
                        exc_info=True,
                    )
                    if await self._delete_last_user_message():
                        from .communication.errors import classify_error, model_tag
                        _model = model_tag(self.provider)
                        _access = self.user.get("access_level", "public")
                        if self._inb() and self._inb().sender_access:
                            _access = self._inb().sender_access
                        return classify_error(e, model=_model, access_level=_access,
                                              is_dm=not getattr(self, "is_group", False))
                    raise
            finally:
                self._processing = False
                # NOTE: uploads are intentionally NOT deleted here.
                #
                # The old behaviour (b798fe3, "Option B") removed every path in
                # _temp_upload_paths at end of turn, treating workspace/uploads/
                # as pure per-turn staging. That was superseded by fab5e4b,
                # which introduced workspace.retention_days (default 30) and a
                # daily scheduler sweep covering uploads/, temp/ and outputs/.
                #
                # The two collided: per-turn deletion won, so uploaded photos
                # never survived long enough for the retention policy to mean
                # anything. A photo referenced a few minutes later — or in the
                # next turn — was already gone, even though the operator had
                # configured 30 days of retention.
                #
                # Retention is now owned solely by the scheduler sweep. The
                # _temp_upload_paths metadata key is still populated by the
                # channel layer (telegram.py) and left in place for callers
                # that want to know which files this turn staged; nothing in
                # this layer acts on it any more.
        finally:
            try:
                _my_lock.release()
            except RuntimeError:
                pass  # lock already released or replaced

    async def _chat_inner(self, user_message: str, message_metadata: Optional[dict] = None) -> str:
        """Inner chat logic. Wrapped by chat() with try/finally for _processing flag."""
        await self._ts_begin()
        # A consent-bypass continuation carries the approved call that ran
        # just before this turn opened.
        self._tool_trace = list(getattr(self, "_tool_trace_carry", None) or [])
        self._tool_trace_carry = None
        # v1.25.10: tool calls of earlier turns end where this turn starts.
        self._reuse_turn_start = datetime.now(timezone.utc)
        self._earlier_trace_cache = None

        # ═══════════════════════════════════════════════════════════════
        # ABILITY-FIRST PRE-PROCESSING
        # For any input type (image, audio, document, etc.):
        #   1. Try matching ability's pre_process() first
        #   2. If ability succeeds → inject result as text, strip raw input
        #   3. If ability fails → its error is raised as-is (nothing takes over)
        #   4. If no ability handles the input → native LLM capability
        # This applies to ALL abilities (bundled + self-created).
        # ═══════════════════════════════════════════════════════════════
        _pre_media_text = user_message
        if message_metadata:
            user_message, message_metadata = await self._ability_first_preprocess(
                user_message, message_metadata
            )

        # Save user message (redact credentials from history if flagged)
        if message_metadata and message_metadata.get("has_credential"):
            from .security import redact_content_output
            await self.save_message("user", redact_content_output(user_message), defer_embed=True)
        else:
            await self.save_message("user", user_message, defer_embed=True)

        # Attach media metadata (image/audio/doc) to the cached message for LLM context.
        # This is NOT persisted to DB — only needed for the current turn.
        if message_metadata and self._message_cache:
            media_meta = {}
            for key in ("image", "audio", "document"):
                if key in message_metadata:
                    media_meta[key] = message_metadata[key]
            if media_meta:
                self._message_cache[-1] = ChatMessage(
                    role="user",
                    content=self._message_cache[-1].content,
                    metadata=media_meta,
                )

        # Build context — use original text (without context prefix) for memory recall
        recall_query = (message_metadata or {}).get("original_text")
        if recall_query is None:
            recall_query = user_message
            if (
                user_message != _pre_media_text
                and user_message.startswith(_pre_media_text)
            ):
                # Media turn (photo/album/document): the caption - the
                # actual question - sits before the appended analysis.
                # Recall on the caption text plus only the TAIL of the
                # analysis, so neither is cut off by the embed cap.
                from .db.models import get_config as _get_media_cfg
                _tail_n = int(await _get_media_cfg(
                    "embedding.recall_media_tail_chars", 1000) or 0)
                _added = user_message[len(_pre_media_text):]
                recall_query = _pre_media_text
                if _tail_n > 0 and _added.strip():
                    recall_query = f"{_pre_media_text}\n\n{_added[-_tail_n:]}"
                logger.info(
                    f"Media recall query: caption part {len(_pre_media_text)} + "
                    f"analysis tail {min(len(_added), max(_tail_n, 0))} of {len(_added)} chars"
                )
        # Recall embeds its query first; only then start the user row's
        # history embed, so the two never queue on the single-request
        # Ollama ahead of the 10s recall budget. A refused turn holds it
        # back: embedded at once, a long row made the user's retry time
        # out too (v1.23.14).
        self._recall_busy = True
        try:
            context = await self.build_context(user_message, recall_query=recall_query)
        except EmbeddingUnavailableError:
            self._recall_busy = False
            self._hold_deferred_embed()
            raise
        except BaseException:
            self._recall_busy = False
            self._flush_deferred_embed()
            raise
        self._recall_busy = False
        self._flush_deferred_embed()
        self._ts_mark_base(context)

        # Log context usage
        usage = self.context_mgr.get_usage(context)
        logger.debug(f"Context: {usage['used_tokens']} tokens ({usage['usage_percent']}%)")

        # Get available tools + abilities
        access_level = self.user.get("access_level", "public")
        
        # Tool access is based on the SENDER when the channel resolved one
        # (group member registry, WhatsApp DM sender), not the cached session
        # user -- a session can carry messages from more than one person.
        if self._inb() and self._inb().sender_access:
            access_level = self._inb().sender_access

        # SECURITY (Groups): tools are sender-based, but owner-only tools stay DM-only.
        # We enforce DM-only for owner tools by filtering them out from tool schemas below.
        effective_access_level = access_level
        
        tool_schemas = self.tools.to_openai_schema(effective_access_level)
        if self.abilities:
            tool_schemas = tool_schemas + self.abilities.to_openai_schema(effective_access_level)

        # Node session: the node's own tools run on that machine, not on the
        # server, so every non-blocked level gets them (v1.24.21). Server-side
        # tools keep following the level. New list: the registry caches it.
        if effective_access_level != "blocked" and self._get_node_connection():
            _have = {s["function"]["name"] for s in tool_schemas}
            _extra = []
            for _tn in sorted(_NODE_TOOLS):
                _t = self.tools.get(_tn)
                if _t and _t.enabled and not _t.hidden and _tn not in _have:
                    _extra.append({
                        "type": "function",
                        "function": {
                            "name": _t.name,
                            "description": _t.description,
                            "parameters": _t.parameters,
                        },
                    })
            if _extra:
                tool_schemas = tool_schemas + _extra
        
        # Additional filter: remove owner-only tools entirely in group context
        if self.is_group and should_filter_tools_for_group(self.is_group):
            # Build ability permission map so abilities aren't wrongly filtered as owner-only
            ability_perms = {}
            if self.abilities:
                for ab in self.abilities._abilities.values():
                    ability_perms[ab.name] = ab.permission
            tool_schemas = filter_tools_for_group(tool_schemas, extra_permissions=ability_perms)

        # Tool routing removed: send the full access-level-filtered toolset every
        # turn. Prior regex routing (_TOOL_SIGNALS) was lossy — English/paraphrase
        # gaps meant the LLM sometimes did not see meta-tools like update_soul or
        # memory_delete and would tell the user "I don't have that tool" while
        # the tool actually existed. Worse, the routing varied the toolset
        # turn-to-turn, destabilising the model's mental map of its own
        # capabilities and feeding tool-name hallucinations, AND it killed the
        # Anthropic prompt-cache breakpoint on system+tools (that cache pays for
        # itself many times over per session). Now: stable, correct, cheaper.
        logger.debug(f"Toolset: {len(tool_schemas)} tools (routing dropped)")

        # Call LLM with all params from model registry.
        # Retry once on *empty* non-tool responses — some providers occasionally
        # return "" with no tool_calls, which would otherwise surface as a
        # channel-level fallback message.
        # Google driver already retries empty streams internally — skip conversation-level retry
        chat_kwargs = self._build_chat_kwargs()
        response = None
        max_attempts = 1 if self.provider.name in ("google", "vertex") else 3
        for attempt in range(max_attempts):
            # Auto-retry on vague 400 errors (e.g. concurrent KG extraction)
            _vague_retries = 3
            for _vague_attempt in range(_vague_retries):
                try:
                    response = await self._llm_call(
                        "initial",
                        messages=context,
                        tools=tool_schemas if tool_schemas else None,
                        stream_callbacks=self.stream_callbacks,
                        **chat_kwargs,
                    )
                    break  # success
                except (RuntimeError, LLMBadRequestError) as _re:
                    _msg = str(_re)
                    _is_vague = '"message":"Error"' in _msg or '"message": "Error"' in _msg
                    if _is_vague and _vague_attempt < _vague_retries - 1:
                        logger.warning(f"Vague 400 error, retrying in 2s ({_vague_attempt + 1}/{_vague_retries})")
                        await asyncio.sleep(2.0)
                        continue
                    raise  # not vague or last attempt — let outer handler deal with it

            # Check for auth failures (expired OAuth tokens etc.)
            auth_failure = getattr(self.provider, '_auth_failure', None)
            if auth_failure:
                logger.warning(f"Provider auth failure: {auth_failure}")
                # Notify once, then clear
                self.provider._auth_failure = None
                await self.save_message("assistant", f"⚠️ {auth_failure}")
                return f"⚠️ {auth_failure}"

            # Stop retrying if we got tool calls or any non-whitespace content
            # that was not cut off at the output limit (v1.25.76).
            from .llm.provider import cut_off, cut_off_note, attach_note
            _cut = cut_off(response)
            if (response.tool_calls) or ((response.content or "").strip() and not _cut):
                break
            if _cut and attempt < max_attempts - 1:
                logger.warning(f"Initial reply cut off at the output limit "
                               f"(out={response.output_tokens}); retrying with a note")
                attach_note(context, cut_off_note(response))

            # A provider *refusal* (Anthropic safety) returns empty content
            # with stop_reason=refusal. Retrying is pointless — the same
            # input will be refused again. Break out now and handle below.
            if getattr(response, "stop_reason", None) == "refusal":
                logger.warning("LLM refused the request (stop_reason=refusal); not retrying")
                break

            if attempt < max_attempts - 1:
                logger.warning(
                    f"LLM returned empty content (no tool calls). Retrying after 1s (attempt {attempt + 1}/{max_attempts})..."
                )
                # Last retry: disable thinking so all output goes to text
                if attempt == max_attempts - 2:
                    chat_kwargs["thinking_budget"] = 0
                    chat_kwargs.pop("top_p", None)
                    chat_kwargs.pop("top_k", None)
                    logger.info("Final empty retry: thinking disabled")
                await asyncio.sleep(1.0)

        # Provider refusal with no usable content — raise so chat()'s
        # wrapper removes the triggering user message from history (it would
        # otherwise poison every subsequent turn). Only when there is truly
        # nothing to show: a refusal that still produced tool calls or text
        # is handled normally below.
        if (getattr(response, "stop_reason", None) == "refusal"
                and not response.tool_calls
                and not (response.content or "").strip()):
            raise LLMBadRequestError(
                f"Provider refused the request (stop_reason=refusal, model={response.model})"
            )

        # Handle tool calls
        logger.info(f"LLM response: content={len(response.content or '')} chars, tool_calls={len(response.tool_calls) if response.tool_calls else 0}, model={response.model}")
        # Capture BEFORE _handle_tool_calls: the final response it returns always
        # has empty .tool_calls (the closing answer doesn't call another tool), so
        # checking response.tool_calls afterwards can't tell "no tool ran" apart
        # from "tool ran, now summarizing". This flag preserves that distinction.
        # A tool that ran via the consent-bypass path executed in a PRIOR
        # turn; this continuation only summarizes it. Consume the one-shot
        # flag so the phantom guard below does not flag the summary (fixes
        # "push sukses" false-positive on bypass continuations, 13 Jul 2026).
        _bypass_ran = getattr(self, "_tool_ran_via_bypass", False)
        self._tool_ran_via_bypass = False
        tools_ran_this_turn = bool(response.tool_calls) or _bypass_ran
        if response.tool_calls:
            logger.info(f"Tool calls: {[tc.get('name') for tc in response.tool_calls]}")
            response = await self._handle_tool_calls(response, context, access_level, tool_schemas)

        # Phantom-action detection is now a HARD RULE (NO_PHANTOM_ACTION) judged
        # by the rule-checker below, which is fed the authoritative
        # tools_ran_this_turn signal so it can tell a genuine post-tool summary
        # ("push sukses" after a real push) from a bare unbacked claim. This
        # replaces the old standalone regex/LLM phantom guard — one mechanism,
        # preventive (rule is in the system prompt) + detective (checker).

        # ─── Verification loop (Riyo, 30 Nov 2026) ──────────────────────────
        # Rule checker, then memory guard, with ONE shared rewrite budget
        # (security.rewrite_budget, default 10). A rewrite from any step goes
        # back to the rule checker, so what is sent passed every step that
        # ran. Skipped when a pending consent will replace this response.
        # It must never break the main response path: on a crash the draft
        # is sent as is and the traceback is logged.
        # After Yes: a bare report does not end the work (Riyo, 24 Dec 2026).
        if getattr(self, "_consent_followup_pending", False):
            self._consent_followup_pending = False
            if (not getattr(self, "_pending_consent_hash", "")
                    and consent_reply_stalled(response.content)):
                try:
                    response = await self._consent_followup(
                        response, context, tool_schemas, access_level, chat_kwargs)
                    tools_ran_this_turn = True
                except Exception:
                    logger.exception("Consent follow-up crashed, sending the reply as is")

        if (response.content or "").strip() and not getattr(self, "_pending_consent_hash", ""):
            try:
                response = await self._verify_and_rewrite(
                    response=response,
                    context=context,
                    tool_schemas=tool_schemas,
                    access_level=access_level,
                    chat_kwargs=chat_kwargs,
                    user_message=user_message,
                    tools_ran=tools_ran_this_turn,
                )
            except Exception:
                logger.exception("Verification loop crashed — sending response as-is")

        # Save assistant response, with this turn's instrumentation
        # A held consent sends only the Yes/No prompt: persist that fact,
        # not the discarded draft (see held_turn_transcript_text).
        _turn_stats = self._ts_finish()
        _saved_text = held_turn_transcript_text(
            response.content, getattr(self, "_pending_consent_hash", "") or "")
        _prefix = getattr(self, "_scripted_prefix", None)
        if _prefix is not None:
            # continuation after Yes on a scripted tool: save what was sent
            _saved_text = merge_scripted_continuation(_prefix, _saved_text)
            self._scripted_prefix = None
        await self.save_message(
            "assistant",
            _saved_text,
            metadata={"turn_stats": _turn_stats} if _turn_stats else None,
        )

        # Store thinking for the channel to optionally display
        self._last_thinking = response.thinking

        # Store last response for CLI token display
        self._last_chat_response = response

        # Attach any media collected during tool calls to the final response
        final_response = response.content

        # ─── Ensure the consent prompt + buttons reach the channel ─────────
        # If any tool call in this turn hit the consent gate, we now have a
        # pending consent on the conversation. The registry handed the LLM
        # the "balas ya" prompt (with the [[CONSENT_BUTTONS:hash=…]] marker
        # the Telegram adapter scans for) as the tool_result, but the LLM's
        # final text is free to paraphrase, translate, or drop the marker
        # entirely — and if it does, the adapter has no way to know to
        # attach the Yes/No inline buttons. Worse, the LLM sometimes
        # returns an empty final text after a held tool call, which would
        # send NOTHING at all to the user.
        #
        # Guarantee both the prompt content AND the marker are present
        # whenever there is a pending consent: regenerate the canonical
        # prompt from the pending state when the LLM's own text is empty
        # or clearly missing the confirmation ask; otherwise just append
        # the marker so the adapter can find it.
        _pending_hash_for_buttons = self._pending_consent_hash
        logger.info(
            f"Consent marker check: pending_hash={_pending_hash_for_buttons!r}, "
            f"pending_tool={self._pending_consent_tool!r}, "
            f"final_response_len={len(final_response or '')}"
        )
        if _pending_hash_for_buttons:
            from .consent import format_consent_prompt, CONSENT_BUTTON_MARKER
            _fresh_prompt = format_consent_prompt(
                self._pending_consent_tool or "",
                self._pending_consent_args or {},
                _pending_hash_for_buttons,
            )
            _resp = (final_response or "").strip()
            # Rule: if there is ANY pending consent at end-of-turn, the outgoing
            # message MUST carry the canonical Yes/No prompt so the owner has a
            # way to approve. Two cases:
            #   1. LLM's own final text is empty OR doesn't already contain the
            #      marker → append the canonical prompt (with marker) at the
            #      end. No heuristics — the guarantee has to be bulletproof.
            #   2. LLM already emitted the marker verbatim → leave as-is.
            if CONSENT_BUTTON_MARKER in _resp:
                logger.info("Consent marker: LLM's response already contains marker, keeping as-is")
            else:
                # Pending consent at end-of-turn: the outgoing message MUST be
                # ONLY the canonical Yes/No prompt. Any LLM narration around a
                # held gate ("held - hash - type yes") is noise and gets
                # DISCARDED entirely - not appended. The system speaks for the
                # gate; the LLM does not.
                final_response = _fresh_prompt
                logger.info("Consent marker: discarded LLM narration, using canonical prompt only")

        # MEDIA: lines written by the model are never trusted. A prompt
        # injection (web page, file, shell output) can make the model emit
        # "MEDIA: /any/path", and the channel would then upload that file.
        # Strip every whole-line MEDIA: directive ALWAYS, then append only the
        # files collected this turn from trusted sources (_MEDIA_TOOLS and
        # ability `media`).
        from .communication.outbound import strip_media_lines
        final_response = strip_media_lines(final_response)

        # No identity emoji as a sign-off (Riyo, 14 Dec 2026). Done here, before
        # the answer is stored, so the history the model reads stays clean too.
        if final_response:
            try:
                from .db.models import get_identity as _get_identity
                _emj = str((await _get_identity()).get("emoji") or "").strip()
            except Exception:
                _emj = ""
            if _emj:
                from .communication.outbound import strip_trailing_emoji
                final_response = strip_trailing_emoji(final_response, _emj)

        if self._pending_media:
            final_response = (final_response or "").rstrip()
            # Attach EVERY file collected this turn, in tool-call order.
            # Taking only [-1] here silently dropped the earlier attachments:
            # send_file still reported success, the channel sent one file, and
            # the user was left to notice the missing ones on their own.
            _seen: set[str] = set()
            _attached: list[str] = []
            for _mp in self._pending_media:
                if _mp and _mp not in _seen:
                    _seen.add(_mp)
                    _attached.append(_mp)
            for _mp in _attached:
                final_response = f"{final_response}\n\nMEDIA: {_mp}"
            logger.info(f"Attached pending media to response: {_attached}")

        return final_response

    @staticmethod
    def _get_on_demand_guide(tool_name: str, args: dict, injected: set) -> Optional[str]:
        """Return a reference guide to inject when a relevant tool is called.

        Returns None if the guide was already injected this turn or the tool
        doesn't need one.
        """
        guide_key: Optional[str] = None
        guide_text: Optional[str] = None

        if tool_name == "update_config":
            guide_key = "config"
        elif tool_name == "update_ability" and args.get("action") == "create":
            guide_key = "ability_create"
        elif tool_name in ("read_source", "exec", "shell"):
            guide_key = "system"

        if not guide_key or guide_key in injected:
            return None

        if guide_key == "config":
            from .config_guide import CONFIG_GUIDE
            guide_text = CONFIG_GUIDE
        elif guide_key == "ability_create":
            from .abilities.ability_guide import get_creation_guide
            guide_text = get_creation_guide()
        elif guide_key == "system":
            from .system_guide import SYSTEM_GUIDE
            guide_text = SYSTEM_GUIDE

        if guide_text:
            injected.add(guide_key)
        return guide_text

    def _get_node_connection(self, node_id: str = ""):
        """Get a remote node connection.

        Args:
            node_id: Specific node to target (for multi-node from Telegram etc.)
                     If empty, falls back to current session's node connection.

        Returns:
            NodeConnection or None.
        """
        if not self._mgr:
            return None

        # Explicit node_id — look up from gateway's connected nodes
        if node_id:
            agent = getattr(self._mgr, '_agent', None)
            if agent and agent.gateway:
                conn, _err = agent.gateway.resolve_node(node_id)
                return conn
            return None

        # Implicit — this session is a node session
        return self._mgr._node_connections.get(self.chat_id)

    async def _dry_run_shell_for_node(self, args: dict):
        """shell(dry_run=true) in a node session: the guard's verdict, as
        the real call (gated on the server, run on the node) would get it."""
        from .shell_exec import check_shell
        from .db.models import get_config
        try:
            from .db.connection import get_pool
            pool = get_pool()
        except Exception:
            pool = None
        consent = await get_config("security.consent_enabled", True)
        if isinstance(consent, str):
            consent = consent.strip().lower() in ("1", "true", "yes", "on")
        verdict = await check_shell(
            str(args.get("command", "")), db_pool=pool, consent_enabled=bool(consent),
            tainted=bool(getattr(self, "_turn_untrusted", False)))
        return ToolResult(verdict + " (on the node)", ok=True)

    async def _execute_tool_on_node(self, node_conn, tool_name: str, args: dict):
        """Execute a tool on the remote node via WebSocket.

        Sends a tool_request to the node and waits for tool_result.
        Returns a ToolResult.

        Shell tools ("shell" / "exec") pass through the server-side shell_guard
        BEFORE the WebSocket forward: HARD_DENY blocks here, NEEDS_CONSENT
        goes through the same check_and_hold flow every other gated tool
        uses, and only ALLOWED commands actually reach the node. This gives
        node-routed exec the same security posture as local exec — the node's
        own blocklist stays as defense-in-depth for a spoofed/replayed
        gateway message, but the primary gate lives on the server where the
        runtime allowlist and consent state live.
        """
        if tool_name in ("shell", "exec"):
            guard_result = await self._gate_shell_for_node(
                args.get("command", ""), tool_name,
            )
            if guard_result is not None:
                return guard_result
        else:
            # Non-shell node tools (file_write, file_read, read_source): fire
            # the same check_and_hold gate the server-side tools.registry.execute()
            # would run. Without this, routing a file_write to a node would
            # skip the owner's Yes/No prompt that the identical file_write
            # tool triggers when run locally — same tool, same permission
            # bits, wildly different security posture based on where it
            # happens to execute.
            gate_result = await self._gate_generic_tool_for_node(tool_name, args)
            if gate_result is not None:
                return gate_result

        # The server tool is "shell" (renamed from "exec" in Jul 2026); node
        # executors before v1.24.38 only know "exec" and its "cwd", so the
        # call is sent in that form and works on old and new nodes alike.
        wire_name, wire_args = tool_name, args
        if tool_name in ("shell", "exec"):
            wire_name = "exec"
            wire_args = dict(args)
            if wire_args.get("workdir") and not wire_args.get("cwd"):
                wire_args["cwd"] = wire_args["workdir"]
        try:
            result = await node_conn.request_tool(wire_name, wire_args, timeout=120)
            if result.get("success"):
                return ToolResult(str(result.get("result", "")), ok=True)
            else:
                return ToolResult(
                    f"Error (node): {result.get('result', 'Unknown error')}",
                    ok=False, error_type="node_error",
                )
        except asyncio.TimeoutError:
            return ToolResult(
                f"Error: Tool '{tool_name}' timed out on remote node",
                ok=False, error_type="timeout",
            )
        except ConnectionError:
            return ToolResult(
                f"Error: Remote node disconnected while executing '{tool_name}'",
                ok=False, error_type="disconnected",
            )

    async def _execute_ability_for_node(self, name: str, params: dict, context: dict):
        """In a node CLI session: run the ability on the node (v1.24.69), or
        on the server with the node's files (v1.24.70, server models/keys).
        None outside a node session. Used by the tool loop and by the Yes
        click of a consent-gated ability, so both run in the same place."""
        node = self._get_node_connection()
        reg = self.abilities.get(name) if self.abilities is not None else None
        if not (node and getattr(node, "can_run_abilities", False) and reg):
            return None
        inst = reg.instance
        if not getattr(inst, "server_only", False) and (
                not getattr(inst, "needs_relay", False) or getattr(node, "can_relay", False)):
            return await self._execute_ability_on_node(node, name, params, context)
        # needs the server's models/keys: runs here, files come from and go
        # to the node, none is kept
        return await self._execute_ability_relayed(node, name, params, context)

    async def _execute_ability_on_node(self, node_conn, name: str, params: dict, context: dict):
        """Run an ability on the node of this CLI session (v1.24.69).
        Permission, consent and config are checked here first. A custom
        ability's code goes with the call (it is not in the Syne package on
        the node). Its files are read and written in the folder the CLI
        runs in; nothing comes back but the result text."""
        import inspect as _inspect
        from .abilities.registry import ability_timeout
        stop = await self.abilities.check(name, params, context)
        if stop is not None:
            if stop.get("success"):
                return ToolResult(str(stop.get("result", "")), ok=True)
            return ToolResult(f"Error: {stop.get('error', 'Unknown error')}", ok=False, error_type="unknown")
        reg = self.abilities.get(name)
        timeout = ability_timeout(reg.instance)
        args = {
            "name": name, "params": params, "config": reg.config or {},
            "context": {k: context.get(k) for k in ("user_id", "session_id", "access_level")},
            "cwd": getattr(node_conn, "cwd", "") or "", "timeout": timeout,
        }
        if reg.source != "bundled":
            try:
                with open(_inspect.getsourcefile(type(reg.instance)), encoding="utf-8") as f:
                    source = f.read()
            except (OSError, TypeError) as e:
                return ToolResult(f"Error: the code of ability '{name}' cannot be read: {e}",
                                  ok=False, error_type="unknown")
            args["source"] = source
            args["source_hash"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
        # v1.24.71: what this ability may ask the server for while it runs
        # The action the server approved goes along: a relay may ask only for
        # that action (review of v1.24.71: a node could otherwise ask for
        # guide_delete while guide_list was approved).
        node_conn.relay_ctx = {"ability": name, "context": dict(context),
                               "action": str((params or {}).get("action") or "").strip()}
        try:
            res = await node_conn.request_tool("ability", args, timeout=timeout + 30)
        except asyncio.TimeoutError:
            return ToolResult(f"Error: ability '{name}' timed out on the node", ok=False, error_type="timeout")
        except ConnectionError:
            return ToolResult(f"Error: the node disconnected while running '{name}'",
                              ok=False, error_type="disconnected")
        finally:
            node_conn.relay_ctx = None
        raw = str(res.get("result", ""))
        try:
            out = json.loads(raw)
        except ValueError:
            return ToolResult(f"Error (node): {raw}", ok=False, error_type="node_error")
        if not out.get("success"):
            return ToolResult(f"Error (node): {out.get('error') or 'Unknown error'}",
                              ok=False, error_type="node_error")
        text = str(out.get("result", ""))
        if out.get("media"):
            text += f"\n[File saved on the user's machine: {out['media']}]"
        return ToolResult(text, ok=True)

    async def _execute_ability_relayed(self, node_conn, name: str, params: dict, context: dict):
        """A server-only ability (server models, keys, database) for a node CLI
        session (v1.24.70). A file it reads (image_path, writing file_path) is
        fetched from the node and only passed on in memory; a file it makes is
        sent to the node's folder at once and removed here."""
        import base64 as _b64
        import mimetypes as _mt
        import os as _os
        params = dict(params)
        cwd = getattr(node_conn, "cwd", "") or ""

        async def _fetch(path: str) -> bytes:
            p = str(path).strip()
            if cwd and not (p.startswith("/") or p.startswith("~")):
                p = _os.path.join(cwd, p)
            r = await node_conn.request_tool("file_fetch", {"path": p}, timeout=120)
            if not r.get("success"):
                raise ValueError(str(r.get("result", "")))
            return _b64.b64decode(str(r.get("result", "")))

        try:
            if params.get("image_path") and not params.get("image_base64"):
                _img_path = str(params.pop("image_path"))
                data = await _fetch(_img_path)
                params["image_base64"] = _b64.b64encode(data).decode("ascii")
                # the type of the file itself (a .jpg sent as image/png is
                # refused by the vision API, review of v1.24.70)
                params["mime_type"] = (_sniff_image_mime(data)
                                       or _mt.guess_type(_img_path)[0] or "image/png")
            if name == "writing" and params.get("file_path"):
                params["_node_text"] = (await _fetch(params.pop("file_path"))).decode("utf-8", "replace")
        except (asyncio.TimeoutError, ConnectionError, ValueError) as e:
            return ToolResult(f"Error: the file could not be read from the user's machine: {e}",
                              ok=False, error_type="node_error")
        result = await self.abilities.execute(name, params, context)
        if not result.get("success"):
            return ToolResult(f"Error: {result.get('error', 'Unknown error')}", ok=False, error_type="unknown")
        out = result.get("result", "")
        text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
        media = result.get("media")
        if media:
            from .abilities.base import _get_workspace_root
            from .gateway.conversation_remote import send_file_to_node
            sent = await send_file_to_node(node_conn, media, _get_workspace_root())
            try:
                _os.remove(media)
            except OSError as e:
                logger.warning(f"Removing {media} after sending it failed: {e}")
            name_ = _os.path.basename(media)
            text += (f"\n[File saved on the user's machine, in the CLI folder: {name_}]" if sent
                     else f"\n[File {name_} could not be sent to the user's machine]")
        return ToolResult(text, ok=True)

    async def _gate_shell_for_node(self, command: str, tool_name: str):
        """Run shell_guard against a command about to be forwarded to a node.

        Returns:
            None if the guard cleared — caller proceeds with the WebSocket
            forward.
            ToolResult if execution must short-circuit — either HARD_DENY
            (ok=False) or a held consent prompt (ok=True, LLM surfaces it
            to the owner).
        """
        from .shell_exec import run_shell, Outcome
        from .db.connection import get_pool
        from .db.models import get_config as _gc

        if not command:
            return None  # let the node-side handler produce its own error

        try:
            _pool = get_pool()
        except Exception:
            _pool = None

        _consent_enabled = await _gc("security.consent_enabled", True)
        if isinstance(_consent_enabled, str):
            _consent_enabled = _consent_enabled.strip().lower() in ("1", "true", "yes", "on")

        async def _guard(approved: bool):
            return await run_shell(
                command,
                source="llm",
                db_pool=_pool,
                consent_enabled=bool(_consent_enabled),
                approved=approved,
                check_only=True,
            )

        res = await _guard(approved=False)

        if res.outcome == Outcome.DENIED:
            cand = f" (unrecognized: {', '.join(res.candidates)})" if res.candidates else ""
            logger.warning(
                f"shell_guard DENIED (node route): {command[:100]} — {res.reason}"
            )
            return ToolResult(
                f"⛔ Blocked by shell guard: {res.reason}{cand}\n\n"
                "This command is hard-denied and cannot be approved. If a listed "
                "binary is legitimate, suggest to the owner the narrowest entry that "
                "covers the task: /allowlist add BINARY ARGS opens only commands "
                "starting with those tokens (e.g. /allowlist add syne memory "
                "kg-build); /allowlist add BINARY opens every use of the binary, "
                "all its sub-commands included",
                ok=False, error_type="permission",
            )

        if res.outcome == Outcome.NEEDS_CONSENT:
            from .consent import check_and_hold as _consent_gate
            logger.info(
                f"shell_guard NEEDS_CONSENT (node route): {command[:100]} — {res.reason}"
            )
            _access = self.user.get("access_level", "public")
            _agent = getattr(self._mgr, "_agent", None) if self._mgr else None
            action, prompt = await _consent_gate(
                conv=self, agent=_agent,
                tool_name=tool_name, args={"command": command},
                access_level=_access, permission=0o700,
                pre_decided=True,
            )
            if action == "held":
                return ToolResult(prompt or "", ok=True)
            # Owner approved — re-run the guard with approved=True so a stale
            # allowlist / denylist change between the two calls is honoured.
            res2 = await _guard(approved=True)
            if res2.outcome != Outcome.ALLOWED:
                return ToolResult(
                    f"Error: shell guard rejected after consent: {res2.reason}",
                    ok=False, error_type="permission",
                )

        # ALLOWED — safe to forward to the node.
        return None

    async def _gate_generic_tool_for_node(self, tool_name: str, args: dict):
        """Run the standard check_and_hold gate for a node-routed non-shell tool.

        Mirrors the consent flow that tools.registry.execute() runs for local
        calls, so a tool like file_write can't reach the node without the
        owner's explicit Yes just because the WebSocket path skipped
        registry.execute(). Returns None if the gate cleared, ToolResult if
        held (LLM surfaces the prompt to the owner).
        """
        tool = self.tools.get(tool_name) if self.tools else None
        if tool is None:
            # Not a registered server-side tool — nothing to gate against.
            # Should not happen for NODE_TOOLS in normal flow.
            return None

        from .consent import check_and_hold as _consent_gate
        _access = self.user.get("access_level", "public")
        _agent = getattr(self._mgr, "_agent", None) if self._mgr else None
        is_scheduled = bool((self._message_metadata or {}).get("scheduled"))

        action, prompt = await _consent_gate(
            conv=self, agent=_agent,
            tool_name=tool_name, args=args,
            access_level=_access, permission=tool.permission,
            scheduled=is_scheduled,
        )
        if action == "held":
            return ToolResult(prompt or "", ok=True)
        return None

    def _ts_note_rewrites(self, stats: dict) -> None:
        """Record the turn's rewrite-loop summary in turn_stats. Never raises."""
        ts = getattr(self, "_ts", None)
        if ts is None:
            return
        try:
            ts["rewrites"] = {**stats, "triggers": list(stats.get("triggers") or [])}
        except Exception as e:
            logger.debug(f"turn_stats: note_rewrites failed: {e}")

    async def _rule_checker_setup(self) -> Optional[dict]:
        """Rule-checker settings for this turn, or None when the checker is
        off or there are no hard rules."""
        from .db.models import get_rules as _get_rules, get_config

        try:
            raw = await get_config("security.rule_checker_enabled", True)
        except Exception:
            raw = True
        if isinstance(raw, str):
            enabled = raw.strip().lower() in ("1", "true", "yes", "on")
        else:
            enabled = bool(raw)
        if not enabled:
            return None

        try:
            hard_rules = [r for r in await _get_rules() if r.get("severity") == "hard"]
        except Exception as e:
            logger.warning(f"Rule checker setup failed: {type(e).__name__}: {e}")
            return None

        if not hard_rules:
            return None

        # Per-call ceiling for the checker LLM, applied to BOTH drivers
        # (any /models entry or the default model). Ships at 120s so slow local
        # models are not cut off mid-verdict; owner tunes it down via
        # /checker timeout <sec> for a faster fail-open. Clamped 5-120 so a
        # bad config value can never hang a turn nor time out every check.
        try:
            checker_timeout = float(
                await get_config("security.rule_checker_timeout", 120)
            )
        except Exception:
            checker_timeout = 120.0
        checker_timeout = max(5.0, min(120.0, checker_timeout))

        # The rule checker always runs on the provider path: a /models entry
        # (security.rule_checker_model) or, when empty, the default model.
        # The Ollama evaluator option was removed in 1.24.93.
        eval_driver = "provider"

        # Which provider actually judges when driver == "provider".
        #
        # NOT self.provider: that one carries the per-group / per-user model
        # override applied in ConversationManager.get_conversation(), so a
        # chat pinned to an expensive model would silently drag the checker
        # onto it too — while /checker keeps advertising the default model.
        # The checker is a system-level guard, so it runs on the DEFAULT
        # model (provider.active_model) held by the manager, independent of
        # whatever model this particular chat is using.
        checker_provider = getattr(self._mgr, "provider", None) if self._mgr else None
        if checker_provider is None:
            # No manager (sub-agent, CLI one-shot, tests) — fail-safe to the
            # conversation provider rather than passing None, which the
            # checker would report as ERROR and fail-open on every turn.
            checker_provider = self.provider
        # Model picked in /checker (security.rule_checker_model, Riyo 15 Nov
        # 2026): a key from /models, used with the provider driver. Empty =
        # the default model above. A key that is missing or cannot be built
        # is NOT replaced by another model: the judge raises, the check
        # returns ERROR and the reply goes out with the "unavailable" warning.
        checker_judge = None
        if eval_driver == "provider":
            model_key = await get_config("security.rule_checker_model", "")
            model_key = model_key.strip() if isinstance(model_key, str) else ""
            if model_key:
                from .judge_model import build_judge as _build_judge
                checker_judge = await _build_judge(
                    model_key, default_provider=checker_provider,
                    get_config=get_config, who="Rule checker",
                )
                if checker_judge is None:
                    async def checker_judge(prompt, timeout, _key=model_key):
                        raise RuntimeError(f"model '{_key}' unavailable")
                    checker_judge.label = f"unavailable:{model_key}"
                logger.info(
                    f"Rule checker driver=provider model={checker_judge.label} "
                    f"(chat model={getattr(self.provider, 'chat_model', '?')})"
                )
            else:
                logger.info(
                    "Rule checker driver=provider model=default:"
                    f"{getattr(checker_provider, 'chat_model', '?')} "
                    f"(chat model={getattr(self.provider, 'chat_model', '?')})"
                )

        return {
            "hard_rules": hard_rules,
            "eval_driver": eval_driver,
            "provider": checker_provider,
            "judge": checker_judge,
            "timeout": checker_timeout,
        }

    async def _rule_check_once(self, setup: dict, draft: str, user_message: str,
                               tools_ran: bool, attempt: int):
        """One rule-checker verdict on a draft (no rewrite)."""
        from .rule_checker import check_response as _rc
        from .rule_checker import record_judge_usage as _judge_usage

        from . import tool_trace as _tt
        trace_text, trace_stats = _tt.render(getattr(self, "_tool_trace", None),
                                             draft=draft)
        _tt.note_stats(self, trace_stats)
        earlier_text = ""
        _earlier = getattr(type(self), "_earlier_trace_text", None)
        if _earlier is not None:
            try:
                earlier_text = await _earlier(self, draft)
            except Exception as e:
                logger.debug(f"Rule checker: earlier tool calls not rendered: {e}")
        guides_text = ""
        try:
            guides_text = self._called_ability_guides()
        except Exception as e:
            logger.debug(f"Rule checker: ability guides not rendered: {e}")

        _jsink: list = []
        with _judge_usage(_jsink):
            verdict = await _rc(
                draft=draft,
                user_message=user_message,
                hard_rules=setup["hard_rules"],
                evaluator_driver=setup["eval_driver"],
                provider=setup["provider"],
                judge=setup["judge"],
                tools_ran=tools_ran,
                time_context=self._last_time_context,
                tool_trace=trace_text,
                available_tools=setup.get("tool_names") or (),
                earlier_trace=earlier_text,
                conversation=await _judge_conversation(self),
                ability_guides=guides_text,
                timeout=setup["timeout"],
            )
        self._ts_note_judge("rule_check", attempt, _jsink)
        # v1.25.09 (Riyo, 22 Dec 2026): a DATE_VERIFY rejection logs the time
        # evidence the checker had, so a correct time that was still rejected
        # can be traced to a missing trace entry or to the judge itself.
        try:
            if "DATE_VERIFY" in (getattr(verdict, "violated", None) or []):
                ev = [l for l in (trace_text or "").splitlines()
                      if " times: " in l or " dates: " in l]
                logger.warning(
                    "Rule checker DATE_VERIFY evidence: "
                    f"time_context={len(self._last_time_context or '')} chars; "
                    f"draft_hm={sorted(_tt._draft_hms(draft))[:20]}; "
                    f"draft_dates={_tt._dates(draft)[:20]}; "
                    + (" || ".join(ev)[:1500] or "no times/dates in trace")
                )
        except Exception as e:
            logger.debug(f"Rule checker: DATE_VERIFY evidence not logged: {e}")
        return verdict

    def _called_ability_guides(self) -> str:
        """Guides of the abilities called this turn, for the rule checker
        (v1.25.62, Riyo 30 Dec 2026). Content a guide requires (the chess
        move comment) was judged as unrequested under BREVITY because the
        checker never saw the guide. Empty when no ability ran."""
        from .rule_checker import GUIDE_CHARS
        reg = getattr(self, "abilities", None)
        if reg is None:
            return ""
        seen: list = []
        parts: list = []
        for e in getattr(self, "_tool_trace", None) or []:
            name = e.get("name") if isinstance(e, dict) else None
            if not name or name in seen or e.get("status") == "skipped":
                continue
            seen.append(name)
            ab = reg.get(name)
            if ab is None or not getattr(ab, "enabled", False):
                continue
            try:
                g = (ab.instance.get_guide(True, ab.config or {}) or "").strip()
            except Exception as ex:
                logger.debug(f"Rule checker: guide of {name} not read: {ex}")
                continue
            if g:
                parts.append(f"## {name}\n{g[:GUIDE_CHARS]}")
        return "\n\n".join(parts)

    async def _earlier_trace_text(self, draft: str) -> str:
        """Tool calls of earlier turns of this chat that ran within
        security.source_reuse_minutes, rendered for the rule checker
        (v1.25.10, Riyo 23 Dec 2026). Read from the DB once per turn.
        Empty when off, outside a turn, or on any error."""
        from . import tool_trace as _tt
        rows = getattr(self, "_earlier_trace_cache", None)
        if rows is None:
            rows = []
            try:
                from .db.models import get_config as _gc_reuse
                minutes = _tt.reuse_minutes(await _gc_reuse(
                    "security.source_reuse_minutes", _tt.REUSE_MINUTES_DEFAULT))
                end = getattr(self, "_reuse_turn_start", None)
                if minutes > 0 and end is not None and self.session_id:
                    start = end - timedelta(minutes=minutes)
                    async with get_connection() as conn:
                        # Only the head of each result (status, count) and
                        # only the calls of those rows are read (review
                        # 28 Dec 2026): whole pages, files and write bodies
                        # were loaded on every checked turn.
                        tool_rows = await conn.fetch("""
                            SELECT left(content, $5) AS content, created_at,
                                   metadata->>'tool_name' AS name,
                                   metadata->>'tool_call_id' AS call_id
                            FROM messages
                            WHERE session_id = $1 AND role = 'tool'
                              AND created_at >= $2 AND created_at < $3
                            ORDER BY created_at DESC
                            LIMIT $4
                        """, self.session_id, start, end, _tt.EARLIER_MAX_ROWS,
                            _tt.EARLIER_CONTENT_CHARS)
                        ids = sorted({r["call_id"] for r in tool_rows if r["call_id"]})
                        call_rows = []
                        if ids:
                            call_rows = await conn.fetch("""
                                SELECT c->>'id' AS id, c->'args' AS args
                                FROM messages m,
                                     jsonb_array_elements(m.metadata->'tool_calls') c
                                WHERE m.session_id = $1 AND m.role = 'assistant'
                                  AND m.created_at >= $2 AND m.created_at < $3
                                  AND jsonb_typeof(m.metadata->'tool_calls') = 'array'
                                  AND c->>'id' = ANY($4::text[])
                            """, self.session_id, start, end, ids)
                    args = _tt.unique_call_args(
                        (cr["id"], cr["args"]) for cr in call_rows)
                    rows = _tt.earlier_entries([dict(r) for r in tool_rows], args)
            except Exception as e:
                logger.debug(f"Rule checker: earlier tool calls not read: {e}")
                rows = []
            self._earlier_trace_cache = rows
        if not rows:
            return ""
        text, _ = _tt.render(rows, draft=draft)
        return text

    async def _memory_guard_setup(self) -> Optional[dict]:
        """Memory-guard settings and judge for this turn, or None when the
        guard is off or its judge cannot be built (memory.guard_model, empty =
        the DEFAULT model, never this chat's override)."""
        from . import memory_guard as _mg
        from .db.models import get_config as _gc_mg

        cfg = await _mg.load_config(_gc_mg)
        if not cfg["enabled"]:
            return None
        default_provider = getattr(self._mgr, "provider", None) if self._mgr else None
        if default_provider is None:
            default_provider = self.provider
        judge = await _mg.build_judge(
            cfg["model"], default_provider=default_provider, get_config=_gc_mg,
        )
        if judge is None:
            return None
        return {"cfg": cfg, "judge": judge}

    async def _memory_guard_once(self, setup: dict, draft: str, user_message: str,
                                 access_level: str, attempt: int):
        """One memory-guard verdict on a draft (no rewrite). None = no verdict."""
        from . import memory_guard as _mg
        from .rule_checker import record_judge_usage as _judge_usage

        # The same evidence the rule checker gets (Riyo, 22 Dec 2026): a
        # memory like "verify the time first" is judged against what was
        # really checked, not against the draft alone.
        from . import tool_trace as _tt
        try:
            trace_text, _ = _tt.render(getattr(self, "_tool_trace", None), draft=draft)
        except Exception as e:
            logger.debug(f"Memory guard: tool trace not rendered: {e}")
            trace_text = ""

        _jsink: list = []
        with _judge_usage(_jsink):
            result = await _mg.check_draft(
                draft=draft,
                user_message=user_message,
                embed=self.memory.provider.embed,
                judge=setup["judge"],
                exclude_ids=list(getattr(self, "_last_recalled_memory_ids", []) or []),
                access_level=access_level,
                cfg=setup["cfg"],
                user_id=(getattr(self, "user", None) or {}).get("id"),
                time_context=getattr(self, "_last_time_context", "") or "",
                tool_trace=trace_text,
                conversation=await _judge_conversation(self),
            )
        self._ts_note_judge("memory_guard_judge", attempt, _jsink)
        return result

    async def _citation_setup(self) -> Optional[dict]:
        """Link-target indexes for the citation check (cached an hour by
        kg_extract), or None when there is no target."""
        from .db.connection import get_connection
        from .memory.kg_extract import _target_rules, target_indexes
        from .citation_check import complete_types

        async with get_connection() as conn:
            indexes = await target_indexes(conn)
        if not indexes:
            return None
        targets, max_range, _protected = await _target_rules()
        return {"indexes": indexes, "complete": complete_types(targets),
                "max_range": max_range}

    async def _citation_once(self, setup: dict, draft: str):
        """One deterministic citation verdict on a draft."""
        from .db.connection import get_connection
        from .citation_check import check_citations

        async def existing(node_type, names):
            async with get_connection() as conn:
                rows = await conn.fetch(
                    "SELECT name FROM kg_entities WHERE entity_type = $1 "
                    "AND name = ANY($2::text[])", node_type, names)
            return {r["name"] for r in rows}

        return await check_citations(draft, setup["indexes"], setup["complete"],
                                     existing, setup["max_range"])

    @_keeps_lock_alive
    async def _verify_and_rewrite(
        self,
        response: ChatResponse,
        context: list,
        tool_schemas: Optional[list],
        access_level: str,
        chat_kwargs: dict,
        user_message: str,
        tools_ran: bool = True,
    ) -> ChatResponse:
        """Rule checker + memory guard with one shared rewrite budget.

        Riyo, 30 Nov 2026. Each round runs the citation check (deterministic,
        syne/citation_check.py), then the rule checker, then the memory guard. The first step that fails rewrites the draft
        with its reason and the rewrite starts again at the rule checker, so
        the sent draft passed every step that ran. security.rewrite_budget
        (default 10, clamped 0-20) caps the rewrites of the whole turn; when
        it runs out the last draft is sent with a warning tag.

        turn_stats["rewrites"] = {budget, used, triggers, outcome, citation}
        (citation = the last citation verdict: checked, passed, failed, unknown;
        {enabled: false} when /citation is off). outcome:
        clean, exhausted, repeated (a rewrite failed again on a rule, memory
        or citation that failed the round before; v1.25.54), checker_error (the checker failed, reply tagged
        "unavailable"), rewrite_failed, rewrite_empty, consent (a rewrite left
        a consent prompt pending), skipped (both steps off).
        """
        import dataclasses as _dc
        from . import citation_check as _cit
        from . import memory_guard as _mg
        from .db.models import get_config
        from .rule_checker import REWRITE_BUDGET_DEFAULT, VerdictState as _RCState
        from .llm.provider import LLMBadRequestError as _BadReq
        search_names = _search_tool_names(tool_schemas)
        fact_pending = False  # FACT_RULE flagged, no search call since
        fact_reason = ""
        trace_mark = 0

        try:
            budget = int(await get_config("security.rewrite_budget", REWRITE_BUDGET_DEFAULT))
        except Exception:
            budget = REWRITE_BUDGET_DEFAULT
        budget = max(0, min(20, budget))
        stats = {"budget": budget, "used": 0, "triggers": [], "outcome": "clean"}
        # Rejected drafts kept in turn_stats.rewrites.rejected (Riyo, 22 Dec
        # 2026), to read later whether the writer broke a rule or the judge
        # was too strict. Off by default; the owner switches it in config.
        from .rule_checker import keep_rejected_enabled as _keep_rej
        keep_rejected = await _keep_rej(get_config)

        cit_setup = None
        if not await _cit.is_enabled(get_config):
            stats["citation"] = {"enabled": False}  # /citation off
        else:
            try:
                cit_setup = await self._citation_setup()
            except Exception:
                logger.exception("Citation setup crashed — citation check skipped this turn")
                cit_setup = None
        try:
            rc_setup = await self._rule_checker_setup()
        except Exception:
            logger.exception("Rule checker setup crashed — rule check skipped this turn")
            rc_setup = None
        if rc_setup is not None:
            rc_setup["tool_names"] = sorted(
                n for n in (_schema_name(s) for s in tool_schemas or []) if n
            )
        try:
            mg_setup = await self._memory_guard_setup()
        except Exception:
            logger.exception("Memory guard setup crashed — guard skipped this turn")
            mg_setup = None
        if rc_setup is None and mg_setup is None and cit_setup is None:
            stats["outcome"] = "skipped"
            self._ts_note_rewrites(stats)
            return response

        current = response
        warnings: list = []
        cit_failed: list = []
        earlier: list = []  # (phase, nudge) of earlier rewrites, kept for later ones
        # What failed in the previous round (v1.25.54, Riyo 29 Dec 2026): when a
        # rewrite fails on a rule, memory or citation that already failed the
        # round before, the loop stops. A violation that sits in an action
        # already taken (a commit made, a search order) cannot be rewritten
        # away; two replies burnt all 10 rewrites on one rule.
        prev_keys: set = set()
        attempt = 0
        deadline = _ts_time.monotonic() + REWRITE_LOOP_MAX_S
        while True:
            attempt += 1
            draft = current.content or ""
            failed = None  # (phase, nudge, what failed)
            fail_keys: set = set()  # "rule:X", "mem:7", "cit:ref" of this round

            if cit_setup is not None:
                try:
                    cres = await self._citation_once(cit_setup, draft)
                except Exception:
                    logger.exception("Citation check crashed — skipped for this turn")
                    cit_setup, cres = None, None
                if cres is not None:
                    stats["citation"] = cres.summary()
                    cit_failed = [raw for raw, _w in cres.failed]
                    if cres.unknown:
                        logger.info(f"Citation check: unknown {cres.unknown}")
                    if cres.failed:
                        logger.warning(
                            f"Citation check: FAILED {cres.failed} "
                            f"(round {attempt}, rewrites {stats['used']}/{budget})"
                        )
                        failed = ("citation", _cit.build_nudge(cres),
                                  "citations " + ", ".join(cit_failed))
                        fail_keys = {f"cit:{r}" for r in cit_failed}

            if failed is None and fact_pending:
                if _searched_since(getattr(self, "_tool_trace", None),
                                   trace_mark, search_names):
                    fact_pending = False
                else:
                    logger.warning(
                        f"Fact check: rewrite made no search call "
                        f"(round {attempt}, rewrites {stats['used']}/{budget})"
                    )
                    failed = ("fact_check", _fact_nudge(fact_reason, search_names),
                              f"{FACT_RULE} (no search)")
                    fail_keys = {f"fact:{FACT_RULE} (no search)"}

            # The memory guard runs alongside the rule checker (Riyo, 22 Dec
            # 2026): in sequence it added its whole time (about 4 s with
            # gpt-5.6-terra) to every round that reached it. When both fail,
            # one rewrite carries both corrections.
            guard_task = None
            guard_done = False
            if failed is None and rc_setup is not None and mg_setup is not None:
                guard_task = asyncio.ensure_future(self._memory_guard_once(
                    mg_setup, draft, user_message, access_level, attempt,
                ))

            if failed is None and rc_setup is not None:
                try:
                    verdict = await self._rule_check_once(
                        rc_setup, draft, user_message, tools_ran, attempt,
                    )
                except BaseException:
                    if guard_task is not None:
                        guard_task.cancel()
                    raise
                if verdict.state == _RCState.ERROR:
                    logger.warning(f"Rule checker ERROR: {verdict.reason}")
                    warnings.append(
                        "⚠️ [Rule checker unavailable — response sent unevaluated]"
                    )
                    stats["outcome"] = "checker_error"
                    rc_setup = None
                elif verdict.state == _RCState.VIOLATED:
                    logger.warning(
                        f"Rule checker: VIOLATED {verdict.violated} — {verdict.reason} "
                        f"(round {attempt}, rewrites {stats['used']}/{budget})"
                    )
                    _rc_nudge = (
                        f"Your previous draft violated hard rule(s): "
                        f"{', '.join(verdict.violated)}.\n"
                        f"Reason: {verdict.reason}\n"
                        "Rewrite your response to comply. If a rule "
                        "requires calling a tool (e.g. verify a date), "
                        "call that tool first. Do not repeat the violation."
                    )
                    if FACT_RULE in verdict.violated and search_names:
                        fact_pending = True
                        fact_reason = verdict.reason
                        _rc_nudge += (
                            "\nBefore rewriting, call "
                            + ", ".join(sorted(search_names))
                            + " for the claims named in the reason. The "
                            "system rejects a rewrite that makes no such call. "
                            "Leave out a claim the search does not confirm "
                            "instead of writing it again."
                        )
                    failed = ("rule_check", _rc_nudge, ", ".join(verdict.violated))
                    fail_keys = {f"rule:{r}" for r in verdict.violated}
                else:
                    logger.info(f"Rule checker: CLEAN (round {attempt})")

            if guard_task is not None and failed is not None:
                # The rule checker failed; the guard's verdict on the same
                # draft joins its correction instead of costing another round.
                guard_done = True
                try:
                    result = await guard_task
                except Exception:
                    logger.exception("Memory guard crashed alongside the rule checker")
                    result = None
                if result is not None and result.conflict:
                    logger.warning(
                        f"Memory guard: CONFLICT {result.memory_ids} "
                        f"(round {attempt}, with the rule checker)"
                    )
                    _p, _n, _w = failed
                    failed = (_p, _n + "\n\n" + _mg.build_nudge(result),
                              f"{_w}; memories {result.memory_ids}")
                    fail_keys |= {f"mem:{i}" for i in result.memory_ids}

            if failed is None and mg_setup is not None:
                if guard_task is not None:
                    result = await guard_task
                else:
                    result = await self._memory_guard_once(
                        mg_setup, draft, user_message, access_level, attempt,
                    )
                if result is not None and result.conflict:
                    logger.warning(
                        f"Memory guard: CONFLICT {result.memory_ids} "
                        f"(round {attempt}, rewrites {stats['used']}/{budget})"
                    )
                    failed = (
                        "memory_guard",
                        _mg.build_nudge(result),
                        f"memories {result.memory_ids}",
                    )
                    fail_keys = {f"mem:{i}" for i in result.memory_ids}

            if failed is None:
                break
            phase, nudge, what = failed
            if keep_rejected:
                stats.setdefault("rejected", []).append({
                    "round": attempt,
                    "phase": phase,
                    "what": what,
                    "note": nudge[:REJECTED_NOTE_CHARS],
                    "draft": draft[:REJECTED_DRAFT_CHARS],
                })
            out_of_time = _ts_time.monotonic() >= deadline
            repeated = sorted(k.split(":", 1)[1] for k in fail_keys & prev_keys)
            if stats["used"] >= budget or out_of_time or repeated:
                stopped = bool(repeated) and stats["used"] < budget and not out_of_time
                stats["outcome"] = "repeated" if stopped else "exhausted"
                if stopped:
                    logger.warning(
                        f"Rewrite stopped: {', '.join(repeated)} failed again "
                        f"(round {attempt}, rewrites {stats['used']}/{budget})"
                    )
                # The steps after the failing one never ran on this draft:
                # run them once (no rewrite) so the tag names everything.
                what = await self._unchecked_failures(
                    phase, what, draft, user_message, access_level, tools_ran,
                    attempt, rc_setup, None if guard_done else mg_setup,
                )
                if cit_failed:
                    current = _dc.replace(current, content=_cit.mark_unverified(draft, cit_failed))
                if stopped:
                    why = "stopped, same violation repeated"
                elif out_of_time and stats["used"] < budget:
                    why = f"time limit ({REWRITE_LOOP_MAX_S}s)"
                else:
                    why = f"budget exhausted ({budget})"
                warnings.append(f"⚠️ [Rewrite {why} — response may violate: {what}]")
                break

            stats["used"] += 1
            stats["triggers"].append(phase)
            prev_keys = fail_keys
            # Rebuilt from the base context each round so rewrites do not
            # accumulate stale drafts.
            retry_ctx = list(context)
            retry_ctx.append(ChatMessage(role="assistant", content=draft))
            # Every earlier correction travels with this one, the same step's
            # too (Riyo, 22 Dec 2026): each round sees only the base context,
            # the last draft and this note, so a correction left out here is
            # forgotten. A reply was rejected 5 times with NO_PHANTOM_ACTION
            # back in rounds 4 and 5 after it was fixed in round 1, because
            # all five came from the rule checker.
            others: list = []
            for _p, _n in earlier:
                if _n != nudge and _n not in others:
                    others.append(_n)
            full_nudge = nudge
            if others:
                full_nudge += (
                    "\n\nYour rewrite must still satisfy these earlier corrections:\n- "
                    + "\n- ".join(o[:600] for o in others[-4:])
                )
            full_nudge += REWRITE_NOTE
            earlier.append((phase, nudge))
            retry_ctx.append(ChatMessage(role="user", content=full_nudge))
            _phase_label = {"citation": "citation_retry", "rule_check": "rule_retry",
                            "fact_check": "rule_retry"}.get(phase, "memory_guard_retry")
            force_key = None
            if fact_pending and phase in ("rule_check", "fact_check"):
                force_key = _forced_tool_key(getattr(self, "provider", None), chat_kwargs)
            trace_mark = len(getattr(self, "_tool_trace", None) or [])
            try:
                new_resp = None
                if force_key is not None:
                    try:
                        new_resp = await self._llm_call(
                            _phase_label,
                            messages=retry_ctx,
                            tools=_search_schemas(tool_schemas, search_names),
                            stream_callbacks=None,
                            force_tool_choice=True,
                            **chat_kwargs,
                        )
                    except Exception as fe:
                        if isinstance(fe, _BadReq):
                            _FORCED_TOOL_REJECTED.add(force_key)
                        logger.warning(
                            f"Forced search call failed ({type(fe).__name__}: {fe}); "
                            "rewriting without forcing"
                        )
                        new_resp = None
                if new_resp is None:
                    new_resp = await self._llm_call(
                        _phase_label,
                        messages=retry_ctx,
                        tools=tool_schemas if tool_schemas else None,
                        stream_callbacks=None,  # a rewrite never streams
                        **chat_kwargs,
                    )
                if new_resp.tool_calls:
                    new_resp = await self._handle_tool_calls(
                        new_resp, retry_ctx, access_level, tool_schemas,
                    )
                    # A rewrite that ran tools may summarise them: the next
                    # check is a post-tool one (NO_PHANTOM_ACTION). Calls held
                    # by the consent gate did not run.
                    if not getattr(self, "_pending_consent_hash", ""):
                        tools_ran = True
            except Exception as e:
                logger.warning(f"Rewrite ({phase}) failed: {type(e).__name__}: {e}")
                stats["outcome"] = "rewrite_failed"
                if phase == "citation" and cit_failed:
                    current = _dc.replace(current, content=_cit.mark_unverified(draft, cit_failed))
                warnings.append(f"⚠️ [Rewrite failed — response sent as-is; may violate: {what}]")
                break
            if getattr(self, "_pending_consent_hash", ""):
                current = new_resp
                stats["outcome"] = "consent"
                break
            if not (new_resp.content or "").strip():
                logger.warning(
                    f"Rewrite ({phase}) returned empty "
                    f"(stop_reason={getattr(new_resp, 'stop_reason', None)!r}) "
                    "- keeping previous draft"
                )
                stats["outcome"] = "rewrite_empty"
                if phase == "citation" and cit_failed:
                    current = _dc.replace(current, content=_cit.mark_unverified(draft, cit_failed))
                warnings.append(
                    f"⚠️ [Rewrite returned empty — response sent as-is; may violate: {what}]"
                )
                break
            current = new_resp

        logger.info(
            f"Rewrite loop: outcome={stats['outcome']} "
            f"rewrites={stats['used']}/{budget} triggers={stats['triggers']}"
        )
        self._ts_note_rewrites(stats)
        # Warning tags reach the chat in the owner's DM only (Riyo, 22 Dec 2026).
        from .communication.errors import shows_errors as _shows_errors
        if warnings and not _shows_errors(access_level, not getattr(self, "is_group", False)):
            logger.warning(f"Reply warnings not shown (not the owner's DM): {warnings}")
            warnings = []
        if warnings:
            current = ChatResponse(
                content="\n".join(warnings) + "\n\n" + (current.content or ""),
                model=current.model,
                input_tokens=current.input_tokens,
                output_tokens=current.output_tokens,
                tool_calls=current.tool_calls,
                thinking=current.thinking,
                stop_reason=current.stop_reason,
                cache_read_tokens=current.cache_read_tokens,
                cache_write_tokens=current.cache_write_tokens,
            )
        self._last_reply_revised = (current.content or "") != (response.content or "")
        return current

    async def _unchecked_failures(
        self, phase, what, draft, user_message, access_level, tools_ran,
        attempt, rc_setup, mg_setup,
    ) -> str:
        """`what` plus what the steps after `phase` find in draft. Used when
        no rewrite is left: those steps never ran on the last draft. Never
        raises; a step that fails here is named as unchecked."""
        parts = [what]
        order = ["citation", "fact_check", "rule_check", "memory_guard"]
        later = order[order.index(phase) + 1:] if phase in order else []
        from .rule_checker import VerdictState as _RCState
        if "rule_check" in later and rc_setup is not None:
            try:
                v = await self._rule_check_once(
                    rc_setup, draft, user_message, tools_ran, attempt,
                )
                if v.state == _RCState.VIOLATED:
                    parts.append(", ".join(v.violated))
                elif v.state == _RCState.ERROR:
                    parts.append("rules (unchecked)")
            except Exception:
                parts.append("rules (unchecked)")
        if "memory_guard" in later and mg_setup is not None:
            try:
                r = await self._memory_guard_once(
                    mg_setup, draft, user_message, access_level, attempt,
                )
                if r is not None and r.conflict:
                    parts.append(f"memories {r.memory_ids}")
            except Exception:
                parts.append("memories (unchecked)")
        return "; ".join(parts)

    async def _handle_tool_calls(
        self,
        response: ChatResponse,
        context: list[ChatMessage],
        access_level: str,
        tool_schemas: Optional[list[dict]] = None,
    ) -> ChatResponse:
        """Execute tool calls and get final response. Loops for multi-step tool use.

        Hard limit of max_rounds (default 30, configurable via session.max_tool_rounds).
        Token usage is accumulated across all rounds.
        """
        from .tools.loop_detection import ToolLoopDetector
        from . import tool_trace as _tool_trace

        # Set owner-DM context for file_ops security bypass.
        # Owner identity is platform-verified (Telegram ID), not message content.
        from .tools.file_ops import set_owner_dm
        is_owner_dm = (access_level == "owner" and not self.is_group)
        set_owner_dm(is_owner_dm)

        # Set current user context for scheduler (auto-fill created_by).
        from .tools.scheduler import set_current_user, set_current_chat
        user_platform_id = self.user.get("platform_id")
        try:
            set_current_user(int(user_platform_id), self.user.get("platform") or "telegram")
        except (TypeError, ValueError):
            set_current_user(None)
        # Set current chat context — so manage_schedule can auto-target the
        # current group when a reminder is created from a group conversation.
        _chat_type = "group" if self.is_group else "direct"
        _chat_id_for_ctx = None
        if self._inb() and self._inb().chat_id:
            _chat_id_for_ctx = str(self._inb().chat_id)
        elif self.chat_id:
            _chat_id_for_ctx = str(self.chat_id)
        set_current_chat(_chat_id_for_ctx, _chat_type)

        current = response
        loop_stuck = False
        round_num = 0

        # Timeout-based limit (like OpenClaw) — default 30 min, configurable
        import time as _time
        from .db.models import get_config as _gc_timeout
        _timeout_sec = await _gc_timeout("session.tool_loop_timeout", 1800)
        if isinstance(_timeout_sec, str):
            _timeout_sec = int(_timeout_sec)
        _loop_deadline = _time.monotonic() + _timeout_sec

        # Track which on-demand guides have been injected this turn
        _injected_guides: set = set()

        # Loop detection + usage accumulation
        detector = ToolLoopDetector()
        usage = UsageAccumulator()
        usage.add(response)  # Initial response that triggered tool calls

        while current.tool_calls and _time.monotonic() < _loop_deadline:

            # Persist the assistant tool_use turn — NOT just add to context.
            # Skipping save_message here was the source of every "output tidak
            # sampai ke LLM" bug: without a persisted assistant(tool_use), the
            # tool_result row below has no preceding tool_use in DB/cache. On
            # the NEXT turn, Anthropic's sanitizer sees an orphaned
            # tool_result and drops it. The next-turn LLM literally never
            # sees the tool's output regardless of surgery or markers.
            _assistant_meta = {"tool_calls": current.tool_calls}
            await self.save_message(
                "assistant",
                current.content or "",
                metadata=_assistant_meta,
            )
            context.append(ChatMessage(
                role="assistant",
                content=current.content or "",
                metadata=_assistant_meta,
            ))

            tool_calls_list = current.tool_calls
            # Tools are about to run: a newer message in the reply pause no
            # longer cancels this turn, so a send, write or command is never
            # cut off and run again by the next turn (v1.25.26).
            from .communication.reply_wait import commit_current
            commit_current()

            # ── Phase 1: Parse + Loop Detection (sequential, cheap) ──
            parsed_calls = []
            _call_notes: dict[int, list[str]] = {}
            for tc_idx, tool_call in enumerate(tool_calls_list):
                if "function" in tool_call:
                    func = tool_call["function"]
                    name = func.get("name", "")
                    raw_args = func.get("arguments", "{}")
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                else:
                    name = tool_call.get("name", "")
                    args = tool_call.get("args", {})
                    if isinstance(args, str):
                        args = json.loads(args)

                tool_call_id = tool_call.get("id")
                logger.info(f"Tool call (round {round_num + 1}): {name}({args})")

                loop_record = detector.record_call(name, args, round_num)
                loop_check = detector.detect()

                if loop_check.stuck:
                    logger.warning(f"Tool loop detected (stuck): {loop_check.message}")
                    for skip_tc in tool_calls_list[tc_idx:]:
                        skip_id = skip_tc.get("id")
                        skip_name = skip_tc.get("name", skip_tc.get("function", {}).get("name", ""))
                        skip_meta = {"tool_name": skip_name}
                        if skip_id:
                            skip_meta["tool_call_id"] = skip_id
                        skip_msg = "Skipped: tool loop detected"
                        try:
                            _tool_trace.record(self, skip_name, {}, skip_msg)
                        except Exception:
                            pass
                        await self.save_message("tool", skip_msg, metadata=skip_meta)
                        context.append(ChatMessage(role="tool", content=skip_msg, metadata=skip_meta))
                    loop_stuck = True
                    break

                if loop_check.level == "warning":
                    logger.warning(f"Tool loop warning: {loop_check.message}")
                    # Attached to this call's tool result (index = position in
                    # parsed_calls), not a system message: see _ctx_result below.
                    _call_notes.setdefault(len(parsed_calls), []).append(
                        f"WARNING: {loop_check.message}. Try a different approach or stop using this tool."
                    )

                # Notify channel about tool activity (before execution for fast typing indicator)
                if getattr(self, "tool_callback", None):
                    import time as _time
                    _tcb = _time.monotonic()
                    try:
                        await self.tool_callback(name)
                    except Exception:
                        pass
                    _tcb_el = _time.monotonic() - _tcb
                    if _tcb_el > 5:
                        logger.warning(f"Tool activity callback for '{name}' took {_tcb_el:.1f}s")

                parsed_calls.append((name, args, tool_call_id, loop_record))

            if loop_stuck:
                break  # Skip Phase 2 & 3

            # ── Phase 1.5: Serialize gate-triggering calls ──
            # If the LLM emitted multiple tool_uses in ONE assistant message and
            # more than one would trigger the consent gate (op=x), executing
            # them all in parallel breaks the single-pending-consent model:
            # `_pending_consent_hash` gets overwritten on each check_and_hold
            # so only the LAST held call is reachable via the Yes button, and
            # the LLM's continuation ends up seeing a mix of "actual output"
            # and stale "balas ya" prompts. The observable failure is the LLM
            # confusing itself: user asks for cmd1+cmd2+cmd3, only cmd3 (last)
            # gets a button, cmd1/cmd2 never do.
            #
            # Enforce serial: keep the FIRST gate-triggering call (it holds
            # the gate + sets pending as usual). Every subsequent gate call
            # in the same batch is intercepted before registry dispatch and
            # gets a "queued" ToolResult that the LLM will see and re-emit
            # on the next turn after the user confirms the first one. Non-
            # gate-triggering calls (read-only) still run in parallel — no
            # reason to serialize them.
            from .security import needs_consent as _needs_consent
            from .consent import is_taint_gate as _is_taint_gate
            _first_gate_seen = False
            _queued_indices: set = set()
            # Provenance skip mirrors consent.check_and_hold: on a CLEAN turn
            # (owner/family, not tainted) the gate does NOT fire, so there is
            # no single-pending-consent constraint to protect — serializing
            # would spuriously queue legit parallel exec/file_write calls and
            # make the LLM think they "hadn't run yet". Only serialize when the
            # gate will actually hold something this turn.
            # ALWAYS_GATE_TOOLS ignore the clean-turn skip (and the kill
            # switch), so a batch containing one still creates a real pending.
            # Serialization must stay ON for that batch or the single-pending
            # model breaks again — the exact bug this phase exists to prevent.
            from .consent import is_always_gate as _is_always_gate
            _batch_has_always_gate = any(
                _is_always_gate(_pname, _a) for _pname, _a, _c, _l in parsed_calls
            )
            _gate_will_skip = (
                access_level in ("owner", "family")
                and not getattr(self, "_turn_untrusted", False)
                and not _batch_has_always_gate
            )
            if not _gate_will_skip:
                for _idx, (_pname, _pargs, _pcid, _pl) in enumerate(parsed_calls):
                    _ptool = self.tools.get(_pname)
                    if _ptool is None:
                        continue  # abilities routed elsewhere; skip for this check
                    if not _is_always_gate(_pname, _pargs) \
                            and not _is_taint_gate(_pname, _pargs) \
                            and not _needs_consent(
                                access_level, _ptool.permission, _pname, _pargs):
                        continue  # read-only — no serialization needed
                    if not _first_gate_seen:
                        _first_gate_seen = True  # this one goes through as usual
                        continue
                    _queued_indices.add(_idx)
                    logger.info(
                        f"Serialize gate: queueing tool_use[{_idx}] {_pname} "
                        f"(prior gate-triggering call in same batch will run first)"
                    )

            # ── Phase 2: Execute tools in parallel ──
            is_scheduled = bool((self._message_metadata or {}).get("scheduled"))

            async def _execute_single_tool(t_name, t_args, t_call_id):
                """Execute one tool/ability and return ToolResult."""
                # Auto-inject chat_id for send_reaction if not provided by LLM
                if t_name == "send_reaction" and not t_args.get("chat_id") and self.chat_id:
                    t_args["chat_id"] = str(self.chat_id)

                # Remote node tool routing:
                # 1. Explicit: LLM passes `node` param → route to that specific node
                # 2. Implicit: this is a node CLI session → route to connected node
                target_node_id = t_args.pop("node", "") if t_name in _NODE_TOOLS else ""
                # shell dry_run is a server-side guard check: never forward it.
                _shell_dry = t_name in ("shell", "exec") and str(
                    t_args.get("dry_run", "")).strip().lower() in ("true", "1", "yes")
                if _shell_dry:
                    # A node's shell runs on that machine for every
                    # non-blocked level, so its dry run must not be refused
                    # by the server's access rule (a public node was told
                    # "shell is not available" and believed it, v1.24.49).
                    # It only classifies the command, nothing runs.
                    if target_node_id or self._get_node_connection():
                        return await self._dry_run_shell_for_node(t_args)
                    target_node_id = ""
                if target_node_id:
                    # The machine is resolved first (v1.24.32): one node token
                    # may be used on several machines; without a host the
                    # caller's own machine wins, else a single machine, else
                    # the call is refused with the list.
                    _cur = self._get_node_connection()
                    _agent = getattr(self._mgr, "_agent", None) if self._mgr else None
                    _gw = getattr(_agent, "gateway", None)
                    if not _gw:
                        return ToolResult("Error: the gateway is not running; no nodes are connected.",
                                          ok=False, error_type="node_offline")
                    node_conn, _err = _gw.resolve_node(target_node_id, prefer=_cur)
                    if not node_conn:
                        return ToolResult(f"Error: {_err}", ok=False, error_type="node_offline")
                    # Running tools on ANOTHER node is owner-only (v1.24.21);
                    # a node session may still name its own node.
                    _lvl = self.user.get("access_level", "public")
                    if self._inb() and self._inb().sender_access:
                        _lvl = self._inb().sender_access
                    if _lvl != "owner" and not (
                            _cur and getattr(_cur, "node_id", "") == node_conn.node_id):
                        return ToolResult(
                            "Error: only the owner may run tools on another node.",
                            ok=False, error_type="permission",
                        )
                    return await self._execute_tool_on_node(node_conn, t_name, t_args)
                node_conn = self._get_node_connection()
                if node_conn and t_name in _NODE_TOOLS and not _shell_dry:
                    return await self._execute_tool_on_node(node_conn, t_name, t_args)

                if self.tools.get(t_name):
                    # Auto-inject file content for memory_store_file when user
                    # uploaded a file in this turn. LLM can call with just
                    # content+category; we fill file_base64/filename/mime_type
                    # from the message metadata.
                    if t_name == "memory_store_file" and t_args.get("file_path") and not t_args.get("file_base64"):
                        # v1.24.69: in a node CLI session the file is on the
                        # user's machine; the node sends it to be stored.
                        _fnode = self._get_node_connection()
                        if _fnode and getattr(_fnode, "can_run_abilities", False):
                            try:
                                _fr = await _fnode.request_tool("file_fetch", {"path": t_args["file_path"]}, timeout=120)
                            except (asyncio.TimeoutError, ConnectionError) as e:
                                return ToolResult(f"Error: the file could not be fetched from the node: {e or type(e).__name__}",
                                                  ok=False, error_type="node_error")
                            if not _fr.get("success"):
                                return ToolResult(f"Error (node): {_fr.get('result', '')}", ok=False, error_type="node_error")
                            import os as _os
                            t_args.setdefault("filename", _os.path.basename(t_args["file_path"]))
                            t_args["file_base64"] = str(_fr.get("result", ""))
                            t_args.pop("file_path", None)
                    if t_name == "memory_store_file":
                        meta = self._message_metadata or {}
                        if not t_args.get("file_base64") and not t_args.get("file_path"):
                            # document = PDF/Office, image = photo, audio = voice
                            for key in ("document", "image", "audio"):
                                src = meta.get(key)
                                if isinstance(src, dict):
                                    # Prefer file_path (disk) over base64 (memory) when available
                                    if src.get("path"):
                                        t_args["file_path"] = src["path"]
                                    elif src.get("base64"):
                                        t_args["file_base64"] = src["base64"]
                                    else:
                                        continue
                                    if not t_args.get("filename"):
                                        t_args["filename"] = src.get("filename") or ""
                                    if not t_args.get("mime_type"):
                                        t_args["mime_type"] = src.get("mime_type") or ""
                                    break
                    # Provenance taint (mid-turn): an untrusted tool pulling
                    # external content into context flips the turn tainted, so
                    # any exec/file_write that follows in THIS turn re-arms the
                    # consent gate even if the user's own input was clean.
                    if t_name in _UNTRUSTED_TOOLS:
                        self._turn_untrusted = True
                    _tool_result = await self.tools.execute(
                        t_name, t_args, access_level,
                        scheduled=is_scheduled,
                        provider=self.provider,
                        conv=self,
                    )
                    return _tool_result
                elif self.abilities and self.abilities.get(t_name):
                    cached = getattr(self, '_cached_input_data', {})
                    if cached:
                        registered = self.abilities.get(t_name)
                        if registered and registered.instance:
                            for itype, idata in cached.items():
                                if registered.instance.handles_input_type(itype):
                                    if itype == "image":
                                        if not (t_args.get("image_base64") or t_args.get("image_url") or t_args.get("image_path")):
                                            t_args["image_base64"] = idata.get("base64", "")
                                            t_args.setdefault("mime_type", idata.get("mime_type", "image/jpeg"))
                                    elif itype == "audio":
                                        if not t_args.get("audio_base64"):
                                            t_args["audio_base64"] = idata.get("base64", "")
                                            t_args.setdefault("mime_type", idata.get("mime_type", "audio/ogg"))
                                    elif itype == "document":
                                        if not t_args.get("document_base64"):
                                            t_args["document_base64"] = idata.get("base64", "")
                                            t_args.setdefault("mime_type", idata.get("mime_type", "application/pdf"))
                                    logger.debug(f"Injected cached {itype} data into ability '{t_name}' tool call")
                                    break

                    ability_context = {
                        "user_id": self.user.get("id"),
                        "session_id": self.session_id,
                        "access_level": access_level,
                        "config": self.abilities.get(t_name).config or {},
                        "workspace": getattr(self._mgr, 'workspace_outputs', None) if self._mgr else None,
                        "_registry": self.abilities,
                        # Conversation ref + scheduled flag so the consent gate
                        # in abilities.execute can find the pending state and
                        # apply the send_* hybrid rule uniformly with tools.
                        "conv": self,
                        "scheduled": is_scheduled,
                    }
                    # Provenance taint (mid-turn): untrusted abilities (fetch_url,
                    # website_screenshot, image_analysis, pdf/office read) flip
                    # the turn tainted before dispatch, re-arming the consent
                    # gate for any destructive action later in this turn.
                    if t_name in _UNTRUSTED_TOOLS:
                        self._turn_untrusted = True
                    # v1.24.69: a node CLI session runs the ability on the
                    # user's machine; checks and consent stay here.
                    _on_node = await self._execute_ability_for_node(t_name, t_args, ability_context)
                    if _on_node is not None:
                        return _on_node
                    ability_result = await self.abilities.execute(t_name, t_args, ability_context)
                    if ability_result.get("success"):
                        content = ability_result.get("result", "")
                        if ability_result.get("media"):
                            media_path = ability_result["media"]
                            if hasattr(self, '_pending_media'):
                                self._pending_media.append(media_path)
                        return ToolResult(str(content), ok=True)
                    else:
                        return ToolResult(f"Error: {ability_result.get('error', 'Unknown error')}", ok=False, error_type="unknown")
                else:
                    return ToolResult(f"Error: Unknown tool or ability '{t_name}'", ok=False, error_type="not_found")

            async def _queued_gate_result():
                """Placeholder ToolResult for a gate-triggering tool that was
                queued behind another gate call in the same batch. Explains to
                the LLM what to do next so it re-emits the tool_use after the
                first gate is confirmed."""
                return ToolResult(
                    "Queued — sequential consent mode.\n\n"
                    "This tool call was NOT executed. Another gate-triggering "
                    "tool call in the same turn was placed at the head of the "
                    "queue and is awaiting the user's Yes/No. After the user "
                    "confirms that first call and its actual output appears, "
                    "re-emit THIS tool_use in your next assistant message and "
                    "it will be gated normally.\n\n"
                    "Do NOT claim this call succeeded or failed — it simply "
                    "hasn't run yet.",
                    ok=True,
                )

            tasks = [
                _queued_gate_result() if _i in _queued_indices
                else _execute_single_tool(name, args, tc_id)
                for _i, (name, args, tc_id, _) in enumerate(parsed_calls)
            ]
            _t_tools = _ts_time.monotonic()
            with self._busy():
                raw_results = await asyncio.gather(*tasks, return_exceptions=True)

            # Wrap exceptions as ToolResult
            results = []
            for r in raw_results:
                if isinstance(r, Exception):
                    results.append(ToolResult(f"Error: {r}", ok=False, error_type="unknown"))
                elif isinstance(r, ToolResult):
                    results.append(r)
                else:
                    # Legacy str return from abilities
                    results.append(ToolResult(str(r), ok=True))

            # ── Automatic retry for retryable failures (max 1 per tool per round) ──
            for i, result in enumerate(results):
                if result.retryable:
                    name, args, tc_id, _ = parsed_calls[i]
                    logger.info(f"Retrying retryable tool '{name}' (error_type={result.error_type})")
                    try:
                        with self._busy():
                            retry_result = await _execute_single_tool(name, args, tc_id)
                        if isinstance(retry_result, ToolResult):
                            results[i] = retry_result
                        else:
                            results[i] = ToolResult(str(retry_result), ok=True)
                    except Exception as e:
                        results[i] = ToolResult(f"Error (retry failed): {e}", ok=False, error_type="unknown")

            self._ts_add_latency("tool", _ts_time.monotonic() - _t_tools)

            # ── Phase 3: Post-process results (sequential) ──
            from .security import redact_content_output, redact_secrets_in_text
            from .communication.outbound import strip_server_paths

            for i, result in enumerate(results):
                name, args, tool_call_id, loop_record = parsed_calls[i]

                try:
                    _tool_trace.record(self, name, args, result,
                                       queued=i in _queued_indices)
                except Exception as _te:
                    logger.debug(f"tool trace: record failed: {_te}")

                # Record result for loop detection
                detector.record_result(loop_record, result.content)

                _notes = list(_call_notes.get(i, []))

                # Hint for permanent failures (rides on the tool result)
                if not result.ok and not result.retryable:
                    _notes.append(
                        f"Tool '{name}' failed permanently ({result.error_type}). Try an alternative approach."
                    )

                # Anti-hallucination: flag exec results with non-zero exit code
                # The LLM sometimes claims success despite error output.
                if name in ("exec", "shell") and result.ok:
                    import re as _re
                    _ec_match = _re.search(r'exit_code:\s*(\d+)', result.content)
                    if _ec_match and _ec_match.group(1) != "0":
                        _notes.append(
                            f"IMPORTANT: The exec command exited with code {_ec_match.group(1)} "
                            f"(non-zero = error). Report the ACTUAL output to the user. "
                            f"Do NOT claim the command succeeded."
                        )

                result_str = result.content

                # ═══════════════════════════════════════════════════════
                # GLOBAL TOOL RESULT SCRUBBER
                # BYPASS: Owner DM — owner identity is platform-verified
                # ═══════════════════════════════════════════════════════
                if not is_owner_dm:
                    tool_obj = self.tools.get(name)
                    scrub = tool_obj.scrub_level if tool_obj else "aggressive"
                    if scrub == "none":
                        pass
                    elif scrub == "safe":
                        result_str = redact_content_output(result_str)
                    else:
                        result_str = redact_secrets_in_text(result_str)
                # Collect MEDIA: only from tools trusted to send files
                # (_MEDIA_TOOLS). Any other tool result keeps its text as-is:
                # it only reaches the model's context, and model-written
                # MEDIA: lines are stripped from the final reply.
                if name in _MEDIA_TOOLS and (
                    "\n\nMEDIA: " in result_str or result_str.startswith("MEDIA: ")
                ):
                    if "\n\nMEDIA: " in result_str:
                        media_path = result_str.rsplit("\n\nMEDIA: ", 1)[1].strip()
                        result_str = result_str.rsplit("\n\nMEDIA: ", 1)[0]
                    else:
                        media_path = result_str[7:].strip()
                        result_str = ""
                    if media_path and hasattr(self, '_pending_media'):
                        self._pending_media.append(media_path)

                # Strip server paths (bypass for owner DM — platform-verified identity)
                if not is_owner_dm:
                    result_str = strip_server_paths(result_str)

                # Memory budget M: a history result that does not fit is
                # skipped whole (never cut), with a notice. See _ts_gate_m.
                if name in NO_SOFT_TRIM_TOOLS:
                    result_str = self._ts_gate_m(name, result_str)

                # Notify CLI about tool execution details
                if getattr(self, "tool_detail_callback", None):
                    try:
                        preview = result_str[:200]
                        await self.tool_detail_callback(name, args, preview)
                    except Exception:
                        pass

                tool_meta = {"tool_name": name}
                if tool_call_id:
                    tool_meta["tool_call_id"] = tool_call_id
                await self.save_message("tool", result_str, metadata=tool_meta)

                # On-demand guide and the sub-agent constraint ride on this
                # tool result instead of a mid-turn system message. Providers
                # hoist system messages into the system prompt (Anthropic
                # system array, Gemini systemInstruction, Codex instructions),
                # which changed the prompt mid-turn and invalidated every
                # cached history prefix after it. Context copy only: the raw
                # result is what gets persisted, so history does not carry
                # the guide on every turn that calls shell/read_source.
                _ctx_result = result_str
                if _notes:
                    _ctx_result = f"{_ctx_result}\n\n" + "\n".join(_notes)
                _guide = self._get_on_demand_guide(name, args, _injected_guides)
                if _guide:
                    _ctx_result = f"{_ctx_result}\n\n{_guide}"
                if name == "spawn_subagent":
                    _ctx_result = (
                        f"{_ctx_result}\n\n"
                        "CRITICAL: A sub-agent has been spawned and is running in the background. "
                        "You do NOT know its progress or results yet. "
                        "NEVER claim the task is done, report numbers (e.g. '110 processed'), "
                        "or fabricate progress. Only say: the task has been delegated and the user "
                        "will be notified when it completes. If the user asks for progress, "
                        "use the subagent_status tool to check — do NOT guess."
                    )
                context.append(ChatMessage(role="tool", content=_ctx_result, metadata=tool_meta))

            # On-demand guides / sub-agent constraint: appended to the tool
            # result above (cache-safe), no longer injected as system messages.

            # Early exit — a consent gate held mid-loop. Do NOT let the
            # model iterate again in the same turn: its next tool_result
            # (the "balas ya" prompt) would be its own signal, and misreads
            # of that signal have driven duplicate re-emits before. The
            # marker-injection at the tail of _chat_inner will replace the
            # outgoing response with the canonical consent prompt for the
            # channel, so the user still sees Yes/No properly.
            if getattr(self, "_pending_consent_hash", ""):
                logger.info(
                    f"Tool loop: gate held mid-turn "
                    f"(hash={self._pending_consent_hash}) — terminating loop early"
                )
                break

            # Small delay between tool call rounds to avoid rate limiting
            await asyncio.sleep(1.0)

            # Hot-reload: identity/soul/rules may have changed mid-turn
            # (update_soul -> refresh_system_prompts). The system message was
            # snapshotted at build_context time, so without this the whole
            # remainder of the turn would run under the OLD rules.
            self._sync_system_prompt(context, access_level)

            # Get next response — may contain more tool calls
            # Auto-retry on vague 400 errors
            for _vague_attempt in range(3):
                try:
                    current = await self._llm_call(
                        "tool_loop",
                        messages=context,
                        tools=tool_schemas if tool_schemas else None,
                        stream_callbacks=self.stream_callbacks,
                        **self._build_chat_kwargs(),
                    )
                    break
                except (RuntimeError, LLMBadRequestError) as _re:
                    _msg = str(_re)
                    _is_vague = '"message":"Error"' in _msg or '"message": "Error"' in _msg
                    if _is_vague and _vague_attempt < 2:
                        logger.warning(f"Vague 400 in tool loop, retrying in 2s ({_vague_attempt + 1}/3)")
                        await asyncio.sleep(2.0)
                        continue
                    raise
            usage.add(current)
            # Cut off at the output limit (v1.25.76): no tool call and no
            # finished text is not the end of the work. Tell the model and
            # let it go on, a few times at most.
            from .llm.provider import cut_off, cut_off_note, attach_note, CUT_OFF_RETRIES
            _cuts = 0
            while cut_off(current) and _cuts < CUT_OFF_RETRIES:
                _cuts += 1
                logger.warning(f"Tool loop: reply cut off at the output limit "
                               f"(out={current.output_tokens}), retry {_cuts}/{CUT_OFF_RETRIES}")
                attach_note(context, cut_off_note(current))
                current = await self._llm_call(
                    "cut_off_retry",
                    messages=context,
                    tools=tool_schemas if tool_schemas else None,
                    stream_callbacks=self.stream_callbacks,
                    **self._build_chat_kwargs(),
                )
                usage.add(current)
            round_num += 1

        _timed_out = _time.monotonic() >= _loop_deadline and current.tool_calls
        if loop_stuck or _timed_out:
            # Force a final text response with no tools
            reason = "tool call loop detected" if loop_stuck else f"tool loop timeout ({_timeout_sec}s, {round_num} rounds)"
            logger.warning(f"Forcing final response: {reason}")

            _stop = f"STOP. {reason.capitalize()}. Summarize what you've done so far and respond to the user with what you have."
            # Ride on the last tool result (cache-safe); a system message
            # would be hoisted into the system prompt and rewrite history.
            if context and context[-1].role == "tool":
                _last = context[-1]
                context[-1] = ChatMessage(
                    role="tool",
                    content=f"{_last.content}\n\n{_stop}" if _last.content else _stop,
                    metadata=_last.metadata,
                )
            else:
                context.append(ChatMessage(role="system", content=_stop))

            # Disable thinking for forced final — all output budget goes to text
            _forced_kwargs = self._build_chat_kwargs()
            _forced_kwargs["thinking_budget"] = 0
            _forced_kwargs.pop("top_p", None)
            _forced_kwargs.pop("top_k", None)
            current = await self._llm_call(
                "forced_final",
                messages=context,
                tools=None,
                stream_callbacks=self.stream_callbacks,
                **_forced_kwargs,
            )
            usage.add(current)
            logger.info(f"Forced response: content={len(current.content or '')} chars, thinking={len(current.thinking or '')} chars, tool_calls={len(current.tool_calls or [])}, in={current.input_tokens}, out={current.output_tokens}")

        # Reset context after tool execution
        set_owner_dm(False)
        set_current_user(None)
        set_current_chat(None, None)

        # If final response is empty (e.g. thinking-only), retry once with an
        # explicit text-output nudge.
        #
        # NOTE: thinking_budget=0 alone is a NO-OP on adaptive models (Claude
        # 4.6+ / 5.x). anthropic.py forces thinking={"type": "adaptive"} and
        # ignores the budget entirely, because that lineage has no "off"
        # switch; temperature/top_p/top_k are not sent for adaptive either.
        # So the old retry re-sent a near-identical request and predictably
        # came back empty again (observed 2026-11-02: stop_reason='refusal'
        # then 'end_turn', both thinking-only). The retry now changes the
        # PROMPT as well, which is the only lever that still works there.
        if not (current.content or "").strip():
            logger.warning(f"Tool loop final response empty after {usage.rounds} rounds — retrying with text-output nudge")
            try:
                _retry_kwargs = self._build_chat_kwargs()
                _retry_kwargs["thinking_budget"] = 0  # effective on non-adaptive models only
                _retry_kwargs.pop("top_p", None)  # can't send both temperature + top_p
                _retry_kwargs.pop("top_k", None)

                # Ride the nudge on the last tool result when possible: a system
                # message would be hoisted into the system prompt and invalidate
                # every cached history prefix (same reasoning as forced-final
                # above). Copy the list so history itself stays untouched.
                _nudge = (
                    "Your previous reply contained no text for the user. "
                    "Reply NOW with plain text only: report what you found, or say "
                    "plainly that you could not complete it. Do not call any tool."
                )
                _retry_context = list(context)
                if _retry_context and _retry_context[-1].role == "tool":
                    _rl = _retry_context[-1]
                    _retry_context[-1] = ChatMessage(
                        role="tool",
                        content=f"{_rl.content}\n\n{_nudge}" if _rl.content else _nudge,
                        metadata=_rl.metadata,
                    )
                else:
                    _retry_context.append(ChatMessage(role="system", content=_nudge))

                current = await self._llm_call(
                    "empty_nudge",
                    messages=_retry_context,
                    tools=None,
                    stream_callbacks=self.stream_callbacks,
                    **_retry_kwargs,
                )
                usage.add(current)
                if (current.content or "").strip():
                    logger.info(f"Retry with nudge succeeded: {len(current.content)} chars")
                else:
                    logger.warning("Retry with nudge also empty (thinking-only or stopped early) — using fallback")
            except Exception as e:
                logger.error(f"Retry with nudge failed: {e}")

        # Still empty after retry — use fallback message
        if not (current.content or "").strip():
            fallback = f"[Completed {usage.rounds} tool rounds but could not generate a text response. Please try asking again.]"
            current = ChatResponse(
                content=fallback,
                model=current.model,
                input_tokens=current.input_tokens,
                output_tokens=current.output_tokens,
                tool_calls=None,
                thinking=current.thinking,
                stop_reason=current.stop_reason,
                cache_read_tokens=current.cache_read_tokens,
                cache_write_tokens=current.cache_write_tokens,
            )

        logger.info(f"Tool loop done: {usage.rounds} rounds, in={usage.last_input}, out={usage.total_output}")
        return usage.apply_to(current)


    @_keeps_lock_alive
    async def _ability_first_preprocess(
        self, user_message: str, metadata: dict
    ) -> tuple[str, Optional[dict]]:
        """Ability-first pre-processing for all input types.
        
        Scans metadata for known input types (image, audio, document, etc.)
        and checks if any registered ability can handle them via pre_process().
        
        If an ability handles the input:
        - Its text result is appended to user_message
        - The raw input is stripped from metadata (prevents double-processing)
        
        If no ability handles it:
        - Metadata stays intact for native LLM processing (if provider supports it)
        
        This is the ENGINE-LEVEL implementation of the ability-first principle.
        Works for ALL abilities — bundled and self-created.
        
        Returns:
            Tuple of (updated_user_message, updated_metadata)
        """
        if not self.abilities:
            return user_message, metadata
        
        # Known input types to check in metadata
        # Each maps to: metadata key, native LLM capability check, label for logging
        INPUT_TYPES = {
            "image": {
                "meta_key": "image",
                "native_check": lambda: self.provider.supports_vision,
                "label": "Image analysis",
            },
            "images": {
                # Album / multi-photo message. telegram.py buffers a media-group
                # and stores the ordered list under metadata['images']. Route it
                # to image_analysis.pre_process (which iterates the list) instead
                # of silently dropping every photo but the first.
                "meta_key": "images",
                "native_check": lambda: self.provider.supports_vision,
                "label": "Image analysis",
            },
            "audio": {
                "meta_key": "audio",
                "native_check": lambda: False,  # No LLM natively handles audio input (yet)
                "label": "Audio transcription",
            },
            "document": {
                "meta_key": "document",
                "native_check": lambda: False,  # Documents need parsing
                "label": "Document processing",
            },
        }
        
        # Use original_text (without channel instructions) as ability prompt
        ability_prompt = metadata.get("original_text") or user_message

        for input_type, spec in INPUT_TYPES.items():
            input_data = metadata.get(spec["meta_key"])
            if not input_data:
                continue

            # Snapshot the raw input BEFORE any stripping so a later
            # tool-call retry can access it. The tool loop (in
            # _handle_tool_calls) auto-injects from self._cached_input_data
            # when the LLM emits e.g. image_analysis(prompt="…") without
            # pixels — common flow: pre_process succeeds → text description
            # injected → LLM decides to re-analyze from a different angle →
            # calls the tool → tool loop pulls the raw bytes from HERE.
            # Without this snapshot the tool call would fail with
            # "Either image_url or image_base64 is required" and the model
            # would surface "aku nggak bisa baca gambarnya" to the user
            # even though the pixels are literally one dict away.
            self._cached_input_data[input_type] = input_data

            # v1.23.98: /vision set to the chat model itself -> the chat model
            # reads the image natively; no second call through the ability.
            if input_type in ("image", "images") and self._vision_is_chat_model():
                logger.info(f"{spec['label']}: /vision model is the chat model, passed natively")
                continue

            # Find a priority ability that handles this input type
            result_text = None
            for registered in self.abilities.list_enabled("owner"):
                # Skip abilities that opted out of priority pre-processing
                if not getattr(registered.instance, 'priority', True):
                    continue
                if not registered.instance.handles_input_type(input_type):
                    continue

                # Lazy dependency install on first pre_process call (same as
                # registry.execute()). A failed install is a failure of this
                # ability: raised as-is, never handed to another ability or
                # to the chat model.
                if not getattr(registered, 'deps_ensured', False):
                    dep_ok, dep_msg = await registered.instance.ensure_dependencies()
                    if not dep_ok:
                        from .abilities.base import AbilityError
                        raise AbilityError(
                            registered.name, f"dependencies not ready: {dep_msg}"
                        )
                    registered.deps_ensured = True
                    if dep_msg:
                        logger.info(f"Ability '{registered.name}' deps: {dep_msg}")

                # pre_process contract: text = handled; None = not this
                # ability's input (e.g. office ignores PDFs); exception =
                # failed. A failure propagates unchanged and ends the turn —
                # no other ability or model takes over.
                try:
                    result_text = await registered.instance.pre_process(
                        input_type, input_data, ability_prompt,
                        config=registered.config,
                    )
                except EmbeddingUnavailableError:
                    raise
                except Exception as e:
                    # v1.23.54: the error must name the ability that failed,
                    # not the chat model (which never ran this turn).
                    from .abilities.base import AbilityError
                    if isinstance(e, AbilityError):
                        if not e.ability:
                            e.ability = registered.name
                        raise
                    raise AbilityError(
                        registered.name, f"{type(e).__name__}: {e}"
                    ) from e
                if result_text:
                    logger.info(
                        f"{spec['label']} via ability '{registered.name}': "
                        f"{len(result_text)} chars"
                    )
                    break  # First ability that handles the input wins

            if result_text:
                # Ability succeeded — inject result, strip raw input
                user_message = f"{user_message}\n\n[{spec['label']} result: {result_text}]"
                metadata = {k: v for k, v in metadata.items() if k != spec["meta_key"]}
                self._message_metadata = metadata if metadata else None
            else:
                # No ability claimed this input. That is not a failure —
                # the chat model reads it natively if it can.
                if spec["native_check"]():
                    # LLM supports this natively — keep metadata, let LLM handle it
                    logger.info(f"{spec['label']}: no ability handles this input, passed to chat model natively")
                else:
                    # Plain-text documents (.md/.txt/.csv/.json/source code)
                    # need no ability at all: their bytes ARE the content.
                    # Read and inline directly before giving up.
                    inlined = None
                    if input_type == "document" and isinstance(input_data, dict):
                        inlined = self._inline_text_document(input_data)
                    if inlined is not None:
                        fname = input_data.get("filename") or "file"
                        user_message = (
                            f"{user_message}\n\n"
                            f"[Contents of {fname}:]\n{inlined}"
                        )
                        logger.info(
                            f"{spec['label']}: inlined text document "
                            f"({len(inlined)} chars, no ability needed)"
                        )
                        metadata = {k: v for k, v in metadata.items() if k != spec["meta_key"]}
                        self._message_metadata = metadata if metadata else None
                    else:
                        # No native support — strip and show error
                        logger.warning(f"{spec['label']}: no ability handles this input and the model cannot read it natively")
                        user_message = f"{user_message}\n\n[{spec['label']}: no enabled ability handles this input and the model cannot read it natively. Tell the user exactly that.]"
                        metadata = {k: v for k, v in metadata.items() if k != spec["meta_key"]}
                        self._message_metadata = metadata if metadata else None
        
        return user_message, metadata if metadata else None

    # Text-like MIME types and extensions whose raw bytes are directly
    # readable as UTF-8 - no parsing ability required.
    _TEXT_DOC_EXTS = (
        ".md", ".markdown", ".txt", ".text", ".csv", ".tsv", ".log",
        ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
        ".xml", ".html", ".htm", ".rst", ".py", ".js", ".ts", ".sh",
        ".sql", ".c", ".h", ".cpp", ".go", ".rs", ".java", ".rb",
    )
    _TEXT_DOC_MAX = 200_000  # ~200 KB safety cap for inlining

    def _vision_is_chat_model(self) -> bool:
        """v1.23.98: True when /vision picks the same /models entry as the
        chat model and that model reads images."""
        try:
            reg = self.abilities.get("image_analysis") if self.abilities else None
            if not reg or not getattr(reg, "enabled", False):
                return False
            key = (reg.config or {}).get("model_key") or ""
            chat = getattr(self.provider, "_chat", self.provider)
            return (bool(key) and key == getattr(chat, "entry_key", "")
                    and bool(self.provider.supports_vision))
        except Exception:
            return False

    def _inline_text_document(self, doc: dict) -> Optional[str]:
        """If a document is plain text, return its decoded content.

        Returns None when the document is not text-like or cannot be read,
        so the caller can fall through to the normal error path.
        """
        mime = (doc.get("mime_type") or "").lower()
        fname = (doc.get("filename") or "").lower()
        path = doc.get("path")
        is_text = (
            mime.startswith("text/")
            or mime in ("application/json", "application/xml",
                        "application/x-yaml", "application/yaml")
            or fname.endswith(self._TEXT_DOC_EXTS)
        )
        if not is_text:
            return None
        # Prefer base64 (survives disk cleanup); fall back to on-disk path.
        raw = None
        b64 = doc.get("base64")
        if b64:
            try:
                import base64 as _b64
                raw = _b64.b64decode(b64)
            except Exception:
                raw = None
        if raw is None and path:
            try:
                with open(path, "rb") as fh:
                    raw = fh.read()
            except Exception as e:
                logger.warning(f"_inline_text_document: read failed: {e}")
                return None
        if not raw:
            return None
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = raw.decode("utf-8", errors="replace")
            except Exception:
                return None
        if len(text) > self._TEXT_DOC_MAX:
            text = text[: self._TEXT_DOC_MAX] + "\n\n[... truncated ...]"
        return text


SUBAGENT_HISTORY_CHARS = 6000   # the sub-agent's own words kept in history
WAKE_CHAIN_MAX = 3              # main-agent turns after sub-agents without a user message
_REPORT_MARK = "\n\n--- EXECUTION REPORT"


def subagent_history_text(full: str, limit: int = SUBAGENT_HISTORY_CHARS) -> str:
    """The sub-agent result for history (v1.25.76): a long narrative keeps
    its head and tail, the execution report at the end is always kept whole.
    Cut at 2000 from the front, the report (tool calls, failures) was lost
    and only the claim 'done' remained."""
    i = full.find(_REPORT_MARK)
    body, report = (full[:i], full[i:]) if i >= 0 else (full, "")
    if len(body) > limit:
        head = limit * 2 // 3
        tail = limit - head
        body = (body[:head] + f"\n\n[... {len(body) - limit} characters left out ...]\n\n"
                + body[-tail:])
    return body + report


def subagent_failed_tools(result: str) -> int:
    """Failed tool calls counted in the execution report."""
    i = (result or "").find(_REPORT_MARK)
    if i < 0:
        return 0
    return sum(int(n) for n in _re.findall(r"(\d+) failed", result[i:]))


def subagent_wake_text(run_id: str, status: str, reason: str = "") -> str:
    """The note that starts the main agent's turn after a sub-agent."""
    why = f" ({reason})" if reason else ""
    return (
        f"[Automatic turn, not a message from the user: sub-agent {run_id[:8]} ended, "
        f"status {status}{why}. The user saw only a short notice.]\n"
        "Its result and execution report are in the conversation above. Check the work "
        "before you report: compare the report (tool calls, failures) with what it claims, "
        "and look at the files or results it names (file_read, shell) when the task made "
        "any. Then tell the user briefly what was done and checked, and what was not. If "
        "work remains and the task still stands, go on with it (yourself, or a sub-agent "
        "with resume_from). Claim nothing that you did not see."
    )

class ConversationManager:
    """Manages multiple conversations across users and platforms."""

    def __init__(
        self,
        provider: LLMProvider,
        memory: MemoryEngine,
        tools: ToolRegistry,
        abilities: Optional[AbilityRegistry] = None,
        context_mgr: Optional[ContextManager] = None,
        subagents=None,
    ):
        self.provider = provider
        self.memory = memory
        self.tools = tools
        self.abilities = abilities
        self.context_mgr = context_mgr or ContextManager()
        self.subagents = subagents
        self.workspace_outputs: Optional[str] = None  # Set by agent after init
        self._active: dict[str, Conversation] = {}
        self._delivery_callbacks: list = []  # Multi-slot: channels register via add/remove
        self._wake_tasks: set = set()  # main-agent turns after a sub-agent (v1.25.76)
        self._status_callbacks: list = []  # Multi-slot: channels register via add/remove
        self._tool_callback = None  # Single-slot (CLI only, per-cycle)
        self._stream_callbacks: Optional[StreamCallbacks] = None  # CLI streaming
        self._tool_detail_callback = None  # async (name, args, result_preview) — CLI tool display
        # session key -> {stream, tool, tool_detail} of one chat (v1.24.68)
        self._session_callbacks: dict[str, dict] = {}
        self._node_connections: dict[str, object] = {}  # chat_id → NodeConnection (remote nodes)

        # Wire up sub-agent completion callback
        if self.subagents:
            self.subagents.set_completion_callback(self._on_subagent_complete)
            self.subagents.set_start_callback(self._on_subagent_start)

    def is_any_chat_active(self) -> bool:
        """Check if any conversation is currently processing a chat request."""
        return any(conv._processing for conv in self._active.values())

    async def _on_subagent_start(self, run_id: str, task: str, parent_session_id: int, resumed_from: str = None):
        """Called when a sub-agent starts. Sends a short notice to the parent session."""
        from .subagent import format_subagent_start_notice
        msg = format_subagent_start_notice(resumed=bool(resumed_from))

        # Deliver via callbacks (e.g., Telegram, WhatsApp)
        if self._delivery_callbacks:
            for cb in self._delivery_callbacks:
                try:
                    await cb(msg, parent_session_id)
                except Exception as e:
                    logger.error(f"Failed to deliver sub-agent start via {cb}: {e}")
        else:
            logger.info(f"Sub-agent started (no delivery callback): {msg[:200]}")

    async def _on_subagent_complete(self, run_id: str, status: str, result: str,
                                    parent_session_id: int, reason: str = ""):
        """Called when a sub-agent finishes.

        The user gets a short notice (outcome, failed tools, reason if it
        stopped); the result goes into the chat's history with its execution
        report whole. Then the main agent gets a turn of its own (v1.25.76,
        Riyo 1 Jan 2027): it checks the work and reports or goes on, instead
        of waiting for the user's next message.
        """
        from .subagent import format_subagent_notice
        failed = subagent_failed_tools(result)
        msg = format_subagent_notice(status, reason, failed)

        if status == "completed":
            full = f"✅ Sub-agent completed (run: {run_id[:8]})\n\n{result}"
        elif status == "incomplete":
            full = (
                f"⚠️ Sub-agent incomplete (run: {run_id[:8]}) — {reason or 'stopped early'}. "
                f"Partial result below; continue manually or spawn another "
                f"sub-agent with resume_from.\n\n{result}"
            )
        else:
            full = f"❌ Sub-agent {status} (run: {run_id[:8]})\n\n{result}"

        # Save to conversation history so the LLM knows the sub-agent finished.
        conv = self._find_conversation_by_session(parent_session_id)
        if conv:
            try:
                await conv.save_message("system", subagent_history_text(full), metadata={
                    "type": "subagent_result",
                    "run_id": run_id,
                    "status": status,
                })
            except Exception as e:
                logger.error(f"Failed to save sub-agent result to history: {e}")

        await self._deliver(msg, parent_session_id)

        # The main agent's own turn: not for a run the user cancelled
        if conv and status != "cancelled":
            t = asyncio.create_task(self._wake_after_subagent(conv, run_id, status, reason))
            self._wake_tasks.add(t)
            t.add_done_callback(self._wake_tasks.discard)

    async def _deliver(self, text: str, session_id: int, as_reply: bool = False) -> None:
        """Send text to the chat of a session through every channel's delivery
        callback. as_reply: a reply of the agent (formatted and with media
        where the channel can), else a plain notice."""
        if not self._delivery_callbacks:
            logger.info(f"Sub-agent delivery (no callback): {text[:200]}")
            return
        import inspect
        for cb in self._delivery_callbacks:
            try:
                takes = as_reply and "as_reply" in inspect.signature(cb).parameters
                if takes:
                    await cb(text, session_id, as_reply=True)
                else:
                    await cb(text, session_id)
            except Exception as e:
                logger.error(f"Failed to deliver via {cb}: {e}")

    async def _wake_after_subagent(self, conv, run_id: str, status: str, reason: str) -> None:
        """One turn for the main agent after a sub-agent ends: it reads the
        result above, checks the work and tells the user, or goes on."""
        from . import maintenance as _maint
        if _maint.active():
            return
        # at most WAKE_CHAIN_MAX of these turns in a row without a message of
        # the user: a turn that spawns again and again stops there
        chain = int(getattr(conv, "_wake_chain", 0) or 0)
        if chain >= WAKE_CHAIN_MAX:
            logger.info(f"Sub-agent {run_id[:8]}: no main-agent turn ({chain} in a row already)")
            return
        conv._wake_chain = chain + 1
        note = subagent_wake_text(run_id, status, reason)
        try:
            task = asyncio.current_task()
            if task is not None:
                _maint.track(task)
            try:
                reply = await conv.chat(note, message_metadata={"subagent_wake": True,
                                                                "run_id": run_id})
            finally:
                if task is not None:
                    _maint.untrack(task)
        except Exception as e:
            logger.error(f"Main agent turn after sub-agent {run_id[:8]} failed: {e}")
            return
        if reply and reply.strip():
            await self._deliver(reply, conv.session_id, as_reply=True)

    def _find_conversation_by_session(self, session_id: int) -> Optional[Conversation]:
        """Find an active conversation by session ID."""
        for conv in self._active.values():
            if conv.session_id == session_id:
                return conv
        return None

    def add_delivery_callback(self, callback):
        """Register a callback for delivering sub-agent results.

        callback(message: str, parent_session_id: int) -> None
        Multiple channels can register (Telegram, WhatsApp, etc.).
        """
        if callback not in self._delivery_callbacks:
            self._delivery_callbacks.append(callback)

    def remove_delivery_callback(self, callback):
        """Unregister a delivery callback."""
        try:
            self._delivery_callbacks.remove(callback)
        except ValueError:
            pass

    def add_status_callback(self, callback):
        """Register a callback for status notifications.

        callback(session_id: int, message: str) -> None
        Multiple channels can register (Telegram, WhatsApp, CLI, etc.).
        """
        if callback not in self._status_callbacks:
            self._status_callbacks.append(callback)

    def remove_status_callback(self, callback):
        """Unregister a status callback."""
        try:
            self._status_callbacks.remove(callback)
        except ValueError:
            pass

    def set_tool_callback(self, callback):
        """Set callback for tool activity notifications.

        callback(tool_name: str) -> None
        """
        self._tool_callback = callback

    def set_stream_callbacks(self, callbacks: Optional[StreamCallbacks]):
        """Set streaming callbacks (CLI only). Applied to conversations in handle_message."""
        self._stream_callbacks = callbacks

    def set_tool_detail_callback(self, callback):
        """Set callback for detailed tool execution display.

        callback(tool_name: str, args: dict, result_preview: str) -> Awaitable
        """
        self._tool_detail_callback = callback

    def set_session_callbacks(self, platform: str, chat_id: str, *, stream=None,
                              tool=None, tool_detail=None) -> None:
        """Streaming and tool display for ONE chat (v1.24.68). A node CLI
        session registers its own here; other chats never see them."""
        self._session_callbacks[self._session_key(platform, chat_id)] = {
            "stream": stream, "tool": tool, "tool_detail": tool_detail}

    def clear_session_callbacks(self, platform: str, chat_id: str) -> None:
        self._session_callbacks.pop(self._session_key(platform, chat_id), None)

    def _callbacks_for(self, platform: str, chat_id: str) -> tuple:
        """(stream, tool, tool_detail) for a turn of this chat. The
        manager-wide slots belong to the in-process CLI (platform "cli").
        They used to go to every turn, so a WhatsApp reply typed while a
        node CLI was waiting streamed into that terminal."""
        scoped = getattr(self, "_session_callbacks", {}).get(self._session_key(platform, chat_id))
        if scoped is not None:
            return scoped.get("stream"), scoped.get("tool"), scoped.get("tool_detail")
        if platform == "cli":
            return (getattr(self, "_stream_callbacks", None), getattr(self, "_tool_callback", None),
                    getattr(self, "_tool_detail_callback", None))
        return None, None, None

    def _session_key(self, platform: str, chat_id: str) -> str:
        return f"{platform}:{chat_id}"

    async def get_or_create_session(
        self,
        platform: str,
        chat_id: str,
        user: dict,
        extra_context: str = None,
        inbound: Optional["InboundContext"] = None,
    ) -> Conversation:
        """Get existing conversation or create new one.

        InboundContext is the SINGLE SOURCE OF TRUTH for chat context.
        is_group, chat_name, etc. are all derived from it.

        Args:
            platform: Platform identifier (telegram, etc.)
            chat_id: Chat/conversation ID
            user: User dict with access_level, id, etc.
            extra_context: Optional extra context for system prompt (e.g., CLI cwd)
            inbound: InboundContext with full message metadata

        Returns:
            Conversation instance
        """
        key = self._session_key(platform, chat_id)

        if key in self._active:
            # Update inbound context (may change per message, e.g. different sender in group)
            existing = self._active[key]
            if inbound:
                existing.inbound = inbound
                existing.is_group = inbound.is_group
            await self._follow_access_change(existing, user, extra_context)
            return existing

        async with get_connection() as conn:
            row = await conn.fetchrow("""
                SELECT id FROM sessions
                WHERE platform = $1 AND platform_chat_id = $2 AND status = 'active'
                ORDER BY updated_at DESC LIMIT 1
            """, platform, chat_id)

            if row:
                session_id = row["id"]
            else:
                row = await conn.fetchrow("""
                    INSERT INTO sessions (user_id, platform, platform_chat_id)
                    VALUES ($1, $2, $3)
                    RETURNING id
                """, user.get("id"), platform, chat_id)
                session_id = row["id"]

        # Build system prompt with tools and abilities for this user's access level
        access_level = user.get("access_level", "public")
        tool_schemas = self.tools.to_openai_schema(access_level)
        ability_schemas = self.abilities.to_openai_schema(access_level) if self.abilities else []
        system_prompt = await get_full_prompt(
            user=user,
            tools=tool_schemas,
            abilities=ability_schemas,
            extra_context=extra_context,
            inbound=inbound,
        )

        # ═══════════════════════════════════════════════════════════════
        # Per-group/per-user model override
        # ═══════════════════════════════════════════════════════════════
        conv_provider = self.provider  # default
        conv_model_key: Optional[str] = None
        if inbound and inbound.is_group and inbound.chat_id:
            from .db.models import get_group
            group = await get_group(platform, str(inbound.chat_id))
            if group:
                group_model = (group.get("settings") or {}).get("model")
                if group_model and hasattr(self, '_agent') and self._agent:
                    override = await self._agent.create_provider_for_model(group_model)
                    if override:
                        conv_provider = override
                        conv_model_key = group_model
                        logger.info(f"Group {inbound.chat_id} using model override: {group_model}")

        # Per-user model override (DM only — group model takes precedence)
        if conv_provider is self.provider and user:
            user_model = (user.get("preferences") or {}).get("model")
            if user_model and hasattr(self, '_agent') and self._agent:
                override = await self._agent.create_provider_for_model(user_model)
                if override:
                    conv_provider = override
                    conv_model_key = user_model
                    logger.info(f"User {user.get('platform_id')} using model override: {user_model}")

        conv = Conversation(
            provider=conv_provider,
            memory=self.memory,
            tools=self.tools,
            context_mgr=self.context_mgr,
            session_id=session_id,
            user=user,
            system_prompt=system_prompt,
            abilities=self.abilities,
            inbound=inbound,
        )

        conv._mgr = self  # Back-reference for status callbacks
        conv._model_key = conv_model_key

        # Load history EAGERLY — before any chat() call can save a message
        # and make _message_cache non-empty (which would skip load_history
        # in build_context). This is the fix for restart amnesia.
        await conv.load_history()

        # With Limit N history loading, only last N messages are loaded.

        # Load per-model LLM params from model registry
        from .db.models import get_config as _get_config
        active_models = await _get_config("provider.models", [])
        # Resolve effective model key: group override > user override > global default
        effective_key = await _get_config("provider.active_model", "gemini-pro")
        if inbound and inbound.is_group and inbound.chat_id:
            from .db.models import get_group as _get_group
            _group = await _get_group(platform, str(inbound.chat_id))
            if _group:
                _gm = (_group.get("settings") or {}).get("model")
                if _gm:
                    effective_key = _gm
        elif user:
            _um = (user.get("preferences") or {}).get("model")
            if _um:
                effective_key = _um
        model_entry = next((m for m in active_models if m.get("key") == effective_key), {})
        conv.model_params = model_entry.get("params") or {}
        # If no params stored, fall back to driver defaults
        if not conv.model_params:
            _driver = model_entry.get("driver", "")
            _defaults = {
                "google_cca":   {"temperature": 0.7, "max_tokens": None, "thinking_budget": -1,    "top_p": 0.95, "top_k": 40,   "frequency_penalty": None, "presence_penalty": None, "chars_per_token": 4.0},
                "codex":        {"temperature": 0.7, "max_tokens": None, "thinking_budget": 10000, "top_p": 1.0,  "top_k": None, "frequency_penalty": 0,    "presence_penalty": 0,    "chars_per_token": 4.0},
                "xai":          {"temperature": 0.7, "max_tokens": None, "thinking_budget": 10000, "top_p": 1.0,  "top_k": None, "frequency_penalty": 0,    "presence_penalty": 0,    "chars_per_token": 4.0},
                "anthropic":    {"temperature": 0.3, "max_tokens": None, "thinking_budget": 32000, "top_p": 0.99, "top_k": 50,   "frequency_penalty": None, "presence_penalty": None, "chars_per_token": 4.0},
                "openai_compat":{"temperature": 0.7, "max_tokens": None, "thinking_budget": None,  "top_p": 1.0,  "top_k": None, "frequency_penalty": 0,    "presence_penalty": 0,    "chars_per_token": 4.0},
                "together":     {"temperature": 0.7, "max_tokens": None, "thinking_budget": None,  "top_p": 1.0,  "top_k": None, "frequency_penalty": 0,    "presence_penalty": 0,    "chars_per_token": 4.0},
                "ollama":       {"temperature": 0.7, "max_tokens": None, "thinking_budget": None,  "top_p": 0.9,  "top_k": 40,   "frequency_penalty": None, "presence_penalty": None, "chars_per_token": 4.0},
                "_default":     {"temperature": 0.7, "max_tokens": None, "thinking_budget": None,  "top_p": 1.0,  "top_k": None, "frequency_penalty": 0,    "presence_penalty": 0,    "chars_per_token": 4.0},
            }
            conv.model_params = _defaults.get(_driver, _defaults["_default"]).copy()
        # Load per-model reasoning_visible
        conv.reasoning_visible = bool(model_entry.get("reasoning_visible", False))

        self._active[key] = conv
        return conv

    async def _follow_access_change(self, conv: "Conversation", user: Optional[dict],
                                    extra_context: Optional[str] = None) -> bool:
        """Apply an access-level change of the session's own user to a cached session.

        The cached Conversation kept the user dict (and the tool list in its
        system prompt) from when it was created, so raising someone from
        public to family in /members had no effect until a restart. Channels
        pass a fresh users row on every message; when it is the same user
        with a different access level, take it and rebuild the prompt.
        Group sessions are left alone: their session user is not the sender
        (sender access there comes from the group member registry).
        """
        if conv.is_group or not user or not conv.user:
            return False
        if user.get("id") is None or user.get("id") != conv.user.get("id"):
            return False
        new_level = user.get("access_level", "public")
        old_level = conv.user.get("access_level", "public")
        if new_level == old_level:
            return False
        from .boot import get_full_prompt
        conv.user = user
        tool_schemas = self.tools.to_openai_schema(new_level)
        ability_schemas = self.abilities.to_openai_schema(new_level) if self.abilities else []
        conv.system_prompt = await get_full_prompt(
            user=user,
            tools=tool_schemas,
            abilities=ability_schemas,
            extra_context=extra_context,
            inbound=conv.inbound,
        )
        conv._sys_epoch += 1
        logger.info(f"Session {conv.session_id}: access {old_level} -> {new_level}, prompt rebuilt")
        return True

    async def refresh_system_prompts(self):
        """Rebuild system prompts for all active conversations.

        Called after ability changes (create/enable/disable) so that the
        LLM sees updated tool descriptions without requiring a restart.
        """
        from .boot import get_full_prompt

        for key, conv in self._active.items():
            try:
                access_level = conv.user.get("access_level", "public")
                tool_schemas = self.tools.to_openai_schema(access_level)
                ability_schemas = (
                    self.abilities.to_openai_schema(access_level) if self.abilities else []
                )
                new_prompt = await get_full_prompt(
                    user=conv.user,
                    tools=tool_schemas,
                    abilities=ability_schemas,
                    inbound=conv.inbound,
                )
                conv.system_prompt = new_prompt
                # Signal live turns that their snapshot is stale.
                conv._sys_epoch += 1
                logger.debug(f"Refreshed system prompt for session {key}")
            except Exception as e:
                logger.error(f"Failed to refresh prompt for {key}: {e}")

    async def handle_message(
        self,
        platform: str,
        chat_id: str,
        user: dict,
        message: str,
        message_metadata: Optional[dict] = None,
    ) -> str:
        """Handle an incoming message. Returns agent response.

        InboundContext must be present in message_metadata["inbound"].
        All chat context (is_group, chat_name, sender, etc.) comes from it.

        Args:
            platform: Platform identifier
            chat_id: Chat/conversation ID
            user: User dict
            message: Message content
            message_metadata: Metadata dict. Must contain "inbound" (InboundContext).

        Returns:
            Agent response string
        """
        # Maintenance gate (/restore): no channel, node or task may start a
        # turn while the database is being replaced. DM: notice; group: None.
        # track() comes BEFORE the active() check, with no await between: a
        # turn is either refused here or already tracked when
        # maintenance.begin() runs (and then cancelled) - never in between.
        _me = asyncio.current_task()
        _maint.track(_me)
        try:
            if _maint.active():
                _inb = (message_metadata or {}).get("inbound")
                if _inb is not None and getattr(_inb, "is_group", False):
                    return None
                return _maint.NOTICE
            return await self._handle_message_inner(
                platform, chat_id, user, message, message_metadata
            )
        finally:
            _maint.untrack(_me)

    async def _handle_message_inner(
        self,
        platform: str,
        chat_id: str,
        user: dict,
        message: str,
        message_metadata: Optional[dict] = None,
    ) -> str:
        """Body of handle_message; the whole turn is tracked by the
        maintenance gate."""

        # Extract extra context from metadata (e.g., CLI working directory)
        extra_context = None
        if message_metadata and message_metadata.get("cwd"):
            cwd = message_metadata["cwd"]
            extra_context = (
                f"\n## Working Directory\n"
                f"You are running in CLI mode. The user's current working directory is: {cwd}\n"
                f"When using exec tool, commands run in this directory by default.\n"
                f"Focus on the project/files in this directory unless asked otherwise."
            )

        # Extract InboundContext from metadata (set by channel)
        inbound = message_metadata.get("inbound") if message_metadata else None

        conv = await self.get_or_create_session(
            platform, chat_id, user,
            extra_context=extra_context,
            inbound=inbound,
        )

        # Per-message model override from a channel that keeps per-entry
        # models: WhatsApp (wa_model_override) and Discord
        # (model_override). Applies even on cached sessions.
        wa_override = ((message_metadata or {}).get("wa_model_override")
                       or (message_metadata or {}).get("model_override"))
        if wa_override and hasattr(self, '_agent') and self._agent:
            override_provider = await self._agent.create_provider_for_model(wa_override)
            if override_provider:
                conv.provider = override_provider
                conv._model_key = wa_override
                # Load matching model_params + reasoning_visible
                from .db.models import get_config as _gc_wa
                _wa_models = await _gc_wa("provider.models", [])
                _wa_entry = next((m for m in _wa_models if m.get("key") == wa_override), {})
                conv.model_params = _wa_entry.get("params") or conv.model_params
                conv.reasoning_visible = bool(_wa_entry.get("reasoning_visible", False))
                # Update context_mgr to match override model's context_window
                _ctx = int(_wa_entry.get("context_window", 0)) or override_provider.context_window
                _reserved = override_provider.reserved_output_tokens
                _cpt_wa = float(conv.model_params.get("chars_per_token", 0)) or DEFAULT_CHARS_PER_TOKEN
                conv.context_mgr = ContextManager(max_context_tokens=_ctx, reserved_output_tokens=_reserved, chars_per_token=_cpt_wa)
                logger.info(f"Per-entry model override for {chat_id}: {wa_override} (ctx={_ctx}, cpt={_cpt_wa})")

        # Per-node model override (remote node with custom model)
        node_override = (message_metadata or {}).get("node_model_override")
        if node_override and hasattr(self, '_agent') and self._agent:
            override_provider = await self._agent.create_provider_for_model(node_override)
            if override_provider:
                conv.provider = override_provider
                conv._model_key = node_override
                from .db.models import get_config as _gc_node
                _node_models = await _gc_node("provider.models", [])
                _node_entry = next((m for m in _node_models if m.get("key") == node_override), {})
                conv.model_params = _node_entry.get("params") or conv.model_params
                conv.reasoning_visible = bool(_node_entry.get("reasoning_visible", False))
                # Update context_mgr to match override model's context_window
                _ctx = int(_node_entry.get("context_window", 0)) or override_provider.context_window
                _reserved = override_provider.reserved_output_tokens
                _cpt_node = float(conv.model_params.get("chars_per_token", 0)) or DEFAULT_CHARS_PER_TOKEN
                conv.context_mgr = ContextManager(max_context_tokens=_ctx, reserved_output_tokens=_reserved, chars_per_token=_cpt_node)
                logger.info(f"Node model override for {chat_id}: {node_override} (ctx={_ctx}, cpt={_cpt_node})")

        # Apply streaming callbacks (CLI only — None for Telegram/WA)
        (conv.stream_callbacks, conv.tool_callback,
         conv.tool_detail_callback) = self._callbacks_for(platform, chat_id)

        # Embedding gate (syne.embed_health): while the embedding service is
        # down no turn is processed, for every sender on every channel. DMs
        # get a short notice; a group gets it once per incident, then None
        # (= silent drop in every channel).
        from . import embed_health as _eh
        try:
            await _eh.gate(getattr(conv.memory, "provider", None) or conv.provider)
            conv._wake_chain = 0   # a message of the user (v1.25.76)
            response = await conv.chat(message, message_metadata=message_metadata)
        except EmbeddingUnavailableError:
            # Owner DM only (Riyo, 22 Dec 2026); elsewhere a silent drop.
            from .communication.errors import shows_errors as _se
            _is_group = bool(inbound and getattr(inbound, "is_group", False))
            _lvl = (getattr(inbound, "sender_access", None)
                    or (getattr(conv, "user", None) or {}).get("access_level", "public"))
            if _se(_lvl, not _is_group):
                return _eh.user_notice()
            return None

        if response is None:
            return None  # Silent drop (lock timeout)

        return response
