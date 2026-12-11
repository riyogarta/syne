"""Consent store — sliding-TTL approval cache for high-risk (op=x) tool calls.

Replaces the old session-taint exec gate (removed in v1.17.4). Where taint was a
blunt binary lock keyed to "did any external content enter this session", consent
is granular: a single approval authorizes ONE specific action (op + target +
content), reusable within a sliding TTL window so identical repeats don't nag.

Design goals
------------
- Pure in-memory, zero DB writes on the hot path (grants are ephemeral by design;
  a restart clears all grants — fail-safe, never fail-open).
- Sliding TTL: each successful reuse refreshes the clock (active work keeps its
  grant alive; abandoned grants expire).
- Same-actor: a grant is bound to (user_id, session_id). Another user in another
  session can never inherit it — injection-proof, same principle as _is_owner_dm.
- Content-bound: the content_hash means "rm -rf /a" is NOT authorized by an
  approval for "rm -rf /b". Change the action → new consent required.

This module is intentionally self-contained and side-effect free so it can be
unit-tested in isolation and wired in behind a feature flag without touching any
running code path.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

DEFAULT_TTL_SECONDS = 600
DEFAULT_MODE = "sliding"  # "sliding" refreshes on reuse; "fixed" expires from grant time
DEFAULT_CONSENT_ENABLED = True  # fresh installs get consent live; override per-instance via config

# Aliases -- keep both naming styles importable so wiring code can't miss.
DEFAULT_CONSENT_TTL = DEFAULT_TTL_SECONDS
DEFAULT_CONSENT_MODE = DEFAULT_MODE

# key = (user_id, session_id, op, target, content_hash)
ConsentKey = Tuple[str, str, str, str, str]


def content_hash(payload: str) -> str:
    """Short stable digest binding a grant to a specific action payload.

    Reused shape from the old _tainted_exec_hash so operators reading logs see a
    familiar 12-char sha256 prefix.
    """
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()[:12]


def last_reply_token(content: str) -> str:
    """Extract the user's actual reply token from a raw message body.

    Channels prepend an "untrusted metadata" block (conversation_label, sender
    info, group name, etc.) to every user message. A naive ``.strip().lower()``
    therefore never equals "ya"/"yes" because the content starts with that
    block. We take the LAST non-empty line — the human's actual typed text —
    and lowercase it.

    This lives in consent.py (not agent.py) because both the LLM-mediated
    confirmation path and the deterministic bypass in conversation.chat()
    need identical parsing. Duplicating it in two places invites drift.
    """
    if not content:
        return ""
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    return (lines[-1].lower() if lines else "")


def make_key(
    user_id: str,
    session_id: str,
    op: str,
    target: str,
    payload: str,
) -> ConsentKey:
    """Build a consent key. `payload` is hashed; op/target stored verbatim."""
    return (str(user_id), str(session_id), str(op), str(target), content_hash(payload))


@dataclass
class _Grant:
    granted_at: float
    last_used_at: float
    reuse_count: int = 0


@dataclass
class ConsentStore:
    """In-memory grant cache with sliding/fixed TTL expiry.

    Not thread-safe by design: Syne's conversation loop is single-threaded async;
    all access happens from the event loop. If that ever changes, wrap mutations
    in a lock.
    """

    ttl_seconds: int = DEFAULT_TTL_SECONDS
    mode: str = DEFAULT_MODE
    _grants: Dict[ConsentKey, _Grant] = field(default_factory=dict)

    # ----- internal ---------------------------------------------------------
    def _now(self) -> float:
        return time.time()

    def _deadline(self, g: _Grant) -> float:
        """Absolute expiry timestamp for a grant under the current mode."""
        base = g.last_used_at if self.mode == "sliding" else g.granted_at
        return base + self.ttl_seconds

    def _expired(self, g: _Grant, now: Optional[float] = None) -> bool:
        now = self._now() if now is None else now
        return now >= self._deadline(g)

    # ----- public API -------------------------------------------------------
    def grant(self, key: ConsentKey) -> None:
        """Record (or refresh) an approval for `key`."""
        now = self._now()
        existing = self._grants.get(key)
        if existing and not self._expired(existing, now):
            # Re-approving an active grant just refreshes it.
            existing.last_used_at = now
            return
        self._grants[key] = _Grant(granted_at=now, last_used_at=now)

    def is_granted(self, key: ConsentKey) -> bool:
        """True if an unexpired grant exists. On hit (sliding), refresh the clock.

        Expired grants are evicted lazily here so the store self-heals without a
        background sweeper.
        """
        g = self._grants.get(key)
        if g is None:
            return False
        now = self._now()
        if self._expired(g, now):
            del self._grants[key]
            return False
        if self.mode == "sliding":
            g.last_used_at = now
            g.reuse_count += 1
        return True

    def revoke(self, key: ConsentKey) -> bool:
        """Drop a single grant. Returns True if one was removed."""
        return self._grants.pop(key, None) is not None

    def revoke_session(self, user_id: str, session_id: str) -> int:
        """Drop all grants for a (user, session) pair. Backs the /reset command.

        Returns the number of grants cleared.
        """
        uid, sid = str(user_id), str(session_id)
        doomed = [k for k in self._grants if k[0] == uid and k[1] == sid]
        for k in doomed:
            del self._grants[k]
        return len(doomed)

    def revoke_user(self, user_id: str) -> int:
        """Drop ALL grants for a user across every session. Backs /reset.

        Consent grants are remembered per-user; this clears the whole set so
        the next op=x action re-prompts. Returns the number of grants cleared.
        """
        uid = str(user_id)
        doomed = [k for k in self._grants if k[0] == uid]
        for k in doomed:
            del self._grants[k]
        return len(doomed)

    def sweep(self) -> int:
        """Evict all expired grants. Optional housekeeping; returns count removed."""
        now = self._now()
        doomed = [k for k, g in self._grants.items() if self._expired(g, now)]
        for k in doomed:
            del self._grants[k]
        return len(doomed)

    def __len__(self) -> int:
        return len(self._grants)


# ─────────────────────────────────────────────────────────────────────────
# High-level gate — single entry point used by both tool and ability
# dispatch layers. Keeps consent policy in one place; the two registries
# just call in and honor the returned action.
# ─────────────────────────────────────────────────────────────────────────

_SEND_FAMILY: frozenset = frozenset({
    "send_message", "send_file", "send_voice", "send_reaction",
})


def canonical_payload(tool_name: str, args: Optional[dict]) -> str:
    """Stable string for hashing/logging that binds the grant to (tool, args).

    Dict ordering is normalized so ``exec(command='ls', timeout=30)`` and
    ``exec(timeout=30, command='ls')`` produce the same payload hash.
    """
    import json
    try:
        args_str = json.dumps(args or {}, sort_keys=True, default=str, ensure_ascii=False)
    except Exception:
        args_str = str(args)
    return f"{tool_name}:{args_str}"


def _send_family_should_skip(
    tool_name: str, args: Optional[dict], conv, scheduled: bool,
) -> bool:
    """Hybrid rule for the send_* family only. Skip the gate when the send is
    either scheduled (no interactive user to confirm) or same-chat (target
    equals the session's own chat, so the send is just a routed reply).

    Cross-chat interactive sends still hit the gate — this is exactly where an
    injection could ask Syne to exfiltrate data to an attacker-controlled chat.
    """
    if tool_name not in _SEND_FAMILY:
        return False
    if scheduled:
        return True
    if conv is None:
        return False
    target = str((args or {}).get("chat_id", "") or "")
    current = str(getattr(conv, "chat_id", "") or "")
    if target and current and target == current:
        return True
    return False


# ── Tools that ALWAYS require an explicit Yes/No ─────────────────────────────
# Normally the gate fires only when the caller's octal has the x bit AND the
# turn is tainted (see the clean-turn skip inside check_and_hold). These tools
# are different: they overwrite or destroy existing state IN PLACE, so the
# button is not injection defense — it is irreversibility defense. The owner
# must see what is about to be lost even on a perfectly clean turn.
#
# memory_update: overwrites a memory row; the previous content is gone. Before
# this list existed it carried a PRIVATE confirmation path in agent.py that
# required the owner to TYPE "ya" — no buttons, and a payload edited between
# prompt and approval silently opened a SECOND prompt for the same intent,
# making the owner approve one logical change twice.
ALWAYS_GATE_TOOLS = {"memory_update", "memory_delete"}

# Same, for one action of a multi-action tool: deleting a user removes
# their DM history, schedules and group entries for good.
ALWAYS_GATE_ACTIONS = {("manage_user", "delete")}


def is_always_gate(tool_name: str, args: Optional[dict] = None) -> bool:
    """True when this call must ask Yes/No even on a clean owner turn."""
    if tool_name in ALWAYS_GATE_TOOLS:
        return True
    action = (args or {}).get("action") if isinstance(args, dict) else None
    return (tool_name, action) in ALWAYS_GATE_ACTIONS

# ── Tools that ask only on a TAINTED turn ───────────────────────────────────
# They have no x bit, so the octal never gates them. A direct owner/family
# command (clean turn) runs without a prompt; a turn that carried an image,
# file, URL or web result asks Yes/No, so text injected from that content
# cannot write files, message other chats or change config on its own.
# (Riyo, 11 Dec 2026)
TAINT_GATE_TOOLS = {
    "file_write", "send_message", "update_config", "update_soul", "manage_group",
}


def is_taint_gate(tool_name: str, args: Optional[dict] = None) -> bool:
    """True when this call asks Yes/No on a tainted turn despite no x bit."""
    return tool_name in TAINT_GATE_TOOLS


# How long a completed consent-bypass dispatch stays replayable, in seconds.
# Covers the LLM continuation that runs immediately after the user pressed
# Yes; deliberately short so a stale entry can never stand in for a fresh
# approval.
REPLAY_WINDOW_SECONDS = 180


# Short-lived side table of human-readable context for a pending prompt, keyed
# by payload hash. Populated by the async enricher in check_and_hold (which may
# hit the DB); read by the SYNC format_consent_prompt. Keying by hash means
# every re-render of the same pending — conversation.py's end-of-turn marker
# guarantee, telegram.py's button re-attach — reproduces identical text without
# threading extra state through those call sites.
_PROMPT_EXTRA: Dict[str, str] = {}
_PROMPT_EXTRA_MAX = 32


def set_prompt_extra(hash_hex: str, text: str) -> None:
    """Record prompt context for `hash_hex`, evicting oldest past the cap."""
    if not hash_hex or not text:
        return
    _PROMPT_EXTRA[hash_hex] = text
    while len(_PROMPT_EXTRA) > _PROMPT_EXTRA_MAX:
        _PROMPT_EXTRA.pop(next(iter(_PROMPT_EXTRA)))


def get_prompt_extra(hash_hex: str) -> str:
    return _PROMPT_EXTRA.get(hash_hex or "", "")


async def _build_prompt_extra(tool_name: str, args: Optional[dict]) -> str:
    """Fetch the 'before' state so the owner approves with full information.

    Returns a JSON string, or "" when there is nothing to add. Best-effort:
    the caller wraps this in try/except, so a DB hiccup costs the OLD preview
    but never the prompt itself.
    """
    if tool_name == "manage_user" and (args or {}).get("action") == "delete":
        import json as _json
        from .db.models import delete_user_preview
        p = await delete_user_preview((args or {}).get("platform") or "telegram",
                                      str((args or {}).get("user_id") or ""))
        if not p:
            return ""
        return _json.dumps({
            "name": p["name"], "access_level": p["access_level"],
            "dm_sessions": len(p["dm_session_ids"]), "dm_messages": p["dm_messages"],
            "shared_sessions": p["shared_sessions"],
            "group_messages": len(p["group_message_ids"]),
            "memories": p["memories"], "schedules": p["schedules"], "groups": p["groups"],
        })
    if tool_name != "memory_update":
        return ""
    import json as _json
    a = args or {}
    try:
        mid = int(a.get("memory_id"))
    except (TypeError, ValueError):
        return ""
    from .db.connection import get_connection
    async with get_connection() as conn:
        row = await conn.fetchrow(
            "SELECT content, category FROM memory WHERE id = $1", mid,
        )
    if not row:
        return ""
    old = (row["content"] or "").replace("\n", " ")
    if len(old) > 400:
        old = old[:400] + " …"
    return _json.dumps({"old": old, "old_category": row["category"] or ""})


async def check_and_hold(
    conv,
    agent,
    tool_name: str,
    args: Optional[dict],
    access_level: str,
    permission: int,
    scheduled: bool = False,
    kind: str = "tool",
    pre_decided: bool = False,
):
    """Consent gate. Single entry used by tools/registry and abilities/registry.

    Returns a 2-tuple:
        ("allow", None)      — no gate applies OR already granted → dispatch
        ("held",  prompt)    — caller must return `prompt` to the LLM/user

    The gate policy:
      1. `needs_consent(access_level, permission)` False → allow.
         (Rule: caller's own class digit has the x bit set. Octal is the
         single source of truth — no auxiliary op mapping. See security.py.)
      2. Hybrid skip for send_* family (scheduled or same-chat) → allow.
      3. Feature flag `security.consent_enabled` False → allow (kill switch).
      4. No active conv (e.g. subagent path with no DM channel) → held with
         explicit deny message so caller can turn it into a refusal.
      5. Grant already exists in ConsentStore for the exact payload → allow
         (sliding TTL refreshes on read).
      6. Recent user reply is a strict "ya"/"yes" matching the pending hash
         → grant + allow (LLM-mediated path, kept as belt to the deterministic
         bypass in conversation.chat()).
      7. Otherwise → set pending state on conv, return "balas ya" prompt.

    IMPORTANT: this runs in the dispatch hot path. It must never raise; any
    unexpected error is logged and turned into ("allow", None) so a broken
    consent module doesn't accidentally block ALL tool traffic. Fail-open on
    the gate is acceptable here because permission gating (check_tool_access)
    still ran BEFORE this and rejected class-level violations.
    """
    import logging
    _log = logging.getLogger("syne.consent.gate")
    try:
        from .security import needs_consent  # local import to avoid cycles
        # Irreversible in-place writes always ask, even on a clean owner
        # turn: pre_decided both skips the needs_consent octal check and
        # disables the clean-turn provenance skip below.
        if is_always_gate(tool_name, args):
            pre_decided = True
        # Taint-gated tools have no x bit but still reach the clean-turn
        # skip below: a clean owner/family turn runs, a tainted one asks.
        if not pre_decided and not is_taint_gate(tool_name, args) \
                and not needs_consent(access_level, permission, tool_name, args):
            return ("allow", None)

        # ── Provenance skip (owner/family, clean turn) ───────────────────────
        # needs_consent() said the caller's own class digit has the x bit
        # (any of 7/5/3/1) — normally the gate fires. But a CLEAN turn from a
        # trusted caller (owner OR family) is a conscious, direct command and
        # should run without friction. "Clean" = conv._turn_untrusted is False:
        # the turn's input carried no image/file/URL AND no untrusted tool
        # (web_search/fetch_url/file_read/pdf/office/image_analysis/
        # website_screenshot) ran mid-turn.
        #
        # A TAINTED turn keeps the gate: the Yes button becomes proof of
        # conscious approval that content injected from a web page, an uploaded
        # file, or an image cannot forge (it cannot press a Telegram button).
        # This is enforced by code + platform, not by the model's discipline.
        if access_level in ("owner", "family") and conv is not None \
                and not getattr(conv, "_turn_untrusted", False) \
                and not pre_decided:
            _log.debug(
                f"consent skip (clean turn): tool={tool_name}, level={access_level}"
            )
            return ("allow", None)

        if _send_family_should_skip(tool_name, args, conv, scheduled):
            _log.debug(
                f"consent skip (send_* hybrid): tool={tool_name}, "
                f"scheduled={scheduled}, target={((args or {}).get('chat_id') or '')}"
            )
            return ("allow", None)

        # Feature flag (master kill switch) — with ONE carve-out.
        # ALWAYS_GATE_TOOLS defend against IRREVERSIBILITY, not injection, so
        # the switch does not disarm them. Turning consent off is a statement
        # about friction on routine, repeatable actions; it is not consent to
        # destroy a row that cannot be recovered afterwards. Every other tool
        # still honours the switch exactly as before.
        try:
            from .db.models import get_config as _get_config
            enabled = await _get_config("security.consent_enabled", DEFAULT_CONSENT_ENABLED)
        except Exception:
            enabled = DEFAULT_CONSENT_ENABLED
        if not enabled:
            if not is_always_gate(tool_name, args):
                return ("allow", None)
            _log.info(
                f"consent: kill switch is OFF but {tool_name} is in "
                "ALWAYS_GATE_TOOLS (irreversible) — gating anyway"
            )

        # No conv or no agent: non-interactive path (sub-agent, scheduled cron,
        # test harness). The consent gate is a defense for INTERACTIVE LLM-
        # driven sessions where a human is present to approve. Programmatic
        # callers have their own safety mechanisms:
        #   - Sub-agent exec runs shell_guard in _execute_tool (source=
        #     "subagent"): HARD_DENY and CONSENT both stop the command, since
        #     a headless sub-agent has no human to approve. (Replaces an earlier
        #     FALSE claim that sub-agents ran check_command_safety — historically
        #     they ran exec with NO check at all. Fixed in the shell_guard work.)
        #   - Scheduled tasks were pre-authorized at setup time.
        #   - Tests are explicitly aware.
        # Allowing here preserves those workflows; blocking would break them
        # (a nightly cron cannot type "ya").
        if conv is None or agent is None:
            _log.debug(
                f"consent skip (non-interactive): tool={tool_name}, "
                f"conv={conv is not None}, agent={agent is not None}"
            )
            return ("allow", None)

        # Build grant key + configure store TTL/mode from config. The `op`
        # dimension of the key is fixed to "x" here — the very fact we
        # reached this point means needs_consent said yes, i.e. the caller's
        # digit has the x bit set. Baking "x" into the key means a later
        # rule change that hides the x bit for a class won't collide with
        # earlier grants.
        uid = str((getattr(conv, "user", {}) or {}).get("id", ""))
        sid = str(getattr(conv, "session_id", "") or "")
        payload = canonical_payload(tool_name, args)
        ckey = make_key(uid, sid, op="x", target=tool_name, payload=payload)

        store = getattr(agent, "_consent", None)
        if store is None:
            # Consent module wired but store not initialized — fail-safe closed.
            _log.error(f"consent: agent has no _consent store; refusing {tool_name}")
            return ("held", f"Error: consent store unavailable for {tool_name}")

        try:
            store.ttl_seconds = int(await _get_config(
                "security.consent_ttl_seconds", DEFAULT_TTL_SECONDS
            ))
            _mode_raw = await _get_config("security.consent_mode", DEFAULT_MODE)
            store.mode = _mode_raw if _mode_raw in ("sliding", "fixed") else DEFAULT_MODE
        except Exception:
            pass  # keep existing store settings

        # Fast path: existing grant.
        if store.is_granted(ckey):
            return ("allow", None)

        # LLM-mediated fallback: if the deterministic bypass in
        # conversation.chat() didn't fire (e.g., a chained tool call happens
        # BEFORE the next user turn), still honor a prior "ya" that matches
        # THIS exact payload.
        confirm_fn = getattr(agent, "_consent_confirmed", None)
        if callable(confirm_fn):
            try:
                if confirm_fn(conv, payload):
                    store.grant(ckey)
                    return ("allow", None)
            except Exception as e:
                _log.warning(f"consent: _consent_confirmed raised: {e}")

        # ── Re-emit block ──────────────────────────────────────────────────
        # A single pending slot on the conversation used to be silently
        # overwritten by any new held call. The failure mode: model
        # re-emits a gate-triggering call with a small edit → new payload
        # hash → new pending → old prompt orphaned in the transcript, user
        # sees the new one and clicks Yes → BOTH actions may run when the
        # user answers the earlier prompt too. For non-idempotent commands
        # (sed -i, git push --force) this compounds real state.
        #
        # Deterministic guard: if a DIFFERENT pending is already in
        # flight, block the new call with a machine-readable message
        # instead of overwriting the slot. Same-payload re-emits just get
        # the existing prompt back (idempotent — no harm).
        incoming_hash = content_hash(payload)

        # -- Replay guard ---------------------------------------------
        # The bypass path (conversation._maybe_execute_pending_consent)
        # runs the approved tool, revokes the single-use grant, then calls
        # the LLM to summarize what happened. If that continuation re-emits
        # the SAME payload, the revoked grant sends it right back here and
        # the gate raises a fresh prompt for an action the user approved
        # seconds ago. Pressing Yes runs it again, which summarizes again,
        # which re-emits again: a consent loop the user cannot exit except
        # by answering No.
        #
        # Observed 1 Sep 2026 (session 51): one memory_update executed three
        # times across four prompts. Harmless only because memory_update is
        # idempotent; the same loop on git push or sed -i compounds state.
        #
        # Deterministic fix: if THIS exact payload was dispatched via the
        # bypass moments ago, return the stored result instead of gating.
        # Bound to the exact payload hash AND a short window, so it can
        # never authorize anything the user did not just approve.
        _recent = getattr(conv, "_consent_recent_runs", None) or {}
        _hit = _recent.get(incoming_hash) if isinstance(_recent, dict) else None
        if _hit:
            _age = time.time() - float(_hit.get("at", 0) or 0)
            if 0 <= _age <= REPLAY_WINDOW_SECONDS:
                _log.info(
                    f"consent: replay hit for {tool_name} "
                    f"hash={incoming_hash} age={_age:.1f}s - returning "
                    "stored result instead of re-gating"
                )
                return ("held", (
                    "ALREADY EXECUTED - the user approved this exact call "
                    "moments ago and it has already run. Below is its real "
                    "result. Do NOT re-issue this call; report this outcome "
                    "to the user.\n\n"
                ) + str(_hit.get("result", "")))
        existing_hash = getattr(conv, "_pending_consent_hash", "") or ""
        existing_tool = getattr(conv, "_pending_consent_tool", "") or ""
        if existing_hash:
            if existing_hash == incoming_hash:
                # Same call re-issued — return the existing canonical
                # prompt so the human still sees the button and the model
                # sees the same PENDING status. No pending mutation.
                _log.info(
                    f"consent: same-hash re-emit for {tool_name} "
                    f"hash={existing_hash} — returning existing prompt"
                )
                return ("held", format_consent_prompt(
                    existing_tool or tool_name,
                    getattr(conv, "_pending_consent_args", None) or args,
                    existing_hash,
                ))
            _log.warning(
                f"consent: BLOCKED new gate call while pending exists — "
                f"existing tool={existing_tool} hash={existing_hash}, "
                f"attempted tool={tool_name} hash={incoming_hash}"
            )
            _blocked = (
                f"⛔ BLOCKED: a prior action is still pending user approval.\n"
                f"Existing pending: tool=`{existing_tool}` "
                f"hash=`{existing_hash}`.\n"
                f"Wait for the user's Yes/No on that first (or let the "
                f"TTL expire) before issuing this or any other "
                f"gate-triggering call. This block is deterministic — "
                f"re-emitting will not queue a second action."
            )
            return ("held", _blocked)

        # Set pending state on the CONVERSATION (per-conv, not agent-global —
        # avoids the same latent race the sudo-guard has on concurrent sessions).
        import time as _time
        conv._pending_consent_kind = kind
        conv._pending_consent_op = "x"
        conv._pending_consent_tool = tool_name
        conv._pending_consent_args = dict(args or {})
        conv._pending_consent_hash = incoming_hash
        conv._pending_consent_at = _time.time()

        # Best-effort: pull the 'before' state (async, may hit the DB) so
        # the rendered prompt can show what the Yes button destroys.
        try:
            _extra = await _build_prompt_extra(tool_name, args)
            if _extra:
                set_prompt_extra(incoming_hash, _extra)
        except Exception as _e:
            _log.debug(
                f"consent: prompt enrichment skipped for {tool_name}: {_e}"
            )
        prompt = format_consent_prompt(tool_name, args, conv._pending_consent_hash)
        _log.warning(
            f"consent held: tool={tool_name}, "
            f"hash={conv._pending_consent_hash}, session={sid}, "
            f"perm={oct(permission)}, access={access_level}"
        )
        return ("held", prompt)

    except Exception as e:
        # Fail-open on unexpected gate error — see docstring rationale.
        _log.exception(f"consent gate crashed on {tool_name}: {e}")
        return ("allow", None)


# Dual-audience prefix prepended to every consent prompt.
#
# Purpose: give the LLM an EXPLICIT, machine-readable "this is pending"
# signal — not something it has to infer from a warning emoji. Prior
# behavior handed the model the same human-facing prompt as the user, so
# an ambiguous-looking tool_result could be misread as failure and trigger
# a re-emit — sometimes with a small edit that produced a NEW payload
# hash, a NEW consent prompt, and (once each was approved by a trusting
# user) MULTIPLE executions of the same non-idempotent action. Real
# incident: sed -i '…a\ hidden=True' re-emitted three times → three
# stacked hidden=True lines in the wrong positions → git checkout revert.
#
# The prefix is user-visible too (Telegram / CLI both render it) — that is
# a feature, not a leak. It tells the human "no need to retype, just click
# Yes or No"; it tells the model "this call is queued, don't touch it".
_PENDING_STATUS_PREFIX = (
    "⏳ STATUS: PENDING_USER_CONSENT — awaiting the user's Yes/No. Do NOT "
    "re-send this command or an edited variant. A re-emit only creates a "
    "new pending that must be approved again; if the user approves them "
    "all, the action executes multiple times.\n\n"
)


def format_consent_prompt(
    tool_name: str, args: Optional[dict], hash_hex: str,
) -> str:
    """User-facing prompt shown when a call is held pending consent.

    Prepended with an explicit PENDING_USER_CONSENT status line so the LLM
    sees observable state, not inferred state, in its tool_result.

    Ends with a machine-readable marker `[[CONSENT_BUTTONS:hash=…]]` that
    channel adapters (Telegram, etc.) can detect and replace with inline
    Yes/No buttons. Channels that don't recognize the marker (CLI, plain
    stdout) leave it as visible text — harmless.
    """
    a = args or {}

    # memory_update: destructive in-place overwrite. Lead with WHAT IS LOST —
    # the old row is unrecoverable once this runs, so OLD vs NEW is the point
    # of the prompt, not decoration.
    if tool_name == "memory_update":
        import json as _json
        _mid = a.get("memory_id")
        _new = str(a.get("content") or "").replace("\n", " ")
        if len(_new) > 400:
            _new = _new[:400] + " …"
        _new_cat = str(a.get("category") or "").strip()
        _old, _old_cat = "", ""
        try:
            _x = _json.loads(get_prompt_extra(hash_hex) or "{}")
            _old = _x.get("old", "")
            _old_cat = _x.get("old_category", "")
        except Exception:
            pass
        _lines = [
            f"⚠️ Timpa memori #{_mid}?",
            "Isi lama akan HILANG dan tidak bisa dikembalikan.",
            "",
        ]
        if _old:
            _lines.append(f"LAMA: {_old}")
            _lines.append("")
        _lines.append(f"BARU: {_new}")
        if _new_cat and _old_cat and _new_cat != _old_cat:
            _lines.append(f"Kategori: {_old_cat} → {_new_cat}")
        elif _old_cat:
            _lines.append(f"Kategori: {_old_cat}")
        _lines.append(f"[[CONSENT_BUTTONS:hash={hash_hex}]]")
        return _PENDING_STATUS_PREFIX + "\n".join(_lines)

    if tool_name == "manage_user" and a.get("action") == "delete":
        import json as _json
        try:
            _x = _json.loads(get_prompt_extra(hash_hex) or "{}")
        except Exception:
            _x = {}
        _who = f"{_x.get('name') or '?'} ({a.get('platform') or 'telegram'} {a.get('user_id')})"
        _lines = [f"⚠️ Hapus user {_who}?", "Tidak bisa dikembalikan.", ""]
        if _x:
            _lines += [
                f"- DM dihapus: {_x['dm_sessions']} sesi, {_x['dm_messages']} pesan",
                f"- Pesan di grup dianonimkan: {_x['group_messages']}",
                f"- Sesi bersama dilepas (riwayat tetap): {_x['shared_sessions']}",
                f"- Jadwal dihapus: {_x['schedules']}; keluar dari {_x['groups']} grup",
                f"- Memori tetap ada, pemiliknya dikosongkan: {_x['memories']}",
            ]
        _lines.append(f"[[CONSENT_BUTTONS:hash={hash_hex}]]")
        return _PENDING_STATUS_PREFIX + "\n".join(_lines)

    # Shell-style tools: show the command the way it would be typed at a
    # prompt, not as a raw JSON blob. Far easier to read at a glance.
    cmd = None
    if isinstance(a, dict):
        cmd = a.get("command") or a.get("cmd") or a.get("script")
    if cmd is not None and str(cmd).strip():
        body = str(cmd).strip()
        if len(body) > 500:
            body = body[:500] + " …"
        return (
            f"{_PENDING_STATUS_PREFIX}"
            f"⚠️ Run this command?\n"
            f"```\n$ {body}\n```\n"
            f"[[CONSENT_BUTTONS:hash={hash_hex}]]"
        )

    # File tools: lead with the path so the owner sees exactly which file
    # is being read/written before approving.
    if isinstance(a, dict) and a.get('path'):
        path = str(a.get('path'))
        verb = {
            'file_read': 'Read this file?',
            'file_write': 'Write to this file?',
        }.get(tool_name, 'Confirm ' + chr(96) + tool_name + chr(96) + ' on this file?')
        extra = []
        for _k, _v in a.items():
            if _k == 'path':
                continue
            _val = str(_v)
            if len(_val) > 200:
                _val = _val[:200] + ' …'
            extra.append('• ' + str(_k) + ': ' + _val)
        extra_block = ('\n' + '\n'.join(extra)) if extra else ''
        return (
            _PENDING_STATUS_PREFIX +
            '⚠️ ' + verb + '\n'
            '📄 ' + path + extra_block + '\n'
            '[[CONSENT_BUTTONS:hash=' + hash_hex + ']]'
        )

    # Non-shell tools: render args as tidy key: value lines instead of JSON.
    if isinstance(a, dict) and a:
        lines = []
        for k, v in a.items():
            val = str(v)
            if len(val) > 200:
                val = val[:200] + " …"
            lines.append(f"• {k}: {val}")
        preview = "\n".join(lines)
    else:
        preview = str(a)[:300]
    return (
        f"{_PENDING_STATUS_PREFIX}"
        f"⚠️ Confirm `{tool_name}`?\n"
        f"{preview}\n"
        f"[[CONSENT_BUTTONS:hash={hash_hex}]]"
    )


CONSENT_BUTTON_MARKER = "[[CONSENT_BUTTONS:hash="


def extract_consent_hash(text: str) -> Optional[str]:
    """If `text` carries a CONSENT_BUTTONS marker, return the hash. Else None.

    Channels use this to decide whether to attach Yes/No buttons before
    sending — see the Telegram adapter's _send_response.
    """
    if not text or CONSENT_BUTTON_MARKER not in text:
        return None
    start = text.rfind(CONSENT_BUTTON_MARKER) + len(CONSENT_BUTTON_MARKER)
    end = text.find("]]", start)
    if end == -1:
        return None
    return text[start:end].strip() or None


def strip_consent_marker(text: str) -> str:
    """Remove the CONSENT_BUTTONS marker line from a message body."""
    if not text or CONSENT_BUTTON_MARKER not in text:
        return text
    lines = text.splitlines()
    kept = [ln for ln in lines if CONSENT_BUTTON_MARKER not in ln]
    return "\n".join(kept).rstrip()
