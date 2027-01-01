"""Anthropic Claude provider — OAuth via claude.ai subscription or API key."""

import asyncio
import json
import logging
import os
import re
import time
from typing import Optional

import httpx

from .provider import (LLMProvider, ChatMessage, ChatResponse, EmbeddingResponse, StreamCallbacks,
                       EFFORT_LEVELS)

logger = logging.getLogger("syne.llm.anthropic")

# Anthropic Messages API
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_API_VERSION = "2023-06-01"

# Default Claude Code CLI version sent as user-agent for OAuth requests.
# Anthropic fingerprints stale user-agents — bump this when the official
# Claude Code release advances. Override at runtime via config key
# `anthropic.user_agent` so deployments can patch without a Syne release.
DEFAULT_ANTHROPIC_USER_AGENT = "claude-cli/2.1.150"

# Beta headers — matched to Pi exactly
# interleaved-thinking is DEPRECATED for adaptive models (Opus 4.6+, Sonnet 4.6+)
_BETA_TOOL_STREAMING = "fine-grained-tool-streaming-2025-05-14"
_BETA_INTERLEAVED = "interleaved-thinking-2025-05-14"
_BETA_PROMPT_CACHING = "prompt-caching-2024-07-31"
_BETA_OAUTH_PREFIX = "claude-code-20250219,oauth-2025-04-20"

# Adaptive-thinking model tags. Anthropic switched from budget_tokens to
# `thinking: adaptive` starting with the 4.6 family, and also DEPRECATED
# the `temperature` parameter on the same lineage. Every new model since
# has kept both changes. Assume forward-compat for anything at or beyond
# 4.6, or any 5.x / 6.x / …, or any Claude 5 family (opus/sonnet/haiku/fable-5).
_ADAPTIVE_MODEL_TAGS = (
    # 4.6/4.7/4.8/4.9 family (both dashed and dotted forms Anthropic ships)
    "opus-4-6", "opus-4.6", "sonnet-4-6", "sonnet-4.6",
    "opus-4-7", "opus-4.7", "sonnet-4-7", "sonnet-4.7",
    "opus-4-8", "opus-4.8", "sonnet-4-8", "sonnet-4.8",
    "opus-4-9", "opus-4.9", "sonnet-4-9", "sonnet-4.9",
    # Claude 5 family (per current model registry: fable/opus/sonnet-5)
    "opus-5", "sonnet-5", "haiku-5", "fable-5",
)

# Fallback regex for future adaptive models Anthropic hasn't shipped yet —
# any -{family}-M[-N…] where M >= 5, or M == 4 and N >= 6. Matches
# claude-opus-4-9-20260401, claude-sonnet-5-20260701, etc. Keeps us from
# needing a release for every new snapshot Anthropic pushes.
_ADAPTIVE_VERSION_RE = re.compile(
    # Minor is 1-2 digits only: in claude-sonnet-4-20250514 the trailing
    # 8 digits are a snapshot date, not a minor version.
    r"-(opus|sonnet|haiku|fable)-(\d+)(?:[-\.](\d{1,2})(?!\d))?", re.IGNORECASE
)


def _is_adaptive_model(model_id: str) -> bool:
    if any(t in model_id for t in _ADAPTIVE_MODEL_TAGS):
        return True
    m = _ADAPTIVE_VERSION_RE.search(model_id or "")
    if not m:
        return False
    major = int(m.group(2))
    minor = int(m.group(3) or 0)
    # 5.x+ always adaptive; 4.x adaptive from 4.6 onwards.
    return major >= 5 or (major == 4 and minor >= 6)


def _build_beta_header(is_oauth: bool, model_id: str, adaptive: Optional[bool] = None) -> str:
    """Build beta header exactly like Pi — conditional on model.

    ``adaptive`` comes from the provider (capabilities override); None means
    detect from the model name.
    """
    if adaptive is None:
        adaptive = _is_adaptive_model(model_id)
    betas = [_BETA_TOOL_STREAMING]
    if not adaptive:
        betas.append(_BETA_INTERLEAVED)
    if is_oauth:
        return f"{_BETA_OAUTH_PREFIX},{','.join(betas)}"
    return ",".join(betas)

# Retry — import from global module
from .retry import (
    MAX_RETRIES as _MAX_RETRIES,
    TOTAL_ATTEMPTS as _TOTAL_ATTEMPTS,
    BASE_DELAY_MS as _BASE_DELAY_MS,
    STREAM_IDLE_TIMEOUT as _STREAM_IDLE_TIMEOUT,
    backoff_delay as _backoff_delay,
    parse_retry_delay_header as _parse_retry_delay,
)


class _AnthropicStreamRetry(Exception):
    """Sentinel raised from inside the stream loop to break out and trigger
    the outer retry. Caught and ignored — the actual sleep + reconnect has
    already happened at the raise site."""
    pass


class AnthropicProvider(LLMProvider):
    """Anthropic Claude provider using OAuth tokens from DB or API key.

    Token sources (priority order):
    1. Explicit api_key argument (model entry with auth="api_key")
    2. DB (Claude OAuth credentials from `syne init`)
    3. DB (credential.anthropic_api_key)
    4. Environment (ANTHROPIC_API_KEY)
    """

    def __init__(
        self,
        chat_model: str = "claude-opus-5-5",
        api_key: Optional[str] = None,
    ):
        self.chat_model = chat_model
        # Explicit API key from the model entry (auth="api_key"). When set,
        # it wins over any OAuth credentials sitting in the DB — otherwise a
        # leftover claude.ai login would silently bill the subscription
        # instead of the key the user configured.
        self._explicit_api_key: Optional[str] = api_key
        self._access_token: Optional[str] = None
        self._is_oauth: bool = False
        self._expires_at: float = 0
        self._last_load: float = 0
        self._claude_creds = None  # ClaudeCredentials instance
        # Persistent HTTP client — reuse connections like Anthropic SDK
        self._http_client: Optional[httpx.AsyncClient] = None
        # User-agent cache — refreshed from config on each token reload
        self._user_agent: str = DEFAULT_ANTHROPIC_USER_AGENT
        self._ua_last_load: float = 0

    @property
    def name(self) -> str:
        return "anthropic"

    @property
    def supports_vision(self) -> bool:
        return bool(self.cap("vision", True))

    def _adaptive_for(self, model_id: str) -> bool:
        """Adaptive thinking? capabilities.thinking_mode wins over the name:
        "adaptive" = yes, "budget"/"none" = no, else detect from model id."""
        mode = self.cap_for(model_id, "thinking_mode")
        if mode == "adaptive":
            return True
        if mode in ("budget", "none"):
            return False
        return _is_adaptive_model(model_id or "")

    @property
    def context_window(self) -> int:
        return 1_000_000 if self._adaptive_for(self.chat_model) else 200_000  # 4.6+ / 5.x: 1M

    def _get_client(self) -> httpx.AsyncClient:
        """Get or create persistent HTTP client for connection reuse."""
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(120.0, connect=10.0),
                http2=True,  # HTTP/2 for multiplexing like Anthropic SDK
            )
        return self._http_client

    @property
    def reserved_output_tokens(self) -> int:
        _override = self.cap("reserved_output_tokens")
        if _override:
            return int(_override)
        return self.DEFAULT_MAX_TOKENS + self.DEFAULT_THINKING_BUDGET  # 26624

    async def _load_token(self) -> str:
        """Load Anthropic token from DB or environment.

        Priority:
        1. DB — Claude OAuth credentials (from `syne init`)
        2. Environment — ANTHROPIC_API_KEY
        """
        now = time.time()

        # Explicit API key from the model entry — highest priority. Checked
        # before the cache so switching models takes effect immediately.
        if self._explicit_api_key:
            self._access_token = self._explicit_api_key
            self._is_oauth = False
            self._claude_creds = None
            self._last_load = now
            return self._explicit_api_key

        # Cache: re-check at most every 30 seconds
        if self._access_token and (now - self._last_load) < 30:
            # If OAuth, check expiry and auto-refresh
            if self._is_oauth and self._claude_creds:
                if self._claude_creds.is_expired:
                    token = await self._claude_creds.get_token()
                    self._access_token = token
                    return token
            return self._access_token

        # Try DB first — separate load from refresh so refresh failure
        # doesn't lose the credentials entirely
        try:
            from ..auth.claude_oauth import ClaudeCredentials
            creds = await ClaudeCredentials.load_from_db()
            if creds:
                self._claude_creds = creds
                self._is_oauth = True
                self._last_load = now
                if creds.is_expired:
                    try:
                        await creds.get_token()
                    except Exception as e:
                        # Refresh failed — use expired token anyway.
                        # The 401 handler in the API call will retry refresh.
                        logger.warning(f"Token refresh failed, using expired token (401 handler will retry): {e}")
                self._access_token = creds.access_token
                return creds.access_token
        except Exception as e:
            logger.warning(f"DB credential load failed: {e}")

        # Try DB API key
        try:
            from ..db.models import get_config
            db_api_key = await get_config("credential.anthropic_api_key", None)
            if db_api_key:
                self._access_token = db_api_key
                self._is_oauth = False
                self._last_load = now
                return db_api_key
        except Exception as e:
            logger.debug(f"DB API key load failed: {e}")

        # Try environment
        env_token = os.environ.get("ANTHROPIC_API_KEY")
        if env_token:
            self._access_token = env_token
            self._is_oauth = env_token.startswith("sk-ant-oat")
            self._last_load = now
            return env_token

        raise RuntimeError(
            "No Claude/Anthropic credentials found. Options:\n"
            "  1. Run 'syne init' and select Claude (OAuth)\n"
            "  2. Set ANTHROPIC_API_KEY environment variable"
        )

    async def _get_user_agent(self) -> str:
        now = time.time()
        if (now - self._ua_last_load) < 60:
            return self._user_agent
        try:
            from ..db.models import get_config
            ua = await get_config("anthropic.user_agent", None)
            self._user_agent = ua or DEFAULT_ANTHROPIC_USER_AGENT
        except Exception:
            self._user_agent = DEFAULT_ANTHROPIC_USER_AGENT
        self._ua_last_load = now
        return self._user_agent

    def _build_headers(self, token: str, model_id: str = "") -> dict:
        is_oauth = token.startswith("sk-ant-oat") or self._is_oauth
        headers = {
            "anthropic-version": ANTHROPIC_API_VERSION,
            "content-type": "application/json",
            "accept": "application/json",
            "anthropic-beta": _build_beta_header(is_oauth, model_id, self._adaptive_for(model_id)),
        }
        if is_oauth:
            headers["Authorization"] = f"Bearer {token}"
        else:
            # Plain API keys must be sent as x-api-key — Anthropic returns
            # 401 when they arrive as a Bearer token.
            headers["x-api-key"] = token
        if is_oauth:
            headers["anthropic-dangerous-direct-browser-access"] = "true"
            headers["user-agent"] = self._user_agent
            headers["x-app"] = "cli"
        return headers

    @staticmethod
    def _sanitize_conversation(conversation: list[dict]) -> list[dict]:
        """Sanitize conversation to ensure Anthropic tool_use/tool_result pairing.

        Anthropic requires:
        1. Every tool_result must reference a tool_use_id from the immediately preceding assistant message
        2. Every tool_use in an assistant message must have a matching tool_result in the next user message

        This removes orphaned tool_results and converts orphaned tool_use assistant
        messages to plain text to prevent 400 errors from context trimming.
        """
        if not conversation:
            return conversation

        sanitized = []
        i = 0
        while i < len(conversation):
            msg = conversation[i]

            # Check if this is an assistant message with tool_use blocks
            if msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
                tool_use_ids = {
                    block["id"]
                    for block in msg["content"]
                    if isinstance(block, dict) and block.get("type") == "tool_use"
                }

                if tool_use_ids:
                    # Look ahead: next message must be user with matching tool_results
                    next_msg = conversation[i + 1] if i + 1 < len(conversation) else None

                    if next_msg and next_msg.get("role") == "user" and isinstance(next_msg.get("content"), list):
                        result_ids = {
                            block.get("tool_use_id")
                            for block in next_msg["content"]
                            if isinstance(block, dict) and block.get("type") == "tool_result"
                        }

                        if tool_use_ids & result_ids:
                            matched_ids = tool_use_ids & result_ids

                            filtered_assistant = [
                                block for block in msg["content"]
                                if block.get("type") != "tool_use" or block.get("id") in matched_ids
                            ]
                            filtered_results = [
                                block for block in next_msg["content"]
                                if block.get("type") != "tool_result" or block.get("tool_use_id") in matched_ids
                            ]

                            sanitized.append({"role": "assistant", "content": filtered_assistant})
                            if filtered_results:
                                sanitized.append({"role": "user", "content": filtered_results})
                            i += 2
                            continue

                    # No matching tool_results — convert to plain text
                    text_parts = [
                        block.get("text", "")
                        for block in msg["content"]
                        if isinstance(block, dict) and block.get("type") == "text"
                    ]
                    text = " ".join(t for t in text_parts if t) or "[tool calls without results — trimmed]"
                    sanitized.append({"role": "assistant", "content": text})
                    i += 1
                    continue

            # Check if this is a user message with tool_results (orphaned)
            if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                has_tool_results = any(
                    isinstance(block, dict) and block.get("type") == "tool_result"
                    for block in msg["content"]
                )

                if has_tool_results:
                    prev = sanitized[-1] if sanitized else None
                    if prev and prev.get("role") == "assistant" and isinstance(prev.get("content"), list):
                        prev_tool_ids = {
                            block["id"]
                            for block in prev["content"]
                            if isinstance(block, dict) and block.get("type") == "tool_use"
                        }
                        filtered = [
                            block for block in msg["content"]
                            if block.get("type") != "tool_result" or block.get("tool_use_id") in prev_tool_ids
                        ]
                        if filtered:
                            sanitized.append({"role": "user", "content": filtered})
                    else:
                        logger.debug("Dropping orphaned tool_result message (no preceding tool_use)")
                    i += 1
                    continue

            sanitized.append(msg)
            i += 1

        # Final pass: merge consecutive same-role messages
        merged = []
        for msg in sanitized:
            if merged and merged[-1].get("role") == msg.get("role"):
                prev_content = merged[-1].get("content", "")
                new_content = msg.get("content", "")
                if isinstance(prev_content, str) and isinstance(new_content, str):
                    merged[-1]["content"] = prev_content + "\n" + new_content
                elif isinstance(prev_content, list) and isinstance(new_content, list):
                    merged[-1]["content"] = prev_content + new_content
                elif isinstance(prev_content, str) and isinstance(new_content, list):
                    merged[-1]["content"] = [{"type": "text", "text": prev_content}] + new_content
                elif isinstance(prev_content, list) and isinstance(new_content, str):
                    merged[-1]["content"] = prev_content + [{"type": "text", "text": new_content}]
            else:
                merged.append(msg)

        # Trailing-role guard — Anthropic reads a trailing assistant message as
        # an assistant PREFILL and rejects it on models that don't support it
        # ("The conversation must end with a user message"). This can happen
        # when a concurrent turn on the same session interleaves a late
        # assistant write after the current user message. conversation.py's
        # ordering guard fixes the common case; this is the last line of
        # defence so a malformed tail degrades instead of 400-ing the turn.
        while len(merged) > 1 and merged[-1].get("role") == "assistant":
            merged.pop()
            logger.warning(
                "Dropped trailing assistant message — would be read as prefill"
            )

        return merged

    # Claude-specific defaults — tuned for quality over creativity
    supports_effort = True

    DEFAULT_TEMPERATURE = 0.3
    DEFAULT_MAX_TOKENS = 32000  # fallback — actual default computed from context_window/3
    DEFAULT_THINKING_BUDGET = 32000  # generous default; None=use this, 0=off, >0=use that

    async def chat(
        self,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: Optional[int] = None,
        tools: Optional[list[dict]] = None,
        thinking_budget: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        stream_callbacks: Optional[StreamCallbacks] = None,
        effort: Optional[str] = None,
    ) -> ChatResponse:
        model = model or self.chat_model

        # Separate system messages from conversation messages.
        # Volatile system blocks (wall-clock time, memory recall, knowledge
        # graph) change every turn. They must NOT land inside the cached
        # prefix - see the cache_control section below.
        system_parts = []
        volatile_parts = []
        conversation = []
        pending_tool_results = []

        for m in messages:
            if m.role == "system":
                if m.content:
                    if (m.metadata or {}).get("volatile"):
                        volatile_parts.append(m.content)
                    else:
                        system_parts.append(m.content)
            elif m.role == "tool":
                tool_call_id = (m.metadata or {}).get("tool_call_id", "unknown")
                pending_tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_call_id,
                    "content": m.content or "",
                })
            elif m.role == "assistant":
                if pending_tool_results:
                    conversation.append({"role": "user", "content": pending_tool_results})
                    pending_tool_results = []

                tool_calls_meta = (m.metadata or {}).get("tool_calls", [])
                if tool_calls_meta:
                    content_blocks = []
                    if m.content:
                        content_blocks.append({"type": "text", "text": m.content})
                    for tc in tool_calls_meta:
                        if "function" in tc:
                            func = tc["function"]
                            input_data = func.get("arguments", "{}")
                            if isinstance(input_data, str):
                                input_data = json.loads(input_data)
                            content_blocks.append({
                                "type": "tool_use",
                                "id": tc.get("id", "unknown"),
                                "name": func.get("name", ""),
                                "input": input_data,
                            })
                        else:
                            # Normalized format: {"name", "args"(dict), "id"}
                            input_data = tc.get("args", {})
                            if isinstance(input_data, str):
                                input_data = json.loads(input_data)
                            content_blocks.append({
                                "type": "tool_use",
                                "id": tc.get("id", "unknown"),
                                "name": tc.get("name", ""),
                                "input": input_data,
                            })
                    conversation.append({"role": "assistant", "content": content_blocks})
                else:
                    conversation.append({"role": "assistant", "content": m.content or ""})
            else:
                if pending_tool_results:
                    conversation.append({"role": "user", "content": pending_tool_results})
                    pending_tool_results = []

                # Image attachments — support both single {"image": {...}} (legacy)
                # and {"images": [{...}, ...]} (Telegram album / multi-photo turn).
                imgs_meta: list = []
                _meta = m.metadata or {}
                if isinstance(_meta.get("images"), list):
                    imgs_meta.extend([x for x in _meta["images"] if isinstance(x, dict)])
                if _meta.get("image"):
                    imgs_meta.append(_meta["image"])
                if imgs_meta:
                    content_parts = []
                    for img_meta in imgs_meta:
                        media_type = img_meta.get("mime_type", "image/jpeg")
                        img_data = img_meta.get("base64", "")
                        if img_data:
                            content_parts.append({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": img_data,
                                }
                            })
                    if m.content:
                        content_parts.append({"type": "text", "text": m.content})
                    conversation.append({"role": m.role, "content": content_parts})
                else:
                    conversation.append({"role": m.role, "content": m.content})

        if pending_tool_results:
            conversation.append({"role": "user", "content": pending_tool_results})

        conversation = self._sanitize_conversation(conversation)

        # Conversation cache breakpoints. Anthropic allows 4 in total; the
        # system array uses 2, so 2 are available here and both are used:
        #
        #   1. The LAST message. It grows on every tool round and carries the
        #      volatile tail behind it (see below).
        #   2. The turn's REAL user message. Tool results are sent back as
        #      role="user" as well, so breakpoint 1 shifts position on every
        #      tool round and never matches the next request. A breakpoint
        #      anchored on the actual user text does NOT shift, so it stays a
        #      valid prefix across turns and lets prior history be READ
        #      instead of rewritten at cache-write rates.
        _cache = {"type": "ephemeral"}

        def _mark_cache(msg) -> bool:
            """Attach a cache breakpoint to the end of msg's content."""
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = [{"type": "text", "text": content,
                                   "cache_control": _cache}]
                return True
            if isinstance(content, list) and content and isinstance(content[-1], dict):
                content[-1]["cache_control"] = _cache
                return True
            return False

        def _is_tool_result(msg) -> bool:
            c = msg.get("content")
            return isinstance(c, list) and bool(c) and all(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in c
            )

        _last_user = None
        _last_user_idx = None
        for _i in range(len(conversation) - 1, -1, -1):
            if conversation[_i].get("role") == "user":
                _mark_cache(conversation[_i])
                _last_user = conversation[_i]
                _last_user_idx = _i
                break

        # Stable anchor: the newest user message that is real text, not a
        # batch of tool results. Skipped if it is already the last message.
        for _i in range(len(conversation) - 1, -1, -1):
            _msg = conversation[_i]
            if _msg.get("role") == "user" and not _is_tool_result(_msg):
                if _i != _last_user_idx:
                    _mark_cache(_msg)
                break

        # Volatile context (clock, memory recall, knowledge graph) rides on
        # the LAST user message as its own block, placed AFTER that message's
        # cache breakpoint. Anthropic builds the cache prefix in the order
        # tools -> system -> messages, so volatile text anywhere in the system
        # array is covered by every message breakpoint and kills the history
        # cache (1.20.70 did exactly that). After the final breakpoint it is
        # outside every cached prefix. It is rebuilt per request and never
        # persisted, so once this message becomes history its bytes match
        # what was cached and the breakpoint can be READ.
        _volatile_in_msgs = False
        if volatile_parts and _last_user is not None:
            _lc = _last_user.get("content")
            if (isinstance(_lc, list) and _lc and isinstance(_lc[-1], dict)
                    and _lc[-1].get("cache_control")):
                _lc.append({"type": "text", "text": "\n\n".join(volatile_parts)})
                _volatile_in_msgs = True

        body: dict = {
            "model": model,
            "messages": conversation,
            "max_tokens": max_tokens or min(self.context_window // 3, self.DEFAULT_MAX_TOKENS),
        }

        # Build system blocks — cache first + last (like Pi, max 2 cached).
        # system_parts holds STATIC content only; volatile blocks were moved
        # onto the last user message above, which keeps this prefix
        # byte-identical across turns.
        system_blocks = []
        if self._is_oauth:
            system_blocks.append({"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude.", "cache_control": _cache})
        for sp in system_parts:
            system_blocks.append({"type": "text", "text": sp})
        if system_blocks:
            # Breakpoint on the last STATIC block, whatever the count. The old
            # len > 1 guard only passed in OAuth mode (extra Claude Code
            # block), so API-key requests never cached the system prompt.
            system_blocks[-1]["cache_control"] = _cache
        if volatile_parts and not _volatile_in_msgs:
            # Fallback only (no user message to carry it): keep it after the
            # system breakpoint so at least the system prefix stays cached.
            for vp in volatile_parts:
                system_blocks.append({"type": "text", "text": vp})
        if system_blocks:
            body["system"] = system_blocks

        # Thinking: None=default ON, 0=explicitly OFF, >0=use that value.
        effective_budget = thinking_budget if thinking_budget is not None else self.DEFAULT_THINKING_BUDGET
        _adaptive = self._adaptive_for(model)
        # capabilities.thinking_mode == "none": thinking off, sampling params on.
        if self.cap_for(model, "thinking_mode") == "none":
            effective_budget = 0

        # Three distinct model classes, each with its own compatible knob set:
        #
        #  A. Adaptive models (4.6+, Claude 5 family)
        #       - Thinking is ALWAYS adaptive — there is no "off" mode and no
        #         budget knob. Set thinking={"type":"adaptive"} regardless of
        #         what the caller asked for. If we omit this, the model
        #         defaults to producing THINKING-only output (empty content),
        #         which surfaces as "No response received" upstream.
        #       - `temperature` is deprecated on this lineage — sending it
        #         returns 400 'temperature is deprecated for this model'.
        #       - `top_p` / `top_k` are also incompatible with thinking-on
        #         (which is always the case for adaptive), so skip them.
        #
        #  B. Older models with thinking ON (effective_budget > 0)
        #       - Set thinking={"type":"enabled", "budget_tokens": N}.
        #       - Temperature and top_p/top_k are incompatible with thinking.
        #
        #  C. Older models with thinking OFF (effective_budget == 0)
        #       - No `thinking` field.
        #       - Temperature, top_p, top_k are all fine to pass through.
        if _adaptive:
            body["thinking"] = {"type": "adaptive"}
            # No temperature, no top_p, no top_k for adaptive models.
            # Effort (v1.25.76): the depth of thinking, per model in /models;
            # unset = the model's default (medium on Opus 5.5).
            if effort in EFFORT_LEVELS:
                body["output_config"] = {"effort": effort}
        elif effective_budget > 0:
            body["thinking"] = {"type": "enabled", "budget_tokens": effective_budget}
            # No temperature/top_p/top_k when thinking is on for older models.
        else:
            body["temperature"] = temperature
            if top_p is not None:
                body["top_p"] = top_p
            if top_k is not None:
                body["top_k"] = top_k

        if tools:
            body["tools"] = self._convert_tools(tools)

        # Metadata for Anthropic rate limit tracking (like Pi)
        if self._is_oauth and hasattr(self, '_user_id') and self._user_id:
            body["metadata"] = {"user_id": str(self._user_id)}

        # TEMP DIAG (opus-5 refusal investigation) — remove after root-cause
        try:
            _dmsgs = body.get('messages', [])
            _dsys = body.get('system', [])
            _dsyslen = sum(len(b.get('text', '')) for b in _dsys) if isinstance(_dsys, list) else len(str(_dsys))
            _dmsglen = len(json.dumps(_dmsgs, ensure_ascii=False))
            _dthink = body.get('thinking')
            _dtools = bool(body.get('tools'))
            logger.warning('DIAG-REQ model=%s n_messages=%s system_chars=%s messages_chars=%s thinking=%s has_tools=%s',
                           model, len(_dmsgs), _dsyslen, _dmsglen, _dthink, _dtools)
        except Exception as _de:
            logger.warning('DIAG-REQ failed: %s', _de)
        stream_body = {**body, "stream": True}

        token = await self._load_token()
        await self._get_user_agent()
        headers = self._build_headers(token, model)

        client = self._get_client()
        if True:  # preserve indentation (was: async with client)
          for attempt in range(_TOTAL_ATTEMPTS):
            # Accumulated state — reset each attempt
            content_text = ""
            thinking_text = ""
            tool_calls: list[dict] = []
            # Active content block accumulator: {index: {"type", "id", "name", "text"/"json"}}
            active_blocks: dict[int, dict] = {}
            usage: dict = {}
            resp_model = model
            last_attempt = attempt >= _MAX_RETRIES
            # Diagnostic counters — capture what arrived when response is empty
            event_counts: dict[str, int] = {}
            block_types_seen: list[str] = []
            stop_reason: str = ""

            try:
                async with client.stream(
                    "POST",
                    ANTHROPIC_API_URL,
                    json=stream_body,
                    headers=headers,
                    timeout=httpx.Timeout(60.0 if attempt > 0 else 240.0, connect=10.0),
                ) as resp:
                    # ── Error handling before consuming stream ──
                    if resp.status_code in (429, 529):
                        await resp.aread()
                        _rl_headers = {k: v for k, v in resp.headers.items() if "ratelimit" in k.lower() or "retry" in k.lower()}
                        logger.warning(f"Anthropic {resp.status_code} body: {resp.text[:500]} headers: {_rl_headers}")
                        retry_after = _parse_retry_delay(resp)

                        # Distinguish real rate limit vs transient error:
                        # Real rate limit has x-ratelimit-* headers and descriptive message
                        # Transient has only "Error" message and x-should-retry: true
                        _is_transient = '"message":"Error"' in resp.text and not any(
                            "ratelimit-remaining" in k.lower() for k in resp.headers
                        )

                        if _is_transient:
                            # Transient — retry with fresh connection (may route to different server)
                            if not last_attempt:
                                # Recreate HTTP client to force new TCP/TLS connection
                                try:
                                    if self._http_client is not None and not self._http_client.is_closed:
                                        await self._http_client.aclose()
                                except Exception:
                                    pass
                                self._http_client = None
                                # Longer base delay for transient 429 (3s base instead of 1s)
                                delay = _backoff_delay(3000, attempt + 1)
                                logger.warning(f"Transient 429 (not real rate limit), new connection + retrying in {delay:.1f}s (attempt {attempt + 1}/{_TOTAL_ATTEMPTS})")
                                await asyncio.sleep(delay)
                                client = self._get_client()
                                continue
                            raise RuntimeError(f"Anthropic transient error after {_TOTAL_ATTEMPTS} attempts")
                        else:
                            # Real rate limit — max 2 retries
                            status_label = "Rate limited" if resp.status_code == 429 else "Overloaded"
                            _max_429 = 2
                            if attempt < _max_429:
                                delay = max(_backoff_delay(_BASE_DELAY_MS, attempt + 1), retry_after)
                                logger.warning(f"{status_label} ({resp.status_code}), retrying in {delay:.1f}s (attempt {attempt + 1}/{_max_429 + 1})")
                                await asyncio.sleep(delay)
                                continue
                            raise RuntimeError(f"{status_label} ({resp.status_code}) after {attempt + 1} attempts")

                    if resp.status_code == 401:
                        await resp.aread()
                        if self._claude_creds and attempt == 0:
                            logger.info("Got 401 — attempting token refresh...")
                            try:
                                self._claude_creds.expires_at = 0  # force invalidate
                                token = await self._claude_creds.get_token()
                                self._access_token = token
                                headers = self._build_headers(token, model)
                                continue
                            except Exception as e:
                                logger.error(f"Token refresh failed: {e}")
                        raise RuntimeError(
                            "Claude OAuth token expired or invalid. "
                            "Run 'syne init' to re-authenticate."
                        )

                    if resp.status_code == 400:
                        await resp.aread()
                        error_text = resp.text
                        logger.error(f"Anthropic 400 Bad Request: {error_text}")
                        raise RuntimeError(f"Anthropic API error 400: {error_text}")

                    if 500 <= resp.status_code < 600:
                        await resp.aread()
                        error_text = resp.text[:500]
                        logger.error(f"Anthropic {resp.status_code}: {error_text}")
                        if not last_attempt:
                            delay = _backoff_delay(_BASE_DELAY_MS, attempt + 1)
                            logger.warning(f"Server error ({resp.status_code}), retrying in {delay:.1f}s (attempt {attempt + 1}/{_TOTAL_ATTEMPTS})")
                            await asyncio.sleep(delay)
                            continue
                        resp.raise_for_status()

                    if resp.status_code >= 400:
                        await resp.aread()
                        resp.raise_for_status()

                    # ── Parse SSE stream with idle timeout ──
                    event_type = ""
                    last_data_time = time.monotonic()
                    async for line in resp.aiter_lines():
                        now = time.monotonic()
                        if now - last_data_time > _STREAM_IDLE_TIMEOUT:
                            logger.warning(f"Anthropic stream idle for {_STREAM_IDLE_TIMEOUT}s, aborting")
                            raise httpx.ReadTimeout(f"Stream idle timeout ({_STREAM_IDLE_TIMEOUT}s)")
                        last_data_time = now

                        if line.startswith("event:"):
                            event_type = line[6:].strip()
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        # Count every event type for diagnostic dump
                        event_counts[event_type] = event_counts.get(event_type, 0) + 1

                        # ── error: Anthropic sends HTTP 200 + event:error
                        # for in-stream failures (overloaded_error, api_error,
                        # rate_limit_error). Without parsing this we silently
                        # return empty content and the channel shows generic
                        # "No response received" — masking the real cause.
                        if event_type == "error":
                            err = data.get("error", {}) if isinstance(data, dict) else {}
                            err_type = err.get("type", "")
                            err_msg = err.get("message", "")
                            logger.warning(
                                f"Anthropic in-stream error: type={err_type!r} message={err_msg[:200]!r}"
                            )
                            # Non-retryable error types — fail fast, no point retrying.
                            # Anthropic API documents these as user-fixable.
                            _non_retryable = {
                                "invalid_request_error",
                                "authentication_error",
                                "permission_error",
                                "not_found_error",
                            }
                            if err_type in _non_retryable:
                                raise RuntimeError(
                                    f"Anthropic API error: {err_type}: {err_msg[:200]}"
                                )
                            # Everything else (overloaded_error, api_error, rate_limit_error,
                            # timeout_error, internal_server_error, unknown) → treat as
                            # transient. Retry with fresh client.
                            if not last_attempt:
                                try:
                                    if self._http_client is not None and not self._http_client.is_closed:
                                        await self._http_client.aclose()
                                except Exception:
                                    pass
                                self._http_client = None
                                delay = _backoff_delay(3000, attempt + 1)
                                logger.warning(
                                    f"Anthropic stream error '{err_type}' — recreating client, "
                                    f"retrying in {delay:.1f}s (attempt {attempt + 1}/{_TOTAL_ATTEMPTS})"
                                )
                                await asyncio.sleep(delay)
                                raise _AnthropicStreamRetry()
                            # Final attempt — raise a structured RuntimeError that
                            # classify_error can match into a user-friendly message.
                            # Include "Anthropic API" prefix as universal classifier hook.
                            raise RuntimeError(
                                f"Anthropic API {err_type or 'stream_error'} after "
                                f"{_TOTAL_ATTEMPTS} attempts: {err_msg[:200]}"
                            )

                        # ── message_start: model + input usage ──
                        if event_type == "message_start":
                            msg_data = data.get("message", {})
                            resp_model = msg_data.get("model", model)
                            u = msg_data.get("usage", {})
                            usage["input_tokens"] = u.get("input_tokens", 0)
                            # DIAG(cache): these two were never captured, so every
                            # cache_read=0 we logged before was meaningless.
                            usage["cache_read_input_tokens"] = u.get("cache_read_input_tokens", 0)
                            usage["cache_creation_input_tokens"] = u.get("cache_creation_input_tokens", 0)

                        # ── content_block_start: begin a new block ──
                        elif event_type == "content_block_start":
                            idx = data.get("index", 0)
                            block = data.get("content_block", {})
                            btype = block.get("type", "")
                            block_types_seen.append(btype)
                            active_blocks[idx] = {
                                "type": btype,
                                "id": block.get("id", ""),
                                "name": block.get("name", ""),
                                "text": "",
                                "json": "",
                            }

                        # ── content_block_delta: accumulate content ──
                        elif event_type == "content_block_delta":
                            idx = data.get("index", 0)
                            delta = data.get("delta", {})
                            dtype = delta.get("type", "")
                            ab = active_blocks.get(idx)
                            if not ab:
                                continue

                            if dtype == "text_delta":
                                chunk = delta.get("text", "")
                                ab["text"] += chunk
                                if chunk and stream_callbacks and stream_callbacks.on_text:
                                    stream_callbacks.on_text(chunk)
                            elif dtype == "thinking_delta":
                                chunk = delta.get("thinking", "")
                                ab["text"] += chunk
                                if chunk and stream_callbacks and stream_callbacks.on_thinking:
                                    stream_callbacks.on_thinking(chunk)
                            elif dtype == "input_json_delta":
                                ab["json"] += delta.get("partial_json", "")

                        # ── content_block_stop: finalize block ──
                        elif event_type == "content_block_stop":
                            idx = data.get("index", 0)
                            ab = active_blocks.pop(idx, None)
                            if not ab:
                                continue

                            if ab["type"] == "text":
                                content_text += ab["text"]
                            elif ab["type"] == "thinking":
                                thinking_text += ab["text"]
                            elif ab["type"] == "tool_use":
                                try:
                                    args = json.loads(ab["json"] or "{}")
                                except json.JSONDecodeError:
                                    args = {}
                                tool_calls.append({
                                    "name": ab["name"],
                                    "args": args,
                                    "id": ab["id"],
                                })

                        # ── message_delta: output usage + stop reason ──
                        elif event_type == "message_delta":
                            delta = data.get("delta", {})
                            if delta.get("stop_reason"):
                                stop_reason = delta["stop_reason"]
                            u = data.get("usage", {})
                            usage["output_tokens"] = u.get("output_tokens", 0)

            except _AnthropicStreamRetry:
                # In-stream retryable error (overloaded_error etc.) — the
                # client close, sleep, and logging already happened at the
                # raise site. Refresh the local `client` ref since the old
                # one points at the just-closed AsyncClient.
                client = self._get_client()
                continue
            except (
                httpx.ReadTimeout,
                httpx.WriteTimeout,
                httpx.ConnectTimeout,
                httpx.PoolTimeout,
                httpx.RemoteProtocolError,
                httpx.LocalProtocolError,
                httpx.ReadError,
                httpx.WriteError,
                httpx.ConnectError,
                httpx.NetworkError,
            ) as exc:
                # Transport-level error — likely stale HTTP/2 connection.
                # Close and recreate the persistent client so retry uses fresh pool.
                logger.warning(f"Anthropic transport error ({type(exc).__name__}: {str(exc)[:200]}), recreating HTTP client")
                try:
                    if self._http_client is not None and not self._http_client.is_closed:
                        await self._http_client.aclose()
                except Exception:
                    pass
                self._http_client = None
                if not last_attempt:
                    delay = _backoff_delay(_BASE_DELAY_MS, attempt + 1)
                    logger.warning(f"Retrying in {delay:.1f}s (attempt {attempt + 1}/{_TOTAL_ATTEMPTS})")
                    await asyncio.sleep(delay)
                    client = self._get_client()
                    continue
                raise RuntimeError(f"Anthropic stream failed after {_TOTAL_ATTEMPTS} attempts: {type(exc).__name__}: {str(exc)[:200]}")
            except RuntimeError:
                raise
            except Exception as exc:
                # Catch-all for unexpected exceptions (e.g. h2 protocol errors).
                # Log fully and recreate client before retry.
                logger.warning(f"Anthropic unexpected error ({type(exc).__name__}: {str(exc)[:200]}), recreating HTTP client", exc_info=True)
                try:
                    if self._http_client is not None and not self._http_client.is_closed:
                        await self._http_client.aclose()
                except Exception:
                    pass
                self._http_client = None
                if not last_attempt:
                    delay = _backoff_delay(_BASE_DELAY_MS, attempt + 1)
                    logger.warning(f"Retrying in {delay:.1f}s (attempt {attempt + 1}/{_TOTAL_ATTEMPTS})")
                    await asyncio.sleep(delay)
                    client = self._get_client()
                    continue
                raise RuntimeError(f"Anthropic stream failed after {_TOTAL_ATTEMPTS} attempts: {type(exc).__name__}: {str(exc)[:200]}")

            # Flush any partial blocks left by interrupted stream
            # (e.g. stream ended before content_block_stop events)
            for idx, ab in list(active_blocks.items()):
                if ab["type"] == "text" and ab["text"]:
                    content_text += ab["text"]
                elif ab["type"] == "thinking" and ab["text"]:
                    thinking_text += ab["text"]
                # Don't flush partial tool_use — incomplete JSON is useless
            active_blocks.clear()

            # Diagnostic: if the response is functionally empty, log what
            # actually arrived in the SSE stream. This distinguishes:
            #   (A) Anthropic server returned an empty stream (output_tokens=0,
            #       no content blocks) — their problem.
            #   (B) Our parser missed events (output_tokens > 0 but content="" —
            #       events arrived but we didn't accumulate them) — our problem.
            if not content_text and not tool_calls and not thinking_text:
                logger.warning(
                    f"Anthropic empty response — model={resp_model} "
                    f"stop_reason={stop_reason!r} "
                    f"output_tokens={usage.get('output_tokens', 0)} "
                    f"input_tokens={usage.get('input_tokens', 0)} "
                    f"events={event_counts} "
                    f"block_types={block_types_seen}"
                )
                logger.warning('DIAG-EMPTY model=%s stop=%s in=%s cache_read=%s cache_write=%s out=%s events=%s',
                           resp_model, stop_reason, usage.get('input_tokens', 0),
                           usage.get('cache_read_input_tokens', 0), usage.get('cache_creation_input_tokens', 0),
                           usage.get('output_tokens', 0), event_counts)

            # DIAG(cache): one line per successful request. Tells us whether the
            # prompt cache is actually being hit, and how the system prompt is
            # split into cacheable blocks. Remove after root-cause.
            try:
                _sys_sizes = [len(b.get("text", "")) for b in body.get("system", [])]
                _cached_at = [
                    i for i, b in enumerate(body.get("system", []))
                    if b.get("cache_control")
                ]
                # Conversation-side breakpoints. The system array is only half
                # the picture: breakpoints also live on messages, and a
                # breakpoint whose position shifts between requests can never
                # match the next one. Log where they actually landed.
                _msgs = body.get("messages", [])
                _conv_marks = []
                for _mi, _m in enumerate(_msgs):
                    _mc = _m.get("content")
                    if not isinstance(_mc, list):
                        continue
                    for _b in _mc:
                        if isinstance(_b, dict) and _b.get("cache_control"):
                            _conv_marks.append(
                                "%d/%s/%s" % (_mi, _m.get("role", "?"),
                                              _b.get("type", "?"))
                            )
                logger.warning(
                    "DIAG-CACHE in=%s cache_read=%s cache_write=%s out=%s | "
                    "sys_blocks=%s cached_idx=%s | msgs=%s conv_marks=%s",
                    usage.get("input_tokens", 0),
                    usage.get("cache_read_input_tokens", 0),
                    usage.get("cache_creation_input_tokens", 0),
                    usage.get("output_tokens", 0),
                    _sys_sizes, _cached_at,
                    len(_msgs), _conv_marks,
                )
            except Exception as _e:
                logger.debug("DIAG-CACHE logging failed: %s", _e)

            # Success — exit retry loop
            break
          else:
            raise RuntimeError(f"Anthropic API failed after {_TOTAL_ATTEMPTS} attempts")

        return ChatResponse(
            content=content_text,
            model=resp_model,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            tool_calls=tool_calls if tool_calls else None,
            thinking=thinking_text if thinking_text else None,
            stop_reason=stop_reason or None,
            cache_read_tokens=int(usage.get("cache_read_input_tokens", 0) or 0),
            cache_write_tokens=int(usage.get("cache_creation_input_tokens", 0) or 0),
        )

    async def embed(
        self,
        text: str,
        model: Optional[str] = None,
    ) -> EmbeddingResponse:
        raise NotImplementedError("Anthropic does not provide an embedding API")

    async def embed_batch(
        self,
        texts: list[str],
        model: Optional[str] = None,
    ) -> list[EmbeddingResponse]:
        raise NotImplementedError("Anthropic does not provide an embedding API")

    @staticmethod
    def _convert_tools(tools: list[dict]) -> list[dict]:
        """Convert OpenAI-style tool definitions to Anthropic format."""
        anthropic_tools = []
        for tool in tools:
            if tool.get("type") == "function":
                func = tool["function"]
                anthropic_tools.append({
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
                })
            else:
                anthropic_tools.append(tool)
        return anthropic_tools
