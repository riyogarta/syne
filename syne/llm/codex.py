"""OpenAI Codex Responses API provider (ChatGPT OAuth, uses your ChatGPT subscription)."""

import asyncio
import json
import logging
import os
import time
import httpx
from typing import Optional
from .provider import (
    hoist_volatile,
    LLMProvider, ChatMessage, ChatResponse, EmbeddingResponse,
    LLMRateLimitError, LLMAuthError, LLMBadRequestError, LLMContextWindowError, StreamCallbacks,
)
from .openai_common import (
    _MAX_RETRIES, _BASE_DELAY_MS, _STREAM_IDLE_TIMEOUT,
    _backoff_delay, _classify_openai_error,
)

logger = logging.getLogger("syne.llm.codex")

_CODEX_BASE_URL = "https://chatgpt.com/backend-api"

# Codex OAuth (same client ID as OpenClaw/Codex CLI — public app)
_CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
_CODEX_TOKEN_URL = "https://auth.openai.com/oauth/token"

# Token refresh buffer — refresh if expires within this many seconds
_REFRESH_BUFFER_SECONDS = 300  # 5 minutes

_TOTAL_ATTEMPTS = _MAX_RETRIES + 1  # 5

# Strong refs for fire-and-forget token saves (the loop keeps only weak ones).
_BG_SAVE_TASKS: set = set()

# Terminal error codes from Codex CLI response.failed handling
_TERMINAL_CODES = {"context_length_exceeded", "insufficient_quota", "invalid_prompt"}
_RETRYABLE_CODES = {"server_is_overloaded", "slow_down", "rate_limit_exceeded"}


class CodexProvider(LLMProvider):
    """OpenAI Codex via ChatGPT backend (Responses API, OAuth).

    Uses your ChatGPT subscription (Plus/Pro/Team) via OAuth.
    Tokens stored in DB (credential.codex_access_token, credential.codex_refresh_token).
    """

    # Path appended to base_url for the Responses endpoint. Subclasses that
    # talk to a different Responses API host (e.g. xAI) override this.
    _responses_path = "/codex/responses"
    supports_forced_tool_choice = True

    def __init__(
        self,
        access_token: str,
        refresh_token: Optional[str] = None,
        chat_model: str = "gpt-6.1-sol",
        base_url: str = _CODEX_BASE_URL,
    ):
        self.access_token = access_token
        self.refresh_token = refresh_token
        self.chat_model = chat_model
        self.base_url = base_url.rstrip("/")

        # Cache for parsed auth file
        self._auth_cache: Optional[dict] = None
        self._auth_cache_time: float = 0
        self._token_expires_at: float = 0  # Unix timestamp
        self._auth_failure: Optional[str] = None  # Set when token refresh fails

    @property
    def name(self) -> str:
        return "codex"

    @property
    def context_window(self) -> int:
        return 1_050_000  # GPT-6 family (1.05M per OpenAI model docs)

    @property
    def supports_vision(self) -> bool:
        return bool(self.cap("vision", True))

    def _refresh_token_sync(self) -> bool:
        """Refresh Codex OAuth token if expired or about to expire.

        Uses the same refresh endpoint as OpenClaw/Codex CLI:
        POST https://auth.openai.com/oauth/token

        Returns:
            True if token was refreshed, False otherwise
        """
        now = time.time()

        # Check if refresh needed
        if self._token_expires_at > 0 and (now + _REFRESH_BUFFER_SECONDS) < self._token_expires_at:
            return False

        if not self.refresh_token:
            logger.warning("No refresh token available for Codex")
            return False

        try:
            # Synchronous refresh using httpx (called from sync context)
            with httpx.Client(timeout=30) as client:
                resp = client.post(
                    _CODEX_TOKEN_URL,
                    data={
                        "grant_type": "refresh_token",
                        "refresh_token": self.refresh_token,
                        "client_id": _CODEX_CLIENT_ID,
                    },
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )

                if not resp.is_success:
                    logger.error(f"Codex token refresh failed: {resp.status_code} {resp.text[:200]}")
                    self._auth_failure = f"Codex OAuth token refresh failed ({resp.status_code}). Run `syne reauth` to re-authenticate."
                    return False

                data = resp.json()

            new_access = data.get("access_token")
            new_refresh = data.get("refresh_token")
            expires_in = data.get("expires_in", 0)

            if not new_access or not new_refresh:
                logger.error("Codex token refresh response missing fields")
                return False

            self.access_token = new_access
            self.refresh_token = new_refresh
            self._token_expires_at = now + expires_in

            # Save refreshed tokens to DB (fire and forget via thread)
            self._save_tokens_to_db(new_access, new_refresh, self._token_expires_at)

            logger.info("Codex OAuth token refreshed successfully")
            return True

        except Exception as e:
            logger.error(f"Codex token refresh error: {e}")
            return False

    # (access, refresh, expires_at) config keys; XaiProvider overrides.
    _cred_keys = (
        "credential.codex_access_token",
        "credential.codex_refresh_token",
        "credential.codex_expires_at",
    )

    def _save_tokens_to_db(self, access_token: str, refresh_token: str, expires_at: float):
        """Save refreshed tokens to DB in background.

        The asyncpg pool belongs to the main event loop, so the save is
        scheduled on THAT loop. A fresh loop in a side thread (the old way)
        cannot use the pool and its error was swallowed, so a refreshed
        token never reached the DB and the next restart used a dead one.
        """
        import asyncio

        keys = self._cred_keys
        label = self.name

        async def _save():
            try:
                from ..db.models import set_config
                await set_config(keys[0], access_token)
                await set_config(keys[1], refresh_token)
                await set_config(keys[2], expires_at)
                logger.debug(f"{label} tokens saved to DB")
            except Exception as e:
                logger.error(f"Failed to save {label} tokens to DB: {e}", exc_info=True)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.error(f"{label} token refreshed outside the event loop — not saved to DB")
            return
        task = loop.create_task(_save())
        _BG_SAVE_TASKS.add(task)
        task.add_done_callback(_BG_SAVE_TASKS.discard)

    def _get_headers(self) -> dict:
        # Refresh token if needed before building headers
        self._refresh_token_sync()
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
            "OpenAI-Beta": "responses=experimental",
        }

    # Prompt-cache routing (Riyo, 22 Dec 2026). The ChatGPT backend keys cache
    # affinity on the session-id header: without it a request lands on a
    # server that does not hold the prefix and cached_tokens stays 0. The key
    # is a hash of the instructions, so every request with the same system
    # prompt (main chat, rule checker) is routed to the same cache.
    # XaiProvider overrides the header name.
    _cache_header = "session-id"

    def _cache_headers(self, instructions) -> dict:
        import hashlib
        text = instructions or ""
        if not text:
            return {}
        key = "syne-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]
        return {self._cache_header: key}

    def _format_input(self, messages: list[ChatMessage]) -> tuple[str, list[dict]]:
        """Convert ChatMessages to Codex Responses format.

        Returns:
            (system_instructions, input_messages)
        """
        instructions = ""
        input_msgs = []

        for msg in messages:
            if msg.role == "system":
                # Concatenate, never overwrite. Overwriting left only the LAST
                # system message (memory recall / knowledge graph / a guide),
                # silently dropping the main prompt: identity, rules, soul.
                if msg.content:
                    instructions = (
                        f"{instructions}\n\n{msg.content}" if instructions else msg.content
                    )
            elif msg.role == "user":
                # Check for image metadata (vision). Supports "image" (single,
                # legacy) and "images" (list, from Telegram media-group albums).
                _imgs: list = []
                _meta = msg.metadata or {}
                if isinstance(_meta.get("images"), list):
                    _imgs.extend([x for x in _meta["images"] if isinstance(x, dict)])
                if _meta.get("image"):
                    _imgs.append(_meta["image"])
                if _imgs:
                    content_parts = [{"type": "input_text", "text": msg.content}]
                    for img in _imgs:
                        content_parts.append({
                            "type": "input_image",
                            "image_url": f"data:{img.get('mime_type', 'image/jpeg')};base64,{img.get('base64', '')}",
                        })
                    input_msgs.append({"role": "user", "content": content_parts})
                else:
                    input_msgs.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                if msg.metadata and msg.metadata.get("tool_calls"):
                    # Assistant with tool calls — add as function_call items
                    if msg.content:
                        input_msgs.append({"role": "assistant", "content": msg.content})
                    for tc in msg.metadata["tool_calls"]:
                        # History may hold tool calls written by any driver:
                        # Anthropic/OpenAI/Codex {"id", "name", "args"} or
                        # Vertex/Gemini {"id", "function": {"name", "arguments"}}.
                        # Reading only the flat shape sent name=null, and the
                        # xAI Responses API rejects the whole request (422).
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                        name = tc.get("name") or fn.get("name")
                        if not name:
                            # Unusable: drop it. Its output is removed below
                            # together with the other orphaned outputs.
                            logger.warning(f"Codex: dropping history tool call without a name: id={tc.get('id')!r}")
                            continue
                        # Codex requires IDs starting with "fc_"
                        raw_id = str(tc.get("id") or tc.get("call_id") or "")
                        fc_id = raw_id if raw_id.startswith("fc") else f"fc_{raw_id or name}"
                        args = tc.get("args")
                        if args is None:
                            args = tc.get("arguments")
                        if args is None:
                            args = fn.get("arguments")
                        if args is None or args == "":
                            args = {}
                        if not isinstance(args, str):
                            args = json.dumps(args)
                        input_msgs.append({
                            "type": "function_call",
                            "id": fc_id,
                            "call_id": fc_id,
                            "name": name,
                            "arguments": args,
                        })
                else:
                    input_msgs.append({"role": "assistant", "content": msg.content})
            elif msg.role == "tool":
                tool_name = msg.metadata.get("tool_name", "unknown") if msg.metadata else "unknown"
                raw_call_id = msg.metadata.get("tool_call_id", "") if msg.metadata else ""
                call_id = raw_call_id if raw_call_id.startswith("fc") else f"fc_{raw_call_id or tool_name}"
                input_msgs.append({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": msg.content,
                })

        # Validate: remove function_call_output entries without matching function_call
        # This can happen after context trimming removes part of the conversation
        fc_ids = {m["call_id"] for m in input_msgs if m.get("type") == "function_call"}
        input_msgs = [
            m for m in input_msgs
            if m.get("type") != "function_call_output" or m.get("call_id") in fc_ids
        ]

        return instructions, input_msgs

    def _format_tools(self, tools: list[dict]) -> list[dict]:
        """Convert OpenAI-style tool schemas to Responses API format."""
        formatted = []
        for tool in tools:
            if tool.get("type") == "function":
                fn = tool["function"]
                formatted.append({
                    "type": "function",
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                })
            else:
                formatted.append(tool)
        return formatted

    async def chat(
        self,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[list[dict]] = None,
        thinking_budget: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        stream_callbacks: Optional[StreamCallbacks] = None,
        force_tool_choice: bool = False,
    ) -> ChatResponse:
        model = model or self.chat_model
        instructions, input_msgs = self._format_input(hoist_volatile(messages))

        body: dict = {
            "model": model,
            "instructions": instructions or "You are a helpful assistant.",
            "input": input_msgs,
            "stream": True,
            "store": False,
        }

        # capabilities.thinking_mode == "none" turns reasoning off for this
        # entry even when a thinking budget is configured.
        is_reasoning = (
            self.cap_for(model, "thinking_mode") != "none"
            and thinking_budget is not None and thinking_budget > 0
        )
        if is_reasoning:
            effort = "high" if thinking_budget >= 8192 else "medium" if thinking_budget >= 2048 else "low"
            body["reasoning"] = {"effort": effort}
        # Codex API does not support temperature/top_p/penalties at all

        # Codex API does not support max_tokens/max_output_tokens

        if tools:
            body["tools"] = self._format_tools(tools)
            body["tool_choice"] = "required" if force_tool_choice else "auto"
            body["parallel_tool_calls"] = True

        url = f"{self.base_url}{self._responses_path}"
        headers = {**self._get_headers(), **self._cache_headers(body["instructions"])}

        # Log request body (exclude input/instructions for brevity)
        body_log = {k: v for k, v in body.items() if k not in ("input", "instructions")}
        body_log["input_count"] = len(input_msgs)
        body_log["instructions_len"] = len(instructions) if instructions else 0
        logger.info(f"Codex request body: {body_log}")
        if tools:
            tool_names = [t.get("function", t).get("name", "?") if isinstance(t.get("function"), dict) else t.get("name", "?") for t in tools]
            logger.info(f"Codex tools available ({len(tools)}): {tool_names}")

        # Stream and collect response
        content_text = ""
        tool_calls = []
        current_tool_call = None
        usage = {"input_tokens": 0, "output_tokens": 0}
        thinking_text = ""
        actual_model = model
        event_counts: dict[str, int] = {}  # track all event types
        token_refreshed_for_401 = False  # track if we already retried 401 with refresh

        async with httpx.AsyncClient(timeout=180) as client:
          for attempt in range(_TOTAL_ATTEMPTS):
            # Reset accumulated state each attempt
            content_text = ""
            tool_calls = []
            current_tool_call = None
            usage = {"input_tokens": 0, "output_tokens": 0}
            thinking_text = ""
            event_counts = {}
            last_attempt = attempt >= _MAX_RETRIES

            try:
              # Shorter timeout for retry attempts
              req_timeout = 30 if attempt > 0 else 180
              async with client.stream(
                  "POST", url, json=body, headers=headers,
                  timeout=req_timeout,
              ) as resp:
                if resp.status_code >= 400:
                    error_text = ""
                    async for chunk in resp.aiter_text():
                        error_text += chunk
                    error_text_short = error_text[:500]

                    # 401 with refresh token — try once
                    if resp.status_code == 401 and self.refresh_token and not token_refreshed_for_401:
                        logger.info("Codex 401 — attempting token refresh...")
                        if self._refresh_token_sync():
                            headers = {**self._get_headers(), **self._cache_headers(body["instructions"])}
                            token_refreshed_for_401 = True
                            continue
                        raise LLMAuthError(
                            "Codex OAuth token expired. Run `syne reauth` to re-authenticate."
                        )

                    classification = _classify_openai_error(resp.status_code, error_text, resp.headers)

                    if classification.is_terminal:
                        if "context_length" in (classification.reason or ""):
                            raise LLMBadRequestError(classification.reason)
                        raise LLMRateLimitError(classification.reason)

                    if resp.status_code in (401, 403):
                        raise LLMAuthError(classification.reason or f"Codex auth error ({resp.status_code})")

                    if not classification.is_retryable or last_attempt:
                        if resp.status_code == 400:
                            raise LLMBadRequestError(f"Codex 400: {error_text_short}")
                        raise RuntimeError(f"Codex {resp.status_code}: {error_text_short}")

                    # Retryable — backoff with server delay
                    backoff = _backoff_delay(_BASE_DELAY_MS, attempt + 1)
                    server_delay = classification.delay_ms / 1000.0 if classification.delay_ms else 0
                    delay = max(backoff, server_delay)
                    logger.warning(
                        f"Codex {resp.status_code}, retrying in {delay:.1f}s "
                        f"(attempt {attempt + 1}/{_TOTAL_ATTEMPTS}): {error_text_short[:200]}"
                    )
                    await asyncio.sleep(delay)
                    continue

                # ── Parse SSE stream with idle timeout ──
                buffer = ""
                last_data_time = time.monotonic()
                async for chunk in resp.aiter_text():
                    now = time.monotonic()
                    if now - last_data_time > _STREAM_IDLE_TIMEOUT:
                        logger.warning(f"Codex stream idle for {_STREAM_IDLE_TIMEOUT}s, aborting")
                        raise httpx.ReadTimeout(f"Stream idle timeout ({_STREAM_IDLE_TIMEOUT}s)")
                    last_data_time = now

                    buffer += chunk
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.strip()

                        if not line or line.startswith("event:"):
                            continue
                        if not line.startswith("data:"):
                            continue

                        data_str = line[5:].strip()
                        if not data_str:
                            continue

                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        event_type = event.get("type", "")
                        event_counts[event_type] = event_counts.get(event_type, 0) + 1

                        # Text content
                        if event_type == "response.output_text.delta":
                            content_text += event.get("delta", "")

                        # Function call start
                        elif event_type == "response.output_item.added":
                            item = event.get("item", {})
                            item_type = item.get("type", "")
                            logger.info(f"Codex output_item.added: type={item_type}, id={item.get('id', '')}, call_id={item.get('call_id', '')}, name={item.get('name', '')}")
                            if item_type == "function_call":
                                current_tool_call = {
                                    "id": item.get("call_id", item.get("id", "")),
                                    "name": item.get("name", ""),
                                    "arguments": "",
                                }
                                logger.info(f"Codex tool call START: {current_tool_call['name']} (id={current_tool_call['id']})")

                        # Function call arguments
                        elif event_type == "response.function_call_arguments.delta":
                            if current_tool_call is not None:
                                current_tool_call["arguments"] += event.get("delta", "")

                        elif event_type == "response.function_call_arguments.done":
                            if current_tool_call is not None:
                                current_tool_call["arguments"] = event.get("arguments", current_tool_call["arguments"])
                                tool_calls.append(current_tool_call)
                                logger.info(f"Codex tool call DONE: {current_tool_call['name']} args={current_tool_call['arguments'][:200]}")
                                current_tool_call = None
                            else:
                                logger.warning(f"Codex function_call_arguments.done but no current_tool_call! args={event.get('arguments', '')[:200]}")

                        # Reasoning/thinking
                        elif event_type == "response.output_item.done":
                            item = event.get("item", {})
                            item_type = item.get("type", "")
                            if item_type == "reasoning":
                                summaries = item.get("summary", [])
                                if summaries:
                                    thinking_text = "\n\n".join(s.get("text", "") for s in summaries)
                            elif item_type == "function_call":
                                # Log completed function call item for verification
                                logger.info(f"Codex output_item.done: function_call name={item.get('name', '')}, call_id={item.get('call_id', '')}, status={item.get('status', '')}")

                        # ── response.failed — Codex SSE error event ──
                        elif event_type == "response.failed":
                            resp_data = event.get("response", {})
                            err = resp_data.get("error", {})
                            err_code = err.get("code", "") or ""
                            err_message = err.get("message", "") or str(err)
                            logger.error(f"Codex response.failed: code={err_code}, message={err_message[:200]}")

                            if err_code in _TERMINAL_CODES:
                                if err_code == "context_length_exceeded":
                                    raise LLMContextWindowError(err_message or "Context length exceeded")
                                raise LLMRateLimitError(err_message or f"Terminal error: {err_code}")

                            if err_code in _RETRYABLE_CODES and not last_attempt:
                                backoff = _backoff_delay(_BASE_DELAY_MS, attempt + 1)
                                logger.warning(f"Codex response.failed retryable ({err_code}), retrying in {backoff:.1f}s")
                                await asyncio.sleep(backoff)
                                raise _RetrySignal()

                            # Unknown code or last attempt — raise
                            raise RuntimeError(f"Codex response.failed: [{err_code}] {err_message[:300]}")

                        # Completion with usage
                        elif event_type == "response.completed":
                            resp_data = event.get("response", {})
                            actual_model = resp_data.get("model", model)
                            resp_status = resp_data.get("status", "")
                            # Log ALL output items for debugging
                            output_items = resp_data.get("output", [])
                            output_summary = [f"{o.get('type', '?')}({o.get('name', '')})" for o in output_items] if output_items else []
                            logger.info(f"Codex response.completed: status={resp_status}, output_items={output_summary}")
                            if resp_status == "incomplete":
                                reason = resp_data.get("incomplete_details", {})
                                logger.warning(f"Codex response INCOMPLETE: {reason}")
                            elif resp_status == "failed":
                                err = resp_data.get("error", {})
                                logger.error(f"Codex response FAILED: {err}")
                            u = resp_data.get("usage", {})
                            usage["input_tokens"] = u.get("input_tokens", 0)
                            usage["output_tokens"] = u.get("output_tokens", 0)
                            usage["cached_tokens"] = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)

            except _RetrySignal:
                continue
            except (LLMRateLimitError, LLMAuthError, LLMBadRequestError, LLMContextWindowError):
                raise
            except (httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.ReadError) as exc:
                if not last_attempt:
                    delay = _backoff_delay(_BASE_DELAY_MS, attempt + 1)
                    logger.warning(f"Codex stream error ({type(exc).__name__}), retrying in {delay:.1f}s (attempt {attempt + 1}/{_TOTAL_ATTEMPTS})")
                    await asyncio.sleep(delay)
                    continue
                raise RuntimeError(f"Codex stream failed after {_TOTAL_ATTEMPTS} attempts: {type(exc).__name__}")

            # Log stream summary
            logger.info(
                f"Codex stream summary: text={len(content_text)} chars, "
                f"tool_calls={len(tool_calls)}, thinking={len(thinking_text)} chars, "
                f"events={dict(event_counts)}, "
                f"usage=in:{usage['input_tokens']}/cached:{usage.get('cached_tokens', 0)}/out:{usage['output_tokens']}"
            )
            if current_tool_call is not None:
                logger.warning(f"Codex ORPHANED tool call (never completed): {current_tool_call}")
            if content_text and not tool_calls:
                # Log first 300 chars of text when no tool calls — helps diagnose "narrate without acting"
                logger.info(f"Codex text-only response (no tools): {content_text[:300]}")

            break  # success — exit retry loop
          else:
            raise RuntimeError(f"Codex API failed after {_TOTAL_ATTEMPTS} attempts")

        # Convert tool calls to Syne format
        parsed_tool_calls = None
        if tool_calls:
            parsed_tool_calls = []
            for tc in tool_calls:
                try:
                    args = json.loads(tc["arguments"])
                except json.JSONDecodeError:
                    args = {}
                parsed_tool_calls.append({
                    "name": tc["name"],
                    "args": args,
                    "id": tc["id"],
                })

        return ChatResponse(
            content=content_text,
            model=actual_model,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            tool_calls=parsed_tool_calls,
            thinking=thinking_text or None,
            cache_read_tokens=int(usage.get("cached_tokens", 0) or 0),
        )

    async def embed(self, text: str, model: Optional[str] = None) -> EmbeddingResponse:
        raise NotImplementedError("Codex provider does not support embeddings. Use HybridProvider with Together AI.")

    async def embed_batch(self, texts: list[str], model: Optional[str] = None) -> list[EmbeddingResponse]:
        raise NotImplementedError("Codex provider does not support embeddings. Use HybridProvider with Together AI.")


class _RetrySignal(Exception):
    """Internal signal to trigger retry from inside the SSE parsing loop."""
    pass
