"""Image Analysis Ability — analyze images with a model from /models.

Config: {"model_key": "<key of a /models entry>"}  (set via /vision)
The entry decides the provider:
  driver vertex         → Vertex AI generateContent
  driver openai_compat  → OpenAI-compatible chat/completions (OpenAI, Together, ...)
  driver ollama         → Ollama /api/chat at the entry's base_url
API key comes from the entry's credential_key.
"""

import base64
import logging
import httpx
from typing import Optional

from .base import Ability, AbilityError
from ._relay import available as _relay_on, call as _relay_call

logger = logging.getLogger("syne.abilities.image_analysis")


class ImageAnalysisAbility(Ability):
    """Analyze images using whatever vision provider the owner configured."""

    name = "image_analysis"
    needs_relay = True  # the model call goes through the server (v1.24.71)
    description = "Analyze and describe images using AI vision"
    version = "2.0"
    # 0o444 — everyone may invoke; r-only (image → text), no side effect.
    # Was 0o555 which had x bit set — spurious under the new gate rule.
    permission = 0o444

    # (base_url, model) pairs whose endpoint rejected chat_template_kwargs
    # (e.g. OpenAI answers 400 to unknown request fields). Remembered per
    # process so the retry costs one failed call per model, not one per photo.
    _no_template_kwargs: set = set()

    def handles_input_type(self, input_type: str) -> bool:
        return input_type in ("image", "images")

    async def pre_process(
        self, input_type: str, input_data, user_prompt: str,
        config: Optional[dict] = None
    ) -> Optional[str]:
        base_instruction = (
            "Describe this image in detail. If there is text, transcribe it."
        )
        generic = ("what's in this image?", "describe this image")
        if user_prompt and user_prompt.lower() not in generic:
            # The caption ADDS context, it must never REPLACE the describe
            # instruction. A caption that is a statement rather than a
            # question (e.g. "left is me, middle is Agha") used to become
            # the entire prompt, so the model just echoed it back and
            # returned no description of the image at all.
            prompt = (
                f"{base_instruction}\n\n"
                f"User's note about this image: {user_prompt}"
            )
        else:
            prompt = base_instruction

        # Album path: input_type 'images' carries a LIST of image dicts.
        # Analyze each one and concatenate, so a multi-photo message doesn't
        # silently drop every photo but the first.
        if input_type == "images" or isinstance(input_data, list):
            images = input_data if isinstance(input_data, list) else [input_data]
            parts: list[str] = []
            failed: list[str] = []  # tracked per photo, never parsed from text
            total = len(images)
            for idx, img in enumerate(images, start=1):
                b64 = img.get("base64", "") if isinstance(img, dict) else ""
                if not b64:
                    msg = f"[Foto {idx}/{total}: gagal dibaca (data kosong)]"
                    parts.append(msg)
                    failed.append(msg)
                    continue
                result = await self.execute(
                    params={
                        "image_base64": b64,
                        "mime_type": (img.get("mime_type", "image/jpeg")
                                      if isinstance(img, dict) else "image/jpeg"),
                        "prompt": prompt,
                    },
                    context={"config": config or {}},
                )
                if result.get("success"):
                    parts.append(f"=== Foto {idx}/{total} ===\n{result['result']}")
                else:
                    err = result.get("error", "unknown")
                    logger.warning(f"Image analysis failed (photo {idx}/{total}): {err}")
                    msg = f"=== Foto {idx}/{total} ===\n[Analisis gagal: {err}]"
                    parts.append(msg)
                    failed.append(msg)
            # A photo that failed is a failure of the request — reported
            # as-is, never silently dropped.
            if failed:
                raise AbilityError(self.name, "\n".join(failed),
                                   source=await self._source_label(config))
            return "\n\n".join(parts)

        # Single-image path (unchanged).
        result = await self.execute(
            params={
                "image_base64": input_data.get("base64", ""),
                "mime_type": input_data.get("mime_type", "image/jpeg"),
                "prompt": prompt,
            },
            context={"config": config or {}},
        )

        if result.get("success"):
            return result["result"]
        raise AbilityError(
            self.name, result.get("error") or "Image analysis returned no result",
            source=await self._source_label(config),
        )

    async def _source_label(self, config: Optional[dict]) -> str:
        """Label of the /vision model for error messages, e.g.
        "Vision API Together Qwen, Qwen/Qwen3.5-9B". Only read on failure;
        never raises."""
        try:
            cfg = config or await self._load_config_from_db()
            key = (cfg or {}).get("model_key", "")
            if not key:
                return ""
            entry, _ = await self._resolve_model_entry(key)
        except Exception:
            return ""
        if not entry:
            return key
        try:
            from ..llm.drivers import provider_for_entry
            from ..communication.errors import format_model_tag
            return format_model_tag(entry.get("label") or key,
                                    provider_for_entry(entry),
                                    entry.get("model_id") or "")
        except Exception:
            return entry.get("label") or key

    async def execute(self, params: dict, context: dict) -> dict:
        image_url = params.get("image_url", "")
        image_base64 = params.get("image_base64", "")
        prompt = params.get("prompt", "Describe this image in detail.")
        image_path = params.get("image_path", "")
        if _relay_on():  # v1.24.71: on the node; the server calls the vision model
            import base64 as _b64
            import mimetypes as _mt
            mime = params.get("mime_type", "")
            if image_path and not image_url and not image_base64:
                try:
                    image_base64 = _b64.b64encode(self.read_local_file(image_path)).decode("ascii")
                except ValueError as e:
                    return {"success": False, "error": str(e)}
                mime = mime or _mt.guess_type(image_path)[0] or "image/png"
            if not image_url and not image_base64:
                return {"success": False, "error": "Either image_url, image_base64 or image_path is required"}
            return await _relay_call("vision", {
                "image_url": image_url, "image_base64": image_base64,
                "mime_type": mime or "image/jpeg", "prompt": prompt})
        if image_path and not image_url and not image_base64:
            try:
                image_base64 = page_image_b64(
                    image_path, access_level=context.get("access_level"),
                    session_id=context.get("session_id"))
            except ValueError as e:
                return {"success": False, "error": str(e)}
            params = {**params, "mime_type": "image/png"}

        if not image_url and not image_base64:
            return {"success": False, "error": "Either image_url, image_base64 or image_path is required"}

        # Resolve image from URL if needed
        try:
            image_base64, mime_type = await self._resolve_image(
                image_url, image_base64, params.get("mime_type", "image/jpeg")
            )
        except Exception as e:
            return {"success": False, "error": str(e)}

        # Read config — owner decides provider, model, key
        config = context.get("config", {})
        if not config:
            config = await self._load_config_from_db()

        model_key = config.get("model_key", "")
        if not model_key:
            return {"success": False, "error": "Vision model not set. Choose one in /vision."}

        try:
            entry, api_key = await self._resolve_model_entry(model_key)
        except Exception as e:
            return {"success": False, "error": f"Could not read /models registry: {e}"}
        if not entry:
            return {"success": False, "error": f"Vision model '{model_key}' not found in /models. Choose one in /vision."}

        driver = entry.get("driver", "")
        model = entry.get("model_id", "")

        if driver == "vertex":
            return await self._call_vertex(
                image_base64, mime_type, prompt,
                model=model, api_key=api_key,
                region=entry.get("region", ""),
                project_id=entry.get("project_id", ""),
            )

        if driver == "ollama":
            return await self._call_ollama(
                image_base64, mime_type, prompt,
                model=model,
                base_url=entry.get("base_url") or "http://localhost:11434",
            )

        if driver == "openai_compat":
            if not api_key:
                return {"success": False, "error": "API key not configured for this model in /models"}
            base_url = (entry.get("base_url") or "").rstrip("/")
            if not base_url:
                return {"success": False, "error": "No base_url for this model in /models"}
            # Thinking OFF in /models (thinking_budget null or 0) is honoured
            # here too. Hybrid models such as Qwen3.5 on Together think by
            # default and can spend the whole max_tokens on reasoning, which
            # returns a message with no content at all.
            thinking_budget = (entry.get("params") or {}).get("thinking_budget")
            return await self._call_openai_compatible(
                image_base64, mime_type, prompt,
                api_key=api_key, model=model, base_url=base_url,
                disable_thinking=not thinking_budget,
            )

        # v1.23.99: every other driver (anthropic, codex, xai, google, ...):
        # the model reads the image through its own chat driver, so any
        # /models entry that can see images works in /vision.
        return await self._call_via_driver(image_base64, mime_type, prompt, entry=entry)

    async def _resolve_image(self, url: str, b64: str, default_mime: str) -> tuple[str, str]:
        if not url:
            return b64, default_mime

        from ..security import is_url_safe_async
        safe, reason = await is_url_safe_async(url)
        if not safe:
            raise ValueError(f"URL blocked: {reason}")

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url)
            if resp.status_code != 200:
                raise ValueError(f"HTTP {resp.status_code}")

            ct = resp.headers.get("content-type", "image/jpeg")
            if "png" in ct:
                mime = "image/png"
            elif "gif" in ct:
                mime = "image/gif"
            elif "webp" in ct:
                mime = "image/webp"
            else:
                mime = "image/jpeg"

            return base64.b64encode(resp.content).decode(), mime

    async def _call_vertex(
        self, b64: str, mime: str, prompt: str,
        model: str, api_key: str = "", region: str = "", project_id: str = "",
    ) -> dict:
        """Call Vertex AI Gemini vision API with the /models entry's settings."""
        if not api_key:
            return {"success": False, "error": "No Vertex API key for this model. Check its credential in /models."}
        if not region:
            return {"success": False, "error": "No Vertex region for this model in /models."}

        from ..llm.vertex import _vertex_endpoint
        try:
            url = f"{_vertex_endpoint(region, model, project_id)}:generateContent"
        except ValueError as e:
            return {"success": False, "error": str(e)}

        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    json={
                        "contents": [{"role": "user", "parts": [
                            {"text": prompt},
                            {"inlineData": {"mimeType": mime, "data": b64}},
                        ]}],
                        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 4096},
                    },
                )

                if resp.status_code != 200:
                    return {"success": False, "error": f"Vertex HTTP {resp.status_code}: {resp.text[:200]}"}

                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                return {"success": True, "result": text}

        except httpx.TimeoutException:
            return {"success": False, "error": "Vertex timeout"}
        except (KeyError, IndexError):
            return {"success": False, "error": "Unexpected Vertex response format"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _call_via_driver(self, b64: str, mime: str, prompt: str, entry: dict) -> dict:
        """v1.23.98/99: any /models entry in /vision (Claude, ChatGPT/Codex,
        Grok, Gemini, ...). The same driver as chat builds the request, with
        the auth the /models entry says (OAuth or API key)."""
        from ..llm.drivers import create_provider
        from ..llm.provider import ChatMessage
        label = entry.get("label") or entry.get("key") or "model"
        try:
            # v1.24.00: no pre-check on supports_vision. The image is sent;
            # if the model cannot read it, its own API error is shown.
            provider = await create_provider(entry)
            resp = await provider.chat(
                [ChatMessage(role="user", content=prompt,
                             metadata={"image": {"base64": b64, "mime_type": mime}})],
                model=entry.get("model_id") or None,
                temperature=0.4, max_tokens=8192, thinking_budget=0,
            )
        except Exception as e:
            return {"success": False, "error": f"{label}: {type(e).__name__}: {e}"}
        text = (resp.content or "").strip()
        if not text:
            return {"success": False, "error": f"{label} returned an empty answer (stop_reason={resp.stop_reason})"}
        return {"success": True, "result": text}

    async def _resolve_model_entry(self, model_key: str) -> tuple[dict | None, str]:
        """Look up model_key in the /models registry → (entry, api_key)."""
        from ..db.connection import get_connection
        import json as _json

        async with get_connection() as conn:
            row = await conn.fetchrow("SELECT value FROM config WHERE key = 'provider.models'")
            if not row:
                return None, ""
            models = _json.loads(row["value"]) if isinstance(row["value"], str) else row["value"]
            entry = next((m for m in (models or []) if m.get("key") == model_key), None)
            if not entry:
                return None, ""

            api_key = ""
            credential_key = entry.get("credential_key", "")
            if credential_key:
                key_row = await conn.fetchrow(
                    "SELECT value FROM config WHERE key = $1", credential_key
                )
                if key_row:
                    val = key_row["value"]
                    api_key = _json.loads(val) if isinstance(val, str) and val.startswith('"') else val
            return entry, api_key or ""

    async def _call_ollama(
        self, b64: str, mime: str, prompt: str,
        model: str, base_url: str,
    ) -> dict:
        """Call Ollama vision API (images field with base64 array)."""
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                resp = await client.post(
                    f"{base_url.rstrip('/')}/api/chat",
                    json={
                        "model": model,
                        "messages": [{
                            "role": "user",
                            "content": prompt,
                            "images": [b64],
                        }],
                        "stream": False,
                        "options": {"num_predict": 4096},
                    },
                )

                if resp.status_code != 200:
                    return {"success": False, "error": f"Ollama HTTP {resp.status_code}: {resp.text[:200]}"}

                text = resp.json().get("message", {}).get("content", "")
                if not text:
                    return {"success": False, "error": "Ollama returned empty response"}
                return {"success": True, "result": text}

        except httpx.TimeoutException:
            return {"success": False, "error": "Ollama timeout (120s) — model may be loading"}
        except httpx.ConnectError:
            return {"success": False, "error": f"Cannot connect to Ollama at {base_url}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _call_openai_compatible(
        self, b64: str, mime: str, prompt: str,
        api_key: str, model: str, base_url: str,
        disable_thinking: bool = False,
    ) -> dict:
        """Call any OpenAI-compatible vision API (Together, OpenAI, etc.)."""
        body: dict = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {
                        "url": f"data:{mime};base64,{b64}"
                    }},
                ],
            }],
            "max_tokens": 4096,
            "temperature": 0.4,
        }
        endpoint_key = (base_url, model)
        if disable_thinking and endpoint_key not in self._no_template_kwargs:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }
                resp = await client.post(
                    f"{base_url}/chat/completions", headers=headers, json=body,
                )
                if resp.status_code in (400, 422) and "chat_template_kwargs" in body:
                    # Maybe the endpoint does not accept the field: retry
                    # once without it. Remembered only when the plain request
                    # then succeeds - a 400 for this photo (too large, broken)
                    # must not switch thinking-off off for every later photo
                    # (review v1.23.38-77).
                    first = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    logger.info(
                        f"Vision endpoint {base_url} ({model}) answered {first[:120]} "
                        "with chat_template_kwargs; retrying without"
                    )
                    body.pop("chat_template_kwargs")
                    resp = await client.post(
                        f"{base_url}/chat/completions", headers=headers, json=body,
                    )
                    if resp.status_code == 200:
                        self._no_template_kwargs.add(endpoint_key)
                    else:
                        logger.info(f"Vision retry without chat_template_kwargs also failed; first error: {first}")

                if resp.status_code != 200:
                    return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text[:200]}"}

                data = resp.json()
                choice = (data.get("choices") or [None])[0]
                if not isinstance(choice, dict):
                    logger.warning(f"Vision response without choices: {str(data)[:300]}")
                    return {"success": False, "error": f"Vision model returned no choices: {str(data)[:200]}"}
                msg = choice.get("message") or {}
                text = msg.get("content")
                if text:
                    return {"success": True, "result": text}

                finish = choice.get("finish_reason")
                reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                logger.warning(
                    f"Vision answer empty: model={model} finish_reason={finish} "
                    f"message_keys={list(msg)} reasoning_chars={len(reasoning or '')} "
                    f"usage={data.get('usage')}"
                )
                if finish == "length" and reasoning:
                    return {"success": False, "error": (
                        "Vision model spent the whole token budget thinking and "
                        "gave no answer (finish_reason=length). Set Thinking OFF "
                        "for this model in /models."
                    )}
                return {"success": False, "error": (
                    f"Vision model returned an empty answer (finish_reason={finish})"
                )}

        except httpx.TimeoutException:
            return {"success": False, "error": "Timeout"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _load_config_from_db(self) -> dict:
        try:
            from ..db.connection import get_connection
            import json
            async with get_connection() as conn:
                row = await conn.fetchrow(
                    "SELECT config FROM abilities WHERE name = $1", "image_analysis"
                )
                if row and row["config"]:
                    return json.loads(row["config"]) if isinstance(row["config"], str) else row["config"]
        except Exception as e:
            logger.debug(f"Could not load config from DB: {e}")
        return {}

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "image_analysis",
                "description": "Analyze an image and describe its contents",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_url": {
                            "type": "string",
                            "description": "URL of the image to analyze",
                        },
                        "image_base64": {
                            "type": "string",
                            "description": "Base64-encoded image data",
                        },
                        "image_path": {
                            "type": "string",
                            "description": (
                                "A PDF page image saved by the pdf ability (in a node CLI "
                                "session: any image file on the user's machine) "
                                "(workspace/temp/pdfpages_*/page<N>.png); other paths are refused"
                            ),
                        },
                        "prompt": {
                            "type": "string",
                            "description": "Question or instruction about the image",
                            "default": "Describe this image in detail.",
                        },
                    },
                    "required": [],
                },
            },
        }

    def get_guide(self, enabled: bool, config: dict) -> str:
        model_key = config.get("model_key", "")
        if enabled and model_key:
            return (
                f"- Status: **ready** (model: {model_key})\n"
                "- Automatically analyzes images sent by users (ability-first)\n"
                "- Also callable: `image_analysis(image_url='...', prompt='...')`"
            )
        return (
            "- Status: **not ready**\n"
            "- Setup: owner picks a vision model (from /models) via /vision"
        )

    def get_required_config(self) -> list[str]:
        return []


def page_image_b64(path: str, access_level=None, session_id=None) -> str:
    """Base64 of a PDF page image the pdf ability saved (review v1.23.38-77:
    its notes pointed at a tool that did not exist). Only
    <workspace>/temp/pdfpages_*/page<N>.png, at most 20 MB.

    v1.23.93: the owner may read any page image; anyone else only those of
    their own session (folder pdfpages_s<session id>_...)."""
    import os
    import re as _re
    from .base import _get_workspace_root
    root = os.path.realpath(os.path.join(_get_workspace_root(), "temp"))
    real = os.path.realpath(os.path.expanduser(str(path)))
    rel = os.path.relpath(real, root)
    if (rel.startswith("..") or os.path.isabs(rel)
            or not _re.fullmatch(r"pdfpages_[^/]+/page\d+\.png", rel)):
        raise ValueError("image_path must be a PDF page image (workspace/temp/pdfpages_*/page<N>.png)")
    if access_level != "owner":
        sid = "".join(ch for ch in str(session_id or "") if ch.isdigit())
        if not sid or not rel.startswith(f"pdfpages_s{sid}_"):
            raise ValueError("this page image belongs to another conversation")
    if not os.path.isfile(real):
        raise ValueError(f"page image not found: {os.path.basename(real)}")
    if os.path.getsize(real) > 20 * 1024 * 1024:
        raise ValueError("page image larger than 20 MB")
    with open(real, "rb") as f:
        return base64.b64encode(f.read()).decode()
