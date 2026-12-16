"""Image Generation Ability — generate images with a model from /models.

Config: {"model_key": "<key of a /models entry>"}  (set via /imagegen)
The entry decides the provider:
  driver vertex                         → Vertex AI (Gemini image / Imagen)
  driver openai_compat, api.openai.com  → OpenAI Image API
  driver openai_compat, together        → Together AI images
  v1.24.01, any other entry (no pre-block; the model's own error is shown):
  driver openai_compat (other) / others → {base_url}/images/generations
  driver xai                            → api.x.ai /images/generations (OAuth)
  driver codex                          → Responses API, image_generation tool
  driver google_cca                     → Gemini API generateContent (IMAGE)
  anything else (Claude, Ollama, ...)   → asked through chat; text = error
  v1.24.02: chat models are asked for SVG; an <svg> answer is
  rendered to PNG with headless Chromium (Playwright)
API key comes from the entry's credential_key.

Output size (v1.23.51): optional `size` preset, default "square" (1024x1024).
Presets keep roughly 1 megapixel and use multiples of 8, as the Together
image API asks. Only the Together path honours non-square presets for now;
Vertex and OpenAI keep their square output and say so in the result.
"""

import base64
import logging
import os
import re
import time
import httpx

from .base import Ability
from ._relay import available as _relay_on, call as _relay_call

logger = logging.getLogger("syne.abilities.image_gen")

DEFAULT_SIZE = "square"
# name -> (width, height). Ratios: photo 2:3 / 3:2 (camera, standard print),
# phone 3:4 / 4:3 (phone camera), instagram 4:5 / 5:4, story 768x1344 /
# 1344x768 (Together docs' portrait/landscape example, close to 9:16).
SIZE_PRESETS = {
    "square": (1024, 1024),
    "photo_portrait": (832, 1248),
    "photo_landscape": (1248, 832),
    "phone_portrait": (864, 1152),
    "phone_landscape": (1152, 864),
    "instagram_portrait": (896, 1120),
    "instagram_landscape": (1120, 896),
    "story_portrait": (768, 1344),
    "story_landscape": (1344, 768),
}


def resolve_size(name) -> tuple[str, int, int]:
    """Preset name -> (name, width, height); unknown or empty -> default."""
    key = str(name or "").strip().lower()
    if key not in SIZE_PRESETS:
        key = DEFAULT_SIZE
    w, h = SIZE_PRESETS[key]
    return key, w, h


# ── v1.24.02: SVG from chat-only models (Claude, Ollama, ...) ──────────────
# v1.24.04: only what is needed to get an SVG back. No style or detail
# instructions: the image follows the user's prompt and nothing else.
SVG_PROMPT = "Reply with only SVG code (<svg>...</svg>) for this image:\n\n{prompt}"
SVG_RENDER_WIDTH = 1024
_SVG_RE = re.compile(r"<svg\b.*?</svg\s*>", re.IGNORECASE | re.DOTALL)


def extract_svg(text: str) -> str:
    """First complete <svg>...</svg> in a model answer ('' if none)."""
    m = _SVG_RE.search(text or "")
    return m.group(0) if m else ""


async def render_svg_png(svg: str, width: int = SVG_RENDER_WIDTH) -> bytes:
    """SVG -> PNG with headless Chromium (Playwright, as website_screenshot).
    JavaScript off and every network request aborted: the SVG comes from a
    model and must not fetch anything."""
    from playwright.async_api import async_playwright
    html = (
        "<!doctype html><html><head><style>"
        "html,body{margin:0;padding:0;background:#fff}"
        f"svg{{display:block;width:{width}px;height:auto}}"
        "</style></head><body>" + svg + "</body></html>"
    )
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=["--no-sandbox"])
        try:
            page = await browser.new_page(
                java_script_enabled=False,
                viewport={"width": width, "height": width},
            )
            await page.route("**/*", lambda route: route.abort())
            await page.set_content(html, wait_until="load", timeout=30000)
            el = await page.query_selector("svg")
            if el is None:
                raise ValueError("no <svg> element after parsing")
            box = await el.bounding_box()
            if not box or box["width"] < 1 or box["height"] < 1:
                raise ValueError("SVG has no visible size")
            return await el.screenshot(type="png")
        finally:
            await browser.close()


def parse_codex_image_sse(raw: str) -> tuple[str, str, str]:
    """v1.24.01: Responses SSE stream -> (image base64, answer text, error)."""
    import json as _json
    b64, text, err = "", "", ""
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        try:
            ev = _json.loads(line[5:].strip())
        except ValueError:
            continue
        t = ev.get("type", "")
        if t == "response.output_item.done":
            item = ev.get("item") or {}
            if item.get("type") == "image_generation_call" and item.get("result"):
                b64 = item["result"]
        elif t == "response.output_text.delta":
            text += ev.get("delta", "")
        elif t in ("error", "response.failed"):
            e = ev.get("error") or (ev.get("response") or {}).get("error") or {}
            err = (e.get("message") if isinstance(e, dict) else str(e)) or ev.get("message", "") or t
    return b64, text, err


class ImageGenAbility(Ability):
    """Generate images from text prompts using configurable providers."""

    name = "image_gen"
    needs_relay = True  # the model call goes through the server (v1.24.71)
    description = "Generate images from text descriptions using AI"
    version = "2.2"
    # 0o440: owner + family may use it; public may not (paid API).
    permission = 0o440
    # v1.24.03: Claude writing a detailed SVG (and ChatGPT image_generation)
    # can take longer than the registry default of 120s.
    execute_timeout = 300

    async def execute(self, params: dict, context: dict) -> dict:
        if _relay_on():  # v1.24.71: on the node; the server makes the image
            r = await _relay_call("image_gen", {k: params.get(k) for k in ("prompt", "style", "size")})
            if not r.get("success"):
                return r
            try:
                image_bytes = base64.b64decode(r.get("image_base64") or "", validate=True)
            except ValueError as e:
                return {"success": False, "error": f"bad image from the server: {e}"}
            result = r.get("result", "")
        else:
            r = await self.generate(params, context)
            if not r.get("success"):
                return r
            image_bytes, result = r["bytes"], r["result"]

        # Save to the output folder (the CLI folder on a node)
        session_id = context.get("session_id", int(time.time()))
        outdir = self.get_output_dir()
        filepath = os.path.join(outdir, f"syne_image_{session_id}_{int(time.time())}.png")
        with open(filepath, "wb") as f:
            f.write(image_bytes)
        return {"success": True, "result": result, "media": filepath}

    async def generate(self, params: dict, context: dict) -> dict:
        """Make the image in memory: {"success", "bytes", "result"} or an
        error dict. Nothing is written here (v1.24.71)."""
        prompt = params.get("prompt", "")
        if not prompt:
            return {"success": False, "error": "Prompt is required"}

        style = params.get("style", "")
        if style:
            prompt = f"{prompt}, {style} style"

        raw_size = params.get("size", "")
        size_name, width, height = resolve_size(raw_size)
        size_note = ""
        if raw_size and str(raw_size).strip().lower() != size_name:
            size_note = f" (unknown size '{raw_size}', used {size_name} {width}x{height})"

        config = context.get("config", {})
        if not config:
            config = await self._load_config_from_db()

        model_key = config.get("model_key", "")
        if not model_key:
            return {"success": False, "error": "Image generation model not set. Choose one in /imagegen."}

        try:
            entry, api_key = await self._resolve_model_entry(model_key)
        except Exception as e:
            return {"success": False, "error": f"Could not read /models registry: {e}"}
        if not entry:
            return {"success": False, "error": f"Image generation model '{model_key}' not found in /models. Choose one in /imagegen."}

        driver = entry.get("driver", "")
        model = entry.get("model_id", "")
        base_url = (entry.get("base_url") or "").lower()

        if driver == "vertex":
            image_bytes = await self._gen_vertex(
                prompt, model=model, api_key=api_key,
                region=entry.get("region", ""),
                project_id=entry.get("project_id", ""),
            )
            if size_name != DEFAULT_SIZE:
                size_note = f" (size {size_name} not supported for this provider yet, made 1024x1024)"
        elif driver == "openai_compat" and "api.openai.com" in base_url:
            if not api_key:
                return {"success": False, "error": "OpenAI API key not configured for this model in /models"}
            image_bytes = await self._gen_openai(prompt, api_key=api_key, model=model)
            if size_name != DEFAULT_SIZE:
                size_note = f" (size {size_name} not supported for this provider yet, made 1024x1024)"
        elif driver == "openai_compat" and "together" in base_url:
            if not api_key:
                return {"success": False, "error": "Together AI API key not configured for this model in /models"}
            image_bytes = await self._gen_together(
                prompt, api_key=api_key, model=model, width=width, height=height,
            )
        else:
            # v1.24.01: no pre-block; every other entry is tried.
            image_bytes = await self._gen_via_driver(prompt, entry, api_key)
            if size_name != DEFAULT_SIZE:
                size_note = f" (size {size_name} not supported for this provider yet, made the default size)"

        if isinstance(image_bytes, dict):
            return image_bytes  # error dict
        return {"success": True, "bytes": image_bytes,
                "result": f"Generated image for: {prompt}{size_note}"}

    async def _gen_vertex(self, prompt: str, model: str, api_key: str = "", region: str = "", project_id: str = "") -> bytes | dict:
        """Generate image via Vertex AI.

        Two different APIs live behind the same provider:
          - Imagen models  → `:predict`         (instances / bytesBase64Encoded)
          - Gemini models  → `:generateContent` (contents / inlineData)
        They are not interchangeable, so dispatch on the model family.
        """
        if not api_key:
            return {"success": False, "error": "No Vertex API key for this model. Check its credential in /models."}
        if not region:
            return {"success": False, "error": "No Vertex region for this model in /models."}

        # Chat models in the registry may use the global endpoint (needs the
        # project ID), so build URLs the same way the Vertex driver does.
        from ..llm.vertex import _vertex_endpoint
        try:
            base = _vertex_endpoint(region, model, project_id)
        except ValueError as e:
            return {"success": False, "error": str(e)}

        if model.startswith("gemini-"):
            return await self._gen_vertex_gemini(prompt, base, api_key)

        url = f"{base}:predict"

        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    json={
                        "instances": [{"prompt": prompt}],
                        "parameters": {"sampleCount": 1, "aspectRatio": "1:1"},
                    },
                )

                if resp.status_code != 200:
                    return {"success": False, "error": f"Vertex HTTP {resp.status_code}: {resp.text[:200]}"}

                data = resp.json()
                predictions = data.get("predictions", [])
                if not predictions:
                    return {"success": False, "error": "Vertex returned no predictions"}

                b64 = predictions[0].get("bytesBase64Encoded", "")
                if not b64:
                    return {"success": False, "error": "No image data in Vertex response"}

                return base64.b64decode(b64)

        except httpx.TimeoutException:
            return {"success": False, "error": "Vertex timeout (60s)"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _gen_vertex_gemini(self, prompt: str, base: str, api_key: str, who: str = "Vertex") -> bytes | dict:
        """Generate image via Vertex AI Gemini image models (`:generateContent`).

        Response shape:
          candidates[0].content.parts[*].inlineData.data  → base64 image
        Text parts may be interleaved, so scan parts for the first inlineData.
        """
        url = f"{base}:generateContent"

        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    json={
                        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generationConfig": {"responseModalities": ["IMAGE"]},
                    },
                )

                if resp.status_code != 200:
                    return {"success": False, "error": f"{who} HTTP {resp.status_code}: {resp.text[:200]}"}

                data = resp.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    # Prompt blocked by safety filters returns no candidates.
                    feedback = data.get("promptFeedback", {})
                    reason = feedback.get("blockReason", "no candidates returned")
                    return {"success": False, "error": f"{who} returned no image ({reason})"}

                parts = candidates[0].get("content", {}).get("parts", [])
                for part in parts:
                    b64 = part.get("inlineData", {}).get("data", "")
                    if b64:
                        return base64.b64decode(b64)

                finish = candidates[0].get("finishReason", "")
                return {
                    "success": False,
                    "error": f"No image data in {who} response (finishReason: {finish or 'unknown'})",
                }

        except httpx.TimeoutException:
            return {"success": False, "error": f"{who} timeout (60s)"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _gen_together(
        self, prompt: str, api_key: str, model: str,
        width: int = 1024, height: int = 1024,
    ) -> bytes | dict:
        """Generate image via Together AI."""
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(
                    "https://api.together.xyz/v1/images/generations",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model,
                        "prompt": prompt,
                        "n": 1,
                        "width": width,
                        "height": height,
                    },
                )

                if resp.status_code != 200:
                    return {"success": False, "error": f"Together HTTP {resp.status_code}: {resp.text[:200]}"}

                data = resp.json()
                image_data = data.get("data", [{}])[0]

                if "b64_json" in image_data:
                    return base64.b64decode(image_data["b64_json"])
                elif "url" in image_data:
                    from ..security import is_url_safe_async
                    safe, reason = await is_url_safe_async(image_data["url"])
                    if not safe:
                        return {"success": False, "error": f"Image URL blocked: {reason}"}
                    img_resp = await client.get(image_data["url"])
                    if img_resp.status_code != 200:
                        return {"success": False, "error": "Failed to download generated image"}
                    return img_resp.content
                else:
                    return {"success": False, "error": "No image data in response"}

        except httpx.TimeoutException:
            return {"success": False, "error": "Together timeout (60s)"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _gen_openai(self, prompt: str, api_key: str, model: str) -> bytes | dict:
        """Generate image via the OpenAI Image API (gpt-image models)."""
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/images/generations",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "prompt": prompt,
                        "n": 1,
                        "size": "1024x1024",
                        # gpt-image models always return b64_json; only the
                        # retired DALL-E models took response_format.
                        **({"response_format": "b64_json"} if model.startswith("dall-e") else {}),
                    },
                )

                if resp.status_code != 200:
                    return {"success": False, "error": f"OpenAI HTTP {resp.status_code}: {resp.text[:200]}"}

                data = resp.json()
                b64 = data.get("data", [{}])[0].get("b64_json", "")
                if not b64:
                    return {"success": False, "error": "No image data in OpenAI response"}

                return base64.b64decode(b64)

        except httpx.TimeoutException:
            return {"success": False, "error": "OpenAI timeout (60s)"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ── v1.24.01: any /models entry in /imagegen ──────────────────────────
    # No pre-block. Each entry is tried the way its provider generates
    # images; if the model cannot, its own error (or text answer) is shown.

    async def _gen_via_driver(self, prompt: str, entry: dict, api_key: str) -> bytes | dict:
        driver = entry.get("driver", "")
        model = entry.get("model_id", "")
        label = entry.get("label") or entry.get("key") or "model"
        try:
            if driver in ("openai_compat", "others"):
                base = (entry.get("base_url") or "").rstrip("/")
                if not base:
                    return {"success": False, "error": f"{label}: no base_url in /models"}
                return await self._gen_openai_compat(prompt, base, api_key, model, label)
            if driver == "google_cca":
                from ..llm.google import _GEMINI_API
                base = (entry.get("base_url") or _GEMINI_API).rstrip("/")
                return await self._gen_vertex_gemini(prompt, f"{base}/models/{model}", api_key, who=label)
            from ..llm.drivers import create_provider
            provider = await create_provider(entry)
            # v1.24.05: xAI Grok OAuth goes the same way as ChatGPT: the chat
            # model with the image_generation tool on the Responses API.
            if driver in ("codex", "xai"):
                return await self._gen_codex(prompt, provider, model, label)
            return await self._gen_chat(prompt, provider, model, label)
        except Exception as e:
            return {"success": False, "error": f"{label}: {type(e).__name__}: {e}"}

    async def _gen_openai_compat(self, prompt: str, base: str, api_key: str, model: str, label: str) -> bytes | dict:
        """OpenAI-compatible POST {base}/images/generations (xAI Grok Imagine,
        OpenRouter, Groq, ...). Accepts b64_json or a URL in the answer."""
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                resp = await client.post(
                    f"{base}/images/generations",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": model, "prompt": prompt, "n": 1},
                )
                if resp.status_code != 200:
                    return {"success": False, "error": f"{label} HTTP {resp.status_code}: {resp.text[:300]}"}
                item = (resp.json().get("data") or [{}])[0]
                if item.get("b64_json"):
                    return base64.b64decode(item["b64_json"])
                if item.get("url"):
                    from ..security import is_url_safe_async
                    safe, reason = await is_url_safe_async(item["url"])
                    if not safe:
                        return {"success": False, "error": f"Image URL blocked: {reason}"}
                    img = await client.get(item["url"])
                    if img.status_code != 200:
                        return {"success": False, "error": f"{label}: failed to download the image (HTTP {img.status_code})"}
                    return img.content
                return {"success": False, "error": f"{label}: no image data in the answer"}
        except httpx.TimeoutException:
            return {"success": False, "error": f"{label} timeout (120s)"}

    async def _gen_codex(self, prompt: str, provider, model: str, label: str) -> bytes | dict:
        """ChatGPT/Codex and xAI Grok OAuth: Responses API with the
        image_generation tool (both stream the same SSE events)."""
        body = {
            "model": model or provider.chat_model,
            "instructions": "Generate the image the user describes with the image_generation tool.",
            "input": [{"role": "user", "content": prompt}],
            "tools": [{"type": "image_generation"}],
            "stream": True,
            "store": False,
        }
        url = f"{provider.base_url}{provider._responses_path}"
        headers = provider._get_headers()
        raw = ""
        try:
            async with httpx.AsyncClient(timeout=180) as client:
                async with client.stream("POST", url, json=body, headers=headers) as resp:
                    async for chunk in resp.aiter_text():
                        raw += chunk
                    if resp.status_code >= 400:
                        return {"success": False, "error": f"{label} HTTP {resp.status_code}: {raw[:300]}"}
        except httpx.TimeoutException:
            return {"success": False, "error": f"{label} timeout (180s)"}
        b64, text, err = parse_codex_image_sse(raw)
        if b64:
            return base64.b64decode(b64)
        if err:
            return {"success": False, "error": f"{label}: {err}"}
        return {"success": False, "error": f"{label} returned no image" + (f": {text[:300]}" if text else "")}

    async def _gen_chat(self, prompt: str, provider, model: str, label: str) -> bytes | dict:
        """Drivers without an image API (Claude, Ollama, ...).

        v1.24.02: the model is asked to draw the image as SVG. An <svg> in the
        answer is rendered to PNG (headless Chromium); any other answer is
        shown as the error."""
        from ..llm.provider import ChatMessage
        resp = await provider.chat(
            [ChatMessage(role="user", content=SVG_PROMPT.format(prompt=prompt))],
            model=model or None, max_tokens=16000, thinking_budget=0,
        )
        text = (resp.content or "").strip()
        svg = extract_svg(text)
        if svg:
            try:
                return await render_svg_png(svg)
            except Exception as e:
                return {"success": False, "error": f"{label} drew SVG, but rendering failed: {type(e).__name__}: {e}"}
        return {"success": False, "error": f"{label} returned no image" + (f": {text[:300]}" if text else "")}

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

    async def _load_config_from_db(self) -> dict:
        try:
            from ..db.connection import get_connection
            import json
            async with get_connection() as conn:
                row = await conn.fetchrow(
                    "SELECT config FROM abilities WHERE name = $1", "image_gen"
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
                "name": "image_gen",
                "description": "Generate an image from a text description",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": (
                                "The user's image request copied exactly as the user wrote it: "
                                "same words, same language. Do not translate, rephrase, "
                                "expand or add details."
                            ),
                        },
                        "style": {
                            "type": "string",
                            "enum": ["realistic", "artistic", "anime", "sketch", "photographic"],
                            "description": "Only when the user explicitly asks for one of these styles.",
                        },
                        "size": {
                            "type": "string",
                            "enum": list(SIZE_PRESETS),
                            "description": (
                                "Output size preset (optional, default square 1024x1024). "
                                "Use only when the user asks for a shape: photo_* = 2:3/3:2 "
                                "(plain 'portrait foto' -> photo_portrait 832x1248), "
                                "phone_* = 3:4/4:3, instagram_* = 4:5/5:4, "
                                "story_* = 768x1344/1344x768 (story, reels, wallpaper)."
                            ),
                        },
                    },
                    "required": ["prompt"],
                },
            },
        }

    def get_guide(self, enabled: bool, config: dict) -> str:
        model_key = config.get("model_key", "")
        if enabled and model_key:
            return (
                f"- Status: **ready** (model: {model_key})\n"
                "- Use: `image_gen(prompt='...')` to generate images\n"
                "- Size: default square 1024x1024; on request pass `size=` "
                "(photo_portrait 832x1248 for a plain 'portrait', photo_landscape, "
                "phone_*, instagram_*, story_*). Non-square sizes work on Together models only."
            )
        return (
            "- Status: **not ready**\n"
            "- Setup: owner picks an image model (from /models) via /imagegen"
        )

    def get_required_config(self) -> list[str]:
        return []
