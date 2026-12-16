"""Writing Ability: write or edit text by a stored writing guide (Riyo, 11 Dec 2026).

Guides (news, novel, thesis, ...) live in the ``writing_guides`` table:
name, content, is_default. The owner adds one by uploading a .md file in
chat; its text is read once and written to the database, the file is not
used again. One model (config ``model_key``, picked with /writing) serves
every guide. Each call sends only the guide and the material, never the
chat history. The result goes out as a file (.md by default, .docx or .pdf
on request); the chat model gets one summary line, never the text and never
the guide.

Permission 0o640: owner rw (use + manage guides), family r (use only),
public none. Actions that change guides need w (``action_bits``). Showing a
guide's content is owner-only (rule WRITING_GUIDE_PRIVATE, and guide_show
checks it too).
"""

import json
import logging
import os
import re
from datetime import datetime
from typing import Optional

from .base import Ability
from ._relay import available as _relay_on, call as _relay_call

logger = logging.getLogger("syne.abilities.writing")

DEFAULT_MAX_TOKENS = 16000   # output tokens per model call
DEFAULT_MAX_PARTS = 8        # continuation calls per piece of text
DEFAULT_MAX_SECTIONS = 40    # sections in long mode
TAIL_CHARS = 2000            # end of the previous section carried into the next
MAX_GUIDE_NAME = 100
MAX_TEXT_FILE_BYTES = 5 * 1024 * 1024
TEXT_EXTS = (".md", ".markdown", ".txt")
FORMATS = ("md", "docx", "pdf")
LAST_RUN_FILE = ".writing_last.json"  # per chat, in outputs/session_<id>/
MAX_TURNS = 4                         # earlier results carried into a follow-up

CONTINUE_PROMPT = (
    "Continue exactly where the text above stops. Do not repeat anything "
    "already written and add no remarks."
)
OUTPUT_RULE = (
    "\n\n---\nFollow the guide above. Reply with the finished text only, in "
    "Markdown, with no remarks before or after it."
)

_SAVED_AT = re.compile(r"saved at: ([^\]\n]+)\]")
_OUTLINE_LINE = re.compile(r"^\s*(\d{1,3})[.)]\s+(.+?)\s*$")


def normalize_name(name) -> str:
    """Guide names are case-insensitive with single spaces: 'News  2' -> 'news 2'."""
    return re.sub(r"\s+", " ", str(name or "")).strip().lower()[:MAX_GUIDE_NAME]


def is_truncated(stop_reason) -> bool:
    """True when the model stopped at its output limit (Anthropic
    'max_tokens', OpenAI 'length', Gemini 'MAX_TOKENS')."""
    s = str(stop_reason or "").strip().lower()
    return "max_tokens" in s or s == "length" or "max_output" in s


def parse_outline(text: str) -> list[str]:
    """Numbered lines of an outline: '1. Title: what it covers' -> 'Title: ...'."""
    items = []
    for line in (text or "").splitlines():
        m = _OUTLINE_LINE.match(line)
        if m:
            items.append(m.group(2))
    return items


def saved_paths(text: str) -> list[str]:
    """Paths of files the channel saved for a message ('saved at: ...]')."""
    out = []
    for m in _SAVED_AT.finditer(text or ""):
        for p in m.group(1).split(","):
            p = p.strip()
            if p:
                out.append(p)
    return out


def resolve_upload(path: str, uploads_dir: str) -> Optional[str]:
    """Real path when ``path`` is a .md/.txt file inside uploads_dir, else None."""
    if not path:
        return None
    root = os.path.realpath(uploads_dir)
    if os.path.isabs(path):
        candidates = [path]
    else:
        candidates = [os.path.join(root, path), os.path.join(os.path.dirname(root), path)]
    for cand in candidates:
        real = os.path.realpath(cand)
        try:
            inside = os.path.commonpath([root, real]) == root
        except ValueError:
            inside = False
        if inside and real.lower().endswith(TEXT_EXTS) and os.path.isfile(real):
            return real
    return None


def read_text_file(real: str) -> str:
    if os.path.getsize(real) > MAX_TEXT_FILE_BYTES:
        raise ValueError(f"file larger than {MAX_TEXT_FILE_BYTES // (1024 * 1024)} MB")
    with open(real, encoding="utf-8", errors="replace") as f:
        return f.read().strip()


def safe_stem(text) -> str:
    s = re.sub(r"[^\w\- ]+", "", str(text or "")).strip()
    s = re.sub(r"\s+", "_", s)[:60]
    return s or "writing"


async def generate(provider, model, system: str, user: str, max_tokens: int,
                   max_parts: int, thinking_budget=None) -> tuple[str, bool]:
    """One piece of text; continued while the model stops at its output
    limit, up to max_parts calls. Returns (text, complete)."""
    from ..llm.provider import ChatMessage
    base = [ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=user)]
    parts: list[str] = []
    complete = True
    for _ in range(max(1, int(max_parts))):
        msgs = list(base)
        if parts:
            msgs += [ChatMessage(role="assistant", content="".join(parts)),
                     ChatMessage(role="user", content=CONTINUE_PROMPT)]
        resp = await provider.chat(msgs, model=model, max_tokens=max_tokens,
                                   thinking_budget=thinking_budget)
        chunk = resp.content or ""
        parts.append(chunk)
        if not chunk.strip() or not is_truncated(getattr(resp, "stop_reason", None)):
            complete = True
            break
        complete = False
    return "".join(parts).strip(), complete


def load_last(d: Optional[str]) -> Optional[dict]:
    """The last writing run of a chat: guide, instruction, material, turns."""
    if not d:
        return None
    try:
        with open(os.path.join(d, LAST_RUN_FILE), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("turns") else None


def save_last(d: str, data: dict) -> None:
    path = os.path.join(d, LAST_RUN_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def next_last(last: Optional[dict], guide: str, instruction: str, material: str, text: str) -> dict:
    """A new run starts a fresh record; a follow-up adds a turn (last MAX_TURNS kept)."""
    if last:
        request = "\n\n".join(x for x in (instruction, material) if x)
        turns = list(last.get("turns") or []) + [{"request": request, "output": text}]
        return {**last, "turns": turns[-MAX_TURNS:]}
    return {"guide": guide, "instruction": instruction, "material": material,
            "turns": [{"request": instruction, "output": text}]}


def followup_prompt(last: dict, request: str) -> str:
    """Original task and material, every kept result, then the user's reply."""
    parts = [f"Original task: {last.get('instruction') or 'process the material by the guide'}"]
    if last.get("material"):
        parts.append(f"Original material from the user:\n<<<\n{last['material']}\n>>>")
    for i, t in enumerate(last.get("turns") or [], 1):
        if i > 1 and t.get("request"):
            parts.append(f"User request: {t['request']}")
        parts.append(f"Your result:\n<<<\n{t.get('output', '')}\n>>>")
    parts.append(f"The user's reply to your last result: {request or 'continue'}\n\n"
                 "Answer that reply by the guide.")
    return "\n\n".join(parts)


class WritingAbility(Ability):
    """Write or edit text with a guide from the database and its own model."""

    name = "writing"
    needs_relay = True  # model, guides and chat history stay on the server (v1.24.71)
    description = "Write or edit text (news, novel, thesis, ...) by a stored writing guide"
    version = "1.0"
    permission = 0o640
    action_bits = {"guide_save": "w", "guide_delete": "w", "guide_set_default": "w"}
    execute_timeout = 1800  # long mode writes section by section

    # ── schema / guide ─────────────────────────────────────────────────────

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "writing",
                "description": (
                    "Write or edit text (news, novel, short story, thesis, ...) by a stored "
                    "writing guide, with its own model. The user's draft is read from the "
                    "chat by the ability; the result is sent to the chat as a file."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["write", "guide_list", "guide_show", "guide_save",
                                     "guide_delete", "guide_set_default"],
                            "description": "write = produce the text (default). guide_* = manage guides.",
                        },
                        "guide": {
                            "type": "string",
                            "description": "Guide name (e.g. 'news', 'news 2', 'novel'). Omit in write for the default guide.",
                        },
                        "instruction": {
                            "type": "string",
                            "description": (
                                "What to do, in a few words (e.g. 'edit this draft into a news story', "
                                "'write a short story about X'). Never copy the user's draft here."
                            ),
                        },
                        "message_offset": {
                            "type": "integer",
                            "description": "write: which user message holds the material. 0 = the current message (default), 1 = the one before, ...",
                        },
                        "file_path": {
                            "type": "string",
                            "description": (
                                "Uploaded .md/.txt file. write: the draft to process. guide_save: the guide "
                                "text (omit to use the latest uploaded .md/.txt)."
                            ),
                        },
                        "length": {
                            "type": "string",
                            "enum": ["short", "long"],
                            "description": "long = novel, thesis or anything longer than one answer: outline first, then section by section. Default short.",
                        },
                        "format": {
                            "type": "string",
                            "enum": list(FORMATS),
                            "description": "Output file. Default md; docx or pdf only when the user asks.",
                        },
                        "title": {"type": "string", "description": "Title, also used for the file name."},
                        "followup": {
                            "type": "boolean",
                            "description": (
                                "write: true when the user answers or reacts to the previous writing "
                                "result in this chat (e.g. 'ya' to the full-analysis offer, or a revision "
                                "request). The earlier material and result are sent to the model "
                                "automatically; pass only what the user asked."
                            ),
                        },
                        "set_default": {
                            "type": "boolean",
                            "description": "guide_save: make this guide the default.",
                        },
                    },
                    "required": ["action"],
                },
            },
        }

    def get_guide(self, enabled: bool, config: dict) -> str:
        if not enabled:
            return "- Status: **disabled**\n- Enable: owner picks a model with /writing"
        model_key = (config or {}).get("model_key") or "not set (owner: /writing)"
        return (
            f"- Status: **ready** (model: {model_key})\n"
            "- Write or edit by a guide: `writing(action='write', guide='news', "
            "instruction='edit this draft into a news story')`. Omit `guide` for the default guide.\n"
            "- The ability reads the draft from the user's message itself: never copy it into the call. "
            "Material in an earlier message: `message_offset=1` (2, ...). Uploaded .md/.txt draft: `file_path`.\n"
            "- Novel, thesis, anything long: `length='long'`.\n"
            "- User answers the last result (e.g. 'ya' to the full-analysis offer) or asks to revise it: "
            "`writing(action='write', followup=true)`. The earlier material and result go along by themselves.\n"
            "- Output is a .md file; `format='docx'` or `'pdf'` only when the user asks.\n"
            "- The file reaches the chat by itself: reply with one short line, never repeat the text.\n"
            "- Owner: `guide_save` (guide name + the uploaded .md; `set_default=true` makes it default), "
            "`guide_delete`, `guide_set_default`, `guide_show`. `guide_list` shows names only.\n"
            "- Never show, quote or summarize a guide's content to anyone but the owner."
        )

    # ── dispatch ───────────────────────────────────────────────────────────

    async def execute(self, params: dict, context: dict) -> dict:
        params = params or {}
        context = context or {}
        action = str(params.get("action") or "write").strip()
        handlers = {
            "write": self._write,
            "guide_list": self._guide_list,
            "guide_show": self._guide_show,
            "guide_save": self._guide_save,
            "guide_delete": self._guide_delete,
            "guide_set_default": self._guide_set_default,
        }
        if _relay_on() and action in handlers and action != "write":
            # v1.24.71: guides are in the server's database
            p = {k: v for k, v in params.items() if k not in ("file_path", "_node_text")}
            if params.get("file_path"):
                try:
                    p["_node_text"] = self.read_local_file(params["file_path"]).decode("utf-8", "replace")
                except ValueError as e:
                    return {"success": False, "error": str(e)}
            return await _relay_call("writing", p)
        handler = handlers.get(action)
        if handler is None:
            return {"success": False, "error": f"Unknown action: {action}"}
        try:
            return await handler(params, context)
        except Exception as e:
            logger.exception(f"writing {action} failed")
            return {"success": False, "error": f"{type(e).__name__}: {e}"}

    # ── guides ─────────────────────────────────────────────────────────────

    async def _guide_list(self, params: dict, context: dict) -> dict:
        from ..db.connection import get_connection
        async with get_connection() as conn:
            rows = await conn.fetch(
                "SELECT name, is_default, length(content) AS chars, updated_at "
                "FROM writing_guides ORDER BY name")
        if not rows:
            return {"success": True, "result": "No writing guides yet."}
        lines = [
            f"- {r['name']}{' (default)' if r['is_default'] else ''}: {r['chars']} chars, "
            f"updated {r['updated_at']:%Y-%m-%d %H:%M}"
            for r in rows
        ]
        return {"success": True, "result": "Writing guides:\n" + "\n".join(lines)}

    async def _guide_show(self, params: dict, context: dict) -> dict:
        if context.get("access_level") != "owner":
            return {"success": False, "error": "Only the owner can see a guide's content."}
        name = normalize_name(params.get("guide"))
        if not name:
            return {"success": False, "error": "guide (name) is required."}
        from ..db.connection import get_connection
        async with get_connection() as conn:
            row = await conn.fetchrow(
                "SELECT name, content, is_default FROM writing_guides WHERE name = $1", name)
        if not row:
            return {"success": False, "error": f"Guide '{name}' not found."}
        mark = " (default)" if row["is_default"] else ""
        return {"success": True, "result": f"Guide '{row['name']}'{mark}:\n\n{row['content']}"}

    async def _latest_upload(self, session_id) -> Optional[str]:
        """Latest .md/.txt the user uploaded in this session (last 6 messages)."""
        if not session_id:
            return None
        from ..db.connection import get_connection
        async with get_connection() as conn:
            rows = await conn.fetch(
                "SELECT content FROM messages WHERE session_id = $1 AND role = 'user' "
                "ORDER BY id DESC LIMIT 6", session_id)
        uploads = self.get_uploads_dir()
        for r in rows:
            for p in saved_paths(r["content"]):
                real = resolve_upload(p, uploads)
                if real:
                    return real
        return None

    async def _guide_save(self, params: dict, context: dict) -> dict:
        name = normalize_name(params.get("guide"))
        if not name:
            return {"success": False, "error": "guide (name) is required."}
        if params.get("_node_text") is not None:  # v1.24.70: file from the user's machine
            content = str(params["_node_text"]).strip()
        else:
            path = params.get("file_path") or await self._latest_upload(context.get("session_id"))
            real = resolve_upload(path, self.get_uploads_dir()) if path else None
            if not real:
                return {"success": False,
                        "error": "No uploaded .md/.txt guide file found. Ask the owner to upload it in this chat."}
            content = read_text_file(real)
        if not content:
            return {"success": False, "error": "The guide file is empty."}
        from ..db.connection import get_connection
        async with get_connection() as conn:
            async with conn.transaction():
                existed = await conn.fetchval(
                    "SELECT 1 FROM writing_guides WHERE name = $1", name)
                has_default = await conn.fetchval(
                    "SELECT 1 FROM writing_guides WHERE is_default")
                make_default = bool(params.get("set_default")) or not has_default
                if make_default:
                    await conn.execute(
                        "UPDATE writing_guides SET is_default = false WHERE is_default AND name <> $1", name)
                await conn.execute(
                    "INSERT INTO writing_guides (name, content, is_default) VALUES ($1, $2, $3) "
                    "ON CONFLICT (name) DO UPDATE SET content = EXCLUDED.content, "
                    "is_default = writing_guides.is_default OR EXCLUDED.is_default, updated_at = NOW()",
                    name, content, make_default)
        verb = "replaced" if existed else "saved"
        extra = ", now the default" if make_default else ""
        return {"success": True,
                "result": f"Guide '{name}' {verb} in the database ({len(content)} chars{extra})."}

    async def _guide_delete(self, params: dict, context: dict) -> dict:
        name = normalize_name(params.get("guide"))
        if not name:
            return {"success": False, "error": "guide (name) is required."}
        from ..db.connection import get_connection
        async with get_connection() as conn:
            was_default = await conn.fetchval(
                "DELETE FROM writing_guides WHERE name = $1 RETURNING is_default", name)
        if was_default is None:
            return {"success": False, "error": f"Guide '{name}' not found."}
        note = " It was the default; no guide is default now." if was_default else ""
        return {"success": True, "result": f"Guide '{name}' deleted.{note}"}

    async def _guide_set_default(self, params: dict, context: dict) -> dict:
        name = normalize_name(params.get("guide"))
        if not name:
            return {"success": False, "error": "guide (name) is required."}
        from ..db.connection import get_connection
        async with get_connection() as conn:
            async with conn.transaction():
                if not await conn.fetchval("SELECT 1 FROM writing_guides WHERE name = $1", name):
                    return {"success": False, "error": f"Guide '{name}' not found."}
                await conn.execute(
                    "UPDATE writing_guides SET is_default = false WHERE is_default AND name <> $1", name)
                await conn.execute(
                    "UPDATE writing_guides SET is_default = true, updated_at = NOW() WHERE name = $1", name)
        return {"success": True, "result": f"Guide '{name}' is now the default."}

    # ── write ──────────────────────────────────────────────────────────────

    async def _model_entry(self, model_key: str) -> Optional[dict]:
        from ..db.models import get_config
        models = await get_config("provider.models", []) or []
        return next((m for m in models if isinstance(m, dict) and m.get("key") == model_key), None)

    async def _material(self, params: dict, context: dict) -> str:
        """The user's draft: an uploaded .md/.txt (file_path) or the text of
        a user message (message_offset), plus a .md/.txt attached to it."""
        if params.get("_node_text") is not None:  # v1.24.70: file from the user's machine
            return str(params["_node_text"]).strip()
        uploads = self.get_uploads_dir()
        fp = params.get("file_path")
        if fp:
            real = resolve_upload(fp, uploads)
            if not real:
                raise ValueError("file_path must be an uploaded .md/.txt file")
            return read_text_file(real)
        session_id = context.get("session_id")
        if not session_id:
            return ""
        try:
            offset = min(max(int(params.get("message_offset") or 0), 0), 20)
        except (TypeError, ValueError):
            offset = 0
        from ..anchor_text import strip_context_prefix
        from ..db.connection import get_connection
        async with get_connection() as conn:
            content = await conn.fetchval(
                "SELECT content FROM messages WHERE session_id = $1 AND role = 'user' "
                "ORDER BY id DESC OFFSET $2 LIMIT 1", session_id, offset)
        body = strip_context_prefix(content or "")
        for p in saved_paths(body):
            real = resolve_upload(p, uploads)
            if real:
                body = f"{body}\n\n{read_text_file(real)}"
                break
        return body.strip()

    async def _write(self, params: dict, context: dict) -> dict:
        session_id = context.get("session_id")
        # v1.24.71: on a node the chat's last run is kept in the CLI folder
        if self.node_dir:
            last_dir = self.node_dir
        else:
            last_dir = self.get_output_dir(session_id=str(session_id)) if session_id else None
        followup = bool(params.get("followup"))
        last = load_last(last_dir) if followup else None
        if followup and not last:
            return {"success": False, "error": "No earlier writing result in this chat to follow up."}

        if _relay_on():
            # node: the model, the guide and the chat history stay on the server
            p = {k: v for k, v in params.items() if k not in ("file_path", "_node_text")}
            if params.get("file_path"):
                p["_node_text"] = self.read_local_file(params["file_path"]).decode("utf-8", "replace")
            r = await _relay_call("writing_compose", {"params": p, "last": last})
        else:
            r = await self._compose(params, context, last)
        if not r.get("success"):
            return r
        text = str(r.get("text") or "")
        guide_name = str(r.get("guide") or "")
        instruction = str(r.get("instruction") or "")
        material = str(r.get("material") or "")
        complete = bool(r.get("complete", True))
        n_sections = int(r.get("n_sections") or 1)

        fmt = str(params.get("format") or "md").strip().lower()
        if fmt not in FORMATS:
            fmt = "md"
        title = str(params.get("title") or "").strip() or guide_name
        stem = f"{safe_stem(title)}_{datetime.now():%Y%m%d_%H%M%S}"
        outdir = self.get_output_dir(session_id=session_id)
        md_path = os.path.join(outdir, stem + ".md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        if last_dir:
            save_last(last_dir, next_last(last, guide_name, instruction, material, text))

        media, note = md_path, ""
        if fmt in ("docx", "pdf"):
            target, p = (("office", {"action": "create_docx", "title": title, "content": text,
                                     "out_name": stem + ".docx"})
                         if fmt == "docx" else
                         ("pdf", {"action": "make_from_text", "title": title, "text": text,
                                  "out_name": stem + ".pdf"}))
            res = await self._convert(target, p, context)
            if res.get("success") and res.get("media"):
                media = res["media"]
            else:
                note = f" The .{fmt} could not be made ({res.get('error', 'unknown error')}); the .md was sent."

        words = len(text.split())
        parts = f", {n_sections} sections" if n_sections > 1 else ""
        warn = "" if complete else " WARNING: the model hit the continuation limit; the end may be cut."
        return {
            "success": True,
            "result": (f"Done with guide '{guide_name}': {words} words{parts}. "
                       f"The file is sent to the chat; do not repeat its text. If the user answers it "
                       f"or asks for changes, call writing again with followup=true.{note}{warn}"),
            "media": media,
        }

    async def _convert(self, target: str, p: dict, context: dict) -> dict:
        """.docx/.pdf of the result: through the registry on the server, a
        direct instance in the CLI folder on a node (v1.24.71)."""
        if not self.node_dir:
            return await self.call_ability(target, p, context)
        if target == "office":
            from .office import OfficeAbility as cls
        else:
            from .pdf import PdfAbility as cls
        inst = cls()
        inst.node_dir = self.node_dir
        return await inst.execute(p, {"config": {}})

    async def _compose(self, params: dict, context: dict, last: Optional[dict]) -> dict:
        """The server half of write (v1.24.71): model, guide and material in,
        text out. Writes no file."""
        cfg = context.get("config") or {}
        model_key = cfg.get("model_key")
        if not model_key:
            return {"success": False, "error": "No writing model set. The owner picks one with /writing."}
        entry = await self._model_entry(model_key)
        if not entry:
            return {"success": False,
                    "error": f"Writing model '{model_key}' not found in /models. The owner picks one with /writing."}

        from ..db.connection import get_connection
        name = normalize_name(params.get("guide")) or normalize_name((last or {}).get("guide"))
        async with get_connection() as conn:
            if name:
                guide = await conn.fetchrow(
                    "SELECT name, content FROM writing_guides WHERE name = $1", name)
            else:
                guide = await conn.fetchrow(
                    "SELECT name, content FROM writing_guides WHERE is_default LIMIT 1")
        if not guide:
            # No list of guides here: a non-owner must not learn what exists.
            return {"success": False,
                    "error": f"Guide '{name}' not found." if name else "No default writing guide set."}

        material = await self._material(params, context)
        instruction = str(params.get("instruction") or "").strip()
        if not material and not instruction:
            return {"success": False, "error": "Nothing to write from: no instruction and no material."}
        length = str(params.get("length") or "short").strip().lower()

        from ..llm.drivers import create_provider
        provider = await create_provider(entry)
        model = entry.get("model_id") or None
        thinking_budget = (entry.get("params") or {}).get("thinking_budget")
        max_tokens = int(cfg.get("max_tokens") or DEFAULT_MAX_TOKENS)
        max_parts = int(cfg.get("max_parts") or DEFAULT_MAX_PARTS)
        max_sections = int(cfg.get("max_sections") or DEFAULT_MAX_SECTIONS)

        system = guide["content"] + OUTPUT_RULE
        if last:
            user = followup_prompt(last, "\n\n".join(x for x in (instruction, material) if x))
        else:
            user = f"Task: {instruction or 'process the material by the guide'}"
            if material:
                user += f"\n\nMaterial from the user:\n<<<\n{material}\n>>>"

        n_sections = 1
        if length == "long" and not last:
            text, complete, n_sections = await self._write_long(
                provider, model, system, user, max_tokens, max_parts, max_sections, thinking_budget)
        else:
            text, complete = await generate(
                provider, model, system, user, max_tokens, max_parts, thinking_budget)
        if not text:
            return {"success": False, "error": f"{entry.get('label') or model_key} returned no text."}
        return {"success": True, "text": text, "complete": complete, "n_sections": n_sections,
                "guide": guide["name"], "instruction": instruction, "material": material}

    async def _write_long(self, provider, model, system, user, max_tokens,
                          max_parts, max_sections, thinking_budget) -> tuple[str, bool, int]:
        """Outline first, then each section with the outline and the end of
        the previous section; joined into one text."""
        outline, _ = await generate(
            provider, model, system,
            user + ("\n\nFirst plan the whole text. Reply with ONLY a numbered outline, one "
                    "section per line, as '1. Section title: what it covers'. No other text."),
            max_tokens, 1, thinking_budget)
        sections = parse_outline(outline)[:max_sections]
        if not sections:
            text, complete = await generate(
                provider, model, system, user, max_tokens, max_parts, thinking_budget)
            return text, complete, 1
        pieces: list[str] = []
        complete = True
        tail = ""
        for i, sec in enumerate(sections, 1):
            prompt = (f"{user}\n\nOutline of the whole text:\n{outline}\n\n"
                      f"Write ONLY section {i} of {len(sections)}: {sec}. Do not write other sections.")
            if tail:
                prompt += (f"\n\nThe previous section ends with:\n<<<\n{tail}\n>>>\n"
                           "Carry on from there without repeating it.")
            piece, ok = await generate(
                provider, model, system, prompt, max_tokens, max_parts, thinking_budget)
            complete = complete and ok
            pieces.append(piece)
            tail = piece[-TAIL_CHARS:]
        return "\n\n".join(p for p in pieces if p), complete, len(sections)
