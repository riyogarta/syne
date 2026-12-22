"""Channel-agnostic error formatting for user-facing messages.

Policy (Riyo, 22 Dec 2026):
- Only the owner, in a DM, sees an error: the ORIGINAL error,
  ``⚠️ [<model>] <ExceptionType>: <str(e)>``.
- Everywhere else (groups, family, public) classify_error returns "" and the
  caller sends nothing.

Callers are responsible for logging the full error (logger.error with
exc_info) — this function only builds the text shown to the user.
"""

import json
import re

GENERIC_ERROR_MESSAGE = (
    "⚠️ There is a problem with the model currently in use. Please try again later."
)

# Keep the raw error under Telegram's 4096-char message limit.
_MAX_RAW_LEN = 3500
_TRUNC_SUFFIX = "… (truncated, full error in log)"

_PRIVILEGED_LEVELS = ("owner", "family")

_MSG_RE = re.compile(r'"message"\s*:\s*"((?:[^"\\]|\\.)*)"')
_PARAM_RE = re.compile(r'"param"\s*:\s*"((?:[^"\\]|\\.)*)"')

# Secrets that can ride inside an error string. httpx puts the full request
# URL into HTTPStatusError messages, so a provider that sends its key as a
# query parameter (?key=...) leaks it into str(e). The raw error is shown to
# owner/family and may land in a group chat, so redact before showing.
_QUERY_SECRET_RE = re.compile(
    r'(?i)([?&](?:key|api_key|apikey|access_token|token)=)[^&\s"\'<>]+'
)
# Google API keys have a fixed shape; catch them even outside a URL.
_GOOGLE_KEY_RE = re.compile(r'AIza[0-9A-Za-z_\-]{35}')
# Telegram bot tokens ("<bot id>:<35-char secret>"). python-telegram-bot puts
# them in the URL PATH (https://api.telegram.org/bot<TOKEN>/getUpdates), which
# the query-string pattern above never sees. The bot id is public (it is the
# bot's user id), so it is kept for debugging; only the secret is masked.
_TG_TOKEN_RE = re.compile(r'(?<![0-9])(\d{5,}):[A-Za-z0-9_\-]{30,}')


def redact_secrets(text: str) -> str:
    """Mask API keys in URL query strings, bare Google API keys and
    Telegram bot tokens."""
    text = _QUERY_SECRET_RE.sub(r'\1***', text)
    text = _TG_TOKEN_RE.sub(r'\1:***', text)
    return _GOOGLE_KEY_RE.sub('AIza***', text)


def _humanize(text: str) -> str:
    """Collapse a provider error that embeds a raw JSON body into one line.

    "OpenAI 400: {"error": {"message": "...", "param": "x"}}"
    -> "OpenAI 400: ... (param: x)"

    Works on truncated JSON too (regex fallback). Anything without a JSON
    error message is returned unchanged.
    """
    idx = text.find("{")
    if idx < 0:
        return text
    prefix = text[:idx].strip().rstrip(":").strip()
    blob = text[idx:]
    message = param = None
    try:
        data = json.loads(blob)
        err = data.get("error", data) if isinstance(data, dict) else None
        if isinstance(err, dict):
            message, param = err.get("message"), err.get("param")
        elif isinstance(err, str):
            message = err
    except Exception:
        m = _MSG_RE.search(blob)
        if m:
            try:
                message = json.loads(f'"{m.group(1)}"')
            except Exception:
                message = m.group(1)
            pm = _PARAM_RE.search(blob)
            param = pm.group(1) if pm else None
    if not message or not isinstance(message, str):
        return text
    message = " ".join(message.split())
    out = f"{prefix}: {message}" if prefix else message
    if param and isinstance(param, str):
        out += f" (param: {param})"
    return out


def format_model_tag(label: str, provider: str, model: str) -> str:
    """"API Claude 5.5 (anthropic, claude-opus-5-5)"; parts that are empty
    are left out."""
    inner = ", ".join(x for x in (provider, model) if x)
    if label and inner:
        return f"{label} ({inner})"
    return label or inner


def model_tag(provider) -> str:
    """Tag naming the chat model that failed, for classify_error(model=...).

    v1.23.55: the old tag was provider.name, which for a HybridProvider is
    "<chat>+<embedding>" (e.g. "anthropic+ollama"): it named the embedding
    provider too and never the model. Never raises.
    """
    try:
        if provider is None:
            return ""
        from ..llm.hybrid import HybridProvider
        from ..llm.unavailable import UnavailableProvider
        p = provider
        if isinstance(p, HybridProvider):
            p = p._chat
        if isinstance(p, UnavailableProvider):
            label = getattr(p, "_label", "") or ""
            return f"{label} (failed to load)" if label else "chat model (failed to load)"
        return format_model_tag(
            getattr(p, "entry_label", "") or "",
            getattr(p, "name", "") or "",
            getattr(p, "chat_model", "") or "",
        )
    except Exception:
        return ""


def shows_errors(access_level: str, is_dm: bool) -> bool:
    """True when error text may reach the chat: the owner's DM only."""
    return bool(is_dm) and (access_level or "").lower() == "owner"


def classify_error(e: Exception, model: str = "", access_level: str = "public",
                   is_dm: bool = False) -> str:
    """Build the user-facing error message for an exception.

    Owner in a DM gets the raw error (type + message, model-tagged), with API
    keys redacted. Anywhere else the result is "": the caller sends nothing.
    """
    if not shows_errors(access_level, is_dm):
        return ""

    from ..llm.provider import EmbeddingUnavailableError
    if isinstance(e, EmbeddingUnavailableError):
        from ..embed_health import user_notice
        return user_notice()

    from ..abilities.base import AbilityError
    if isinstance(e, AbilityError):
        # The failure came from an ability (e.g. the vision provider), not
        # from the chat model: name the ability and its model instead.
        tag = f"[{e.tag}] " if e.tag else ""
        text = f"⚠️ {tag}{_humanize(redact_secrets(str(e)))}"
    else:
        tag = f"[{model}] " if model else ""
        text = f"⚠️ {tag}{type(e).__name__}: {_humanize(redact_secrets(str(e)))}"
    if len(text) > _MAX_RAW_LEN:
        text = text[:_MAX_RAW_LEN] + _TRUNC_SUFFIX
    return text
