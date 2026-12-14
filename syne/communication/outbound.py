"""Outbound message processing — universal post-processing before delivery.

Handles:
- Server path stripping (security: never expose internal file paths)
- Narration stripping (code-enforced, model-agnostic)
- MEDIA: protocol extraction
- Message splitting for platform length limits
- Consecutive newline cleanup

These operations are channel-agnostic. Every channel applies them
before platform-specific formatting and delivery.

Design principle: Anything that MUST happen regardless of LLM model
lives here as code, not in the system prompt.
"""

import os
import re
from typing import Optional


# ============================================================
# SERVER PATH STRIPPING (Security)
# ============================================================
# Never expose internal file paths to end users.
# Catches: "File: /home/syne/...", bare "/home/...", "Saved to: /tmp/..."
# (?<!\S) ensures we don't match URL paths like https://example.com/home/...

_PATH_STRIP_RE = re.compile(
    r'(?:(?:File|Path|Saved to|Output|Lokasi|Location)\s*:?\s*\n?\s*)?(?<!\S)/(?:home|tmp|var|opt|usr)/\S+',
    re.IGNORECASE,
)


def strip_server_paths(text: str) -> str:
    """Remove server file paths from outgoing text.

    Security measure: internal paths like /home/syne/workspace/outputs/...
    should never be visible to end users.
    """
    # Consent prompts are owner-only confirmations: the owner MUST see the
    # real path/command to make an informed Yes/No. Keep them intact.
    if '[[CONSENT_BUTTONS:hash=' in text:
        return text
    text = _PATH_STRIP_RE.sub('', text)
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    return text


# ============================================================
# NARRATION STRIPPING (Model-Agnostic Behavior Enforcement)
# ============================================================
# Many LLMs narrate their thinking process ("Let me think...",
# "I'll check...", "Now I'm going to..."). This is a code-level
# filter that strips these phrases regardless of which model is used.
#
# Why code, not prompt: Different models interpret "don't narrate"
# differently. Some ignore it. Some follow it sometimes. Code is
# deterministic — it ALWAYS strips, no matter the model.

_NARRATION_PATTERNS = [
    # "Let me..." / "Hmm, let me..." patterns (EN)
    re.compile(r'^(?:Hmm,?\s*)?Let me\s+(?:think|check|search|see|look|try|find|read|analyze|investigate|diagnose|figure|verify|test).*?[.!…]\s*\n?', re.IGNORECASE | re.MULTILINE),
    # "I'll/I'm going to..." patterns (EN)
    re.compile(r'^(?:I\'ll|I\'m going to|I will)\s+(?:check|search|look|try|find|read|analyze|investigate|diagnose|figure|verify|test|see|review).*?[.!…]\s*\n?', re.IGNORECASE | re.MULTILINE),
    # "Now I'm..." / "Now let me..." (EN)
    re.compile(r'^Now (?:I\'m|let me|I\'ll|let\'s)\s+.*?[.!…]\s*\n?', re.IGNORECASE | re.MULTILINE),
    # "First, I need to..." / "First, let me..." (EN)
    re.compile(r'^First,?\s+(?:I need to|let me|I\'ll)\s+.*?[.!…]\s*\n?', re.IGNORECASE | re.MULTILINE),
    # Indonesian narration: "Oke/Baik, aku/saya akan..." — match to end of line
    re.compile(r'^(?:Oke|Baik|Ok|Hmm),?\s*(?:aku|saya)\s+(?:akan|perlu|coba|mau)\s+.*?[.!…]\s*\n?', re.IGNORECASE | re.MULTILINE),
    # Indonesian: "Aku/Saya akan cek/coba cek/lihat/cari..."
    re.compile(r'^(?:Aku|Saya)\s+(?:akan|perlu|mau)\s+(?:coba\s+)?(?:cek|lihat|cari|baca|analisa|diagnosa|tes|verifikasi|periksa).*?[.!…]\s*\n?', re.IGNORECASE | re.MULTILINE),
]


def strip_narration(text: str) -> str:
    """Remove thinking-process narration from LLM output.

    Strips phrases like "Let me check...", "I'll search for...",
    "Now I'm going to..." that many models produce despite prompt
    instructions not to.

    Only strips from the BEGINNING of the response — narration
    mid-response is left alone as it might be intentional context.
    """
    if not text:
        return text

    # Only strip narration from the first ~500 chars (beginning of response)
    # to avoid removing legitimate content mid-message
    head = text[:500]
    tail = text[500:]

    for pattern in _NARRATION_PATTERNS:
        head = pattern.sub('', head)

    result = (head + tail).lstrip()

    # If stripping removed everything, return original
    return result if result.strip() else text


# ============================================================
# MEDIA EXTRACTION
# ============================================================
# The MEDIA: protocol is how tools signal file attachments.
# The channel layer sends the file using platform-specific APIs.

def extract_media(text: str) -> tuple[str, Optional[str]]:
    """Extract MEDIA: path from response text.

    Args:
        text: Response text (may contain MEDIA: path)

    Returns:
        Tuple of (text_without_media, media_path_or_None).
        If the MEDIA: candidate path does NOT exist on disk, the original text
        is returned UNCHANGED — never lose user-facing content because of a
        stray or hallucinated MEDIA: reference.
    """
    if not text:
        return text, None

    # Locate the MEDIA: split candidate WITHOUT mutating `text` yet.
    if "\n\nMEDIA: " in text:
        parts = text.rsplit("\n\nMEDIA: ", 1)
        text_before = parts[0].strip()
        candidate = parts[1].strip()
    elif text.startswith("MEDIA: "):
        text_before = ""
        candidate = text[7:].strip()
    else:
        return text, None

    # Only consume the split if the file actually exists. Otherwise this is
    # the LLM echoing "MEDIA:" in prose, or a hallucinated / stale reference;
    # returning the truncated `text_before` would silently swallow content
    # (this used to look like "send succeeded but user saw nothing").
    if candidate and os.path.isfile(candidate):
        return text_before, candidate
    return text, None


# A MEDIA: trailer occupying a whole line. The path may contain spaces,
# so everything up to end-of-line is the candidate.
_MEDIA_LINE_RE = re.compile(r'^[ \t]*MEDIA:[ \t]*(.+?)[ \t]*$', re.MULTILINE)


def extract_all_media(text: str) -> tuple[str, list[str]]:
    """Extract EVERY MEDIA: path from response text, in emission order.

    A single turn may attach more than one file (e.g. send_file called
    twice). Each attachment arrives as its own "\\n\\nMEDIA: <path>"
    trailer. The single-path `extract_media` only ever sees the LAST one,
    so the earlier attachments were silently dropped: the tool reported
    success, the channel sent one file, and the user was left to notice
    the missing ones on their own.

    Only trailers whose path actually exists on disk are consumed. A stray
    or hallucinated "MEDIA:" line is left untouched in the text, so
    user-facing content is never swallowed by a bad reference — same
    guarantee `extract_media` makes.

    Args:
        text: Response text (may contain zero or more MEDIA: trailers)

    Returns:
        Tuple of (text_without_media, [media_path, ...]). When there is
        nothing valid to attach the list is empty and the text is
        returned unchanged.
    """
    if not text:
        return text, []

    paths: list[str] = []
    consumed: list[tuple[int, int]] = []  # spans of the lines we take out

    for m in _MEDIA_LINE_RE.finditer(text):
        candidate = m.group(1).strip()
        if candidate and os.path.isfile(candidate):
            paths.append(candidate)
            consumed.append(m.span())

    if not paths:
        return text, []

    # Rebuild the text without the consumed trailer lines.
    out: list[str] = []
    cursor = 0
    for start, end in consumed:
        out.append(text[cursor:start])
        cursor = end
    out.append(text[cursor:])
    remaining = "".join(out)

    # Collapse the blank lines left behind by the removed trailers.
    remaining = re.sub(r'\n{3,}', '\n\n', remaining).strip()

    return remaining, paths


def strip_media_lines(text: str) -> str:
    """Remove EVERY whole-line "MEDIA: ..." trailer, whatever the path.

    Model-written text must never carry a delivery directive: only files
    collected from trusted tools (send_file, memory_get_file, ability
    `media`) are attached, and they are appended AFTER this runs. Same
    line pattern the channels use to pick attachments up, so anything the
    channel would treat as an attachment is removed here; a "MEDIA:" in the
    middle of a sentence is left alone.
    """
    if not text:
        return text
    cleaned = _MEDIA_LINE_RE.sub('', text)
    if cleaned == text:
        return text
    return re.sub(r'\n{3,}', '\n\n', cleaned).strip()


# ============================================================
# MESSAGE SPLITTING
# ============================================================

def split_message(text: str, max_length: int = 4096) -> list[str]:
    """Split a long message into chunks respecting platform length limits.

    Tries to split at newlines first, then spaces, then hard-cuts.

    Args:
        text: Message text to split
        max_length: Maximum length per chunk (default: 4096 for Telegram)

    Returns:
        List of message chunks
    """
    if len(text) <= max_length:
        return [text]

    chunks = []
    remaining = text

    while remaining:
        if len(remaining) <= max_length:
            chunks.append(remaining)
            break

        # Try splitting at a newline
        split_at = remaining.rfind("\n", 0, max_length)
        if split_at == -1:
            # Try splitting at a space
            split_at = remaining.rfind(" ", 0, max_length)
        if split_at == -1:
            # Hard cut
            split_at = max_length

        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:].lstrip()

    return chunks


# ============================================================
# COMBINED POST-PROCESSING PIPELINE
# ============================================================

def strip_trailing_emoji(text: str, emoji: str) -> str:
    """Remove the identity emoji used as a sign-off at the end of an answer
    (Riyo, 14 Dec 2026: it is not needed). An answer that is nothing but the
    emoji is left alone, so a deliberate one-emoji reply still goes out."""
    if not text or not emoji:
        return text
    body = text.rstrip()
    while body.endswith(emoji):
        body = body[: -len(emoji)].rstrip()
    return body if body else text


def process_outbound(text: str, strip_paths: bool = True) -> str:
    """Apply all outbound post-processing in the correct order.

    This is the single entry point for all outbound text processing.
    Every channel should call this before platform-specific formatting.

    Pipeline order:
    1. Strip server paths (security)
    2. Strip narration (model-agnostic behavior)
    3. Clean up whitespace

    Args:
        text: Raw LLM response text

    Returns:
        Processed text ready for platform-specific formatting
    """
    if not text:
        return text

    if strip_paths:
        text = strip_server_paths(text)
    text = strip_narration(text)
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    return text


_UPLOAD_NAME_MAX = 120  # bytes; prefix (wa_/dc_ + id) is added on top


def safe_upload_name(filename: str, max_bytes: int = _UPLOAD_NAME_MAX) -> str:
    """Make a sender-supplied file name safe to use as a path component.

    Removes path separators, '..', NUL and every other control character,
    and caps the length in UTF-8 bytes (most filesystems allow 255 per
    name) while keeping the extension, so the file still opens as the
    right type. Never returns an empty string.
    """
    name = str(filename or "")
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)
    name = name.replace("/", "_").replace("\\", "_").replace("..", "_")
    name = name.strip().strip(".") or "file"

    if len(name.encode("utf-8")) <= max_bytes:
        return name
    stem, ext = os.path.splitext(name)
    if len(ext.encode("utf-8")) > 16:  # not a real extension
        stem, ext = name, ""
    budget = max_bytes - len(ext.encode("utf-8"))
    stem = stem.encode("utf-8")[:budget].decode("utf-8", "ignore").rstrip() or "file"
    return stem + ext
