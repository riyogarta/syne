"""Markdown to Telegram HTML converter.

Telegram supports a limited HTML subset:
  <b>bold</b>, <i>italic</i>, <u>underline</u>, <s>strikethrough</s>,
  <code>inline code</code>, <pre>code block</pre>,
  <a href="url">link</a>, <tg-spoiler>spoiler</tg-spoiler>

This module converts common LLM markdown output to safe Telegram HTML.
"""

import re
import html as _html


def _escape(text: str) -> str:
    """Escape HTML special characters in plain text segments."""
    return _html.escape(text, quote=False)


# Telegram legacy-Markdown control characters. Verified against
# python-telegram-bot 22.6 escape_markdown(version=1), which escapes
# exactly this set and nothing more.
_MD_V1_SPECIALS = frozenset("_*[" + chr(96))


def escape_markdown(text: str) -> str:
    """Escape Telegram legacy-Markdown controls in untrusted text.

    For interpolating names, handles and group titles into a message sent
    with parse_mode="Markdown". Telegram rejects the whole send with 400
    Bad Request when an entity is left unclosed, so one stray '_' in a
    display name is enough to lose the entire message -- and where the
    send is an owner-approval prompt guarded by a fail-closed gate, losing
    it means the request is never seen by anyone.

    Deliberately channel-neutral: Discord composes approval prompts that
    Telegram delivers, so both channels need this without either one
    importing the other's SDK.
    """
    if not text:
        return ""
    out = []
    for ch in str(text):
        if ch in _MD_V1_SPECIALS:
            out.append(chr(92))
        out.append(ch)
    return "".join(out)


def _html_to_telegram(text: str) -> str:
    """Convert raw HTML from LLM output to Telegram-compatible format.

    - HTML tables → monospace <pre> table (using _render_table)
    - Supported tags preserved: <b>, <i>, <u>, <s>, <code>, <pre>, <a>
    - Unsupported tags stripped or converted:
      <strong> → <b>, <em> → <i>, <del> → <s>
      <h1>-<h6> → **bold** (let markdown pass handle it)
      <hr> → --- line
      <br> → newline
      <p> → double newline
      <ul>/<ol>/<li> → markdown list
      <table>/<tr>/<td>/<th> → pipe-delimited table (let table pass handle it)
      <div>/<span> → content only
    """
    # === HTML table → markdown pipe table ===
    def _table_to_md(m):
        table_html = m.group(0)
        rows = re.findall(r'<tr[^>]*>(.*?)</tr>', table_html, re.DOTALL | re.IGNORECASE)
        if not rows:
            return ''
        md_rows = []
        for row in rows:
            # Extract cells (th or td)
            cells = re.findall(r'<(?:td|th)[^>]*>(.*?)</(?:td|th)>', row, re.DOTALL | re.IGNORECASE)
            # Strip nested HTML from cell content
            clean_cells = [re.sub(r'<[^>]+>', '', c).strip() for c in cells]
            md_rows.append('| ' + ' | '.join(clean_cells) + ' |')
        # Add separator after first row (header)
        if len(md_rows) > 1:
            md_rows.insert(1, '| ' + ' | '.join(['---'] * len(re.findall(r'<(?:td|th)[^>]*>', rows[0], re.IGNORECASE))) + ' |')
        return '\n'.join(md_rows)

    text = re.sub(r'<table[^>]*>.*?</table>', _table_to_md, text, flags=re.DOTALL | re.IGNORECASE)

    # === Convert ALL HTML tags to markdown equivalents ===
    # This way the main markdown pass handles everything uniformly.

    # Bold: <b>, <strong>
    text = re.sub(r'<(?:b|strong)>(.*?)</(?:b|strong)>', r'**\1**', text, flags=re.DOTALL | re.IGNORECASE)
    # Italic: <i>, <em>
    text = re.sub(r'<(?:i|em)>(.*?)</(?:i|em)>', r'*\1*', text, flags=re.DOTALL | re.IGNORECASE)
    # Strikethrough: <s>, <del>
    text = re.sub(r'<(?:s|del)>(.*?)</(?:s|del)>', r'~~\1~~', text, flags=re.DOTALL | re.IGNORECASE)
    # Underline: <u> — Telegram supports, but no markdown equiv; use bold as fallback
    text = re.sub(r'<u>(.*?)</u>', r'**\1**', text, flags=re.DOTALL | re.IGNORECASE)
    # Inline code: <code>
    text = re.sub(r'<code>(.*?)</code>', r'`\1`', text, flags=re.DOTALL | re.IGNORECASE)
    # Code block: <pre>
    text = re.sub(r'<pre>(.*?)</pre>', r'```\n\1\n```', text, flags=re.DOTALL | re.IGNORECASE)
    # Links: <a href="url">text</a>
    text = re.sub(r'<a\s+href="([^"]*)"[^>]*>(.*?)</a>', r'[\2](\1)', text, flags=re.DOTALL | re.IGNORECASE)

    # === Headings → bold markdown ===
    text = re.sub(r'<h[1-6][^>]*>(.*?)</h[1-6]>', r'\n**\1**\n', text, flags=re.DOTALL | re.IGNORECASE)

    # === Block elements ===
    text = re.sub(r'<hr\s*/?>', '\n---\n', text, flags=re.IGNORECASE)
    text = re.sub(r'<br\s*/?>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'<p[^>]*>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'</p>', '\n', text, flags=re.IGNORECASE)

    # === Lists ===
    text = re.sub(r'<li[^>]*>(.*?)</li>', r'\n• \1', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'</?(?:ul|ol)[^>]*>', '', text, flags=re.IGNORECASE)

    # === Strip any remaining HTML tags ===
    text = re.sub(r'<[^>]+>', '', text)

    # Decode HTML entities (LLM output may contain &gt; &amp; &lt; etc.)
    text = _html.unescape(text)

    # Clean up excessive newlines
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text


def markdown_to_telegram_html(text: str) -> str:
    """Convert markdown-formatted text to Telegram-safe HTML.

    Handles:
    - **bold** / __bold__ → <b>bold</b>
    - *italic* / _italic_ → <i>italic</i>
    - `inline code` → <code>inline code</code>
    - ```code blocks``` → <pre>code blocks</pre>
    - [text](url) → <a href="url">text</a>
    - ~~strikethrough~~ → <s>strikethrough</s>
    - > quote lines → <blockquote> (consecutive lines form one quote)
    - Markdown tables → wrapped in <pre> for monospace alignment
    - Raw HTML from LLM → converted to Telegram-safe format

    Text outside of these patterns is HTML-escaped for safety.
    """
    if not text:
        return text

    # Pre-process: if LLM output contains raw HTML tags, convert first
    if re.search(r'<(?:b|i|u|s|pre|code|a |table|tr|td|th|h[1-6]|hr|div|span|p|br|strong|em|del|ul|ol|li)\b', text, re.IGNORECASE):
        text = _html_to_telegram(text)
    
    result = []
    lines = text.split('\n')
    i = 0
    
    while i < len(lines):
        line = lines[i]
        
        # Code block: ```...```
        if line.strip().startswith('```'):
            code_lines = []
            # Skip opening ```(optional language)
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i])
                i += 1
            # Skip closing ```
            if i < len(lines):
                i += 1
            code_content = _escape('\n'.join(code_lines))
            result.append(f'<pre>{code_content}</pre>')
            continue
        
        # Blockquote (v1.23.09): consecutive "> " lines become one
        # <blockquote>. Before, the '>' was escaped and reached the chat raw.
        if _QUOTE_RE.match(line):
            quoted = []
            while i < len(lines) and _QUOTE_RE.match(lines[i]):
                quoted.append(_format_inline(_QUOTE_RE.sub('', lines[i], count=1)))
                i += 1
            body = '\n'.join(quoted).strip('\n')
            if body.strip():
                result.append(f'<blockquote>{body}</blockquote>')
            continue

        # Markdown table detection: line starts with | and contains |
        # Also detect lines that look like table rows (at least 2 pipes)
        stripped = line.strip()
        is_table_row = (
            (stripped.startswith('|') and '|' in stripped[1:]) or
            (stripped.count('|') >= 2 and not stripped.startswith('```'))
        )
        if is_table_row:
            table_lines = []
            while i < len(lines):
                s = lines[i].strip()
                # Stop if line doesn't look like a table row
                if not s or (not s.startswith('|') and s.count('|') < 2):
                    break
                # Skip separator lines (|---|---|)
                if re.match(r'^[\s|]*[\-:]+[\s\-:|]*$', s):
                    i += 1
                    continue
                table_lines.append(lines[i])
                i += 1
            # Render table as aligned <pre> monospace
            if table_lines:
                result.append(_render_table(table_lines))
            continue
        
        # Regular line — apply inline formatting
        result.append(_format_inline(line))
        i += 1
    
    output = '\n'.join(result)
    
    # Safety net: catch any remaining raw markdown tables that slipped through
    # Look for consecutive lines with | that aren't inside <pre> tags
    output = _wrap_stray_tables(output)
    
    return output


# Chat apps (Telegram, WhatsApp, Discord) render no tables and a monospace
# block cannot scroll sideways on a phone: a table wider than this many
# characters wraps mid-row and becomes unreadable. Such tables are turned
# into "cards" (one block per row: first cell as a bold title, then
# "Header: value" lines). Narrower tables keep the aligned monospace view.
_TABLE_MAX_WIDTH = 36


def _parse_table_rows(table_lines: list[str]) -> list[list[str]]:
    rows = []
    for line in table_lines:
        stripped = line.strip()
        if stripped.startswith('|'):
            stripped = stripped[1:]
        if stripped.endswith('|'):
            stripped = stripped[:-1]
        rows.append([_strip_md(c.strip()) for c in stripped.split('|')])
    return rows


def _table_width(rows: list[list[str]]) -> int:
    """Width of the widest line the monospace rendering would produce."""
    if not rows:
        return 0
    col_count = max(len(r) for r in rows)
    widths = [0] * col_count
    for row in rows:
        for j, cell in enumerate(row):
            widths[j] = max(widths[j], len(cell))
    widths = [max(3, w) for w in widths]
    return sum(widths) + 3 * col_count + 1


def _table_as_cards(rows: list[list[str]], bold_open: str, bold_close: str, esc=lambda t: t) -> str:
    """Render table rows as cards: bold title from the first cell, then
    '• Header: value' per remaining non-empty cell. First row = headers."""
    headers, body = rows[0], rows[1:]
    if not body:  # header-only table: nothing to pair with, list the cells
        return '\n'.join('• ' + esc(h) for h in headers if h)
    cards = []
    for row in body:
        title = row[0] if row and row[0] else '-'
        lines = [f'{bold_open}{esc(title)}{bold_close}']
        for j in range(1, len(row)):
            if not row[j]:
                continue
            head = headers[j] if j < len(headers) and headers[j] else ''
            lines.append('• ' + (f'{esc(head)}: ' if head else '') + esc(row[j]))
        cards.append('\n'.join(lines))
    return '\n\n'.join(cards)


def _render_table_plain(table_lines: list[str], bold: str = '*') -> str:
    """Render markdown table rows as padded plain text inside ``` code block.

    For WhatsApp and other platforms that don't support HTML but do support
    triple-backtick code blocks for monospace display. Tables wider than
    _TABLE_MAX_WIDTH become cards; ``bold`` is the platform's bold marker
    ('*' WhatsApp, '**' Discord).
    """
    rows = _parse_table_rows(table_lines)
    if not rows:
        return ''
    if _table_width(rows) > _TABLE_MAX_WIDTH:
        return _table_as_cards(rows, bold, bold)

    col_count = max(len(r) for r in rows)
    widths = [0] * col_count
    for row in rows:
        for j, cell in enumerate(row):
            if j < col_count and len(cell) > widths[j]:
                widths[j] = len(cell)

    out = []
    for idx, row in enumerate(rows):
        parts = []
        for j in range(col_count):
            cell = row[j] if j < len(row) else ''
            parts.append(cell + ' ' * (widths[j] - len(cell)))
        out.append('| ' + ' | '.join(parts) + ' |')
        if idx == 0:
            sep_parts = ['-' * max(3, w) for w in widths]
            out.append('|-' + '-|-'.join(sep_parts) + '-|')

    return '```\n' + '\n'.join(out) + '\n```'


def markdown_to_whatsapp(text: str) -> str:
    """Convert markdown-formatted text to WhatsApp-compatible format.

    WhatsApp supports: *bold*, _italic_, ~strikethrough~, `code`, ```code block```
    Tables are wrapped in ``` for monospace display.
    """
    if not text:
        return text

    result = []
    lines = text.split('\n')
    i = 0

    while i < len(lines):
        line = lines[i]

        # Code block: ```...```
        if line.strip().startswith('```'):
            code_lines = [line]
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i])
                i += 1
            if i < len(lines):
                code_lines.append(lines[i])
                i += 1
            result.append('\n'.join(code_lines))
            continue

        # Markdown table detection
        stripped = line.strip()
        is_table_row = (
            (stripped.startswith('|') and '|' in stripped[1:]) or
            (stripped.count('|') >= 2 and not stripped.startswith('```'))
        )
        if is_table_row:
            table_lines = []
            while i < len(lines):
                s = lines[i].strip()
                if not s or (not s.startswith('|') and s.count('|') < 2):
                    break
                if re.match(r'^[\s|]*[\-:]+[\s\-:|]*$', s):
                    i += 1
                    continue
                table_lines.append(lines[i])
                i += 1
            if table_lines:
                result.append(_render_table_plain(table_lines))
            continue

        # Headers: # Header → *Header*
        header_match = re.match(r'^#{1,6}\s+(.+)$', line)
        if header_match:
            result.append(f'*{header_match.group(1)}*')
            i += 1
            continue

        # Inline formatting: **bold** → *bold*, ~~strike~~ → ~strike~
        formatted = line
        formatted = re.sub(r'\*\*(.+?)\*\*', r'*\1*', formatted)
        formatted = re.sub(r'__(.+?)__', r'*\1*', formatted)
        formatted = re.sub(r'~~(.+?)~~', r'~\1~', formatted)

        result.append(formatted)
        i += 1

    return '\n'.join(result)


def markdown_to_discord(text: str) -> str:
    """Convert markdown-formatted text to Discord-compatible markdown.

    Discord renders its own subset of markdown, so most LLM output already
    survives untouched. This function only fixes the places where standard
    markdown and Discord's flavour genuinely disagree:

      * ``__text__``  Standard markdown reads this as BOLD; Discord renders it
                      as UNDERLINE. Rewritten to ``**text**`` so the intent
                      (emphasis) survives instead of silently changing meaning.
      * ``####+``     Discord supports exactly three heading levels. A level-4+
                      heading would render as a literal "#### Heading" line, so
                      it degrades to bold text.
      * tables        Not rendered at all - pipe syntax comes out as raw text.
                      Reuses _render_table_plain() to emit an aligned
                      triple-backtick block, exactly like the WhatsApp path.
      * ``- [ ]``     Task lists are not supported; the checkbox becomes a
                      literal. Mapped to the unicode ballot box characters.
      * ``---``       Horizontal rules are not supported and show as plain
                      dashes. Replaced with a box-drawing line.

    Left deliberately alone, because Discord handles them natively:
    ``**bold**``, ``*italic*``, ``~~strike~~``, ``` `code` ```, fenced code
    blocks, ``> quote``, ``- bullet``, ``1. ordered``, ``||spoiler||``,
    ``-# subtext`` and masked links ``[label](url)``.

    Returns text, never HTML: Discord has no HTML support.
    """
    if not text:
        return text

    result = []
    lines = text.split('\n')
    i = 0

    while i < len(lines):
        line = lines[i]

        # Fenced code block: pass through verbatim, never reformat the inside.
        if line.strip().startswith('```'):
            code_lines = [line]
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i])
                i += 1
            if i < len(lines):
                code_lines.append(lines[i])
                i += 1
            result.append('\n'.join(code_lines))
            continue

        # Markdown table -> aligned monospace block (Discord renders no tables).
        stripped = line.strip()
        # Discord's spoiler syntax ||text|| also begins with a pipe and holds
        # two of them, so a naive pipe count reads it as a two-column table and
        # would render the spoiler away. Count only pipes that are NOT part of
        # a '||' pair.
        cell_pipes = stripped.replace('||', '').count('|')
        is_table_row = cell_pipes >= 2 and not stripped.startswith('```')
        if is_table_row:
            table_lines = []
            while i < len(lines):
                s = lines[i].strip()
                if not s or s.replace('||', '').count('|') < 2:
                    break
                if re.match(r'^[\s|]*[\-:]+[\s\-:|]*$', s):
                    i += 1
                    continue
                table_lines.append(lines[i])
                i += 1
            if table_lines:
                result.append(_render_table_plain(table_lines, bold='**'))
            continue

        # Horizontal rule -> box-drawing line ('---' would show literally).
        if re.match(r'^\s*(?:-{3,}|\*{3,}|_{3,})\s*$', line):
            result.append('\u2500' * 20)
            i += 1
            continue

        # Heading level 4-6 -> bold (Discord only has three levels).
        deep_header = re.match(r'^#{4,6}\s+(.+)$', line)
        if deep_header:
            result.append('**%s**' % deep_header.group(1).strip())
            i += 1
            continue

        formatted = line

        # Task list checkboxes -> unicode boxes.
        formatted = re.sub(r'^(\s*[-*+]\s+)\[[xX]\]\s+',
                           '\\1' + '\u2611 ', formatted)
        formatted = re.sub(r'^(\s*[-*+]\s+)\[\s?\]\s+',
                           '\\1' + '\u2610 ', formatted)

        # __bold__ (standard) -> **bold**, else Discord would underline it.
        # Done before any other inline pass so the markers are still intact.
        formatted = re.sub(r'__(?!_)(.+?)__(?!_)', r'**\1**', formatted)

        result.append(formatted)
        i += 1

    return '\n'.join(result)


def _strip_md(text: str) -> str:
    """Strip markdown formatting from text (for monospace display)."""
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'__(.+?)__', r'\1', text)
    text = re.sub(r'(?<!\w)\*([^*]+?)\*(?!\w)', r'\1', text)
    text = re.sub(r'(?<!\w)_([^_]+?)_(?!\w)', r'\1', text)
    text = re.sub(r'~~(.+?)~~', r'\1', text)
    text = re.sub(r'`([^`]+)`', r'\1', text)
    return text


def _render_table(table_lines: list[str]) -> str:
    """Render markdown table rows as padded monospace <pre> block,
    or as HTML cards when wider than _TABLE_MAX_WIDTH."""
    rows = _parse_table_rows(table_lines)
    if not rows:
        return ''
    if _table_width(rows) > _TABLE_MAX_WIDTH:
        return _table_as_cards(rows, '<b>', '</b>', _escape)

    # Calculate column widths
    col_count = max(len(r) for r in rows)
    widths = [0] * col_count
    for row in rows:
        for j, cell in enumerate(row):
            if j < col_count and len(cell) > widths[j]:
                widths[j] = len(cell)

    # Build padded output
    out = []
    for idx, row in enumerate(rows):
        parts = []
        for j in range(col_count):
            cell = row[j] if j < len(row) else ''
            parts.append(cell + ' ' * (widths[j] - len(cell)))
        out.append('| ' + ' | '.join(parts) + ' |')
        # Add separator after header row
        if idx == 0:
            sep_parts = ['-' * max(3, w) for w in widths]
            out.append('|-' + '-|-'.join(sep_parts) + '-|')

    return '<pre>' + _escape('\n'.join(out)) + '</pre>'


def _wrap_stray_tables(html: str) -> str:
    """Catch any markdown tables that weren't wrapped in <pre> during main pass.
    
    Scans for consecutive lines containing | pipes that are NOT already
    inside <pre>...</pre> blocks, and wraps them.
    """
    # Split by <pre> blocks to avoid double-wrapping
    parts = re.split(r'(<pre>.*?</pre>)', html, flags=re.DOTALL)
    
    new_parts = []
    for part in parts:
        if part.startswith('<pre>'):
            new_parts.append(part)
            continue
        
        # Check for stray table rows in non-pre content
        lines = part.split('\n')
        out_lines = []
        j = 0
        while j < len(lines):
            line = lines[j]
            stripped = line.strip()
            # Detect table-like lines (2+ pipes, not a code element)
            if stripped.count('|') >= 2 and not stripped.startswith('<code>'):
                raw_lines = []
                while j < len(lines):
                    s = lines[j].strip()
                    if not s and raw_lines:
                        break
                    if s.count('|') >= 2 or re.match(r'^[\s\-:|]+$', s):
                        # Skip separator lines
                        if not re.match(r'^[\s|]*[\-:]+[\s\-:|]*$', s):
                            raw_lines.append(_html.unescape(lines[j]))
                        j += 1
                        continue
                    break
                if raw_lines:
                    out_lines.append(_render_table(raw_lines))
                    continue
            out_lines.append(line)
            j += 1
        new_parts.append('\n'.join(out_lines))
    
    return ''.join(new_parts)


# A quote line: '>' at line start (up to 3 spaces indent), followed by a
# space or the end of the line. ">= 5" or "->" is not a quote.
_QUOTE_RE = re.compile(r'^ {0,3}>(?: |$)')

_CODE_SPAN_RE = re.compile(r'`([^`]+)`')
_CODE_PLACEHOLDER_RE = re.compile('\x00(\\d+)\x00')


def _format_inline(text: str) -> str:
    """Apply inline markdown formatting to a single line.

    Inline code spans are swapped for placeholders first, then bold/italic/
    links are applied to the WHOLE line, then the placeholders are restored
    as <code>. Formatting the text between code spans piece by piece (the
    old approach) split pairs like **bold `code` bold** across pieces, so
    the ** markers never matched and reached the user raw.
    """
    if '\x00' in text:  # never let input collide with our placeholders
        text = text.replace('\x00', '')

    codes: list[str] = []

    def _stash(m):
        codes.append(m.group(1))
        return f'\x00{len(codes) - 1}\x00'

    protected = _CODE_SPAN_RE.sub(_stash, text)
    formatted = _format_text_segment(protected)
    return _CODE_PLACEHOLDER_RE.sub(
        lambda m: f'<code>{_escape(codes[int(m.group(1))])}</code>', formatted
    )


def _format_text_segment(text: str) -> str:
    """Apply bold, italic, links, strikethrough to a text segment."""
    # Escape HTML first
    text = _escape(text)
    
    # Links: [text](url) — must be before bold/italic processing
    text = re.sub(
        r'\[([^\]]+)\]\(([^)]+)\)',
        r'<a href="\2">\1</a>',
        text
    )
    
    # Bold: **text** or __text__
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'__(.+?)__', r'<b>\1</b>', text)
    
    # Italic: *text* or _text_ (but not inside words like file_name)
    # Only match _text_ when preceded by space/start and followed by space/end/punctuation
    text = re.sub(r'(?<!\w)\*([^*]+?)\*(?!\w)', r'<i>\1</i>', text)
    text = re.sub(r'(?<!\w)_([^_]+?)_(?!\w)', r'<i>\1</i>', text)
    
    # Strikethrough: ~~text~~
    text = re.sub(r'~~(.+?)~~', r'<s>\1</s>', text)
    
    # Headers: # Header → <b>Header</b> (Telegram has no headers)
    text = re.sub(r'^#{1,6}\s+(.+)$', r'<b>\1</b>', text)
    
    return text


# Telegram caps a photo/document caption at 1024 characters (counted as
# UTF-16 units after entity parsing) and a caption cannot show a table.
TELEGRAM_CAPTION_LIMIT = 1024


def _has_md_table(text: str) -> bool:
    for line in text.splitlines():
        s = line.strip()
        if s.startswith('|') and s.count('|') >= 2:
            return True
    return False


def telegram_caption_fits(text: str) -> bool:
    """True when ``text`` can go out as a Telegram caption: no markdown table
    and at most TELEGRAM_CAPTION_LIMIT visible characters once rendered."""
    if not text:
        return True
    if _has_md_table(text):
        return False
    visible = _html.unescape(re.sub(r'<[^>]+>', '', markdown_to_telegram_html(text)))
    return len(visible.encode('utf-16-le')) // 2 <= TELEGRAM_CAPTION_LIMIT
