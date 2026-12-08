"""Shell command security parser — the deterministic 'brain' of shell safety.

DESIGN (Vogels, not Murphy): everything fails; make failure land safe.
This module makes ONE decision about a shell command string:

    analyze(command) -> Verdict + reason + allowlist-candidates

Verdict is one of three:
    ALLOW      — known-safe: every segment's binary is in the allowlist and
                 nothing dangerous was seen. Execute directly.
    CONSENT    — allowlisted binary but a danger signal present (dangerous
                 flag, risky redirect, etc). Ask the human Yes/No.
    HARD_DENY  — a haram pattern, an unknown binary, or a parse failure.
                 Never executes; not even the owner can approve.

NON-NEGOTIABLE PRINCIPLES (see memory 54511):
  * FAIL-CLOSED: any doubt / parse error / exception -> HARD_DENY, never ALLOW.
  * DEFAULT-DENY: unknown binary = HARD_DENY. Allowlist is the ONLY thing that
    opens the gate. The analyzer never 'reasons' a command into safety.
  * WHOLE-COMMAND: evaluate the command tree, not word-by-word. A compound
    command is only as safe as its WEAKEST segment (aggregate = strictest).
  * SIMPLE > CLEVER: shlex (stdlib), not a full bash parser. What shlex can't
    tokenize is treated as suspicious (fail-closed), not parsed heuristically.
  * DENYLIST FIRST: haram patterns are checked before allowlist so allowlist
    can never override a hard-deny.

This module is INTENTIONALLY standalone: no imports from syne internals, no
DB, no I/O. It is pure so it can be unit-tested exhaustively and reused by
run_shell() later. The runtime allowlist (DB table) is injected via the
`extra_allow` argument; the hardcoded DEFAULT_ALLOWLIST is the release floor.
"""

from __future__ import annotations

import os
import re
import shlex
import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Optional


class Verdict(str, Enum):
    ALLOW = "allow"
    CONSENT = "consent"
    HARD_DENY = "hard_deny"


# Strictness ordering so aggregation can pick the WEAKEST (most restrictive)
# outcome across segments. Higher = stricter = wins.
_STRICTNESS = {Verdict.ALLOW: 0, Verdict.CONSENT: 1, Verdict.HARD_DENY: 2}


def _stricter(a: Verdict, b: Verdict) -> Verdict:
    return a if _STRICTNESS[a] >= _STRICTNESS[b] else b


@dataclass
class Analysis:
    """Result of analyze(). `candidates` = unknown binaries worth proposing to
    the owner for /allowlist add (populated even on HARD_DENY so the operator
    sees what got blocked and can promote it)."""
    verdict: Verdict
    reason: str
    candidates: list[str] = field(default_factory=list)
    segments: list[str] = field(default_factory=list)  # for audit/logging
    # v1.23.97: the command to execute when it differs from the one given
    # (symlinked command words pinned to the file they pointed to).
    run_command: Optional[str] = None


# ────────────────────────────────────────────────────────────────────────────
# 1. DENYLIST — haram. Checked FIRST, independent of everything else. These
#    never run; not even the owner can approve. Kept deliberately SHORT and
#    obvious: the strict allowlist is the real defense, this is the last-ditch
#    catch for the catastrophically destructive that must never slip through
#    even if the allowlist logic has a bug.
# ────────────────────────────────────────────────────────────────────────────

# Regexes run against the NORMALIZED (whitespace-collapsed, lowercased) command
# AND against each normalized segment. Word boundaries where it matters so we
# don't false-positive on substrings.
_HARAM_PATTERNS: list[tuple[str, "re.Pattern[str]"]] = [
    ("recursive-force rm of root/home/cwd",
     re.compile(r'\brm\b(?=[^|;&]*\s-\S*[rf])(?=[^|;&]*\s-\S*[fr])[^|;&]*\s(/|~|\.)\s*($|[|;&])')),
    ("rm -rf targeting / or ~",
     re.compile(r'\brm\b[^|;&]*-\S*r\S*f\S*\s+(/|~)(\s|$)')),
    ("rm -rf targeting / or ~ (flag order)",
     re.compile(r'\brm\b[^|;&]*-\S*f\S*r\S*\s+(/|~)(\s|$)')),
    ("filesystem format (mkfs)", re.compile(r'\bmkfs\b')),
    ("raw disk write (dd of=/dev)", re.compile(r'\bdd\b[^|;&]*\bof=\s*/dev/')),
    ("redirect to block device", re.compile(r'>\s*/dev/(sd|nvme|hd|vd|mmcblk|xvd)')),
    ("chmod 777 on root", re.compile(r'\bchmod\b[^|;&]*\s-?\S*777\S*\s+/(\s|$)')),
    ("recursive chmod/chown on root", re.compile(r'\bch(mod|own)\b[^|;&]*-\S*r\S*\s+/(\s|$)')),
    ("fork bomb", re.compile(r':\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:')),
    ("pipe to shell interpreter", re.compile(r'\|\s*(sh|bash|zsh|dash|csh|ksh)\b')),
    ("curl/wget piped to shell", re.compile(r'\b(curl|wget)\b[^|]*\|\s*(sudo\s+)?(sh|bash|zsh|dash)\b')),
    ("overwrite /etc/passwd or /etc/shadow", re.compile(r'>\s*/etc/(passwd|shadow|sudoers)')),
    ("history/credential exfil via network", re.compile(r'\b(nc|ncat|netcat)\b[^|;&]*\s-\S*e')),
    ("rollback recovery helper (terminal-only, never via agent)", re.compile(r'rollback\.sh')),
]


# ────────────────────────────────────────────────────────────────────────────
# 2. DANGER SIGNALS — an allowlisted binary can still be weaponized. When any
#    of these appears in a segment whose binary IS allowlisted, the segment is
#    escalated ALLOW -> CONSENT (never auto-run). If the binary is NOT
#    allowlisted it's HARD_DENY regardless (default-deny wins).
#    These encode the GTFOBins lesson: 'safe' tools with shell-escape hatches.
# ────────────────────────────────────────────────────────────────────────────
_DANGER_SIGNALS: list[tuple[str, "re.Pattern[str]"]] = [
    ("shell-escape flag (-exec/-execdir in find)", re.compile(r'\bfind\b[^|;&]*-exec(dir)?\b')),
    ("awk system()/command", re.compile(r'\bawk\b[^|;&]*\bsystem\s*\(')),
    ("in-file shell escape (!cmd)", re.compile(r'(^|[|;&])\s*(less|more|man|vi|vim|nano)\b')),
    ("tar checkpoint-action (exec hatch)", re.compile(r'\btar\b[^|;&]*--checkpoint-action')),
    ("env var override before command (X=y cmd)", re.compile(r'^[A-Za-z_]\w*=\S+\s+\S')),
    ("output redirect to a path", re.compile(r'(^|[^0-9<>])>{1,2}\s*\S')),
    ("sudo / privilege escalation", re.compile(r'\bsudo\b|\bsu\b\s')),
    ("background/detach (&)", re.compile(r'&\s*$')),
    ("write flag on normally-read tool", re.compile(r'\bgit\b[^|;&]*\b(push|reset\s+--hard|clean\s+-\S*f)')),
    # mv touching a system dir, /tmp, or /dev (incl. /dev/null = destroy).
    # Match a system path ANYWHERE in the mv command: moving INTO them
    # (overwrite system file) and OUT of them (removing a system file) are
    # both worth a conscious Yes.
    ("mv touches system dir / /tmp / /dev",
     re.compile(r'\bmv\b[^|;&]*\s(/etc|/usr|/bin|/sbin|/boot|/lib|/lib64|/sys|/proc|/dev|/root|/opt|/var|/tmp)(/|\s|$)')),
    # cp with force flag (explicit overwrite intent).
    ("cp force-overwrite (-f)",
     re.compile(r'\bcp\b[^|;&]*\s-\S*f')),
    # cp writing into a system dir (overwriting a system file). Note: cp
    # overwriting a plain file in the working dir is NOT detectable from the
    # command string alone and is deliberately allowed (low risk).
    ("cp into system dir",
     re.compile(r'\bcp\b[^|;&]*\s(/etc|/usr|/bin|/sbin|/boot|/lib|/lib64|/sys|/proc|/dev|/root|/opt|/var)(/|\s|$)')),
    ("rm recursive/force/wildcard/system-path",
     re.compile(r'\brm\b[^|;&]*(\s-\S*[rf]|\s\*|\s/(etc|usr|bin|sbin|boot|lib|sys|proc|dev|root|opt|var|home)\b|\s~)')),
    ("chmod/chown recursive or system path",
     re.compile(r'\bch(mod|own)\b[^|;&]*(\s-\S*r|\s/(etc|usr|bin|sbin|boot|lib|sys|proc|dev|root|opt|var)\b)')),
]


# ────────────────────────────────────────────────────────────────────────────
# 3. DEFAULT ALLOWLIST — the release floor of known-safe binaries. Runtime
#    additions live in the DB and are merged in via analyze(extra_allow=...).
#    Deliberately conservative: mostly read-only / inspection tools. Anything
#    not here is HARD_DENY by default.
# ────────────────────────────────────────────────────────────────────────────
DEFAULT_ALLOWLIST: frozenset[str] = frozenset({
    # ALLOW: inert read-only inspection tools. Cannot execute code, touch the
    # network, or write arbitrary files. Dangerous-but-useful tools live in
    # _DEFAULT_CONSENT; unknown binaries are default-denied.
    "base64", "basename", "cat", "cmp", "column", "comm", "cut", "date",
    "df", "diff", "dirname", "du", "echo", "egrep", "expand", "false",
    "fgrep", "file", "fold", "free", "grep", "head", "hexdump", "hostname",
    "htop", "id", "join", "jq", "ls", "lsblk", "lscpu", "md5sum", "mktemp",
    "nl", "paste", "printf", "ps", "pwd", "readlink", "realpath", "rev",
    "rg", "seq", "sha256sum", "sleep", "stat", "strings", "tac", "tail",
    "test", "top", "tree", "tr", "true", "type", "uname", "uniq", "uptime",
    "wc", "which", "whoami", "xxd", "yes",
})


# ────────────────────────────────────────────────────────────────────────────
# 3b. CONSENT TIER — legitimate but weaponizable. These run ONLY after a
#     conscious human Yes. Catastrophic forms stay HARD_DENY via the haram
#     denylist (checked FIRST), so CONSENT can never launder a haram command.
# ────────────────────────────────────────────────────────────────────────────
_DEFAULT_CONSENT: frozenset[str] = frozenset({
    # write / mutate filesystem
    "mv", "cp", "rm", "mkdir", "touch", "tee", "chmod", "chown", "ln",
    "split", "sort",
    # archives (write files; tar --checkpoint-action=exec caught by danger)
    "tar", "zip", "unzip", "gzip", "gunzip",
    # GTFOBins-class: hidden exec/write hatches
    "sed", "awk", "find", "less", "more", "git", "env",
    # system / service / logs
    "systemctl", "journalctl",
    # network diagnostics (outbound channel — possible exfil)
    "dig", "host", "nslookup", "ping", "ip", "ss", "netstat", "ethtool",
    "iw", "iwconfig", "nmcli",
    # full HTTP clients — needed sometimes, always with a conscious Yes.
    # curl|sh / wget|sh stay HARD_DENY via the haram denylist (checked first).
    "curl", "wget",
})

# Interpreters: their whole purpose is arbitrary code execution, which voids
# every other guarantee. HARD_DENY, with ONE inert carve-out: pure version/help.
_INTERPRETERS: frozenset[str] = frozenset({"python", "python3"})
_VERSION_HELP_FLAGS: frozenset[str] = frozenset({"--version", "-V", "-h", "--help"})

# pip: sub-command sensitive. Read-only queries ALLOW; fetch/run code CONSENT.
_PIP_BINS: frozenset[str] = frozenset({"pip", "pip3"})
_PIP_READONLY_SUB: frozenset[str] = frozenset({"list", "show", "freeze", "check", "help"})
_PIP_WRITE_SUB: frozenset[str] = frozenset({"install", "uninstall", "download", "wheel"})

# git: sub-command sensitive. Pure inspection sub-commands with no write
# flags → ALLOW. Anything unrecognized → CONSENT (fail-safe: existing
# CONSENT-tier behavior). The write-flag danger signal (git push/reset
# --hard/clean -f) still runs independently and can escalate even a
# read-only-looking sub-command.
_GIT_READONLY_SUB: frozenset[str] = frozenset({
    "log", "show", "status", "diff", "branch", "tag", "remote",
    "rev-parse", "rev-list", "describe", "ls-files", "ls-tree",
    "blame", "shortlog", "reflog", "stash",  # stash list/show only when no write args
    "grep", "cat-file", "version",
})
# v1.23.91: git option checks work on parsed options: bundled short flags
# are split (-Df = -D -f) and a long option matches when it is a prefix of
# a listed name (git accepts unique abbreviations: --open = --open-files-in-pager).
# Options that write a file or start a program, on any read-only sub-command:
_GIT_EXEC_WRITE_LONG: frozenset[str] = frozenset({
    "output", "ext-diff", "open-files-in-pager",
})
# Per sub-command: options that write (refs, config) or start an editor.
_GIT_BRANCH_WRITE_SHORT = frozenset("dDmMcCfut")
_GIT_BRANCH_WRITE_LONG: frozenset[str] = frozenset({
    "delete", "move", "copy", "force", "set-upstream", "set-upstream-to",
    "unset-upstream", "edit-description", "create-reflog", "track",
    "no-track", "recurse-submodules",
})
_GIT_TAG_WRITE_SHORT = frozenset("asuFmefd")
_GIT_TAG_WRITE_LONG: frozenset[str] = frozenset({
    "annotate", "sign", "local-user", "file", "message", "edit", "cleanup",
    "create-reflog", "trailer", "force", "delete",
})
# Options that put 'git branch' / 'git tag' in list mode (names are then
# patterns, nothing is created). --sort/--format/--column do NOT.
_GIT_BRANCH_LIST_SHORT = frozenset("larv")
_GIT_BRANCH_LIST_LONG: frozenset[str] = frozenset({
    "list", "all", "remotes", "verbose", "contains", "no-contains",
    "merged", "no-merged", "points-at", "show-current",
})
_GIT_TAG_LIST_SHORT = frozenset("lnv")
_GIT_TAG_LIST_LONG: frozenset[str] = frozenset({
    "list", "contains", "no-contains", "merged", "no-merged", "points-at", "verify",
})


def _git_opts(rest) -> tuple:
    """(short option letters, long option names, words) of the arguments
    after a git sub-command. Everything after '--' is a word."""
    shorts: set = set()
    longs: list = []
    words: list = []
    for k, t in enumerate(rest):
        if t == "--":
            words.extend(rest[k + 1:])
            break
        if t.startswith("--"):
            longs.append(t[2:].split("=", 1)[0])
        elif t.startswith("-") and len(t) > 1:
            shorts.update(t[1:])
        else:
            words.append(t)
    return shorts, longs, words


def _long_hit(longs, names) -> bool:
    """A given long option names (or abbreviates) one of `names`."""
    return any(b and any(nm.startswith(b) for nm in names) for b in longs)


# sed: -n makes it a print-only pipeline (no in-place edits, no writes).
# ALLOW only when -n is present AND no -i / --in-place (the mutating flag).
_SED_INPLACE_FLAGS: frozenset[str] = frozenset({"-i", "--in-place"})

# awk: safe as a stream processor. system() is already HARD_DENY via the
# danger regex; explicit inline-edit flag (-i) and script-file (-f) can
# hide arbitrary code / mutations, so those escalate to CONSENT.
_AWK_UNSAFE_FLAGS: frozenset[str] = frozenset({"-i", "--in-place", "-f", "--file"})


def _args_after_binary(segment: str):
    """Tokens after the leading binary (ENV=val assignments skipped). Returns
    None on tokenize failure or no binary (caller fails closed)."""
    try:
        tokens = shlex.split(segment, comments=False, posix=True)
    except ValueError:
        return None
    idx = 0
    while idx < len(tokens) and re.fullmatch(r'[A-Za-z_]\w*=.*', tokens[idx]):
        idx += 1
    if idx >= len(tokens):
        return None
    return tokens[idx + 1:]


# Benign pre-command flags that take a PATH value (chdir / dir redirect).
# git accepts these BEFORE the sub-command; they execute nothing, so they are
# skipped (along with the value they consume) when locating the sub-command.
_GIT_PRECMD_PATH_FLAGS: frozenset[str] = frozenset({
    "-C", "--git-dir", "--work-tree", "--namespace", "--super-prefix",
})
# Pre-command flags that inject config / can execute code (git -c
# core.pager=..., -c core.sshCommand=..., alias.*, --config-env). These force
# CONSENT even with a read-only sub-command, since git's pager/alias machinery
# can run arbitrary commands.
_GIT_PRECMD_DANGER_FLAGS: frozenset[str] = frozenset({
    "-c", "--config-env",
})


def _git_verdict(args) -> "Verdict":
    """Classify a git call. Read-only sub-command with no write flags -> ALLOW;
    everything else -> CONSENT (fail-safe).

    Pre-command flags are parsed the way git accepts them (BEFORE the
    sub-command). Benign path flags (-C <path>, --git-dir <path>, --work-tree
    <path>, ...) are skipped together with the value they consume, so
    'git -C /repo log' correctly resolves to sub-command 'log'. Config /
    code-injection flags (-c ..., --config-env) force CONSENT even for a
    read-only sub-command. Write-mutating flags (git branch -D/-M/-c/-C ...)
    are checked ONLY after the sub-command, so a benign pre-command -C no
    longer masquerades as a branch-copy write. Any parsing ambiguity falls
    through to CONSENT, never ALLOW.
    """
    subcmd = None
    subcmd_idx = -1
    i = 0
    n = len(args)
    while i < n:
        t = args[i]
        if not t.startswith('-'):
            subcmd = t
            subcmd_idx = i
            break
        base = t.split('=', 1)[0]
        # config / code-injection pre-command flags -> always CONSENT.
        # t[:2] == '-c' catches '-c', '-c name=val', and attached '-cname=val'
        # (lowercase c only; '-C' is the benign chdir flag handled below).
        if base in _GIT_PRECMD_DANGER_FLAGS or t[:2] == '-c':
            return Verdict.CONSENT
        if t.startswith("--exec-path="):
            return Verdict.CONSENT      # v1.23.91: runs git programs from that dir
        # benign path-taking pre-command flags: skip the flag and its value.
        if base in _GIT_PRECMD_PATH_FLAGS:
            i += 1 if '=' in t else 2   # glued '--flag=val' is one token
            continue
        # any other pre-command flag (--paginate, --no-pager, --bare, ...)
        i += 1

    if subcmd is None:
        # 'git' alone or only flags -- no side effect but no useful work either.
        if any(t in _VERSION_HELP_FLAGS for t in args):
            return Verdict.ALLOW
        return Verdict.CONSENT
    if subcmd not in _GIT_READONLY_SUB:
        return Verdict.CONSENT
    rest = args[subcmd_idx + 1:]
    shorts, longs, words = _git_opts(rest)
    # --output writes a file, --ext-diff runs the external diff program,
    # -O / --open-files-in-pager (git grep) runs a program.
    if _long_hit(longs, _GIT_EXEC_WRITE_LONG) or (subcmd == "grep" and "O" in shorts):
        return Verdict.CONSENT
    # Sub-commands that are read-only only in some forms.
    if subcmd == "stash" and (not rest or rest[0] not in ("list", "show")):
        return Verdict.CONSENT          # bare stash = push; pop/drop/clear write
    if subcmd == "remote" and ("--" in rest or (words and words[0] not in ("show", "get-url"))):
        return Verdict.CONSENT          # add/remove/rename/set-url/update/prune write
    if subcmd == "reflog" and rest and rest[0] in ("expire", "delete", "write", "drop"):
        return Verdict.CONSENT          # removes the history used to recover commits
    if subcmd == "branch":
        if (shorts & _GIT_BRANCH_WRITE_SHORT) or _long_hit(longs, _GIT_BRANCH_WRITE_LONG):
            return Verdict.CONSENT
        listing = bool(shorts & _GIT_BRANCH_LIST_SHORT) or any(
            b in _GIT_BRANCH_LIST_LONG for b in longs)
        if words and not listing:
            return Verdict.CONSENT      # 'git branch x' creates
    if subcmd == "tag":
        if (shorts & _GIT_TAG_WRITE_SHORT) or _long_hit(longs, _GIT_TAG_WRITE_LONG):
            return Verdict.CONSENT      # -a annotates (creates) for tag
        listing = bool(shorts & _GIT_TAG_LIST_SHORT) or any(
            b in _GIT_TAG_LIST_LONG for b in longs)
        if words and not listing:
            return Verdict.CONSENT      # 'git tag v1' creates
    return Verdict.ALLOW


# v1.23.88: a sed script runs without approval only when every command in it
# is a read-only one: addresses + p P = l q Q d D n N h H g G x z, braces,
# and s/// with print-only flags. Anything else (e, w, W, r, R, the e/w
# flags of s///, a, i, c, y, labels and branches) needs approval: GNU sed's
# e runs a shell command and w/W/r/R touch files.
def _sed_address(script: str, i: int) -> Optional[int]:
    """End of one sed address at i (i itself when there is none), or None
    when it is malformed. Forms: N, N~S, $, /re/[IM], \\cREc[IM]."""
    n = len(script)
    if i < n and script[i].isdigit():
        while i < n and script[i].isdigit():
            i += 1
        if i < n and script[i] == "~":
            i += 1
            while i < n and script[i].isdigit():
                i += 1
        return i
    if i < n and script[i] == "$":
        return i + 1
    if i < n and script[i] in "/\\":
        if script[i] == "\\":
            if i + 1 >= n or script[i + 1] in "\\\n":
                return None
            delim, i = script[i + 1], i + 2
        else:
            delim, i = "/", i + 1
        while i < n and script[i] != delim:
            if script[i] == "\n":
                return None
            i += 2 if script[i] == "\\" else 1
        if i >= n:
            return None
        i += 1
        while i < n and script[i] in "IM":
            i += 1
        return i
    return i


def _sed_s_command(script: str, i: int) -> Optional[int]:
    """End of an s/// command starting at i (on the 's'), or None when it is
    malformed or uses a flag that writes or executes (w, W, e): only
    g p i I m M and digits are accepted."""
    n = len(script)
    i += 1
    if i >= n or script[i] in "\\\n":
        return None
    delim = script[i]
    i += 1
    for _part in range(2):
        while i < n and script[i] != delim:
            if script[i] == "\\":
                i += 2
                continue
            if script[i] == "\n":
                return None
            i += 1
        if i >= n:
            return None
        i += 1
    while i < n and script[i] in "gpiImM0123456789":
        i += 1
    return i


def _sed_script_is_readonly(script: str) -> bool:
    """True when every command of the sed script only prints or moves text
    (v1.23.91: a small parser instead of one regex): addresses + p P l D d
    n N h H g G x z = q Q, braces, comments, and s/// with print-only flags.
    e, w, W, r, R, a, i, c, y, labels, branches and anything unparsed are
    not read-only."""
    i, n = 0, len(script)
    while True:
        while i < n and script[i] in " \t\n;}":
            i += 1
        if i >= n:
            return True
        if script[i] == "#":
            end = script.find("\n", i)
            i = n if end == -1 else end
            continue
        j = _sed_address(script, i)
        if j is None:
            return False
        if j != i:
            k = j
            while k < n and script[k] in " \t":
                k += 1
            if k < n and script[k] == ",":
                k += 1
                while k < n and script[k] in " \t":
                    k += 1
                if k < n and script[k] in "+~":
                    k += 1
                    m = k
                    while k < n and script[k].isdigit():
                        k += 1
                    if k == m:
                        return False
                else:
                    k2 = _sed_address(script, k)
                    if k2 is None or k2 == k:
                        return False
                    k = k2
            j = k
        while j < n and script[j] in " \t":
            j += 1
        if j < n and script[j] == "!":
            j += 1
            while j < n and script[j] in " \t":
                j += 1
        if j >= n:
            return False
        c = script[j]
        if c == "s":
            k = _sed_s_command(script, j)
            if k is None:
                return False
            i = k
        elif c in "pPDdnNhHgGxz={":
            i = j + 1
        elif c in "lqQ":
            i = j + 1
            while i < n and script[i] in " \t":
                i += 1
            while i < n and script[i].isdigit():
                i += 1
        else:
            return False


_SED_LONG_OK = frozenset({"--quiet", "--silent", "--regexp-extended", "--separate",
                          "--null-data", "--zero-terminated", "--posix", "--debug",
                          "--sandbox", "--unbuffered", "--follow-symlinks"})


def _sed_verdict(args) -> "Verdict":
    """Classify a sed call. ALLOW only with no -i / -f and
    every script read-only (_sed_script_is_readonly). Anything else, or
    anything unclear, is CONSENT."""
    has_n = False
    scripts: list[str] = []
    explicit = False          # a script came from -e / --expression
    positional: list[str] = []
    i, n = 0, len(args)
    while i < n:
        t = args[i]
        if t == "--":
            positional.extend(args[i + 1:])
            break
        if t.startswith("--"):
            base, eq, val = t.partition("=")
            if base == "--expression":
                if eq:
                    scripts.append(val)
                elif i + 1 < n:
                    scripts.append(args[i + 1]); i += 1
                else:
                    return Verdict.CONSENT
                explicit = True
            elif base in ("--quiet", "--silent"):
                has_n = True
            elif base == "--line-length":
                # v1.23.91: takes a value; without '=' it is the next word
                # (it used to be read as the script, hiding the real one).
                if not eq:
                    i += 1
            elif base not in _SED_LONG_OK:
                return Verdict.CONSENT     # --in-place, --file, unknown
            i += 1
            continue
        if t.startswith("-") and len(t) > 1:
            k = 1
            while k < len(t):
                ch = t[k]
                if ch in "if":
                    return Verdict.CONSENT     # in-place edit / script file
                if ch == "n":
                    has_n = True
                elif ch == "e":
                    rest = t[k + 1:]
                    if rest:
                        scripts.append(rest)
                    elif i + 1 < n:
                        scripts.append(args[i + 1]); i += 1
                    else:
                        return Verdict.CONSENT
                    explicit = True
                    break
                elif ch == "l":
                    if not t[k + 1:]:
                        i += 1             # -l N takes a value
                    break
                elif ch not in "Esruz":
                    return Verdict.CONSENT
                k += 1
            i += 1
            continue
        positional.append(t)
        i += 1
    if not explicit:
        if not positional:
            return Verdict.CONSENT
        scripts.append(positional[0])
    # v1.23.91: -n is no longer required - without it sed also only prints
    # to stdout; what can write or execute is in the script and the flags.
    if all(_sed_script_is_readonly(sc) for sc in scripts):
        return Verdict.ALLOW
    return Verdict.CONSENT


# v1.23.88: an awk program runs without approval only when it cannot run a
# command or write a file: no pipe (| other than ||), no system(), no
# getline, no print/printf redirect (> or >>), no @load/@include.
_AWK_UNSAFE_PROG = re.compile(r"\bsystem\b|\bgetline\b|@")
# After strings and regex literals are blanked: a '/' starts a regex literal
# where an operand is expected (after these characters, or at the start).
_AWK_REGEX_AFTER = frozenset("(,~!{};&|=<>?:+-*%^\n")


def _awk_code(prog: str) -> Optional[str]:
    """v1.23.91: the program with string and regex literals blanked out, so
    '>' ';' '{' '|' inside them are not read as code; None when a literal is
    unterminated."""
    out = []
    i, n = 0, len(prog)
    last = ""
    while i < n:
        c = prog[i]
        if c == '"':
            j = i + 1
            while j < n and prog[j] != '"':
                if prog[j] == "\\":
                    j += 1
                elif prog[j] == "\n":
                    return None
                j += 1
            if j >= n:
                return None
            out.append('""')
            i, last = j + 1, '"'
            continue
        if c == "/" and (last == "" or last in _AWK_REGEX_AFTER):
            j = i + 1
            while j < n and prog[j] != "/":
                if prog[j] == "\\":
                    j += 1
                elif prog[j] == "\n":
                    return None
                j += 1
            if j >= n:
                return None
            out.append("//")
            i, last = j + 1, "/"
            continue
        if c == "#":
            end = prog.find("\n", i)
            i = n if end == -1 else end
            continue
        out.append(c)
        if not c.isspace():
            last = c
        i += 1
    return "".join(out)


def _awk_writes(code: str) -> bool:
    """A print/printf whose statement has a '>' outside parentheses (output
    redirect: > or >>), or a pipe anywhere ('|' that is not '||')."""
    if "|" in code.replace("||", ""):
        return True
    for m in re.finditer(r"\bprintf?\b", code):
        depth = 0
        for ch in code[m.end():]:
            if ch in ";}\n{":
                if depth == 0:
                    break
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == ">" and depth == 0:
                return True
    return False
_AWK_VALUE_FLAGS = frozenset({"-v", "-F"})


def _awk_verdict(args) -> "Verdict":
    """Classify an awk call. ALLOW only when no flag loads code or edits in
    place (-f, -i, -E, -l, unknown long flags) and the program text cannot
    run a command or write a file (_AWK_UNSAFE_PROG, any single |)."""
    programs: list[str] = []
    explicit = False
    positional: list[str] = []
    i, n = 0, len(args)
    while i < n:
        t = args[i]
        if t == "--":
            positional.extend(args[i + 1:])
            break
        if t.startswith("--"):
            base, eq, val = t.partition("=")
            if base == "--source":
                if eq:
                    programs.append(val)
                elif i + 1 < n:
                    programs.append(args[i + 1]); i += 1
                explicit = True
            elif base in ("--assign", "--field-separator"):
                if not eq:
                    i += 1
            elif base not in ("--posix", "--traditional", "--re-interval",
                              "--characters-as-bytes", "--sandbox", "--use-lc-numeric"):
                return Verdict.CONSENT
            i += 1
            continue
        if t.startswith("-") and len(t) > 1:
            flag = t[:2]
            if flag in _AWK_VALUE_FLAGS:
                if len(t) == 2:
                    i += 1
            elif flag == "-e":
                if len(t) > 2:
                    programs.append(t[2:])
                elif i + 1 < n:
                    programs.append(args[i + 1]); i += 1
                explicit = True
            elif t not in ("-b", "-c", "-P", "-r", "-S", "-N", "-O"):
                return Verdict.CONSENT     # -f -i -E -l and anything unknown
            i += 1
            continue
        positional.append(t)
        i += 1
    if not explicit:
        if not positional:
            return Verdict.CONSENT
        programs.append(positional[0])
    for prog in programs:
        code = _awk_code(prog)
        if code is None or _awk_writes(code) or _AWK_UNSAFE_PROG.search(code):
            return Verdict.CONSENT
    return Verdict.ALLOW


# v1.23.91: rg options that start another program, checked on the parsed
# arguments (quotes cannot hide them): --pre runs a preprocessor on every
# searched file, --hostname-bin runs a program for hyperlinks.
_RG_EXEC_LONG: frozenset[str] = frozenset({"--pre", "--hostname-bin"})


def _rg_verdict(args) -> "Verdict":
    for t in args:
        if t == "--":
            break
        if t.split("=", 1)[0] in _RG_EXEC_LONG:
            return Verdict.CONSENT
    return Verdict.ALLOW


def _pip_verdict(args) -> "Verdict":
    """Classify a pip/pip3 call. Anti-bypass: scan ALL tokens; the first that
    does NOT start with '-' is the sub-command (flags can be injected before it,
    e.g. `pip -v install x`). Fail-safe: unknown/missing sub-command -> CONSENT;
    only explicitly read-only sub-commands -> ALLOW."""
    subcmd = None
    sub_i = None
    for i, t in enumerate(args):
        if not t.startswith('-'):
            subcmd = t
            sub_i = i
            break
    if subcmd is None:
        if any(t in _VERSION_HELP_FLAGS for t in args):
            return Verdict.ALLOW
        return Verdict.CONSENT
    if subcmd == 'config':
        rest = args[sub_i + 1:]
        action = next((x for x in rest if not x.startswith('-')), None)
        if action in {'set', 'unset', 'edit'}:
            return Verdict.CONSENT
        if action == 'get' or '--list' in rest:
            return Verdict.ALLOW
        return Verdict.CONSENT
    if subcmd in _PIP_READONLY_SUB:
        return Verdict.ALLOW
    if subcmd in _PIP_WRITE_SUB:
        return Verdict.CONSENT
    return Verdict.CONSENT



# Separator / quote / redirect chars via chr() so THIS module carries no
# bare shell metacharacters and stays editable under the very guard it
# powers. 59 semicolon 124 pipe 38 amp 62 gt 60 lt 39 squote 34 dquote 92 bsl
_SEMI, _PIPE, _AMP = chr(59), chr(124), chr(38)
_GT, _LT = chr(62), chr(60)
_SQ, _DQ, _BSL = chr(39), chr(34), chr(92)
_SEPARATORS = frozenset({_SEMI, _PIPE, _AMP})

_NL = chr(10)
_CR = chr(13)
_HASH = chr(35)
# Here-document operator (v1.23.91: strict). Only these delimiter forms are
# understood: WORD, 'WORD', "WORD", \WORD with WORD = letters, digits, _.
# The word must end at a blank, an operator, a CR or the end of the line.
# Any other '<<' (not '<<<') is fail-closed: sh joins mixed quoting,
# backslashes and line continuations into one delimiter word, and a body
# read with the wrong delimiter would hide the commands after it.
_HEREDOC = re.compile(
    r"<<(-?)[ \t]*(?:'([A-Za-z0-9_]+)'|\"([A-Za-z0-9_]+)\"|\\([A-Za-z0-9_]+)|([A-Za-z0-9_]+))"
    r"(?=[ \t\n\r;&|<>()]|$)")
_WORD_BREAK = frozenset(" \t\n;&|()<>")


def _split_segments(command):
    """Quote-aware command splitter. Splits on the statement separator,
    the pipe / amp separators and (v1.23.88) the newline when UNQUOTED,
    but never inside quotes nor when the amp forms a file-descriptor
    redirect (an fd redirect). /bin/sh runs each line as its own command,
    so a line is a segment like any other.
    Here-document bodies (<<WORD ... WORD) are data, not commands: they are
    skipped up to the delimiter line and are not segments.
    v1.23.91: an unquoted '#' that starts a word is a comment up to the end
    of the line (sh ignores it, so quotes or '<<' inside it must not steer
    the splitter); a '<<' whose delimiter is not a plain word fails closed.
    Redirects are kept in each segment so danger-signals still fire.
    Returns a list of segment strings, or None on an unterminated quote or
    here-document or an unsupported here-document form (caller treats None
    as fail-closed)."""
    segs = []
    buf = []
    quote = None
    heredocs = []      # pending (delimiter, strip_tabs, unquoted) on the current line
    i = 0
    n = len(command)
    while i != n:
        c = command[i]
        if quote is not None:
            buf.append(c)
            if c == quote:
                quote = None
            i = i + 1
            continue
        if c == _SQ or c == _DQ:
            quote = c
            buf.append(c)
            i = i + 1
            continue
        if c == _BSL and i + 1 != n:
            buf.append(c)
            buf.append(command[i + 1])
            i = i + 2
            continue
        if c == _HASH and (i == 0 or command[i - 1] in _WORD_BREAK):
            # comment: skip to (not past) the end of the line
            end = command.find(_NL, i)
            i = n if end == -1 else end
            continue
        if c == _LT:
            if command.startswith(_LT * 3, i):      # <<< here-string: plain data
                buf.append(_LT * 3)
                i = i + 3
                continue
            if command.startswith(_LT * 2, i):
                m = _HEREDOC.match(command, i)
                if not m:
                    return None                     # unsupported here-document form
                word = next(g for g in m.groups()[1:] if g is not None)
                end = m.end()
                if end < n and command[end] == _CR:  # CRLF script: sh keeps the CR
                    word = word + _CR
                    end = end + 1
                heredocs.append((word, bool(m.group(1)), m.group(5) is not None))
                buf.append(command[i:end])
                i = end
                continue
        if c == _NL:
            seg = ''.join(buf).strip()
            if seg:
                segs.append(seg)
            buf = []
            i = i + 1
            # skip each pending here-document body, delimiter line included
            for word, strip_tabs, unquoted in heredocs:
                while True:
                    if i >= n:
                        return None          # body never closed: fail closed
                    end = command.find(_NL, i)
                    line = command[i:] if end == -1 else command[i:end]
                    i = n if end == -1 else end + 1
                    if (line.lstrip(chr(9)) if strip_tabs else line) == word:
                        break
                    # bash joins backslash-newline inside an unquoted body,
                    # so its delimiter line can differ from ours: fail closed.
                    if unquoted and line.endswith(_BSL):
                        return None
            heredocs = []
            continue
        if c in _SEPARATORS:
            prev = command[i - 1] if i != 0 else ''
            nxt = command[i + 1] if i + 1 != n else ''
            if c == _AMP and (prev == _GT or prev == _LT):
                buf.append(c)
                i = i + 1
                continue
            if (c == _PIPE or c == _AMP) and nxt == c:
                i = i + 1
            seg = ''.join(buf).strip()
            if seg:
                segs.append(seg)
            buf = []
            i = i + 1
            continue
        buf.append(c)
        i = i + 1
    if quote is not None or heredocs:
        return None
    seg = ''.join(buf).strip()
    if seg:
        segs.append(seg)
    return segs

# Shell metacharacters that split a command into independently-evaluated
# segments. We split on these (outside of quotes — shlex handles quoting).
_CHAIN_SPLIT = None  # deprecated: replaced by quote-aware _split_segments

# Command/process substitution — if present we cannot safely reason about the
# inner command with shlex alone, so we FAIL CLOSED on it (treat as suspicious).
_SUBSTITUTION = re.compile(r'\$\([^)]*\)|`[^`]*`|<\([^)]*\)|>\([^)]*\)')


def _normalize(command: str) -> str:
    return re.sub(r'\s+', ' ', command.strip().lower())


def _check_haram(text: str) -> Optional[str]:
    """Return the reason string if `text` matches any haram pattern, else None."""
    for reason, pat in _HARAM_PATTERNS:
        if pat.search(text):
            return reason
    return None


# v1.23.93: a binary given with a path runs the file at that path, so the
# name alone is not enough: only these directories count as the real
# program (system dirs and Syne's own venv). v1.23.95: ~/.local/bin is no
# longer trusted (the syne user can write there); its 'syne' symlink still
# passes because the file it points to is in the venv.
_TRUSTED_BIN_DIRS: frozenset[str] = frozenset(
    os.path.realpath(d) for d in (
        "/usr/bin", "/bin", "/usr/sbin", "/sbin", "/usr/local/bin", "/usr/local/sbin",
        os.path.dirname(sys.executable or "/usr/bin/python3"),
    ))
_HOME_VAR = re.compile(r"^(?:\$HOME|\$\{HOME\})(?=/)")


def _first_token(segment: str) -> Optional[str]:
    """The leading command word of a segment as written (after VAR=value)."""
    try:
        tokens = shlex.split(segment, comments=False, posix=True)
    except ValueError:
        return None
    idx = 0
    while idx < len(tokens) and re.fullmatch(r'[A-Za-z_]\w*=.*', tokens[idx]):
        idx += 1
    return tokens[idx] if idx < len(tokens) else None


_AUTO = object()


def _path_untrusted(segment: str, pin=_AUTO) -> bool:
    """The command word has a path outside _TRUSTED_BIN_DIRS (./x, /tmp/x,
    a relative dir/x): the file there is not the allowlisted program."""
    tok = _first_token(segment)
    if not tok or "/" not in tok:
        return False
    # $HOME/x is read like ~/x (v1.23.95: it was always denied, ~ was not)
    path = os.path.expanduser(_HOME_VAR.sub("~", tok))
    if not os.path.isabs(path):
        return True
    if os.path.realpath(os.path.dirname(path)) in _TRUSTED_BIN_DIRS:
        return False
    # v1.23.97: analyze() resolves the link once and passes it in, so the
    # verdict and the path that runs come from the same resolution.
    return (_symlink_target(segment) if pin is _AUTO else pin) is None


def _symlink_target(segment: str) -> Optional[str]:
    """The trusted program a command word outside _TRUSTED_BIN_DIRS links to
    (~/.local/bin/syne -> the venv's syne), or None. Only under the same
    name: the rules are picked by the name written ('ls' -> /usr/bin/rm
    would be judged as ls). v1.23.96. v1.23.97: the command then runs this
    path (Analysis.run_command), so a link swapped after the check runs
    nothing else."""
    tok = _first_token(segment)
    if not tok or "/" not in tok:
        return None
    path = os.path.expanduser(_HOME_VAR.sub("~", tok))
    if not os.path.isabs(path) or os.path.realpath(os.path.dirname(path)) in _TRUSTED_BIN_DIRS:
        return None
    real = os.path.realpath(path)
    if (os.path.dirname(real) in _TRUSTED_BIN_DIRS
            and os.path.basename(real) == os.path.basename(path)):
        return real
    return None


# Leading VAR=value words (plain, unquoted) and the command word as written.
_RAW_HEAD = re.compile(r"(\s*(?:[A-Za-z_]\w*=[^\s'\"\\;&|<>()]*\s+)*)([^\s'\"\\;&|<>()]+)")


def _pin_command(command: str, segs: list, pins: dict) -> Optional[str]:
    """v1.23.97: the command with the command word of each segment in `pins`
    (segment index -> resolved path) replaced by that path, so the program
    run is the one that was checked even if the link changes afterwards.
    None when a symlinked word cannot be located in the raw text (quoted
    word, segment not found): the command must not run."""
    if not pins:
        return command
    out, pos = [], 0
    for k, seg in enumerate(segs[:max(pins) + 1]):
        at = command.find(seg, pos)
        if at < 0:
            return None
        if k in pins:
            m = _RAW_HEAD.match(seg)
            if not m or m.group(2) != _first_token(seg):
                return None
            out.append(command[pos:at] + m.group(1) + shlex.quote(pins[k]))
            pos = at + m.end()
        else:
            out.append(command[pos:at + len(seg)])
            pos = at + len(seg)
    out.append(command[pos:])
    return "".join(out)


def _first_binary(segment: str) -> Optional[str]:
    """Extract the leading binary name of a segment via shlex. Returns None on
    tokenize failure (caller treats None as fail-closed). Strips a leading
    ENV=val assignment so 'FOO=bar ls' resolves to 'ls' (the assignment itself
    is separately flagged as a danger signal)."""
    try:
        tokens = shlex.split(segment, comments=False, posix=True)
    except ValueError:
        return None
    # drop leading VAR=value assignments
    idx = 0
    while idx < len(tokens) and re.fullmatch(r'[A-Za-z_]\w*=.*', tokens[idx]):
        idx += 1
    if idx >= len(tokens):
        return None
    binary = tokens[idx]
    # normalize a path form (/usr/bin/rm -> rm) so allowlist keys stay simple
    binary = binary.rsplit('/', 1)[-1]
    return binary or None


# Characters an allowlist entry may never contain: an entry is a binary or a
# binary + leading arguments, never a shell construct.
_ENTRY_FORBIDDEN = re.compile(r"[;&|<>`$()\\\n\r*?\[\]{}'\"#~]")


def parse_allow_entry(entry) -> Optional[tuple]:
    """(binary, leading args) of a runtime allowlist entry, or None when it is
    not a valid entry. 'rg' -> ('rg', ()); 'syne memory kg-build' ->
    ('syne', ('memory', 'kg-build')). A path form keeps only the basename
    of the binary ('/usr/bin/rg' -> 'rg')."""
    text = str(entry or "").strip()
    if not text or _ENTRY_FORBIDDEN.search(text):
        return None
    toks = text.split()
    binary = toks[0].rsplit("/", 1)[-1]
    if not binary:
        return None
    return binary, tuple(toks[1:])


def allow_entry_note(entry) -> str:
    """'' when a runtime allowlist entry changes what can run, else why it
    does not (v1.23.93): the binary already runs freely, or it has its own
    rules (git/sed/awk/rg/pip, interpreters, consent tier) that an entry
    never overrides."""
    parsed = parse_allow_entry(entry)
    if parsed is None:
        return "not a valid entry"
    binary, args = parsed
    if binary in _PIP_BINS or binary in ("git", "sed", "awk", "rg"):
        return (f"'{binary}' has its own built-in rules (read-only forms run, the rest "
                "needs approval); an allowlist entry does not change them")
    if binary in _INTERPRETERS or binary in _DEFAULT_CONSENT:
        return (f"'{binary}' always needs approval (it can run code or reach the "
                "network); an allowlist entry does not change that")
    if args and binary in DEFAULT_ALLOWLIST:
        return f"every '{binary}' command already runs; the arguments add nothing"
    return ""


def normalize_allow_entry(entry) -> Optional[str]:
    """Canonical text of an allowlist entry (single spaces, binary basename),
    or None when invalid."""
    parsed = parse_allow_entry(entry)
    if parsed is None:
        return None
    return " ".join((parsed[0],) + parsed[1])


_REDIRECT_REASON = "output redirect to a path"


def _unquoted_write_redirect(segment: str) -> bool:
    """v1.23.91: True when the segment has an UNQUOTED output redirect to a
    file: >, >>, >|, N>, <> - but not >&N / >&- (fd duplication) and not
    to /dev/null. A '>' inside quotes is data (awk '$3 > 100'), and a
    digit before '>' no longer hides a redirect (1>file writes too)."""
    quote = None
    i, n = 0, len(segment)
    while i < n:
        c = segment[i]
        if quote:
            if c == quote:
                quote = None
            i += 1
            continue
        if c in (_SQ, _DQ):
            quote = c
            i += 1
            continue
        if c == _BSL:
            i += 2
            continue
        if c == _LT and segment.startswith(_LT + _GT, i):
            return True
        if c == _GT:
            j = i + 1
            if j < n and segment[j] == _AMP:
                k = j + 1
                while k < n and segment[k] in " \t":
                    k += 1
                tgt = re.match(r"\d+|-", segment[k:])
                if tgt and (k + tgt.end() >= n or segment[k + tgt.end()] in " \t"):
                    i = k + tgt.end()
                    continue
                return True
            if j < n and segment[j] in (_GT, _PIPE):
                j += 1
            while j < n and segment[j] in " \t":
                j += 1
            k = j
            while k < n and segment[k] not in " \t;&|<>":
                k += 1
            if segment[j:k] != "/dev/null":
                return True
            i = k
            continue
        i += 1
    return False


def _plain(segment: str) -> str:
    """The segment as the program sees its words: quotes removed (shlex),
    lower-cased, single spaces. Flags hidden in quotes ('--pre', "-exec")
    are visible here."""
    try:
        return " ".join(shlex.split(segment, comments=False, posix=True)).lower()
    except ValueError:
        return _normalize(segment)


def _check_danger(segment: str) -> Optional[str]:
    """Danger signals of one RAW segment (v1.23.91: run on the text as typed
    and on its unquoted words; the redirect signal only counts unquoted
    operators)."""
    norm, plain = _normalize(segment), _plain(segment)
    for reason, pat in _DANGER_SIGNALS:
        if reason == _REDIRECT_REASON:
            continue
        if pat.search(norm) or pat.search(plain):
            return reason
    if _unquoted_write_redirect(segment):
        return _REDIRECT_REASON
    return None


def analyze(
    command: str,
    extra_allow: Optional[Iterable[str]] = None,
    extra_deny_bins: Optional[Iterable[str]] = None,
    extra_deny_patterns: Optional[Iterable[str]] = None,
) -> Analysis:
    """Classify a shell command. Pure, deterministic, fail-closed.

    Args:
        command: the raw shell command string.
        extra_allow: runtime allowlist entries (from the DB table) merged on
                     top of DEFAULT_ALLOWLIST. An entry is a binary ('rg',
                     every use allowed) or a binary with leading arguments
                     ('syne memory kg-build': only commands that start with
                     those exact tokens; anything else from that binary
                     stays denied).

    Returns:
        Analysis(verdict, reason, candidates, segments).
    """
    # ── guard: empty / non-str → deny ──
    if not command or not isinstance(command, str) or not command.strip():
        return Analysis(Verdict.HARD_DENY, "empty command")

    allow = set(DEFAULT_ALLOWLIST)
    prefixes: dict[str, list[tuple]] = {}
    for _entry in (extra_allow or []):
        _parsed = parse_allow_entry(_entry)
        if _parsed is None:
            continue
        if _parsed[1]:
            prefixes.setdefault(_parsed[0], []).append(_parsed[1])
        else:
            allow.add(_parsed[0])

    deny_bins = {str(b).strip().lower().rsplit('/', 1)[-1]
                 for b in (extra_deny_bins or []) if str(b).strip()}
    deny_patterns = [str(pat).strip().lower()
                     for pat in (extra_deny_patterns or []) if str(pat).strip()]

    normalized = _normalize(command)

    # ── Runtime DENYLIST patterns — checked with the hardcoded haram set,
    #    BEFORE allowlist, so they cannot be overridden. Substring match on the
    #    normalized command (owner writes these deliberately). ──
    for pat in deny_patterns:
        if pat in normalized:
            return Analysis(Verdict.HARD_DENY, f"denylist pattern: {pat}",
                            segments=[normalized])

    # ── 1. DENYLIST-HARAM on the WHOLE command first (independent gate) ──
    haram = _check_haram(normalized)
    if haram:
        return Analysis(Verdict.HARD_DENY, f"forbidden: {haram}", segments=[normalized])

    # ── fail-closed: command/process substitution we can't safely reason about ──
    if _SUBSTITUTION.search(command):
        return Analysis(
            Verdict.HARD_DENY,
            "fail-closed: command/process substitution present ($()/backtick/<()) — cannot verify inner command",
            segments=[normalized],
        )

    # ── 2. split into segments; evaluate each; aggregate strictest ──
    raw_segments = _split_segments(command)
    if raw_segments is None:
        return Analysis(Verdict.HARD_DENY, "fail-closed: unterminated quote or unparseable command", segments=[normalized])
    if not raw_segments:
        return Analysis(Verdict.HARD_DENY, "no executable segment found")

    verdict = Verdict.ALLOW
    reasons: list[str] = []
    candidates: list[str] = []
    seg_dump: list[str] = []
    pins: dict[int, str] = {}

    for seg in raw_segments:
        seg_norm = _normalize(seg)
        # v1.23.94: the reason text shows the segment with its original case
        # ('git -C' read like 'git -c'); decisions never used the lowercase.
        seg_show = " ".join(seg.split())
        seg_dump.append(seg_norm)

        # per-segment haram (belt: catches patterns that only exist in a segment)
        seg_haram = _check_haram(seg_norm)
        if seg_haram:
            verdict = _stricter(verdict, Verdict.HARD_DENY)
            reasons.append(f"segment forbidden: {seg_haram} [{seg_show}]")
            continue

        binary = _first_binary(seg)
        if binary is None:
            # tokenize failed OR no binary → fail-closed
            verdict = _stricter(verdict, Verdict.HARD_DENY)
            reasons.append(f"fail-closed: unparseable segment [{seg_show}]")
            continue

        # runtime denylist by binary name — checked BEFORE allowlist so an
        # allowlisted duplicate can never save a denied binary.
        if binary.lower() in deny_bins:
            verdict = _stricter(verdict, Verdict.HARD_DENY)
            reasons.append(f"denylist binary '{binary}' [{seg_show}]")
            continue

        # v1.23.93: './syne', '/tmp/rg' are files of the same name, not the
        # allowlisted programs. Interpreters and consent-tier binaries already
        # need approval whatever the path, so they keep their rules.
        _pin = _symlink_target(seg)
        if _pin is not None:
            pins[len(seg_dump) - 1] = _pin
        _untrusted = _path_untrusted(seg, _pin)
        if _untrusted and binary not in _INTERPRETERS and (
                binary not in _DEFAULT_CONSENT or binary in ("git", "sed", "awk")):
            verdict = _stricter(verdict, Verdict.HARD_DENY)
            reasons.append(f"'{_first_token(seg)}' is outside the system/venv bin "
                           f"directories; call '{binary}' by name [{seg_show}]")
            continue

        # ── interpreters: arbitrary code execution. Only pure version/help
        #    flags are inert; -c, -m, a script, stdin, or a bare REPL are all
        #    HARD_DENY. Runs BEFORE the allowlist check so a stray runtime
        #    allowlist entry cannot re-open the bypass.
        if binary in _INTERPRETERS:
            iargs = _args_after_binary(seg)
            if iargs is None:
                verdict = _stricter(verdict, Verdict.HARD_DENY)
                reasons.append(f"fail-closed: unparseable interpreter segment [{seg_show}]")
                continue
            if iargs and not _untrusted and all(a in _VERSION_HELP_FLAGS for a in iargs):
                reasons.append(f"interpreter '{binary}' version/help only [{seg_show}]")
                continue
            verdict = _stricter(verdict, Verdict.CONSENT)
            reasons.append(f"interpreter '{binary}' executes arbitrary code [{seg_show}]")
            continue

        # ── pip family: sub-command sensitive (read-only ALLOW, else CONSENT).
        if binary in _PIP_BINS:
            pargs = _args_after_binary(seg)
            if pargs is None:
                verdict = _stricter(verdict, Verdict.HARD_DENY)
                reasons.append(f"fail-closed: unparseable pip segment [{seg_show}]")
                continue
            pv = _pip_verdict(pargs)
            verdict = _stricter(verdict, pv)
            reasons.append(f"pip '{binary}' -> {pv.value} [{seg_show}]")
            continue

        # ── git/sed/awk: sub-command / flag sensitive. Pure inspection →
        #    ALLOW; anything mutating → CONSENT. Runs BEFORE the blanket
        #    _DEFAULT_CONSENT check so routine `git log` / `sed -n` /
        #    `awk '{print $1}'` don't gate. Danger signals (write flags on
        #    git, redirects, etc.) still escalate below.
        _tiered = None
        if binary == "git":
            _bargs = _args_after_binary(seg)
            if _bargs is None:
                verdict = _stricter(verdict, Verdict.HARD_DENY)
                reasons.append(f"fail-closed: unparseable git segment [{seg_show}]")
                continue
            _tiered = _git_verdict(_bargs)
        elif binary == "sed":
            _bargs = _args_after_binary(seg)
            if _bargs is None:
                verdict = _stricter(verdict, Verdict.HARD_DENY)
                reasons.append(f"fail-closed: unparseable sed segment [{seg_show}]")
                continue
            _tiered = _sed_verdict(_bargs)
        elif binary == "awk":
            _bargs = _args_after_binary(seg)
            if _bargs is None:
                verdict = _stricter(verdict, Verdict.HARD_DENY)
                reasons.append(f"fail-closed: unparseable awk segment [{seg_show}]")
                continue
            _tiered = _awk_verdict(_bargs)
        elif binary == "rg" and binary in allow:
            _bargs = _args_after_binary(seg)
            if _bargs is None:
                verdict = _stricter(verdict, Verdict.HARD_DENY)
                reasons.append(f"fail-closed: unparseable rg segment [{seg_show}]")
                continue
            _tiered = _rg_verdict(_bargs)

        if _tiered is not None:
            # Danger signals ALSO run so redirect / write-flag patterns can
            # escalate an ALLOW to CONSENT (belt-and-suspenders).
            _danger_reason = _check_danger(seg)
            if _danger_reason:
                _tiered = _stricter(_tiered, Verdict.CONSENT)
            verdict = _stricter(verdict, _tiered)
            reasons.append(
                f"{binary} tiered -> {_tiered.value} [{seg_show}]"
                + (f" (danger: {_danger_reason})" if _danger_reason else "")
            )
            continue

        # ── consent-tier: legitimate but weaponizable → conscious Yes required.
        if binary in _DEFAULT_CONSENT:
            verdict = _stricter(verdict, Verdict.CONSENT)
            reasons.append(f"consent-tier '{binary}' [{seg_show}]")
            continue

        known = binary in allow
        via = None
        if not known and binary in prefixes:
            # v1.23.86: an entry with arguments allows only commands that
            # start with exactly those tokens (a whitelist of sub-commands).
            _pargs = _args_after_binary(seg) or []
            for _p in prefixes[binary]:
                if tuple(_pargs[:len(_p)]) == _p:
                    known, via = True, " ".join((binary,) + _p)
                    break
        danger = _check_danger(seg)

        if not known and binary in prefixes:
            verdict = _stricter(verdict, Verdict.HARD_DENY)
            _allowed = ", ".join("'" + " ".join((binary,) + p) + "'" for p in prefixes[binary])
            reasons.append(f"'{binary}' is allowlisted only as {_allowed} [{seg_show}]")
            if binary not in candidates:
                candidates.append(binary)   # v1.23.93: the owner sees the attempt
        elif not known:
            # DEFAULT-DENY: unknown binary never runs, regardless of danger.
            verdict = _stricter(verdict, Verdict.HARD_DENY)
            reasons.append(f"unknown binary '{binary}' [{seg_show}]")
            if binary not in candidates:
                candidates.append(binary)
        elif danger:
            # allowlisted but weaponizable → escalate to human, never auto-run.
            verdict = _stricter(verdict, Verdict.CONSENT)
            reasons.append(f"allowlisted '{binary}' but danger: {danger} [{seg_show}]")
        else:
            reasons.append(f"ok '{via or binary}' [{seg_show}]")

    reason = "; ".join(reasons)
    run_command = None
    if pins and verdict != Verdict.HARD_DENY:
        run_command = _pin_command(command, raw_segments, pins)
        if run_command is None:
            verdict = Verdict.HARD_DENY
            reason = ("fail-closed: a symlinked command word could not be pinned to "
                      "the file it points to (write it unquoted, or call the program "
                      f"by name); {reason}")
    return Analysis(verdict, reason, candidates=candidates, segments=seg_dump,
                    run_command=run_command)


# v1.23.88: `syne cli` runs commands that need a terminal (sudo, ssh, su,
# passwd) through a PTY. They are still guarded: the interactive binary
# itself is CONSENT (the person at the terminal answers its prompt; ssh runs
# on another host), the command given to sudo is analyzed like any other,
# and every other segment of the line too.
_INTERACTIVE_BINS: frozenset[str] = frozenset({"ssh", "su", "passwd"})
_SUDO_VALUE_FLAGS: frozenset[str] = frozenset({"-u", "-g", "-h", "-p", "-C", "-D", "-r", "-t", "-U", "-T"})


def analyze_interactive(command: str, extra_allow=None, extra_deny_bins=None,
                        extra_deny_patterns=None) -> Analysis:
    """analyze() for the CLI PTY path. Never weaker than analyze() on the
    parts it can judge; sudo/ssh/su/passwd become CONSENT instead of
    unknown-binary HARD_DENY."""
    kw = dict(extra_allow=extra_allow, extra_deny_bins=extra_deny_bins,
              extra_deny_patterns=extra_deny_patterns)
    if not command or not isinstance(command, str) or not command.strip():
        return Analysis(Verdict.HARD_DENY, "empty command")
    if _SUBSTITUTION.search(command):
        return Analysis(Verdict.HARD_DENY, "fail-closed: command/process substitution present",
                        segments=[_normalize(command)])
    haram = _check_haram(_normalize(command))
    if haram:
        return Analysis(Verdict.HARD_DENY, f"forbidden: {haram}", segments=[_normalize(command)])
    if "$" + _SQ in command:
        # bash ANSI-C quoting: '\'' inside $'...' does not end the quote,
        # which the splitter (written for sh) would misread.
        return Analysis(Verdict.HARD_DENY, "fail-closed: $'...' quoting is not supported here",
                        segments=[_normalize(command)])
    segs = _split_segments(command)
    if not segs:
        return Analysis(Verdict.HARD_DENY, "fail-closed: unparseable command")
    verdict, reasons, candidates = Verdict.ALLOW, [], []
    for seg in segs:
        # v1.23.91: the here-document body was already skipped by the
        # splitter; drop the operator too, so the segment on its own is not
        # read as an unterminated here-document.
        seg = _HEREDOC.sub("", seg).replace(_CR, " ").strip() or seg
        binary = _first_binary(seg)
        if binary == "sudo" or binary in _INTERACTIVE_BINS:
            # The segment as a whole is still checked: a runtime-denylisted
            # binary or pattern, or a forbidden form, stays HARD_DENY. Only
            # the "unknown binary" verdict of the interactive binary itself
            # is lifted to CONSENT.
            whole = analyze(seg, **kw)
            if whole.verdict == Verdict.HARD_DENY and whole.candidates != [binary]:
                verdict = Verdict.HARD_DENY
                reasons.append(whole.reason)
                continue
            verdict = _stricter(verdict, Verdict.CONSENT)
            reasons.append(f"interactive '{binary}' [{' '.join(seg.split())}]")
            if binary in _INTERACTIVE_BINS:
                continue
            args = _args_after_binary(seg) or []
            k = 0
            while k < len(args) and args[k].startswith("-"):
                if args[k] == "--":
                    k += 1
                    break
                k += 2 if args[k] in _SUDO_VALUE_FLAGS else 1
            if k >= len(args):                # sudo -i / -s / -v: a session
                continue
            sub = analyze(shlex.join(args[k:]), **kw)
        else:
            sub = analyze(seg, **kw)
        verdict = _stricter(verdict, sub.verdict)
        reasons.append(sub.reason)
        candidates.extend(c for c in sub.candidates if c not in candidates)
    return Analysis(verdict, "; ".join(reasons), candidates=candidates,
                    segments=[_normalize(sg) for sg in segs])


def describe_policy() -> str:
    """Readable summary of the hardcoded policy, generated from the tables
    above so it can never drift from the code. Runtime DB allowlist/denylist
    entries are not included (they change without a restart); the shell
    tool's dry_run=true checks those against an exact command."""
    allow = ", ".join(sorted(DEFAULT_ALLOWLIST))
    consent = ", ".join(sorted(_DEFAULT_CONSENT))
    interp = "/".join(sorted(_INTERPRETERS))
    vh = " ".join(sorted(_VERSION_HELP_FLAGS))
    pip_bins = "/".join(sorted(_PIP_BINS))
    pip_ro = ", ".join(sorted(_PIP_READONLY_SUB))
    git_ro = ", ".join(sorted(_GIT_READONLY_SUB))
    danger = "; ".join(r for r, _ in _DANGER_SIGNALS)
    haram = "; ".join(r for r, _ in _HARAM_PATTERNS)
    return (
        "Shell guard policy, generated from shell_guard.py (source of truth: "
        "trust this over any memory about shell permissions). Owner-added "
        "/allowlist and denylist entries also apply (an /allowlist entry is a "
        "binary, or a binary with leading arguments such as 'syne memory "
        "kg-build' that allows only commands starting with those tokens): "
        "call with dry_run=true "
        "to check an exact command before claiming it can or cannot run.\n"
        f"- Runs without approval: {allow}; git read-only ({git_ro}); "
        "sed whose script only prints (no e/w/W/r/R, no s///e or s///w, "
        "no -i/-f); awk whose program has no pipe, system(), getline or "
        f"print redirect (no -f/-i); {pip_bins} read-only ({pip_ro}); "
        f"{interp} only with {vh}.\n"
        f"- Needs owner approval: {consent}; {interp} running code (-c, -m, "
        f"script); other {pip_bins}/git/sed/awk forms; rg --pre / --hostname-bin; any allowed command "
        f"with a danger signal ({danger}).\n"
        "- Every line of a multi-line command is checked on its own; "
        "here-document bodies are data.\n"
        "- Hard-denied, never runs: unknown binaries, $()/backtick "
        f"substitution, unparseable quoting, and: {haram}."
    )
