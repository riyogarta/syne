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

import re
import shlex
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
    # v1.23.88: rg runs the program given to --pre on every searched file.
    ("rg preprocessor runs a program (--pre)", re.compile(r'\brg\b[^|;&]*\s--pre(-glob)?\b')),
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
# Write-mutating branch flags: -d/-D/-M/-m/-c/-C makes 'git branch' a write.
_GIT_WRITE_FLAGS: frozenset[str] = frozenset({
    "-d", "-D", "-M", "-m", "-c", "-C", "--delete", "--move", "--copy",
    "--set-upstream", "--unset-upstream", "--edit-description",
    "--force", "-f",
})

_GIT_EXEC_WRITE_FLAGS: frozenset[str] = frozenset({
    "--output", "--ext-diff", "--open-files-in-pager",
})
_GIT_TAG_LIST_FLAGS: frozenset[str] = frozenset({
    "-l", "--list", "--contains", "--no-contains", "--merged", "--no-merged",
    "--points-at", "--format", "--sort", "-n", "-v", "--verify", "--column",
    "--no-column", "-i", "--ignore-case",
})
_GIT_TAG_CREATE_FLAGS: frozenset[str] = frozenset({
    "--annotate", "--sign", "--local-user", "--file", "--edit", "--cleanup",
    "--create-reflog", "--trailer",
})
# With one of these, 'git branch' only lists (names are patterns).
_GIT_LIST_FLAGS: frozenset[str] = frozenset({
    "-l", "--list", "-a", "--all", "-r", "--remotes", "-v", "-vv",
    "--contains", "--no-contains", "--merged", "--no-merged", "--points-at",
    "--format", "--sort", "--show-current",
})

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
    # Write-mutating flags matter ONLY after the sub-command
    # (git branch -D main is a write; pre-command -C/-c were handled above).
    for t in rest:
        if t in _GIT_WRITE_FLAGS:
            return Verdict.CONSENT
        # v1.23.88: --output writes a file, --ext-diff runs the external diff
        # program, -O / --open-files-in-pager (git grep) runs a program.
        base = t.split('=', 1)[0]
        if base in _GIT_EXEC_WRITE_FLAGS or (subcmd == "grep" and t.startswith("-O")):
            return Verdict.CONSENT
    # v1.23.88: sub-commands that are read-only only in some forms.
    words = [t for t in rest if not t.startswith('-')]
    if subcmd == "stash" and (not words or words[0] not in ("list", "show")):
        return Verdict.CONSENT          # bare stash = push; pop/drop/clear write
    if subcmd == "remote" and words and words[0] not in ("show", "get-url"):
        return Verdict.CONSENT          # add/remove/rename/set-url write
    if subcmd == "tag":
        # v1.23.90: -a/-s/-u/-F/-e create a tag (annotated/signed); for
        # 'git branch' -a means --all and only lists, for 'git tag' it writes.
        if any(t.split('=', 1)[0] in _GIT_TAG_CREATE_FLAGS
               or (t.startswith('-') and not t.startswith('--')
                   and any(ch in "asuFe" for ch in t[1:]))
               for t in rest):
            return Verdict.CONSENT
        if words and not any(t.split('=', 1)[0] in _GIT_TAG_LIST_FLAGS for t in rest):
            return Verdict.CONSENT      # 'git tag v1' creates
    if subcmd == "branch" and words and not any(
            t in _GIT_LIST_FLAGS or t.split('=', 1)[0] in _GIT_LIST_FLAGS for t in rest):
        return Verdict.CONSENT          # 'git branch x' creates
    return Verdict.ALLOW


# v1.23.88: a sed script runs without approval only when every command in it
# is a read-only one: addresses + p P = l q Q d D n N h H g G x z, braces,
# and s/// with print-only flags. Anything else (e, w, W, r, R, the e/w
# flags of s///, a, i, c, y, labels and branches) needs approval: GNU sed's
# e runs a shell command and w/W/r/R touch files.
_SED_SAFE_CMD = re.compile(
    r"\s*(?:"
    + r"(?:\d+(?:~\d+)?|\$|/(?:[^/\\\n]|\\.)*/[IM]*)"
    + r"(?:\s*,\s*(?:(?:\d+(?:~\d+)?|\$|/(?:[^/\\\n]|\\.)*/[IM]*)|[+~]\d+))?"
    + r")?\s*!?\s*(?:"
    + r"[pPlDdnNhHgGxz=]|[qQ]\s*\d*|\{"
    + r"|s([^\\\n\s])(?:(?!\1)[^\\\n]|\\.)*\1(?:(?!\1)[^\\\n]|\\.)*\1[gpiImM0-9]*"
    + r")\s*")
_SED_SEP = re.compile(r"[\s;}]*")


def _sed_script_is_readonly(script: str) -> bool:
    pos, n = 0, len(script)
    while True:
        pos = _SED_SEP.match(script, pos).end()
        if pos >= n:
            return True
        m = _SED_SAFE_CMD.match(script, pos)
        if not m or m.end() == pos:
            return False
        pos = m.end()


_SED_LONG_OK = frozenset({"--quiet", "--silent", "--regexp-extended", "--separate",
                          "--null-data", "--zero-terminated", "--posix", "--debug",
                          "--sandbox", "--unbuffered", "--line-length", "--follow-symlinks"})


def _sed_verdict(args) -> "Verdict":
    """Classify a sed call. ALLOW only with -n (print mode), no -i / -f, and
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
    if not has_n:
        return Verdict.CONSENT
    if all(_sed_script_is_readonly(sc) for sc in scripts):
        return Verdict.ALLOW
    return Verdict.CONSENT


# v1.23.88: an awk program runs without approval only when it cannot run a
# command or write a file: no pipe (| other than ||), no system(), no
# getline, no print/printf redirect (> or >>), no @load/@include.
_AWK_UNSAFE_PROG = re.compile(
    r"\bsystem\b|\bgetline\b|@\s*(?:load|include|namespace)|\bprintf?\b[^;{}\n]*>")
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
        if "|" in prog.replace("||", "") or _AWK_UNSAFE_PROG.search(prog):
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
# Here-document operator: << (not <<< here-string), optional '-', optional
# blanks, then the delimiter word (bare, or quoted with ' or ").
_HEREDOC = re.compile(r"<<(?!<)(-?)[ \t]*(?:'([^'\n]*)'|\"([^\"\n]*)\"|\\?([A-Za-z0-9_.+-]+))")


def _split_segments(command):
    """Quote-aware command splitter. Splits on the statement separator,
    the pipe / amp separators and (v1.23.88) the newline when UNQUOTED,
    but never inside quotes nor when the amp forms a file-descriptor
    redirect (an fd redirect). /bin/sh runs each line as its own command,
    so a line is a segment like any other.
    Here-document bodies (<<WORD ... WORD) are data, not commands: they are
    skipped up to the delimiter line and are not segments.
    Redirects are kept in each segment so danger-signals still fire.
    Returns a list of segment strings, or None on an unterminated quote or
    here-document (caller treats None as fail-closed)."""
    segs = []
    buf = []
    quote = None
    heredocs = []      # pending (delimiter, strip_tabs) on the current line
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
        if c == _LT:
            if command.startswith(_LT * 3, i):      # <<< here-string: plain data
                buf.append(_LT * 3)
                i = i + 3
                continue
            m = _HEREDOC.match(command, i)
            if m:
                word = m.group(2) if m.group(2) is not None else (
                    m.group(3) if m.group(3) is not None else m.group(4))
                if not word:
                    return None
                heredocs.append((word, bool(m.group(1))))
                buf.append(m.group(0))
                i = m.end()
                continue
        if c == _NL:
            seg = ''.join(buf).strip()
            if seg:
                segs.append(seg)
            buf = []
            i = i + 1
            # skip each pending here-document body, delimiter line included
            for word, strip_tabs in heredocs:
                while True:
                    if i >= n:
                        return None          # body never closed: fail closed
                    end = command.find(_NL, i)
                    line = command[i:] if end == -1 else command[i:end]
                    i = n if end == -1 else end + 1
                    if (line.lstrip(chr(9)) if strip_tabs else line) == word:
                        break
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


def normalize_allow_entry(entry) -> Optional[str]:
    """Canonical text of an allowlist entry (single spaces, binary basename),
    or None when invalid."""
    parsed = parse_allow_entry(entry)
    if parsed is None:
        return None
    return " ".join((parsed[0],) + parsed[1])


def _check_danger(segment_norm: str) -> Optional[str]:
    for reason, pat in _DANGER_SIGNALS:
        if pat.search(segment_norm):
            return reason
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

    for seg in raw_segments:
        seg_norm = _normalize(seg)
        seg_dump.append(seg_norm)

        # per-segment haram (belt: catches patterns that only exist in a segment)
        seg_haram = _check_haram(seg_norm)
        if seg_haram:
            verdict = _stricter(verdict, Verdict.HARD_DENY)
            reasons.append(f"segment forbidden: {seg_haram} [{seg_norm}]")
            continue

        binary = _first_binary(seg)
        if binary is None:
            # tokenize failed OR no binary → fail-closed
            verdict = _stricter(verdict, Verdict.HARD_DENY)
            reasons.append(f"fail-closed: unparseable segment [{seg_norm}]")
            continue

        # runtime denylist by binary name — checked BEFORE allowlist so an
        # allowlisted duplicate can never save a denied binary.
        if binary.lower() in deny_bins:
            verdict = _stricter(verdict, Verdict.HARD_DENY)
            reasons.append(f"denylist binary '{binary}' [{seg_norm}]")
            continue

        # ── interpreters: arbitrary code execution. Only pure version/help
        #    flags are inert; -c, -m, a script, stdin, or a bare REPL are all
        #    HARD_DENY. Runs BEFORE the allowlist check so a stray runtime
        #    allowlist entry cannot re-open the bypass.
        if binary in _INTERPRETERS:
            iargs = _args_after_binary(seg)
            if iargs is None:
                verdict = _stricter(verdict, Verdict.HARD_DENY)
                reasons.append(f"fail-closed: unparseable interpreter segment [{seg_norm}]")
                continue
            if iargs and all(a in _VERSION_HELP_FLAGS for a in iargs):
                reasons.append(f"interpreter '{binary}' version/help only [{seg_norm}]")
                continue
            verdict = _stricter(verdict, Verdict.CONSENT)
            reasons.append(f"interpreter '{binary}' executes arbitrary code [{seg_norm}]")
            continue

        # ── pip family: sub-command sensitive (read-only ALLOW, else CONSENT).
        if binary in _PIP_BINS:
            pargs = _args_after_binary(seg)
            if pargs is None:
                verdict = _stricter(verdict, Verdict.HARD_DENY)
                reasons.append(f"fail-closed: unparseable pip segment [{seg_norm}]")
                continue
            pv = _pip_verdict(pargs)
            verdict = _stricter(verdict, pv)
            reasons.append(f"pip '{binary}' -> {pv.value} [{seg_norm}]")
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
                reasons.append(f"fail-closed: unparseable git segment [{seg_norm}]")
                continue
            _tiered = _git_verdict(_bargs)
        elif binary == "sed":
            _bargs = _args_after_binary(seg)
            if _bargs is None:
                verdict = _stricter(verdict, Verdict.HARD_DENY)
                reasons.append(f"fail-closed: unparseable sed segment [{seg_norm}]")
                continue
            _tiered = _sed_verdict(_bargs)
        elif binary == "awk":
            _bargs = _args_after_binary(seg)
            if _bargs is None:
                verdict = _stricter(verdict, Verdict.HARD_DENY)
                reasons.append(f"fail-closed: unparseable awk segment [{seg_norm}]")
                continue
            _tiered = _awk_verdict(_bargs)

        if _tiered is not None:
            # Danger signals ALSO run so redirect / write-flag patterns can
            # escalate an ALLOW to CONSENT (belt-and-suspenders).
            _danger_reason = _check_danger(seg_norm)
            if _danger_reason:
                _tiered = _stricter(_tiered, Verdict.CONSENT)
            verdict = _stricter(verdict, _tiered)
            reasons.append(
                f"{binary} tiered -> {_tiered.value} [{seg_norm}]"
                + (f" (danger: {_danger_reason})" if _danger_reason else "")
            )
            continue

        # ── consent-tier: legitimate but weaponizable → conscious Yes required.
        if binary in _DEFAULT_CONSENT:
            verdict = _stricter(verdict, Verdict.CONSENT)
            reasons.append(f"consent-tier '{binary}' [{seg_norm}]")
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
        danger = _check_danger(seg_norm)

        if not known and binary in prefixes:
            verdict = _stricter(verdict, Verdict.HARD_DENY)
            _allowed = ", ".join("'" + " ".join((binary,) + p) + "'" for p in prefixes[binary])
            reasons.append(f"'{binary}' is allowlisted only as {_allowed} [{seg_norm}]")
        elif not known:
            # DEFAULT-DENY: unknown binary never runs, regardless of danger.
            verdict = _stricter(verdict, Verdict.HARD_DENY)
            reasons.append(f"unknown binary '{binary}' [{seg_norm}]")
            if binary not in candidates:
                candidates.append(binary)
        elif danger:
            # allowlisted but weaponizable → escalate to human, never auto-run.
            verdict = _stricter(verdict, Verdict.CONSENT)
            reasons.append(f"allowlisted '{binary}' but danger: {danger} [{seg_norm}]")
        else:
            reasons.append(f"ok '{via or binary}' [{seg_norm}]")

    reason = "; ".join(reasons)
    return Analysis(verdict, reason, candidates=candidates, segments=seg_dump)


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
    segs = _split_segments(command)
    if not segs:
        return Analysis(Verdict.HARD_DENY, "fail-closed: unparseable command")
    verdict, reasons, candidates = Verdict.ALLOW, [], []
    for seg in segs:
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
            reasons.append(f"interactive '{binary}' [{_normalize(seg)}]")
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
        "sed -n whose script only prints (no e/w/W/r/R, no s///e or s///w, "
        "no -i/-f); awk whose program has no pipe, system(), getline or "
        f"print redirect (no -f/-i); {pip_bins} read-only ({pip_ro}); "
        f"{interp} only with {vh}.\n"
        f"- Needs owner approval: {consent}; {interp} running code (-c, -m, "
        f"script); other {pip_bins}/git/sed/awk forms; any allowed command "
        f"with a danger signal ({danger}).\n"
        "- Every line of a multi-line command is checked on its own; "
        "here-document bodies are data.\n"
        "- Hard-denied, never runs: unknown binaries, $()/backtick "
        f"substitution, unparseable quoting, and: {haram}."
    )
