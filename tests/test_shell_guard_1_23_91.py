"""v1.23.91 (second review of v1.23.88-90): comments, strict here-document
delimiters, unquoted-only redirects, flags read after quote removal, and the
sed/awk/rg/git read-only rules. Inputs are the reviewers' reproductions."""
import pytest

from syne.shell_guard import Verdict, analyze, analyze_interactive

A, C, D = Verdict.ALLOW, Verdict.CONSENT, Verdict.HARD_DENY


# ── line splitting: a hidden second command is never ALLOW ──────────────
@pytest.mark.parametrize("cmd", [
    "echo hi # '\ntouch MARKER_1\ntrue # '",
    'echo hi # "\ntouch MARKER_1\ntrue # "',
    "echo hi #'\ntouch MARKER_1 #'",
    "echo hi #<<EOF\ntouch MARKER_1\nEOF",
    "echo hi # <<EOF\ntouch MARKER_1\nEOF",
    "true <<EOF #<<X\nbody\nEOF\ntouch MARKER_1\nX",
    "true <<E'O'F\nE\necho '\nEOF\ntouch MARKER_1\necho \\'",
    "true <<'E'OF\nE\necho '\nEOF\ntouch MARKER_1\necho \\'",
    "true <<E\\OF\nE\necho '\nEOF\ntouch MARKER_1\necho \\'",
    "true <<E:F\nE\necho '\nE:F\ntouch MARKER_1\necho \\'",
    "true <<EOF\\\nX\nEOF\necho '\nEOFX\ntouch MARKER_1\necho \\'",
    "true <<\\\nEOF\necho '\nEOF\ntouch MARKER_1\necho \\'",
    "true <<$X\necho '\n$X\ntouch MARKER_1\necho \\'",
    "true <<EOF\nEO\\\nF\ntouch MARKER_1\nEOF",
])
def test_hidden_command_not_allowed(cmd):
    assert analyze(cmd).verdict != A
    assert analyze_interactive(cmd).verdict != A


@pytest.mark.parametrize("cmd", [
    "echo $'\\''\ntouch MARKER_1\necho \\'",
    "echo $'a\\'b'; touch MARKER_1 #'",
])
def test_bash_ansi_c_quoting_denied_on_pty(cmd):
    assert analyze_interactive(cmd).verdict == D


@pytest.mark.parametrize("cmd,want", [
    ("ls # don't touch", A),
    ("grep -n foo README.md # it's here", A),
    ("ls -la  # list files | sorted", A),
    ("cat <<EOF\r\nhello\r\nEOF\r\n", A),
    ("echo a#<<EOF\nx\nEOF", A),
    ("cat <<'EOF'\nx\nEOF", A),
])
def test_legit_lines(cmd, want):
    assert analyze(cmd).verdict == want


@pytest.mark.parametrize("cmd,want", [
    ("cat <<EOF\nhello\nEOF", A),
    ("sudo tee /etc/hosts.bak <<EOF\nx\nEOF", C),
])
def test_pty_heredoc_not_denied(cmd, want):
    assert analyze_interactive(cmd).verdict == want


# ── redirects: unquoted only, and a digit no longer hides one ────────────
@pytest.mark.parametrize("cmd,want", [
    ("ls > /tmp/x", C), ("ls 1>/tmp/x", C), ("ls 2> /tmp/e", C), ("cat <> f", C),
    ("ls >&f", C), ("ls 2>/dev/null", A), ("ls 2>&1", A), ("ls >/dev/null 2>&1", A),
    ("echo \"a > b\"", A),
])
def test_redirects(cmd, want):
    assert analyze(cmd).verdict == want


def test_quoted_flag_still_a_danger():
    assert analyze("find . '-exec' id ;").verdict != A


# ── sed ───────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cmd,want", [
    ("sed -n --line-length p '1e touch MARKER' in.txt", C),
    ("sed -n --line-length p 'w MARKER' in.txt", C),
    ("sed -n --line-length 5 'p' in", A), ("sed -n --line-length=5 'p' in", A),
    ("sed -n 'l 80' f", A), ("sed -n '\\,/usr,p' f", A), ("sed -n '0~3p' f", A),
    ("sed -n 'p;r x' f", C), ("sed -n 'pw x' f", C),
])
def test_sed(cmd, want):
    assert analyze(cmd).verdict == want


# ── awk ───────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cmd,want", [
    ("awk 'BEGIN{print \"a;\" 1>\"MARKER\"}'", C),
    ("awk 'BEGIN{print \"a;\" 1>>\"MARKER\"}'", C),
    ("awk -v f=MARKER 'BEGIN{print \"a;\"0>f}'", C),
    ("awk '{print $1, \"; \" $2>\"out\"}' f", C),
    ("awk '{printf \"%s\", $1 > \"o\"}' f", C),
    ("awk '{print > $2}' f", C), ("awk 'BEGIN{@f()}'", C),
    ("awk '{print $1 | \"sort\"}' f", C),
    ("awk '$3 > 100' f", A), ("awk 'NR > 1' f", A), ("awk 'NR>1 {print}' f", A),
    ("awk 'length($0) > 80' f", A), ("awk '{ if ($2 > 10) print $1 }' f", A),
    ("awk '{print $1 \" -> \" $2}' f", A), ("awk '/a>b/ {print}' f", A),
    ("awk '{print ($1 > 5)}' f", A),
])
def test_awk(cmd, want):
    assert analyze(cmd).verdict == want


# ── rg ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cmd,want", [
    ("rg '--pre' ./pre.sh hello", C), ("rg \"--pre=./pre.sh\" hello", C),
    ("rg -e 'a|hello' --pre ./pre.sh", C), ("rg -e 'x;' -e hello --pre ./pre.sh", C),
    ("rg '--pre' sh touch s.txt", C),
    ("rg --hyperlink-format=default --hostname-bin=./pre.sh hello", C),
    ("rg --pre-glob '*.gz' foo", A), ("rg -n foo src", A),
])
def test_rg(cmd, want):
    assert analyze(cmd).verdict == want


# ── git ───────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cmd,want", [
    ("git grep --open='touch MARKER' hello", C),
    ("git grep --open-files-in-p='touch MARKER' hello", C),
    ("git log --outp=x", C), ("git --exec-path=. log", C),
    ("git branch --sort=refname MARKER", C), ("git branch --format=x MARKER", C),
    ("git branch --sort=refname --mov other MARKER", C),
    ("git branch --sort=refname --cop other MARKER", C),
    ("git branch --sort=refname -Df other", C), ("git branch --format=x --dele other", C),
    ("git branch --set-upstream-to=other", C), ("git branch --edit-desc", C),
    ("git tag --sort=refname MARKER", C), ("git tag -i MARKER", C),
    ("git tag --column MARKER", C), ("git tag --format=x MARKER", C),
    ("git tag --sort=refname --message=x MARKER", C),
    ("git reflog expire --expire=now --all", C), ("git reflog delete HEAD@{0}", C),
    ("git stash -- list a", C), ("git stash -u -- list", C), ("git remote update", C),
    # everyday read-only forms
    ("git diff -M --stat", A), ("git log -M --follow -- f", A), ("git log -m -1", A),
    ("git log -c -1", A), ("git show -c HEAD", A), ("git blame -M -C f", A),
    ("git diff -D", A), ("git grep -c foo", A), ("git branch -vv", A),
    ("git branch --sort=-committerdate", A), ("git branch --merged", A),
    ("git tag -n5", A), ("git tag --sort=-v:refname", A), ("git tag --points-at HEAD", A),
    ("git reflog", A), ("git reflog HEAD", A), ("git remote show origin", A),
])
def test_git(cmd, want):
    assert analyze(cmd).verdict == want


def test_reason_keeps_original_case():
    """v1.23.94: 'git -C' must not read like 'git -c' in the reason."""
    r = analyze("git -C /repo log -1").reason
    assert "[git -C /repo log -1]" in r
    assert "[sudo ls -R]" in analyze_interactive("sudo ls -R").reason
