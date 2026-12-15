"""v1.24.57: the self-restart after /update shows 'Restarting…' with a
spinner on the separator until the new CLI is ready; no update check right
after an update."""
import inspect
import time

from syne.channels import cli_channel as C


def test_spinner_draws_and_stops(monkeypatch):
    out = []

    class W:
        def write(self, t):
            out.append(t)

        def flush(self):
            pass
    monkeypatch.setattr(C.sys, "stdout", W())
    monkeypatch.setattr(C, "_term_height", lambda: 20)
    monkeypatch.setattr(C, "_term_width", lambda: 60)
    C._start_restart_spinner(time.time())
    time.sleep(0.25)
    C._stop_restart_spinner()
    n = len(out)
    time.sleep(0.2)
    assert len(out) == n                     # stopped
    assert any("Restarting…" in t and "\033[19;1H" in t for t in out)
    assert C._restart_stop is None


def test_setup_screen_stops_spinner():
    assert "_stop_restart_spinner()" in inspect.getsource(C._setup_screen)


def test_restart_flow():
    src = inspect.getsource(C.run_cli)
    assert 'os.environ["SYNE_CLI_RESTARTED"] = str(time.time())' in src
    assert 'os.environ.pop("SYNE_CLI_RESTARTED", "")' in src
    i = src.index("if restart_cli:\n            # the screen stays")
    assert "Restarting…" in src[i:i + 600]


def test_goodbye_is_an_answer_line():
    # v1.24.58: "● Goodbye!" after the conversation, prompt area cleared
    src = inspect.getsource(C.run_cli)
    assert '_write(f"\\033[2K\\n{_ANSWER_MARK}Goodbye!\\n\\n")' in src
    i = src.rindex("Goodbye!")
    assert "_to_output()" in src[i - 400:i]


def test_update_shows_pull_summary(monkeypatch):
    # v1.24.58: the git pull summary (files, insertions) like `syne update`
    import asyncio
    import syne
    monkeypatch.setattr(syne, "__version__", "1.24.57")
    said = []
    monkeypatch.setattr(C, "_out", said.append)
    monkeypatch.setattr(C, "_write", lambda t: None)
    monkeypatch.setattr(C, "_term_cols", 100)
    pull = ("From https://github.com/x/syne\n * branch main -> FETCH_HEAD\n"
            "Updating b561899..bd71479\nFast-forward\n syne/__init__.py | 2 +-\n"
            " 1 file changed, 1 insertion(+), 1 deletion(-)")

    async def step(label, *cmd, cwd=None, timeout=600):
        if cmd[:2] == ("git", "show"):
            return True, '__version__ = "1.24.58"'
        if cmd[:2] == ("git", "pull"):
            assert "-q" not in cmd
            return True, pull
        if cmd[1:3] == ("-m", "pip"):
            return False, "stop here"
        return True, ""
    monkeypatch.setattr(C, "_run_step", step)
    asyncio.run(C._node_cli_update())
    text = "".join(said)
    assert "Updating b561899..bd71479" in text and "Fast-forward" in text
    assert "1 file changed, 1 insertion(+)" in text
    assert "From https://" not in text
