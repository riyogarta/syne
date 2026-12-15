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
