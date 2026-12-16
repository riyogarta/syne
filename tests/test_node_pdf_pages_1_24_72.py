"""v1.24.72: PDF page images stay on the node until the CLI closes."""
import os

from syne.abilities import base
from syne.abilities.base import Ability


class _A(Ability):
    name = "a"
    description = "a"

    async def execute(self, params, context):
        return {}

    def get_schema(self):
        return {}

    def get_guide(self, enabled, config):
        return ""


def _fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "_NODE_TMP_ROOT", str(tmp_path))
    monkeypatch.setattr(base, "_node_tmp_session", "")
    monkeypatch.setattr("atexit.register", lambda *a, **k: None)


def test_page_dir_on_the_machine_and_removed_on_exit(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    d = _A().node_temp_dir("pdfpages_naskah")
    assert os.path.isdir(d) and d.startswith(str(tmp_path / f"cli_{os.getpid()}"))
    open(os.path.join(d, "page1.png"), "wb").close()
    base._cleanup_node_tmp()
    assert not os.path.exists(tmp_path / f"cli_{os.getpid()}")


def test_folder_of_a_dead_cli_is_swept(tmp_path, monkeypatch):
    if os.name != "posix":
        return
    _fresh(tmp_path, monkeypatch)
    dead = tmp_path / "cli_999999999"
    dead.mkdir()
    alive = tmp_path / f"cli_{os.getppid()}"
    alive.mkdir()
    _A().node_temp_dir("x")
    assert not dead.exists() and alive.exists()


def test_pid_alive_never_kills(monkeypatch):
    assert base._pid_alive(os.getpid()) is True
    assert base._pid_alive(999999999) is False
    if os.name != "nt":
        # the Windows branch must not reach os.kill
        monkeypatch.setattr(base.os, "name", "nt")
        monkeypatch.setattr(base.os, "kill", lambda *a: (_ for _ in ()).throw(AssertionError("os.kill")))
        assert base._pid_alive(os.getpid()) is None   # no kernel32 here: cannot tell
