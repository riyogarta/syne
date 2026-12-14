"""v1.24.07: install review — bot token checked with Telegram, per-provider
credential keys, vision default native, re-run of init keeps data."""
import asyncio
import pathlib
import subprocess

import httpx

from syne.cli import cmd_init as I

ROOT = pathlib.Path(__file__).resolve().parents[1]


class _Resp:
    def __init__(self, status, data):
        self.status_code, self._data = status, data

    def json(self):
        return self._data


def test_bot_token_checked(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp(200, {"ok": True, "result": {"username": "my_syne_bot"}}))
    assert I._check_bot_token("1:x") == (True, "my_syne_bot")
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp(401, {"ok": False, "description": "Unauthorized"}))
    assert I._check_bot_token("1:x") == (False, "Unauthorized")

    def boom(*a, **k):
        raise httpx.ConnectError("dns")
    monkeypatch.setattr(httpx, "get", boom)
    assert I._check_bot_token("1:x")[0] is None


def test_credential_keys_follow_models():
    src = (ROOT / "syne/cli/cmd_init.py").read_text()
    assert "openai_compat_api_key" not in src
    for key in ("credential.openai_api_key", "credential.groq_api_key", "credential.together_api_key"):
        assert key in src


def test_vectors_of_other_size_counts_both_tables():
    seen = []

    class Conn:
        async def fetchval(self, sql, dims):
            seen.append((sql.split()[3], dims))
            return 2

    class Acq:
        async def __aenter__(self):
            return Conn()

        async def __aexit__(self, *a):
            return False

    class Pool:
        def acquire(self):
            return Acq()
    assert asyncio.run(I._vectors_of_other_size(Pool(), 1024)) == 4
    assert seen == [("memory", 1024), ("messages", 1024)]


def test_existing_install_needs_env_and_volume(tmp_path, monkeypatch):
    monkeypatch.setattr(I.os.path, "abspath", lambda p: str(tmp_path / "syne" / "cli" / "cmd_init.py"))
    assert I._existing_install("") is False            # no .env
    (tmp_path / ".env").write_text("SYNE_DB_PASSWORD=x\n")
    proj = tmp_path.name.lower()
    monkeypatch.setattr(I.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, f"{proj}_syne_pgdata\n", ""))
    assert I._existing_install("") is True


def test_service_restarted_not_started():
    src = (ROOT / "syne/cli/helpers.py").read_text()
    assert '["systemctl", "--user", "restart", "syne"]' in src


def test_install_sh_python_and_sudo_loop():
    sh = (ROOT / "install.sh").read_text()
    assert "compgen -c python3." in sh and "python3.13 python3.12" not in sh
    # the keep-alive loop is killed before exec (exec skips the EXIT trap)
    assert sh.index('kill "$SUDO_KEEPALIVE_PID"') < sh.index("exec syne init")
    assert "libmagic1" in sh
    assert subprocess.run(["bash", "-n", str(ROOT / "install.sh")]).returncode == 0


def test_minimum_server_and_ram_slack():
    assert I._fits(2, 1.9, 2, 2)          # a "2 GB" VPS reports ~1.9 GB
    assert not I._fits(1, 4, 2, 2)        # 1 CPU is below the minimum
    assert not I._fits(2, 1.5, 2, 2)
    assert I._fits(4, 7.4, 4, 8) and not I._fits(4, 7.0, 4, 8)


def test_wizard_offers_grok_and_local_embedding_only():
    src = (ROOT / "syne/cli/cmd_init.py").read_text()
    assert "3. Grok" in src and "login_xai" in src
    assert "Together AI selected for embeddings" not in src
    assert "text-embedding-3-small" not in src


def test_backup_has_no_owner_and_restore_ignores_old_roles():
    from syne.cli import cmd_backup as B
    src = (ROOT / "syne/cli/cmd_backup.py").read_text()
    assert '"--no-owner", "--no-privileges"' in src
    assert B._ROLE_MISSING.search('psql:<stdin>:40: ERROR:  role "syne_aaaa" does not exist')
    assert not B._ROLE_MISSING.search('ERROR:  relation "memory" does not exist')


def test_restore_offered_and_old_server_confirmed():
    src = (ROOT / "syne/cli/cmd_init.py").read_text()
    assert "2. Restore a server from backup" in src
    assert 'click.confirm("Is Syne on the old server stopped?", default=False)' in src
    assert "WhatsApp pairing included" in src


def test_oauth_check_sends_one_message(monkeypatch):
    import syne.llm.drivers as D
    from types import SimpleNamespace

    class P:
        async def chat(self, msgs, **kw):
            assert msgs[0].content == "Reply with OK"
            return SimpleNamespace(content="OK", stop_reason="end")

    async def mk(entry):
        return P()
    monkeypatch.setattr(D, "create_provider", mk)
    assert asyncio.run(I._oauth_works({"driver": "codex", "model_id": "m"})) == ""

    async def bad(entry):
        raise RuntimeError("401 refresh token invalid")
    monkeypatch.setattr(D, "create_provider", bad)
    assert "401" in asyncio.run(I._oauth_works({"driver": "codex"}))


def test_backup_files_private(tmp_path, monkeypatch):
    import stat
    from syne.cli import cmd_backup as B
    d = B.private_backup_dir(str(tmp_path / "backup"))
    assert stat.S_IMODE((tmp_path / "backup").stat().st_mode) == 0o700

    class FakeProc:
        def __init__(self, args, stdin=None, stdout=None, stderr=None):
            self.stdout, self.returncode, self.stderr = None, 0, None
            if stdout is not None and stdout is not subprocess.PIPE:
                stdout.write(b"BZh9 data")

        def wait(self):
            return 0

    class PipeProc(FakeProc):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.stdout = open(__file__, "rb")
    procs = iter([PipeProc, FakeProc])
    monkeypatch.setattr(B.subprocess, "Popen", lambda args, **k: next(procs)(args, **k))
    out = f"{d}/x.sql.bz2"
    (tmp_path / "backup" / "x.sql.bz2").write_bytes(b"old")
    (tmp_path / "backup" / "x.sql.bz2").chmod(0o644)
    assert B._dump_to(out, "u", "db")[0]
    assert stat.S_IMODE((tmp_path / "backup" / "x.sql.bz2").stat().st_mode) == 0o600
