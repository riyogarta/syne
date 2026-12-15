"""v1.24.33: syne node token replaces the token without a reinstall."""
import json
import subprocess

from click.testing import CliRunner


def _setup(monkeypatch, tmp_path):
    import syne.node.client as C
    cfg = tmp_path / "node.json"
    cfg.write_text(json.dumps({"node_id": "E14-1", "token": "old", "gateway": "wss://syne.surelden.com",
                               "display_name": "E14-riyo"}))
    monkeypatch.setattr(C, "NODE_CONFIG_PATH", str(cfg))
    ran = []
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **k: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    return C, cfg, ran


def test_new_token_keeps_gateway_and_restarts(monkeypatch, tmp_path):
    C, cfg, ran = _setup(monkeypatch, tmp_path)
    seen = {}

    async def ok(url, token):
        seen["url"], seen["token"] = url, token
        C.save_node_config({"node_id": "E14-1", "token": token, "gateway": url, "display_name": "E14-riyo"})
        return {"display_name": "E14-riyo"}
    monkeypatch.setattr(C, "setup_with_token", ok)
    from syne.cli import cli
    r = CliRunner().invoke(cli, ["node", "token"], input="\nNEWTOKEN\n")
    assert seen == {"url": "wss://syne.surelden.com", "token": "NEWTOKEN"}, r.output
    assert json.loads(cfg.read_text())["token"] == "NEWTOKEN"
    assert ["systemctl", "--user", "restart", "syne-node"] in ran


def test_rejected_token_changes_nothing(monkeypatch, tmp_path):
    C, cfg, ran = _setup(monkeypatch, tmp_path)

    async def bad(url, token):
        raise ConnectionError("Token rejected: Invalid or revoked token")
    monkeypatch.setattr(C, "setup_with_token", bad)
    from syne.cli import cli
    r = CliRunner().invoke(cli, ["node", "token"], input="\nWRONG\n")
    assert "Token not changed" in r.output
    assert json.loads(cfg.read_text())["token"] == "old"
    assert not any("restart" in c for c in ran)


def test_not_set_up(monkeypatch, tmp_path):
    import syne.node.client as C
    monkeypatch.setattr(C, "NODE_CONFIG_PATH", str(tmp_path / "none.json"))
    from syne.cli import cli
    r = CliRunner().invoke(cli, ["node", "token"])
    assert "syne node init" in r.output


def test_new_address_entered(monkeypatch, tmp_path):
    C, cfg, ran = _setup(monkeypatch, tmp_path)
    seen = {}

    async def ok(url, token):
        seen["url"] = url
        return {"display_name": "E14-riyo"}
    monkeypatch.setattr(C, "setup_with_token", ok)
    from syne.cli import cli
    r = CliRunner().invoke(cli, ["node", "token"], input="node.example.com\nTOK\n")
    assert "[wss://syne.surelden.com]" in r.output        # current address shown as default
    assert seen["url"] == "wss://node.example.com"
