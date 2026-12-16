"""v1.24.71: image_gen, image_analysis, writing and maps run on the node;
their model/API calls go through the server, nothing is kept there."""
import asyncio
import base64
import json
import os

from syne.abilities import _relay
from syne.node import abilities as node_abilities
from syne.gateway.relay import run_relay


class FakeClient:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    async def request_relay(self, op, args, timeout=0):
        self.calls.append((op, args))
        return self.answers[op]


def _run(tmp_path, name, params, config=None):
    raw, ok = asyncio.run(node_abilities.run_ability(
        {"name": name, "params": params, "config": config or {}, "context": {},
         "cwd": str(tmp_path), "timeout": 20}))
    return json.loads(raw)


def test_image_gen_on_the_node(tmp_path, monkeypatch):
    png = b"\x89PNG\r\n\x1a\nfake"
    fake = FakeClient({"image_gen": {"success": True, "result": "Generated",
                                     "image_base64": base64.b64encode(png).decode()}})
    monkeypatch.setattr(_relay, "_client", fake)
    out = _run(tmp_path, "image_gen", {"prompt": "orang mencangkul"})
    assert out["success"], out
    assert os.path.dirname(out["media"]) == str(tmp_path)
    assert open(out["media"], "rb").read() == png
    assert fake.calls[0][0] == "image_gen" and fake.calls[0][1]["prompt"] == "orang mencangkul"


def test_image_analysis_reads_the_file_on_the_node(tmp_path, monkeypatch):
    (tmp_path / "a.png").write_bytes(b"img")
    fake = FakeClient({"vision": {"success": True, "result": "a cat"}})
    monkeypatch.setattr(_relay, "_client", fake)
    out = _run(tmp_path, "image_analysis", {"image_path": "a.png", "prompt": "what"})
    assert out["success"] and out["result"] == "a cat"
    sent = fake.calls[0][1]
    assert base64.b64decode(sent["image_base64"]) == b"img" and sent["mime_type"] == "image/png"


def test_maps_goes_through_the_server(tmp_path, monkeypatch):
    fake = FakeClient({"maps": {"success": True, "result": "1. Warung"}})
    monkeypatch.setattr(_relay, "_client", fake)
    out = _run(tmp_path, "maps", {"action": "search", "query": "warung"})
    assert out["result"] == "1. Warung" and fake.calls[0] == ("maps", {"action": "search", "query": "warung"})


def test_writing_files_stay_in_the_cli_folder(tmp_path, monkeypatch):
    (tmp_path / "draf.md").write_text("draf naskah", encoding="utf-8")
    fake = FakeClient({"writing_compose": {
        "success": True, "text": "Hasil tulisan", "guide": "news", "instruction": "edit",
        "material": "draf naskah", "complete": True, "n_sections": 1}})
    monkeypatch.setattr(_relay, "_client", fake)
    out = _run(tmp_path, "writing", {"action": "write", "instruction": "edit", "file_path": "draf.md"},
               {"model_key": "m"})
    assert out["success"], out
    assert os.path.dirname(out["media"]) == str(tmp_path)
    assert (tmp_path / ".writing_last.json").exists()
    assert fake.calls[0][1]["params"]["_node_text"] == "draf naskah"


def test_no_relay_outside_a_node_run(monkeypatch):
    monkeypatch.setattr(_relay, "_client", FakeClient({}))
    assert not _relay.available()


class _Reg:
    def __init__(self, inst):
        self.instance, self.config = inst, {"api_key": "k"}


class _Agent:
    def __init__(self, inst):
        self.abilities = type("R", (), {"get": lambda _s, n: _Reg(inst)})()


def test_server_checks_who_asks():
    class Maps:
        async def execute(self, params, context):
            return {"success": True, "result": context["config"]["api_key"]}
    agent = _Agent(Maps())
    assert not asyncio.run(run_relay(agent, None, "maps", {}))["success"]
    assert not asyncio.run(run_relay(agent, {"ability": "pdf"}, "maps", {}))["success"]
    assert not asyncio.run(run_relay(agent, {"ability": "maps"}, "shell", {}))["success"]
    assert asyncio.run(run_relay(agent, {"ability": "maps", "context": {}}, "maps", {}))["result"] == "k"
