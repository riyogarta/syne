"""v1.24.69: in a node CLI session abilities run on the user's machine."""
import asyncio
import hashlib
import json
import os

import pytest

from syne.abilities.base import Ability
from syne.node import abilities as node_abilities
from syne.node.executor import execute_tool

SRC = '''
import os
from syne.abilities.base import Ability


class T(Ability):
    name = "t_local"
    description = "t"

    async def execute(self, params, context):
        p = os.path.join(self.get_output_dir(), "out.txt")
        with open(p, "w") as f:
            f.write(params["x"] + "|" + context["config"].get("k", ""))
        return {"success": True, "result": "ok", "media": p}

    def get_guide(self, enabled, config):
        return ""

    def get_schema(self):
        return {}
'''


def _args(tmp_path, **kw):
    a = {"name": "t_local", "params": {"x": "hi"}, "config": {"k": "v"},
         "context": {}, "cwd": str(tmp_path), "timeout": 10,
         "source": SRC, "source_hash": hashlib.sha256(SRC.encode()).hexdigest()}
    a.update(kw)
    return a


def test_custom_ability_runs_in_the_cli_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(node_abilities, "ABILITY_DIR", str(tmp_path / "code"))
    raw, ok = asyncio.run(execute_tool("r1", "ability", _args(tmp_path)))
    out = json.loads(raw)
    assert ok and out["success"] and out["result"] == "ok"
    assert out["media"] == str(tmp_path / "out.txt")
    assert (tmp_path / "out.txt").read_text() == "hi|v"   # config from the server


def test_code_must_match_its_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(node_abilities, "ABILITY_DIR", str(tmp_path / "code"))
    raw, ok = asyncio.run(execute_tool("r2", "ability", _args(tmp_path, source_hash="0" * 64)))
    assert not ok and "hash" in json.loads(raw)["error"]
    assert not (tmp_path / "out.txt").exists()


def test_unknown_bundled_ability(tmp_path):
    raw, ok = asyncio.run(execute_tool("r3", "ability", {"name": "nope", "cwd": str(tmp_path)}))
    assert not ok and "syne update" in json.loads(raw)["error"]


def test_output_dir_is_node_dir(tmp_path):
    class A(Ability):
        name = "a"
        description = "a"

        async def execute(self, params, context):
            return {}

        def get_guide(self, enabled, config):
            return ""

        def get_schema(self):
            return {}

    a = A()
    assert a.get_output_dir() != str(tmp_path)
    a.node_dir = str(tmp_path)
    assert a.get_output_dir(session_id="9") == str(tmp_path)


def test_server_only_abilities():
    from syne.abilities.image_gen import ImageGenAbility
    from syne.abilities.office import OfficeAbility
    from syne.abilities.pdf import PdfAbility
    assert not ImageGenAbility.server_only and ImageGenAbility.needs_relay
    assert not OfficeAbility.server_only and not PdfAbility.server_only


def test_document_sends_only_its_location(tmp_path):
    from syne.channels.cli_channel import _document_paths
    path = tmp_path / "naskah_x.docx"
    files = [{"name": "naskah_x.docx", "kind": "document", "path": str(path)}]
    block = _document_paths(files)
    assert f'path="{path}"' in block and "content was not sent" in block


def test_office_reads_a_path_only_on_the_node(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "n.docx"
    d = docx.Document()
    d.add_paragraph("Isi naskah percobaan")
    d.save(str(path))
    from syne.abilities.office import OfficeAbility
    o = OfficeAbility()
    out = asyncio.run(o.execute({"action": "read_docx", "path": str(path)}, {}))
    assert not out["success"]                      # server: refused
    o.node_dir = str(tmp_path)
    out = asyncio.run(o.execute({"action": "read_docx", "path": "n.docx"}, {}))
    assert out["success"] and "Isi naskah percobaan" in json.dumps(out["result"])


def test_writing_takes_node_text():
    from syne.abilities.writing import WritingAbility
    w = WritingAbility()
    assert asyncio.run(w._material({"_node_text": " draf "}, {})) == "draf"


def test_registry_check_stops_unknown():
    from syne.abilities.registry import AbilityRegistry
    r = AbilityRegistry()
    out = asyncio.run(r.check("nope", {}, {"access_level": "owner"}))
    assert out and not out["success"]
