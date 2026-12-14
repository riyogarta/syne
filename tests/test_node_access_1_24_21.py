"""v1.24.21: a paired node is its own user, starts public, and gets the
node-side tools (shell/file on that machine) without owner rights."""
import asyncio
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_node_user_not_forced_owner():
    src = (ROOT / "syne/gateway/conversation_remote.py").read_text()
    assert 'access_level="owner"' not in src
    assert "import get_or_create_user" not in src


def test_new_node_user_is_public(monkeypatch):
    from syne.gateway import conversation_remote as cr
    made = {}

    async def fake_get(platform, pid):
        return None

    async def fake_create(name, platform, platform_id, display_name=None, access_level="public"):
        made.update(platform=platform, platform_id=platform_id, access_level=access_level)
        return {"id": 1, "platform": platform, "platform_id": platform_id,
                "access_level": access_level}

    monkeypatch.setattr(cr, "get_user", fake_get)
    monkeypatch.setattr(cr, "create_user", fake_create)
    user = asyncio.run(cr._get_node_user("lap-1", "lap"))
    assert made == {"platform": "node", "platform_id": "node:lap-1", "access_level": "public"}
    assert user["access_level"] == "public"


def test_existing_node_user_keeps_level(monkeypatch):
    from syne.gateway import conversation_remote as cr

    async def fake_get(platform, pid):
        return {"id": 2, "access_level": "family"}

    async def boom(*a, **k):
        raise AssertionError("must not create")

    monkeypatch.setattr(cr, "get_user", fake_get)
    monkeypatch.setattr(cr, "create_user", boom)
    assert asyncio.run(cr._get_node_user("lap-1", "lap"))["access_level"] == "family"


def test_node_tools_in_schema_and_explicit_route_owner_only():
    src = (ROOT / "syne/conversation.py").read_text()
    assert "Node session: the node's own tools" in src
    assert "only the owner may run tools on another node" in src


def test_nodes_menu_has_level_buttons():
    tg = (ROOT / "syne/communication/telegram.py").read_text()
    assert 'callback_data=f"nodes:setlvl:{lvl}:{node_id}"' in tg
    assert 'action == "setlvl"' in tg
    assert "Only the owner can change node access." in tg
