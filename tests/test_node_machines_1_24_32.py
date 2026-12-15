"""v1.24.32: one node token on several machines — calls name the machine."""
from types import SimpleNamespace

from syne.gateway.server import Gateway, NodeConnection


def _gw(*hosts):
    gw = Gateway.__new__(Gateway)
    gw._conns = {}
    for h in hosts:
        gw._conns.setdefault("E14-riyo-1", []).append(
            NodeConnection(ws=None, node_id="E14-riyo-1", display_name="E14-riyo", host=h))
    return gw


def test_single_machine_by_name_or_id():
    gw = _gw("laptop")
    for spec in ("E14-riyo", "e14-riyo", "E14-riyo-1", "E14-riyo@laptop"):
        c, err = gw.resolve_node(spec)
        assert c is not None and c.host == "laptop" and err == ""


def test_several_machines_must_be_named():
    gw = _gw("laptop", "office")
    c, err = gw.resolve_node("E14-riyo")
    assert c is None and "2 machines" in err and "E14-riyo@laptop" in err and "E14-riyo@office" in err
    c, _ = gw.resolve_node("E14-riyo@OFFICE")
    assert c.host == "office"
    c, err = gw.resolve_node("E14-riyo@home")
    assert c is None and "no machine 'home'" in err


def test_own_machine_preferred():
    gw = _gw("laptop", "office")
    own = gw._conns["E14-riyo-1"][0]
    c, _ = gw.resolve_node("E14-riyo", prefer=own)
    assert c is own


def test_offline_node():
    c, err = _gw().resolve_node("ghost")
    assert c is None and "not connected" in err


def test_peer_ip_prefers_forwarded_header():
    ws = SimpleNamespace(request=SimpleNamespace(headers={"CF-Connecting-IP": "203.0.113.7"}),
                         remote_address=("127.0.0.1", 5))
    assert Gateway._peer_ip(ws) == "203.0.113.7"
    ws = SimpleNamespace(request=SimpleNamespace(headers={}), remote_address=("10.0.0.2", 5))
    assert Gateway._peer_ip(ws) == "10.0.0.2"


def test_tool_routing_and_telegram_use_resolver():
    import inspect
    from syne import conversation
    from syne.communication.telegram import TelegramChannel
    src = inspect.getsource(conversation)
    assert "_gw.resolve_node(target_node_id, prefer=_cur)" in src
    tg = inspect.getsource(TelegramChannel)
    assert "self.agent.gateway._nodes[node_id]" not in tg
    assert "Connected machines (" in tg
