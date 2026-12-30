"""v1.25.62: the rule checker sees the guides of the abilities called this turn."""
from types import SimpleNamespace

from syne.conversation import Conversation
from syne.rule_checker import GUIDE_CHARS, _build_prompt_parts

RULES = [{"code": "BREVITY", "name": "Singkat", "description": "jawab yang ditanya"}]


def test_no_guides_no_block():
    _, user = _build_prompt_parts("d", "u", RULES)
    assert "GUIDES OF THE ABILITIES" not in user


def test_guides_in_user_part_only():
    s0, _ = _build_prompt_parts("d", "u", RULES)
    s1, user = _build_prompt_parts("d", "u", RULES,
                                   ability_guides="## chess\ncomment in 2-4 sentences")
    assert s0 == s1  # system part unchanged: cache still hits
    assert "GUIDES OF THE ABILITIES CALLED THIS TURN" in user
    assert "comment in 2-4 sentences" in user
    assert user.index("GUIDES OF") < user.index("DRAFT RESPONSE")


class _Ab:
    def __init__(self, text, enabled=True):
        self.enabled = enabled
        self.config = {}
        self.instance = SimpleNamespace(get_guide=lambda en, cfg: text)


class _Reg:
    def __init__(self, m):
        self.m = m

    def get(self, name):
        return self.m.get(name)


def _conv(trace, reg):
    return SimpleNamespace(_tool_trace=trace, abilities=reg)


def test_called_ability_guides():
    reg = _Reg({"chess": _Ab("CHESS GUIDE"), "pdf": _Ab("PDF GUIDE"),
                "off": _Ab("OFF GUIDE", enabled=False)})
    trace = [{"name": "chess", "status": "ok"}, {"name": "chess", "status": "ok"},
             {"name": "web_search", "status": "ok"}, {"name": "off", "status": "ok"},
             {"name": "pdf", "status": "skipped"}]
    out = Conversation._called_ability_guides(_conv(trace, reg))
    assert out == "## chess\nCHESS GUIDE"


def test_no_ability_called():
    reg = _Reg({"chess": _Ab("CHESS GUIDE")})
    assert Conversation._called_ability_guides(_conv([{"name": "shell", "status": "ok"}], reg)) == ""
    assert Conversation._called_ability_guides(_conv([], None)) == ""


def test_guide_capped_and_errors_ignored():
    bad = SimpleNamespace(enabled=True, config={},
                          instance=SimpleNamespace(get_guide=lambda en, cfg: 1 / 0))
    reg = _Reg({"big": _Ab("x" * (GUIDE_CHARS + 500)), "bad": bad})
    trace = [{"name": "bad", "status": "ok"}, {"name": "big", "status": "ok"}]
    out = Conversation._called_ability_guides(_conv(trace, reg))
    assert out == "## big\n" + "x" * GUIDE_CHARS


def test_real_chess_guide_mentions_comment():
    from syne.abilities.loader import get_bundled_ability_classes
    chess = [c() for c in get_bundled_ability_classes() if c().name == "chess"][0]
    g = chess.get_guide(True, {})
    assert "2-4" in g[:GUIDE_CHARS]
