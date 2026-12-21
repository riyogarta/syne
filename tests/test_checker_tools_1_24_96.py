"""1.24.96: rule checker receives the names of the tools offered this turn."""
import asyncio

from syne.rule_checker import _build_prompt, check_response

RULES = [{"code": "CAP001", "name": "Verify Before Claim", "description": "x"}]


def test_tools_block_listed_sorted_deduped():
    p = _build_prompt("mau fotonya kukirim?", "kirim", RULES,
                      available_tools=["web_search", "send_file", "send_file"])
    assert "TOOLS AVAILABLE TO THE ASSISTANT THIS TURN" in p
    assert "send_file, web_search" in p
    assert p.index("TOOLS AVAILABLE") < p.index("TOOL-EXECUTION CONTEXT")


def test_no_tools_no_block():
    p = _build_prompt("a", "b", RULES)
    assert "TOOLS AVAILABLE" not in p


def test_check_response_passes_tools_to_prompt():
    seen = {}

    async def judge(prompt, timeout):
        seen["p"] = prompt
        return "CLEAN"

    r = asyncio.run(check_response(draft="x", user_message="y", hard_rules=RULES,
                                   judge=judge, available_tools=["maps"]))
    assert r.state.name == "CLEAN"
    assert "maps" in seen["p"]
