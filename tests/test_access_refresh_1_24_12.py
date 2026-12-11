"""v1.24.12: a cached DM session follows the user's access level (Riyo, 12 Dec 2026)."""
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from syne.conversation import ConversationManager

pytestmark = pytest.mark.asyncio


def _mgr():
    mgr = ConversationManager.__new__(ConversationManager)
    mgr.tools = MagicMock()
    mgr.tools.to_openai_schema = MagicMock(side_effect=lambda lvl: [lvl])
    mgr.abilities = None
    return mgr


def _conv(level, is_group=False):
    return NS(is_group=is_group, user={"id": 7, "access_level": level},
              system_prompt="OLD", inbound=None, _sys_epoch=0, session_id=1)


async def test_dm_access_change_rebuilds_prompt():
    mgr, conv = _mgr(), _conv("public")
    with patch("syne.boot.get_full_prompt", AsyncMock(return_value="NEW")) as gp:
        assert await mgr._follow_access_change(conv, {"id": 7, "access_level": "family"})
    assert conv.user["access_level"] == "family"
    assert conv.system_prompt == "NEW" and conv._sys_epoch == 1
    mgr.tools.to_openai_schema.assert_called_with("family")
    assert gp.await_args.kwargs["tools"] == ["family"]


async def test_no_change_same_level_group_or_other_user():
    mgr = _mgr()
    with patch("syne.boot.get_full_prompt", AsyncMock(return_value="NEW")) as gp:
        c = _conv("family")
        assert not await mgr._follow_access_change(c, {"id": 7, "access_level": "family"})
        g = _conv("public", is_group=True)
        assert not await mgr._follow_access_change(g, {"id": 7, "access_level": "owner"})
        o = _conv("public")
        assert not await mgr._follow_access_change(o, {"id": 8, "access_level": "owner"})
        assert not await mgr._follow_access_change(o, None)
    gp.assert_not_awaited()
    assert g.user["access_level"] == "public" and o.system_prompt == "OLD"


async def test_cached_session_path_calls_it():
    mgr = _mgr()
    conv = _conv("public")
    mgr._active = {"telegram:5": conv}
    mgr._session_key = lambda p, c: f"{p}:{c}"
    mgr._follow_access_change = AsyncMock(return_value=True)
    user = {"id": 7, "access_level": "family"}
    assert await mgr.get_or_create_session("telegram", "5", user) is conv
    mgr._follow_access_change.assert_awaited_once_with(conv, user, None)
