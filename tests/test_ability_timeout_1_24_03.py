"""v1.24.03: abilities may set their own execute_timeout."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from syne.abilities import registry as REG
from syne.abilities.image_gen import ImageGenAbility


def test_image_gen_timeout_300():
    assert ImageGenAbility.execute_timeout == 300
    assert REG.ability_timeout(ImageGenAbility()) == 300


@pytest.mark.parametrize("val", [None, 0, -5, "300", True, MagicMock()])
def test_invalid_falls_back_to_default(val):
    obj = MagicMock()
    obj.execute_timeout = val
    assert REG.ability_timeout(obj) == REG.EXECUTE_TIMEOUT


def _reg(execute, timeout):
    registry = REG.AbilityRegistry()
    ab = MagicMock()
    ab.name = "slowish"
    ab.description = "test"
    ab.version = "1.0"
    ab.execute_timeout = timeout
    ab.ensure_dependencies = AsyncMock(return_value=(True, ""))
    ab.validate_config = AsyncMock(return_value=(True, ""))
    ab.execute = execute
    registry.register(ab, enabled=True, permission=0o700)
    return registry


@pytest.mark.asyncio
async def test_own_timeout_outlives_default():
    async def ex(params, context):
        await asyncio.sleep(0.05)
        return {"success": True, "result": "ok"}
    registry = _reg(ex, 1)
    with patch("syne.abilities.registry.EXECUTE_TIMEOUT", 0.01):
        out = await registry.execute("slowish", {}, {"access_level": "owner"})
    assert out == {"success": True, "result": "ok"}


@pytest.mark.asyncio
async def test_own_timeout_reported():
    async def ex(params, context):
        await asyncio.sleep(5)
    registry = _reg(ex, 0.02)
    out = await registry.execute("slowish", {}, {"access_level": "owner"})
    assert out == {"success": False, "error": "Ability timed out after 0.02s."}
