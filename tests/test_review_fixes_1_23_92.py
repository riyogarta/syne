"""v1.23.92: review v1.23.78-87 items 4-9."""
import asyncio

import pytest

from syne.llm.openai import _merge_consecutive
from syne.memory import kg_refs as R


def test_merge_user_text_and_image():
    img = {"type": "image_url", "image_url": {"url": "data:x"}}
    out = _merge_consecutive([{"role": "user", "content": "cari harga emas"},
                              {"role": "user", "content": [img]}])
    assert out == [{"role": "user", "content": [{"type": "text", "text": "cari harga emas"}, img]}]
    assert _merge_consecutive([{"role": "user", "content": "a"},
                               {"role": "user", "content": "b"}])[0]["content"] == "a\nb"


def test_title_pattern_without_unit_group():
    idx = R.RefIndex()
    ref, why = R.parse_title("QS 1:1", r"QS (?P<num>\d+):(?P<a1>\d+)", idx)
    assert ref is None and why == "pattern_no_unit_group"


def test_target_cache_not_kept_after_failed_read(monkeypatch):
    from syne.memory import kg_extract as K

    async def boom(*a, **k):
        raise TimeoutError("pool")

    monkeypatch.setattr(K, "get_config", boom, raising=False)
    K._TARGET_CACHE.update({"at": 0.0, "index": None})
    out = asyncio.run(K.target_indexes(None))
    assert out == []
    assert K._TARGET_CACHE.get("rules_ok") is False
    assert K._TARGET_CACHE["index"] is None   # nothing cached, next call retries
