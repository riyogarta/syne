"""1.23.53: image_analysis (openai_compat) honours Thinking OFF from /models.

Qwen3.5 on Together thinks by default; on a detailed photo it spent the whole
max_tokens (4096) on reasoning and returned a message with no "content" key,
which surfaced as "Unexpected response format". With thinking_budget null/0
the request now carries chat_template_kwargs.enable_thinking=false; an endpoint
that rejects the field (400/422) is retried once without it and remembered; an
empty answer reports why instead of a KeyError message.
"""
import asyncio

import httpx

from syne.abilities import image_analysis as ia


class _Resp:
    def __init__(self, status, data):
        self.status_code = status
        self._data = data
        self.text = str(data)

    def json(self):
        return self._data


class _Client:
    def __init__(self, script, calls):
        self._script = script
        self._calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, headers=None, json=None):
        self._calls.append(dict(json))
        return self._script.pop(0)


def _run(monkeypatch, script, disable_thinking=True, base_url="https://x.test/v1", model="m"):
    calls = []
    monkeypatch.setattr(ia.httpx, "AsyncClient", lambda *a, **k: _Client(script, calls))
    ab = ia.ImageAnalysisAbility()
    res = asyncio.run(ab._call_openai_compatible(
        "b64", "image/jpeg", "p", api_key="k", model=model, base_url=base_url,
        disable_thinking=disable_thinking,
    ))
    return res, calls


def _ok(text="hasil"):
    return _Resp(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


def test_thinking_off_sends_enable_thinking_false(monkeypatch):
    ia.ImageAnalysisAbility._no_template_kwargs.clear()
    res, calls = _run(monkeypatch, [_ok()])
    assert res == {"success": True, "result": "hasil"}
    assert calls[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_thinking_on_sends_nothing_extra(monkeypatch):
    ia.ImageAnalysisAbility._no_template_kwargs.clear()
    res, calls = _run(monkeypatch, [_ok()], disable_thinking=False)
    assert res["success"] is True
    assert "chat_template_kwargs" not in calls[0]


def test_rejected_field_retried_once_and_remembered(monkeypatch):
    ia.ImageAnalysisAbility._no_template_kwargs.clear()
    res, calls = _run(monkeypatch, [_Resp(400, {"error": "unknown field"}), _ok()],
                      base_url="https://rej.test/v1", model="r")
    assert res["success"] is True
    assert len(calls) == 2
    assert "chat_template_kwargs" in calls[0]
    assert "chat_template_kwargs" not in calls[1]
    # second photo: no failed attempt any more
    res2, calls2 = _run(monkeypatch, [_ok()], base_url="https://rej.test/v1", model="r")
    assert res2["success"] is True
    assert len(calls2) == 1 and "chat_template_kwargs" not in calls2[0]
    ia.ImageAnalysisAbility._no_template_kwargs.clear()


def test_reasoning_only_reply_explained(monkeypatch):
    ia.ImageAnalysisAbility._no_template_kwargs.clear()
    reply = _Resp(200, {"choices": [{
        "message": {"role": "assistant", "reasoning_content": "x" * 500},
        "finish_reason": "length",
    }], "usage": {"completion_tokens": 4096}})
    res, _ = _run(monkeypatch, [reply])
    assert res["success"] is False
    assert "thinking" in res["error"] and "finish_reason=length" in res["error"]
    assert "Unexpected response format" not in res["error"]


def test_empty_answer_without_reasoning(monkeypatch):
    ia.ImageAnalysisAbility._no_template_kwargs.clear()
    reply = _Resp(200, {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]})
    res, _ = _run(monkeypatch, [reply])
    assert res["success"] is False
    assert "empty answer" in res["error"] and "finish_reason=stop" in res["error"]


def test_no_choices(monkeypatch):
    ia.ImageAnalysisAbility._no_template_kwargs.clear()
    res, _ = _run(monkeypatch, [_Resp(200, {"error": "busy"})])
    assert res["success"] is False
    assert "no choices" in res["error"]


def test_execute_maps_thinking_budget_to_disable_flag(monkeypatch):
    seen = {}

    async def fake_entry(self, key):
        return ({"driver": "openai_compat", "model_id": "m", "base_url": "https://x.test/v1",
                 "params": {"thinking_budget": BUDGET[0]}}, "k")

    async def fake_call(self, *a, **kw):
        seen["disable"] = kw.get("disable_thinking")
        return {"success": True, "result": "ok"}

    monkeypatch.setattr(ia.ImageAnalysisAbility, "_resolve_model_entry", fake_entry)
    monkeypatch.setattr(ia.ImageAnalysisAbility, "_call_openai_compatible", fake_call)
    ab = ia.ImageAnalysisAbility()
    for budget, expected in ((None, True), (0, True), (4096, False), (-1, False)):
        BUDGET[0] = budget
        asyncio.run(ab.execute({"image_base64": "b64"}, {"config": {"model_key": "x"}}))
        assert seen["disable"] is expected, budget


BUDGET = [None]


def test_400_for_this_photo_does_not_blacklist_the_field(monkeypatch):
    """Review v1.23.38-77: a 400 that the plain retry also gets (bad photo)
    must not turn thinking-off off for every later photo."""
    ia.ImageAnalysisAbility._no_template_kwargs.clear()
    res, calls = _run(monkeypatch, [_Resp(400, {"error": "image too large"}),
                                    _Resp(400, {"error": "image too large"})],
                      base_url="https://bad.test/v1", model="b")
    assert res["success"] is False
    assert ("https://bad.test/v1", "b") not in ia.ImageAnalysisAbility._no_template_kwargs
    res, calls = _run(monkeypatch, [_ok()], base_url="https://bad.test/v1", model="b")
    assert calls[0]["chat_template_kwargs"] == {"enable_thinking": False}
