"""v1.24.05: xAI Grok OAuth draws via the Responses image_generation tool."""
import asyncio
import json

import httpx

from syne.abilities import image_gen as G
from syne.llm.xai import XaiProvider


def test_xai_request_uses_responses_tool(monkeypatch):
    seen = {}
    sse = "data: " + json.dumps({"type": "response.output_item.done", "item": {
        "type": "image_generation_call", "result": "aGVsbG8="}}) + "\n\n"

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, text=sse)

    real = httpx.AsyncClient
    monkeypatch.setattr(G.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    prov = XaiProvider(access_token="tok", refresh_token="r")
    prov._token_expires_at = 9e12
    out = asyncio.run(G.ImageGenAbility()._gen_codex("pak tua di sawah", prov, "grok-4.6", "Grok"))
    assert out == b"hello"
    assert seen["url"] == "https://api.x.ai/v1/responses"
    assert seen["auth"] == "Bearer tok"
    assert seen["body"]["model"] == "grok-4.6"
    assert seen["body"]["tools"] == [{"type": "image_generation"}]
    assert seen["body"]["input"] == [{"role": "user", "content": "pak tua di sawah"}]
