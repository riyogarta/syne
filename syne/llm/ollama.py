"""Ollama provider — local embedding via qwen3-embedding.

Connects to Ollama's REST API (default: http://localhost:11434).
Only implements embed/embed_batch — no chat support (use other providers for chat).
"""

import asyncio
import httpx
import logging
import random
import re
from typing import Optional
from .provider import LLMProvider, ChatMessage, ChatResponse, EmbeddingResponse, StreamCallbacks

logger = logging.getLogger("syne.llm.ollama")

# Serialize concurrent embed requests — Ollama on small CPU servers can't
# handle parallel requests well (model load contention).
_EMBED_SEMAPHORE = asyncio.Semaphore(1)

# Recall embeds (embed_fast) in flight. Background embeds (history,
# memory_store, guard) hold off while any is running, so a recall never
# queues on Ollama (one request at a time) behind a NEW long background
# request. Bounded by _FAST_YIELD_MAX so a stream of recalls cannot
# starve background work.
_fast_inflight = 0
_fast_idle = asyncio.Event()
_fast_idle.set()
_FAST_YIELD_MAX = 30.0


async def _yield_to_recall() -> None:
    """Wait (bounded) until no recall embed is in flight."""
    if _fast_idle.is_set():
        return
    try:
        await asyncio.wait_for(_fast_idle.wait(), _FAST_YIELD_MAX)
    except asyncio.TimeoutError:
        logger.warning(
            f"Background embed waited {_FAST_YIELD_MAX:.0f}s for recall embeds; proceeding"
        )

_EMBED_TIMEOUT = 120.0  # was 30s — local Ollama can be slow under load / cold start
_BATCH_TIMEOUT = 180.0
_MAX_RETRIES = 3
_BASE_DELAY = 1.0  # initial backoff

# v1.23.89: how long Ollama keeps the embedding model loaded after a request,
# sent with every request (per model entry, field "keep_alive"). Ollama's
# own default is 5 minutes; a cold load took up to 65 s on the owner's
# server, far past the 10 s recall embed. -1 = keep it loaded.
DEFAULT_KEEP_ALIVE = -1
_KEEP_ALIVE_RE = re.compile(r"^-?\d+(?:\.\d+)?(?:ms|s|m|h)?$")


def normalize_keep_alive(value):
    """A keep_alive value Ollama accepts: an integer number of seconds
    (-1 = forever, 0 = unload at once) or a duration string like "30m",
    "24h". None, empty or anything else gives DEFAULT_KEEP_ALIVE."""
    if isinstance(value, bool) or value is None:
        return DEFAULT_KEEP_ALIVE
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value == value and abs(value) < 1e12 else DEFAULT_KEEP_ALIVE
    text = str(value).strip().lower()
    if not text or not _KEEP_ALIVE_RE.match(text):
        return DEFAULT_KEEP_ALIVE
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    return text


def describe_keep_alive(value) -> str:
    v = normalize_keep_alive(value)
    if isinstance(v, int):
        if v < 0:
            return "forever (-1)"
        if v == 0:
            return "unload after each request (0)"
        return f"{v}s"
    return v


class OllamaProvider(LLMProvider):
    """Ollama provider for local embeddings."""

    keep_alive = DEFAULT_KEEP_ALIVE

    def __init__(
        self,
        embedding_model: str = "qwen3-embedding:0.6b",
        base_url: str = "http://localhost:11434",
        keep_alive=DEFAULT_KEEP_ALIVE,
    ):
        self.embedding_model = embedding_model
        self.base_url = base_url.rstrip("/")
        self.keep_alive = normalize_keep_alive(keep_alive)

    @property
    def name(self) -> str:
        return "ollama"

    @property
    def supports_vision(self) -> bool:
        return False

    async def chat(
        self,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[list[dict]] = None,
        thinking_budget: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        stream_callbacks: Optional[StreamCallbacks] = None,
    ) -> ChatResponse:
        """Not supported — Ollama provider is embedding-only."""
        raise NotImplementedError("OllamaProvider is embedding-only. Use another provider for chat.")

    async def embed(
        self,
        text: str,
        model: Optional[str] = None,
    ) -> EmbeddingResponse:
        """Generate an embedding vector using Ollama's /api/embed endpoint.

        Serialized via semaphore (Ollama on small servers can't handle
        concurrent embed requests well) and retried on timeout/network errors.
        """
        model = model or self.embedding_model

        last_exc: Exception | None = None
        async with _EMBED_SEMAPHORE:
            for attempt in range(_MAX_RETRIES):
                try:
                    await _yield_to_recall()
                    async with httpx.AsyncClient(timeout=_EMBED_TIMEOUT) as client:
                        resp = await client.post(
                            f"{self.base_url}/api/embed",
                            json={"model": model, "input": text, "keep_alive": self.keep_alive},
                        )
                        resp.raise_for_status()
                        data = resp.json()
                    vector = data["embeddings"][0]
                    return EmbeddingResponse(
                        vector=vector,
                        model=model,
                        dimensions=len(vector),
                        input_tokens=0,
                    )
                except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as e:
                    last_exc = e
                    if attempt < _MAX_RETRIES - 1:
                        delay = _BASE_DELAY * (2 ** attempt) * random.uniform(0.8, 1.2)
                        logger.warning(
                            f"Ollama embed {type(e).__name__}, retry {attempt + 1}/{_MAX_RETRIES} in {delay:.1f}s"
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise

        # Should not reach here, but appease the type-checker
        if last_exc:
            raise last_exc
        raise RuntimeError("Ollama embed failed without exception")

    async def embed_fast(self, text: str, timeout: float = 10.0) -> EmbeddingResponse:
        """Single attempt, no retry, bounded by ``timeout``. Used by the
        recall path of a chat turn (syne.embed_health.quick_embed) so a dead
        Ollama is noticed in seconds instead of after ~6 minutes of retries.

        Deliberately NOT behind _EMBED_SEMAPHORE: a slow background embed
        (memory_store, history, guard: 120s x 3 under the semaphore) would
        otherwise eat the whole budget and a healthy Ollama would be reported
        down. One short extra request is cheap; Ollama queues it itself.
        An HTTP error keeps Ollama's own message (e.g. model not found).
        """
        model = self.embedding_model

        async def _one() -> EmbeddingResponse:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": model, "input": text, "keep_alive": self.keep_alive},
                )
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"Ollama HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                data = resp.json()
            vector = data["embeddings"][0]
            return EmbeddingResponse(
                vector=vector, model=model, dimensions=len(vector), input_tokens=0,
            )

        global _fast_inflight
        _fast_inflight += 1
        _fast_idle.clear()
        try:
            return await asyncio.wait_for(_one(), timeout)
        finally:
            _fast_inflight -= 1
            if _fast_inflight == 0:
                _fast_idle.set()

    async def embed_batch(
        self,
        texts: list[str],
        model: Optional[str] = None,
    ) -> list[EmbeddingResponse]:
        """Generate embeddings for multiple texts.

        Ollama /api/embed supports batch via input=[...].
        Serialized + retried like embed().
        """
        model = model or self.embedding_model

        last_exc: Exception | None = None
        async with _EMBED_SEMAPHORE:
            for attempt in range(_MAX_RETRIES):
                try:
                    await _yield_to_recall()
                    async with httpx.AsyncClient(timeout=_BATCH_TIMEOUT) as client:
                        resp = await client.post(
                            f"{self.base_url}/api/embed",
                            json={"model": model, "input": texts,
                                  "keep_alive": self.keep_alive},
                        )
                        resp.raise_for_status()
                        data = resp.json()
                    return [
                        EmbeddingResponse(
                            vector=vec,
                            model=model,
                            dimensions=len(vec),
                            input_tokens=0,
                        )
                        for vec in data["embeddings"]
                    ]
                except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as e:
                    last_exc = e
                    if attempt < _MAX_RETRIES - 1:
                        delay = _BASE_DELAY * (2 ** attempt) * random.uniform(0.8, 1.2)
                        logger.warning(
                            f"Ollama embed_batch {type(e).__name__}, retry {attempt + 1}/{_MAX_RETRIES} in {delay:.1f}s"
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise

        if last_exc:
            raise last_exc
        raise RuntimeError("Ollama embed_batch failed without exception")


async def check_ollama_available(base_url: str = "http://localhost:11434") -> bool:
    """Check if Ollama server is running and reachable."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{base_url.rstrip('/')}/api/tags")
            return resp.status_code == 200
    except Exception:
        return False


async def check_model_available(
    model: str = "qwen3-embedding:0.6b",
    base_url: str = "http://localhost:11434",
) -> bool:
    """Check if a specific model is already pulled in Ollama."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{base_url.rstrip('/')}/api/tags")
            if resp.status_code != 200:
                return False
            data = resp.json()
            model_names = [m.get("name", "") for m in data.get("models", [])]
            # Check both exact match and without tag
            model_base = model.split(":")[0]
            return any(
                m == model or m.startswith(f"{model_base}:")
                for m in model_names
            )
    except Exception:
        return False
