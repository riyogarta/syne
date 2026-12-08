"""Driver registry for LLM providers.

Maps driver names to provider classes and handles provider instantiation
from model registry entries.
"""

import asyncio
import json
import logging
import os
import time
from typing import Optional, Type

from .provider import LLMProvider, ChatMessage, ChatResponse, clean_capabilities
from .google import GoogleProvider
from .vertex import VertexProvider, detect_vertex_region
from .codex import CodexProvider
from .xai import XaiProvider
from .openai import OpenAIProvider
from .together import TogetherProvider
from .hybrid import HybridProvider
from .anthropic import AnthropicProvider
from .ollama import OllamaProvider
from .unavailable import UnavailableProvider

logger = logging.getLogger("syne.llm.drivers")

# Cache for auto-detected Vertex AI region (keyed by API key + model ID)
_vertex_region_cache: dict[str, str] = {}

# Driver name → Provider class mapping
_DRIVER_MAP: dict[str, Type[LLMProvider]] = {
    "google_cca": GoogleProvider,
    "vertex": VertexProvider,
    "codex": CodexProvider,
    "xai": XaiProvider,
    "openai_compat": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "others": OpenAIProvider,
}


def get_driver(driver_name: str) -> Optional[Type[LLMProvider]]:
    """Get the provider class for a driver name.
    
    Args:
        driver_name: Driver identifier (e.g., 'google_cca', 'codex', 'openai_compat')
        
    Returns:
        Provider class or None if not found
    """
    return _DRIVER_MAP.get(driver_name)


def list_drivers() -> list[str]:
    """List all available driver names."""
    return list(_DRIVER_MAP.keys())


_DRIVER_PROVIDER = {
    "google_cca": "google",
    "vertex": "vertex",
    "codex": "codex",
    "xai": "xai",
    "anthropic": "anthropic",
    "ollama": "ollama",
    "together": "together",
}


def provider_from_base_url(base_url: str) -> str:
    """Provider name of an OpenAI-compatible endpoint, from its base_url."""
    u = (base_url or "").lower()
    if "groq.com" in u:
        return "groq"
    if "together" in u:
        return "together"
    if "openrouter" in u:
        return "openrouter"
    return "openai"


def provider_for_entry(entry: dict) -> str:
    """Provider name (anthropic, openai, together, ollama, ...) of a /models
    entry, for error messages. Never raises."""
    entry = entry or {}
    driver = entry.get("driver") or ""
    if driver == "openai_compat":
        return provider_from_base_url(entry.get("base_url") or "https://api.openai.com/v1")
    if driver == "others":
        return entry.get("provider_name") or "others"
    return _DRIVER_PROVIDER.get(driver, driver)


async def create_provider(model_entry: dict) -> LLMProvider:
    """Instantiate a provider from a model registry entry and apply the
    entry's optional ``capabilities`` overrides (see provider.CAPABILITY_SCHEMA).

    Invalid capability keys/values are dropped with a warning so a typo in the
    registry never takes the model down; anything not overridden keeps the
    driver's auto-detection from the model name.
    """
    provider = await _create_provider_raw(model_entry)
    caps, errors = clean_capabilities(model_entry.get("capabilities"))
    for err in errors:
        logger.warning(
            f"Ignoring capability for {model_entry.get('key', model_entry.get('model_id'))}: {err}"
        )
    if caps:
        provider.capabilities = caps
    # v1.23.55: error messages name the /models entry (label), not just the
    # driver, e.g. "[API Claude 5.5 (anthropic, claude-opus-5-5)]".
    try:
        provider.entry_label = model_entry.get("label") or ""
        provider.entry_key = model_entry.get("key") or ""
    except Exception:
        pass
    return provider


async def _create_provider_raw(model_entry: dict) -> LLMProvider:
    """Instantiate a provider from a model registry entry.
    
    Args:
        model_entry: Dict with keys:
            - driver: Driver name ('google_cca', 'codex', 'openai_compat')
            - model_id: Model identifier for the provider
            - auth: Auth method ('oauth', 'api_key')
            - base_url: (optional) API base URL for openai_compat
            - credential_key: (optional) Config key for API credentials
            
    Returns:
        Configured LLMProvider instance
        
    Raises:
        RuntimeError: If driver not found or configuration error
    """
    driver_name = model_entry.get("driver")
    model_id = model_entry.get("model_id")
    
    if not driver_name:
        raise RuntimeError(f"Model entry missing 'driver': {model_entry}")
    
    driver_class = get_driver(driver_name)
    if not driver_class:
        raise RuntimeError(f"Unknown driver: {driver_name}")
    
    # ═══════════════════════════════════════════════════════════════
    # Google Gemini (API key only — Gemini OAuth was shut down by Google)
    # ═══════════════════════════════════════════════════════════════
    if driver_name == "google_cca":
        auth = model_entry.get("auth", "oauth")
        if auth == "api_key":
            credential_key = model_entry.get("credential_key")
            api_key = await _load_api_key(credential_key)
            if not api_key:
                raise RuntimeError(
                    f"No API key found for {model_entry.get('label', model_id)}. "
                    f"Set {credential_key} in config."
                )
            return GoogleProvider(
                api_key=api_key,
                chat_model=model_id,
                base_url=model_entry.get("base_url"),
            )
        else:
            raise RuntimeError(
                f"{model_entry.get('label', model_id)} uses Gemini OAuth, which Google has shut down. "
                "Add the model again with a Gemini API key (or use Vertex AI) via /models."
            )
    
    # ═══════════════════════════════════════════════════════════════
    # Vertex AI (API key + region)
    # ═══════════════════════════════════════════════════════════════
    elif driver_name == "vertex":
        credential_key = model_entry.get("credential_key")
        api_key = await _load_api_key(credential_key)
        if not api_key:
            raise RuntimeError(
                f"No API key found for {model_entry.get('label', model_id)}. "
                f"Set {credential_key} in config."
            )
        _cache_key = f"{api_key}|{model_id}"
        region = model_entry.get("region", "") or _vertex_region_cache.get(_cache_key, "")
        if not region:
            region = await detect_vertex_region(api_key, model_id, model_entry.get("project_id", ""))
            _vertex_region_cache[_cache_key] = region
        return VertexProvider(
            api_key=api_key,
            region=region,
            project_id=model_entry.get("project_id", ""),
            chat_model=model_id,
        )

    # ═══════════════════════════════════════════════════════════════
    # Codex (ChatGPT OAuth)
    # ═══════════════════════════════════════════════════════════════
    elif driver_name == "codex":
        access_token, refresh_token, expires_at = await _load_codex_tokens()
        provider = CodexProvider(
            access_token=access_token,
            refresh_token=refresh_token,
            chat_model=model_id,
        )
        provider._token_expires_at = expires_at
        return provider
    
    # ═══════════════════════════════════════════════════════════════
    # xAI Grok (SuperGrok / X Premium+ OAuth, device-code login)
    # ═══════════════════════════════════════════════════════════════
    elif driver_name == "xai":
        from ..auth.xai_oauth import load_tokens as _load_xai_tokens
        access_token, refresh_token, expires_at = await _load_xai_tokens()
        provider = XaiProvider(
            access_token=access_token,
            refresh_token=refresh_token,
            chat_model=model_id,
        )
        provider._token_expires_at = expires_at
        return provider

    # ═══════════════════════════════════════════════════════════════
    # Anthropic Claude (OAuth via claude.ai)
    # ═══════════════════════════════════════════════════════════════
    elif driver_name == "anthropic":
        # auth="api_key" must use the configured key, not DB OAuth creds.
        anth_api_key = None
        if model_entry.get("auth") == "api_key":
            credential_key = model_entry.get("credential_key") or "credential.anthropic_api_key"
            anth_api_key = await _load_api_key(credential_key)
            if not anth_api_key:
                raise RuntimeError(
                    f"No API key found for {model_entry.get('label', model_id)}. "
                    f"Set {credential_key} in config."
                )
        provider = AnthropicProvider(
            chat_model=model_id,
            api_key=anth_api_key,
        )
        # Pre-load token at init time — avoids lazy-load delay/error on first chat
        try:
            await provider._load_token()
            logger.info(f"Anthropic token pre-loaded (oauth={provider._is_oauth})")
        except Exception as e:
            logger.warning(f"Anthropic token pre-load failed (will retry on first chat): {e}")
        return provider
    
    # ═══════════════════════════════════════════════════════════════
    # OpenAI-Compatible (Groq, Together, OpenRouter, etc.)
    # ═══════════════════════════════════════════════════════════════
    elif driver_name == "openai_compat":
        base_url = model_entry.get("base_url", "https://api.openai.com/v1")
        credential_key = model_entry.get("credential_key")

        # Load API key from config or environment
        api_key = await _load_api_key(credential_key)
        if not api_key:
            raise RuntimeError(
                f"No API key found for {model_entry.get('label', model_id)}. "
                f"Set {credential_key} in config or corresponding env var."
            )

        provider_name = provider_from_base_url(base_url)

        return OpenAIProvider(
            api_key=api_key,
            chat_model=model_id,
            base_url=base_url,
            provider_name=provider_name,
        )

    # ═══════════════════════════════════════════════════════════════
    # Others — generic OpenAI-compatible for unsupported providers
    # (Mistral, Cohere, DeepSeek, xAI, etc.)
    # ═══════════════════════════════════════════════════════════════
    elif driver_name == "others":
        base_url = model_entry.get("base_url")
        if not base_url:
            raise RuntimeError(
                f"'others' driver requires base_url for {model_entry.get('label', model_id)}."
            )
        credential_key = model_entry.get("credential_key")

        api_key = await _load_api_key(credential_key)
        if not api_key:
            raise RuntimeError(
                f"No API key found for {model_entry.get('label', model_id)}. "
                f"Set {credential_key} in config or corresponding env var."
            )

        provider_name = model_entry.get("provider_name", "others")

        return OpenAIProvider(
            api_key=api_key,
            chat_model=model_id,
            base_url=base_url,
            provider_name=provider_name,
        )

    raise RuntimeError(f"Unhandled driver: {driver_name}")


async def create_embedding_provider(embed_entry: dict) -> LLMProvider:
    """Instantiate an embedding provider from an embedding registry entry.
    
    Args:
        embed_entry: Dict with keys:
            - driver: 'together' or 'openai_compat'
            - model_id: Embedding model name
            - auth: 'api_key'
            - credential_key: Config key for API credentials
            - base_url: (optional) API base URL for openai_compat
            - dimensions: (optional) Embedding dimensions
            
    Returns:
        Configured LLMProvider instance. Raises RuntimeError on failure.
    """
    driver_name = embed_entry.get("driver")
    model_id = embed_entry.get("model_id")
    credential_key = embed_entry.get("credential_key")
    
    if not driver_name or not model_id:
        raise RuntimeError(f"Embedding entry missing driver/model_id: {embed_entry}")
    
    if driver_name == "ollama":
        # Ollama needs no API key — local only
        base_url = embed_entry.get("base_url", "http://localhost:11434")
        return OllamaProvider(
            embedding_model=model_id,
            base_url=base_url,
            keep_alive=embed_entry.get("keep_alive"),   # v1.23.89, per model
        )
    
    # API-key-based providers need a key
    api_key = await _load_api_key(credential_key)
    if not api_key:
        raise RuntimeError(
            f"No API key for embedding provider {embed_entry.get('label', model_id)} ({credential_key})"
        )

    if driver_name == "together":
        return TogetherProvider(
            api_key=api_key,
            embedding_model=model_id,
        )
    elif driver_name == "openai_compat":
        base_url = embed_entry.get("base_url", "https://api.openai.com/v1")
        return OpenAIProvider(
            api_key=api_key,
            chat_model="unused",
            base_url=base_url,
            provider_name="embedding",
        )
    else:
        raise RuntimeError(f"Unsupported embedding driver: {driver_name}")


async def create_hybrid_provider(model_entry: dict) -> LLMProvider:
    """Create a HybridProvider with chat from model_entry and embedding from registry.
    
    Uses the embedding model registry (provider.embedding_models + provider.active_embedding)
    to select the embedding provider (installs without a registry use the legacy
    Together AI key). A failing embedding model raises — no silent switch.
    
    Args:
        model_entry: Model registry entry for chat provider
        
    Returns:
        HybridProvider with chat and embedding capabilities
    """
    from ..db.models import get_config
    
    chat_provider = await create_provider(model_entry)
    # A broken embedding config must not take chat down with it: every chat
    # model would otherwise fail to build. The error is kept and raised, as
    # is, by embed()/embed_batch() only — no silent switch to another model.
    try:
        embed_provider = await create_active_embedding_provider()
    except Exception as embed_err:
        logger.error(
            f"Embedding model failed to load (chat continues): "
            f"{type(embed_err).__name__}: {embed_err}",
            exc_info=True,
        )
        embed_provider = UnavailableProvider(
            embed_err, label="embedding", embed_error=embed_err,
        )
    if embed_provider is None:
        return chat_provider
    return HybridProvider(chat_provider=chat_provider, embed_provider=embed_provider)


async def create_active_embedding_provider() -> Optional[LLMProvider]:
    """Build the embedding provider selected in /embedding.

    Raises if the selected embedding model is missing or cannot be built —
    there is no silent switch to another embedding provider. Returns None
    only when no embedding model is configured at all.
    """
    from ..db.models import get_config

    embed_models = await get_config("provider.embedding_models", None)
    active_embed_key = await get_config("provider.active_embedding", None)

    if embed_models and active_embed_key:
        embed_entry = get_model_from_list(embed_models, active_embed_key)
        if not embed_entry:
            raise RuntimeError(
                f"Embedding model '{active_embed_key}' not found in provider.embedding_models."
            )
        embed_provider = await create_embedding_provider(embed_entry)
        logger.info(f"Using embedding: {embed_entry.get('label', active_embed_key)}")
        return embed_provider

    # No embedding registry configured: legacy Together AI key.
    together_key = os.environ.get("TOGETHER_API_KEY")
    if not together_key:
        together_key = await get_config("credential.together_api_key", None)
    if together_key:
        return TogetherProvider(
            api_key=together_key,
            embedding_model="BAAI/bge-base-en-v1.5",
        )

    logger.warning(
        "No embedding provider configured. Memory search will not work. "
        "Choose one in /embedding."
    )
    return None


async def create_unavailable_provider(error: Exception, label: str = "") -> LLMProvider:
    """Placeholder for a chosen chat model that failed to load.

    Chat re-raises ``error`` unchanged; embedding still works through the
    active embedding provider (memory does not depend on the chat model).
    """
    embed_provider = None
    embed_error = None
    try:
        embed_provider = await create_active_embedding_provider()
    except Exception as e:
        embed_error = e
    return UnavailableProvider(
        error, label=label, embed_provider=embed_provider, embed_error=embed_error,
    )


async def _load_codex_tokens() -> tuple[str, str, float]:
    """Load Codex OAuth tokens from DB or environment.
    
    Returns:
        Tuple of (access_token, refresh_token, expires_at)
        
    Raises:
        RuntimeError: If tokens not found
    """
    from ..db.models import get_config
    
    # Try DB first
    access_token = await get_config("credential.codex_access_token", "")
    refresh_token = await get_config("credential.codex_refresh_token", "")
    expires_at = await get_config("credential.codex_expires_at", 0)
    if access_token:
        return access_token, refresh_token, float(expires_at or 0)
    
    # Try environment
    access_token = os.environ.get("CODEX_ACCESS_TOKEN", "")
    refresh_token = os.environ.get("CODEX_REFRESH_TOKEN", "")
    if access_token:
        return access_token, refresh_token, 0
    
    raise RuntimeError(
        "No Codex OAuth tokens found. Store them via:\n"
        "  update_config(key='credential.codex_access_token', value='...')\n"
        "  update_config(key='credential.codex_refresh_token', value='...')"
    )


async def _load_api_key(credential_key: Optional[str]) -> Optional[str]:
    """Load API key from config or environment.
    
    Args:
        credential_key: Config key like 'credential.groq_api_key'
        
    Returns:
        API key string or None
    """
    from ..db.models import get_config
    
    # Try DB config first
    if credential_key:
        key = await get_config(credential_key)
        if key:
            return key
    
    # Try environment variables
    if credential_key:
        # Convert 'credential.groq_api_key' → 'GROQ_API_KEY'
        env_name = credential_key.split(".")[-1].upper()
        env_val = os.environ.get(env_name)
        if env_val:
            return env_val
    
    return None


async def probe_embedding(embed_entry: dict, timeout: int = 10) -> tuple[bool, str, int]:
    """Generate one test embedding.

    Returns (success, error_message, dimensions of the vector the model
    really produced - 0 on failure). The dimension comes from the live
    vector, never from the registry entry.
    """
    try:
        provider = await create_embedding_provider(embed_entry)
        if not provider:
            return False, "Failed to create provider (missing API key?)", 0

        model_id = embed_entry.get("model_id", "")
        result = await asyncio.wait_for(
            provider.embed("test embedding", model=model_id),
            timeout=timeout,
        )

        if result and result.vector and len(result.vector) > 0:
            dims = len(result.vector)
            logger.info(f"Embedding test passed: {embed_entry.get('label')} → {dims} dims")
            return True, "", dims
        else:
            return False, "Empty embedding response", 0

    except asyncio.TimeoutError:
        return False, f"Timeout after {timeout}s", 0
    except Exception as e:
        error_msg = str(e)
        if hasattr(e, "response") and hasattr(e.response, "status_code"):
            error_msg = f"HTTP {e.response.status_code}: {error_msg[:100]}"
        return False, error_msg[:200], 0


async def test_embedding(embed_entry: dict, timeout: int = 10) -> tuple[bool, str]:
    """Test an embedding provider. Returns (success, error_message)."""
    ok, err, _dims = await probe_embedding(embed_entry, timeout=timeout)
    return ok, err


async def test_model(provider: LLMProvider, timeout: int = 10) -> tuple[bool, str]:
    """Send a simple test message to verify provider works.
    
    Args:
        provider: LLMProvider instance to test
        timeout: Timeout in seconds
        
    Returns:
        Tuple of (success, error_message)
        - success=True, error_message="" on success
        - success=False, error_message="..." on failure
    """
    test_messages = [
        ChatMessage(role="user", content="Compatibility test. Reply OK.")
    ]
    
    try:
        response = await asyncio.wait_for(
            provider.chat(test_messages),
            timeout=timeout,
        )
        
        if response and response.content and len(response.content.strip()) > 0:
            logger.info(f"Model test passed: {provider.name} → '{response.content[:50]}'")
            return True, ""
        else:
            return False, "Empty response from model"
            
    except asyncio.TimeoutError:
        return False, f"Timeout after {timeout}s"
    except Exception as e:
        error_msg = str(e)
        # Extract useful part from HTTP errors
        if "HTTPStatusError" in type(e).__name__ or "status" in error_msg.lower():
            # Try to get status code
            if hasattr(e, "response") and hasattr(e.response, "status_code"):
                error_msg = f"HTTP {e.response.status_code}: {error_msg[:100]}"
        return False, error_msg[:200]


def get_model_from_list(models: list[dict], model_key: str) -> Optional[dict]:
    """Find a model entry by its key.
    
    Args:
        models: List of model registry entries
        model_key: The 'key' field to search for
        
    Returns:
        Model entry dict or None
    """
    for model in models:
        if model.get("key") == model_key:
            return model
    return None
