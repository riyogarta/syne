"""Syne Agent — ties everything together."""

import asyncio
import logging
import os
from pathlib import Path
from typing import Optional

from .config import SyneSettings
from .db.connection import init_db, close_db
from .db.models import get_config, set_config, get_or_create_user, migrate_access_levels
from .llm.provider import LLMProvider
from .llm.drivers import (
    create_hybrid_provider,
    create_unavailable_provider,
    get_model_from_list,
)
from .llm.unavailable import UnavailableProvider
from .memory.engine import MemoryEngine
from .tools.registry import ToolRegistry
from .abilities import AbilityRegistry
from .abilities.loader import load_all_abilities
from .context import ContextManager
from .conversation import ConversationManager
from .subagent import SubAgentManager
from .security import check_rule_removal
from .consent import ConsentStore, make_key, content_hash, DEFAULT_TTL_SECONDS, DEFAULT_MODE, DEFAULT_CONSENT_ENABLED

logger = logging.getLogger("syne.agent")

# Config keys the update_config tool may read but never write.
_TOOL_PROTECTED_CONFIG_PREFIXES = ("provider.", "credential.")



def _conv_inbound(conv):
    """The InboundContext of the turn conv is running (not the latest one)."""
    f = getattr(conv, "_inb", None)
    return f() if callable(f) else getattr(conv, "inbound", None)

class SyneAgent:
    """The main Syne agent. Initializes all components and handles messages."""

    def __init__(self, settings: SyneSettings):
        self.settings = settings
        self.provider: Optional[LLMProvider] = None
        self.memory: Optional[MemoryEngine] = None
        self.tools: ToolRegistry = ToolRegistry()
        self.abilities: AbilityRegistry = AbilityRegistry()
        self.context_mgr: Optional[ContextManager] = None
        self.conversations: Optional[ConversationManager] = None
        self.subagents: Optional[SubAgentManager] = None
        self._running = False
        self._cli_cwd: Optional[str] = None  # Set by CLI channel to override exec cwd
        self.gateway = None  # Set by main.py if gateway is enabled
        self._consent = ConsentStore(ttl_seconds=DEFAULT_TTL_SECONDS, mode=DEFAULT_MODE)  # consent-system grant cache

        # Workspace directory — central location for all generated/uploaded files
        project_root = str(Path(__file__).resolve().parent.parent)
        self.workspace = os.path.join(project_root, "workspace")
        self.workspace_uploads = os.path.join(self.workspace, "uploads")
        self.workspace_outputs = os.path.join(self.workspace, "outputs")
        self.workspace_temp = os.path.join(self.workspace, "temp")
        for d in (self.workspace, self.workspace_uploads, self.workspace_outputs, self.workspace_temp):
            os.makedirs(d, exist_ok=True)

        # Set workspace for file_write tool (resolves relative paths here)
        from .tools.file_ops import set_workspace
        set_workspace(self.workspace)

    async def start(self, background: bool = True):
        """Start the agent — initialize DB, provider, memory, tools.

        background=False (syne cli, repair --fix) leaves out the BM25
        backfill and the KG worker: they belong to the service (v1.23.15).
        """
        logger.info("Starting Syne agent...")

        # 1. Database
        await init_db(self.settings.database_url)
        logger.info("Database connected.")

        # 1.2. Schema migration — apply any pending ALTER TABLE / new columns.
        # Runs on EVERY service start so schema is guaranteed up to date,
        # independent of whether `syne update` triggered it.
        await self._run_startup_migration()

        # 1.5. Migrate old access levels (admin→owner, friend/pending→public)
        await migrate_access_levels()

        # 1.6. Config snapshot — taken before provider init.
        from .db.config_snapshot import auto_snapshot
        await auto_snapshot("startup")

        # 2. LLM Provider
        self.provider = await self._init_provider()
        logger.info(f"LLM provider: {self.provider.name}")

        # 2.5. Proactive OAuth token refresh (before first API call)
        await self._ensure_token_fresh()

        # 3. Memory
        self.memory = MemoryEngine(self.provider)
        logger.info("Memory engine ready.")

        # 3.5. Agent name (identity.name) for tool descriptions that name the agent.
        try:
            from .db.models import get_identity
            self._agent_name = str((await get_identity()).get("name") or "").strip()
        except Exception:
            self._agent_name = ""

        # 4. Built-in Tools (memory, subagent)
        self._register_default_tools()
        logger.info(f"Built-in tools registered: {len(self.tools.list_tools('owner'))}")

        # 5. Abilities (modular capabilities)
        ability_count = await load_all_abilities(self.abilities)
        logger.info(f"Abilities loaded: {ability_count}")

        # 6. Context Manager — read context_window from active model entry, fallback to provider default
        models = await get_config("provider.models", None)
        active_key = await get_config("provider.active_model", None)
        ctx_window = None
        _cpt = None  # chars_per_token from model entry
        if models and active_key:
            entry = get_model_from_list(models, active_key)
            if entry:
                ctx_window = int(entry.get("context_window", 0)) or None
                _params = entry.get("params") or {}
                _cpt = _params.get("chars_per_token")
        ctx_window = ctx_window or self.provider.context_window
        reserved = self.provider.reserved_output_tokens
        from .context import DEFAULT_CHARS_PER_TOKEN
        _cpt = float(_cpt) if _cpt else DEFAULT_CHARS_PER_TOKEN
        self.context_mgr = ContextManager(max_context_tokens=ctx_window, reserved_output_tokens=reserved, chars_per_token=_cpt)
        logger.info(f"Context window: {ctx_window} tokens (reserved output: {reserved}, chars_per_token: {_cpt})")

        # 6.5. Rate Limiter
        logger.info("Rate limiter initialized.")

        # 7. Sub-agent Manager
        from .boot import build_subagent_prompt
        # Lightweight prompt — identity + rules only (avoids token limit errors)
        system_prompt = await build_subagent_prompt()
        self.subagents = SubAgentManager(
            provider=self.provider,
            system_prompt=system_prompt,
        )
        self.subagents.tools = self.tools
        self.subagents.abilities = self.abilities
        await self.subagents.cleanup_stale_runs()
        logger.info("Sub-agent manager ready (with tool access).")

        # 8. Conversation Manager
        self.conversations = ConversationManager(
            provider=self.provider,
            memory=self.memory,
            tools=self.tools,
            abilities=self.abilities,
            context_mgr=self.context_mgr,
            subagents=self.subagents,
        )
        self.conversations.workspace_outputs = self.workspace_outputs
        self.conversations._agent = self  # Back-reference for per-group model override

        self._running = True

        # 9. Background token refresh task
        self._token_refresh_task = asyncio.create_task(self._periodic_token_refresh())

        # 10. Background memory dedup — DISABLED (too aggressive for religious texts)
        # Can still be triggered manually via /memory dedup
        # self._dedup_task = asyncio.create_task(self._periodic_memory_dedup())

        # 11. BM25 keyword index: index rows written before migration 51, in
        # small batches in the background (never holds up startup).
        if background:
            from .memory.bm25_backfill import run_backfill
            self._bm25_backfill_task = asyncio.create_task(run_backfill())

        # 12. KG ingestion (KG-RAG stage 2): LLM extraction of entities and
        # relations from new memories and chat messages, in the background.
        if background:
            from .memory.kg_extract import run_worker as _kg_worker
            self._kg_extract_task = asyncio.create_task(_kg_worker(
                lambda: self.conversations.provider if self.conversations else self.provider,
                # A getter (v1.23.29): reload_provider() replaces self.memory.
                embed_provider_getter=lambda: self.memory.provider if self.memory else None,
            ))

        # 13. v1.23.89: load the Ollama embedding model now, not on the first
        # recall (a cold load can take a minute, the recall waits 10 s).
        if background:
            from .embed_health import warm_up as _warm_up
            self._embed_warmup_task = asyncio.create_task(_warm_up(
                lambda: self.memory.provider if self.memory else None))

        logger.info("Syne agent started.")

    async def _run_startup_migration(self):
        """Apply schema migrations at service start.

        Runs schema.sql against the live DB so any pending ALTER TABLE /
        ADD COLUMN statements are applied. Idempotent — uses IF NOT EXISTS
        / CREATE IF NOT EXISTS patterns. Safe to run on every start.

        Failures are logged but non-fatal — the service still starts even
        if migration partially fails, since most ALTERs are additive.
        """
        import os as _os
        from .db.connection import get_connection

        syne_dir = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        schema_path = _os.path.join(syne_dir, "syne", "db", "schema.sql")
        if not _os.path.exists(schema_path):
            logger.warning(f"Schema file not found at {schema_path} — skipping migration")
            return

        try:
            from .cli.helpers import _split_sql_statements
        except Exception as e:
            logger.warning(f"Could not import SQL splitter: {e}")
            return

        try:
            with open(schema_path) as f:
                schema = f.read()
            statements = _split_sql_statements(schema)
            applied = 0
            errors = 0
            async with get_connection() as conn:
                for stmt in statements:
                    stmt = stmt.strip()
                    if not stmt or stmt.startswith("--"):
                        continue
                    try:
                        await conn.execute(stmt)
                        if stmt.upper().startswith("ALTER TABLE"):
                            applied += 1
                            logger.info(f"Migration applied: {' '.join(stmt.split()[:7])[:100]}")
                    except Exception as e:
                        errors += 1
                        logger.warning(f"Migration statement failed: {str(e)[:120]} | stmt={stmt[:80]}")
            logger.info(f"Startup migration complete: {applied} ALTER TABLE applied, {errors} errors")
        except Exception as e:
            logger.error(f"Startup migration failed: {e}", exc_info=True)

        # ── Versioned migrations (syne/db/migrations.py) ──
        # Run AFTER schema.sql idempotent re-apply so the schema_version row
        # exists in config table. Handles transformations that idempotent
        # rerun can't safely express (backfill, rename, type change, etc.).
        try:
            from .db.migrations import run_migrations
            async with get_connection() as conn:
                result = await run_migrations(conn)
            if result["applied"]:
                logger.info(
                    f"Versioned migrations applied: {result['applied']} "
                    f"(now at v{result['final_version']})"
                )
            else:
                logger.debug(f"Versioned migrations: up to date (v{result['final_version']})")
        except Exception as e:
            logger.error(f"Versioned migrations failed: {e}", exc_info=True)

    async def stop(self):
        """Stop the agent gracefully."""
        self._running = False
        if hasattr(self, '_dedup_task') and self._dedup_task:
            self._dedup_task.cancel()
            try:
                await self._dedup_task
            except asyncio.CancelledError:
                pass
        for _name in ('_bm25_backfill_task', '_kg_extract_task', '_embed_warmup_task'):
            _bf = getattr(self, _name, None)
            if _bf and not _bf.done():
                _bf.cancel()
                try:
                    await _bf
                except asyncio.CancelledError:
                    pass
        if hasattr(self, '_token_refresh_task') and self._token_refresh_task:
            self._token_refresh_task.cancel()
            try:
                await self._token_refresh_task
            except asyncio.CancelledError:
                pass
        await close_db()
        logger.info("Syne agent stopped.")

    async def reload_provider(self, raise_on_unavailable: bool = True):
        """Hot-reload the LLM provider from DB config.

        Called after /model switch to apply the new provider without restart.
        Updates: self.provider, memory engine, context manager, conversation manager, sub-agents.
        """
        # A default model that cannot be built becomes an UnavailableProvider
        # that raises its original error on use. The owner's choice stays in
        # config and no other model takes over. The error is re-raised at the
        # end so the caller (/models) shows it.
        # raise_on_unavailable=False is for callers that did not change the
        # default model (context window, thinking level, embedding, OAuth
        # login): the reload still applies, but an already-broken default
        # must not make their own action look failed or crash the handler.
        new_provider = await self._init_provider()
        self.provider = new_provider
        logger.info(f"Provider reloaded: {new_provider.name}")

        # Update memory engine
        self.memory = MemoryEngine(new_provider)

        # Re-wire the history_search embedding provider slot so the tool
        # keeps working after the owner switches embedding models via
        # /embedding. Without this, history_search would keep using the
        # stale provider until the process restarts.
        try:
            from .tools.history import set_embedding_provider
            set_embedding_provider(new_provider)
        except Exception as e:
            logger.warning(f"Failed to rewire history_search embedding provider: {e}")

        # Recreate ContextManager from new model's context_window
        models = await get_config("provider.models", None)
        active_key = await get_config("provider.active_model", None)
        ctx_window = None
        _cpt = None
        if models and active_key:
            entry = get_model_from_list(models, active_key)
            if entry:
                ctx_window = int(entry.get("context_window", 0)) or None
                _params = entry.get("params") or {}
                _cpt = _params.get("chars_per_token")
        ctx_window = ctx_window or self.provider.context_window
        reserved = self.provider.reserved_output_tokens
        from .context import DEFAULT_CHARS_PER_TOKEN
        _cpt = float(_cpt) if _cpt else DEFAULT_CHARS_PER_TOKEN
        self.context_mgr = ContextManager(max_context_tokens=ctx_window, reserved_output_tokens=reserved, chars_per_token=_cpt)
        logger.info(f"Context window updated: {ctx_window} tokens (reserved output: {reserved}, chars_per_token: {_cpt})")

        # Update conversation manager's provider + memory + context_mgr
        if self.conversations:
            # Remember the outgoing default BEFORE replacing it. Conversations
            # that follow the default share this exact object (conversation.py
            # assigns conv_provider = self.provider); per-user / group / WA /
            # Discord / node overrides get their own instance from
            # create_provider_for_model(), so an identity check tells them apart.
            old_default = self.conversations.provider
            self.conversations.provider = new_provider
            self.conversations.memory = self.memory
            self.conversations.context_mgr = self.context_mgr
            # Reload per-model params and reasoning_visible for active conversations
            _active_model_entry = None
            if models and active_key:
                _active_model_entry = get_model_from_list(models, active_key)
            for conv in self.conversations._active.values():
                conv.memory = self.memory
                # Only conversations on the default follow the new default.
                # Conversations with their own model keep it untouched.
                if conv.provider is not old_default:
                    continue
                conv.provider = new_provider
                conv.context_mgr = self.context_mgr
                if _active_model_entry:
                    conv.model_params = _active_model_entry.get("params") or conv.model_params
                    conv.reasoning_visible = bool(_active_model_entry.get("reasoning_visible", False))

        # Update sub-agent manager
        if self.subagents:
            self.subagents.provider = new_provider

        if raise_on_unavailable and isinstance(new_provider, UnavailableProvider):
            raise new_provider.error

    async def refresh_oauth_overrides(self, drivers: set) -> int:
        """Rebuild per-conversation override providers after an OAuth login.

        reload_provider() only swaps conversations that follow the default.
        A group / user / entry / node override built on an OAuth driver keeps
        its own provider instance, which still holds the old token. Rebuild
        those whose model entry uses one of ``drivers`` with auth=oauth.
        Returns how many were rebuilt.
        """
        from .llm.drivers import get_model_from_list

        if not self.conversations:
            return 0
        models = await get_config("provider.models", None) or []
        default = self.conversations.provider
        rebuilt = 0
        for conv in list(self.conversations._active.values()):
            key = getattr(conv, "_model_key", None)
            if not key or conv.provider is default:
                continue
            entry = get_model_from_list(models, key) or {}
            if entry.get("driver") not in drivers or entry.get("auth") != "oauth":
                continue
            try:
                conv.provider = await self.create_provider_for_model(key)
                rebuilt += 1
            except Exception as e:
                logger.error(f"OAuth refresh: could not rebuild '{key}': {e}")
        if rebuilt:
            logger.info(f"OAuth refresh: rebuilt {rebuilt} override provider(s) for {sorted(drivers)}")
        return rebuilt

    async def create_provider_for_model(self, model_key: str):
        """Create a provider for a specific model key from the registry.

        Used for per-group/per-user/per-entry/per-node model choices. Never
        substitutes another model: if the chosen model is missing from the
        registry or cannot be built, the error is raised to the caller.
        """
        from .llm.drivers import get_model_from_list, create_hybrid_provider

        models = await get_config("provider.models", None) or []
        model_entry = get_model_from_list(models, model_key)
        if not model_entry:
            raise RuntimeError(f"Model '{model_key}' not found in provider.models.")
        return await create_hybrid_provider(model_entry)

    def _get_oauth_provider(self):
        """Get the actual OAuth-capable provider (unwrap HybridProvider if needed).

        Recognizes two provider types:
        - Codex: has _refresh_token (sync) + _token_expires_at
        - Claude: has _claude_creds (ClaudeCredentials with async get_token + expires_at)
        """
        provider = self.provider
        # HybridProvider wraps chat + embed providers; OAuth tokens live on the chat provider
        if hasattr(provider, '_chat'):
            provider = provider._chat
        # Codex
        if hasattr(provider, '_refresh_token') and hasattr(provider, '_token_expires_at'):
            return provider
        # Claude OAuth
        if hasattr(provider, '_claude_creds') and provider._claude_creds is not None:
            return provider
        return None

    @staticmethod
    def _get_provider_token_expiry(oauth) -> float:
        """Get token expiry timestamp from any provider type."""
        # Codex
        if hasattr(oauth, '_token_expires_at'):
            return oauth._token_expires_at
        # Claude OAuth
        if hasattr(oauth, '_claude_creds') and oauth._claude_creds:
            return oauth._claude_creds.expires_at
        return 0

    @staticmethod
    async def _refresh_provider_token(oauth) -> bool:
        """Refresh token for any provider type. Returns True on success."""
        try:
            # Codex (sync)
            if hasattr(oauth, '_refresh_token'):
                return oauth._refresh_token()
            # Claude OAuth (async)
            if hasattr(oauth, '_claude_creds') and oauth._claude_creds:
                oauth._claude_creds.expires_at = 0  # force invalidate
                await oauth._claude_creds.get_token()
                return True
        except Exception as e:
            logger.warning(f"Token refresh failed: {e}")
            return False
        return False

    async def _ensure_token_fresh(self):
        """Proactive OAuth token refresh at startup.

        Checks if the current provider uses OAuth and if the token is expired
        or about to expire. If so, triggers a refresh immediately — before
        the first API call — so the user never sees an auth error.

        Supports Codex (sync _refresh_token) and Claude (async _claude_creds.get_token).
        """
        import time
        try:
            oauth = self._get_oauth_provider()
            if not oauth:
                return

            now = time.time()
            buffer = int(await get_config("auth.refresh_buffer_seconds", 600))
            expires = self._get_provider_token_expiry(oauth)

            if expires > 0 and now >= (expires - buffer):
                logger.info(f"OAuth token expired or expiring soon (expires_at={expires}, now={now}). Refreshing...")
                result = await self._refresh_provider_token(oauth)
                if result:
                    logger.info("OAuth token refreshed successfully at startup.")
                else:
                    logger.warning("OAuth token refresh failed at startup. User will need to run `syne reauth`.")
            elif expires == 0:
                logger.info("No token expiry recorded. Attempting proactive refresh...")
                await self._refresh_provider_token(oauth)
        except Exception as e:
            logger.warning(f"Startup token check failed: {e}")

    async def _periodic_memory_dedup(self):
        """Background task: deduplicate memories weekly.
        
        Runs every 7 days. Compares all memory pairs by embedding similarity
        and removes duplicates (keeps higher importance or older memory).
        """
        DEDUP_INTERVAL = 7 * 24 * 60 * 60  # 7 days in seconds

        # Initial delay — don't run immediately on startup, wait 1 hour
        await asyncio.sleep(3600)

        while self._running:
            try:
                result = await self.memory.dedup(similarity_threshold=0.95)
                if result["duplicates_found"] > 0:
                    logger.info(
                        f"Memory dedup: removed {result['duplicates_found']} duplicates "
                        f"(IDs: {result['deleted_ids']})"
                    )
                else:
                    logger.info("Memory dedup: no duplicates found")
            except Exception as e:
                logger.error(f"Memory dedup failed: {e}")

            await asyncio.sleep(DEDUP_INTERVAL)

    async def _periodic_token_refresh(self):
        """Background task: periodically check and refresh OAuth tokens.
        
        Configurable via DB:
        - `auth.refresh_interval_seconds` (default: 1800 = 30 min)
        - `auth.refresh_buffer_seconds` (default: 600 = 10 min before expiry)
        
        Features:
        - Jitter ±15% to avoid thundering herd across instances
        - In-process lock to prevent double-refresh
        - Retry backoff on failure (1m, 5m, 15m) before notifying owner
        """
        import random
        import time
        retry_delays = [60, 300, 900]  # 1m, 5m, 15m
        retry_count = 0
        self._last_refresh_at = 0.0
        self._last_refresh_success = 0.0
        self._last_refresh_error = ""
        self._consecutive_failures = 0
        
        while self._running:
            try:
                interval = int(await get_config("auth.refresh_interval_seconds", 1800))
                jitter = random.uniform(-0.15, 0.15) * interval
                await asyncio.sleep(interval + jitter)
                
                oauth = self._get_oauth_provider()
                if not oauth:
                    continue
                
                now = time.time()
                buffer = int(await get_config("auth.refresh_buffer_seconds", 600))
                expires = self._get_provider_token_expiry(oauth)

                if expires > 0 and now >= (expires - buffer):
                    # In-process lock to prevent double-refresh
                    if getattr(self, '_refreshing_token', False):
                        logger.debug("Token refresh already in progress, skipping.")
                        continue
                    self._refreshing_token = True
                    try:
                        self._last_refresh_at = now
                        logger.info("Periodic check: token expired/expiring, refreshing...")
                        result = await self._refresh_provider_token(oauth)
                        if result:
                            logger.info("Periodic token refresh successful.")
                            self._last_refresh_success = time.time()
                            self._last_refresh_error = ""
                            self._consecutive_failures = 0
                            retry_count = 0
                        else:
                            retry_count += 1
                            self._consecutive_failures += 1
                            self._last_refresh_error = getattr(oauth, '_auth_failure', 'unknown error')
                            if retry_count <= len(retry_delays):
                                delay = retry_delays[min(retry_count - 1, len(retry_delays) - 1)]
                                # Add jitter to retry backoff too (±10%)
                                delay_jitter = random.uniform(-0.1, 0.1) * delay
                                logger.warning(f"Token refresh failed (attempt {retry_count}/{len(retry_delays)}), retrying in {int(delay + delay_jitter)}s...")
                                await asyncio.sleep(delay + delay_jitter)
                            else:
                                logger.warning("Token refresh failed after retries. User needs `syne reauth`.")
                                retry_count = 0
                    finally:
                        self._refreshing_token = False
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.debug(f"Periodic token refresh check error: {e}")

    async def _init_provider(self) -> LLMProvider:
        """Initialize the LLM provider based on config.
        
        Uses the driver-based model registry system:
        1. Read provider.active_model (key into provider.models)
        2. Look up the model entry from provider.models
        3. Use create_hybrid_provider() to instantiate

        provider.models is created by `syne init`; without it nothing runs.
        """
        # ═══════════════════════════════════════════════════════════════
        # Check for new driver-based model system
        # ═══════════════════════════════════════════════════════════════
        models = await get_config("provider.models", None)
        active_model_key = await get_config("provider.active_model", None)
        
        if models:
            # Migrate legacy Vertex models (google_cca + aiplatform URL → vertex driver)
            migrated = False
            for m in models:
                if m.get("driver") == "google_cca" and "aiplatform.googleapis.com" in (m.get("base_url") or ""):
                    old_url = m["base_url"]
                    # Extract region from URL like https://us-central1-aiplatform.googleapis.com/...
                    import re as _re
                    region_match = _re.match(r'https://([^-]+-[^-]+)-aiplatform', old_url)
                    region = region_match.group(1) if region_match else "us-central1"
                    m["driver"] = "vertex"
                    m["region"] = region
                    m.pop("base_url", None)
                    logger.info(f"Migrated Vertex model '{m.get('key')}': google_cca → vertex (region={region})")
                    migrated = True
            if migrated:
                await set_config("provider.models", models)

        # The default model chosen in /models is used as-is. If it is missing
        # or cannot be built, Syne still starts (so /models and /telemembers keep
        # working) with an UnavailableProvider that raises the original error
        # whenever the default model is used. No other model takes over and
        # the owner's choice is never rewritten.
        self._active_model_key = active_model_key
        try:
            if not models:
                raise RuntimeError("No chat model configured. Run 'syne init' to choose a provider.")
            model_entry = get_model_from_list(models, active_model_key) if active_model_key else None
            if not model_entry:
                raise RuntimeError(f"Default model '{active_model_key}' not found in provider.models.")
            logger.info(f"Using driver-based model: {model_entry.get('label', active_model_key)}")
            return await create_hybrid_provider(model_entry)
        except Exception as e:
            logger.error(
                f"Default model '{active_model_key}' failed to load: {type(e).__name__}: {e}",
                exc_info=True,
            )
            return await create_unavailable_provider(e, label=active_model_key or "")

    @staticmethod
    def _add_node_param(params: dict) -> dict:
        """Add optional 'node' parameter to a tool's parameter schema.

        This allows the LLM to target a specific remote node for execution.
        The 'node' param is popped in conversation.py routing before reaching the handler.
        """
        params = dict(params)  # shallow copy
        props = dict(params.get("properties", {}))
        props["node"] = {
            "type": "string",
            "description": ("Remote node to execute on (optional): its name, or name@host when the node "
                            "is connected from several machines. node_status lists nodes and machines."),
        }
        params["properties"] = props
        return params

    def _register_default_tools(self):
        """Register built-in tools."""
        from .security import TOOL_PERMISSIONS
        # ── Web Search (Core) ──
        from .tools.web_search import WEB_SEARCH_TOOL
        self.tools.register(
            name=WEB_SEARCH_TOOL["name"],
            description=WEB_SEARCH_TOOL["description"],
            parameters=WEB_SEARCH_TOOL["parameters"],
            handler=WEB_SEARCH_TOOL["handler"],
            permission=WEB_SEARCH_TOOL["permission"],
            scrub_level="safe",  # search snippets may contain code
        )

        # ── Fetch URL (Core — SSRF-hardened, replaces web_fetch) ──
        from .tools.fetch_url import FETCH_URL_TOOL
        self.tools.register(
            name=FETCH_URL_TOOL["name"],
            description=FETCH_URL_TOOL["description"],
            parameters=FETCH_URL_TOOL["parameters"],
            handler=FETCH_URL_TOOL["handler"],
            permission=FETCH_URL_TOOL["permission"],
            scrub_level="safe",  # web content may contain code/docs
        )

        # ── Read Source (Core) ──
        from .tools.read_source import READ_SOURCE_TOOL
        self.tools.register(
            name=READ_SOURCE_TOOL["name"],
            description=READ_SOURCE_TOOL["description"],
            parameters=self._add_node_param(READ_SOURCE_TOOL["parameters"]),
            handler=READ_SOURCE_TOOL["handler"],
            permission=READ_SOURCE_TOOL["permission"],
            scrub_level="safe",  # source code — must not corrupt regex/patterns
        )

        # ── DB Query (Core — read-only introspection) ──
        from .tools.db_query import DB_QUERY_TOOL
        self.tools.register(
            name=DB_QUERY_TOOL["name"],
            description=DB_QUERY_TOOL["description"],
            parameters=DB_QUERY_TOOL["parameters"],
            handler=DB_QUERY_TOOL["handler"],
            permission=DB_QUERY_TOOL["permission"],
            scrub_level="safe",  # query results may contain config values
        )

        # ── History Search + Expand (Core — semantic recall over chat log) ──
        # Two-primitive design: search returns cheap previews, expand fetches
        # full context around selected anchors. Both owner-only because raw
        # messages carry tool outputs, cross-chat context, and other family
        # members' turns — Rule 760 (family privacy) applies here.
        from .tools.history import (
            HISTORY_SEARCH_TOOL, HISTORY_EXPAND_TOOL, HISTORY_JUDGE_TOOL,
            set_embedding_provider,
        )
        # Wire the embedding provider so history_search can vectorise queries.
        # None-safe: if the provider isn't ready yet, the handler returns a
        # clear error rather than crashing. Reload provider calls should
        # re-invoke set_embedding_provider() from wherever the memory engine
        # is rebuilt.
        _embed_prov = getattr(self.memory, "provider", None) if self.memory else None
        set_embedding_provider(_embed_prov)
        self.tools.register(
            name=HISTORY_SEARCH_TOOL["name"],
            description=HISTORY_SEARCH_TOOL["description"],
            parameters=HISTORY_SEARCH_TOOL["parameters"],
            handler=HISTORY_SEARCH_TOOL["handler"],
            permission=HISTORY_SEARCH_TOOL["permission"],
            scrub_level="safe",  # raw log content — do not corrupt with regex scrub
        )
        self.tools.register(
            name=HISTORY_EXPAND_TOOL["name"],
            description=HISTORY_EXPAND_TOOL["description"],
            parameters=HISTORY_EXPAND_TOOL["parameters"],
            handler=HISTORY_EXPAND_TOOL["handler"],
            permission=HISTORY_EXPAND_TOOL["permission"],
            scrub_level="safe",
        )
        self.tools.register(
            name=HISTORY_JUDGE_TOOL["name"],
            description=HISTORY_JUDGE_TOOL["description"],
            parameters=HISTORY_JUDGE_TOOL["parameters"],
            handler=HISTORY_JUDGE_TOOL["handler"],
            permission=HISTORY_JUDGE_TOOL["permission"],
        )

        # ── File Operations (Core) ──
        from .tools.file_ops import FILE_READ_TOOL, FILE_WRITE_TOOL
        self.tools.register(
            name=FILE_READ_TOOL["name"],
            description=FILE_READ_TOOL["description"],
            parameters=self._add_node_param(FILE_READ_TOOL["parameters"]),
            handler=FILE_READ_TOOL["handler"],
            permission=FILE_READ_TOOL["permission"],
            scrub_level="safe",  # files may contain code/configs
        )
        self.tools.register(
            name=FILE_WRITE_TOOL["name"],
            description=FILE_WRITE_TOOL["description"],
            parameters=self._add_node_param(FILE_WRITE_TOOL["parameters"]),
            handler=FILE_WRITE_TOOL["handler"],
            permission=FILE_WRITE_TOOL["permission"],
        )

        # ── Send File (Core) ──
        from .tools.send_file import SEND_FILE_TOOL
        self.tools.register(
            name=SEND_FILE_TOOL["name"],
            description=SEND_FILE_TOOL["description"],
            parameters=SEND_FILE_TOOL["parameters"],
            handler=SEND_FILE_TOOL["handler"],
            permission=SEND_FILE_TOOL["permission"],
        )

        # ── Scheduler (Core) ──
        from .tools.scheduler import MANAGE_SCHEDULE_TOOL
        self.tools.register(
            name=MANAGE_SCHEDULE_TOOL["name"],
            description=MANAGE_SCHEDULE_TOOL["description"],
            parameters=MANAGE_SCHEDULE_TOOL["parameters"],
            handler=MANAGE_SCHEDULE_TOOL["handler"],
            permission=MANAGE_SCHEDULE_TOOL["permission"],
        )

        # ── Send Message (Core) ──
        from .tools.send_message import SEND_MESSAGE_TOOL
        self.tools.register(
            name=SEND_MESSAGE_TOOL["name"],
            description=SEND_MESSAGE_TOOL["description"],
            parameters=SEND_MESSAGE_TOOL["parameters"],
            handler=SEND_MESSAGE_TOOL["handler"],
            permission=SEND_MESSAGE_TOOL["permission"],
        )

        # ── WA proxy (Core): WhatsApp investigation as the owner ──
        from .tools.wa_proxy import wa_proxy_tool
        WA_PROXY_TOOL = wa_proxy_tool(getattr(self, "_agent_name", ""))
        self.tools.register(
            name=WA_PROXY_TOOL["name"],
            description=WA_PROXY_TOOL["description"],
            parameters=WA_PROXY_TOOL["parameters"],
            handler=WA_PROXY_TOOL["handler"],
            permission=WA_PROXY_TOOL["permission"],
        )

        # ── Send Reaction (Core) ──
        from .tools.reactions import SEND_REACTION_TOOL
        self.tools.register(
            name=SEND_REACTION_TOOL["name"],
            description=SEND_REACTION_TOOL["description"],
            parameters=SEND_REACTION_TOOL["parameters"],
            handler=SEND_REACTION_TOOL["handler"],
            permission=SEND_REACTION_TOOL["permission"],
        )

        # ── Send Voice (Core) ──
        from .tools.voice import SEND_VOICE_TOOL
        self.tools.register(
            name=SEND_VOICE_TOOL["name"],
            description=SEND_VOICE_TOOL["description"],
            parameters=SEND_VOICE_TOOL["parameters"],
            handler=SEND_VOICE_TOOL["handler"],
            permission=SEND_VOICE_TOOL["permission"],
        )

        # ── Shell (Core) ──
        # Primary name is "shell" (unambiguous vs Python's exec()). The old
        # "exec" name is kept as a HIDDEN alias below: still callable (so any
        # in-flight session or task that says "exec" keeps working) but omitted
        # from the LLM tool schema so the model converges on "shell".
        _shell_params = self._add_node_param({
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute (bash)",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default 30, max 300)",
                },
                "workdir": {
                    "type": "string",
                    "description": "Working directory (default: home directory)",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": (
                        "Only check the command against the shell guard, do not run "
                        "it. Returns ALLOW / CONSENT / HARD_DENY with the reason. "
                        "No approval prompt. Use before claiming a command can or "
                        "cannot run."
                    ),
                },
            },
            "required": ["command"],
        })
        from .shell_guard import describe_policy as _describe_shell_policy
        self.tools.register(
            name="shell",
            description=(
                "Run a shell command. Returns stdout, stderr, exit code.\n"
                + _describe_shell_policy()
            ),
            parameters=_shell_params,
            handler=self._tool_exec,
            permission=TOOL_PERMISSIONS["shell"],
            scrub_level="none",  # dedicated redact_exec_output()
        )
        # Deprecated alias — hidden from schema, still dispatchable.
        self.tools.register(
            name="exec",
            description="[deprecated alias of 'shell'] Run a shell command.",
            parameters=_shell_params,
            handler=self._tool_exec,
            permission=TOOL_PERMISSIONS["exec"],
            scrub_level="none",
            hidden=True,
        )

        # Memory search tool
        self.tools.register(
            name="memory_search",
            description="Search through stored memories for relevant information. Optionally filter by one or more categories for focused results.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query to find relevant memories",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max results to return",
                        "default": 5,
                    },
                    "categories": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Filter by memory categories (e.g. [\"fact\", \"preference\"]). If empty or omitted, search all categories.",
                    },
                },
                "required": ["query"],
            },
            handler=self._tool_memory_search,
            permission=TOOL_PERMISSIONS["memory_search"],
        )

        # Memory store tool
        self.tools.register(
            name="memory_store",
            description="Store important information as a long-term memory.",
            parameters={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Information to remember",
                    },
                    "category": {
                        "type": "string",
                        "description": "Memory category (e.g. fact, preference, event, lesson, decision, home, health, or any relevant category)",
                    },
                },
                "required": ["content", "category"],
            },
            handler=self._tool_memory_store,
            permission=TOOL_PERMISSIONS["memory_store"],
        )
        # Memory update tool — overwrite an existing memory in place.
        # Unlike memory_store (append-only), this REPLACES memory content.
        # Because in-place overwrite of a trusted store is high blast-radius
        # (a malicious image/doc could try to rewrite arbitrary memories), it
        # is gated behind an explicit per-session confirmation that must come
        # from the SAME actor who issued the command (owner cannot confirm
        # someone else's session — the pending lives on that Conversation).
        self.tools.register(
            name="memory_update",
            description=(
                "Update (overwrite) an existing memory by ID with new content. "
                "Unlike memory_store which appends a new memory, this replaces "
                "the content of memory `memory_id` in place and re-embeds it. "
                "Requires explicit 'ya'/'yes' confirmation from the same person "
                "in this session before it commits (a diff old->new is shown). "
                "Cannot touch protected categories (rules, credential, identity, "
                "config, security)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "memory_id": {
                        "type": "integer",
                        "description": "ID of the memory to overwrite",
                    },
                    "content": {
                        "type": "string",
                        "description": "New full content that replaces the old memory content",
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional new category. Omit to keep the existing category.",
                    },
                },
                "required": ["memory_id", "content"],
            },
            handler=self._tool_memory_update,
            permission=TOOL_PERMISSIONS["memory_update"],
        )
        # Memory delete tool
        self.tools.register(
            name="memory_delete",
            description="Delete memory entries by ID. All IDs go in one statement: a chunk still referenced by another chunk is refused (nothing deleted); delete the referencing chunks first or in the same call.",
            parameters={
                "type": "object",
                "properties": {
                    "memory_ids": {
                        "type": "string",
                        "description": "Comma-separated memory IDs to delete (e.g., '35,57')",
                    },
                },
                "required": ["memory_ids"],
            },
            handler=self._tool_memory_delete,
            permission=TOOL_PERMISSIONS["memory_delete"],
        )

        # Memory store WITH FILE — text memory + binary attachment in one go.
        # Use when the user explicitly asks to save a file (image/PDF/document)
        # along with its description. The description is embedded for semantic
        # search; the file is stored as a BYTEA blob in memory_blobs and can be
        # retrieved later via memory_get_file.
        self.tools.register(
            name="memory_store_file",
            description=(
                "Store a memory together with the attached file (image, PDF, etc.). "
                "Use ONLY when the user explicitly asks to save the file (not just its content). "
                "The 'content' becomes the searchable description; the file is preserved as-is."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": (
                            "Description of the file — what it contains, why it's worth remembering. "
                            "This text is embedded for semantic search."
                        ),
                    },
                    "category": {
                        "type": "string",
                        "description": "Memory category (e.g. fact, preference, event, lesson, decision, home, health, or any relevant category)",
                    },
                    "file_path": {
                        "type": "string",
                        "description": (
                            "Absolute or relative path to the file to attach. "
                            "Either file_path OR file_base64 must be provided."
                        ),
                    },
                    "file_base64": {
                        "type": "string",
                        "description": (
                            "Base64-encoded file content (alternative to file_path). "
                            "Used when the file is in metadata, not on disk."
                        ),
                    },
                    "filename": {
                        "type": "string",
                        "description": "Original filename (used when retrieving the file later)",
                    },
                    "mime_type": {
                        "type": "string",
                        "description": "MIME type (e.g., 'application/pdf', 'image/jpeg'). Auto-detected if omitted.",
                    },
                },
                "required": ["content", "category"],
            },
            handler=self._tool_memory_store_file,
            permission=TOOL_PERMISSIONS["memory_store_file"],
        )

        # Memory get file — retrieve an attached blob and deliver it.
        # Returns a MEDIA: protocol string so the channel sends it as a file.
        self.tools.register(
            name="memory_get_file",
            description=(
                "Retrieve the file attached to a stored memory and send it to the chat. "
                "Use when the user explicitly asks to see/show/download the file from a memory "
                "(memory_search results indicate which memories have attachments with 📎)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "memory_id": {
                        "type": "integer",
                        "description": "ID of the memory whose attached file should be retrieved",
                    },
                },
                "required": ["memory_id"],
            },
            handler=self._tool_memory_get_file,
            permission=TOOL_PERMISSIONS["memory_get_file"],
        )

        # Memory analyze file — re-extract / re-vision the stored blob and
        # return the content directly to the LLM for analysis.
        # User-triggered only ("baca ulang", "analisa ulang", "cek tanggal di").
        self.tools.register(
            name="memory_analyze_file",
            description=(
                "Re-analyze the file attached to a stored memory. "
                "Use when the original description in the memory isn't enough — "
                "user wants details that need re-reading the source file (specific dates, "
                "numbers, text in images, page content, etc.). "
                "Auto-detects MIME and routes to pdf / office / image_analysis ability. "
                "Returns extracted text/description to the LLM, NOT to the user as media."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "memory_id": {
                        "type": "integer",
                        "description": "ID of the memory whose attached file should be analyzed",
                    },
                    "prompt": {
                        "type": "string",
                        "description": (
                            "Optional analysis hint. For images, this guides vision "
                            "(e.g. 'what's the date on the receipt?'). "
                            "For PDF/Office, the entire content is extracted regardless of prompt."
                        ),
                    },
                },
                "required": ["memory_id"],
            },
            handler=self._tool_memory_analyze_file,
            permission=TOOL_PERMISSIONS["memory_analyze_file"],
        )


        # Sub-agent spawn tool
        self.tools.register(
            name="spawn_subagent",
            description=(
                "Spawn a background sub-agent for heavy/parallel tasks. Sub-agents run "
                "headless: shell commands that need owner consent are blocked and stop "
                "the task. List every shell command you plan for the sub-agent in "
                "planned_commands — they are pre-checked and the spawn is refused if any "
                "would be blocked (do that work in the main chat instead)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Detailed task description for the sub-agent",
                    },
                    "context": {
                        "type": "string",
                        "description": "Optional context from current conversation to help the sub-agent",
                    },
                    "resume_from": {
                        "type": "string",
                        "description": "Optional run_id of a previous incomplete/failed sub-agent to continue. The prior partial result is injected as context so the new sub-agent picks up where it left off instead of restarting.",
                    },
                    "planned_commands": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Every shell command the sub-agent is expected to run (empty list if none). Pre-checked against the shell guard before spawning; the spawn is refused if any needs owner consent or is denied.",
                    },
                },
                "required": ["task", "planned_commands"],
            },
            handler=self._tool_spawn_subagent,
            permission=TOOL_PERMISSIONS["spawn_subagent"],
        )

        # Sub-agent status tool
        self.tools.register(
            name="subagent_status",
            description="Check sub-agent status or get result.",
            parameters={
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "description": "Specific run ID to check. Omit to list all active.",
                    },
                },
                "required": [],
            },
            handler=self._tool_subagent_status,
            permission=TOOL_PERMISSIONS["subagent_status"],
        )

        # ── Group Management (owner only) ──
        self.tools.register(
            name="manage_group",
            description="Manage Telegram groups (add/update/remove/list).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "update", "remove", "list"],
                        "description": "Action to perform",
                    },
                    "group_id": {
                        "type": "string",
                        "description": "Telegram group ID (e.g. -949261612)",
                    },
                    "name": {
                        "type": "string",
                        "description": "Friendly name for the group",
                    },
                    "enabled": {
                        "type": "boolean",
                        "description": "Whether bot responds in this group",
                    },
                    "require_mention": {
                        "type": "boolean",
                        "description": "Whether bot requires @mention or trigger name",
                    },
                    "allow_from": {
                        "type": "string",
                        "enum": ["all", "registered"],
                        "description": "'all' = anyone can trigger bot, 'registered' = only known users",
                    },
                },
                "required": ["action"],
            },
            handler=self._tool_manage_group,
            permission=TOOL_PERMISSIONS["manage_group"],
            hidden=True,
        )

        # ── User Management ──
        self.tools.register(
            name="manage_user",
            description="Manage user settings and access levels.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "update", "get", "delete"],
                        "description": "Action to perform. delete removes the user: DM history, schedules and group member entries; group messages are anonymised; memories stay. Always asks Yes/No.",
                    },
                    "user_id": {
                        "type": "string",
                        "description": "User platform ID (e.g. Telegram user ID)",
                    },
                    "platform": {
                        "type": "string",
                        "enum": ["telegram", "whatsapp", "discord", "cli"],
                        "description": "Platform of user_id (delete only, default telegram)",
                    },
                    "display_name": {
                        "type": "string",
                        "description": "Default display name for the user",
                    },
                    "aliases": {
                        "type": "string",
                        "description": "JSON object with aliases: {\"default\": \"Name\", \"groups\": {\"-123\": \"Other Name\"}}",
                    },
                    "access_level": {
                        "type": "string",
                        "enum": ["owner", "family", "public", "blocked"],
                        "description": "User access level",
                    },
                },
                "required": ["action"],
            },
            handler=self._tool_manage_user,
            permission=TOOL_PERMISSIONS["manage_user"],
            hidden=True,
        )

        # ── Self-Configuration Tools (owner only) ──

        # Update config
        self.tools.register(
            name="update_config",
            description="Read or update a config setting (get/set/list).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "set", "list"],
                        "description": "Action to perform",
                    },
                    "key": {
                        "type": "string",
                        "description": "Config key (e.g. 'memory.recall_limit'). provider.* and credential.* are read-only here.",
                    },
                    "value": {
                        "type": "string",
                        "description": "New value (as JSON string). For set action only.",
                    },
                },
                "required": ["action"],
            },
            handler=self._tool_update_config,
            permission=TOOL_PERMISSIONS["update_config"],
        )

        # Update ability config
        self.tools.register(
            name="update_ability",
            description="Manage abilities (list/create/enable/disable/config).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "create", "enable", "disable", "config"],
                        "description": "Action to perform",
                    },
                    "name": {
                        "type": "string",
                        "description": "Ability name",
                    },
                    "description": {
                        "type": "string",
                        "description": "Ability description (for create action)",
                    },
                    "module_path": {
                        "type": "string",
                        "description": "Python module path e.g. 'syne.abilities.screenshot' (for create action)",
                    },
                    "config": {
                        "type": "string",
                        "description": "JSON config to merge into ability config (for config action)",
                    },
                },
                "required": ["action"],
            },
            handler=self._tool_update_ability,
            permission=TOOL_PERMISSIONS["update_ability"],
        )

        # Update identity/soul/rules
        self.tools.register(
            name="update_soul",
            description="Update identity, soul, or rules.",
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "enum": ["identity", "soul", "rules"],
                        "description": "What to update",
                    },
                    "action": {
                        "type": "string",
                        "enum": ["get", "set", "add", "remove"],
                        "description": "Action: get=read, set=update value, add=add entry, remove=delete entry",
                    },
                    "key": {
                        "type": "string",
                        "description": "Key name. For identity: name/motto/personality. For soul: category. For rules: code.",
                    },
                    "value": {
                        "type": "string",
                        "description": "Value to set or content to add",
                    },
                    "severity": {
                        "type": "string",
                        "enum": ["hard", "soft"],
                        "description": "Rule severity (for rules add only)",
                    },
                },
                "required": ["target", "action"],
            },
            handler=self._tool_update_soul,
            permission=TOOL_PERMISSIONS["update_soul"],
        )

        # ── Auth Status Check ──
        self.tools.register(
            name="check_auth",
            description="Check OAuth token status.",
            parameters={
                "type": "object",
                "properties": {},
            },
            handler=self._tool_check_auth,
            permission=TOOL_PERMISSIONS["check_auth"],
        )

        # ── Node Status (Gateway) ──
        self.tools.register(
            name="node_status",
            description="List remote nodes and connection status.",
            parameters={
                "type": "object",
                "properties": {},
            },
            handler=self._tool_node_status,
            permission=TOOL_PERMISSIONS["node_status"],
        )

    async def _tool_node_status(self) -> str:
        """List connected remote nodes."""
        if not self.gateway:
            return "Gateway is not enabled. No remote nodes available."

        nodes = self.gateway._nodes
        if not nodes:
            return "No remote nodes currently connected."

        lines = [f"Connected nodes ({len(nodes)}):"]
        for nid in nodes:
            conns = self.gateway.connections(nid)
            lines.append(f"  - name: {conns[-1].display_name}  |  node_id: {nid}  |  machines: {len(conns)}")
            for c in conns:
                lines.append(f"      • {self.gateway.machine_label(c)}  |  platform: {c.platform}  |  cwd: {c.cwd}")
        lines.append("")
        lines.append("Use the 'node' parameter with the name; when a node has several machines, "
                     "use name@host for the machine you mean.")
        return "\n".join(lines)

    async def _tool_check_auth(self) -> str:
        """Check OAuth token status without exposing credentials."""
        import time
        lines = []
        
        lines.append(f"Provider: {self.provider.name}")
        
        oauth = self._get_oauth_provider()
        if oauth:
            expires = self._get_provider_token_expiry(oauth)
            now = time.time()
            buffer = int(await get_config("auth.refresh_buffer_seconds", 600))
            token_expired = False
            
            if expires <= 0:
                lines.append("Token expiry: unknown (not recorded)")
            elif now >= expires:
                elapsed = int(now - expires)
                lines.append(f"Token: EXPIRED ({elapsed}s ago)")
                token_expired = True
            else:
                remaining = int(expires - now)
                hours = remaining // 3600
                mins = (remaining % 3600) // 60
                lines.append(f"Token: valid (expires in {hours}h {mins}m)")
                
                # Next refresh
                refresh_in = max(0, int(expires - buffer - now))
                rh = refresh_in // 3600
                rm = (refresh_in % 3600) // 60
                lines.append(f"Next refresh in: {rh}h {rm}m")
            
            if hasattr(oauth, 'refresh_token'):
                lines.append(f"Refresh token: {'present' if oauth.refresh_token else 'MISSING'}")
            
            # Telemetry
            last_attempt = getattr(self, '_last_refresh_at', 0)
            last_success = getattr(self, '_last_refresh_success', 0)
            failures = getattr(self, '_consecutive_failures', 0)
            last_error = getattr(self, '_last_refresh_error', '')
            
            if last_success > 0:
                ago = int(now - last_success)
                lines.append(f"Last successful refresh: {ago}s ago")
            if failures > 0:
                lines.append(f"Consecutive failures: {failures}")
            if last_error:
                # Redact any credential-like content
                safe_error = last_error[:100] if len(last_error) > 100 else last_error
                lines.append(f"Last error: {safe_error}")
            
            interval = int(await get_config("auth.refresh_interval_seconds", 1800))
            lines.append(f"Check interval: {interval}s (buffer: {buffer}s)")
            
            # Next action recommendation
            if token_expired and failures > 0:
                lines.append("\n⚠️ Action needed: run `syne reauth` to re-authenticate.")
            elif hasattr(oauth, '_auth_failure') and oauth._auth_failure:
                lines.append(f"\n⚠️ Auth issue: {oauth._auth_failure}")
                lines.append("Action needed: run `syne reauth` to re-authenticate.")
        else:
            lines.append("Token: N/A (provider does not use OAuth)")
        
        return "\n".join(lines)

    async def _tool_spawn_subagent(self, task: str, context: str = "", resume_from: str = "",
                                   planned_commands=None, _provider=None,
                                   _history_scope=None) -> str:
        """Tool handler: spawn a sub-agent."""
        if not self.subagents:
            return "Sub-agent system not initialized."

        # Get parent session ID from the currently active conversation
        parent_session_id = 0
        conv = self._get_active_conversation()
        if conv and hasattr(conv, 'session_id'):
            parent_session_id = conv.session_id

        if parent_session_id == 0:
            return "Cannot spawn sub-agent: no active session found."

        result = await self.subagents.spawn(
            task=task,
            parent_session_id=parent_session_id,
            context=context or None,
            provider=_provider,
            resume_from=resume_from or None,
            planned_commands=planned_commands,
            history_scope=_history_scope,
            # the parent chat's /models settings (v1.25.76)
            chat_kwargs=(conv._build_chat_kwargs()
                         if conv is not None and hasattr(conv, "_build_chat_kwargs") else None),
        )
        
        if result["success"]:
            return (
                f"Sub-agent spawned (run_id: {result['run_id']}). "
                f"Status: PENDING — work has NOT started yet. "
                f"Do NOT claim any results or progress. "
                f"The user will be notified automatically when the sub-agent completes."
            )
        return f"Failed to spawn: {result['error']}"

    async def _tool_subagent_status(self, run_id: str = "") -> str:
        """Tool handler: check sub-agent status."""
        if not self.subagents:
            return "Sub-agent system not initialized."
        
        if run_id:
            run = await self.subagents.get_run(run_id)
            if not run:
                return f"No sub-agent found with run_id: {run_id}"
            
            lines = [
                f"**Sub-agent {str(run['run_id'])[:8]}**",
                f"Status: {run['status']}",
                f"Task: {run['task'][:100]}",
            ]
            if run['status'] == 'completed':
                result_preview = run['result'][:500] if run['result'] else 'No result'
                lines.append(f"Result: {result_preview}")
            elif run['status'] == 'failed':
                lines.append(f"Error: {run['error']}")
            
            tokens = (run.get('input_tokens', 0) or 0) + (run.get('output_tokens', 0) or 0)
            if tokens:
                lines.append(f"Tokens: {tokens}")
            
            return "\n".join(lines)
        
        # List all active
        active = await self.subagents.list_active()
        if not active:
            return "No active sub-agents."
        
        lines = [f"**Active sub-agents ({len(active)}):**"]
        for run in active:
            lines.append(f"- {str(run['run_id'])[:8]}: {run['task'][:60]}")
        return "\n".join(lines)

    def _get_active_conversation(self):
        """Get the conversation that is currently processing a message."""
        if not self.conversations:
            return None
        # The conversation running in this task (set by Conversation.chat).
        from .conversation import CURRENT_CONVERSATION
        cur = CURRENT_CONVERSATION.get()
        if cur is not None:
            return cur
        # Return the most recently active conversation
        for conv in self.conversations._active.values():
            if hasattr(conv, '_processing') and conv._processing:
                return conv
        # Fallback: return any active conversation
        active = list(self.conversations._active.values())
        return active[-1] if active else None

    def _is_owner_dm(self) -> bool:
        """Check if current context is a verified owner in a direct message.

        Owner identity is verified by the PLATFORM (Telegram ID → access_level),
        not by message content. This makes prompt injection impossible:
        - Cannot be faked by message text ("owner kamu minta...")
        - Cannot come from group chats (is_group check)
        - Cannot come from other users' DMs (access_level check)
        """
        conv = self._get_active_conversation()
        if not conv:
            return False
        if conv.is_group:
            return False
        return conv.user.get("access_level") == "owner"

    @staticmethod
    def _last_reply_token(content: str) -> str:
        """Extract the user's actual reply token from a message.

        Thin wrapper preserved for callers still routing through the agent.
        Real implementation lives in consent.last_reply_token so the
        deterministic-bypass path in conversation.chat() sees identical
        parsing without a cross-import to agent.py.
        """
        from .consent import last_reply_token as _lrt
        return _lrt(content)

    def _consent_confirmed(self, conv, command: str) -> bool:
        """STRICT consent confirm for exec: only 'ya'/'yes', bound to THIS
        exact command hash, within 120s, in THIS conversation. Mirrors the
        consent-store grant path but scoped to a single exec command."""
        import time as _time
        pending_hash = getattr(conv, "_pending_consent_hash", "")
        pending_at = getattr(conv, "_pending_consent_at", 0.0)
        if not pending_hash or not pending_at:
            return False
        if _time.time() - pending_at > 120:
            conv._pending_consent_hash = ""
            conv._pending_consent_at = 0.0
            return False
        if pending_hash != content_hash(command):
            return False  # different command — keep pending for its own cmd
        if not getattr(conv, "_message_cache", None):
            return False
        user_msgs = [m for m in conv._message_cache if m.role == "user"]
        if not user_msgs:
            return False
        last_user = self._last_reply_token(user_msgs[-1].content or "")
        if last_user in ("ya", "yes"):
            conv._pending_consent_hash = ""
            conv._pending_consent_at = 0.0
            return True
        return False

    async def _tool_exec(
        self, command: str, timeout: int = 30, workdir: str = "", dry_run: bool = False,
    ) -> str:
        """Tool handler: execute shell command (or only check it when dry_run)."""
        import asyncio
        import os
        from .db.models import get_config

        if str(dry_run).strip().lower() in ("true", "1", "yes"):
            # Guard check only: never spawns, never prompts, never uses PTY/sudo.
            from .shell_exec import check_shell
            from .db.connection import get_pool
            try:
                _dpool = get_pool()
            except Exception:
                _dpool = None
            _dce = await get_config("security.consent_enabled", True)
            if isinstance(_dce, str):
                _dce = _dce.strip().lower() in ("1", "true", "yes", "on")
            _dconv = self._get_active_conversation()
            return await check_shell(
                command, db_pool=_dpool, consent_enabled=bool(_dce),
                tainted=bool(getattr(_dconv, "_turn_untrusted", False)) if _dconv else False)

        is_owner_dm = self._is_owner_dm()

        # ═══════════════════════════════════════════════════════════════
        # SECURITY: Command Blacklist Check
        # Skipped for owner DM — owner identity is platform-verified.
        # The full consent-gate defense (op=x confirmation, injection
        # protection, etc.) lives at the tool-dispatch layer
        # (consent.check_and_hold, wired from tools/registry.execute), so
        # nothing exec-specific happens here beyond shell safety + sudo.
        # ═══════════════════════════════════════════════════════════════
        # ── shell_guard now gates ALL exec (owner included) via run_shell().
        # The legacy check_command_safety owner-skip is gone: strict allowlist
        # + hard-deny binds everyone, so `rm -rf /` cannot be run even by the
        # owner. The actual guard call happens below, right before spawn. ──

        # ═══════════════════════════════════════════════════════════════
        # SECURITY: Sudo Guard
        # sudo commands require:
        #   1. Owner access level
        #   2. Direct message (NOT group chat)
        # Approval is the shell guard's: sudo is consent-tier on the CLI PTY
        # path and unknown (hard-denied) elsewhere unless the owner allowlists
        # it. v1.23.90: the old "reply ya" step is gone - it asked a second
        # time after the consent gate (it compared the whole cached user
        # message to "ya", which was also reported never to match).
        # ═══════════════════════════════════════════════════════════════
        command_stripped = command.strip()
        is_sudo = command_stripped.startswith("sudo ") or "| sudo " in command_stripped or "&& sudo " in command_stripped

        if is_sudo:
            # Check which conversation is calling this
            active_conv = self._get_active_conversation()
            is_group = active_conv.is_group if active_conv else False
            access_level = active_conv.user.get("access_level", "public") if active_conv else "public"

            if access_level != "owner":
                logger.warning(f"Sudo blocked: non-owner attempted sudo: {command[:100]}")
                return "Error: sudo commands are only allowed for the owner."

            if is_group:
                logger.warning(f"Sudo blocked in group: {command[:100]}")
                return "Error: sudo commands are not allowed in group chats. Please use a direct message."

        timeout_max = await get_config("exec.timeout_max", 300)
        output_max = await get_config("exec.output_max_chars", 4000)

        timeout = min(max(timeout, 1), timeout_max)
        # Default cwd:
        # - CLI mode: directory where user ran `syne cli`
        # - Telegram/other: workspace/ (keeps generated files organized)
        if workdir:
            cwd = workdir
        elif self._cli_cwd:
            cwd = self._cli_cwd
        else:
            cwd = self.workspace

        logger.info(f"Executing command: {command[:100]}")

        # ── CLI PTY mode: interactive commands get a real terminal ──
        # When running from `syne cli`, commands that need user input
        # (sudo, ssh, etc.) run with PTY pass-through so the user can
        # type passwords/confirmations directly in their terminal.
        if self._cli_cwd and self._command_needs_interactive(command_stripped):
            # v1.23.88: the PTY path is guarded too (it used to skip
            # shell_guard entirely, so 'ssh x; <anything>' ran unchecked).
            from .shell_exec import check_interactive
            from .shell_guard import Verdict as _V
            from .db.connection import get_pool as _gp
            try:
                _ipool = _gp()
            except Exception:
                _ipool = None
            _ia = await check_interactive(command, db_pool=_ipool)
            if _ia.verdict == _V.HARD_DENY:
                logger.warning(f"shell_guard DENIED (pty): {command[:100]} — {_ia.reason}")
                return f"⛔ Blocked by shell guard: {_ia.reason}\n\nThis command is hard-denied and cannot be approved."
            _ice = await get_config("security.consent_enabled", True)
            if isinstance(_ice, str):
                _ice = _ice.strip().lower() in ("1", "true", "yes", "on")
            if _ia.verdict == _V.CONSENT and _ice:
                from .consent import check_and_hold as _consent_gate
                _conv = self._get_active_conversation()
                _access = _conv.user.get("access_level", "public") if _conv else "public"
                _action, _prompt = await _consent_gate(
                    conv=_conv, agent=self,
                    tool_name="exec", args={"command": command},
                    access_level=_access, permission=0o700,
                    pre_decided=True,
                )
                if _action == "held":
                    return _prompt or ""
            return await self._exec_pty(command, cwd, timeout)

        # ── Single chokepoint: route through run_shell() so shell_guard gates
        # this command (allowlist / hard-deny / consent). source="llm" because
        # this is an LLM-issued command. HARD_DENY binds everyone incl. owner. ──
        from .shell_exec import run_shell, Outcome
        from .db.connection import get_pool
        from .security import redact_exec_output

        try:
            _pool = get_pool()
        except Exception:
            _pool = None

        _consent_enabled = await get_config("security.consent_enabled", True)
        if isinstance(_consent_enabled, str):
            _consent_enabled = _consent_enabled.strip().lower() in ("1", "true", "yes", "on")

        # Exec consent is the SAME single gate every other tool uses.
        # shell_guard decides WHETHER a given command needs consent
        # (per-command, since exec as a tool cannot be blanket-gated or
        # ls would prompt too). Once it says NEEDS_CONSENT we funnel
        # through consent.check_and_hold exactly like send_message /
        # memory_search: one ConsentStore, one pending state, one Yes/No
        # button prompt. No exec-private consent path remains.
        _res = await run_shell(
            command,
            source="llm",
            cwd=cwd,
            timeout=timeout,
            db_pool=_pool,
            consent_enabled=bool(_consent_enabled),
            approved=False,
            output_max=output_max,
            redact_fn=(None if is_owner_dm else redact_exec_output),
        )

        if _res.outcome == Outcome.DENIED:
            _cand = f" (unrecognized: {', '.join(_res.candidates)})" if _res.candidates else ""
            logger.warning(f"shell_guard DENIED: {command[:100]} — {_res.reason}")
            return (
                f"⛔ Blocked by shell guard: {_res.reason}{_cand}\n\n"
                "This command is hard-denied and cannot be approved. If a listed "
                "binary is legitimate, suggest to the owner the narrowest entry that "
                "covers the task: /allowlist add BINARY ARGS opens only commands "
                "starting with those tokens (e.g. /allowlist add syne memory "
                "kg-build); /allowlist add BINARY opens every use of the binary, "
                "all its sub-commands included"
            )

        if _res.outcome == Outcome.NEEDS_CONSENT:
            logger.info(f"shell_guard NEEDS_CONSENT: {command[:100]} — {_res.reason}")
            from .consent import check_and_hold as _consent_gate
            _conv = self._get_active_conversation()
            _access = _conv.user.get("access_level", "public") if _conv else "public"
            _action, _prompt = await _consent_gate(
                conv=_conv, agent=self,
                tool_name="exec", args={"command": command},
                access_level=_access, permission=0o700,
                pre_decided=True,
            )
            if _action == "held":
                return _prompt or ""
            _res2 = await run_shell(
                command,
                source="llm",
                cwd=cwd,
                timeout=timeout,
                db_pool=_pool,
                consent_enabled=bool(_consent_enabled),
                approved=True,
                output_max=output_max,
                redact_fn=(None if is_owner_dm else redact_exec_output),
            )
            return _res2.output

        return _res.output

    @staticmethod
    def _command_needs_interactive(command: str) -> bool:
        """Detect if a command likely needs interactive terminal input.
        
        This checks for commands that prompt for passwords or confirmations
        that can't work with piped stdin (e.g. sudo, ssh, passwd).
        """
        cmd = command.strip()
        # sudo at start or in a chain
        if cmd.startswith("sudo ") or "| sudo " in cmd or "&& sudo " in cmd:
            return True
        # ssh without -o BatchMode (interactive login)
        if cmd.startswith("ssh ") and "-o BatchMode" not in cmd:
            return True
        # Other known interactive commands
        for prefix in ("passwd", "su ", "su\n"):
            if cmd.startswith(prefix):
                return True
        return False

    async def _exec_pty(self, command: str, cwd: str, timeout: int) -> str:
        """Execute command with PTY pass-through for interactive input.
        
        Runs in a real pseudo-terminal so the user can type passwords,
        confirmations, etc. directly. Output is captured AND displayed
        live in the terminal.
        
        Only used in CLI mode.
        """
        import asyncio
        import os
        import pty
        import select
        import signal
        import sys

        logger.info(f"PTY exec (interactive): {command[:100]}")

        # Run the blocking PTY operation in a thread to not block the event loop
        def _pty_run() -> tuple[int, str]:
            """Spawn command in PTY, forward I/O, capture output."""
            output_chunks: list[bytes] = []

            # Create PTY pair
            parent_fd, child_fd = pty.openpty()

            pid = os.fork()
            if pid == 0:
                # ── Child process ──
                os.setsid()
                os.dup2(child_fd, 0)  # stdin
                os.dup2(child_fd, 1)  # stdout
                os.dup2(child_fd, 2)  # stderr
                os.close(parent_fd)
                os.close(child_fd)
                os.chdir(cwd)
                os.execvp("/bin/bash", ["/bin/bash", "-c", command])
                os._exit(1)  # shouldn't reach here
            else:
                # ── Parent process ──
                os.close(child_fd)
                
                # Print a subtle indicator that interactive mode is active
                sys.stdout.write("\033[2m── interactive ──\033[0m\n")
                sys.stdout.flush()

                try:
                    while True:
                        # Wait for data from PTY or stdin
                        rlist, _, _ = select.select(
                            [parent_fd, sys.stdin.fileno()], [], [], 1.0
                        )

                        if parent_fd in rlist:
                            try:
                                data = os.read(parent_fd, 4096)
                            except OSError:
                                break
                            if not data:
                                break
                            # Write to user's terminal AND capture
                            sys.stdout.buffer.write(data)
                            sys.stdout.flush()
                            output_chunks.append(data)

                        if sys.stdin.fileno() in rlist:
                            try:
                                user_data = os.read(sys.stdin.fileno(), 4096)
                            except OSError:
                                break
                            if not user_data:
                                break
                            # Forward user input to the PTY child
                            os.write(parent_fd, user_data)

                except KeyboardInterrupt:
                    # Ctrl+C → send SIGINT to child
                    try:
                        os.kill(pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass

                finally:
                    os.close(parent_fd)

                # Wait for child to finish
                _, status = os.waitpid(pid, 0)
                exit_code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -1

                sys.stdout.write("\033[2m── end ──\033[0m\n")
                sys.stdout.flush()

                captured = b"".join(output_chunks)
                text = captured.decode("utf-8", errors="replace").strip()
                return exit_code, text

        loop = asyncio.get_event_loop()
        try:
            exit_code, output = await asyncio.wait_for(
                loop.run_in_executor(None, _pty_run),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            return f"Error: Interactive command timed out after {timeout}s"
        except Exception as e:
            logger.error(f"PTY exec error: {e}", exc_info=True)
            return f"Error: {str(e)}"

        from .db.models import get_config
        output_max = await get_config("exec.output_max_chars", 4000)

        parts = []
        if output:
            parts.append(f"stdout:\n{output[:output_max]}")
        parts.append(f"exit_code: {exit_code}")
        # Redact credentials in PTY output — skip for owner DM
        output = "\n".join(parts)
        if not self._is_owner_dm():
            from .security import redact_exec_output
            output = redact_exec_output(output)
        return output

    @staticmethod
    def _mask_sensitive_value(key: str, value) -> str:
        """Mask credential values to prevent prompt injection exposure."""
        from .security import redact_config_value
        return redact_config_value(key, value)

    async def _tool_update_config(self, action: str, key: str = "", value: str = "") -> str:
        """Tool handler: read/write config."""
        from .db.models import get_config, set_config
        from .db.connection import get_connection

        # ALWAYS mask credentials — even for owner DM.
        # Prompt injection could trick LLM into calling config list/get
        # and exposing credentials in chat output.
        # Owner can view raw credentials via direct DB access (SSH/psql).

        if action == "list":
            async with get_connection() as conn:
                rows = await conn.fetch("SELECT key, value FROM config ORDER BY key")
            if not rows:
                return "No config entries."
            lines = ["**Current Configuration:**"]
            for row in rows:
                lines.append(f"- `{row['key']}`: {self._mask_sensitive_value(row['key'], row['value'])}")
            return "\n".join(lines)

        if action == "get":
            if not key:
                return "Error: key is required for get action."
            val = await get_config(key)
            if val is None:
                return f"Config key '{key}' not found."
            return f"`{key}` = {self._mask_sensitive_value(key, val)}"

        if action == "set":
            if not key or not value:
                return "Error: key and value are required for set action."
            # Model registry, active model and credentials are owner-only
            # territory: a model once rewrote provider.models through this
            # tool and broke every chat. Changes go through /models or
            # `syne config` instead.
            if key.startswith(_TOOL_PROTECTED_CONFIG_PREFIXES):
                return (
                    f"❌ `{key}` cannot be changed by tool. "
                    "Ask the owner to use /models (Telegram) or `syne config set` on the server."
                )
            import json
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                parsed = value  # Store as string
            from .db.config_snapshot import auto_snapshot
            await auto_snapshot(f"before-{key}")
            await set_config(key, parsed)

            return f"Config updated: `{key}` = {self._mask_sensitive_value(key, parsed)}"

        return f"Unknown action: {action}"

    async def _tool_update_ability(self, action: str, name: str = "", description: str = "", module_path: str = "", config: str = "") -> str:
        """Tool handler: manage abilities."""
        if action == "list":
            all_abilities = self.abilities.list_all()
            if not all_abilities:
                return "No abilities registered."
            lines = ["**Abilities:**"]
            for ab in all_abilities:
                status = "✅" if ab.enabled else "❌"
                lines.append(f"- {status} **{ab.name}** v{ab.version} ({ab.source}) — {ab.description}")
                if ab.config and isinstance(ab.config, dict):
                    # Show only key names — never raw values (prompt injection defense)
                    config_keys = list(ab.config.keys())
                    has_values = any(v for v in ab.config.values() if v)
                    status_str = "configured" if has_values else "needs setup"
                    lines.append(f"  Config keys: {config_keys} ({status_str})")
            return "\n".join(lines)

        if not name:
            return "Error: ability name is required."

        if action == "create":
            # Self-modification guard — OFF by default.
            # Closes the creation vector: stranger → prompt injection →
            # update_ability(action='create') → arbitrary code in custom/.
            # Existing custom abilities still run; this flag only blocks NEW ones.
            #
            # Strict truthy: the guard opens ONLY on literal True or one of the
            # canonical string affirmatives ('true'/'1'/'yes'/'on'). A plain
            # `if not value` would treat the JSON-stored string "false" (or
            # "no", "disabled", any typo like "enabled") as truthy and quietly
            # unlock ability creation. Same coercion pattern used elsewhere
            # for security.consent_enabled — keeps the semantics consistent
            # across boolean-flag configs.
            from .db.models import get_config
            _raw = await get_config("abilities.self_modification_enabled", False)
            if isinstance(_raw, bool):
                self_mod_enabled = _raw
            elif isinstance(_raw, str):
                self_mod_enabled = _raw.strip().lower() in ("1", "true", "yes", "on")
            else:
                self_mod_enabled = False
            if not self_mod_enabled:
                _hint = ""
                if _raw not in (None, False) and not (isinstance(_raw, bool) and _raw is True):
                    _hint = (
                        f"\n(Note: current stored value is {_raw!r} which does "
                        "NOT count as enabled — the flag must be the JSON "
                        "literal true, not a string like 'yes' or 'enabled'.)"
                    )
                return (
                    "Self-modification is disabled. To allow creating new abilities, "
                    "the owner must explicitly enable it:\n"
                    "  update_config(key='abilities.self_modification_enabled', value='true')\n"
                    "(the value 'true' will be parsed as the JSON boolean literal — "
                    "any other spelling is treated as disabled).\n"
                    "This flag closes the creation vector. Existing custom abilities are "
                    "unaffected — use update_ability(action='disable', name='X') to "
                    "deactivate them individually if needed."
                    + _hint
                )

            if not module_path:
                module_path = f"syne.abilities.{name}"
            if not description:
                description = f"Self-created ability: {name}"

            from .abilities.loader import register_dynamic_ability
            error = await register_dynamic_ability(
                registry=self.abilities,
                name=name,
                description=description,
                module_path=module_path,
            )
            if error:
                return f"Error creating ability: {error}"
            
            # Hot-reload: refresh system prompts for all active conversations
            # so the LLM sees the new ability without restart
            await self.conversations.refresh_system_prompts()
            
            return f"✅ Ability '{name}' created and registered. It is now available as a tool."

        if action == "enable":
            ok, msg = await self.abilities.enable(name)
            if ok:
                await self.conversations.refresh_system_prompts()
            return msg

        if action == "disable":
            ok = await self.abilities.disable(name)
            if ok:
                await self.conversations.refresh_system_prompts()
            return f"Ability '{name}' disabled." if ok else f"Ability '{name}' not found."

        if action == "config":
            from .security import redact_dict
            if not config:
                # Show current config (redacted — LLM should never see raw credentials)
                ab = self.abilities.get(name)
                if not ab:
                    return f"Ability '{name}' not found."
                safe = redact_dict(ab.config or {})
                return f"Config for '{name}': {safe}"
            import json
            try:
                new_config = json.loads(config)
            except json.JSONDecodeError:
                return "Error: config must be valid JSON."
            ab = self.abilities.get(name)
            if not ab:
                return f"Ability '{name}' not found."
            merged = {**(ab.config or {}), **new_config}
            ok = await self.abilities.update_config(name, merged)
            safe = redact_dict(merged)
            return f"Ability '{name}' config updated: {safe}" if ok else "Failed to update config."

        return f"Unknown action: {action}"

    # Mutating soul/identity/rules writes must invalidate the cached system
    # prompt. Without this, the DB write lands correctly but every active
    # Conversation keeps serving the prompt built at session creation, so a new
    # or edited rule only takes effect after a process restart. Mirrors the
    # hot-reload the ability create/enable/disable paths already do.
    _SOUL_MUTATING_ACTIONS = {"set", "add", "remove"}

    # Returns from _update_soul_impl that mean NOTHING was written. Rebuilding
    # every cached prompt on these is pure waste. "Unknown target/action" is in
    # here because no target accepts all three mutating actions -- identity has
    # set only, soul and rules have add/remove only -- so a wrong pairing lands
    # on that string while still looking like a mutation judged by action alone.
    _SOUL_NOOP_PREFIXES = ("Error:", "Unknown ")

    @classmethod
    def _soul_write_missed(cls, result: str) -> bool:
        """True when the write did not land, so no prompt refresh is needed."""
        return result.startswith(cls._SOUL_NOOP_PREFIXES) or result.endswith("not found.")

    async def _tool_update_soul(self, target: str, action: str, key: str = "", value: str = "", severity: str = "soft") -> str:
        """Tool handler: update identity, soul, or rules (with prompt hot-reload)."""
        result = await self._update_soul_impl(target, action, key, value, severity)

        if action not in self._SOUL_MUTATING_ACTIONS:
            return result
        if self._soul_write_missed(result):
            return result

        try:
            await self.conversations.refresh_system_prompts()
        except Exception as e:
            logger.error(f"update_soul: system prompt refresh failed: {e}")
            return (
                f"{result}\n\n"
                f"⚠️ Written to the database, but the in-memory system prompt "
                f"refresh failed ({e}). A restart is required for it to take effect."
            )

        return result

    async def _update_soul_impl(self, target: str, action: str, key: str = "", value: str = "", severity: str = "soft") -> str:
        """Tool handler: update identity, soul, or rules."""
        from .db.connection import get_connection

        if target == "identity":
            if action == "get":
                from .db.models import get_identity
                identity = await get_identity()
                lines = ["**Identity:**"]
                for k, v in identity.items():
                    lines.append(f"- {k}: {v}")
                return "\n".join(lines)
            if action == "set":
                if not key or not value:
                    return "Error: key and value required. Keys: name, motto, personality"
                async with get_connection() as conn:
                    existing = await conn.fetchrow("SELECT id FROM identity WHERE key = $1", key)
                    if existing:
                        await conn.execute(
                            "UPDATE identity SET value = $1, updated_at = NOW() WHERE key = $2",
                            value, key,
                        )
                    else:
                        await conn.execute(
                            "INSERT INTO identity (key, value) VALUES ($1, $2)",
                            key, value,
                        )
                return f"Identity updated: {key} = {value}"

        elif target == "soul":
            if action == "get":
                from .db.models import get_soul
                soul = await get_soul()
                lines = ["**Soul entries:**"]
                for entry in soul:
                    lines.append(f"- [{entry['category']}] {entry['content']}")
                return "\n".join(lines)
            if action == "add":
                if not key or not value:
                    return "Error: key (category) and value (content) required."
                async with get_connection() as conn:
                    await conn.execute(
                        "INSERT INTO soul (category, key, content) VALUES ($1, $2, $3)",
                        key, key, value,
                    )
                return f"Soul entry added: [{key}] {value}"
            if action == "remove":
                if not value:
                    return "Error: value (content to remove) required."
                async with get_connection() as conn:
                    result = await conn.execute(
                        "DELETE FROM soul WHERE content = $1", value,
                    )
                return f"Soul entry removed." if "DELETE 1" in str(result) else "Entry not found."

        elif target == "rules":
            if action == "get":
                from .db.models import get_rules
                rules = await get_rules()
                lines = ["**Rules:**"]
                for rule in rules:
                    marker = "🔴" if rule["severity"] == "hard" else "🟡"
                    lines.append(f"- {marker} [{rule['code']}] {rule['name']}: {rule['description']}")
                return "\n".join(lines)
            if action == "add":
                if not key or not value:
                    return "Error: key (code like 'SEC003') and value (name: description) required."
                parts = value.split(":", 1)
                name = parts[0].strip()
                desc = parts[1].strip() if len(parts) > 1 else name
                async with get_connection() as conn:
                    await conn.execute(
                        "INSERT INTO rules (code, name, description, severity) VALUES ($1, $2, $3, $4)",
                        key, name, desc, severity,
                    )
                return f"Rule added: [{key}] {name}"
            if action == "remove":
                if not key:
                    return "Error: key (rule code) required."
                
                # ═══════════════════════════════════════════════════════
                # SECURITY: Protect core rules from removal
                # Rules with SEC, MEM, IDT prefixes are hardcoded security rules
                # ═══════════════════════════════════════════════════════
                allowed, reason = check_rule_removal(key)
                if not allowed:
                    logger.warning(f"Blocked removal of protected rule: {key}")
                    return f"Error: {reason}"
                
                async with get_connection() as conn:
                    result = await conn.execute("DELETE FROM rules WHERE code = $1", key)
                return f"Rule removed." if "DELETE 1" in str(result) else "Rule not found."

        return f"Unknown target/action: {target}/{action}"

    async def _tool_memory_search(self, query: str, limit: int = 5, categories: list[str] | None = None) -> str:
        """Tool handler: search memories."""
        # Pass requester access level for Rule 760 filtering
        conv = self._get_active_conversation()
        access = conv.user.get("access_level", "public") if conv else "public"
        if conv and _conv_inbound(conv) and _conv_inbound(conv).sender_access:
            access = _conv_inbound(conv).sender_access
        results = await self.memory.recall(query, limit=limit, categories=categories or None, requester_access_level=access)
        if not results:
            return "No relevant memories found."

        from .memory.engine import format_relative_time, format_local_time, resolve_tz
        from .db.models import get_config as _get_locale
        try:
            _mem_locale = await _get_locale("time.locale", "id")
        except Exception:
            _mem_locale = "id"
        try:
            _mem_tz = resolve_tz(await _get_locale("system.timezone", "UTC"))
        except Exception:
            _mem_tz = None
        lines = []
        for mem in results:
            score = f"{mem['similarity']:.0%}"
            rel = format_relative_time(mem.get("created_at"), locale=_mem_locale)
            abs_t = format_local_time(mem.get("created_at"), _mem_tz)
            parts = [x for x in (rel, abs_t) if x]
            when = f" [{', '.join(parts)}]" if parts else ""
            attach = ""
            if mem.get("has_attachment"):
                fname = mem.get("attachment_filename") or "file"
                mime = mem.get("attachment_mime") or "?"
                size = mem.get("attachment_size") or 0
                size_kb = size / 1024
                size_str = f"{size_kb:.0f} KB" if size_kb < 1024 else f"{size_kb / 1024:.1f} MB"
                attach = f" 📎 [id={mem['id']} attachment: {fname} {mime} {size_str} — use memory_get_file to retrieve]"
            lines.append(
                f"- [id={mem['id']}] [{mem['category']}]{when} {mem['content']} (relevance: {score}){attach}"
            )
        return "\n".join(lines)

    async def _tool_memory_store(self, content: str, category: str = "fact") -> str:
        """Tool handler: store a memory."""
        mem_id, action = await self.memory.store_if_new_verbose(
            content=content,
            category=category,
            source="user_confirmed",
        )
        if mem_id:
            if action == "updated":
                return (
                    f"⚠️ OVERWROTE existing memory id {mem_id} — this was NOT "
                    f"a new row. The previous content of #{mem_id} is gone. "
                    f"Report this to the owner explicitly."
                )
            return f"Memory stored (id: {mem_id})"
        return "Similar memory already exists. Skipped."

    # Categories that can NEVER be overwritten via memory_update — these are
    # trust anchors; the consent gate remains the runtime defense against
    # malicious rewrites reaching them.
    MEMORY_UPDATE_PROTECTED = {
        "rules", "rule", "credential", "credentials", "identity",
        "config", "configuration", "security", "soul",
    }

    # NOTE: memory_update's private confirmation path (_memory_update_hash +
    # _memory_update_confirmed_recently) was REMOVED. It predated the universal
    # consent gate and had two costs:
    #   1. No inline Yes/No buttons — it lived outside consent.py, so it never
    #      emitted the [[CONSENT_BUTTONS:hash=…]] marker the channels scan for.
    #      The owner had to TYPE "ya" for every memory edit.
    #   2. No re-emit protection — a payload edited between prompt and approval
    #      just overwrote the pending hash, so the owner was asked to approve
    #      the same logical change twice.
    # Confirmation now runs through consent.check_and_hold, where memory_update
    # is listed in ALWAYS_GATE_TOOLS (gate fires even on a clean owner turn,
    # because the defense here is irreversibility, not injection).

    async def _tool_memory_update(self, memory_id: int, content: str, category: str = "") -> str:
        """Tool handler: overwrite an existing memory in place (consent-gated)."""
        from .db.connection import get_connection

        content = (content or "").strip()
        if not content:
            return "Error: new content is empty."

        # Load the target memory.
        async with get_connection() as conn:
            row = await conn.fetchrow(
                "SELECT id, content, category, importance, source "
                "FROM memory WHERE id = $1",
                memory_id,
            )
        if not row:
            return f"Error: memory id {memory_id} not found."

        old_content = row["content"] or ""
        old_category = row["category"] or "fact"
        new_category = (category or "").strip() or old_category

        # Protected-category guard (both old and new).
        if old_category.lower() in self.MEMORY_UPDATE_PROTECTED:
            return (
                f"Refused: memory id {memory_id} is category '{old_category}', "
                "which is protected and cannot be overwritten via memory_update."
            )
        if new_category.lower() in self.MEMORY_UPDATE_PROTECTED:
            return (
                f"Refused: cannot move memory into protected category "
                f"'{new_category}' via memory_update."
            )

        # Consent is enforced upstream by consent.check_and_hold (memory_update
        # is in ALWAYS_GATE_TOOLS), so reaching this line means the owner has
        # already pressed Yes for THIS exact payload.
        #
        # One guard stays here: that gate is a no-op without an interactive
        # conversation (see its non-interactive skip). A headless caller —
        # sub-agent, cron — must not overwrite a memory row unattended, since
        # nobody is present to press Yes and the old content is unrecoverable.
        conv = self._get_active_conversation()
        if conv is None:
            return (
                "Error: memory_update requires an interactive session — "
                "there is no one present to approve an irreversible overwrite. "
                "Use memory_store to add a new memory instead."
            )

        # Approved — commit.
        await self.memory._update_memory(
            memory_id=memory_id,
            content=content,
            category=new_category,
            source=row["source"] or "user_confirmed",
            importance=float(row["importance"] or 0.5),
        )
        logger.info(f"memory_update committed: id={memory_id}, category={new_category}")
        return f"Memory id {memory_id} updated."

    async def _tool_memory_store_file(
        self,
        content: str,
        category: str = "fact",
        file_path: str = "",
        file_base64: str = "",
        filename: str = "",
        mime_type: str = "",
    ) -> str:
        """Tool handler: store memory + attach binary file.

        The text 'content' is embedded for semantic search; the file becomes
        a blob in memory_blobs (CASCADE-deleted with the memory).
        """
        import os as _os
        import base64 as _b64
        import mimetypes

        # Resolve file bytes
        file_bytes: bytes = b""
        resolved_name = filename or ""
        resolved_mime = mime_type or ""

        if file_path:
            path = _os.path.expanduser(file_path)
            if not _os.path.isabs(path):
                path = _os.path.join(_os.getcwd(), path)
            if not _os.path.isfile(path):
                return f"Error: File not found: {file_path}"
            with open(path, "rb") as f:
                file_bytes = f.read()
            if not resolved_name:
                resolved_name = _os.path.basename(path)
            if not resolved_mime:
                resolved_mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
        elif file_base64:
            try:
                file_bytes = _b64.b64decode(file_base64)
            except Exception as e:
                return f"Error: invalid base64: {e}"
            if not resolved_mime and resolved_name:
                resolved_mime = mimetypes.guess_type(resolved_name)[0] or "application/octet-stream"
            if not resolved_mime:
                resolved_mime = "application/octet-stream"
        else:
            return "Error: either file_path or file_base64 must be provided."

        # Size guard with friendly message
        size = len(file_bytes)
        if size == 0:
            return "Error: file is empty."
        if size > self.memory.MAX_BLOB_BYTES:
            mb = size / 1024 / 1024
            limit_mb = self.memory.MAX_BLOB_BYTES / 1024 / 1024
            return (
                f"Error: file too large ({mb:.1f} MB). Maximum is {limit_mb:.0f} MB per attachment. "
                f"Tip: store only the description without attaching the file (use memory_store instead)."
            )

        # Store memory (text + embedding).
        mem_id = await self.memory.store_if_new(
            content=content,
            category=category,
            source="user_confirmed",
        )
        if not mem_id:
            return "Similar memory already exists. Use memory_search + memory_delete first to replace."

        # Attach the blob
        try:
            await self.memory.attach_file(
                mem_id,
                content=file_bytes,
                mime_type=resolved_mime,
                filename=resolved_name or f"memory_{mem_id}.bin",
            )
        except ValueError as e:
            # Rollback the memory row to keep state consistent
            try:
                await self.memory.delete(mem_id)
            except Exception:
                pass
            return f"Error attaching file: {e}"


        size_kb = size / 1024
        size_str = f"{size_kb:.0f} KB" if size_kb < 1024 else f"{size_kb / 1024:.1f} MB"
        return (
            f"Memory stored with attachment (id: {mem_id}, "
            f"file: {resolved_name}, {resolved_mime}, {size_str})."
        )

    async def _tool_memory_get_file(self, memory_id: int) -> str:
        """Tool handler: retrieve a memory's attached file as MEDIA: path.

        Permission check via Rule 760/765 — public users can only retrieve
        attachments from memories in the allowed public categories.
        """
        import os as _os
        import tempfile

        from .db.connection import get_connection
        from .security import check_rule_760

        # Permission gate by memory category
        async with get_connection() as conn:
            row = await conn.fetchrow(
                "SELECT category FROM memory WHERE id = $1", memory_id,
            )
        if not row:
            return f"Error: Memory #{memory_id} not found."

        conv = self._get_active_conversation()
        access = conv.user.get("access_level", "public") if conv else "public"
        if conv and _conv_inbound(conv) and _conv_inbound(conv).sender_access:
            access = _conv_inbound(conv).sender_access
        allowed, reason = check_rule_760(row["category"] or "", access)
        if not allowed:
            return f"Error: {reason}"

        # Fetch blob
        blob = await self.memory.get_file(memory_id)
        if not blob:
            return f"Memory #{memory_id} has no attached file."

        # Write to workspace/temp/ so the channel can pick it up via MEDIA:
        workspace_outputs = getattr(self, "workspace_outputs", None) or _os.path.join(
            _os.getcwd(), "workspace", "outputs",
        )
        temp_dir = _os.path.join(_os.path.dirname(workspace_outputs), "temp")
        _os.makedirs(temp_dir, exist_ok=True)

        # Use original filename for nicer display, prefix with memory id for uniqueness
        fname = blob.get("filename") or f"memory_{memory_id}.bin"
        # Sanitize
        import re as _re
        safe = _re.sub(r"[^a-zA-Z0-9._-]+", "_", fname)[:120] or f"memory_{memory_id}"
        out_path = _os.path.join(temp_dir, f"mem{memory_id}_{safe}")
        with open(out_path, "wb") as f:
            f.write(blob["content"])

        size = blob["size_bytes"] or len(blob["content"])
        size_kb = size / 1024
        size_str = f"{size_kb:.0f} KB" if size_kb < 1024 else f"{size_kb / 1024:.1f} MB"
        return (
            f"Retrieved file from memory #{memory_id} ({fname}, {size_str}).\n\n"
            f"MEDIA: {out_path}"
        )

    async def _tool_memory_analyze_file(self, memory_id: int, prompt: str = "") -> str:
        """Tool handler: re-analyze a stored memory's attached file.

        Routes to the right ability based on MIME:
        - PDF → pdf.read_from_base64 (text + vision OCR for image pages)
        - DOCX/XLSX/PPTX → office.read_*
        - image/* → image_analysis (prompt-guided vision)

        Returns extracted text/description directly to the LLM context —
        NOT delivered as media to the user.
        """
        import base64 as _b64
        from .db.connection import get_connection
        from .security import check_rule_760

        # Permission gate by memory category (same as get_file)
        async with get_connection() as conn:
            row = await conn.fetchrow(
                "SELECT category FROM memory WHERE id = $1", memory_id,
            )
        if not row:
            return f"Error: Memory #{memory_id} not found."

        conv = self._get_active_conversation()
        access = conv.user.get("access_level", "public") if conv else "public"
        if conv and _conv_inbound(conv) and _conv_inbound(conv).sender_access:
            access = _conv_inbound(conv).sender_access
        allowed, reason = check_rule_760(row["category"] or "", access)
        if not allowed:
            return f"Error: {reason}"

        blob = await self.memory.get_file(memory_id)
        if not blob:
            return f"Memory #{memory_id} has no attached file to analyze."

        content_bytes = blob["content"]
        mime = (blob.get("mime_type") or "").lower()
        filename = (blob.get("filename") or "").lower()
        b64 = _b64.b64encode(content_bytes).decode("ascii")

        # Pick ability based on MIME / extension
        def _ability(name):
            if not self.abilities:
                return None
            reg = self.abilities.get(name)
            return reg.instance if reg else None

        # PDF
        if mime == "application/pdf" or filename.endswith(".pdf"):
            ab = _ability("pdf")
            if not ab:
                return "Error: 'pdf' ability not registered."
            try:
                result = await ab.execute(
                    {"action": "read_from_base64", "pdf_base64": b64,
                     "filename": blob.get("filename") or "document.pdf",
                     "prompt": prompt or ""},
                    {"session_id": str(getattr(conv, "session_id", "")) if conv else ""},
                )
            except Exception as e:
                return f"PDF analysis failed: {e}"
            if not result.get("success"):
                return f"PDF analysis failed: {result.get('error', 'unknown')}"
            r = result.get("result", {}) or {}
            pages = r.get("page_count", "?")
            text = r.get("text", "")
            note = " (truncated)" if r.get("truncated") else ""
            return f"PDF #{memory_id} content — {pages} pages{note}:\n\n{text}"

        # Office documents
        office_action = None
        if "wordprocessingml" in mime or filename.endswith((".docx", ".doc")):
            office_action = "read_docx"
        elif "spreadsheetml" in mime or filename.endswith((".xlsx", ".xls")):
            office_action = "read_xlsx"
        elif "presentationml" in mime or filename.endswith((".pptx", ".ppt")):
            office_action = "read_pptx"

        if office_action:
            ab = _ability("office")
            if not ab:
                return "Error: 'office' ability not registered."
            try:
                result = await ab.execute(
                    {"action": office_action, "file_base64": b64},
                    {"session_id": str(getattr(conv, "session_id", "")) if conv else ""},
                )
            except Exception as e:
                return f"Office analysis failed: {e}"
            if not result.get("success"):
                return f"Office analysis failed: {result.get('error', 'unknown')}"
            r = result.get("result", {}) or {}
            text = r.get("text", "")
            note = " (truncated)" if r.get("truncated") else ""
            return f"Document #{memory_id} content{note}:\n\n{text}"

        # Images
        if mime.startswith("image/"):
            ab = _ability("image_analysis")
            if not ab:
                return "Error: 'image_analysis' ability not registered."
            analyze_prompt = prompt or "Describe this image in detail. If there is text, transcribe it."
            try:
                result = await ab.execute(
                    {
                        "image_base64": b64,
                        "mime_type": mime or "image/jpeg",
                        "prompt": analyze_prompt,
                    },
                    {"session_id": str(getattr(conv, "session_id", "")) if conv else ""},
                )
            except Exception as e:
                return f"Image analysis failed: {e}"
            if not result.get("success"):
                return f"Image analysis failed: {result.get('error', 'unknown')}"
            desc = result.get("result", "")
            return f"Image #{memory_id} analysis:\n\n{desc}"

        # Unknown type
        return (
            f"Memory #{memory_id} has a file ({mime or 'unknown type'}, "
            f"{blob.get('filename') or 'unnamed'}) but no analyzer is available for this MIME type."
        )

    async def _tool_memory_delete(self, memory_ids: str) -> str:
        """Tool handler: delete memory entries by ID."""
        from .db.connection import get_connection

        ids = []
        for s in memory_ids.split(","):
            s = s.strip()
            if s:
                try:
                    ids.append(int(s))
                except ValueError:
                    return f"Error: '{s}' is not a valid memory ID"

        if not ids:
            return "Error: No valid memory IDs provided"

        from .db.memory_guard_ddl import guard_refusal

        # One statement: the memory guard refuses it whole when a chunk is
        # still referenced by a chunk outside this set (Riyo, 18 Nov 2026).
        async with get_connection() as conn:
            try:
                rows = await conn.fetch(
                    "DELETE FROM memory WHERE id = ANY($1::int[]) RETURNING id", ids)
            except Exception as e:
                msg = guard_refusal(e)
                if msg is None:
                    raise
                return f"Refused, nothing deleted. {msg}"
        gone = {r["id"] for r in rows}
        deleted = len(gone)
        not_found = [str(m) for m in dict.fromkeys(ids) if m not in gone]

        parts = []
        if deleted:
            parts.append(f"Deleted {deleted} memory entries")
        if not_found:
            parts.append(f"Not found: {', '.join(not_found)}")
        return ". ".join(parts) or "No action taken"

    async def _tool_manage_group(
        self,
        action: str,
        group_id: str = "",
        name: str = "",
        enabled: bool = None,
        require_mention: bool = None,
        allow_from: str = "",
    ) -> str:
        """Tool handler: manage Telegram groups."""
        from .db.models import (
            get_group,
            create_group,
            update_group,
            delete_group,
            list_groups,
            get_config,
        )

        if action == "list":
            groups = await list_groups(platform="telegram", enabled_only=False)
            if not groups:
                return "No groups registered."
            
            lines = ["**Registered Groups:**"]
            for g in groups:
                status = "✅" if g["enabled"] else "❌"
                mention = "📢" if g["require_mention"] else "👂"
                from_policy = "👥 all" if g["allow_from"] == "all" else "🔒 registered"
                group_name = g["name"] or "Unnamed"
                lines.append(
                    f"- {status} **{group_name}** (`{g['platform_group_id']}`)\n"
                    f"  {mention} mention: {g['require_mention']} | {from_policy}"
                )
            return "\n".join(lines)

        if action == "add":
            if not group_id:
                return "Error: group_id is required for add action."
            
            existing = await get_group("telegram", group_id)
            if existing:
                return f"Group {group_id} already registered as '{existing.get('name', 'Unnamed')}'."
            
            # Get default require_mention from config
            default_mention = await get_config("telegram.require_mention", True)
            
            group = await create_group(
                platform="telegram",
                platform_group_id=group_id,
                name=name or None,
                enabled=True if enabled is None else enabled,
                require_mention=default_mention if require_mention is None else require_mention,
                allow_from=allow_from or "all",
            )
            return f"Group registered: {group['name'] or group_id} (mention: {group['require_mention']}, allow: {group['allow_from']})"

        if action == "update":
            if not group_id:
                return "Error: group_id is required for update action."
            
            existing = await get_group("telegram", group_id)
            if not existing:
                return f"Group {group_id} not found. Use action='add' first."
            
            updated = await update_group(
                platform="telegram",
                platform_group_id=group_id,
                name=name or None,
                enabled=enabled,
                require_mention=require_mention,
                allow_from=allow_from or None,
            )
            if updated:
                return f"Group updated: {updated['name'] or group_id} (enabled: {updated['enabled']}, mention: {updated['require_mention']}, allow: {updated['allow_from']})"
            return "No changes made."

        if action == "remove":
            if not group_id:
                return "Error: group_id is required for remove action."
            
            deleted = await delete_group("telegram", group_id)
            if deleted:
                return f"Group {group_id} removed."
            return f"Group {group_id} not found."

        return f"Unknown action: {action}"

    async def _manage_user_delete(self, user_id: str, platform: str) -> str:
        """manage_user(action=delete). Consent already granted upstream
        (consent.ALWAYS_GATE_ACTIONS), so reaching here means Yes was pressed."""
        from .db.models import delete_user_preview, delete_user
        if not user_id:
            return "Error: user_id is required for delete action."
        if self._get_active_conversation() is None:
            return ("Error: deleting a user requires an interactive session - "
                    "nobody is present to approve it.")
        p = await delete_user_preview(platform, str(user_id))
        if not p:
            return f"User {platform} {user_id} not found."
        if p["access_level"] == "owner":
            return "Refused: an owner cannot be deleted."
        res = await delete_user(platform, str(user_id))
        if not res:
            return f"User {platform} {user_id} not found."
        gone = set(res["dm_session_ids"])
        active = getattr(self.conversations, "_active", {}) if self.conversations else {}
        for key, c in list(active.items()):
            if getattr(c, "session_id", None) in gone:
                active.pop(key, None)
        return (
            f"User {res['name']} ({platform} {user_id}) deleted: "
            f"{len(gone)} DM session(s) / {res['dm_messages']} message(s) removed, "
            f"{len(res['group_message_ids'])} group message(s) anonymised, "
            f"{res['shared_sessions']} shared session(s) detached, "
            f"{res['schedules']} schedule(s) removed, left {res['groups']} group(s), "
            f"{res['memories']} memorie(s) kept without owner."
        )

    async def _tool_manage_user(
        self,
        action: str,
        user_id: str = "",
        display_name: str = "",
        aliases: str = "",
        access_level: str = "",
        platform: str = "",
        # Context passed by conversation handler
        _caller_user: dict = None,
    ) -> str:
        """Tool handler: manage users."""
        if action == "delete":
            return await self._manage_user_delete(user_id, platform or "telegram")
        from .db.models import get_user, update_user, list_users
        import json

        if action == "list":
            users = await list_users(platform="telegram")
            if not users:
                return "No users registered."
            
            lines = ["**Registered Users:**"]
            for u in users:
                display = u.get("display_name") or u["name"]
                level = u.get("access_level", "public")
                level_icon = {"owner": "👑", "family": "💚"}.get(level, "👤")
                user_aliases = u.get("aliases") or {}
                alias_info = ""
                if user_aliases.get("default"):
                    alias_info = f" (alias: {user_aliases['default']})"
                lines.append(f"- {level_icon} **{display}** (`{u['platform_id']}`) — {level}{alias_info}")
            return "\n".join(lines)

        if action == "get":
            if not user_id:
                return "Error: user_id is required for get action."
            
            user = await get_user("telegram", user_id)
            if not user:
                return f"User {user_id} not found."
            
            lines = [f"**User: {user.get('display_name') or user['name']}**"]
            lines.append(f"- Platform ID: `{user['platform_id']}`")
            lines.append(f"- Access level: {user.get('access_level', 'public')}")
            
            user_aliases = user.get("aliases") or {}
            if user_aliases:
                lines.append(f"- Aliases: `{json.dumps(user_aliases)}`")
            
            prefs = user.get("preferences") or {}
            if prefs:
                lines.append(f"- Preferences: `{json.dumps(prefs)}`")
            
            return "\n".join(lines)

        if action == "update":
            if not user_id:
                return "Error: user_id is required for update action."
            
            user = await get_user("telegram", user_id)
            if not user:
                return f"User {user_id} not found."
            
            # Parse aliases JSON if provided
            parsed_aliases = None
            if aliases:
                try:
                    parsed_aliases = json.loads(aliases)
                except json.JSONDecodeError:
                    return "Error: aliases must be valid JSON"
            
            updated = await update_user(
                platform="telegram",
                platform_id=user_id,
                display_name=display_name or None,
                aliases=parsed_aliases,
                access_level=access_level or None,
            )
            
            if updated:
                return f"User updated: {updated.get('display_name') or updated['name']} (level: {updated.get('access_level')})"
            return "No changes made."

        return f"Unknown action: {action}"

    async def handle_message(
        self,
        platform: str,
        chat_id: str,
        user_name: str,
        user_platform_id: str,
        message: str,
        display_name: Optional[str] = None,
        message_metadata: Optional[dict] = None,
        is_dm: bool = True,
    ) -> str:
        """Handle an incoming message from any channel.

        All per-message context (is_group, chat_name, sender, etc.) must be
        in message_metadata["inbound"] as an InboundContext object. This is
        the single source of truth — no separate is_group/chat_name params.

        Args:
            platform: Platform identifier (telegram, etc.)
            chat_id: Chat/conversation ID
            user_name: User's name
            user_platform_id: User's platform-specific ID
            message: Message content
            display_name: Optional display name
            message_metadata: Metadata dict. Must contain "inbound" (InboundContext).
            is_dm: True if direct message. Group users are not persisted to DB.

        Returns:
            Agent response string
        """
        # Get or create user — group-only users get ephemeral dict (not saved)
        user = await get_or_create_user(
            name=user_name,
            platform=platform,
            platform_id=user_platform_id,
            display_name=display_name,
            is_dm=is_dm,
        )

        # Route to conversation manager
        return await self.conversations.handle_message(
            platform=platform,
            chat_id=chat_id,
            user=user,
            message=message,
            message_metadata=message_metadata,
        )
