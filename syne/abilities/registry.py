"""Ability Registry — manages loading, enabling, and executing abilities."""

import asyncio
import json
import logging
from typing import Optional
from dataclasses import dataclass, field

from .base import Ability
from ..db.connection import get_connection
from ..security import check_tool_access, register_action_bits

logger = logging.getLogger("syne.abilities.registry")

# Execution timeout (seconds) — prevents hung abilities from blocking the agent
EXECUTE_TIMEOUT = 120

# Auto-disable after this many consecutive failures
MAX_CONSECUTIVE_FAILURES = 5


def ability_timeout(instance) -> float:
    """v1.24.03: the ability's own execute_timeout (positive number), else
    the registry default EXECUTE_TIMEOUT."""
    t = getattr(instance, "execute_timeout", None)
    if isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0:
        return t
    return EXECUTE_TIMEOUT


@dataclass
class RegisteredAbility:
    """Wrapper for a registered ability with metadata."""
    name: str
    description: str
    version: str
    source: str  # 'bundled', 'installed', 'self_created'
    module_path: str
    instance: Ability
    config: dict = field(default_factory=dict)
    enabled: bool = True
    permission: int = 0o700  # Linux-style 3-digit octal (owner/family/public)
    db_id: Optional[int] = None
    consecutive_failures: int = 0
    deps_ensured: bool = False  # True once ensure_dependencies() succeeded


class AbilityRegistry:
    """Manages available abilities for the agent.

    Responsibilities:
    - Load abilities from bundled package and DB
    - Register/unregister abilities at runtime
    - Enable/disable abilities
    - Convert to OpenAI function calling schema
    - Execute abilities with permission checks
    """

    def __init__(self):
        self._abilities: dict[str, RegisteredAbility] = {}

    def register(
        self,
        ability: Ability,
        source: str = "bundled",
        module_path: str = "",
        config: Optional[dict] = None,
        enabled: bool = True,
        permission: int = 0o700,
        db_id: Optional[int] = None,
    ):
        """Register an ability instance.

        Args:
            ability: The Ability instance to register
            source: Where the ability comes from ('bundled', 'installed', 'self_created')
            module_path: Python import path or file path
            config: Ability-specific configuration
            enabled: Whether ability is enabled
            permission: Linux-style 3-digit octal permission
            db_id: Database ID if loaded from DB
        """
        registered = RegisteredAbility(
            name=ability.name,
            description=ability.description,
            version=ability.version,
            source=source,
            module_path=module_path or f"syne.abilities.{ability.name}",
            instance=ability,
            config=config or {},
            enabled=enabled,
            permission=permission,
            db_id=db_id,
        )
        try:
            register_action_bits(ability.name, getattr(ability, "action_bits", None))
        except ValueError as e:
            logger.error(f"Ability '{ability.name}' has invalid action_bits ({e}); disabled")
            registered.enabled = False
        self._abilities[ability.name] = registered
        logger.debug(f"Registered ability: {ability.name} (source={source}, enabled={enabled}, perm={oct(permission)})")

    def unregister(self, name: str):
        """Remove an ability from the registry."""
        if name in self._abilities:
            del self._abilities[name]
            logger.debug(f"Unregistered ability: {name}")

    def get(self, name: str) -> Optional[RegisteredAbility]:
        """Get a registered ability by name."""
        return self._abilities.get(name)

    def list_all(self) -> list[RegisteredAbility]:
        """List all registered abilities."""
        return list(self._abilities.values())

    def list_enabled(self, access_level: str = "public") -> list[RegisteredAbility]:
        """List enabled abilities accessible to the given access level."""
        if access_level == "blocked":
            return []
        return [
            ability for ability in self._abilities.values()
            if ability.enabled and check_tool_access(ability.name, access_level, ability.permission)[0]
        ]

    def to_openai_schema(self, access_level: str = "public") -> list[dict]:
        """Convert enabled abilities to OpenAI function calling format.

        Validates every schema before including it. Abilities with malformed
        schemas are logged and skipped — they won't reach the LLM API.

        Args:
            access_level: User's access level for filtering

        Returns:
            List of validated function schemas for OpenAI API
        """
        from .validator import validate_tool_schema

        abilities = self.list_enabled(access_level)
        schemas = []
        for ability in abilities:
            try:
                schema = ability.instance.get_schema()
                # Normalize: ensure OpenAI function calling format
                # Accept both {"type":"function","function":{...}} and flat {"name":...,"parameters":...}
                if schema and "type" not in schema and "name" in schema:
                    schema = {"type": "function", "function": schema}

                # Validate schema before adding — reject malformed definitions
                ok, err = validate_tool_schema(schema, ability.name)
                if not ok:
                    logger.error(f"Skipping ability '{ability.name}': {err}")
                    continue

                schemas.append(schema)
            except Exception as e:
                logger.error(f"Failed to get schema for {ability.name}: {e}")
        return schemas

    async def check(self, name: str, params: dict, context: dict) -> Optional[dict]:
        """What execute() checks before running an ability (v1.24.69):
        found, enabled, permission, consent, config. None = it may run;
        otherwise the result to give back. A node CLI session runs these on
        the server, then the ability itself on the node."""
        ability = self.get(name)
        if not ability:
            return {"success": False, "error": f"Ability '{name}' not found."}

        if not ability.enabled:
            return {"success": False, "error": f"Ability '{name}' is disabled."}

        # Permission check — caller's own class digit must be non-zero.
        access_level = context.get("access_level", "public")
        allowed, reason = check_tool_access(
            name, access_level, ability.permission, args=params or {},
        )
        if not allowed:
            logger.warning(f"Permission denied: ability={name}, access_level={access_level}, perm={oct(ability.permission)}")
            return {"success": False, "error": reason}

        # ─── Consent gate ───────────────────────────────────────────────────
        # Same choke point as tools/registry so abilities aren't a side door.
        # Ability's permission octal is the single source of truth: if the
        # caller's own class digit has the x bit set, the gate fires. Under
        # the new rule, image_gen / whatsapp are the abilities that need
        # confirmation; pdf / office / image_analysis (additive/read) stay
        # unchallenged.
        conv = context.get("conv")
        _agent = None
        if conv is not None and getattr(conv, "_mgr", None) is not None:
            _agent = getattr(conv._mgr, "_agent", None)
        scheduled = bool(context.get("scheduled", False))
        from ..consent import check_and_hold as _consent_gate
        gate_action, gate_prompt = await _consent_gate(
            conv=conv, agent=_agent,
            tool_name=name, args=params,
            access_level=access_level, permission=ability.permission,
            scheduled=scheduled, kind="ability",
        )
        if gate_action == "held":
            # Present the prompt as the ability's result so the LLM shows it
            # to the owner. success=True so the tool-result plumbing surfaces
            # the message rather than triggering an error/retry loop.
            return {"success": True, "result": gate_prompt or ""}

        # Validate config
        is_valid, error = await ability.instance.validate_config(ability.config)
        if not is_valid:
            return {"success": False, "error": error}

        return None

    async def execute(
        self,
        name: str,
        params: dict,
        context: dict,
    ) -> dict:
        """Execute an ability by name.

        Args:
            name: Ability name
            params: Parameters from LLM function call
            context: Execution context (user_id, session_id, access_level, etc.)

        Returns:
            Execution result dict with success, result, error, media keys
        """
        stop = await self.check(name, params, context)
        if stop is not None:
            return stop
        ability = self.get(name)

        # Lazy dependency install — runs once per process per ability.
        # Bundled abilities are enabled-by-default in DB so enable() is
        # never called for them; this ensures deps are installed on first use.
        if not ability.deps_ensured:
            try:
                dep_ok, dep_msg = await ability.instance.ensure_dependencies()
                if dep_ok:
                    ability.deps_ensured = True
                    if dep_msg:
                        logger.info(f"Ability '{name}' deps: {dep_msg}")
                else:
                    logger.error(f"Ability '{name}' dependency install failed: {dep_msg}")
                    return {"success": False, "error": f"Dependency install failed: {dep_msg}"}
            except Exception as e:
                logger.exception(f"ensure_dependencies() crashed for '{name}'")
                return {"success": False, "error": f"Dependency check error: {e}"}

        # Add config to context for ability use
        exec_context = {**context, "config": ability.config}

        timeout = ability_timeout(ability.instance)
        try:
            result = await asyncio.wait_for(
                ability.instance.execute(params, exec_context),
                timeout=timeout,
            )
            # Reset failure counter on success
            if result.get("success"):
                ability.consecutive_failures = 0
            else:
                ability.consecutive_failures += 1
            return result
        except asyncio.TimeoutError:
            ability.consecutive_failures += 1
            logger.error(f"Ability '{name}' timed out after {timeout:g}s")
            await self._check_auto_disable(ability)
            return {"success": False, "error": f"Ability timed out after {timeout:g}s."}
        except Exception as e:
            ability.consecutive_failures += 1
            logger.exception(f"Error executing ability '{name}'")
            await self._check_auto_disable(ability)
            return {"success": False, "error": f"Execution error: {str(e)}"}

    async def enable(self, name: str) -> tuple[bool, str]:
        """Enable an ability, installing dependencies if needed.

        Calls ``ensure_dependencies()`` before enabling. If dependency
        installation fails, the ability stays disabled.

        Args:
            name: Ability name

        Returns:
            (True, message) on success, (False, error) on failure
        """
        ability = self.get(name)
        if not ability:
            return False, f"Ability '{name}' not found."

        # Install dependencies first
        try:
            dep_ok, dep_msg = await ability.instance.ensure_dependencies()
        except Exception as e:
            logger.error(f"ensure_dependencies() failed for '{name}': {e}")
            return False, f"Dependency check failed: {e}"

        if not dep_ok:
            logger.error(f"Cannot enable '{name}': {dep_msg}")
            return False, dep_msg

        ability.enabled = True

        # Update DB if ability has DB ID
        if ability.db_id:
            await self._update_db_enabled(ability.db_id, True)

        status = f"Ability '{name}' enabled."
        if dep_msg:
            status += f" ({dep_msg})"
        logger.info(f"Enabled ability: {name}")
        return True, status

    async def disable(self, name: str) -> bool:
        """Disable an ability.

        Args:
            name: Ability name

        Returns:
            True if successful, False if ability not found
        """
        ability = self.get(name)
        if not ability:
            return False

        ability.enabled = False

        # Update DB if ability has DB ID
        if ability.db_id:
            await self._update_db_enabled(ability.db_id, False)

        logger.info(f"Disabled ability: {name}")
        return True

    async def _update_db_enabled(self, db_id: int, enabled: bool):
        """Update enabled status in database."""
        try:
            async with get_connection() as conn:
                await conn.execute(
                    "UPDATE abilities SET enabled = $1, updated_at = NOW() WHERE id = $2",
                    enabled,
                    db_id,
                )
        except Exception as e:
            logger.error(f"Failed to update ability enabled status in DB: {e}")

    async def _check_auto_disable(self, ability: RegisteredAbility):
        """Auto-disable an ability after too many consecutive failures."""
        if ability.consecutive_failures < MAX_CONSECUTIVE_FAILURES:
            return
        if ability.source == "bundled":
            # Never auto-disable bundled abilities — only warn
            logger.warning(
                f"Bundled ability '{ability.name}' has failed "
                f"{ability.consecutive_failures} times consecutively"
            )
            return
        logger.error(
            f"Auto-disabling ability '{ability.name}' after "
            f"{ability.consecutive_failures} consecutive failures"
        )
        ability.enabled = False
        ability.consecutive_failures = 0
        if ability.db_id:
            await self._update_db_enabled(ability.db_id, False)

    async def update_config(self, name: str, config: dict) -> bool:
        """Update ability configuration.

        Args:
            name: Ability name
            config: New configuration dict

        Returns:
            True if successful, False if ability not found
        """
        ability = self.get(name)
        if not ability:
            return False

        ability.config = config

        # Update DB if ability has DB ID
        if ability.db_id:
            try:
                async with get_connection() as conn:
                    await conn.execute(
                        "UPDATE abilities SET config = $1::jsonb, updated_at = NOW() WHERE id = $2",
                        json.dumps(config),
                        ability.db_id,
                    )
            except Exception as e:
                logger.error(f"Failed to update ability config in DB: {e}")
                return False

        logger.info(f"Updated config for ability: {name}")
        return True

    async def load_from_db(self):
        """Load ability metadata from database and update registry.

        This merges DB state (enabled, config) with already-registered abilities.
        Permission is read from the class instance, not the DB.
        """
        try:
            async with get_connection() as conn:
                rows = await conn.fetch("""
                    SELECT id, name, description, version, source, module_path,
                           config, enabled
                    FROM abilities
                """)

            for row in rows:
                ability = self.get(row["name"])
                if ability:
                    # Update existing ability with DB state
                    ability.db_id = row["id"]
                    ability.enabled = row["enabled"]
                    ability.config = json.loads(row["config"]) if row["config"] else {}
                    # Permission comes from class, not DB
                else:
                    # Ability in DB but not registered (installed/self_created)
                    # TODO: Dynamic loading for non-bundled abilities
                    logger.warning(f"Ability '{row['name']}' in DB but not loaded")

            logger.info(f"Loaded {len(rows)} ability records from DB")
        except Exception as e:
            logger.error(f"Failed to load abilities from DB: {e}")
