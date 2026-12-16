"""Base Ability class — all abilities inherit from this."""

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional


class AbilityError(RuntimeError):
    """An ability failed while pre-processing input (image, audio, document).

    Carries WHICH ability (and, when the ability knows it, which model or
    service) failed, so the user-facing error names that source instead of
    the chat model: a 503 from the vision provider used to be shown as
    "[anthropic+ollama] RuntimeError: HTTP 503" (v1.23.54).

    Subclass of RuntimeError so existing ``except RuntimeError`` callers and
    tests keep working.
    """

    def __init__(self, ability: str, message: str, source: str = ""):
        super().__init__(message)
        self.ability = ability or ""
        self.source = source or ""

    @property
    def tag(self) -> str:
        if self.ability and self.source:
            return f"{self.ability}: {self.source}"
        return self.ability or self.source


def _get_workspace_root() -> str:
    """Return the workspace root directory (project_root/workspace/)."""
    project_root = str(Path(__file__).resolve().parent.parent.parent)
    return os.path.join(project_root, "workspace")


class Ability(ABC):
    """Base class for all Syne abilities.
    
    Abilities are modular capabilities that extend Syne's functionality.
    Each ability implements a standard interface for:
    - Execution with parameters and context
    - Schema generation for LLM function calling
    - Configuration validation
    - Pre-processing input (ability-first strategy)
    
    ## Ability-First Principle
    
    Syne always prefers abilities over native LLM capabilities.
    If an ability can handle an input type (image, audio, document, etc.),
    it runs BEFORE the LLM sees the raw input. The LLM only gets the
    ability's processed result as text context.
    
    To participate in pre-processing, override `handles_input_type()` and
    `pre_process()`. The engine calls these BEFORE building the LLM context.
    
    ## File Output Convention
    
    All abilities MUST use `self.get_output_dir()` for file output.
    This returns `workspace/outputs/` — a centralized location that keeps
    generated files organized and out of the project root.
    
    Example in execute():
        outdir = self.get_output_dir()
        out_path = os.path.join(outdir, "result.pdf")
        
    For session-isolated output:
        outdir = self.get_output_dir(session_id=context.get("session_id"))
        # Returns workspace/outputs/session_<id>/
    """
    
    name: str
    description: str
    version: str = "1.0"
    # Linux-style 3-digit octal (owner/family/public), read like Linux:
    # r=4 use / read memory, w=2 write memory, x=1 execute (consent gate).
    # Default 0o700 = owner only; override in subclass.
    permission: int = 0o700
    # Bit each action needs, keyed by the call's "action" argument
    # ("*" = every call). Unlisted actions need r.
    # Example: {"guide_save": "w", "guide_delete": "w"}
    action_bits: Optional[dict] = None

    # Set to False to opt-out of ability-first pre-processing.
    # Default True = this ability is always tried first before LLM native.
    # Override in subclass or set via chat to disable priority for specific abilities.
    priority: bool = True

    # v1.24.03: seconds the registry waits for execute(). None = registry
    # default (EXECUTE_TIMEOUT, 120s). Override for slow abilities.
    execute_timeout: Optional[float] = None

    # v1.24.69: in a node CLI session every ability runs on the user's
    # machine (syne/node/abilities.py). True keeps it on the server: it
    # works on the server's own devices or connections (TV, WhatsApp), or
    # still needs the server's models, keys or database.
    server_only: bool = False
    # v1.24.71: runs on the node, but its model/API calls go through the
    # server (syne/abilities/_relay.py). A node without relay support gets
    # it run on the server instead.
    needs_relay: bool = False
    # Set on the node: the folder the CLI runs in. get_output_dir() returns
    # it, so output files land next to the user's files.
    node_dir: str = ""
    
    def get_output_dir(self, session_id: Optional[str] = None) -> str:
        """Return the output directory for this ability.
        
        All generated files (PDFs, images, screenshots, reports) go here.
        Path: workspace/outputs/ (or workspace/outputs/session_<id>/ if isolated)
        
        The directory is created automatically if it doesn't exist.
        
        Args:
            session_id: Optional session ID for per-session isolation
            
        Returns:
            Absolute path to the output directory
        """
        if self.node_dir:
            return self.node_dir
        base = os.path.join(_get_workspace_root(), "outputs")
        if session_id:
            base = os.path.join(base, f"session_{session_id}")
        os.makedirs(base, exist_ok=True)
        return base

    def node_temp_dir(self, prefix: str) -> str:
        """A scratch folder on the user's machine (v1.24.72), kept while the
        CLI runs and removed when it closes (see _node_session_tmp)."""
        return _node_session_tmp(prefix)

    def read_local_file(self, path: str, max_bytes: int = 50 * 1024 * 1024) -> bytes:
        """Bytes of a file on the user's machine (v1.24.70). Only on the node
        (node_dir set): on the server a path would reach the server's disk."""
        if not self.node_dir:
            raise ValueError("'path' works only in a node CLI session (the file is on the user's machine)")
        p = os.path.expanduser(str(path or "").strip())
        if not p:
            raise ValueError("path is empty")
        if not os.path.isabs(p):
            p = os.path.join(self.node_dir, p)
        if not os.path.isfile(p):
            raise ValueError(f"File not found: {p}")
        size = os.path.getsize(p)
        if size > max_bytes:
            raise ValueError(f"{p} is {size / 1048576:.1f} MB, at most {max_bytes // 1048576} MB")
        with open(p, "rb") as f:
            return f.read()

    @staticmethod
    def get_uploads_dir() -> str:
        """Return the uploads directory (files received from users).
        
        Path: workspace/uploads/
        """
        d = os.path.join(_get_workspace_root(), "uploads")
        os.makedirs(d, exist_ok=True)
        return d

    @staticmethod
    def get_temp_dir() -> str:
        """Return the temp directory for scratch files.
        
        Path: workspace/temp/
        """
        d = os.path.join(_get_workspace_root(), "temp")
        os.makedirs(d, exist_ok=True)
        return d

    def handles_input_type(self, input_type: str) -> bool:
        """Check if this ability can pre-process a given input type.
        
        DEFAULT: False — abilities that don't handle raw input (like image_gen,
        maps, web_screenshot) don't need pre-processing. They're invoked
        via LLM tool calls instead.
        
        Override to return True for abilities that CAN process raw input
        data before LLM sees it (e.g. image_analysis, audio_transcription).
        
        The engine only calls this for abilities where priority=True.
        
        Args:
            input_type: Type of input (e.g. "image", "audio", "document")
            
        Returns:
            True if this ability can pre-process this input type
        """
        return False
    
    async def pre_process(
        self, input_type: str, input_data: dict, user_prompt: str,
        config: Optional[dict] = None
    ) -> Optional[str]:
        """Pre-process an input before it reaches the LLM.
        
        Called by the engine when `handles_input_type()` returns True.
        The result (if any) is injected as text context, and the raw input
        is stripped from the LLM message to avoid double-processing.
        
        Args:
            input_type: Type of input (e.g. "image", "audio", "document")
            input_data: Raw input data dict. Contents depend on input_type:
                - image: {"base64": str, "mime_type": str}
                - audio: {"base64": str, "mime_type": str, "duration": float}
                - document: {"base64": str, "mime_type": str, "filename": str}
            user_prompt: The user's message text (for context-aware processing)
            config: Ability config from DB (API keys, settings, etc.)
            
        Returns:
            Processed text result, or None if pre-processing failed.
            Return None ONLY when this input is not yours (another ability or
            the model handles it). On failure RAISE — the error is shown to
            the user as-is and nothing takes over.
        """
        return None
    
    async def call_ability(self, name: str, params: dict, context: dict) -> dict:
        """Call another ability by name from within this ability.
        
        This delegates to the AbilityRegistry so abilities can compose
        each other (e.g. schedule_daily_prayer calls prayer_times).
        
        Args:
            name: Target ability name
            params: Parameters for the target ability
            context: Execution context (passed through from this ability's execute())
            
        Returns:
            Result dict from the target ability
        """
        # Import here to avoid circular imports
        from .registry import AbilityRegistry
        
        # Access the global registry via the context
        registry: AbilityRegistry = context.get("_registry")
        if registry is None:
            return {
                "success": False,
                "error": f"Cannot call ability '{name}': no registry in context. "
                         "Ensure context['_registry'] is set by the engine.",
            }
        
        return await registry.execute(name, params, context)

    @abstractmethod
    async def execute(self, params: dict, context: dict) -> dict:
        """Execute the ability with given parameters.
        
        Args:
            params: Parameters from LLM function call
            context: Execution context containing:
                - user_id: Database user ID
                - session_id: Current session ID
                - access_level: User's access level (owner/family/public/blocked)
                - config: Ability-specific configuration from DB
        
        Returns:
            dict with keys:
                - success: bool - Whether execution succeeded
                - result: any - Ability-specific output (string, dict, etc.)
                - error: str - Error message if success=False
                - media: Optional[str] - File path for images/audio output
        """
        pass
    
    @abstractmethod
    def get_guide(self, enabled: bool, config: dict) -> str:
        """Return system prompt guide for this ability.

        Called during system prompt build. Must return concise status
        and usage/setup instructions based on current config state.

        Args:
            enabled: Whether this ability is enabled in DB
            config: Ability config dict from DB

        Returns:
            Multi-line string with status and instructions.
            Placed under a ``## {name}`` header automatically.
        """
        pass

    @abstractmethod
    def get_schema(self) -> dict:
        """Return JSON schema for LLM function calling.
        
        Returns OpenAI-compatible function schema:
        {
            "type": "function",
            "function": {
                "name": "ability_name",
                "description": "...",
                "parameters": {
                    "type": "object",
                    "properties": {...},
                    "required": [...]
                }
            }
        }
        """
        pass
    
    async def ensure_dependencies(self) -> tuple[bool, str]:
        """Check and install external dependencies required by this ability.

        Called automatically when the ability is enabled.  Override in
        subclasses that need external binaries, packages, or services.

        Returns:
            (True, message) on success — message may describe what was installed.
            (False, error) on failure — the ability will NOT be enabled.
        """
        return True, ""

    def get_required_config(self) -> list[str]:
        """Return list of required config keys (e.g., API keys).

        These keys must be present in the ability's config for it to work.
        """
        return []
    
    async def validate_config(self, config: dict) -> tuple[bool, str]:
        """Validate that required config is present and valid.
        
        Args:
            config: Configuration dict from DB (abilities.config column)
        
        Returns:
            Tuple of (is_valid, error_message)
            - (True, "") if valid
            - (False, "Missing required config: XYZ") if invalid
        """
        for key in self.get_required_config():
            if key not in config or not config[key]:
                return False, f"Missing required config: {key}"
        return True, ""


# ── v1.24.72: scratch files of a node CLI session ──
# ~/.syne/tmp/cli_<pid>/ holds what an ability keeps for later in the session
# (PDF page images). It goes when the CLI exits; folders of a CLI that died
# without exiting are swept the next time one is made.
_NODE_TMP_ROOT = os.path.expanduser("~/.syne/tmp")
_node_tmp_session = ""


def _cleanup_node_tmp() -> None:
    import shutil
    if _node_tmp_session:
        shutil.rmtree(_node_tmp_session, ignore_errors=True)


def _pid_alive(pid: int):
    """True/False whether process ``pid`` still runs; None = cannot tell.
    Windows: os.kill(pid, 0) there ends the process (TerminateProcess), so
    the process is opened read-only and its exit code checked (v1.24.73)."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
            k32.CloseHandle.argtypes = (wintypes.HANDLE,)
            handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                err = ctypes.get_last_error()
                if err == 87:   # ERROR_INVALID_PARAMETER: no such process
                    return False
                if err == 5:    # ERROR_ACCESS_DENIED: it exists
                    return True
                return None
            try:
                code = wintypes.DWORD()
                if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return None
                return code.value == 259  # STILL_ACTIVE
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, ValueError):
        return None
    return True


def _sweep_stale_node_tmp() -> None:
    import shutil
    import time as _time
    try:
        names = os.listdir(_NODE_TMP_ROOT)
    except OSError:
        return
    for name in names:
        path = os.path.join(_NODE_TMP_ROOT, name)
        if not (name.startswith("cli_") and os.path.isdir(path)):
            continue
        try:
            alive = _pid_alive(int(name[4:]))
        except ValueError:
            alive = None
        stale = alive is False
        if alive is None:  # cannot tell: only a folder older than a day goes
            try:
                stale = _time.time() - os.path.getmtime(path) > 86400
            except OSError:
                pass
        if stale:
            shutil.rmtree(path, ignore_errors=True)


def _node_session_tmp(prefix: str) -> str:
    global _node_tmp_session
    import uuid
    if not _node_tmp_session:
        import atexit
        os.makedirs(_NODE_TMP_ROOT, exist_ok=True)
        _sweep_stale_node_tmp()
        _node_tmp_session = os.path.join(_NODE_TMP_ROOT, f"cli_{os.getpid()}")
        atexit.register(_cleanup_node_tmp)
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in str(prefix))[:60] or "tmp"
    path = os.path.join(_node_tmp_session, f"{safe}_{uuid.uuid4().hex[:8]}")
    os.makedirs(path, exist_ok=True)
    return path
