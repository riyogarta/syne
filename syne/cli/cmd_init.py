"""Init command — first-time setup wizard."""

import asyncio
import os
import secrets
import subprocess
import sys
import time
import click

from . import cli
from .shared import console, _strip_env_quotes
from .helpers import (
    _ensure_system_deps, _ensure_docker, _ensure_ollama,
    _ensure_evaluator_model, _setup_service, _create_symlink,
    _setup_update_check, _ensure_ability_pip_deps,
)

from rich.panel import Panel


def _detect_server_tier(sys_cpu, sys_ram_gb):
    """Detect server tier based on hardware resources.

    Returns: (tier_name, embed_model, embed_dims, embed_size, eval_model, eval_size)
    """
    if sys_cpu >= 4 and sys_ram_gb >= 16:
        return ("beast", "qwen3-embedding:8b", 4096, "~4.7GB", "qwen3:4b", "~2.5GB")
    elif sys_cpu >= 4 and sys_ram_gb >= 8:
        return ("strong", "qwen3-embedding:4b", 2560, "~2.5GB", "qwen3:1.7b", "~1.3GB")
    elif sys_ram_gb >= 4:
        return ("moderate", "qwen3-embedding:0.6b", 1024, "~700MB", "qwen3:1.7b", "~1.3GB")
    elif sys_ram_gb >= 2 and sys_cpu >= 2:
        return ("minimal", "qwen3-embedding:0.6b", 1024, "~700MB", "qwen3:0.6b", "~400MB")
    else:
        return ("cloud", None, None, None, None, None)


# Placeholder in the vision config for "the chat model chosen in Step 1";
# replaced by its /models key when saving.
_CHAT_MODEL_KEY = "__chat_model__"
# Step 1 option "Grok (OAuth)" (v1.24.07); the other options keep the
# numbers their branches had before it was added.
GROK = 9


def _ensure_svg_renderer() -> None:
    """Playwright + Chromium in Syne's venv, for Claude's SVG images.
    Non-fatal: without it image generation answers with a rendering error."""
    venv_py = sys.executable
    try:
        import playwright  # noqa: F401
    except ImportError:
        console.print("[dim]Installing Playwright...[/dim]")
        if subprocess.run([venv_py, "-m", "pip", "install", "-q", "playwright"]).returncode != 0:
            console.print("[yellow]⚠️ Could not install Playwright — Claude images cannot be rendered yet.[/yellow]")
            return
    console.print("[dim]Installing headless Chromium (~150MB)...[/dim]")
    if subprocess.run([venv_py, "-m", "playwright", "install", "chromium"]).returncode != 0:
        console.print("[yellow]⚠️ Could not install Chromium — Claude images cannot be rendered yet.[/yellow]")
        return
    # System libraries Chromium needs (apt, sudo). Already present on most
    # desktops, often missing on a minimal server.
    subprocess.run(["sudo", venv_py, "-m", "playwright", "install-deps", "chromium"],
                   stdout=subprocess.DEVNULL)
    console.print("[green]✓ SVG renderer ready[/green]")


def _fits(cpu: int, ram_gb: float, need_cpu: int, need_ram_gb: float) -> bool:
    """The server meets a CPU/RAM requirement. RAM is compared with 10%
    slack: a 2 GB server reports about 1.9 GB in /proc/meminfo."""
    return cpu >= need_cpu and ram_gb >= need_ram_gb * 0.9


def _check_bot_token(token: str):
    """Ask Telegram who the bot is. (True, username) when the token works,
    (False, reason) when Telegram rejects it, (None, reason) when Telegram
    cannot be reached."""
    import httpx
    try:
        r = httpx.get(f"https://api.telegram.org/bot{token}/getMe", timeout=15)
    except Exception as e:
        return None, type(e).__name__
    try:
        data = r.json()
    except ValueError:
        return None, f"HTTP {r.status_code}"
    if r.status_code == 200 and data.get("ok"):
        return True, (data.get("result") or {}).get("username") or "?"
    if r.status_code in (401, 404):
        return False, data.get("description") or f"HTTP {r.status_code}"
    return None, data.get("description") or f"HTTP {r.status_code}"


def _existing_install(docker_prefix: str) -> bool:
    """True when this directory already has a Syne database: .env holds DB
    credentials and its Docker volume exists."""
    import re as _re
    syne_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env_path = os.path.join(syne_dir, ".env")
    try:
        with open(env_path) as f:
            env = f.read()
    except OSError:
        return False
    if "SYNE_DB_PASSWORD=" not in env and "SYNE_DATABASE_URL=" not in env:
        return False
    project = _re.sub(r"[^a-z0-9_-]", "", os.path.basename(syne_dir).lower())
    out = subprocess.run(f"{docker_prefix}docker volume ls -q", shell=True,
                         capture_output=True, text=True).stdout or ""
    return f"{project}_syne_pgdata" in out.split()


async def _vectors_of_other_size(pool, dims: int) -> int:
    """Stored memory/history vectors whose size differs from dims (a
    re-run of init must not switch to an embedding they cannot mix with)."""
    total = 0
    async with pool.acquire() as conn:
        for table in ("memory", "messages"):
            try:
                total += int(await conn.fetchval(
                    f"SELECT count(*) FROM {table} WHERE embedding IS NOT NULL "
                    "AND vector_dims(embedding) <> $1", int(dims)) or 0)
            except Exception:
                pass
    return total


def _prepare_database(docker_prefix: str):
    """.env with DB credentials (reused when present), the DB container
    started and ready. Returns the database URL, or None when aborted
    (v1.24.07: shared by a new install and a restore from backup)."""
    env_lines = []
    # Reuse existing credentials if .env exists, otherwise generate new ones
    syne_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env_path = os.path.join(syne_dir, ".env")
    existing_env = {}
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    existing_env[k.strip()] = _strip_env_quotes(v)

    reused_creds = False
    if existing_env.get("SYNE_DB_USER") and existing_env.get("SYNE_DB_PASSWORD"):
        reused_creds = True
        db_user = existing_env["SYNE_DB_USER"]
        db_password = existing_env["SYNE_DB_PASSWORD"]
        db_name = existing_env.get("SYNE_DB_NAME", "mnemosyne")
        console.print(f"  [dim]Reusing existing DB credentials from .env ({db_user})[/dim]")
    elif existing_env.get("SYNE_DATABASE_URL"):
        # Parse credentials from DATABASE_URL (legacy .env without separate DB_USER/PASSWORD)
        try:
            from urllib.parse import urlparse
            parsed = urlparse(existing_env["SYNE_DATABASE_URL"])
            db_user = parsed.username or f"syne_{secrets.token_hex(4)}"
            db_password = parsed.password or secrets.token_hex(16)
            db_name = (parsed.path or "/mnemosyne").lstrip("/") or "mnemosyne"
            reused_creds = bool(parsed.username and parsed.password)
            console.print(f"  [dim]Reusing DB credentials from DATABASE_URL ({db_user})[/dim]")
        except Exception:
            db_suffix = secrets.token_hex(4)
            db_user = f"syne_{db_suffix}"
            db_password = secrets.token_hex(16)
            db_name = "mnemosyne"
    else:
        db_suffix = secrets.token_hex(4)
        db_user = f"syne_{db_suffix}"
        db_password = secrets.token_hex(16)
        db_name = "mnemosyne"

    db_url = f"postgresql://{db_user}:{db_password}@localhost:5433/{db_name}"

    # PostgreSQL bakes credentials into the volume at FIRST creation;
    # later starts with different POSTGRES_USER/PASSWORD are ignored.
    # Reused credentials still open an existing volume, so it is kept.
    # Fresh credentials cannot, so the old volume would have to go — that
    # deletes every memory, so ask first and never do it silently.
    # Volume name = <compose project>_syne_pgdata; compose derives the
    # project from the directory name (lowercased, [a-z0-9_-] only).
    import re as _re
    project = _re.sub(r"[^a-z0-9_-]", "", os.path.basename(syne_dir).lower())
    volume_check = subprocess.run(
        f"{docker_prefix}docker volume ls -q", shell=True, capture_output=True, text=True,
    )
    volume_exists = f"{project}_syne_pgdata" in (volume_check.stdout or "").split()
    remove_volume = False
    if volume_exists and not reused_creds:
        console.print()
        console.print(Panel(
            "An existing Syne database was found, but .env has no credentials for it.\n"
            "It can only be used with its original credentials, so continuing means\n"
            "[bold]deleting it — ALL memories, chat history and settings.[/bold]\n\n"
            "To keep it: restore the previous .env (SYNE_DB_USER / SYNE_DB_PASSWORD)\n"
            "and run 'syne init' again.",
            title="Existing database",
            style="bold yellow",
        ))
        if not click.confirm("Delete the existing Syne database and start fresh?", default=False):
            console.print("[dim]Aborted — the database and .env were not changed.[/dim]")
            return None
        remove_volume = True

    env_lines.append(f"SYNE_DB_USER={db_user}")
    env_lines.append(f"SYNE_DB_PASSWORD={db_password}")
    env_lines.append(f"SYNE_DB_NAME={db_name}")
    env_lines.append(f"SYNE_DATABASE_URL={db_url}")
    if not reused_creds:
        console.print("  [green]✓ Database credentials generated (unique to this install)[/green]")

    # 4. Write .env (always in project root, where docker-compose.yml lives)
    env_content = "\n".join(env_lines) + "\n"
    env_path = os.path.join(syne_dir, ".env")

    with open(env_path, "w") as f:
        f.write(env_content)
    os.chmod(env_path, 0o600)
    # Also set in current process environment so subprocesses (_setup_update_check) can use them
    for line in env_lines:
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ[k] = v
    console.print("[green]✓ .env written (chmod 600)[/green]")
    # Backups hold every token and key: their folder is private from the
    # start (0700; each backup file is written 0600).
    from .cmd_backup import private_backup_dir
    private_backup_dir(os.path.join(syne_dir, "backup"))

    # 5. Start DB (Docker — uses prefix from _ensure_docker)
    docker_cmd = f"{docker_prefix}docker compose"

    if remove_volume:
        console.print("[yellow]Removing the existing Syne DB volume (confirmed)...[/yellow]")
        subprocess.run(f"{docker_cmd} down -v", shell=True, cwd=syne_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif volume_exists:
        console.print("[dim]Existing Syne DB volume kept (credentials reused from .env)[/dim]")

    console.print("\n[bold]Starting database...[/bold]")
    result = subprocess.run(f"{docker_cmd} up -d db", shell=True, cwd=syne_dir).returncode
    if result != 0:
        console.print("[red]Failed to start database.[/red]")
        return None

    # Wait for DB
    console.print("Waiting for PostgreSQL to be ready...")
    for _ in range(20):
        result = subprocess.run(f"{docker_cmd} exec -T db pg_isready -U {db_user}", shell=True, cwd=syne_dir, capture_output=True).returncode
        if result == 0:
            break
        time.sleep(2)
    else:
        console.print("[red]Database didn't start in time.[/red]")
        return None

    console.print("[green]✓ Database ready[/green]")
    return db_url


# ── v1.24.07: Restore from backup (moving Syne to another server) ─────────

_OAUTH_DRIVERS = {"codex": "ChatGPT", "anthropic": "Claude", "xai": "Grok"}


async def _oauth_login(driver: str) -> bool:
    """Sign in again for an OAuth driver and store the tokens (same as
    `syne reauth`). True when it worked."""
    from syne.db.models import set_config
    try:
        if driver == "codex":
            from syne.auth.codex_oauth import login_codex
            creds = await login_codex()
            await set_config("credential.codex_access_token", creds["access_token"])
            await set_config("credential.codex_refresh_token", creds["refresh_token"])
            await set_config("credential.codex_expires_at", creds["expires_at"])
        elif driver == "anthropic":
            from syne.auth.claude_oauth import login_claude
            from syne.db.credentials import set_claude_oauth_credentials
            creds = await login_claude()
            await set_claude_oauth_credentials(
                access_token=creds.access_token, refresh_token=creds.refresh_token,
                expires_at=creds.expires_at, email=creds.email,
            )
        elif driver == "xai":
            from syne.auth.xai_oauth import login_xai, save_tokens
            await save_tokens(await login_xai())
        else:
            return False
    except Exception as e:
        console.print(f"[red]Sign-in failed: {e}[/red]")
        return False
    return True


async def _oauth_works(entry: dict) -> str:
    """Send one tiny message through a /models entry. '' when it answers,
    otherwise the error. The driver refreshes an expired token on the way,
    so this tests the refresh token too."""
    from syne.llm.drivers import create_provider
    from syne.llm.provider import ChatMessage
    try:
        provider = await create_provider(entry)
        resp = await provider.chat(
            [ChatMessage(role="user", content="Reply with OK")],
            model=entry.get("model_id") or None, max_tokens=50, thinking_budget=0,
        )
        return "" if (resp.content or "").strip() else f"empty answer (stop_reason={resp.stop_reason})"
    except Exception as e:
        return f"{type(e).__name__}: {e}"[:300]


async def _restored_setup(db_url: str) -> dict:
    """Read what the restored database uses: models to pull, OAuth entries
    to test, bot token, vision/image settings, owners."""
    import json as _json
    from syne.db.connection import init_db, close_db
    from syne.db.models import get_config
    from syne.db.credentials import get_telegram_bot_token
    pool = await init_db(db_url)
    try:
        models = await get_config("provider.models", []) or []
        by_key = {m.get("key"): m for m in models if isinstance(m, dict)}
        embeds = await get_config("provider.embedding_models", []) or []
        active_embed = await get_config("provider.active_embedding", "")
        embed = next((m for m in embeds if isinstance(m, dict) and m.get("key") == active_embed), None)
        out = {
            "active_model": await get_config("provider.active_model", ""),
            "embed": embed,
            "evaluator": (await get_config("memory.evaluator_model", "")
                          if await get_config("memory.evaluator_driver", "") == "ollama" else ""),
            "bot_token": await get_telegram_bot_token(),
            "oauth": {},          # driver -> first entry using it
            "abilities": {},      # image_analysis / image_gen -> model entry or None
            "owners": [],
        }
        for m in models:
            if isinstance(m, dict) and m.get("auth") == "oauth" and m.get("driver") in _OAUTH_DRIVERS:
                out["oauth"].setdefault(m["driver"], m)
        async with pool.acquire() as conn:
            for row in await conn.fetch(
                    "SELECT name, enabled, config FROM abilities WHERE name IN ('image_analysis', 'image_gen')"):
                cfg = row["config"]
                cfg = _json.loads(cfg) if isinstance(cfg, str) else (cfg or {})
                key = (cfg or {}).get("model_key") if row["enabled"] else None
                out["abilities"][row["name"]] = by_key.get(key) if key else None
            out["owners"] = [r["display_name"] or r["name"] for r in await conn.fetch(
                "SELECT name, display_name FROM users WHERE access_level = 'owner' ORDER BY id")]
        return out
    finally:
        await close_db()


def _init_restore(docker_prefix: str, sys_cpu: int, sys_ram_gb: float) -> None:
    """Rebuild a Syne that ran on another server from its backup file: the
    database holds everything (provider, OAuth tokens, bot token, memories,
    users), so nothing is asked again; only what lives outside the database
    is set up here (Ollama models, service)."""
    from .cmd_backup import _check_backup_file, run_restore

    console.print("\n[bold]Restore from backup[/bold]")
    console.print("  Use a file made by [bold]syne backup[/bold] (or /backup) on the old server,")
    console.print("  copied to this server (e.g. with scp).")
    console.print()
    while True:
        path = os.path.expanduser(click.prompt("Path to the backup file").strip())
        if not os.path.isfile(path):
            console.print(f"[red]File not found: {path}[/red]")
            continue
        try:
            bad = _check_backup_file(path)
        except FileNotFoundError as e:
            bad = f"command not found: {e}"
        if not bad:
            break
        console.print(f"[red]This file cannot be restored: {bad}[/red]")
    console.print("[green]✓ Backup file checked[/green]")

    # The old server must be off: both would run the same bot and accounts.
    console.print()
    console.print(Panel(
        "The old server must be [bold]stopped[/bold] (syne stop, or the server shut down).\n\n"
        "If both keep running with the same backup:\n"
        "• Telegram lets only one server read the bot at a time: the two keep\n"
        "  cutting each other off, so some messages reach the old server.\n"
        "• ChatGPT / Claude / Grok sign-ins renew themselves; when one server\n"
        "  renews, the other is signed out.\n"
        "• Reminders and scheduled tasks run twice; WhatsApp sessions clash.\n"
        "• New memories go to two databases that never meet again.",
        title="Old server",
        style="bold yellow",
    ))
    if not click.confirm("Is Syne on the old server stopped?", default=False):
        console.print("[dim]Stop it first (syne stop on the old server), then run syne init again.[/dim]")
        return

    db_url = _prepare_database(docker_prefix)
    if not db_url:
        return

    console.print("\n[bold]Restoring the database...[/bold]")
    ok, message = run_restore(path)
    if not ok:
        console.print(f"[red]{message}[/red]")
        return
    console.print(f"[green]✓ {message}[/green]")

    setup = asyncio.run(_restored_setup(db_url))

    # Ollama models the restored config uses. The embedding model cannot be
    # swapped: the stored memories were made with it.
    embed = setup["embed"] or {}
    if embed.get("driver") == "ollama":
        need = {"qwen3-embedding:0.6b": (2, 2), "qwen3-embedding:4b": (4, 8),
                "qwen3-embedding:8b": (4, 16)}.get(embed.get("model_id", ""))
        if need and not _fits(sys_cpu, sys_ram_gb, *need):
            console.print(Panel(
                f"The backup's memories use [bold]{embed.get('model_id')}[/bold], which needs "
                f"{need[0]} CPU and {need[1]} GB RAM.\n"
                f"This server has {sys_cpu} CPU and {sys_ram_gb:.1f} GB RAM.\n\n"
                "The database is restored, but Syne is not started here.\n"
                "Use a server at least this size.",
                title="Server too small for this backup",
                style="bold red",
            ))
            return
        _ensure_ollama(embed_model=embed.get("model_id"))
    if setup["evaluator"]:
        _ensure_evaluator_model(eval_model=setup["evaluator"])
    vision = setup["abilities"].get("image_analysis")
    if vision and vision.get("driver") == "ollama":
        import shutil
        if shutil.which("ollama") and subprocess.run(["ollama", "pull", vision["model_id"]]).returncode == 0:
            console.print(f"[green]✓ Vision model {vision['model_id']} ready[/green]")
        else:
            console.print(f"[yellow]⚠️ Could not download {vision['model_id']} — run 'ollama pull {vision['model_id']}'.[/yellow]")
    imagegen = setup["abilities"].get("image_gen")
    if imagegen and imagegen.get("driver") == "anthropic":
        _ensure_svg_renderer()

    # Telegram bot token from the backup.
    bot_username = ""
    token = setup["bot_token"] or ""
    ok_tok, info = _check_bot_token(token) if token else (False, "no token in the backup")
    if ok_tok:
        bot_username = info
        console.print(f"[green]✓ Telegram bot: @{bot_username}[/green]")
    elif ok_tok is None:
        console.print(f"[yellow]⚠️ Could not reach Telegram to check the bot token ({info}).[/yellow]")
    else:
        console.print(f"[red]The bot token from the backup does not work: {info}[/red]")
        while True:
            token = click.prompt("Paste the bot token from @BotFather").strip()
            ok_tok, info = _check_bot_token(token)
            if ok_tok or ok_tok is None:
                break
            console.print(f"  [red]Telegram rejected this token: {info}[/red]")

        async def _save_token():
            from syne.db.connection import init_db, close_db
            from syne.db.credentials import set_telegram_bot_token
            await init_db(db_url)
            await set_telegram_bot_token(token)
            await close_db()
        asyncio.run(_save_token())
        bot_username = info if ok_tok else ""
        console.print("[green]✓ Bot token saved[/green]")

    # OAuth sign-ins may have expired while the old server was off.
    async def _check_oauth():
        from syne.db.connection import init_db, close_db
        await init_db(db_url)
        try:
            for driver, entry in setup["oauth"].items():
                name = _OAUTH_DRIVERS[driver]
                console.print(f"[dim]Checking {name} sign-in ({entry.get('label') or entry.get('key')})...[/dim]")
                err = await _oauth_works(entry)
                if not err:
                    console.print(f"[green]✓ {name} sign-in works[/green]")
                    continue
                console.print(f"[yellow]⚠️ {name} sign-in does not work: {err}[/yellow]")
                if click.confirm(f"  Sign in to {name} again now?", default=True):
                    if await _oauth_login(driver) and not await _oauth_works(entry):
                        console.print(f"[green]✓ {name} sign-in works[/green]")
                    else:
                        console.print(f"[yellow]{name} still does not work — later: syne reauth, or /models.[/yellow]")
                else:
                    console.print("[dim]Later: syne reauth, or /models → Re-authenticate.[/dim]")
        finally:
            await close_db()
    if setup["oauth"]:
        asyncio.run(_check_oauth())

    syne_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    console.print("\n[bold]Installing ability dependencies...[/bold]")
    _ensure_ability_pip_deps(syne_dir)
    console.print("\n[bold]Setting up systemd service...[/bold]")
    _setup_service()
    _create_symlink()
    _setup_update_check()

    def _label(entry):
        return (entry.get("label") or entry.get("key")) if entry else None
    time.sleep(3)
    running = subprocess.run(["systemctl", "--user", "is-active", "syne"],
                             capture_output=True, text=True).stdout.strip() == "active"
    console.print()
    console.print("[bold green]Restore complete! Syne is running.[/bold green]" if running
                  else "[bold yellow]Restore complete, but the service is not running — "
                       "journalctl --user -u syne -n 20 --no-pager[/bold yellow]")
    console.print(f"  Chat model: [bold]{setup['active_model'] or '?'}[/bold]")
    console.print(f"  Embedding: [bold]{embed.get('model_id') or '?'}[/bold]")
    console.print(f"  Vision: [bold]{_label(vision) or 'not set'}[/bold]")
    console.print(f"  Image generation: [bold]{_label(imagegen) or 'not set'}[/bold]")
    console.print(f"  Owner: [bold]{', '.join(setup['owners']) or 'none yet — the first DM to the bot becomes owner'}[/bold]")
    if bot_username:
        console.print(f"  Bot: https://t.me/{bot_username}")
    console.print("  [dim]Everything moved with the backup, WhatsApp pairing included. "
                  "The workspace folder (temporary files, cleaned after 30 days) starts empty.[/dim]")


@cli.command()
def init():
    """Initialize Syne: authenticate, setup database, configure."""
    console.print(Panel("[bold]Welcome to Syne[/bold]\nAI Agent Framework with Unlimited Memory", style="blue"))
    console.print()

    # Mode selection: Server or Remote Node
    console.print("[bold]How do you want to use Syne on this machine?[/bold]")
    console.print()
    console.print("  1. Server [green](full install — LLM, memory, Telegram, everything)[/green]")
    console.print("  2. Remote Node [dim](connect to an existing Syne server via CLI)[/dim]")
    console.print()

    if os.environ.get("_SYNE_DOCKER_GROUP_ADDED") == "1":
        # Re-run after Docker was installed / the docker group added:
        # the user already chose Server mode.
        console.print("Select mode: 1 [dim](chosen before Docker was set up)[/dim]")
        mode = 1
    else:
        mode = click.prompt("Select mode", type=click.IntRange(1, 2), default=1)

    if mode == 2:
        _init_node()
        return

    # --- Server mode (existing flow) ---

    # Detect system resources
    sys_cpu = os.cpu_count() or 1
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    sys_ram_gb = int(line.split()[1]) / (1024 * 1024)
                    break
            else:
                sys_ram_gb = 0
    except Exception:
        sys_ram_gb = 0

    # Detect tier
    tier_name, tier_embed, tier_dims, tier_embed_size, tier_eval, tier_eval_size = _detect_server_tier(sys_cpu, sys_ram_gb)

    # v1.24.07: memory runs on a local Ollama embedding model, so this is
    # the minimum to run Syne at all.
    # A server sold as "2 GB" reports a little less in /proc/meminfo, so
    # RAM limits allow 10% below the nominal size.
    if not _fits(sys_cpu, sys_ram_gb, 2, 2):
        console.print(Panel(
            f"This server has {sys_cpu} CPU and {sys_ram_gb:.1f} GB RAM.\n"
            "Syne needs at least 2 CPU cores and 2 GB RAM (4 GB recommended):\n"
            "memory runs on a local Ollama model.",
            title="Server too small",
            style="bold red",
        ))
        return

    # Pre-check: system dependencies (pip, venv)
    _ensure_system_deps()

    # Pre-check: Docker (install + start + determine sudo prefix)
    docker_prefix = _ensure_docker()

    # v1.24.07: a new Syne, or one moved from another server (its backup
    # holds every setting, so the questions below are skipped).
    console.print("[bold]Install type[/bold]")
    console.print("  1. New installation")
    console.print("  2. Restore from backup [dim](move Syne from another server)[/dim]")
    console.print()
    if click.prompt("Select", type=click.IntRange(1, 2), default=1) == 2:
        _init_restore(docker_prefix, sys_cpu, sys_ram_gb)
        return

    # Re-run on an existing install: say what changes before any question.
    reinstall = _existing_install(docker_prefix)
    if reinstall:
        console.print(Panel(
            "Syne is already installed here. Running init again replaces:\n"
            "chat provider, embedding, Telegram bot token, web search key,\n"
            "vision setting, agent name and motto.\n\n"
            "[bold]Kept: memories, chat history, users, all other settings.[/bold]\n"
            "Models added in /models stay; the new choice becomes active.\n"
            "An embedding with another vector size is refused while\n"
            "memories exist. Syne is restarted at the end.",
            title="Existing install",
            style="yellow",
        ))
        if not click.confirm("Continue?", default=False):
            console.print("[dim]Nothing changed.[/dim]")
            return

    # 1. Provider selection
    console.print("[bold]Step 1: Choose your chat AI provider[/bold]")
    console.print()
    # Google Gemini OAuth is not offered: Google has closed all OAuth access
    # paths for Gemini. Use the Gemini API key or Vertex AI options instead.
    console.print("  [bold cyan]OAuth (uses your existing subscription):[/bold cyan]")
    console.print("  1. ChatGPT / GPT")
    console.print("  2. Claude")
    console.print("  3. Grok [dim](SuperGrok / X Premium+)[/dim]")
    console.print()
    console.print("  [bold yellow]API Key (paid per token):[/bold yellow]")
    console.print("  4. Google Gemini")
    console.print("  5. Google Vertex AI")
    console.print("  6. OpenAI")
    console.print("  7. Anthropic Claude")
    console.print("  8. Together AI")
    console.print("  9. Groq")
    console.print()

    picked = click.prompt("Select provider", type=click.IntRange(1, 9))
    # v1.24.07: Grok added as option 3. The branches below keep their
    # earlier numbers; GROK is the new one.
    choice = {1: 1, 2: 2, 3: GROK, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8}[picked]

    provider_config = None  # Will be saved to DB after schema init
    codex_creds = None  # Only set for Codex OAuth provider

    if choice == 1:
        console.print("\n[bold green]✓ ChatGPT selected (Codex OAuth)[/bold green]")
        console.print("  [dim]Requires ChatGPT Plus/Pro/Team subscription.[/dim]")

        from syne.auth.codex_oauth import login_codex
        codex_creds = asyncio.run(login_codex())
        # Credentials saved to DB after schema init (Step 6)

        provider_config = {"driver": "codex", "model": "gpt-6.1-sol", "auth": "oauth"}

    elif choice == 2:
        console.print("\n[bold green]✓ Claude selected (OAuth)[/bold green]")
        console.print("  [dim]Requires claude.ai Pro/Max subscription.[/dim]")
        console.print()
        console.print("  [bold yellow]⚠️  WARNING: Using Claude OAuth in third-party applications[/bold yellow]")
        console.print("  [yellow]may violate Anthropic's Terms of Service. Your account could[/yellow]")
        console.print("  [yellow]be suspended or terminated. Proceed at your own risk.[/yellow]")
        console.print("  [dim]Alternative: use option 6 (Anthropic API key) for ToS-compliant access.[/dim]")
        console.print()
        confirm = input("  Continue with Claude OAuth? (y/N): ").strip().lower()
        if confirm != "y":
            console.print("  [dim]Cancelled. Re-run 'syne init' to choose a different provider.[/dim]")
            return

        from syne.auth.claude_oauth import login_claude
        claude_creds = asyncio.run(login_claude())

        provider_config = {
            "driver": "anthropic",
            "model": "claude-opus-5-5",
            "auth": "oauth",
            "_claude_creds": claude_creds.to_dict(),
        }

    elif choice == GROK:
        console.print("\n[bold green]✓ Grok selected (OAuth)[/bold green]")
        console.print("  [dim]Requires a SuperGrok or X Premium+ subscription.[/dim]")
        from syne.auth.xai_oauth import login_xai
        xai_creds = asyncio.run(login_xai())
        provider_config = {"driver": "xai", "model": "grok-4.6", "auth": "oauth", "_xai_creds": xai_creds}

    elif choice == 3:
        console.print("\n[bold green]✓ Google Gemini selected (API key)[/bold green]")
        console.print("  [dim]Get your key at aistudio.google.com/apikey.[/dim]")
        api_key = click.prompt("Google AI API key")
        provider_config = {"driver": "google_cca", "model": "gemini-3.8-flash", "auth": "api_key", "_api_key": api_key, "_credential_key": "credential.google_cca_api_key"}

    elif choice == 4:
        console.print("\n[bold green]✓ Google Vertex AI selected (API key)[/bold green]")
        console.print("  [dim]Get your key at console.cloud.google.com (APIs & Services > Credentials).[/dim]")
        api_key = click.prompt("Google Cloud API key")
        # Current Gemini models on Vertex are served from the global endpoint
        # only, which is addressed by project ID.
        console.print("  [dim]Your project ID is shown in the console's project picker (e.g. my-project-123456).[/dim]")
        project_id = click.prompt("Google Cloud project ID").strip()
        provider_config = {"driver": "vertex", "model": "gemini-3.8-flash", "auth": "api_key", "_api_key": api_key, "_credential_key": "credential.vertex_ai_api_key", "_project_id": project_id}

    elif choice == 5:
        console.print("\n[bold green]✓ OpenAI selected (API key)[/bold green]")
        api_key = click.prompt("OpenAI API key")
        provider_config = {"driver": "openai_compat", "model": "gpt-6-luna", "auth": "api_key", "_api_key": api_key, "_base_url": "https://api.openai.com/v1", "_credential_key": "credential.openai_api_key"}

    elif choice == 6:
        console.print("\n[bold green]✓ Anthropic Claude selected (API key)[/bold green]")
        api_key = click.prompt("Anthropic API key")
        provider_config = {"driver": "anthropic", "model": "claude-opus-5-5", "auth": "api_key", "_api_key": api_key}

    elif choice == 7:
        console.print("\n[bold green]✓ Together AI selected (API key)[/bold green]")
        api_key = click.prompt("Together API key")
        provider_config = {"driver": "openai_compat", "model": "moonshotai/Kimi-K3", "auth": "api_key", "_api_key": api_key, "_base_url": "https://api.together.xyz/v1", "_credential_key": "credential.together_api_key"}

    elif choice == 8:
        console.print("\n[bold green]✓ Groq selected (API key)[/bold green]")
        console.print("  [dim]Get your key at console.groq.com[/dim]")
        api_key = click.prompt("Groq API key")
        provider_config = {"driver": "openai_compat", "model": "llama-3.3-70b-versatile", "auth": "api_key", "_api_key": api_key, "_base_url": "https://api.groq.com/openai/v1", "_credential_key": "credential.groq_api_key"}

    # 2. Embedding (memory). v1.24.07: always local Ollama. Changing the
    # embedding later means re-embedding everything, so it is fixed here;
    # /embedding can still switch to a cloud model later.
    console.print("\n[bold]Step 2: Embedding model (for memory, local Ollama — free)[/bold]")
    console.print()
    console.print("  [bold yellow]Warning:[/bold yellow] Choose your embedding model for the long term.")
    console.print("  [dim]Switching later to a model with a different vector size is refused once memories exist.[/dim]")
    console.print()

    ollama_models = {
        1: ("qwen3-embedding:0.6b", 1024, "~700MB", 2, 2),
        2: ("qwen3-embedding:4b", 2560, "~2.5GB", 4, 8),
        3: ("qwen3-embedding:8b", 4096, "~4.7GB", 4, 16),
    }
    usable = [n for n, (_, _, _, cpu, ram) in ollama_models.items()
              if _fits(sys_cpu, sys_ram_gb, cpu, ram)]
    default_embed = max(usable)
    for n, (model_id, dims, size, cpu, ram) in ollama_models.items():
        tag = " [green](recommended)[/green]" if n == default_embed else ""
        if n in usable:
            console.print(f"  {n}. {model_id:<22} [dim]({dims}d, {size})  min {cpu} CPU, {ram}GB RAM[/dim]{tag}")
        else:
            console.print(f"  {n}. {model_id:<22} [red dim]\\[unavailable — need {cpu} CPU, {ram}GB RAM][/red dim]")
    console.print(f"  [dim]Your server: {sys_cpu} CPU, {sys_ram_gb:.0f}GB RAM[/dim]")
    console.print()
    while True:
        embed_choice = click.prompt("Select embedding model", type=click.IntRange(1, 3), default=default_embed)
        if embed_choice in usable:
            break
        _, _, _, cpu, ram = ollama_models[embed_choice]
        console.print(f"[red]Not available on this server — needs {cpu} CPU, {ram}GB RAM.[/red]")

    selected_embed_model, selected_embed_dims = ollama_models[embed_choice][:2]
    console.print(f"\n[bold green]✓ Embedding: {selected_embed_model} (local, free)[/bold green]")
    _ensure_ollama(embed_model=selected_embed_model)
    embedding_config = {
        "driver": "ollama",
        "model": selected_embed_model,
        "dimensions": selected_embed_dims,
        "_ollama": True,
    }

    # 3. Telegram bot
    console.print("\n[bold]Step 3: Telegram Bot[/bold]")
    console.print("  A Telegram bot is [bold]required[/bold] — it's how Syne talks to you.")
    console.print()
    console.print("  [bold cyan]How to create a bot (takes 1 minute):[/bold cyan]")
    console.print("  1. Open Telegram → search [bold]@BotFather[/bold] → tap Start")
    console.print("  2. Send [bold]/newbot[/bold]")
    console.print("  3. Choose a display name (e.g. \"My Syne\")")
    console.print("  4. Choose a username ending in 'bot' (e.g. \"my_syne_bot\")")
    console.print("  5. BotFather gives you a token like: [dim]1234567890:ABCdefGHIjklMNOpqrsTUVwxyz[/dim]")
    console.print()
    console.print("  [dim]Tip: Also send /setprivacy → Disable so the bot can read group messages.[/dim]")
    console.print()
    bot_username = ""
    while True:
        telegram_token = click.prompt("Paste your bot token here")
        telegram_token = telegram_token.strip()
        # Basic format validation: digits:alphanumeric
        if not (":" in telegram_token and len(telegram_token) > 20):
            console.print("  [red]That doesn't look like a valid bot token.[/red]")
            console.print("  [dim]Expected format: 1234567890:ABCdefGHIjklMNOpqrsTUVwxyz[/dim]")
            continue
        ok, info = _check_bot_token(telegram_token)
        if ok:
            bot_username = info
            console.print(f"  [green]✓ Bot found: @{bot_username}[/green]")
            break
        if ok is None:
            # Telegram unreachable: the token cannot be checked now.
            console.print(f"  [yellow]⚠ Could not reach Telegram to check the token ({info}).[/yellow]")
            if click.confirm("  Use this token anyway?", default=True):
                break
            continue
        console.print(f"  [red]Telegram rejected this token: {info}[/red]")
        console.print("  [dim]Copy it again from @BotFather (/mybots → your bot → API Token).[/dim]")

    # 3b. Web Search (optional)
    console.print("\n[bold]Step 3b: Web Search (optional)[/bold]")
    console.print("  Lets Syne search the web for you.")
    console.print()
    console.print("  1. Tavily [green](recommended — 1,000 free searches/month, no credit card)[/green]")
    console.print("  2. Brave Search [dim](paid)[/dim]")
    console.print("  3. Skip [dim](can be added later via /search)[/dim]")
    console.print()

    web_search_choice = click.prompt("Select web search provider", type=click.IntRange(1, 3), default=1)
    web_search_api_key = ""
    web_search_driver = ""

    if web_search_choice == 1:
        console.print()
        console.print("  [bold cyan]How to get a free Tavily API key:[/bold cyan]")
        console.print("  1. Go to [link]https://app.tavily.com[/link]")
        console.print("  2. Sign up (free, no credit card)")
        console.print("  3. Copy your API key (starts with tvly-)")
        console.print()
        web_search_api_key = click.prompt("Tavily API key", default="", show_default=False).strip()
        web_search_driver = "tavily"
        if web_search_api_key:
            console.print("[green]✓ Tavily API key saved[/green]")
        else:
            console.print("[dim]  Skipped — you can add a provider later via /search (Tavily, Brave, SerpApi, Exa AI).[/dim]")
    elif web_search_choice == 2:
        console.print()
        console.print("  [bold cyan]How to get a Brave Search API key:[/bold cyan]")
        console.print("  1. Go to [link]https://brave.com/search/api/[/link]")
        console.print("  2. Sign up and choose a plan")
        console.print("  3. Create an app → copy the API key")
        console.print()
        web_search_api_key = click.prompt("Brave Search API key", default="", show_default=False).strip()
        web_search_driver = "brave"
        if web_search_api_key:
            console.print("[green]✓ Brave Search API key saved[/green]")
        else:
            console.print("[dim]  Skipped — you can add a provider later via /search (Tavily, Brave, SerpApi, Exa AI).[/dim]")
    else:
        console.print("[dim]  Skipped — you can add a provider later via /search (Tavily, Brave, SerpApi, Exa AI).[/dim]")

    # 3c. Evaluator model (rule checker)
    # Auto-select evaluator model based on tier
    selected_eval_model = tier_eval or "qwen3:0.6b"
    selected_eval_size = tier_eval_size or "~400MB"
    can_run_ollama = True   # v1.24.07: Ollama is always installed (embedding)

    # The evaluator model powers the rule checker
    # (security.rule_checker_enabled, defaults ON in schema.sql). Pull it
    # whenever Ollama can run: without it the rule checker fails-open on
    # every turn (silent loss of enforcement).
    if can_run_ollama:
        console.print("\n[bold]Step 3c: Evaluator Model[/bold]")
        console.print(
            f"  Rule checker model: [bold]{selected_eval_model}[/bold] "
            f"({selected_eval_size}) via Ollama — no extra API costs."
        )
        _ensure_evaluator_model(eval_model=selected_eval_model)
        console.print("[green]✓ Evaluator model ready — powers the rule checker.[/green]")
    else:
        console.print(
            "[yellow]⚠️  Evaluator model NOT installed — Ollama isn't available on "
            "this server. The rule checker (security.rule_checker_enabled) will "
            "fail-open on every response with a warning tag prepended. Two ways "
            "to fix it later:\n"
            "  1. In Telegram, run /checker and pick 'Main LLM' — the checker "
            "will use the main model instead of Ollama (higher per-turn cost, "
            "but no Ollama required).\n"
            "  2. Set security.rule_checker_enabled=false to disable the "
            "checker entirely (loses enforcement).[/yellow]"
        )

    # 3d. Vision. v1.24.07: /vision takes any /models entry, and the chat
    # model itself means images go to it natively (no second call). That
    # is the default when the chosen chat model reads images.
    console.print("\n[bold]Step 3d: Image Analysis (Vision)[/bold]")
    console.print("  Choose how to read images sent to the bot.")
    console.print()

    native_vision = choice in (1, 2, GROK, 3, 4, 5, 6)   # ChatGPT, Claude, Grok, Gemini, Vertex, OpenAI, Anthropic
    # gemma3:4b needs about 4 GB of RAM on top of the embedding and
    # evaluator models, so it is offered only on servers that can run it.
    ollama_vision_ok = can_run_ollama and _fits(sys_cpu, sys_ram_gb, 2, 8)

    vision_options = []
    if native_vision:
        vision_options.append(("native", "Chat model [green](reads images itself — nothing to install)[/green]"))
    if ollama_vision_ok:
        vision_options.append(("ollama", "Ollama gemma3:4b [green](free, local, downloads ~3GB)[/green]"))
    vision_options.append(("skip", "Skip [dim](choose a model later via /vision)[/dim]"))

    for i, (_, label) in enumerate(vision_options, 1):
        console.print(f"  {i}. {label}")
    if not native_vision:
        console.print("  [dim]Your chat model does not read images; /vision can pick another model later.[/dim]")
    console.print()

    vision_choice = click.prompt("Select", type=click.IntRange(1, len(vision_options)), default=1)
    vision_provider = vision_options[vision_choice - 1][0]
    vision_config = None

    if vision_provider == "native":
        # Resolved to the active chat model's /models key when saving.
        vision_config = {"model_key": _CHAT_MODEL_KEY}
        console.print("[green]✓ Vision: the chat model reads images[/green]")
    elif vision_provider == "ollama":
        vision_model = "gemma3:4b"
        console.print(f"[dim]Downloading vision model {vision_model}...[/dim]")
        import shutil
        if shutil.which("ollama") and subprocess.run(["ollama", "pull", vision_model]).returncode == 0:
            console.print(f"[green]✓ Vision model {vision_model} ready[/green]")
            # Vision picks a /models entry, so register the Ollama model there.
            vision_config = {
                "model_key": "ollama-vision",
                "_ollama_entry": {
                    "key": "ollama-vision",
                    "label": f"Ollama {vision_model}",
                    "driver": "ollama",
                    "model_id": vision_model,
                    "auth": "none",
                    "base_url": "http://localhost:11434",
                },
            }
        else:
            # Not enabled half-configured: images would fail on every message.
            console.print(f"[yellow]⚠️ Could not download {vision_model} — vision left off. "
                          f"Run 'ollama pull {vision_model}' and pick it in /vision later.[/yellow]")
    else:
        console.print("[dim]  Vision: skipped (set it later via /vision)[/dim]")

    # 3e. Image generation. v1.24.07: ChatGPT and Grok make images through
    # their own OAuth (image_generation tool); Claude draws SVG, rendered
    # to PNG by headless Chromium. Other providers: left empty, chosen
    # later in /imagegen (the bot explains how when asked).
    imagegen_native = choice in (1, 2, GROK, 6)   # ChatGPT, Claude (OAuth/API key), Grok
    console.print("\n[bold]Step 3e: Image Generation[/bold]")
    if imagegen_native:
        if choice in (2, 6):
            console.print("  Claude draws images as SVG; Syne renders them to PNG (headless Chromium).")
            _ensure_svg_renderer()
        console.print("[green]✓ Image generation: the chat model makes images[/green]")
    else:
        if reinstall:
            console.print("  This chat model cannot make images; the current /imagegen setting is kept.")
        else:
            console.print("  [yellow]Image generation is not set up:[/yellow] this chat model cannot make images.")
            console.print("  [dim]Later: add an image model in /models, then pick it in /imagegen.[/dim]")

    # 4. Database (Docker only — no external DB option)
    console.print("\n[bold]Step 4: Database[/bold]")
    console.print("  Syne uses its own isolated PostgreSQL + pgvector container.")
    console.print("  [dim]This ensures your API keys, OAuth tokens, and memories stay private.[/dim]")
    console.print("  [dim]Docker is required — PostgreSQL is bundled, not optional.[/dim]")

    db_url = _prepare_database(docker_prefix)
    if not db_url:
        return

    # 6. Initialize schema + Agent identity
    console.print("\n[bold]Step 5: Initialize database & agent identity...[/bold]")
    schema_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "schema.sql")
    with open(schema_path) as f:
        schema = f.read()

    async def _init_schema():
        from syne.db.connection import init_db, close_db
        pool = await init_db(db_url)
        async with pool.acquire() as conn:
            await conn.execute(schema)
        await close_db()

    asyncio.run(_init_schema())
    console.print("[green]✓ Schema initialized[/green]")

    console.print()  # Agent identity (part of Step 5)
    name = click.prompt("Agent name", default="Syne")
    motto = click.prompt("Motto (optional)", default="I remember, therefore I am")

    has_owner = {"value": True}

    # Save identity + credentials to DB
    async def _save_identity():
        from syne.db.connection import init_db, close_db
        from syne.db.models import set_identity, set_config, get_config
        pool = await init_db(db_url)
        async with pool.acquire() as conn:
            has_owner["value"] = bool(await conn.fetchval(
                "SELECT count(*) FROM users WHERE access_level = 'owner'"))
        await set_identity("name", name)
        await set_identity("motto", motto)
        # Save Telegram token to DB if provided
        if telegram_token:
            from syne.db.credentials import set_telegram_bot_token
            await set_telegram_bot_token(telegram_token)
            console.print("[green]✓ Telegram bot token saved to database[/green]")
        # Save the web search key as the first /search provider (default)
        if web_search_api_key and web_search_driver:
            from syne.tools.web_search_providers import add_provider
            await add_provider(web_search_driver, web_search_api_key)
            console.print("[green]✓ Web search provider saved to database (manage via /search)[/green]")
        # Save Codex OAuth credentials to DB if collected
        if codex_creds:
            await set_config("credential.codex_access_token", codex_creds["access_token"])
            await set_config("credential.codex_refresh_token", codex_creds["refresh_token"])
            await set_config("credential.codex_expires_at", codex_creds["expires_at"])
            console.print("[green]✓ ChatGPT OAuth credentials saved to database[/green]")
        # Save Claude OAuth credentials to DB if collected
        if provider_config and provider_config.get("_claude_creds"):
            from syne.db.credentials import set_claude_oauth_credentials
            cdata = provider_config["_claude_creds"]
            await set_claude_oauth_credentials(
                access_token=cdata["access_token"],
                refresh_token=cdata["refresh_token"],
                expires_at=cdata["expires_at"],
                email=cdata.get("email"),
            )
            console.print(f"[green]✓ Claude OAuth credentials saved to database ({cdata.get('email', 'unknown')})[/green]")
        if provider_config and provider_config.get("_xai_creds"):
            from syne.auth.xai_oauth import save_tokens
            await save_tokens(provider_config["_xai_creds"])
            console.print("[green]✓ Grok OAuth credentials saved to database[/green]")
        # Save API key to DB if provided (not in .env!)
        if provider_config and provider_config.get("_api_key"):
            cred_key = provider_config.get("_credential_key", f"credential.{provider_config['driver']}_api_key")
            await set_config(cred_key, provider_config["_api_key"])
            console.print("[green]✓ API key saved to database[/green]")
        # Save provider config to DB
        if provider_config:
            # Strip internal _api_key before saving
            db_config = {k: v for k, v in provider_config.items() if not k.startswith("_")}
            await set_config("provider.primary", db_config)

            # Build model registry from selected provider
            driver = provider_config["driver"]
            auth = provider_config["auth"]
            model_id = provider_config["model"]
            models_registry = []

            # Gemini models current as of 2026-10 (Gemini API + Vertex docs):
            # 4 Argon is the flagship, 3.8 Flash is Google's pick for new
            # projects. Gemini 2.5 is limited to accounts that used it before.
            gemini_models = [
                ("gemini-flash", "Gemini 3.8 Flash", "gemini-3.8-flash"),
                ("gemini-argon", "Gemini 4 Argon", "gemini-4-argon"),
            ]
            if driver == "vertex":
                cred_key = provider_config.get("_credential_key", "credential.vertex_ai_api_key")
                # Both models are served from the global endpoint only
                # (no single-region endpoint), which needs the project ID.
                base_entry = {"driver": "vertex", "auth": "api_key", "credential_key": cred_key, "context_window": 1048576,
                              "region": "global", "project_id": provider_config.get("_project_id", "")}
                models_registry = [{**base_entry, "key": k, "label": label, "model_id": mid} for k, label, mid in gemini_models]
                active_key = next(k for k, _, mid in gemini_models if mid == model_id)
            elif driver == "google_cca":
                # API key only — Google has closed all OAuth access for Gemini.
                cred_key = provider_config.get("_credential_key", "credential.google_cca_api_key")
                base_entry = {"driver": "google_cca", "auth": "api_key", "credential_key": cred_key, "context_window": 1048576}
                models_registry = [{**base_entry, "key": k, "label": label, "model_id": mid} for k, label, mid in gemini_models]
                active_key = next(k for k, _, mid in gemini_models if mid == model_id)
            elif driver == "codex":
                # Models offered for Codex with ChatGPT sign-in (2026-10).
                # Sol needs a paid plan; Luna also works on Free/Go.
                base_entry = {"driver": "codex", "auth": "oauth", "context_window": 1050000}
                models_registry = [
                    {**base_entry, "key": "gpt-6.1-sol", "label": "GPT-6.1 Sol", "model_id": "gpt-6.1-sol"},
                    {**base_entry, "key": "gpt-6-astra", "label": "GPT-6 Astra", "model_id": "gpt-6-astra"},
                    {**base_entry, "key": "gpt-6.1-terra", "label": "GPT-6.1 Terra", "model_id": "gpt-6.1-terra"},
                    {**base_entry, "key": "gpt-6-luna", "label": "GPT-6 Luna", "model_id": "gpt-6-luna"},
                ]
                active_key = model_id
            elif driver == "xai":
                # Same entries and context window as /models → xAI Grok (OAuth).
                base_entry = {"driver": "xai", "auth": "oauth", "context_window": 500000}
                models_registry = [
                    {**base_entry, "key": "grok-4.6", "label": "Grok 4.6", "model_id": "grok-4.6"},
                    {**base_entry, "key": "grok-4.7", "label": "Grok 4.7", "model_id": "grok-4.7"},
                ]
                active_key = model_id
            elif driver == "anthropic":
                base_entry = {"driver": "anthropic", "auth": auth, "context_window": 1000000}
                models_registry = [
                    {**base_entry, "key": "claude-opus", "label": "Claude Opus 5.5", "model_id": "claude-opus-5-5"},
                    {**base_entry, "key": "claude-sonnet", "label": "Claude Sonnet 5.5", "model_id": "claude-sonnet-5-5"},
                    {**base_entry, "key": "claude-haiku", "label": "Claude Haiku 5.5", "model_id": "claude-haiku-5-5"},
                ]
                active_key = next(m["key"] for m in models_registry if m["model_id"] == model_id)
            elif driver == "openai_compat":
                active_key = model_id.split("/")[-1].replace(".", "-")
                base_url = provider_config.get("_base_url", "https://api.openai.com/v1")
                # Same credential keys as /models (one per provider).
                cred_key = provider_config.get("_credential_key", "credential.openai_api_key")
                models_registry = [
                    {"key": active_key, "label": model_id, "driver": "openai_compat", "model_id": model_id, "auth": auth, "base_url": base_url, "credential_key": cred_key},
                ]
            else:
                active_key = model_id
                models_registry = [
                    {"key": active_key, "label": model_id, "driver": driver, "model_id": model_id, "auth": auth},
                ]

            # Re-run: models added in /models stay; the wizard's entries
            # replace those with the same key.
            _old = await get_config("provider.models", []) or []
            _new_keys = {m["key"] for m in models_registry}
            models_registry += [m for m in _old if isinstance(m, dict) and m.get("key") not in _new_keys]
            await set_config("provider.models", models_registry)
            await set_config("provider.active_model", active_key)
            await set_config("provider.chat_model", model_id)
            console.print("[green]✓ Provider config saved to database[/green]")
        # Save embedding config to DB
        embed_cfg = embedding_config
        if embed_cfg:
            _other = await _vectors_of_other_size(pool, embed_cfg["dimensions"])
            if _other:
                console.print(
                    f"[yellow]⚠️ Embedding not changed: {_other} stored vectors have another size than "
                    f"{embed_cfg['model']} ({embed_cfg['dimensions']}). The current "
                    "embedding is kept; /embedding explains the options.[/yellow]")
                embed_cfg = None
        if embed_cfg:
            await set_config("provider.embedding_model", embed_cfg["model"])
            await set_config("provider.embedding_dimensions", embed_cfg["dimensions"])
            await set_config("provider.embedding_driver", embed_cfg["driver"])
            # Save embedding API key (not needed for Ollama)
            if embed_cfg.get("_api_key"):
                cred_key = embed_cfg["_credential_key"]
                await set_config(cred_key, embed_cfg["_api_key"])

            # Build and save embedding model registry entry
            driver = embed_cfg["driver"]
            if driver == "ollama":
                # Build registry key from model name (e.g. "qwen3-embedding:4b" → "ollama-qwen3-4b")
                model_id = embed_cfg["model"]
                ollama_key_map = {
                    "qwen3-embedding:0.6b": "ollama-qwen3",
                    "qwen3-embedding:4b": "ollama-qwen3-4b",
                    "qwen3-embedding:8b": "ollama-qwen3-8b",
                }
                active_key = ollama_key_map.get(model_id, "ollama-qwen3")
                embed_entry = {
                    "key": active_key,
                    "label": f"Ollama — {model_id} (local, FREE)",
                    "driver": "ollama",
                    "model_id": model_id,
                    "auth": "none",
                    "base_url": "http://localhost:11434",
                    "dimensions": embed_cfg["dimensions"],
                    "cost": "FREE (local CPU)",
                }
            # Keep the other entries (schema seed, /embedding additions) so
            # /embedding still offers them; the chosen one replaces its key.
            _old_embeds = await get_config("provider.embedding_models", []) or []
            await set_config("provider.embedding_models", [embed_entry] + [
                m for m in _old_embeds if isinstance(m, dict) and m.get("key") != embed_entry["key"]])
            await set_config("provider.active_embedding", active_key)
            console.print("[green]✓ Embedding config saved to database[/green]")
        # The evaluator model powers the rule checker, so point the
        # config at the model that was actually pulled (same writes as
        # /evaluator).
        if can_run_ollama:
            eval_models = await get_config("memory.evaluator_models", []) or []
            eval_entry = next((m for m in eval_models if m.get("model_id") == selected_eval_model), None)
            if eval_entry:
                await set_config("memory.active_evaluator", eval_entry["key"])
            await set_config("memory.evaluator_driver", "ollama")
            await set_config("memory.evaluator_model", selected_eval_model)
        # Save vision/image_analysis config
        if vision_config:
            import json as _json
            _ollama_entry = vision_config.pop("_ollama_entry", None)
            if vision_config.get("model_key") == _CHAT_MODEL_KEY:
                vision_config["model_key"] = await get_config("provider.active_model", "")
            if _ollama_entry:
                _models = await get_config("provider.models", []) or []
                if not any(m.get("key") == _ollama_entry["key"] for m in _models):
                    _models.append(_ollama_entry)
                    await set_config("provider.models", _models)
            async with pool.acquire() as conn:
                await conn.execute(
                    "UPDATE abilities SET config = $1, enabled = true WHERE name = 'image_analysis'",
                    _json.dumps(vision_config),
                )
            console.print("[green]✓ Image analysis ability enabled and configured[/green]")
        if imagegen_native:
            import json as _json
            _key = await get_config("provider.active_model", "")
            async with pool.acquire() as conn:
                await conn.execute(
                    "UPDATE abilities SET config = $1, enabled = true WHERE name = 'image_gen'",
                    _json.dumps({"model_key": _key}),
                )
            console.print(f"[green]✓ Image generation enabled with {_key}[/green]")
        await close_db()

    asyncio.run(_save_identity())

    console.print()
    console.print(Panel(
        f"[bold]{name}[/bold]\n[italic]{motto}[/italic]",
        title="Your Agent",
        style="green",
    ))

    # 7. Install bundled ability deps (PDF, Office) into venv
    console.print("\n[bold]Installing ability dependencies...[/bold]")
    syne_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    _ensure_ability_pip_deps(syne_dir)

    # 8. Setup systemd service + start
    console.print("\n[bold]Setting up systemd service...[/bold]")
    _setup_service()

    # 8. Create symlink so `syne` works globally without activating venv
    _create_symlink()

    # 9. Setup weekly update check
    _setup_update_check()

    # Check if service actually started OK
    time.sleep(3)
    _svc_check = subprocess.run(
        ["systemctl", "--user", "is-active", "syne"],
        capture_output=True, text=True,
    )
    _svc_ok = _svc_check.stdout.strip() == "active"

    docker_group_added = os.environ.get("_SYNE_DOCKER_GROUP_ADDED") == "1"

    if _svc_ok:
        console.print("\n[bold green]Setup complete! Syne is running.[/bold green]")
        if docker_group_added:
            console.print()
            console.print(Panel(
                "[bold]Docker group was just added to your user.[/bold]\n"
                "Service works now via workaround, but for reliability:\n\n"
                "  [bold]1.[/bold] Log out (exit SSH / close terminal)\n"
                "  [bold]2.[/bold] Log back in\n"
                "  [bold]3.[/bold] [bold]syne restart[/bold]",
                title="ACTION REQUIRED",
                style="bold yellow",
            ))
    else:
        if docker_group_added:
            console.print("\n[bold yellow]Setup complete, but the service needs a session restart.[/bold yellow]")
            console.print()
            console.print(Panel(
                "[bold]Docker group was just added to your user.[/bold]\n"
                "The systemd service can't access Docker until you log out and back in.\n\n"
                "  [bold]1.[/bold] Log out (exit SSH / close terminal)\n"
                "  [bold]2.[/bold] Log back in\n"
                "  [bold]3.[/bold] [bold]syne restart[/bold]",
                title="ACTION REQUIRED",
                style="bold red",
            ))
        else:
            _journal = subprocess.run(
                ["journalctl", "--user", "-u", "syne", "-n", "10", "--no-pager", "-o", "cat"],
                capture_output=True, text=True,
            )
            _jout = (_journal.stdout or "").lower()
            _is_docker_perm = ("permission denied" in _jout or "connect: no such file" in _jout) and "docker" in _jout

            if _is_docker_perm:
                console.print("\n[bold yellow]Setup complete, but the service can't access Docker.[/bold yellow]")
                console.print()
                console.print(Panel(
                    "Try logging out and back in, then:\n\n"
                    "  [bold]syne restart[/bold]",
                    title="ACTION REQUIRED",
                    style="bold yellow",
                ))
            else:
                console.print("\n[bold yellow]Setup complete, but the service failed to start.[/bold yellow]")
                console.print("[dim]Check logs: journalctl --user -u syne -n 20 --no-pager[/dim]")
                console.print()

    # What reads and makes images, so the owner knows what works.
    _vis = {"native": "the chat model", "ollama": "Ollama gemma3:4b"}.get(vision_provider) if vision_config else None
    console.print()
    console.print(f"  Vision (reading images): [bold]{_vis}[/bold]" if _vis
                  else "  Vision (reading images): [yellow]not set — pick a model in /vision[/yellow]")
    if imagegen_native:
        console.print("  Image generation: [bold]the chat model[/bold]"
                      + (" (SVG drawings)" if choice in (2, 6) else ""))
    elif not reinstall:
        console.print("  Image generation: [yellow]not set — add an image model in /models, then /imagegen[/yellow]")

    if not has_owner["value"]:
        # The first person to DM the bot becomes its owner (users.access_level).
        _bot = f"@{bot_username}" if bot_username else "your bot"
        _link = f"\n  https://t.me/{bot_username}" if bot_username else ""
        console.print()
        console.print(Panel(
            f"Open Telegram and send a message to [bold]{_bot}[/bold] now.{_link}\n\n"
            "The first person who messages the bot becomes its [bold]owner[/bold] —\n"
            "full control over Syne, its memory and this server's shell.\n"
            "Do it before anyone else finds the bot.",
            title="DO THIS NOW",
            style="bold red",
        ))

    console.print()
    console.print("[dim]Run [bold]syne --help[/bold] to see all available commands.[/dim]")
    console.print()


def _init_node():
    """Initialize Syne as a remote node — pair with a server."""
    console.print("\n[bold]Remote Node Setup[/bold]")
    console.print("  Connect this machine to your Syne server.")
    console.print("  You need a pairing token from the server (run [bold]syne gateway token[/bold] there).")
    console.print()

    from ..node.client import load_node_config, pair_with_server

    existing = load_node_config()
    if existing:
        console.print(f"[yellow]Already paired as '{existing.get('display_name', '?')}'[/yellow]")
        console.print(f"  Gateway: {existing.get('gateway', '?')}")
        if not click.confirm("Re-pair with a different server?", default=False):
            console.print()
            console.print("[dim]Run [bold]syne node cli[/bold] to start chatting.[/dim]")
            return

    gateway_url = click.prompt("Gateway URL (e.g. wss://syne.example.com:8443)")
    pairing_token = click.prompt("Pairing token")

    # Normalize URL
    if not gateway_url.startswith("ws"):
        gateway_url = f"wss://{gateway_url}"

    console.print(f"\n[dim]Connecting to {gateway_url}...[/dim]")

    try:
        config = asyncio.run(pair_with_server(gateway_url, pairing_token))
        console.print(f"\n[green]Paired successfully![/green]")
        console.print(f"  Node ID: {config['node_id']}")
        console.print(f"  Name: {config['display_name']}")
        console.print("  Access: public — the owner sets owner / family in Telegram: /nodes → this node")
        console.print()
        console.print(Panel(
            "Run [bold]syne node cli[/bold] to start chatting with your Syne server.",
            style="green",
        ))
    except ConnectionError as e:
        console.print(f"\n[red]Pairing failed: {e}[/red]")
        console.print("[dim]Check that the gateway is running and the token hasn't expired.[/dim]")
    except Exception as e:
        console.print(f"\n[red]Pairing failed: {e}[/red]")
        console.print("[dim]Check that the gateway is running and the token hasn't expired.[/dim]")
