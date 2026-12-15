"""CLI commands for Syne remote node and gateway management."""

import asyncio
import os
import click

from . import cli
from .shared import console


# ── Node commands (run on remote machine) ──

@cli.group()
def node():
    """Remote node commands (for connecting to a Syne server)."""
    pass


@node.command(name="init")
def node_init():
    """Connect this machine to a Syne server as a remote node."""
    asyncio.run(_node_init_async())


async def _node_init_async():
    from ..node.client import load_node_config, setup_with_token

    # The node token works like an API key (v1.24.30): it can be shown again
    # in /nodes and used on several machines. An old setup is replaced only
    # once the new token is accepted, so a wrong token or address leaves it
    # working.
    existing = load_node_config()
    if existing:
        console.print(f"[yellow]This machine is set up as '{existing.get('display_name', '?')}' "
                      f"with {existing.get('gateway', '?')}.[/yellow]")
        console.print("[yellow]That setup is replaced when the new token is accepted.[/yellow]")
        console.print("[dim]Updating this node instead? Cancel (Ctrl+C) and run: syne update[/dim]\n")

    console.print("[bold]Remote Node Setup[/bold]")
    console.print("[dim]Connect this machine to your Syne server. You need:[/dim]")
    console.print("[dim]  • the node token: Telegram /nodes → a node → Show token (or New node),[/dim]")
    console.print("[dim]    or on the server: syne gateway token <name>. One token works on several machines.[/dim]")
    console.print("[dim]  • the gateway address, one of:[/dim]")
    console.print("[dim]      wss://syne.example.com        Cloudflare Tunnel (recommended)[/dim]")
    console.print("[dim]      wss://syne.example.com:8443   domain proxied by Cloudflare (gateway.port 8443)[/dim]")
    console.print("[dim]      ws://<server-ip>:8765         private network / VPN (not encrypted)[/dim]\n")
    gateway_url = click.prompt("Gateway URL")
    token = click.prompt("Node token").strip()

    gateway_url = _normalize_gateway_url(gateway_url)

    if gateway_url.startswith("ws://"):
        console.print("[yellow]WARNING: ws:// is not encrypted: the token, the commands and the files[/yellow]")
        console.print("[yellow]this node handles can be read on the way. Fine on a private network or VPN;[/yellow]")
        console.print("[yellow]over the internet use wss:// (e.g. a Cloudflare Tunnel).[/yellow]")
        if not click.confirm("Continue anyway?", default=False):
            return

    console.print(f"\n[dim]Connecting to {gateway_url}...[/dim]")

    try:
        config = await setup_with_token(gateway_url, token)
        console.print(f"\n[green]Connected![/green]")
        console.print(f"  Node ID: {config['node_id']}")
        console.print(f"  Name: {config['display_name']}")
        console.print("  Access: public — the owner sets owner / family in Telegram: /nodes → this node")

        # Set up and start the background daemon service
        console.print("\n[bold]Setting up background service...[/bold]")
        from .helpers import _setup_node_service
        _setup_node_service()

        console.print(f"\nThe node daemon is running in the background.")
        console.print(f"You can also use [bold]syne node cli[/bold] for interactive chat.")
    except Exception as e:
        console.print(f"\n[red]Connection failed: {e}[/red]")
        for line in _pairing_hints(gateway_url, e):
            console.print(f"[dim]{line}[/dim]")


def _normalize_gateway_url(url: str) -> str:
    """Add wss:// to an address typed without a scheme (v1.24.36: a host
    that merely starts with "ws", like ws.example.com, gets it too);
    https:// becomes wss:// and http:// becomes ws:// (v1.24.37)."""
    url = (url or "").strip()
    if "://" in url:
        scheme, rest = url.split("://", 1)
        scheme = scheme.lower()
        # Copied from a browser (v1.24.37): https -> wss, http -> ws.
        scheme = {"https": "wss", "http": "ws"}.get(scheme, scheme)
        if scheme in ("ws", "wss"):
            return f"{scheme}://{rest}"
    return f"wss://{url}"


@node.command(name="token")
def node_token():
    """Replace this machine's node token (after New token in /nodes).

    Asks for the gateway address (the current one is the default: Enter
    keeps it) and the token, checks them with the server, saves them and
    restarts the node daemon. A rejected token leaves the old setup as it was.
    """
    from ..node.client import load_node_config, setup_with_token

    cfg = load_node_config()
    if not cfg:
        console.print("[red]This machine is not set up as a node yet. Run: syne node init[/red]")
        return
    console.print(f"Node '{cfg.get('display_name', '?')}'")
    url = click.prompt("Gateway URL", default=cfg.get("gateway", "") or None).strip()
    url = _normalize_gateway_url(url)
    if url.startswith("ws://") and url != cfg.get("gateway"):
        console.print("[yellow]WARNING: ws:// is not encrypted: the token, the commands and the files[/yellow]")
        console.print("[yellow]this node handles can be read on the way. Fine on a private network or VPN.[/yellow]")
        if not click.confirm("Continue anyway?", default=False):
            return
    token = click.prompt("New node token").strip()
    console.print(f"[dim]Checking the token with {url}...[/dim]")
    try:
        new = asyncio.run(setup_with_token(url, token))
    except Exception as e:
        console.print(f"[red]Token not changed: {e}[/red]")
        for line in _pairing_hints(url, e):
            console.print(f"[dim]{line}[/dim]")
        return
    console.print(f"[green]✓ Token saved[/green] (node '{new.get('display_name') or '?'}')")
    import subprocess as sp
    if sp.run(["systemctl", "--user", "is-enabled", "syne-node"], capture_output=True).returncode == 0:
        r = sp.run(["systemctl", "--user", "restart", "syne-node"], capture_output=True, text=True)
        if r.returncode == 0:
            console.print("[green]✓ Node daemon restarted with the new token[/green]")
        else:
            console.print(f"[yellow]⚠️ Restart failed: {r.stderr.strip()} — run: syne node restart[/yellow]")
    else:
        console.print("[dim]No node service installed; start it with: syne node start[/dim]")


def _pairing_hints(gateway_url: str, err: Exception) -> list[str]:
    """What to check after a failed setup, for the address actually used
    (v1.24.28: a Cloudflare Tunnel user was told to use ws:// and open 8765)."""
    from urllib.parse import urlparse

    msg = str(err)
    # The gateway answered: the connection is fine, the token is not.
    if msg.startswith(("Token rejected:", "Unexpected response")):
        return ["The server answered, so the address works. Check the token in Telegram "
                "/nodes → the node → Show token, and that the node is not revoked."]
    u = urlparse(gateway_url)
    hints = []
    if "timed out" in msg.lower():
        hints.append("The connection timed out. A slow or flaky DNS / network on this machine "
                     "is a common cause: try again.")
    hints.append("Check that Syne is running on the server (syne status).")
    if u.scheme == "wss" and u.port in (None, 443):
        hints.append("Cloudflare Tunnel: the tunnel's public hostname must point to http://localhost:8765 "
                     "(https://localhost:8765 with No TLS Verify when the server has a certificate file), "
                     "and cloudflared must be running on the server.")
    elif u.scheme == "wss":
        hints.append(f"wss:// on port {u.port}: the server needs a certificate this machine trusts "
                     "(a domain proxied by Cloudflare: Origin Certificate and gateway.port set to a Cloudflare "
                     "port such as 8443; or your own certificate in ~/.syne/gateway-cert.pem). "
                     "The port must be open on the server's firewall.")
    else:
        hints.append(f"ws:// on port {u.port or 80}: the port must be open on the server's firewall, "
                     "gateway.host must not be 127.0.0.1, and the server must have no certificate file "
                     "(with one, the gateway only speaks wss://).")
    return hints


@node.command(name="cli")
@click.option("--debug", is_flag=True, help="Enable debug logging")
def node_cli(debug):
    """Start interactive CLI connected to the Syne server.

    This is an alias for 'syne cli' in remote mode.
    """
    from ..node.client import NodeClient, load_node_config

    config = load_node_config()
    if not config:
        console.print("[red]Node not configured. Run 'syne node init' first.[/red]")
        return

    from ..channels.cli_channel import run_cli
    client = NodeClient(config)
    asyncio.run(run_cli(debug=debug, node_client=client))


@node.command(name="run")
def node_run():
    """Run the node daemon (maintains persistent gateway connection).

    This is the long-running process that keeps the node connected to the
    gateway so it can receive remote commands from Telegram. Normally managed
    by the syne-node systemd service — you don't need to run this manually.
    """
    asyncio.run(_node_run_async())


async def _node_run_async():
    import signal

    from ..node.client import NodeClient, load_node_config
    from ..node.executor import execute_tool

    config = load_node_config()
    if not config:
        console.print("[red]Node not configured. Run 'syne node init' first.[/red]")
        return

    client = NodeClient(config)

    # Wire up tool executor
    client._on_tool_request = execute_tool

    # Graceful shutdown
    shutdown = asyncio.Event()

    def _signal_handler():
        shutdown.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, _signal_handler)

    console.print(f"[bold]Syne Node Daemon[/bold]")
    console.print(f"  Node: {config.get('display_name', '?')}")
    console.print(f"  Gateway: {config.get('gateway', '?')}")

    retry_delay = 5
    max_retry_delay = 60

    while not shutdown.is_set():
        try:
            console.print(f"[dim]Connecting to gateway...[/dim]")
            await client.connect()
            console.print(f"[green]Connected to gateway[/green]")
            retry_delay = 5  # Reset on successful connect

            # Listen until disconnected or shutdown
            listen_task = asyncio.create_task(client.listen())
            shutdown_task = asyncio.create_task(shutdown.wait())

            done, pending = await asyncio.wait(
                [listen_task, shutdown_task],
                return_when=asyncio.FIRST_COMPLETED,
            )

            for task in pending:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

            if shutdown.is_set():
                break

            console.print("[yellow]Disconnected from gateway[/yellow]")

        except ConnectionError as e:
            console.print(f"[yellow]Connection failed: {e}[/yellow]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")

        if not shutdown.is_set():
            console.print(f"[dim]Reconnecting in {retry_delay}s...[/dim]")
            try:
                await asyncio.wait_for(shutdown.wait(), timeout=retry_delay)
            except asyncio.TimeoutError:
                pass
            retry_delay = min(retry_delay * 2, max_retry_delay)

    # Clean disconnect
    try:
        await client.disconnect()
    except Exception:
        pass
    console.print("[dim]Node daemon stopped.[/dim]")


@node.command(name="status")
def node_status():
    """Show node connection status."""
    import subprocess as sp
    from ..node.client import load_node_config

    config = load_node_config()
    if not config:
        console.print("[dim]Not configured as a remote node.[/dim]")
        return

    console.print(f"[bold]Node Status[/bold]")
    console.print(f"  Node ID: {config.get('node_id', '?')}")
    console.print(f"  Display name: {config.get('display_name', '?')}")
    console.print(f"  Gateway: {config.get('gateway', '?')}")

    # Check systemd service status
    result = sp.run(
        ["systemctl", "--user", "is-active", "syne-node"],
        capture_output=True, text=True,
    )
    service_status = result.stdout.strip()
    if service_status == "active":
        console.print(f"  Service: [green]running[/green]")
    elif service_status == "inactive":
        console.print(f"  Service: [yellow]stopped[/yellow]")
    else:
        console.print(f"  Service: [dim]{service_status or 'not installed'}[/dim]")


@node.command(name="unpair")
@click.option("--yes", is_flag=True, help="Do not ask for confirmation.")
def node_unpair(yes):
    """Remove this machine's node setup: stop and disable the node service and
    delete ~/.syne/node.json. The node and its token stay on the server."""
    import subprocess as sp
    from ..node.client import load_node_config, NODE_CONFIG_PATH

    cfg = load_node_config()
    if not cfg:
        console.print("[dim]This machine is not paired.[/dim]")
        return
    console.print(f"Paired as '{cfg.get('display_name', '?')}' with {cfg.get('gateway', '?')}.")
    if not yes and not click.confirm("Remove this pairing?", default=False):
        return
    sp.run(["systemctl", "--user", "stop", "syne-node"], capture_output=True)
    sp.run(["systemctl", "--user", "disable", "syne-node"], capture_output=True)
    os.remove(NODE_CONFIG_PATH)
    console.print("[green]Pairing removed; node service stopped and disabled.[/green]")
    console.print(f"[dim]The node and its token stay on the server: revoke or delete "
                  f"'{cfg.get('node_id', '?')}' in /nodes if no machine uses it any more.[/dim]")


@node.command(name="stop")
def node_stop():
    """Stop the node daemon service."""
    import subprocess as sp

    result = sp.run(
        ["systemctl", "--user", "stop", "syne-node"],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        console.print("[green]Node daemon stopped.[/green]")
    else:
        console.print(f"[red]Failed to stop: {result.stderr.strip()}[/red]")


@node.command(name="start")
def node_start():
    """Start the node daemon service (auto-setup if not installed yet)."""
    import subprocess as sp
    from pathlib import Path

    from ..node.client import load_node_config
    config = load_node_config()
    if not config:
        console.print("[red]Node not configured. Run 'syne node init' first.[/red]")
        return

    # Auto-setup service if not installed yet
    service_file = Path.home() / ".config" / "systemd" / "user" / "syne-node.service"
    if not service_file.exists():
        console.print("[dim]Service not installed yet, setting up...[/dim]")
        from .helpers import _setup_node_service
        _setup_node_service()
        return

    result = sp.run(
        ["systemctl", "--user", "start", "syne-node"],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        console.print("[green]Node daemon started.[/green]")
    else:
        console.print(f"[red]Failed to start: {result.stderr.strip()}[/red]")
        console.print("[dim]Try: systemctl --user status syne-node[/dim]")


@node.command(name="restart")
def node_restart():
    """Restart the node daemon service."""
    import subprocess as sp
    from pathlib import Path

    from ..node.client import load_node_config
    config = load_node_config()
    if not config:
        console.print("[red]Node not configured. Run 'syne node init' first.[/red]")
        return

    # Auto-setup service if not installed yet
    service_file = Path.home() / ".config" / "systemd" / "user" / "syne-node.service"
    if not service_file.exists():
        console.print("[dim]Service not installed yet, setting up...[/dim]")
        from .helpers import _setup_node_service
        _setup_node_service()
        return

    result = sp.run(
        ["systemctl", "--user", "restart", "syne-node"],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        console.print("[green]Node daemon restarted.[/green]")
    else:
        console.print(f"[red]Failed to restart: {result.stderr.strip()}[/red]")
        console.print("[dim]Try: systemctl --user status syne-node[/dim]")


# ── Gateway commands (run on server) ──

@cli.group()
def gateway():
    """Gateway management (for the Syne server)."""
    pass


async def _with_db(fn):
    from ..db.connection import init_db, close_db
    from ..gateway.auth import ensure_paired_nodes_table
    from .shared import _get_db_url
    await init_db(_get_db_url())
    try:
        await ensure_paired_nodes_table()
        return await fn()
    finally:
        await close_db()


@gateway.command(name="token")
@click.argument("name")
def gateway_token(name):
    """Create a node and print its token.

    NAME is the alias for the node (e.g. 'mypc', 'laptop'). The token works
    like an API key: it can be shown again (syne gateway show) and used on
    several machines.
    """
    async def run():
        from ..gateway.auth import create_node
        try:
            rec = await create_node(name)
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            return
        console.print(f"\n[bold]Node '{rec['display_name']}'[/bold] ({rec['node_id']})\n")
        console.print(f"  Token: [bold green]{rec['token']}[/bold green]\n")
        console.print("[dim]Enter it with 'syne node init' on the remote machine (several machines may share it);[/dim]")
        console.print("[dim]a machine already set up only needs: syne node token[/dim]")
    asyncio.run(_with_db(run))


@gateway.command(name="show")
@click.argument("node_id")
def gateway_show(node_id):
    """Show a node's token again."""
    async def run():
        from ..gateway.auth import get_node_token
        token = await get_node_token(node_id)
        if token:
            console.print(token)
        else:
            console.print(f"[red]Node '{node_id}' not found or it has no token "
                          "(created before v1.24.30): make a new one in /nodes.[/red]")
    asyncio.run(_with_db(run))


@gateway.command(name="list")
def gateway_list():
    """List all nodes, active and revoked."""
    async def run():
        from ..gateway.auth import list_nodes
        nodes = await list_nodes()
        if not nodes:
            console.print("[dim]No nodes.[/dim]")
            return
        console.print(f"[bold]Nodes ({len(nodes)})[/bold]\n")
        for n in nodes:
            status = "[green]active[/green]" if n["active"] else "[red]revoked[/red]"
            last_seen = n["last_seen"].strftime("%Y-%m-%d %H:%M") if n["last_seen"] else "never"
            console.print(
                f"  {n['display_name']:20s}  {status}  "
                f"  last seen: {last_seen}  "
                f"  id: {n['node_id']}"
            )
    asyncio.run(_with_db(run))


@gateway.command(name="revoke")
@click.argument("node_id")
def gateway_revoke(node_id):
    """Revoke a node: its token stops working. It stays listed and can be activated again."""
    async def run():
        from ..gateway.auth import revoke_node
        if await revoke_node(node_id):
            console.print(f"[green]Node '{node_id}' revoked.[/green]")
        else:
            console.print(f"[red]Node '{node_id}' not found.[/red]")
    asyncio.run(_with_db(run))


@gateway.command(name="activate")
@click.argument("node_id")
def gateway_activate(node_id):
    """Activate a revoked node again (same token)."""
    async def run():
        from ..gateway.auth import activate_node
        if await activate_node(node_id):
            console.print(f"[green]Node '{node_id}' active.[/green]")
        else:
            console.print(f"[red]Node '{node_id}' not found.[/red]")
    asyncio.run(_with_db(run))


@gateway.command(name="delete")
@click.argument("node_id")
@click.option("--yes", is_flag=True, help="Do not ask for confirmation.")
def gateway_delete(node_id, yes):
    """Delete a node for good, with its sessions, messages and memories."""
    if not yes and not click.confirm(f"Delete '{node_id}' and all its chats and memories?", default=False):
        return

    async def run():
        from ..gateway.auth import delete_node
        if await delete_node(node_id):
            console.print(f"[green]Node '{node_id}' deleted.[/green]")
        else:
            console.print(f"[red]Node '{node_id}' not found.[/red]")
    asyncio.run(_with_db(run))
