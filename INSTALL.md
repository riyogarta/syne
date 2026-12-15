# Syne — Installation Guide

## Requirements

- Linux: Ubuntu 24.04+ or Debian 12+ (Windows through WSL2 also works)
- A user with `sudo` (Docker, Ollama and a few system packages are installed for you)
- Python 3.11 or newer (3.11 to 3.14 are tested); the installer installs it when the system has none
- A Telegram bot token from [@BotFather](https://t.me/BotFather)
- At least 2 CPU cores and 2 GB RAM (4 GB recommended); memory runs on a local model, so smaller servers are refused
- A chat model: a ChatGPT, Claude or Grok subscription (OAuth), or an API key (Gemini, Vertex AI, OpenAI, Anthropic, Together AI, Groq)

Docker, PostgreSQL + pgvector and Ollama do not need to be installed beforehand.

## Install

```bash
curl -fsSL https://syne.codes/install.sh | bash
```

Or read the installer first:

```bash
git clone https://github.com/riyogarta/syne.git
cd syne
bash install.sh
```

Run it as your normal user, not as root.

### What install.sh does

1. Asks how this machine is used: `1` New server, `2` Restore a server from backup (see [Moving Syne to another server](#moving-syne-to-another-server)) or `3` Remote node (see [Remote node](#remote-node)).
   For a server (new or restored) it asks for your sudo password once; a node skips that and the server-only packages.
2. Installs git if missing and clones Syne into `~/syne` (or uses the directory you run it from).
3. Picks Python: the system `python3` when it is 3.11+, otherwise the newest `python3.N` installed.
4. Installs missing system packages (python venv/pip, libmagic for WhatsApp).
5. Creates `~/syne/.venv` and installs Syne into it (a server also gets the PDF/Office libraries).
6. Starts the setup wizard, `syne init`.

### The setup wizard (syne init)

1. **Mode** — `1` New server, `2` Restore a server from backup, `3` Remote node. Already answered when you came from the installer.
2. **Docker** — installed and started if missing. When your user is added to the docker group, the wizard restarts itself once.
   With `2` the wizard continues with the restore (see [Moving Syne to another server](#moving-syne-to-another-server)) instead of the steps below.
3. **Step 1: Chat provider** — ChatGPT, Claude or Grok sign-in (OAuth), or an API key.
4. **Step 2: Embedding (memory)** — a local Ollama model (free; Ollama is installed for you). Your CPU and RAM decide which sizes are offered and which is recommended. Pick for the long term: a model with another vector size cannot be used once memories exist.
5. **Step 3: Telegram bot** — paste the token; the wizard checks it with Telegram and shows the bot's @username.
6. **Step 3b: Web search** (optional) — Tavily, Brave, or skip.
7. **Step 3c: Evaluator model** — a small local model for the rule checker.
8. **Step 3d: Vision** — when your chat model reads images (ChatGPT, Claude, Grok, Gemini, OpenAI), the default is that it reads them itself. On servers with 8 GB RAM or more, a local Ollama model is offered too. Change it later with `/vision`.
9. **Step 3e: Image generation** — set automatically: ChatGPT and Grok make images through your subscription; Claude draws SVG images that Syne renders to PNG (headless Chromium is installed for it). Other chat models cannot make images: add an image model in `/models` and pick it in `/imagegen` later. The wizard ends by showing what reads and what makes images.
10. **Step 4: Database** — a private PostgreSQL + pgvector container with unique credentials (written to `.env`, mode 600).
11. **Step 5: Agent identity** — name and motto.
12. The systemd user service is set up and started, `syne` is linked into `~/.local/bin`, and a daily update check is scheduled.

### Right after install: message your bot

**The first person who sends a direct message to the bot becomes its owner** — full control over Syne, its memory and the server's shell. The wizard ends by showing the bot's link; open Telegram and message it right away, before anyone else finds it.

If the wizard said your user was just added to the docker group, log out, log back in, and run `syne restart`.

### Check the install

```bash
syne status     # Quick status
syne repair     # Diagnose: database, chat provider, Telegram, abilities
```

If `syne` is not found, open a new terminal (the installer added `~/.local/bin` to your PATH).

## Running syne init again

On an existing install, `syne init` first says what it changes and asks to continue:

- Replaced: chat provider, embedding, Telegram bot token, web search key, vision setting, agent name and motto.
- Kept: memories, chat history, users and all other settings. Models you added in `/models` stay; the new choice becomes the active one.
- An embedding with another vector size than your stored memories is refused (the current one stays; see `/embedding`).
- The service is restarted at the end so the new settings take effect.

To start over with an empty database instead, run `syne db reset` (deletes everything).

## Moving Syne to another server

The database holds everything — chat provider and sign-ins, bot token, memories, users, rules, model choices — so a new server is rebuilt from one backup file, without answering the setup questions again.

1. On the old server: `syne backup` (or `/backup` in Telegram). The file is in `~/syne/backup/`.
2. Copy it to the new server, e.g. `scp old:~/syne/backup/syne-backup-*.sql.bz2 ~/`.
3. **Stop Syne on the old server** (`syne stop`). If both run, Telegram keeps cutting one off, ChatGPT/Claude/Grok sign-ins log each other out, reminders run twice, and new memories split between two databases.
4. On the new server: run the installer, choose **2. Restore a server from backup**, then give the file's path.

The wizard checks the file before anything changes, asks you to confirm the old server is stopped, restores the database, and downloads the local models the backup uses (embedding, evaluator, vision). The new server must be big enough for the backup's embedding model — it cannot be swapped, the memories were made with it; a smaller server is stopped with an explanation. It then checks the bot token with Telegram (asks for a new one if it no longer works) and sends one short message through each ChatGPT/Claude/Grok sign-in, offering to sign in again when one has expired. It ends with a summary: chat model, embedding, vision, image generation, owner.

The WhatsApp pairing is stored in the database (`whatsmeow_*` tables) and moves with the backup. The `workspace` folder holds only temporary files (cleaned after 30 days) and starts empty on the new server.

Backups made before v1.24.07 restore on another server too; their statements naming the old server's database user are skipped.

## Remote node

A remote node is another machine (your laptop, a second server) that Syne can run shell commands and read or write files on. The node does not think; the server does. You chat with it through `syne node cli` on the node, or ask Syne in Telegram to do something on that node.

**On the server**, nothing to install: the gateway starts with Syne and listens on `gateway.port` (default **8765**). The node needs to reach that port. Pick one way to connect — a domain is not required, but without one the connection is not encrypted:

- **Cloudflare Tunnel** (recommended: encrypted, no port opened on the server): in Cloudflare Zero Trust → Tunnels, install `cloudflared` on the server and add a public hostname, e.g. `syne.example.com` → service `http://localhost:8765`. The node uses `wss://syne.example.com` (no port). Then run `syne config set gateway.host 127.0.0.1` and `syne restart`: the gateway then answers only through the tunnel, never on the server's public IP. If a certificate file below exists on the server, the gateway speaks TLS itself: use service `https://localhost:8765` with *No TLS Verify* on.
- **Private network or VPN** (same LAN, Tailscale, WireGuard): `ws://<server-ip>:8765`. Not encrypted, which is fine when nobody else is on that network.
- **Domain through Cloudflare** (encrypted): point a proxied (orange-cloud) DNS name at the server, put a Cloudflare Origin Certificate at `/etc/ssl/cf-origin.pem` + `/etc/ssl/cf-origin-key.pem`, and set `gateway.port` to a port Cloudflare forwards, such as **8443** (8765 is not one of them). The node uses `wss://syne.example.com:8443`.
- **Domain with its own certificate** (encrypted, no Cloudflare): a certificate the node trusts, e.g. from Let's Encrypt for your domain, copied to `~/.syne/gateway-cert.pem` + `~/.syne/gateway-key.pem` (full chain + key, readable by Syne's user; copy it again after each renewal). The node uses `wss://syne.example.com:8765`.
- **Plain IP over the internet**: `ws://<server-ip>:8765` works, but the token, the commands and the files the node handles travel unencrypted. Avoid it.

The node checks the server's certificate like a browser does, so a self-signed certificate is refused. The gateway reads the certificate when Syne starts (`syne restart` after changing it). Except with a tunnel, open the chosen port on the server's firewall / cloud security group. `gateway.host` (default `0.0.0.0`, every interface) decides where the gateway listens.

**Get the node token**: in Telegram `/nodes` → New node (or an existing node → Show token), or on the server `syne gateway token <name>`. The token works like an API key: it does not expire, can be shown again any time, and one token can be used on several machines (each shows as a machine of the same node). Revoke the node to cut every machine using it; activate it again with the same token, or delete it for good (its chats and memories go with it). New token replaces the old one on every machine.

**Several machines on one token**: `/nodes` → the node lists every connected machine (hostname, platform, address, since when) — a machine you do not recognise means the token leaked: Revoke or New token. To run something on one of them, name it as `name@host` (e.g. "run df -h on E14-riyo@laptop"); with several machines connected and no host, Syne asks which one instead of guessing. Two machines with the same hostname get a short id: `E14-riyo@laptop#3f9a2c`. Remote mode in Telegram asks for the machine and stays on it.

**On the node**:
1. Run the installer and choose `3. Remote node`. No sudo needed unless git, Python 3.11+ or python venv/pip is missing, or on a desktop session the clipboard tool (`xclip` on X11, `wl-clipboard` on Wayland) that lets `syne node cli` paste screenshots with Ctrl+V. On a node set up earlier, install it by hand: `sudo apt install xclip` (Ctrl+V says so when it is missing).
2. Enter the gateway address (`wss://syne.example.com` through a Cloudflare Tunnel, `wss://syne.example.com:8443` through a proxied domain, or `ws://<server-ip>:8765` on a private network) and the token.
3. The token is checked with the server, the `syne-node` background service is installed and started (systemd user service, starts on boot), and the `syne` command is put in `~/.local/bin`.

**Access**: a new node starts as **public**. To let it use your memories and owner tools, open `/nodes` → the node → `owner` (or `family`). Running tools on *another* node is owner-only.

Node commands: `syne node cli` (chat), `syne node status`, `syne node restart`, `syne node init` (set up with an address and a token), `syne node token` (replace the token after New token in `/nodes`: shows the current address — Enter keeps it —, then asks the token, restarts the node service; no reinstall), `syne node unpair` (remove this machine's setup and stop the service; the node stays on the server). On the server: `syne gateway list`, `show`, `revoke`, `activate`, `delete`.

Updating a node: `syne update` (pulls, installs and restarts the node service). Running the installer again asks for the token again, also on a machine set up before: the old setup is shown and replaced only after the new token is accepted.

Nodes set up before v1.24.30 have no plain token: make a new token in `/nodes` → the node → New token, and enter it with `syne node token` on the machine (or `syne node init` / the installer for a machine not set up yet).

Linux with systemd only (the installer uses apt).

## Day-to-day commands

```bash
syne status          # Status overview
syne restart         # Restart the service
syne stop            # Stop the service
syne update          # git pull + install + restart (restart is included)
syne repair --fix    # Diagnose and fix (pgvector, tables, seed data, Docker)
syne backup          # Back up the database
```

Logs:

```bash
tail -f ~/.log-syne/syne.log
journalctl --user -u syne -n 50 --no-pager
```

The service is a systemd user service (`~/.config/systemd/user/syne.service`); `systemctl --user status syne` works too. Do not also run `syne start` in a terminal while the service runs: two copies on one bot make Telegram reject both.

## Where things are stored

- `.env` in the Syne directory: database credentials only (mode 600).
- `backup/` in the Syne directory: database backups. They contain every token, API key and the WhatsApp session, unencrypted — the folder is 700 and each file 600; keep copies you take off the server somewhere private.
- Everything else — provider settings, API keys and OAuth tokens (`credential.*` in the `config` table), memories, rules, identity — is in the local PostgreSQL container, reachable only from `127.0.0.1`. Encrypt the disk (e.g. LUKS) if you need encryption at rest; see SECURITY.md.

## Configuration via chat

After install, change Syne by talking to it on Telegram, or with commands such as `/models`, `/embedding`, `/vision`, `/imagegen`, `/search` and `/evaluator`:

```
You: "Change your name to Atlas"
You: "Add a rule: always respond in Indonesian"
```

## Troubleshooting

- `syne: command not found` — open a new terminal, or run `~/syne/.venv/bin/syne`.
- Service does not start — `journalctl --user -u syne -n 30 --no-pager`; a Docker permission error means log out and back in, then `syne restart`.
- Database not running — `syne repair --fix`.
- Bot does not answer — `syne status`, then the log above. A wrong bot token shows there as an Unauthorized error.
- OAuth sign-in expired — `syne reauth`.
