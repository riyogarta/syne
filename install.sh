#!/usr/bin/env bash
# Syne installer — handles all dependencies automatically.
# Usage: bash install.sh  (from inside the cloned repo)
set -e

SYNE_DIR="${SYNE_DIR:-$HOME/syne}"
REPO_URL="https://github.com/riyogarta/syne.git"

echo "🧠 Syne Installer"
echo ""

# ── Mode detection ─────────────────────────────────────────
# Always asked, also on a machine set up before: installing a node asks
# for the node token again (v1.24.30). Updating a node is `syne update`.
INSTALL_MODE="server"
# Asked here (not only in syne init) so a node skips sudo and the
# server-only packages. Piped install: read the answer from the terminal.
echo "How do you want to use Syne on this machine?"
echo "  1. New server                     (full install — LLM, memory, Telegram, everything)"
echo "  2. Restore a server from backup   (move Syne from another server)"
echo "  3. Remote node                    (connect this machine to an existing Syne server)"
_ans=""
if [ -t 0 ]; then
    read -r -p "Select [1]: " _ans
elif (exec </dev/tty) 2>/dev/null; then
    read -r -p "Select [1]: " _ans </dev/tty
fi
case "$_ans" in
    ""|1) INSTALL_MODE="server";  _SYNE_INSTALL_MODE="server" ;;
    2)    INSTALL_MODE="server";  _SYNE_INSTALL_MODE="restore" ;;
    3)    INSTALL_MODE="node";    _SYNE_INSTALL_MODE="node" ;;
    *) echo "Unknown choice '$_ans' — use 1, 2 or 3."; exit 1 ;;
esac
echo ""
# INSTALL_MODE (server/node) drives this script; the wizard gets the full choice.
export _SYNE_INSTALL_MODE

# ── 0. Pre-cache sudo credentials (server only) ───────────
# Node mode doesn't need Docker, Ollama, or system packages.
if [ "$INSTALL_MODE" = "server" ]; then
    if command -v sudo &>/dev/null; then
        echo "Some system packages may need to be installed."
        echo "Please enter your sudo password if prompted:"
        echo ""
        sudo -v || { echo "sudo failed. Run as a user with sudo access."; exit 1; }
        echo ""
        # Keep sudo alive in background
        ( while true; do sudo -n true; sleep 50; done 2>/dev/null ) &
        SUDO_KEEPALIVE_PID=$!
        trap 'kill $SUDO_KEEPALIVE_PID 2>/dev/null' EXIT
    fi
fi

# ── 1. Ensure git ──────────────────────────────────────────
if ! command -v git &>/dev/null; then
    echo "Installing git..."
    sudo apt-get update -qq && sudo apt-get install -y -qq git
fi

# ── 2. Clone repo if not already in it ─────────────────────
if [ -f "pyproject.toml" ] && grep -q "syne" pyproject.toml 2>/dev/null; then
    SYNE_DIR="$(pwd)"
    echo "Using current directory: $SYNE_DIR"
else
    if [ -d "$SYNE_DIR" ] && [ -f "$SYNE_DIR/pyproject.toml" ]; then
        # Bring an earlier clone up to date (v1.24.29): without this a re-run
        # installed whatever version was cloned the first time.
        echo "Syne already cloned at $SYNE_DIR — updating..."
        if git -C "$SYNE_DIR" pull --ff-only -q; then
            echo "✓ Updated to $(git -C "$SYNE_DIR" log -1 --format=%h)"
        else
            echo "⚠ Could not update $SYNE_DIR (local changes or no network)."
            echo "  Continuing with the version already there."
        fi
    else
        echo "Cloning Syne..."
        git clone "$REPO_URL" "$SYNE_DIR"
    fi
    cd "$SYNE_DIR"
fi

# ── 3. Ensure Python 3.11+ ────────────────────────────────
# The system python3 first (the distro keeps it patched); otherwise the
# newest python3.N on PATH, so 3.14 and later are found without a list.
py_ok() { "$1" -c "import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)" 2>/dev/null; }
PY=""
if command -v python3 &>/dev/null && py_ok python3; then
    PY="python3"
else
    for candidate in $(compgen -c python3. | grep -E '^python3\.[0-9]+$' | sort -t. -k2 -n -r -u); do
        if py_ok "$candidate"; then
            PY="$candidate"
            break
        fi
    done
fi

if [ -z "$PY" ]; then
    echo "Python 3.11+ not found. Installing..."
    sudo apt-get update -qq && sudo apt-get install -y -qq python3 python3-venv python3-pip
    PY="python3"
    # The distro's python3 may still be too old (e.g. Ubuntu 22.04 ships 3.10).
    if ! py_ok "$PY"; then
        echo "Syne requires Python 3.11+, but this system provides $($PY --version 2>&1)."
        echo "Supported: Ubuntu 24.04+ or Debian 12+."
        exit 1
    fi
fi

echo "Using Python: $PY ($($PY --version 2>&1))"

# ── 4. Ensure python3-venv and pip ────────────────────────
PY_VER=$($PY -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PKGS=""

# Test venv by actually trying to create one (--help lies about ensurepip)
TEST_VENV=$(mktemp -d)
if ! $PY -m venv "$TEST_VENV/test" &>/dev/null 2>&1; then
    PKGS="python${PY_VER}-venv"
fi
rm -rf "$TEST_VENV"

if ! $PY -m pip --version &>/dev/null 2>&1; then
    PKGS="$PKGS python3-pip"
fi

# libmagic: the WhatsApp library (neonize) needs it to start; minimal
# Debian images do not ship it.
if [ "$INSTALL_MODE" = "server" ] && ! ldconfig -p 2>/dev/null | grep -q "libmagic\.so\.1"; then
    PKGS="$PKGS libmagic1"
fi

if [ -n "$PKGS" ]; then
    echo "Installing system packages:$PKGS"
    sudo apt-get update -qq && sudo apt-get install -y -qq $PKGS
    echo "✓ System packages installed"
fi

# ── 4b. Clipboard tool for the node CLI (v1.24.51) ─────────
# Ctrl+V in `syne node cli` reads screenshots and copied files with it; a
# terminal can only paste text. Only on a desktop session (over SSH there
# is no clipboard), and a failure does not stop the install.
if [ "$INSTALL_MODE" = "node" ] && command -v apt-get &>/dev/null; then
    CLIP_PKG=""
    if [ -n "${WAYLAND_DISPLAY:-}" ]; then
        command -v wl-paste &>/dev/null || CLIP_PKG="wl-clipboard"
    elif [ -n "${DISPLAY:-}" ]; then
        command -v xclip &>/dev/null || CLIP_PKG="xclip"
    fi
    if [ -n "$CLIP_PKG" ]; then
        echo "Installing $CLIP_PKG (paste screenshots into the CLI with Ctrl+V)..."
        if sudo apt-get install -y -qq "$CLIP_PKG" \
            || { sudo apt-get update -qq && sudo apt-get install -y -qq "$CLIP_PKG"; }; then
            echo "✓ $CLIP_PKG installed"
        else
            echo "⚠ Could not install $CLIP_PKG — install it later: sudo apt install $CLIP_PKG"
        fi
    fi
fi

# ── 5. Create venv ────────────────────────────────────────
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    $PY -m venv .venv
fi

# ── 6. Install Syne ──────────────────────────────────────
echo "Installing Syne..."
.venv/bin/pip install -e . -q

# ── 6b. Install bundled ability deps (PDF, Office) ───────
# Abilities run on the server; a node only runs shell / file tools.
if [ "$INSTALL_MODE" = "server" ]; then
    echo "Installing ability dependencies (PDF, Office)..."
    .venv/bin/pip install -q \
        PyMuPDF reportlab readability-lxml beautifulsoup4 \
        python-docx openpyxl python-pptx || \
        echo "⚠ Some ability deps failed — will retry lazily on first use"
fi

echo ""
echo "✓ Syne installed successfully!"
echo ""

# Stop the sudo keep-alive loop: 'exec' below replaces this shell, so the
# EXIT trap would never run and the loop would keep sudo open for good.
# syne init asks for the password again if it needs sudo after ~15 min.
if [ -n "${SUDO_KEEPALIVE_PID:-}" ]; then
    kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true
    trap - EXIT
fi

if [ -t 0 ]; then
    source .venv/bin/activate
    exec syne init
elif (exec </dev/tty) 2>/dev/null; then
    # Piped install (curl ... | bash): stdin is the script itself, so read
    # the wizard's answers from the terminal instead.
    source .venv/bin/activate
    exec syne init </dev/tty
else
    echo "Next: source .venv/bin/activate && syne init"
fi
