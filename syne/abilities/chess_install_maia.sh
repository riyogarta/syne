#!/usr/bin/env bash
# Maia-3 for Syne's chess (v1.25.66, Riyo 30 Dec 2026).
#
# Maia-3 (CSSLab, University of Toronto) plays the moves human players of a
# given Lichess rating play. It is not part of Syne: this script downloads it
# into its own folder, with its own Python environment, as the user that runs
# Syne. No sudo. /chess runs it when the owner picks Maia; it can also be run
# by hand:
#
#   bash chess_install_maia.sh            install, or repair / re-check
#   bash chess_install_maia.sh uninstall  remove everything it installed
#
# Folder: $SYNE_MAIA_DIR (default ~/.syne-maia), about 1.1 GB, most of it
# PyTorch for CPU. Everything is pinned to the tested versions: the Maia-3
# code (git commit), PyTorch, and the model weights (Hugging Face revision).
# A newer one comes with a Syne update, never on its own.

set -euo pipefail

MAIA_REPO="https://github.com/CSSLab/maia3.git"
MAIA_COMMIT="1e13597c42d4858b7cfd7cfdae01e297263364b2"
MODEL_REVISION="b6559de2398d7140b985f28fd2c19fb5e47ddabe"   # UofTCSSLab/Maia3-5M
TORCH_VERSION="2.16.0"
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
DIR="${SYNE_MAIA_DIR:-$HOME/.syne-maia}"
PY="${SYNE_MAIA_PYTHON:-python3}"
STEPS=7

step() { echo "STEP $1/$STEPS: $2"; }
fail() { echo "FAIL: $1"; exit 1; }

if [ "$(id -u)" = "0" ]; then
    echo "FAIL: do not run this as root or with sudo: run it as the user that runs Syne."
    exit 2
fi

case "${1:-install}" in
    uninstall)
        rm -rf "$DIR"
        echo "MAIA_REMOVED $DIR"
        exit 0
        ;;
    install) ;;
    *)
        echo "usage: $0 [install|uninstall]"
        exit 2
        ;;
esac

mkdir -p "$DIR"
rm -f "$DIR/installed"

step 1 "checking Python"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
    || fail "Python 3.10 or newer is needed ($PY)"
command -v git >/dev/null || fail "git is not installed"

step 2 "downloading the Maia-3 code"
if [ -d "$DIR/maia3/.git" ]; then
    git -C "$DIR/maia3" fetch -q origin || fail "git fetch failed"
else
    rm -rf "$DIR/maia3"
    git clone -q "$MAIA_REPO" "$DIR/maia3" || fail "git clone failed"
fi
git -C "$DIR/maia3" checkout -q "$MAIA_COMMIT" || fail "commit $MAIA_COMMIT not found"

step 3 "creating the Python environment"
if [ ! -x "$DIR/venv/bin/python" ]; then
    "$PY" -m venv "$DIR/venv" || fail "python3 -m venv failed"
fi

# PyTorch for CPU first: without the CPU index pip takes the GPU build (several GB)
step 4 "installing PyTorch for CPU (about 200 MB)"
"$DIR/venv/bin/pip" install -q --disable-pip-version-check "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX" \
    || fail "PyTorch install failed"

step 5 "installing Maia-3"
"$DIR/venv/bin/pip" install -q --disable-pip-version-check "$DIR/maia3" \
    || fail "Maia-3 install failed"

step 6 "downloading the Maia-3 model (about 21 MB)"
HF_HOME="$DIR/hf" "$DIR/venv/bin/maia3-cache" --revision "$MODEL_REVISION" >/dev/null \
    || fail "model download failed"

# The test plays one move the way Syne does: the same flags and options.
# Syne sets the options by name, so they must be among the ones the engine
# offers (an unknown setoption is ignored silently by Maia-3).
step 7 "testing"
OUT="$(printf 'uci\nsetoption name Elo value 1500\nsetoption name Temperature value 1.0\nisready\nposition startpos\ngo nodes 1\n' \
    | HF_HOME="$DIR/hf" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 timeout 180 \
      "$DIR/venv/bin/maia3-5m" --device cpu --no-use-amp --use-uci-history \
      --revision "$MODEL_REVISION" 2>/dev/null || true)"
for opt in Elo Temperature; do
    echo "$OUT" | grep -q "^option name $opt " || fail "the engine has no '$opt' option"
done
echo "$OUT" | grep -q '^bestmove [a-h][1-8]' || fail "the engine did not answer with a move"

echo "$MAIA_COMMIT $MODEL_REVISION" > "$DIR/installed"
echo "MAIA_OK $DIR/venv/bin/maia3-5m"
