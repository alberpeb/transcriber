#!/usr/bin/env bash
# Shortcut for Linux and macOS: installs uv if missing, the commands with
# `uv tool install` and the two environments with `transcriber setup`.
#
#   ./install.sh            # the usual
#   ./install.sh --force    # rebuilds the environments (options go to `setup`)
#
# No sudo needed. You install ffmpeg yourself (dnf, apt or brew).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${BIN_DIR:-$HOME/.local/bin}"

if ! command -v uv >/dev/null; then
  echo "==> Installing uv (official installer)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# The links left by v0.1 point at the clone: they are removed so they do not
# clash with the commands that uv installs.
for cmd in transcribe transcribe-speakers; do
  if [[ -L "$BIN/$cmd" ]]; then rm "$BIN/$cmd"; fi
done

echo "==> transcriber, transcribe-speakers, transcribe"
uv tool install --force --reinstall "$REPO"

# record-call is still bash + PulseAudio/PipeWire: Linux only.
if [[ "$(uname -s)" == "Linux" ]]; then
  mkdir -p "$BIN"
  ln -sf "$REPO/bin/record-call" "$BIN/record-call"
  echo "==> $BIN/record-call"
fi

# If the v0.1 `uv tool` environments are there, `setup` leaves them as they are.
"$(uv tool dir --bin)/transcriber" setup "$@"
