#!/usr/bin/env bash
# Full setup: cleanup orphaned chunks, install app launcher, update systemd service.
# Run this once after updating PushToTalk.
#
# Usage:
#   bash setup.sh

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== PushToTalk Setup ==="
echo ""

# 1. Cleanup orphaned _chunks directories
echo "1. Cleaning up orphaned _chunks directories..."
CHUNK_DIRS=( "$HOME"/.pushtotalk/recordings/*_chunks/ )
if [ -d "${CHUNK_DIRS[0]}" ] 2>/dev/null; then
    COUNT=$(ls -d "$HOME"/.pushtotalk/recordings/*_chunks/ 2>/dev/null | wc -l)
    rm -rf "$HOME"/.pushtotalk/recordings/*_chunks/
    echo "   Removed $COUNT orphaned chunk directories."
else
    echo "   No orphaned chunks found."
fi
echo ""

# 2. Install app launcher .desktop
echo "2. Installing app launcher..."
TARGET_DIR="$HOME/.local/share/applications"
mkdir -p "$TARGET_DIR"

LAUNCHER_FILE="$PROJECT_DIR/pushtotalk-launcher.desktop"
if [ -f "$LAUNCHER_FILE" ]; then
    cp "$LAUNCHER_FILE" "$TARGET_DIR/"
    echo "   Installed: $TARGET_DIR/pushtotalk-launcher.desktop"
fi

if command -v update-desktop-database &>/dev/null; then
    update-desktop-database "$TARGET_DIR" 2>/dev/null || true
    echo "   Desktop database updated."
fi
echo ""

# 3. Update systemd service
echo "3. Updating systemd service..."
SERVICE_SRC="$PROJECT_DIR/pushtotalk.service"
SERVICE_DST="$HOME/.config/systemd/user/pushtotalk.service"

if [ ! -f "$SERVICE_SRC" ]; then
    echo "   ERROR: $SERVICE_SRC not found"
    exit 1
fi

mkdir -p "$HOME/.config/systemd/user"
cp "$SERVICE_SRC" "$SERVICE_DST"
echo "   Installed: $SERVICE_DST"

systemctl --user daemon-reload
echo "   Daemon reloaded."

# Enable (but don't auto-start — use the app launcher instead)
systemctl --user enable pushtotalk.service 2>/dev/null || true
echo "   Service enabled."
echo ""

echo "=== Setup complete ==="
echo ""
echo "Start PushToTalk: search for 'PushToTalk' in your app menu."
