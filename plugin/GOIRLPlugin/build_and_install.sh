#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"
OUTPUT_DLL="$PROJECT_DIR/bin/Release/net35/GOIRLPlugin.dll"

GAME_ROOT="${HOME}/Library/Application Support/Steam/steamapps/common/Getting Over It"
PLUGIN_DIR="$GAME_ROOT/BepInEx/plugins"

cd "$PROJECT_DIR"
dotnet build -c Release

mkdir -p "$PLUGIN_DIR"
cp "$OUTPUT_DLL" "$PLUGIN_DIR/GOIRLPlugin.dll"

echo "Installed: $PLUGIN_DIR/GOIRLPlugin.dll"
