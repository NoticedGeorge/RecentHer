#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR/frontend"

if command -v tsc >/dev/null 2>&1; then
  tsc -p tsconfig.json
else
  npx --no-install tsc -p tsconfig.json
fi

echo "前端已构建到 $ROOT_DIR/frontend/dist"

