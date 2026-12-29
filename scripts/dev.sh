#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -f config/api.yaml ]]; then
  cp config/api.example.yaml config/api.yaml
  echo "已从 config/api.example.yaml 创建 config/api.yaml" >&2
fi

exec python3 -m recenther serve --config config/api.yaml "$@"
