#!/bin/zsh
set -eu
voicebase_project="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$voicebase_project"
exec .venv/bin/voicebase serve --port 8785 --chatgpt-plugin
