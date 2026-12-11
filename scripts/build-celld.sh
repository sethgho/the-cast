#!/usr/bin/env bash
# Build the site and assemble .celld/ for the homied fleet "cast" on CT 113.
# The cell host's post-receive hook runs this; it uses the host's pinned Python
# (/opt/homied-py, same pins as the Dockerfile). Set PYTHON to build elsewhere.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-/opt/homied-py/bin/python}"
"$PY" scripts/build-site.py
rm -rf .celld
mkdir -p .celld
cp celld/worker.js celld/wrangler.jsonc .celld/
cp -a public .celld/public
echo "assembled .celld/ ($(du -sh .celld | cut -f1))"
