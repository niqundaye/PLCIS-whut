#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gh auth status
if [ ! -d .git ]; then git init -b main; fi
git add -- *.py .gitignore README.md requirements.txt versions.txt publish.sh examples/*.json examples/test.log examples/demo.png
git diff --cached --quiet || git commit -m "Independent PLCIS reconstruction with smoke tests"
gh repo create PLCIS-reconstruction --private --source=. --remote=origin --push
gh repo view --json url --jq .url
