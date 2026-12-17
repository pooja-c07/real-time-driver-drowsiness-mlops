#!/usr/bin/env bash
set -euo pipefail

echo "Scanning repository for hardcoded secrets..."
if git grep -nIiE "(api[_-]?key|password|secret|token)\s*=\s*['\"][^'\"]+['\"]" -- ':!scripts/secret_scan.sh' ':!.github/workflows/ci.yml'; then
  echo "ERROR: Potential hardcoded secret(s) detected!"
  exit 1
fi
echo "Secret scan passed: no hardcoded secrets found."
