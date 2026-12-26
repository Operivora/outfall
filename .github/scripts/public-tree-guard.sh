#!/usr/bin/env bash
# Fail when the public tree contains internal paths, personal machine paths,
# secret-shaped strings, or oversized files. Run on every public push/PR and
# again in the internal -> public sync pipeline before pushing.
set -euo pipefail

fail=0

blocked="$(git ls-files | grep -E '^(docs/team|product|docs/products|paper|docs/history|\.iwe|\.opencode|\.pi|\.agents|agents)/|^(outfall-.*\.zip|docs/STATUS\.md)$|(^|/)\.env' || true)"
if [ -n "$blocked" ]; then
  echo "Blocked internal or secret paths are tracked:"
  echo "$blocked"
  fail=1
fi

if git grep -nE '/home/byte|/Users/byte|byte96@|Area_51|area_51|bstack|syncpot|instabox' -- . \
  ':!docs/history' ':!.github/workflows/public-guard.yml' ':!.github/workflows/sync-public.yml' ':!.github/scripts/public-tree-guard.sh'; then
  echo "Personal or internal path string found in tracked files."
  fail=1
fi

if git grep -nIE '(-----BEGIN [A-Z ]*PRIVATE KEY-----|api\.subq\.ai|SUBQ_API_KEY=)' -- . \
  ':!python/tests/privacy_test.py' ':!docs/history' ':!.github/workflows/public-guard.yml' ':!.github/workflows/sync-public.yml' ':!.github/scripts/public-tree-guard.sh'; then
  echo "Secret-shaped string found in tracked files."
  fail=1
fi

big="$(git ls-files -z | xargs -0 -r du -k | awk '$1 > 5120 {print $1 " KB  " $2}')"
if [ -n "$big" ]; then
  echo "Large files tracked in the public repository (over 5 MB):"
  echo "$big"
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  exit 1
fi
echo "public-tree-guard ok"
