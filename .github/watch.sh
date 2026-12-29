#!/usr/bin/env bash
# Tell the owner when GitHub has not run the planet search for too long. A run that never starts cannot say so itself.
#   GH_TOKEN=... GITHUB_REPOSITORY=owner/name HOURS=30 watch.sh
set -euo pipefail
here=$(dirname "$0")
hours=${HOURS:-30}
says="No planet search has finished on GitHub"
actions="https://github.com/$GITHUB_REPOSITORY/actions/workflows/nightly-search.yml"

last=$(gh api "repos/$GITHUB_REPOSITORY/contents/totals.json?ref=hunt-log" -H "Accept: application/vnd.github.raw+json" | jq -r '.last_search.github // empty') || last=""
if [ -z "$last" ] || ! ended=$(date -d "$last" +%s); then
  "$here/tell.sh" "Problem: could not read when the last planet search was, so nobody is checking for missed nights. See $actions"
  exit 1
fi
age=$(( ($(date +%s) - ended) / 3600 ))
echo "The last search finished $age hours ago ($last). The limit is $hours."
[ "$age" -lt "$hours" ] && exit

# The check runs twice a day, and one message a day is enough
since=$(date -u -d "18 hours ago" +%Y-%m-%dT%H:%M:%SZ)
told=$(gh api "repos/$GITHUB_REPOSITORY/issues/comments?since=$since&per_page=100" --jq "[.[] | select(.body | contains(\"$says\"))] | length")
if [ "$told" != 0 ]; then echo "Already told the owner today."; exit; fi
"$here/tell.sh" "Problem: $says for $age hours, so a night was probably skipped. Start one with \"Run workflow\" here: $actions"
