#!/usr/bin/env bash
# Tell the owner about a run: one comment on the issue "Run updates", which GitHub sends on to their phone or email.
#   GH_TOKEN=... GITHUB_REPOSITORY=owner/name tell.sh "text"
set -euo pipefail
title="Run updates"
issue=$(gh api "repos/$GITHUB_REPOSITORY/issues?state=all&labels=updates&per_page=100" --jq "[.[] | select(.title == \"$title\")][0].number // empty")
if [ -z "$issue" ]; then
  issue=$(gh api "repos/$GITHUB_REPOSITORY/issues" -f title="$title" -f "labels[]=updates" \
    -f body="Every run that starts by itself leaves one line here, once the public page shows its numbers." --jq .number)
fi
gh api "repos/$GITHUB_REPOSITORY/issues/$issue/comments" -f body="@${GITHUB_REPOSITORY%%/*} $1" --silent
echo "Told the owner in issue $issue: $1"
