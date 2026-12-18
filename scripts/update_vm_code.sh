#!/usr/bin/env bash
# Send the current local commit to the VM without touching running jobs or their outputs.
#   scripts/update_vm_code.sh [vm-name] [zone]
# The repo is private, so code travels as a git bundle over SSH (no GitHub credentials on the VM).
# Results produced on the VM are later committed from the laptop, so the incoming commit can add files that
# already exist on the VM as untracked files. Those are removed only if byte-identical to the committed copy;
# if any differs, nothing is changed and the script stops.
set -euo pipefail
NAME=${1:-adaptai-a100}; ZONE=${2:-us-central1-a}; PROJECT=${PROJECT:-adaptai-coms4995}
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
BUNDLE=$(mktemp -d)/adaptai.bundle
git bundle create "$BUNDLE" --all 2>/dev/null
gcloud compute scp "$BUNDLE" "$NAME:~/adaptai.bundle" --zone "$ZONE" --project "$PROJECT" --quiet >/dev/null 2>&1
gcloud compute ssh "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet --command '
  set -euo pipefail; cd ~/adaptai
  git fetch -q ~/adaptai.bundle main
  conflicts=$(git diff --name-only --diff-filter=A HEAD FETCH_HEAD | while read -r f; do [ -e "$f" ] && echo "$f"; done || true)
  for f in $conflicts; do
    git show "FETCH_HEAD:$f" | cmp -s - "$f" || { echo "ABORT: $f on the VM differs from the commit; nothing changed."; exit 1; }
  done
  for f in $conflicts; do rm "$f"; done
  git merge -q --ff-only FETCH_HEAD
  echo "VM now at $(git log --oneline -1) ($(echo $conflicts | wc -w) identical untracked files replaced by tracked copies)"
' 2>/dev/null
