#!/usr/bin/env bash
# Fetch the official code of Witches' Brew (package forest/), which the studies in best_match/ and
# defense_anticipation/ run on:
#   1. clone https://github.com/JonasGeiping/poisoning-gradient-matching into official_code/
#   2. check out commit 90bd7d2
#   3. apply defense_anticipation/Code/forest_changes.patch (MPS support and DataLoader fixes for macOS; no effect
#      on Linux)
#   4. link best_match/forest -> ../official_code/forest (best_match/cross.py imports forest from its own folder)
#
#     bash scripts/get_official_code.sh
#
# Safe to run again: each step that is already done is checked and skipped. The script stops with an error if the
# clone, the checkout or the patch fails, or if official_code/ or best_match/forest holds something else.
set -euo pipefail

REPO_URL="https://github.com/JonasGeiping/poisoning-gradient-matching.git"
COMMIT="90bd7d2"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DEST="official_code"
PATCH="$ROOT/defense_anticipation/Code/forest_changes.patch"
LINK="best_match/forest"
LINK_TARGET="../$DEST/forest"
changed=0

die() { echo "error: $*" >&2; exit 1; }

command -v git >/dev/null 2>&1 || die "git is not installed"
[ -f "$PATCH" ] || die "$PATCH not found (is this the repository root?)"
[ -d best_match ] || die "best_match/ not found (is this the repository root?)"

# ------------------------------------------------------------------ 1. clone
if [ -e "$DEST" ]; then
    [ -d "$DEST/.git" ] || die "$DEST/ exists but is not a git clone; move it away and run again"
    echo "[1/4] $DEST/ already exists: not cloned again"
else
    echo "[1/4] cloning $REPO_URL into $DEST/"
    git clone --quiet "$REPO_URL" "$DEST" || die "git clone failed"
    changed=1
fi

# ------------------------------------------------------------------ 2. checkout
want="$(git -C "$DEST" rev-parse --verify --quiet "$COMMIT^{commit}")" \
    || die "commit $COMMIT not found in $DEST/ (try: git -C $DEST fetch origin)"
head="$(git -C "$DEST" rev-parse HEAD)"
if [ "$head" = "$want" ]; then
    echo "[2/4] $DEST/ is at commit ${head:0:7}: nothing to do"
else
    # tracked files changed by a previous patch would block the checkout; refuse rather than discard them
    git -C "$DEST" diff --quiet HEAD -- || die "$DEST/ has local changes and is not at $COMMIT; remove $DEST/ and run again"
    echo "[2/4] checking out commit $COMMIT"
    git -C "$DEST" -c advice.detachedHead=false checkout --quiet "$want" || die "git checkout $COMMIT failed"
    changed=1
fi
head="$(git -C "$DEST" rev-parse HEAD)"
case "$head" in
    "$COMMIT"*) ;;
    *) die "$DEST/ is at $head, expected a hash starting with $COMMIT" ;;
esac

# ------------------------------------------------------------------ 3. patch
if git -C "$DEST" apply --reverse --check "$PATCH" >/dev/null 2>&1; then
    echo "[3/4] forest_changes.patch is already applied: nothing to do"
elif git -C "$DEST" apply --check "$PATCH" >/dev/null 2>&1; then
    echo "[3/4] applying defense_anticipation/Code/forest_changes.patch"
    git -C "$DEST" apply "$PATCH" || die "git apply failed"
    changed=1
else
    echo "git apply --check reports:" >&2
    git -C "$DEST" apply --check "$PATCH" >&2 || true
    die "forest_changes.patch neither applies nor is already applied to $DEST/ (local changes?); remove $DEST/ and run again"
fi

# ------------------------------------------------------------------ 4. link for best_match
if [ -L "$LINK" ]; then
    [ "$(readlink "$LINK")" = "$LINK_TARGET" ] || die "$LINK is a link to $(readlink "$LINK"), expected $LINK_TARGET"
    echo "[4/4] $LINK -> $LINK_TARGET already exists: nothing to do"
elif [ -e "$LINK" ]; then
    die "$LINK exists and is not a link; move it away and run again"
else
    echo "[4/4] linking $LINK -> $LINK_TARGET"
    ln -s "$LINK_TARGET" "$LINK"
    changed=1
fi
[ -f "$LINK/__init__.py" ] || die "$LINK/__init__.py not found: the link does not reach the forest package"

if [ "$changed" = 0 ]; then
    echo "Everything was already in place; nothing changed."
else
    echo "Done: $DEST/ at commit ${head:0:7} with forest_changes.patch, and $LINK."
fi

cat <<EOF

Next steps
  best_match/ (imports forest through the link above; see best_match/README.md):
      cd best_match && python -B cross.py --smoke   # every step on a few batches; CIFAR-10 in best_match/data/,
                                                    # output in best_match/out_smoke/
  defense_anticipation/ (its scripts run from inside the clone; see "Rerun the GPU studies" in
  defense_anticipation/README.md: the controller that launched the runs is not included):
      cp defense_anticipation/Code/Frozen/Transfer/*.py $DEST/
      cp defense_anticipation/Code/Tests/*.py $DEST/tests/
EOF
