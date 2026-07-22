#!/usr/bin/env bash
set -euo pipefail

# CPU-only reconstruction of the exact nested FlashMLA experiment checkout.
KH_ROOT=/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/kernel-harness
SGLANG_ROOT_ISOLATED=/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/sglang
RUN_DIR="$KH_ROOT/profile/dsa-flashmla-score-page64-b200-20260722"
SOURCE_ROOT="$SGLANG_ROOT_ISOLATED/third_party/FlashMLA-goal04"
BUNDLE="$RUN_DIR/source/flashmla-goal04-local.bundle"
UPSTREAM=https://github.com/sgl-project/FlashMLA
LOCAL_COMMIT=5fa2b1f63aa74a72f2db0e3797ee0ffa867d38cd

if [[ -e "$SOURCE_ROOT" ]]; then
  echo "refusing to overwrite source checkout: $SOURCE_ROOT" >&2
  exit 64
fi
git clone "$UPSTREAM" "$SOURCE_ROOT"
git -C "$SOURCE_ROOT" fetch "$BUNDLE" \
  refs/goal04/audit:refs/heads/goal04-page64
git -C "$SOURCE_ROOT" switch --detach "$LOCAL_COMMIT"
test "$(git -C "$SOURCE_ROOT" rev-parse HEAD)" = "$LOCAL_COMMIT"
test -z "$(git -C "$SOURCE_ROOT" status --short)"
