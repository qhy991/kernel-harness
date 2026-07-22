#!/usr/bin/env bash
set -euo pipefail

# Intentionally fail closed. The old script predates the campaign manifest,
# candidate-first config probe, exact packed-scale ABI validation, and immutable
# report layout. Re-enable this lane only after alignment/profile evidence makes
# SM reservation a justified hypothesis and the lane adopts those contracts.
if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
    echo "run_sms_portfolio.sh requires with_all_gpus_lock.sh" >&2
    exit 64
fi
echo "SMS portfolio disabled: no profile-backed SM-reservation hypothesis yet" >&2
exit 66
