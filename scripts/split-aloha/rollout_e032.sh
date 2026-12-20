#!/usr/bin/env bash
set -euo pipefail
unset PIWS_E031
export PIWS_E032=1
# Set LEROBOT_SLOW_LOOP_DEBUG=0 to restore per-cycle FPS warnings.
export LEROBOT_SLOW_LOOP_DEBUG=${LEROBOT_SLOW_LOOP_DEBUG:-1}
export DATASET_REPO_ID=${DATASET_REPO_ID:-local/rollout_e032}
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export DATASET_ROOT=${DATASET_ROOT:-"outputs/rollout_stack_bowls/$(date +%Y%m%d_%H%M%S)_$$"}
scripts/split-aloha/rollout.sh "$@"
case "${1:-}" in --dry-run|--help|-h) exit 0 ;; esac

# The recording process has exited and released hardware and video writers.
if [[ "${E032_VISUALIZE:-1}" == 1 && -f "$DATASET_ROOT/meta/info.json" ]]; then
    if ! .venv/bin/python scripts/split-aloha/visualize_e031.py "$DATASET_ROOT" --variant e032 --all; then
        echo "Visualization failed. Saved recordings and E032 logs are in $DATASET_ROOT" >&2
    fi
fi
