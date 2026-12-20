#!/usr/bin/env bash
# Run from the client. The model server is started separately on the workstation.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
variant=${1:-}
mode=
usage() {
    echo "Usage: $0 preview | {e031|e032} [--start-id 0-9] [--dry-run|--check]" >&2
    exit 2
}
case "$variant" in
    e031|e032) ;;
    preview) (( $# == 1 )) || usage ;;
    *) usage ;;
esac
shift
start_id=
while (( $# )); do
    case "$1" in
        --start-id)
            [[ -z $start_id && ${2:-} =~ ^[0-9]$ ]] || usage
            start_id=$2
            shift 2 ;;
        --dry-run|--check)
            [[ -z $mode ]] || usage
            mode=$1
            shift ;;
        *) usage ;;
    esac
done
export ID10_START_ID=${start_id:-0}

export D4RT_ENDPOINT=${D4RT_ENDPOINT:-ws://10.19.135.2:8888}
export ID10_DIR="$PWD/data/yawgain_id10"
export LAYOUT_REFERENCE="$ID10_DIR/id${ID10_START_ID}.png"
export NUM_EPISODES=$((10 - ID10_START_ID))
export DATASET_ROOT="outputs/yawgain_id10/$variant/$(date +%Y%m%d_%H%M%S)_$$"
export DATASET_REPO_ID="local/rollout_id10_$variant"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export LAYOUT_DISPLAY_IP=127.0.0.1
export LAYOUT_DISPLAY_PORT=${LAYOUT_DISPLAY_PORT:-19876}

.venv/bin/python - "$variant" "$mode" <<'PY'
import os
from pathlib import Path
import sys

from lerobot.utils.id10 import load_cases, IDS

variant, mode = sys.argv[1:]
load_cases(Path(os.environ["ID10_DIR"]))
start = int(os.environ["ID10_START_ID"])
print(f"Verified layouts id{start} to id9, SIM order:", list(IDS[start:]), flush=True)
if mode == "--dry-run" or variant == "preview":
    sys.exit(0)

from lerobot.policies.pi_ws.configuration_pi_ws import PiWSConfig
from lerobot.policies.pi_ws.modeling_pi_ws import PiWSPolicy

cfg = PiWSConfig(endpoint=os.environ["D4RT_ENDPOINT"], chunk_size=25, n_action_steps=25,
                 rtc_training_max_delay=0, **{variant: True})
print("Checking model at", cfg.endpoint, flush=True)
policy = PiWSPolicy(cfg)
policy.connect()
policy.close()
print("PiWS identity verified:", variant, flush=True)
PY
case "$mode" in
    --check) exit 0 ;;
    --dry-run) exec "scripts/split-aloha/rollout_$variant.sh" --dry-run ;;
esac
[[ -t 0 ]] || { echo 'Use an interactive terminal for layout controls.' >&2; exit 1; }

# Keep one viewer on the robot desktop across the first alignment and later resets.
if [[ -z ${DISPLAY:-}${WAYLAND_DISPLAY:-} && -S /tmp/.X11-unix/X1 ]]; then
    export DISPLAY=:1
fi
[[ -n ${DISPLAY:-}${WAYLAND_DISPLAY:-} ]] || { echo 'Run in a desktop terminal on the robot.' >&2; exit 1; }
.venv/bin/python -c 'import os,socket
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    sock.bind(("127.0.0.1",int(os.environ["LAYOUT_DISPLAY_PORT"])))'
.venv/bin/rerun --bind 127.0.0.1 --port "$LAYOUT_DISPLAY_PORT" --memory-limit 512MB --expect-data-soon &
viewer_pid=$!
close_viewer() {
    kill "$viewer_pid" 2>/dev/null || true
    wait "$viewer_pid" 2>/dev/null || true
}
trap close_viewer EXIT
for attempt in {1..100}; do
    kill -0 "$viewer_pid" 2>/dev/null || { echo 'Rerun exited during startup.' >&2; exit 1; }
    if (exec 3<>"/dev/tcp/127.0.0.1/$LAYOUT_DISPLAY_PORT") 2>/dev/null; then break; fi
    if [[ $attempt == 100 ]]; then echo 'Rerun failed to listen.' >&2; exit 1; fi
    sleep .2
done

# Keep shortcuts scoped to this terminal even on X11.
unset DISPLAY WAYLAND_DISPLAY
if [[ $variant == preview ]]; then
    .venv/bin/python -c '
import os
from pathlib import Path
from lerobot.utils.id10 import load_cases, IDS
from lerobot.cameras.realsense import RealSenseCameraConfig
from lerobot.utils.layout_preview import preview_layout
from lerobot.utils.utils import init_logging
init_logging()
_, refs = load_cases(Path(os.environ["ID10_DIR"]))
camera = RealSenseCameraConfig(serial_number_or_name=os.getenv("FRONT_SERIAL", "346522071769"),
                               width=640, height=480, fps=30, warmup_s=3, exposure=int(os.getenv("EXPOSURE", "120")))
preview_layout(camera, [(f"id{n} / SIM {IDS[n]:02d}", ref) for n, ref in enumerate(refs)],
               display_ip=os.environ["LAYOUT_DISPLAY_IP"], display_port=int(os.environ["LAYOUT_DISPLAY_PORT"]))
'
else
    "scripts/split-aloha/rollout_$variant.sh"
fi
