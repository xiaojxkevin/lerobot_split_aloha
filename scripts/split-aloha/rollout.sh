#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

mode=${1:-}
if [[ "$mode" == --help || "$mode" == -h ]]; then
    cat <<'USAGE'
Usage: D4RT_ENDPOINT=ws://SERVER:8888 scripts/split-aloha/rollout.sh [--dry-run] [lerobot-rollout options]

Align the live head camera to a reference in Rerun. Press n to start rollout,
or Esc/q to cancel before connecting the arms. Confirming allows the launcher
to select host CAN control on both followers before homing.
During rollout, Right saves and advances, Left discards and retries, and Esc
ends the session. Both arms return to joint zero before and after each attempt.
After resetting the scene, press n to start the next attempt.
Ctrl+C requests a stop without new homing motion.
Recordings are local; override DATASET_REPO_ID, DATASET_ROOT or NUM_EPISODES.

Override LAYOUT_REFERENCE to select a different initial layout image.
Set LAYOUT_DISPLAY_IP and optionally LAYOUT_DISPLAY_PORT (default: 9876)
to send the preview to a remote Rerun viewer.
Override FRONT_SERIAL, LEFT_SERIAL, RIGHT_SERIAL, EXPOSURE, or TASK as needed.
USAGE
    exit 0
fi
if [[ "$mode" == --dry-run ]]; then
    shift
fi

: "${D4RT_ENDPOINT:?Set D4RT_ENDPOINT to the PI05 WebSocket URL, e.g. ws://SERVER:8888}"

FRONT_SERIAL=${FRONT_SERIAL:-346522071769}
LEFT_SERIAL=${LEFT_SERIAL:-349622071078}
RIGHT_SERIAL=${RIGHT_SERIAL:-419622072806}
EXPOSURE=${EXPOSURE:-120}
TASK=${TASK:-Stack the bowls on the table.}
DATASET_REPO_ID=${DATASET_REPO_ID:-local/rollout_stack_bowls}
DATASET_ROOT=${DATASET_ROOT:-"outputs/rollout_stack_bowls/$(date +%Y%m%d_%H%M%S)_$$"}
NUM_EPISODES=${NUM_EPISODES:-12}
LAYOUT_REFERENCE=${LAYOUT_REFERENCE:-"$HOME/Documents/sim2real_ref/stack_bowls/episode000000.png"}
LAYOUT_DISPLAY_IP=${LAYOUT_DISPLAY_IP:-}
LAYOUT_DISPLAY_PORT=${LAYOUT_DISPLAY_PORT:-9876}

if [[ "${PIWS_E031:-0}" == 1 || "${PIWS_E032:-0}" == 1 ]]; then
    if [[ ! -x .venv/bin/lerobot-rollout || ! -x .venv/bin/python ]]; then
        echo "E031/E032 require the Split-ALOHA workspace .venv." >&2
        exit 1
    fi
    rollout_command=(.venv/bin/python .venv/bin/lerobot-rollout)
    python_command=(.venv/bin/python)
elif command -v uv >/dev/null 2>&1; then
    rollout_command=(uv run --no-sync lerobot-rollout)
    python_command=(uv run --no-sync python)
elif [[ -x .venv/bin/lerobot-rollout && -x .venv/bin/python ]]; then
    rollout_command=(.venv/bin/lerobot-rollout)
    python_command=(.venv/bin/python)
else
    echo "Install the Split-ALOHA environment to run lerobot-rollout." >&2
    exit 1
fi

episode_duration=40
policy_steps="16 executed / 50 predicted at 30 Hz"
policy_args=(--policy.chunk_size=50 --policy.n_action_steps=16)
if [[ "${PIWS_E031:-0}" == 1 || "${PIWS_E032:-0}" == 1 ]]; then
    variant=e031
    if [[ "${PIWS_E032:-0}" == 1 ]]; then
        variant=e032
    fi
    episode_duration=120
    policy_steps="${variant^^}: 25 executed / 50 predicted at 30 Hz (absolute TCP16, local cuRobo IK)"
    policy_args=("--policy.$variant=true" --policy.chunk_size=25 --policy.n_action_steps=25)
fi

cameras="{
    fixed_front: {type: intelrealsense, serial_number_or_name: '$FRONT_SERIAL', width: 640, height: 480, fps: 30, warmup_s: 3, exposure: $EXPOSURE},
    left_arm: {type: intelrealsense, serial_number_or_name: '$LEFT_SERIAL', width: 640, height: 480, fps: 30, warmup_s: 3, exposure: $EXPOSURE},
    right_arm: {type: intelrealsense, serial_number_or_name: '$RIGHT_SERIAL', width: 640, height: 480, fps: 30, warmup_s: 3, exposure: $EXPOSURE}
}"
rollout_command+=(
    --robot.type=bi_piperx_follower
    --robot.host_can_control_on_connect=true
    --robot.id=follower
    --robot.left_arm_config.port=can_left_slave
    --robot.right_arm_config.port=can_right_slave
    --robot.follower_calibration_dir=assets/split-aloha/calibration
    --robot.cameras="$cameras"
    --policy.type=pi_ws
    --policy.endpoint="$D4RT_ENDPOINT"
    "${policy_args[@]}"
    --policy.rtc_training_max_delay=0
    --inference.type=sync
    --strategy.type=episodic
    --strategy.piperx_episode_home=true
    --fps=30
    --duration="$episode_duration"
    --dataset.repo_id="$DATASET_REPO_ID"
    --dataset.root="$DATASET_ROOT"
    --dataset.single_task="$TASK"
    --dataset.fps=30
    --dataset.num_episodes="$NUM_EPISODES"
    --dataset.push_to_hub=false
    --return_to_initial_position=false
    "$@"
)

layout_viewer=local
if [[ -n "$LAYOUT_DISPLAY_IP" ]]; then
    layout_viewer="$LAYOUT_DISPLAY_IP:$LAYOUT_DISPLAY_PORT"
fi

printf '[info] %-22s = %s\n' \
    'deployment' 'pi05-sim2real (PiWS · sync · pyAgxArm)' \
    'output' "$DATASET_ROOT" \
    'dataset' "$DATASET_REPO_ID" \
    'policy endpoint' "$D4RT_ENDPOINT" \
    'task' "$TASK" \
    'episode defaults' "$NUM_EPISODES episodes, $episode_duration s per episode" \
    'policy steps' "$policy_steps" \
    'camera serials' "front=$FRONT_SERIAL left=$LEFT_SERIAL right=$RIGHT_SERIAL" \
    'camera settings' "640x480 RGB @ 30 FPS, exposure=$EXPOSURE, warmup=3 s" \
    'initial layout' "$LAYOUT_REFERENCE" \
    'layout viewer' "$layout_viewer" \
    'follower control' 'verify/select host CAN after layout confirmation' \
    'homing' 'joint zero before and after each episode' \
    'controls' 'Right=save/next, Left=retry, n=start, Esc=finish, Ctrl+C=stop'

if [[ "$mode" == --dry-run ]]; then
    printf '%q ' "${rollout_command[@]}"
    printf '\n'
    exit 0
fi

if [[ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}$LAYOUT_DISPLAY_IP" ]]; then
    echo "No local display. Set LAYOUT_DISPLAY_IP to a remote Rerun viewer and use an interactive SSH terminal." >&2
    exit 1
fi

# Use -c so the preview keyboard listener retains the terminal on stdin.
if "${python_command[@]}" -c '
from pathlib import Path
import sys

from PIL import Image

from lerobot.cameras.realsense import RealSenseCameraConfig
from lerobot.utils.layout_preview import preview_layout
from lerobot.utils.utils import init_logging

init_logging()
serial, exposure, reference_path, display_ip, display_port = sys.argv[1:]
reference_path = Path(reference_path).expanduser()
with Image.open(reference_path) as image:
    if image.size != (640, 480):
        raise ValueError(f"{reference_path} must be a 640x480 reference image.")
    reference = image.convert("RGB")

camera = RealSenseCameraConfig(
    serial_number_or_name=serial, width=640, height=480, fps=30, warmup_s=3, exposure=int(exposure)
)
confirmed = preview_layout(
    camera, [(reference_path.name, reference)], alpha=0.5,
    display_ip=display_ip or None, display_port=int(display_port),
    confirmation_action="rollout",
)
sys.exit(0 if confirmed else 3)
' "$FRONT_SERIAL" "$EXPOSURE" "$LAYOUT_REFERENCE" "$LAYOUT_DISPLAY_IP" "$LAYOUT_DISPLAY_PORT"; then
    printf '[info] initial layout confirmed; selecting host CAN and launching episodic rollout\n'
    exec "${rollout_command[@]}"
else
    status=$?
    if (( status == 3 )); then
        echo "Rollout cancelled during initial layout."
        exit 0
    fi
    exit "$status"
fi
