"""Exercise the manual reset gate without a driver, CAN interface or cameras."""
from threading import Event
from types import SimpleNamespace as Box
from unittest.mock import Mock

import pytest

from lerobot.piperx import PiperXFeedbackUnavailable
from lerobot.rollout.strategies.episodic import EpisodicStrategy


def arm(name):
    types = Box(CtrlMode=Box(CAN_CTRL=1, STANDBY=0), ArmStatus=Box(NORMAL=0), ModeFeedback=Box(MOVE_J=1))
    return Box(
        driver=Box(ARM_STATUS=types, move_js=Mock()),
        config=Box(port=name),
        get_status=Mock(return_value=Box(ctrl_mode=1, arm_status=0, mode_feedback=1)),
        get_joint_enable_states=Mock(return_value=[True] * 6),
        get_joint_positions=Mock(return_value=[0.0] * 6),
    )


@pytest.mark.parametrize("problem", ["teaching", "standby", "disabled", "fault", "mode", "offset", "stale", "nan", "esc"])
def test_manual_reset(problem):
    left, right = arm("left"), arm("right")
    follower = Box(arms=[left, right], cameras={"fixed_front": object()})
    strategy = EpisodicStrategy.__new__(EpisodicStrategy)
    strategy._piperx_follower = lambda ctx: follower
    strategy._require_dataset = lambda data: data
    strategy._events = events = dict(exit_early=False, rerecord_episode=False, stop_recording=False)
    strategy._accept_episode_keys = False
    strategy._start_next_episode = Event()
    strategy._id_layouts = layouts = Mock()
    layouts.can_start.return_value = True
    status = right.get_status.return_value
    status.ctrl_mode = 2  # teaching during reset
    ticks = []

    def tick():
        ticks.append(1)
        assert len(ticks) <= 4
        if len(ticks) == 1:
            return
        if len(ticks) == 2:
            left.get_status.assert_not_called()
            if problem == "esc":
                strategy._on_piperx_key("esc")
                return
            status.ctrl_mode = {"teaching": 2, "standby": 0}.get(problem, 1)
            status.arm_status = int(problem == "fault")
            status.mode_feedback = int(problem != "mode")
            right.get_joint_enable_states.return_value[2] = problem != "disabled"
            if problem in ("offset", "nan"):
                right.get_joint_positions.return_value[1] = 0.12 if problem == "offset" else float("nan")
            if problem == "stale":
                right.get_joint_positions.side_effect = PiperXFeedbackUnavailable("stale")
            strategy._on_piperx_key("n")
        elif len(ticks) == 3:
            assert not strategy._start_next_episode.is_set()
            status.ctrl_mode, status.arm_status, status.mode_feedback = 1, 0, 1
            right.get_joint_enable_states.return_value = [True] * 6
            right.get_joint_positions.side_effect = None
            right.get_joint_positions.return_value = [0.0] * 6
        else:
            strategy._on_piperx_key("n")

    layouts.check.side_effect = tick
    ctx = Box(runtime=Box(shutdown_event=Event()), data=Box(num_episodes=2))
    strategy._wait_at_piperx_zero(ctx, events)
    assert len(ticks) == (2 if problem == "esc" else 4)
    assert events["stop_recording"] == (problem == "esc")
    for side in follower.arms:
        side.driver.move_js.assert_not_called()
        if problem != "esc":
            side.get_joint_positions.assert_called()
    layouts.begin.assert_called_once_with(follower.cameras["fixed_front"], 2)
    layouts.end.assert_called_once()
