"""PiWS offline protocol, frame scheduling and workspace cuRobo tests."""

import json
import numpy as np
import pytest
import torch

from lerobot.piperx import LEGACY_GRIPPER_PER_METER
from lerobot.policies.pi_ws.configuration_pi_ws import PiWSConfig
from lerobot.policies.pi_ws.modeling_pi_ws import PiWSPolicy
from lerobot.policies.pi_ws.piperx_tcp import PairedTCP, PiperIK, flange
from lerobot.utils.constants import OBS_STATE

msgpack_numpy = pytest.importorskip("openpi_client.msgpack_numpy")
LIMITS = [[(-1.0, 1.0)] * 6] * 2


class FakeIK:
    bounds = np.array([[-2, 2]] * 6)

    def compensate(self, tcp, previous, bounds, step_limit):
        return None, {"accepted": False}

    def solve(self, tcp, seed, bounds):
        if tcp[0] == 5:
            return None, {"reason": "no_convergence"}
        if tcp[0] == 6:
            raise RuntimeError("solver error")
        return np.full(6, tcp[0]), {}


def pair():
    output = PairedTCP(FakeIK(), 30, 3, 5, 25)
    output.set_limits(np.array(LIMITS), (0.1, 0.1))
    return output


def target(x):
    return np.tile([x, 0, 0, 1, 0, 0, 0, 0.05], 2)


@pytest.mark.parametrize("variant", ["e031", "e032"])
def test_tcp_protocol_and_per_frame_recovery(variant, tmp_path):
    p = PiWSPolicy(PiWSConfig(e031=variant == "e031", e032=variant == "e032", chunk_size=25,
                              n_action_steps=25, rtc_training_max_delay=0))
    meta = {
        "action_dim": 16, "action_space": "absolute_tcp16", "tcp_frame": "arm_base_to_tcp_z129.5mm_rz90",
        "action_names": [f"{s}_{k}" for s in ("left", "right")
                         for k in ("x", "y", "z", "qw", "qx", "qy", "qz", "width")],
        "action_horizon": 25, "model_horizon": 50, "policy_config": f"pi05_{variant}",
        "state_gripper_per_meter": LEGACY_GRIPPER_PER_METER, "gripper_unit": "meter",
        "requires_joint_limits": False, "rtc_enabled": False, "ik_backend": "client_curobo",
        "required_cameras": ["cam_high", "cam_left_wrist", "cam_right_wrist"],
        "state_space": "joint14", "model_action_space": "ee_tcp16",
        "model_action_frame": "absolute" if variant == "e032" else "delta_state_fk",
    }
    for key, value in (("action_dim", 14), ("gripper_unit", "radian"), ("action_names", []),
                       ("policy_config", "other"), ("action_horizon", 50), ("rtc_enabled", True),
                       ("tcp_frame", "link6"), ("model_action_frame", "delta")):
        with pytest.raises(ValueError):
            p._validate_metadata({**meta, key: value})
    p._camera_map = p._validate_metadata(meta)
    p._paired = pair()
    p.set_joint_limits(LIMITS)
    p.start_episode_trace(tmp_path, 0)

    class Replay:
        count = 0

        def send(self, payload):
            request = msgpack_numpy.unpackb(payload)
            assert "joint_limits" not in request and request["state"].shape == (14,)
            assert request["images"]["cam_high"].shape == (3, 224, 224)
            self.count += 1

        def recv(self, timeout):
            actions = np.stack([target(i / 100) for i in range(25)])
            actions[3, 8] = 5
            actions[3, 7] = 0
            actions[4] = 0
            return msgpack_numpy.packb({"actions": actions, "query_id": self.count})

    replay = Replay()
    p._connection = replay
    batch = {OBS_STATE: torch.zeros(1, 14), "task": ["Stack the bowls on the table."]}
    for name in p._camera_map:
        batch[f"observation.images.{name}"] = torch.zeros(1, 3, 48, 64)
    with pytest.raises(RuntimeError, match="select_action"):
        p.predict_action_chunk(batch)
    with torch.inference_mode():
        result = torch.cat([p.select_action(batch) for _ in range(26)])
    assert result.shape == (26, 14) and replay.count == 2
    assert torch.equal(result[2], result[3]) and torch.equal(result[3], result[4])
    assert result[5, 0].item() == pytest.approx(.05)
    assert result[25, 0].item() == pytest.approx(.14)
    rows = [json.loads(s) for s in (tmp_path / variant / "episode_000000.ik.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows if r["hold"]] == [3, 4]
    assert rows[25]["seed"][0][0] == pytest.approx(.24)
    assert rows[25]["query_id"] == 2
    p.reset()
    assert not p._action_queue and p._paired.seed is None


def test_limits_and_recovery():
    adapter = pair()
    state = np.zeros(14)
    state[0] = 1.5
    output, info = adapter.step(target(5), state)
    assert info["hold"] and output[0] == 1
    adapter.reset()
    state[0] = 0
    initial, info = adapter.step(target(.25), state)
    assert initial[0] == pytest.approx(.1)
    assert initial[6] == pytest.approx(.05 * LEGACY_GRIPPER_PER_METER * .4)
    for value, reason in ((6, "ik"), (-.99, "jump")):
        output, info = adapter.step(target(value), state)
        np.testing.assert_equal(output, initial)
        assert info["hold"] == reason and adapter.seed[0, 0] == .25
    output, info = adapter.step(target(.15), state)
    assert info["hold"] is None and output[0] == pytest.approx(.15)


def test_tcp_inverse():
    pos, quat = flange(np.array([0.2, 0, .1295, np.sqrt(.5), 0, 0, np.sqrt(.5)]))
    np.testing.assert_allclose(pos, [.2, 0, 0], atol=1e-8)
    np.testing.assert_allclose(quat, [1, 0, 0, 0], atol=1e-8)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_workspace_curobo():
    solver = PiperIK()
    try:
        adapter = PairedTCP(solver, 30, 3, 5, 25)
        adapter.set_limits(np.array(LIMITS), (.1, .1))
        # TCP computed independently by server StateFK for this joint vector.
        state = np.tile([.1, .3, -.4, .1, -.2, .1, 0], 2)
        tcp = np.tile([.2362712, .05660331, .336246, .7231367, -.07359906, .672279, .14034725, .05], 2)
        with torch.inference_mode():
            first, info = adapter.step(tcp, state)
            assert not info["hold"] and info["left"]["position_error_m"] < .01
            bad = tcp.copy()
            bad[8] = 5
            bad[7] = 0
            held, info = adapter.step(bad, state)
            assert info["hold"] == "ik"
            np.testing.assert_equal(held, first)
            tcp[7] = 0
            next_command, info = adapter.step(tcp, state)
            assert not info["hold"] and next_command[6] == 0
    finally:
        solver.close()


@pytest.mark.parametrize("refine", [False, True])
def test_clipped_ik_preserves_raw_seed_and_does_not_veto(refine: bool) -> None:
    class ClippedIK(FakeIK):
        def solve(self, tcp, seed, bounds):
            return np.array([0, 0, 0.02, 0, 0, 0]), {"clipped": True}

        def compensate(self, tcp, previous, bounds, step_limit):
            fitted = np.array([0, 0.01, 0, 0, 0, 0]) if refine else None
            return fitted, {"accepted": refine}

    adapter = PairedTCP(ClippedIK(), 30, 3, 5, 25)
    limits = np.array(LIMITS)
    limits[:, 2, 1] = 0
    adapter.set_limits(limits, (0.1, 0.1))
    output, info = adapter.step(target(0), np.zeros(14))
    assert info["hold"] is None
    assert output[2] == 0 and output[1] == pytest.approx(0.01 if refine else 0.0)
    assert adapter.seed[0, 2] == pytest.approx(0.02)


def test_compensate_nonconvergence_and_hold_unreachable() -> None:
    class MissedIK(PiperIK):
        def __init__(self):
            self.origins = self.load_origins()
            self.bounds = np.array(LIMITS[0])

        def solve(self, tcp, seed, bounds):
            return None, {"reason": "no_convergence"}

    solver = MissedIK()
    adapter = PairedTCP(solver, 30, 3, 5, 25)
    adapter.set_limits(np.array(LIMITS), (0.1, 0.1))
    state = np.tile([.1, .3, -.4, .1, -.2, .1, 0], 2)
    # Independent server FK for the state above, then start a little away from it.
    tcp = np.tile([.2362712, .05660331, .336246, .7231367, -.07359906, .672279, .14034725, .05], 2)
    state[0] += .04
    command, info = adapter.step(tcp, state)
    assert info["hold"] is None and info["left"]["primary_failure"] == "no_convergence"
    assert info["left"]["compensation"]["accepted"]
    assert command[0] == pytest.approx(.1, abs=.005)
    assert np.max(np.abs(command[:6] - state[:6])) <= .1
    before = adapter.seed.copy()
    tcp[8] = 5
    tcp[7] = 0
    held, info = adapter.step(tcp, state)
    assert info["hold"] == "ik" and not info["right"]["compensation"]["accepted"]
    np.testing.assert_array_equal(held, command)
    np.testing.assert_array_equal(adapter.seed, before)
