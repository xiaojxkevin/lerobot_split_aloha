"""Local Piper-X cuRobo IK for one pair of TCP targets per control tick."""

import logging
import math
from pathlib import Path
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from lerobot.piperx import LEGACY_GRIPPER_PER_METER

NAMES = [f"joint{i}" for i in range(1, 7)]
SEEDS = 32
POS_TOL = 0.01
ROT_TOL = math.radians(1)
TCP_Z = 0.1295
TCP_ROT = Rotation.from_euler("z", math.pi / 2)
WORKSPACE = Path(__file__).resolve().parents[4]
ROOT = WORKSPACE / "third_party/curobo/curobo"
logger = logging.getLogger(__name__)


def flange(tcp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """T_base_link6 = T_base_tcp @ inv(T_link6_tcp). Both quaternions are wxyz."""
    rot = Rotation.from_quat(np.roll(tcp[3:7], -1)) * TCP_ROT.inv()
    return tcp[:3] - TCP_Z * rot.as_matrix()[:, 2], np.roll(rot.as_quat(), 1)


class PiperIK:
    """One fixed-shape CUDA solver shared by both arms. No device drivers."""

    @torch.inference_mode(False)
    @torch.enable_grad()
    def __init__(self) -> None:
        if Path(sys.prefix).resolve() != WORKSPACE / ".venv":
            raise RuntimeError(f"Expected workspace Python environment at {WORKSPACE / '.venv'}")
        import curobo

        if Path(curobo.__file__).resolve().parent != ROOT or ROOT.resolve() != ROOT:
            raise RuntimeError(f"Expected workspace cuRobo at {ROOT}, got {curobo.__file__}")
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose

        self._goal, self._state, self._pose = GoalToolPose, JointState, Pose
        self.device = torch.device("cuda:0")
        self.origins = self.load_origins()
        cfg = InverseKinematicsCfg.create(
            robot="piper_x.yml", device_cfg=DeviceCfg(device=self.device),
            num_seeds=SEEDS, seed_solver_num_seeds=SEEDS, max_batch_size=1, max_goalset=1,
            position_tolerance=POS_TOL, orientation_tolerance=ROT_TOL,
            self_collision_check=False, load_collision_spheres=False, use_cuda_graph=True,
        )
        self.solver = InverseKinematics(cfg)
        try:
            limits = self.solver.kinematics.get_joint_limits()
            if (list(self.solver.tool_frames) != ["link6"] or list(self.solver.joint_names) != NAMES
                    or list(limits.joint_names) != NAMES):
                raise ValueError("Expected link6 and joint1..joint6 in Piper-X model")
            self.bounds = limits.position.detach().cpu().numpy().astype(float).T
            if (self.bounds.shape != (6, 2) or not np.isfinite(self.bounds).all()
                    or (self.bounds[:, 0] >= self.bounds[:, 1]).any()):
                raise ValueError("Invalid cuRobo URDF limits")
            q = np.array([0.1, 0.8, -1.1, 0.2, 0.4, -0.1])
            pos, rot, _ = self.kinematics(q)
            tcp = np.r_[pos, np.roll(Rotation.from_matrix(rot).as_quat(), 1)]
            solution, info = self.solve(tcp, q, self.bounds)
            if solution is None:
                raise RuntimeError(f"Piper-X IK self-test failed: {info}")
            logger.info("Piper-X IK ready: %s, link6, %d seeds", ROOT, SEEDS)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.solver.destroy()

    @staticmethod
    def load_origins() -> np.ndarray:
        origins = []
        urdf = ROOT / "content/assets/robot/piper_x_description/urdf/piper_x_description.urdf"
        tree = ET.parse(urdf)
        for name in NAMES:
            joint = tree.find(f"./joint[@name='{name}']")
            if joint is None or joint.find("axis").attrib["xyz"] != "0 0 1":
                raise ValueError(f"Unexpected Piper-X axis for {name}")
            origin = joint.find("origin").attrib
            transform = np.eye(4)
            transform[:3, 3] = np.fromstring(origin["xyz"], sep=" ")
            transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin["rpy"], sep=" ")).as_matrix()
            origins.append(transform)
        return np.asarray(origins)

    def kinematics(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """TCP pose and geometric Jacobian in the arm base, using the cuRobo URDF."""
        transforms = self.origins.copy()
        c, s = np.cos(q)[:, None], np.sin(q)[:, None]
        x, y = self.origins[:, :3, 0], self.origins[:, :3, 1]
        transforms[:, :3, 0] = c * x + s * y
        transforms[:, :3, 1] = c * y - s * x
        for i in range(1, 6):
            transforms[i] = transforms[i - 1] @ transforms[i]
        axes = transforms[:, :3, 2]
        pos = transforms[-1, :3, 3] + TCP_Z * axes[-1]
        rot = transforms[-1, :3, :3] @ TCP_ROT.as_matrix()
        jac = np.vstack((np.cross(axes, pos - transforms[:, :3, 3]).T, axes.T))
        return pos, rot, jac

    def compensate(
        self, tcp: np.ndarray, previous: np.ndarray, bounds: np.ndarray, step_limit: float
    ) -> tuple[np.ndarray | None, dict]:
        """Local IK restricted to the follower limits and one control step from the last command."""
        low = np.maximum(bounds[:, 0], previous - step_limit)
        high = np.minimum(bounds[:, 1], previous + step_limit)
        goal = Rotation.from_quat(np.roll(tcp[3:7], -1)).as_matrix()
        weights = np.array([1 / POS_TOL] * 3 + [1 / ROT_TOL] * 3)

        # SciPy asks for the Jacobian at a point already evaluated by residual().
        cached_q = cached_jac = None

        def residual(q: np.ndarray) -> np.ndarray:
            nonlocal cached_q, cached_jac
            pos, rot, jac = self.kinematics(q)
            cached_q, cached_jac = q.copy(), jac
            return weights * np.r_[pos - tcp[:3], Rotation.from_matrix(rot @ goal.T).as_rotvec()]

        def jacobian(q: np.ndarray) -> np.ndarray:
            jac = cached_jac if np.array_equal(q, cached_q) else self.kinematics(q)[2]
            return weights[:, None] * jac

        fit = least_squares(
            residual, np.clip(previous, low, high), jac=jacobian, bounds=(low, high), method="dogbox", max_nfev=6
        )
        dp = float(np.linalg.norm(fit.fun[:3]) * POS_TOL)
        dr = float(np.linalg.norm(fit.fun[3:]) * ROT_TOL)
        ok = dp <= POS_TOL and dr <= ROT_TOL and np.all((fit.x >= low) & (fit.x <= high))
        return (fit.x if ok else None), {
            "accepted": bool(ok), "position_error_m": dp, "rotation_error_rad": dr, "evaluations": fit.nfev,
        }

    @torch.inference_mode(False)
    @torch.enable_grad()
    def solve(self, tcp: np.ndarray, seed: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray | None, dict]:
        xyz, quat = flange(tcp)

        def tensor(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(x[None], device=self.device, dtype=torch.float32)

        goal = self._goal.from_poses(
            {"link6": self._pose(position=tensor(xyz), quaternion=tensor(quat))},
            ordered_tool_frames=["link6"], num_goalset=1,
        )
        current = self._state.from_position(tensor(seed), joint_names=NAMES)
        result = self.solver.solve_pose(goal_tool_poses=goal, current_state=current, return_seeds=SEEDS)
        mask = result.success.detach().cpu().numpy().reshape(-1).astype(bool)
        if not mask.any():
            return None, {"reason": "no_convergence"}
        state = result.js_solution
        raw = state.position.detach().cpu().numpy().reshape(len(mask), -1)
        q = raw[:, [state.joint_names.index(name) for name in NAMES]].astype(float)
        valid = mask & np.isfinite(q).all(axis=1) & ((q >= self.bounds[:, 0]) & (q <= self.bounds[:, 1])).all(axis=1)
        q = q[valid]
        if not len(q):
            return None, {"reason": "invalid_solution"}
        # Select on the URDF solution. Execution calibration does not change the next seed.
        idx = int(np.argmin(np.sum((q - seed) ** 2, axis=1)))
        selected = q[idx]
        source = np.flatnonzero(valid)[idx]
        return selected, {
            "candidates": len(q),
            "clipped": bool(np.any((selected < bounds[:, 0]) | (selected > bounds[:, 1]))),
            "position_error_m": float(result.position_error.reshape(-1)[source].item()),
            "rotation_error_rad": float(result.rotation_error.reshape(-1)[source].item()),
            "error_frame": "link6",
        }



class PairedTCP:
    """State belongs to one episode. Queue boundaries do not reset either reference."""

    def __init__(self, solver: PiperIK, fps: float, speed: float, acceleration: float, horizon: int):
        if not all(math.isfinite(v) and v > 0 for v in (fps, speed, acceleration, horizon)):
            raise ValueError("Invalid follower cadence or limits")
        self.solver = solver
        self.step_limit = speed / fps
        duration = horizon / fps
        ramp = min(speed / acceleration, duration / 2)
        self.jump_limit = acceleration * ramp * (duration - ramp)
        self.previous: np.ndarray | None = None
        self.seed: np.ndarray | None = None
        self.bounds: np.ndarray | None = None
        self.grip_limit = np.zeros(2)

    def reset(self) -> None:
        self.previous = self.seed = None

    def set_limits(self, limits: np.ndarray, widths: tuple[float, float]) -> None:
        bounds = np.asarray(limits, dtype=float).copy()
        if bounds.shape != (2, 6, 2) or not np.isfinite(bounds).all():
            raise ValueError("Invalid follower limits")
        bounds[..., 0] = np.maximum(bounds[..., 0], self.solver.bounds[:, 0])
        bounds[..., 1] = np.minimum(bounds[..., 1], self.solver.bounds[:, 1])
        if (bounds[..., 0] >= bounds[..., 1]).any() or not all(math.isfinite(w) and w > 0 for w in widths):
            raise ValueError("Incompatible follower and URDF limits")
        self.bounds = bounds
        self.grip_limit = np.minimum(widths, 0.1) * LEGACY_GRIPPER_PER_METER
        self.reset()

    def step(self, action: np.ndarray, feedback: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        start = time.perf_counter()
        if self.bounds is None:
            raise RuntimeError("Follower limits required before IK")
        measured = np.asarray(feedback, dtype=float).reshape(2, 7)
        if not np.isfinite(measured).all():
            raise ValueError("Non-finite follower observation")
        if self.previous is None:
            self.previous = measured.copy()
            self.previous[:, :6] = np.clip(measured[:, :6], self.bounds[..., 0], self.bounds[..., 1])
            self.previous[:, 6] = np.clip(measured[:, 6], 0, self.grip_limit)
            self.seed = self.previous[:, :6].copy()
        assert self.seed is not None
        tcp = np.asarray(action, dtype=float).reshape(2, 8)
        info: dict[str, Any] = {"feedback": measured.tolist(), "seed": self.seed.tolist(),
                                "tcp": tcp.tolist() if np.isfinite(tcp).all() else None, "hold": None}
        raw = np.empty_like(self.seed)
        execution = np.empty_like(self.seed)
        for i, side in enumerate(("left", "right")):
            if not np.isfinite(tcp[i]).all() or abs(np.linalg.norm(tcp[i, 3:7]) - 1) > 0.002:
                info[side] = {"reason": "invalid_tcp"}
                info["hold"] = "invalid_tcp"
                break
            try:
                q, info[side] = self.solver.solve(tcp[i, :7], self.seed[i], self.bounds[i])
            except (RuntimeError, ValueError, FloatingPointError) as error:
                q = None
                info[side] = {"reason": "solver_error", "error": str(error)[:300]}
            arm = info[side]
            previous = self.previous[i, :6]
            command = None if q is None else np.clip(q, *self.bounds[i].T)
            # Keep large moves on the original paired jump and rate-limit path.
            retry = q is None and arm.get("reason") == "no_convergence"
            near_limit = (
                command is not None
                and arm.get("clipped")
                and np.max(np.abs(command - previous)) <= self.step_limit
            )
            # A failed refinement never vetoes a converged primary solution.
            if retry or near_limit:
                try:
                    fitted, detail = self.solver.compensate(tcp[i, :7], previous, self.bounds[i], self.step_limit)
                except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                    fitted, detail = None, {"accepted": False, "error": str(error)[:300]}
                arm["compensation"] = detail
                if fitted is not None:
                    command = fitted
                    if retry:
                        arm["primary_failure"] = arm.pop("reason")
                        q = fitted
            if q is None or command is None or not np.isfinite(q).all() or not np.isfinite(command).all():
                info["hold"] = "ik"
                break
            raw[i] = q
            execution[i] = command
        if not info["hold"]:
            target = np.empty_like(self.previous)
            target[:, :6] = np.clip(execution, self.bounds[..., 0], self.bounds[..., 1])
            target[:, 6] = np.clip(tcp[:, 7] * LEGACY_GRIPPER_PER_METER, 0, self.grip_limit)
            delta = target - self.previous
            gap = float(np.max(np.abs(delta[:, :6])))
            info.update(raw_ik=raw.tolist(), max_step_rad=gap)
            if gap > self.jump_limit:
                info["hold"] = "jump"
            else:
                # One input and one output per tick. Bound a move without consuming future slots.
                scale = self.step_limit / gap if gap > self.step_limit else 1.0
                self.previous += scale * delta
                self.seed = raw
                info["scale"] = scale
        info.update(command=self.previous.tolist(), ik_ms=(time.perf_counter() - start) * 1000)
        return self.previous.flatten().astype(np.float32), info
